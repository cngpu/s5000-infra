from __future__ import annotations

import operator
import types
import numpy as np
import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")
vllm = pytest.importorskip("vllm")

import s5000_opt


def test_early_platform_graph_budget_and_dflash_skip(monkeypatch):
    from vllm.config import CompilationConfig, CUDAGraphMode
    from vllm.platforms import current_platform

    s5000_opt.install_early_platform_patches(verbose=False)
    monkeypatch.setenv("VLLM_MUSA_AUTO_GRAPH_BUDGET", "1")
    monkeypatch.setenv("VLLM_MUSA_GRAPH_CAP", "1750")

    def _make_cfg(layers=48, max_seqs=256, preset_sizes=None, is_dflash=False):
        comp = CompilationConfig()
        comp.cudagraph_capture_sizes = preset_sizes
        spec = (
            types.SimpleNamespace(use_dflash=lambda: True, num_speculative_tokens=4)
            if is_dflash
            else None
        )
        return types.SimpleNamespace(
            compilation_config=comp,
            model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(num_hidden_layers=layers),
                is_quantized=lambda: True,
                use_mla=False,
                is_mm_prefix_lm=False,
                is_hybrid=False,
            ),
            scheduler_config=types.SimpleNamespace(
                max_num_seqs=max_seqs,
                is_multimodal_model=False,
                disable_chunked_mm_input=True,
            ),
            parallel_config=types.SimpleNamespace(worker_cls="vllm_musa.worker.MTGPUWorker"),
            cache_config=types.SimpleNamespace(block_size=16),
            speculative_config=spec,
            attention_config=types.SimpleNamespace(backend=None),
        )

    cfg = _make_cfg(layers=48, max_seqs=256)
    type(current_platform).apply_config_platform_defaults(cfg)
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert cfg.compilation_config.cudagraph_capture_sizes[-1] == 256

    cfg_direct = _make_cfg(layers=48, max_seqs=64)
    type(current_platform).check_and_update_config(cfg_direct)
    assert cfg_direct.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert cfg_direct.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8, 16, 24, 32, 48, 64]

    cfg_user = _make_cfg(layers=48, max_seqs=256, preset_sizes=[1, 4, 16])
    type(current_platform).apply_config_platform_defaults(cfg_user)
    type(current_platform).check_and_update_config(cfg_user)
    assert cfg_user.compilation_config.cudagraph_capture_sizes == [1, 4, 16]

    cfg_df = _make_cfg(layers=48, max_seqs=8, is_dflash=True)
    type(current_platform).apply_config_platform_defaults(cfg_df)
    type(current_platform).check_and_update_config(cfg_df)
    assert cfg_df.compilation_config.cudagraph_mode == CUDAGraphMode.FULL


def test_ar_rms_fx_val_repair():
    import torch.fx as fx
    import vllm_musa._inductor.musa_allreduce_rms_fusion as ar_mod

    orig_call = ar_mod.MusaAllReduceRMSNormFusionPass.__call__
    prev_flag = getattr(ar_mod.MusaAllReduceRMSNormFusionPass, "_s5000_val_patched", False)
    prev_installed = s5000_opt.vllm_patch._AR_RMS_HOOK_INSTALLED
    try:
        ar_mod.MusaAllReduceRMSNormFusionPass._s5000_val_patched = False
        s5000_opt.vllm_patch._AR_RMS_HOOK_INSTALLED = False
        ar_mod.MusaAllReduceRMSNormFusionPass.__call__ = lambda self, gr: None
        assert s5000_opt.install_ar_rms_val_patch(verbose=False) is True

        g = fx.Graph()
        x_n = g.placeholder("x")
        x_n.meta["val"] = torch.empty((16, 2048), dtype=torch.bfloat16, device="meta")
        r_n = g.placeholder("r")
        r_n.meta["val"] = torch.empty((16, 2048), dtype=torch.bfloat16, device="meta")
        w_n = g.placeholder("w")
        w_n.meta["val"] = torch.empty((2048,), dtype=torch.bfloat16, device="meta")
        f_raw = g.call_function(
            torch.ops.vllm.musa_fused_allreduce_residual_rms_norm.default,
            args=(x_n, r_n, w_n, 1e-6, 0),
        )
        o0 = g.call_function(operator.getitem, args=(f_raw, 0))
        o1 = g.call_function(operator.getitem, args=(f_raw, 1))
        o2 = g.call_function(operator.getitem, args=(f_raw, 2))
        g.output((o0, o1, o2))

        class _StubPass(ar_mod.MusaAllReduceRMSNormFusionPass):
            def __init__(self):
                pass

        _StubPass()(g)
        assert isinstance(f_raw.meta.get("val"), tuple) and len(f_raw.meta["val"]) == 3
        assert o0.meta["val"].shape == (16, 2048)
        assert o1.meta["val"].shape == (16, 2048)
        assert o2.meta["val"].shape == (16, 2048)
    finally:
        ar_mod.MusaAllReduceRMSNormFusionPass.__call__ = orig_call
        ar_mod.MusaAllReduceRMSNormFusionPass._s5000_val_patched = prev_flag
        s5000_opt.vllm_patch._AR_RMS_HOOK_INSTALLED = prev_installed


def test_kv_offload_padded_multigroup_guard_and_buffer_pool_bound():
    from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler

    assert s5000_opt.install_kv_offload_patch(verbose=False) is True

    g_t0 = torch.randint(-60, 60, (32, 8192), dtype=torch.int8, device="musa:0")
    g_t1 = torch.randint(-60, 60, (32, 8192), dtype=torch.int8, device="musa:0")
    c_t0 = torch.full((32, 8192), 91, dtype=torch.int8, pin_memory=True)
    c_t1 = torch.full((32, 8192), 73, dtype=torch.int8, pin_memory=True)

    refs_padded = [
        [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=8192)],
        [CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=4096)],
    ]
    d2h_pad = SingleDirectionOffloadingHandler([g_t0, g_t1], [c_t0, c_t1], 1, refs_padded, gpu_to_cpu=True)
    b16 = np.arange(16, dtype=np.int64)
    all32 = np.concatenate([b16, b16])
    spec_pad = (
        GPULoadStoreSpec(block_ids=all32, group_sizes=(16, 16), block_indices=(0, 0)),
        CPULoadStoreSpec(block_ids=all32),
    )
    assert d2h_pad.transfer_async(1, spec_pad)
    d2h_pad.wait({1})
    d2h_pad.get_finished()
    assert bool((c_t1[:16, 4096:] == 73).all())
    assert torch.equal(c_t1[:16, :4096], g_t1[:16, :4096].cpu())
    d2h_pad.shutdown()

    refs_ok = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=8192),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=8192),
        ]
    ]
    d2h_ok = SingleDirectionOffloadingHandler([g_t0, g_t1], [c_t0, c_t1], 1, refs_ok, gpu_to_cpu=True)
    spec_ok = (
        GPULoadStoreSpec(block_ids=b16, group_sizes=(16,), block_indices=(0,)),
        CPULoadStoreSpec(block_ids=b16),
    )
    # Also verify group_sizes vs kv_cache_groups_data_refs length mismatch falls back safely without silent truncation
    d2h_mis = SingleDirectionOffloadingHandler([g_t0, g_t1], [c_t0, c_t1], 1, refs_ok, gpu_to_cpu=True)
    spec_mis = (
        GPULoadStoreSpec(block_ids=all32, group_sizes=(16, 16), block_indices=(0, 0)),
        CPULoadStoreSpec(block_ids=all32),
    )
    fb_before = s5000_opt.get_patch_stats()["kv_offload_fallbacks"]
    try:
        d2h_mis.transfer_async(99, spec_mis)
    except Exception:
        pass
    assert s5000_opt.get_patch_stats()["kv_offload_fallbacks"] == fb_before + 1
    d2h_mis.shutdown()

    for jid in range(10, 26):
        assert d2h_ok.transfer_async(jid, spec_ok)
        d2h_ok.wait({jid})
        d2h_ok.get_finished()
    assert len(d2h_ok._buffer_pool) <= 1
    d2h_ok.shutdown()


def test_patched_colmajor_ue8m0_and_deepgemm_ops():
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        silu_mul_per_token_group_quant_fp8_colmajor as stock_cm,
    )
    import vllm_musa.model_executor.kernels.linear.scaled_mm.deep_gemm as vdg

    x = torch.randn(128, 1536, device="musa:0", dtype=torch.bfloat16)
    rq_f, rs_f = stock_cm(x, use_ue8m0=False, group_size=128)
    rq_t, rs_t = stock_cm(x, use_ue8m0=True, group_size=128)

    x_dg = torch.randn(16, 2048, device="musa:0", dtype=torch.bfloat16)
    r_dg = torch.randn(16, 2048, device="musa:0", dtype=torch.bfloat16)
    nw_dg = torch.ones(2048, device="musa:0", dtype=torch.bfloat16)
    w_dg = torch.randn(2048, 2048, device="musa:0", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    ws_dg = torch.ones(16, 16, device="musa:0", dtype=torch.float32) * 0.01
    r_dg_orig = r_dg.clone()
    ref_out, ref_res = vdg._musa_fused_add_rms_deepgemm_fp8_op(x_dg, r_dg, nw_dg, w_dg, ws_dg, 128, False, 1e-6)
    assert torch.equal(r_dg, r_dg_orig)

    x_fp16 = x_dg.to(torch.float16)
    r_fp16 = r_dg.to(torch.float16)
    nw_fp16 = nw_dg.to(torch.float16)
    ref_out16, ref_res16 = vdg._musa_fused_add_rms_deepgemm_fp8_op(
        x_fp16, r_fp16, nw_fp16, w_dg, ws_dg, 128, False, 1e-6
    )

    assert s5000_opt.install(verbose=False) is True
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        silu_mul_per_token_group_quant_fp8_colmajor as pat_cm,
    )

    before = s5000_opt.get_patch_stats()
    pq_f, ps_f = pat_cm(x, use_ue8m0=False, group_size=128)
    pq_t, ps_t = pat_cm(x, use_ue8m0=True, group_size=128)
    assert torch.equal(rq_f.view(torch.uint8), pq_f.view(torch.uint8))
    assert ps_f.shape == rs_f.shape and ps_f.stride() == rs_f.stride()
    assert torch.equal(rs_f.contiguous().view(torch.int32), ps_f.contiguous().view(torch.int32))
    assert torch.equal(rq_t.view(torch.uint8), pq_t.view(torch.uint8))
    assert ps_t.shape == rs_t.shape and ps_t.stride() == rs_t.stride()
    assert torch.equal(rs_t.contiguous().view(torch.int32), ps_t.contiguous().view(torch.int32))

    got_out, got_res = torch.ops.vllm.musa_fused_add_rms_deepgemm_fp8_op(
        x_dg, r_dg, nw_dg, w_dg, ws_dg, 128, False, 1e-6
    )
    assert torch.equal(r_dg, r_dg_orig)
    assert torch.equal(ref_res, got_res)
    cos = torch.nn.functional.cosine_similarity(ref_out.float().flatten(), got_out.float().flatten(), dim=0).item()
    assert cos > 0.9998

    got_out16, got_res16 = torch.ops.vllm.musa_fused_add_rms_deepgemm_fp8_op(
        x_fp16, r_fp16, nw_fp16, w_dg, ws_dg, 128, False, 1e-6
    )
    assert got_out16.dtype == ref_out16.dtype and got_res16.dtype == ref_res16.dtype == torch.float16
    assert torch.equal(got_res16, ref_res16)

    import vllm_musa.model_executor.layers.fused_moe.router.grouped_topk_router as gtr

    gt_w, gt_i = gtr.grouped_topk(
        hidden_states=x_dg[:, :128],
        gating_output=torch.randn(16, 256, device="musa:0", dtype=torch.bfloat16),
        topk=8,
        renormalize=True,
        num_expert_group=8,
        topk_group=4,
        scoring_func="sigmoid",
        routed_scaling_factor=2.5,
        e_score_correction_bias=torch.randn(256, device="musa:0", dtype=torch.float32) * 0.1,
        num_fused_shared_experts=0,
    )
    assert gt_w.dtype == torch.float32 and gt_i.dtype == torch.int32

    after = s5000_opt.get_patch_stats()
    assert after["silu_colmajor"] - before["silu_colmajor"] >= 2
    assert after["add_rms_deepgemm"] - before["add_rms_deepgemm"] >= 1
    assert after["grouped_topk"] - before["grouped_topk"] >= 1
