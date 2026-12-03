from __future__ import annotations

import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")
vllm = pytest.importorskip("vllm")

import kernels.moe_fusion as mf


def test_topk_neg_inf_masked_experts_unique_ids():
    logits = torch.full((8, 128), float("-inf"), device="musa:0", dtype=torch.float32)
    logits[:, :4] = torch.tensor([3.0, 2.0, 1.0, 0.0], device="musa:0")
    tw, ti = mf.fused_topk_softmax_renorm(logits, topk=8, renormalize=True)
    for r in range(8):
        row_ids = ti[r].tolist()
        assert len(set(row_ids)) == 8, f"Duplicate expert IDs under -inf mask: {row_ids}"
        assert row_ids[:4] == [0, 1, 2, 3]
        assert not torch.isnan(tw[r]).any()

    all_neg_inf = torch.full((4, 128), float("-inf"), device="musa:0", dtype=torch.float32)
    tw_all, ti_all = mf.fused_topk_softmax_renorm(all_neg_inf, topk=8, renormalize=True)
    for r in range(4):
        assert len(set(ti_all[r].tolist())) == 8
        assert not torch.isnan(tw_all[r]).any()


def test_generalized_topk_shapes_and_grouped_topk():
    supported_e = getattr(mf, "SUPPORTED_TOPK_EXPERTS", (128,))
    supported_k = getattr(mf, "SUPPORTED_TOPK_KS", (8,))
    gen = torch.Generator().manual_seed(1234)
    for E in supported_e:
        for K in supported_k:
            if K > E:
                continue
            logits = torch.randn((16, E), generator=gen, dtype=torch.float32).to("musa:0")
            probs = torch.softmax(logits, dim=-1)
            ref_w, ref_id = torch.topk(probs, k=K, dim=-1)
            ref_w_renorm = ref_w / ref_w.sum(dim=-1, keepdim=True)

            got_w, got_id = mf.fused_topk_softmax_renorm(logits, topk=K, renormalize=True)
            assert torch.equal(got_id, ref_id.to(torch.int32)), f"ID mismatch for E={E}, K={K}"
            assert (got_w - ref_w_renorm).abs().max().item() < 1e-5

    if hasattr(mf, "fused_grouped_topk"):
        from vllm_musa.model_executor.layers.fused_moe.router.grouped_topk_router import grouped_topk

        for E, ng, tg in [(256, 8, 4), (128, 8, 4)]:
            group_size = E // ng
            for dtype in (torch.float32, torch.bfloat16):
                for scoring in ("sigmoid", "softmax"):
                    for use_bias in (False, True):
                        if scoring == "softmax" and use_bias:
                            continue
                        logits = torch.randn((32, E), generator=gen, dtype=dtype).to("musa:0")
                        dummy_h = torch.empty((32, 128), dtype=dtype, device="musa:0")
                        bias = (
                            torch.randn((E,), generator=gen, dtype=torch.float32).to("musa:0") * 0.1
                            if use_bias
                            else None
                        )
                        ref_w, ref_i = grouped_topk(
                            hidden_states=dummy_h,
                            gating_output=logits,
                            topk=8,
                            renormalize=True,
                            num_expert_group=ng,
                            topk_group=tg,
                            scoring_func=scoring,
                            routed_scaling_factor=2.5,
                            e_score_correction_bias=bias,
                        )
                        got_w, got_i = mf.fused_grouped_topk(
                            logits,
                            topk=8,
                            renormalize=True,
                            num_expert_group=ng,
                            topk_group=tg,
                            scoring_func=scoring,
                            routed_scaling_factor=2.5,
                            correction_bias=bias,
                        )
                        probs = logits.float().sigmoid() if scoring == "sigmoid" else logits.float().softmax(-1)
                        scores = probs if bias is None else probs + bias
                        groups = scores.view(32, ng, -1)
                        g_scores = groups.amax(-1) if bias is None else groups.topk(2, dim=-1).values.sum(-1)
                        g_ids = g_scores.argsort(dim=-1, descending=True, stable=True)[:, :tg]
                        g_mask = torch.zeros_like(g_scores, dtype=torch.bool).scatter_(1, g_ids, True)
                        masked_scores = groups.masked_fill(~g_mask.unsqueeze(-1), -torch.inf).reshape_as(scores)
                        stable_ids = masked_scores.argsort(dim=-1, descending=True, stable=True)[:, :8]
                        assert got_i.dtype == ref_i.dtype == torch.int32
                        assert got_w.dtype == ref_w.dtype == torch.float32
                        assert torch.equal(got_i.long(), stable_ids), (
                            f"grouped_topk stable-tie order mismatch E={E}, dtype={dtype}, scoring={scoring}, bias={use_bias}"
                        )
                        expected_w = probs.gather(1, got_i.long())
                        expected_w = (expected_w / expected_w.sum(dim=-1, keepdim=True)) * 2.5
                        assert (got_w - expected_w).abs().max().item() < 1e-5

                        g_sorted = g_scores.sort(dim=-1, descending=True).values
                        m_sorted = masked_scores.sort(dim=-1, descending=True).values
                        for r in range(32):
                            group_boundary_tied = (g_sorted[r, tg - 1] - g_sorted[r, tg]).abs().item() <= 1e-6
                            expert_boundary_tied = (m_sorted[r, 7] - m_sorted[r, 8]).abs().item() <= 1e-6
                            if not group_boundary_tied and not expert_boundary_tied:
                                assert set(got_i[r].tolist()) == set(ref_i[r].tolist()), (
                                    f"Untied grouped_topk mismatch E={E}, dtype={dtype}, scoring={scoring}, bias={use_bias} at row {r}"
                                )
                                assert (got_w[r].sort().values - ref_w[r].sort().values).abs().max().item() < 2e-4
                            elif not group_boundary_tied:
                                assert (got_w[r].sort().values - ref_w[r].sort().values).abs().max().item() < 2e-4


def test_colmajor_fp16_counterexamples_and_large_sweep():
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        silu_mul_per_token_group_quant_fp8_colmajor as stock_cm,
    )

    for ue, c0, c1 in [
        (False, (-0.7138671875, 0.71435546875), (2.298828125, 6.25)),
        (True, (-4.921875, 1.591796875), (3.953125, -3.701171875)),
    ]:
        x = torch.zeros((128, 256), dtype=torch.float16, device="musa:0")
        x[:, 0] = c0[0]
        x[:, 128] = c0[1]
        x[:, 1] = c1[0]
        x[:, 129] = c1[1]
        rq, rs = stock_cm(x, use_ue8m0=ue, eps=1e-10, group_size=128)
        oq, os_ = mf.fused_silu_mul_fp8_block_quant(
            x, group_size=128, eps=1e-10, is_scale_transposed=True, scale_ue8m0=ue, narrow_silu_mul=True
        )
        assert torch.equal(rq.view(torch.uint8), oq.view(torch.uint8)), f"Counterexample mismatch for ue8m0={ue}"
        assert torch.equal(rs.contiguous().view(torch.int32), os_.T.contiguous().view(torch.int32))

    g = torch.Generator().manual_seed(0)
    x_big = torch.randn((4096, 1536), generator=g, dtype=torch.float16).to("musa:0")
    for ue in (False, True):
        rq, rs = stock_cm(x_big, use_ue8m0=ue, eps=1e-10, group_size=128)
        oq, os_ = mf.fused_silu_mul_fp8_block_quant(
            x_big, group_size=128, eps=1e-10, is_scale_transposed=True, scale_ue8m0=ue, narrow_silu_mul=True
        )
        assert torch.equal(rq.view(torch.uint8), oq.view(torch.uint8))
        assert torch.equal(rs.contiguous().view(torch.int32), os_.T.contiguous().view(torch.int32))
