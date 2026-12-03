#!/usr/bin/env python3
"""Verify and benchmark Track 1 S5000 MoE decode fusion kernels."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa

import vllm._custom_ops as ops
import vllm._moe_C  # noqa: F401
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm_musa.jit_kernel.csrc import topk as musa_topk
from vllm_musa.jit_kernel.csrc.moe import maybe_fast_moe_sum
from vllm_musa.jit_kernel.csrc.norm import fused_add_rmsnorm
from vllm_musa.jit_kernel.csrc.quant import per_token_group_quant_8bit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import moe_fusion


DEVICE = torch.device("musa:0")
RESULTS_PATH = Path(__file__).resolve().parents[2] / "results/track1_moe_fusion.json"


def bench_eager(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def bench_graph(fn, warmup: int = 20, iters: int = 100, unroll: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(unroll):
            fn()
    torch.musa.synchronize()
    for _ in range(5):
        g.replay()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) * 1000.0 / (iters * unroll)


def verify_topk(device: torch.device) -> dict:
    max_error = 0.0
    for experts in (8, 16, 32, 64, 128, 256):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            logits = torch.randn(69, experts, dtype=dtype)
            logits[0].fill_(-torch.inf)
            logits[1, 4:] = -torch.inf
            logits[2].fill_(torch.nan)
            logits[3].zero_()
            logits[4, :2] = torch.inf
            logits[5, 1] = torch.nan
            ref = logits.float().nan_to_num(nan=-torch.inf, neginf=-torch.inf, posinf=torch.inf)
            order = ref.argsort(dim=-1, descending=True, stable=True)
            logits = logits.to(device)
            for topk in (1, 2, 4, 6, 8):
                ref_ids = order[:, :topk]
                for renormalize in (False, True):
                    selected = ref.gather(1, ref_ids)
                    normalized = selected if renormalize else ref
                    probabilities = normalized.softmax(dim=-1).nan_to_num()
                    positives = normalized == torch.inf
                    count = positives.sum(dim=-1, keepdim=True)
                    probabilities = torch.where(count > 0, positives / count.clamp(min=1), probabilities)
                    ref_weights = probabilities if renormalize else probabilities.gather(1, ref_ids)
                    weights, ids = moe_fusion.fused_topk_softmax_renorm(logits, topk=topk, renormalize=renormalize)
                    assert torch.equal(ids.cpu(), ref_ids), (experts, dtype, topk, renormalize)
                    max_error = max(max_error, (weights.cpu() - ref_weights).abs().max().item())
    assert max_error < 1e-6, max_error

    for experts, topk in ((8, 6), (128, 8), (256, 8)):
        logits = torch.randn(3, experts, device=device)
        weights, ids = moe_fusion.fused_topk_softmax_renorm(logits, topk=topk)
        with torch.musa.device(device):
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=torch.musa.Stream(device=device)):
                moe_fusion.fused_topk_softmax_renorm(logits, weights, ids, topk)
        logits[0].fill_(-torch.inf)
        logits[1, 4:] = -torch.inf
        with torch.musa.device(device):
            graph.replay()
        ref_weights, ref_ids = moe_fusion.fused_topk_softmax_renorm(logits, topk=topk)
        assert torch.equal(weights, ref_weights) and torch.equal(ids, ref_ids)
        if experts == 128:
            aligned = moe_fusion.fused_topk_renorm_align(logits)
            assert torch.equal(aligned[0], weights) and torch.equal(aligned[1], ids)
            single_weights, single_ids = moe_fusion.fused_topk_softmax_renorm(logits[:1], topk=topk)
            assert torch.equal(single_weights, weights[:1]) and torch.equal(single_ids, ids[:1])
    print(f"  [PASS] Top-K on {device}: 180 E/K/dtype/renorm cases, max weight error={max_error:.2e}, graph=bit-exact")
    return {"shape_dtype_cases": 180, "max_weight_abs_err": max_error, "musa_graph_bit_exact": True}


def verify_grouped_topk(device: torch.device) -> dict:
    max_error = 0.0
    cases = 0
    for experts in (128, 256):
        bias = torch.randn(experts) * 0.1
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            logits = torch.randn(17, experts, dtype=dtype)
            inputs = logits.to(device)
            for scoring in ("sigmoid", "softmax"):
                probs = logits.float().sigmoid() if scoring == "sigmoid" else logits.float().softmax(-1)
                for correction in (None, bias):
                    scores = probs if correction is None else probs + correction
                    device_bias = None if correction is None else correction.to(device)
                    groups = scores.view(17, 8, -1)
                    if correction is None:
                        group_scores = groups.amax(-1)
                    else:
                        group_scores = groups.topk(2, dim=-1).values.sum(-1)
                    group_ids = group_scores.argsort(dim=-1, descending=True, stable=True)[:, :4]
                    mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, group_ids, True)
                    masked_scores = groups.masked_fill(~mask.unsqueeze(-1), -torch.inf).reshape_as(scores)
                    ref_ids = masked_scores.argsort(dim=-1, descending=True, stable=True)[:, :8]
                    ref_weights = probs.gather(1, ref_ids)
                    for renormalize in (False, True):
                        weights, ids = moe_fusion.fused_grouped_topk(
                            inputs, 8, renormalize, scoring_func=scoring,
                            correction_bias=device_bias, routed_scaling_factor=2.5,
                        )
                        expected = ref_weights
                        if renormalize:
                            expected = expected / expected.sum(-1, keepdim=True)
                        assert torch.equal(ids.cpu(), ref_ids), (experts, dtype, scoring, correction is not None)
                        max_error = max(max_error, (weights.cpu() - expected * 2.5).abs().max().item())
                        cases += 1

        logits = torch.zeros(3, experts, device=device)
        correction = torch.zeros(experts, device=device)

        def route():
            return moe_fusion.fused_grouped_topk(
                logits, 4, topk_group=1, correction_bias=correction,
                routed_scaling_factor=2.5,
            )

        weights, ids = route()
        assert ids.cpu().tolist() == [list(range(4))] * 3
        assert torch.all(weights == 0.625)
        with torch.musa.device(device):
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=torch.musa.Stream(device=device)):
                graph_weights, graph_ids = route()
        logits.copy_(torch.randn_like(logits))
        correction[-experts // 8:].fill_(2)
        with torch.musa.device(device):
            graph.replay()
        weights, ids = route()
        assert torch.equal(graph_weights, weights) and torch.equal(graph_ids, ids)
        assert torch.all(ids >= experts - experts // 8)

        group_size = experts // 8
        logits = torch.zeros(2, experts, device=device)
        logits[1].fill_(-torch.inf)
        logits[1, 5 * group_size + 3] = torch.nan
        correction.fill_(-torch.inf)
        correction[5 * group_size + 3] = torch.inf
        correction[7 * group_size + 1] = torch.inf
        for scoring in ("sigmoid", "softmax"):
            weights, ids = moe_fusion.fused_grouped_topk(
                logits, 3, topk_group=1, scoring_func=scoring, correction_bias=correction,
            )
            assert ids.cpu().tolist() == [
                [5 * group_size + 3, 5 * group_size, 5 * group_size + 1], [0, 1, 2]
            ]
            assert weights.cpu().tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert max_error < 1e-6, max_error
    print(f"  [PASS] Grouped Top-K on {device}: {cases} cases, max weight error={max_error:.2e}, graph=bit-exact")
    return {"cases": cases, "max_weight_abs_err": max_error, "musa_graph_bit_exact": True}


def verify_all() -> dict:
    print("=== [1/2] Strict Numerical & MUSA Graph Verification ===")
    torch.manual_seed(42)
    report = {}

    # --- Kernel 1: fused_moe_weighted_sum ---
    max_abs_u, max_abs_w, min_cos_u, min_cos_w = 0.0, 0.0, 1.0, 1.0
    for H in [2048, 4096, 7168]:
        for bs in [1, 8, 32, 128]:
            x = torch.randn(bs, 8, H, device=DEVICE, dtype=torch.bfloat16)
            w = torch.softmax(torch.randn(bs, 8, device=DEVICE, dtype=torch.float32), dim=-1)
            out_u = moe_fusion.fused_moe_weighted_sum(x)
            out_w = moe_fusion.fused_moe_weighted_sum(x, weights=w)
            ref_u = x.float().sum(dim=1)
            ref_w = (x.float() * w.unsqueeze(-1)).sum(dim=1)
            max_abs_u = max(max_abs_u, (out_u.float() - ref_u.to(torch.bfloat16).float()).abs().max().item())
            max_abs_w = max(max_abs_w, (out_w.float() - ref_w.to(torch.bfloat16).float()).abs().max().item())
            min_cos_u = min(min_cos_u, F.cosine_similarity(out_u.float().flatten(), ref_u.flatten(), dim=0).item())
            min_cos_w = min(min_cos_w, F.cosine_similarity(out_w.float().flatten(), ref_w.flatten(), dim=0).item())

    # MUSA Graph capture + replay bit-exactness test for Kernel 1
    x_g = torch.randn(8, 8, 2048, device=DEVICE, dtype=torch.bfloat16)
    w_g = torch.softmax(torch.randn(8, 8, device=DEVICE, dtype=torch.float32), dim=-1)
    out_g = torch.empty(8, 2048, device=DEVICE, dtype=torch.bfloat16)
    moe_fusion.fused_moe_weighted_sum(x_g, out=out_g, weights=w_g)
    g1 = torch.musa.MUSAGraph()
    with torch.musa.graph(g1):
        moe_fusion.fused_moe_weighted_sum(x_g, out=out_g, weights=w_g)
    x_new = torch.randn_like(x_g)
    w_new = torch.softmax(torch.randn_like(w_g), dim=-1)
    x_g.copy_(x_new)
    w_g.copy_(w_new)
    g1.replay()
    torch.musa.synchronize()
    out_eager = moe_fusion.fused_moe_weighted_sum(x_new, weights=w_new)
    assert torch.equal(out_g, out_eager), "Kernel 1 MUSAGraph replay mismatch!"
    assert min_cos_u > 0.99999 and min_cos_w > 0.99999
    report["fused_moe_weighted_sum"] = {
        "status": "PASS",
        "max_abs_err_unweighted_vs_bf16ref": round(max_abs_u, 6),
        "max_abs_err_weighted_vs_bf16ref": round(max_abs_w, 6),
        "min_cosine_sim_unweighted": round(min_cos_u, 7),
        "min_cosine_sim_weighted": round(min_cos_w, 7),
        "musa_graph_bit_exact": True,
    }
    print(f"  [PASS] Kernel 1: cos_u={min_cos_u:.7f}, cos_w={min_cos_w:.7f}, graph=bit-exact")

    # --- Kernel 2: fused_silu_mul_fp8_block_quant ---
    max_s_rel, min_deq_cos, max_deq_rel = 0.0, 1.0, 0.0
    for N in [768, 1536, 2048]:
        for M in [8, 64, 256, 1024]:
            x = torch.randn(M, 2 * N, device=DEVICE, dtype=torch.bfloat16)
            out_q, out_s = moe_fusion.fused_silu_mul_fp8_block_quant(x)
            y_ref = F.silu(x[:, :N].float()) * x[:, N:].float()
            s_ref = y_ref.view(M, N // 128, 128).abs().amax(dim=-1).clamp(min=1e-10) / 448.0
            y_deq = (out_q.float().view(M, N // 128, 128) * out_s.unsqueeze(-1)).view(M, N)
            s_rel = ((out_s - s_ref).abs() / (s_ref + 1e-12)).max().item()
            cos = F.cosine_similarity(y_deq.flatten(), y_ref.flatten(), dim=0).item()
            rel_l2 = (y_deq - y_ref).norm().item() / (y_ref.norm().item() + 1e-12)
            max_s_rel = max(max_s_rel, s_rel)
            min_deq_cos = min(min_deq_cos, cos)
            max_deq_rel = max(max_deq_rel, rel_l2)
            # Transposed scale check
            _, out_st = moe_fusion.fused_silu_mul_fp8_block_quant(x, is_scale_transposed=True)
            assert torch.equal(out_st, out_s.t()), "Transposed scale mismatch!"

    # MUSA Graph capture + replay bit-exactness test for Kernel 2
    x2 = torch.randn(64, 1536, device=DEVICE, dtype=torch.bfloat16)
    oq2 = torch.empty(64, 768, device=DEVICE, dtype=torch.float8_e4m3fn)
    os2 = torch.empty(64, 6, device=DEVICE, dtype=torch.float32)
    moe_fusion.fused_silu_mul_fp8_block_quant(x2, out_q=oq2, out_s=os2)
    g2 = torch.musa.MUSAGraph()
    with torch.musa.graph(g2):
        moe_fusion.fused_silu_mul_fp8_block_quant(x2, out_q=oq2, out_s=os2)
    x2_new = torch.randn_like(x2)
    x2.copy_(x2_new)
    g2.replay()
    torch.musa.synchronize()
    oq2_e, os2_e = moe_fusion.fused_silu_mul_fp8_block_quant(x2_new)
    assert torch.equal(oq2.view(torch.uint8), oq2_e.view(torch.uint8)) and torch.equal(os2, os2_e)
    assert max_s_rel < 1e-4 and min_deq_cos > 0.999
    report["fused_silu_mul_fp8_block_quant"] = {
        "status": "PASS",
        "max_scale_rel_err": float(f"{max_s_rel:.3e}"),
        "min_dequant_cosine_sim": round(min_deq_cos, 6),
        "max_dequant_rel_l2_err": round(max_deq_rel, 5),
        "transposed_scale_exact": True,
        "musa_graph_bit_exact": True,
    }
    # Edge-case parity tests against stock vllm::_C & Triton colmajor
    g_edge = torch.Generator().manual_seed(42)
    edge_cases = [
        ("extreme", (torch.randn((16, 1536), generator=g_edge) * 30.0).to(torch.bfloat16).to(DEVICE), None),
        ("neg_gate", torch.cat([-(torch.rand((16, 768), generator=g_edge) * 25.0 + 1.0), torch.randn((16, 768), generator=g_edge) * 10.0], dim=1).to(torch.bfloat16).to(DEVICE), None),
        ("tiny", (torch.randn((16, 1536), generator=g_edge) * 1e-4).to(torch.bfloat16).to(DEVICE), None),
        ("zeros", torch.zeros((16, 1536), dtype=torch.bfloat16, device=DEVICE), None),
        ("scale_ub", (torch.randn((16, 1536), generator=g_edge) * 20.0).to(torch.bfloat16).to(DEVICE), torch.tensor([0.05], dtype=torch.float32, device=DEVICE)),
    ]
    for dtype in (torch.bfloat16, torch.float16):
        nan_group = torch.full((3, 256), torch.nan, dtype=dtype, device=DEVICE)
        edge_cases.extend([
            ("all_nan", nan_group, None),
            ("all_nan_scale_ub", nan_group, torch.tensor([0.05], device=DEVICE)),
        ])
    for ename, ex, eub in edge_cases:
        rq = torch.empty((ex.shape[0], ex.shape[1] // 2), device=DEVICE, dtype=torch.float8_e4m3fn)
        rs = torch.empty((ex.shape[0], ex.shape[1] // 256), device=DEVICE, dtype=torch.float32)
        torch.ops._C.silu_and_mul_per_block_quant(rq, ex, rs, 128, eub, False)
        oq, os_ = moe_fusion.fused_silu_mul_fp8_block_quant(ex, group_size=128, scale_ub=eub, narrow_silu_mul=False)
        bit_diff = int((rq.view(torch.uint8) != oq.view(torch.uint8)).sum().item())
        assert bit_diff == 0 and torch.equal(rs.view(torch.int32), os_.view(torch.int32)), (ename, bit_diff)
    from vllm.model_executor.layers.quantization.utils.fp8_utils import silu_mul_per_token_group_quant_fp8_colmajor as _stock_cm
    x_cm = (torch.randn((128, 1536), generator=g_edge) * 2.0).to(torch.bfloat16).to(DEVICE)
    cm_aq, cm_as = _stock_cm(x_cm, use_ue8m0=False, group_size=128)
    cm_bq, cm_bs = moe_fusion.fused_silu_mul_fp8_block_quant(x_cm, group_size=128, eps=1e-10, is_scale_transposed=True, narrow_silu_mul=True)
    assert torch.equal(cm_aq.view(torch.uint8), cm_bq.view(torch.uint8)), "colmajor FP8 bit mismatch"
    assert torch.equal(cm_as.contiguous().view(torch.int32), cm_bs.T.contiguous().view(torch.int32)), "colmajor scale mismatch"
    # Exhaustive extreme finite BF16/FP16 + all 65,280 finite BF16 patterns (0 NaNs and bit-exact vs BOTH _C and Triton colmajor!)
    bf16_max = torch.finfo(torch.bfloat16).max
    ext_vals = [-bf16_max, -1e20, -200.0, -89.0, -10.0, -1e-40, -0.0, 0.0, 1e-40, 10.0, 89.0, 200.0, 1e20, bf16_max]
    ext_pairs = [(gv, uv) for gv in ext_vals for uv in ext_vals]  # 196 pairs
    ext_x = torch.zeros((256, 256), dtype=torch.bfloat16, device=DEVICE)
    for idx, (gv, uv) in enumerate(ext_pairs):
        ext_x[idx, :128] = gv
        ext_x[idx, 128:] = uv
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    finite_bf16 = all_u16.view(torch.bfloat16)[torch.isfinite(all_u16.view(torch.bfloat16))].to(DEVICE)
    f512 = torch.cat([finite_bf16, torch.zeros(512 * 128 - finite_bf16.numel(), dtype=torch.bfloat16, device=DEVICE)]).view(512, 128)
    x_wide = torch.cat([
        finite_bf16[torch.randint(0, finite_bf16.numel(), (128, 768), generator=g_edge).to(DEVICE)],
        finite_bf16[torch.randint(0, finite_bf16.numel(), (128, 768), generator=g_edge).to(DEVICE)],
    ], dim=1).contiguous()
    fp16_max = torch.finfo(torch.float16).max
    ext16_vals = [-fp16_max, -1e4, -200.0, -10.0, -1e-7, -0.0, 0.0, 1e-7, 10.0, 200.0, 1e4, fp16_max]
    ext16_pairs = [(gv, uv) for gv in ext16_vals for uv in ext16_vals]
    ext16_x = torch.zeros((256, 256), dtype=torch.float16, device=DEVICE)
    for idx, (gv, uv) in enumerate(ext16_pairs):
        ext16_x[idx, :128] = gv
        ext16_x[idx, 128:] = uv
    fp16_patterns = all_u16.view(torch.float16)
    finite_fp16 = fp16_patterns[torch.isfinite(fp16_patterns)]
    finite_fp16 = F.pad(finite_fp16, (0, 512 * 128 - finite_fp16.numel())).view(512, 128).to(DEVICE)
    fp16_random = torch.randn(4096, 1536, generator=g_edge).to(torch.float16)
    fp16_random[:2].zero_()
    fp16_random[:2, :2] = torch.tensor([[-0.7138671875, 2.298828125], [-4.921875, 3.953125]])
    fp16_random[:2, 768:770] = torch.tensor([[0.71435546875, 6.25], [1.591796875, -3.701171875]])
    for sname, sx in [
        ("196_extreme_bf16", ext_x),
        ("all_65280_bf16_u1", torch.cat([f512, torch.ones_like(f512)], dim=1).contiguous()),
        ("all_65280_bf16_self", torch.cat([f512, f512], dim=1).contiguous()),
        ("rand_wide_128x1536", x_wide),
        ("144_extreme_fp16", ext16_x),
        ("all_63488_fp16_u1", torch.cat([finite_fp16, torch.ones_like(finite_fp16)], dim=1)),
        ("all_63488_fp16_self", torch.cat([finite_fp16, finite_fp16], dim=1)),
        ("random_4096x1536_fp16_with_midpoints", fp16_random.to(DEVICE)),
        ("random_4096x1536_bf16", torch.randn(4096, 1536, generator=g_edge).to(DEVICE, torch.bfloat16)),
    ]:
        rq = torch.empty((sx.shape[0], sx.shape[1] // 2), device=DEVICE, dtype=torch.float8_e4m3fn)
        rs = torch.empty((sx.shape[0], sx.shape[1] // 256), device=DEVICE, dtype=torch.float32)
        torch.ops._C.silu_and_mul_per_block_quant(rq, sx, rs, 128, None, False)
        oq, os_ = moe_fusion.fused_silu_mul_fp8_block_quant(sx, group_size=128, narrow_silu_mul=False)
        assert not torch.isnan(oq.float()).any() and not torch.isnan(os_).any(), f"NaN in _C path on {sname}"
        assert torch.equal(rq.view(torch.uint8), oq.view(torch.uint8)), f"_C FP8 mismatch on {sname}"
        assert torch.equal(rs.view(torch.int32), os_.view(torch.int32)), f"_C scale mismatch on {sname}"

        for ue in (False, True):
            crq, crs = _stock_cm(sx, use_ue8m0=ue, eps=1e-10, group_size=128)
            coq, cos_ = moe_fusion.fused_silu_mul_fp8_block_quant(
                sx, group_size=128, eps=1e-10, is_scale_transposed=True, scale_ue8m0=ue, narrow_silu_mul=True
            )
            assert not torch.isnan(coq.float()).any() and not torch.isnan(cos_).any(), f"NaN in colmajor(ue8m0={ue}) on {sname}"
            assert torch.equal(crq.view(torch.uint8), coq.view(torch.uint8)), f"colmajor(ue8m0={ue}) FP8 mismatch on {sname}"
            assert torch.equal(crs.contiguous().view(torch.int32), cos_.T.contiguous().view(torch.int32)), f"colmajor(ue8m0={ue}) scale mismatch on {sname}"
    report["fused_silu_mul_fp8_block_quant"]["edge_cases_bit_exact"] = True
    report["fused_silu_mul_fp8_block_quant"]["colmajor_bit_exact"] = True
    report["fused_silu_mul_fp8_block_quant"]["colmajor_extreme_bf16_bit_exact"] = True
    report["fused_silu_mul_fp8_block_quant"]["extreme_finite_bf16_zero_nan"] = True
    print(f"  [PASS] Kernel 2: scale_rel={max_s_rel:.2e}, deq_cos={min_deq_cos:.6f}, edge_cases=0-bit-diff, extreme_bf16/fp16=0-nan+bit-exact(_C+colmajor+ue8m0), graph=bit-exact")

    # --- Kernel 3: fused_add_rmsnorm_fp8_group_quant ---
    max_s_rel3, min_q_cos3, min_res_cos3, min_bf16_cos3 = 0.0, 1.0, 1.0, 1.0
    for H in [2048, 4096, 7168]:
        for bs in [1, 8, 32, 128]:
            x = torch.randn(bs, H, device=DEVICE, dtype=torch.bfloat16)
            res = torch.randn(bs, H, device=DEVICE, dtype=torch.bfloat16)
            w = torch.randn(H, device=DEVICE, dtype=torch.bfloat16) * 0.5 + 1.0
            out_bf16 = torch.empty_like(x)
            res_c = res.clone()
            oq, os_, res_c = moe_fusion.fused_add_rmsnorm_fp8_group_quant(
                x, res_c, w, eps=1e-6, quant_eps=1e-10, out_bf16=out_bf16
            )
            h_ref = x.float() + res.float()
            y_ref = h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()
            s_ref = y_ref.view(bs, H // 128, 128).abs().amax(dim=-1).clamp(min=1e-10) / 448.0
            y_deq = (oq.float().view(bs, H // 128, 128) * os_.unsqueeze(-1)).view(bs, H)

            max_s_rel3 = max(max_s_rel3, ((os_ - s_ref).abs() / (s_ref + 1e-12)).max().item())
            min_q_cos3 = min(min_q_cos3, F.cosine_similarity(y_deq.flatten(), y_ref.flatten(), dim=0).item())
            min_res_cos3 = min(min_res_cos3, F.cosine_similarity(res_c.float().flatten(), h_ref.to(torch.bfloat16).float().flatten(), dim=0).item())
            min_bf16_cos3 = min(min_bf16_cos3, F.cosine_similarity(out_bf16.float().flatten(), y_ref.flatten(), dim=0).item())

    # MUSA Graph capture + replay bit-exactness test for Kernel 3
    x3 = torch.randn(8, 2048, device=DEVICE, dtype=torch.bfloat16)
    r3 = torch.randn(8, 2048, device=DEVICE, dtype=torch.bfloat16)
    w3 = torch.randn(2048, device=DEVICE, dtype=torch.bfloat16)
    oq3 = torch.empty(8, 2048, device=DEVICE, dtype=torch.float8_e4m3fn)
    os3 = torch.empty(8, 16, device=DEVICE, dtype=torch.float32)
    r3_bak = r3.clone()
    moe_fusion.fused_add_rmsnorm_fp8_group_quant(x3, r3, w3, out_q=oq3, out_s=os3)
    r3.copy_(r3_bak)
    g3 = torch.musa.MUSAGraph()
    with torch.musa.graph(g3):
        moe_fusion.fused_add_rmsnorm_fp8_group_quant(x3, r3, w3, out_q=oq3, out_s=os3)
    x3_new = torch.randn_like(x3)
    r3_new = torch.randn_like(r3)
    x3.copy_(x3_new)
    r3.copy_(r3_new)
    g3.replay()
    torch.musa.synchronize()
    r3_e = r3_new.clone()
    oq3_e, os3_e, r3_e = moe_fusion.fused_add_rmsnorm_fp8_group_quant(x3_new, r3_e, w3)
    assert torch.equal(oq3.view(torch.uint8), oq3_e.view(torch.uint8)) and torch.equal(os3, os3_e) and torch.equal(r3, r3_e)
    assert max_s_rel3 < 5e-4 and min_q_cos3 > 0.999 and min_res_cos3 > 0.99999
    report["fused_add_rmsnorm_fp8_group_quant"] = {
        "status": "PASS",
        "max_scale_rel_err": float(f"{max_s_rel3:.3e}"),
        "min_fp8_dequant_cosine_sim": round(min_q_cos3, 6),
        "min_residual_cosine_sim": round(min_res_cos3, 7),
        "min_bf16_dual_out_cosine_sim": round(min_bf16_cos3, 7),
        "musa_graph_bit_exact": True,
    }
    print(f"  [PASS] Kernel 3: scale_rel={max_s_rel3:.2e}, fp8_cos={min_q_cos3:.6f}, res_cos={min_res_cos3:.7f}, graph=bit-exact")

    # --- Kernel 4: fused_topk_renorm_align ---
    max_w_err4 = 0.0
    for bs in [1, 8, 32, 64, 128, 512]:
        logits = torch.randn(bs, 128, device=DEVICE, dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1)
        tw_pt, ti_pt = torch.topk(probs, k=8, dim=-1)
        tw_pt = tw_pt / tw_pt.sum(dim=-1, keepdim=True)
        sid_ref, eids_ref, ntpp_ref = moe_align_block_size(ti_pt.to(torch.int32), 16, 128)

        tw_o, ti_o, sid_o, eids_o, ntpp_o = moe_fusion.fused_topk_renorm_align(logits, block_size=16)
        assert torch.equal(ti_o, ti_pt.to(torch.int32)), f"TopK IDs mismatch BS={bs}"
        max_w_err4 = max(max_w_err4, (tw_o - tw_pt).abs().max().item())
        assert ntpp_o.item() == ntpp_ref.item()
        assert torch.equal(eids_o, eids_ref)
        pad_val = bs * 8
        nt = ntpp_o.item()
        assert (sid_o[nt:] == pad_val).all()
        assert sorted([v for v in sid_o[:nt].tolist() if v < pad_val]) == list(range(bs * 8))
        slots = sid_o[:nt].view(-1, 16)
        assigned = ti_o.flatten()[slots.clamp(max=pad_val - 1).long()]
        assert torch.all((slots == pad_val) | (assigned == eids_o[:nt // 16, None]))

        # Test expert_map (EP8: 16 local experts)
        emap = torch.full((128,), -1, dtype=torch.int32, device=DEVICE)
        emap[16:32] = torch.arange(16, dtype=torch.int32, device=DEVICE)
        _, _, _, eids_m_o, _ = moe_fusion.fused_topk_renorm_align(logits, block_size=16, expert_map=emap)
        _, eids_m_ref, _ = moe_align_block_size(ti_pt.to(torch.int32), 16, 128, expert_map=emap)
        assert torch.equal(eids_m_o, eids_m_ref), "expert_map mismatch!"

    # MUSA Graph capture + replay check for Kernel 4
    l4 = torch.randn(8, 128, device=DEVICE, dtype=torch.float32)
    bufs4 = moe_fusion.allocate_align_buffers(8, 128, 8, 16, DEVICE)
    moe_fusion.fused_topk_renorm_align(l4, block_size=16, out_buffers=bufs4)
    g4 = torch.musa.MUSAGraph()
    with torch.musa.graph(g4):
        moe_fusion.fused_topk_renorm_align(l4, block_size=16, out_buffers=bufs4)
    l4_new = torch.randn_like(l4)
    l4.copy_(l4_new)
    g4.replay()
    torch.musa.synchronize()
    tw4_e, ti4_e, _, eids4_e, ntpp4_e = moe_fusion.fused_topk_renorm_align(l4_new, block_size=16)
    assert torch.equal(bufs4[0], tw4_e) and torch.equal(bufs4[1], ti4_e)
    assert torch.equal(bufs4[3], eids4_e) and torch.equal(bufs4[4], ntpp4_e)
    assert max_w_err4 < 1e-5
    report["fused_topk_renorm_align"] = {
        "status": "PASS",
        "exact_topk_ids_match": True,
        "exact_ntpp_and_expert_ids_match": True,
        "exact_expert_map_ep8_match": True,
        "max_weight_abs_err": float(f"{max_w_err4:.3e}"),
        "musa_graph_bit_exact": True,
    }
    print(f"  [PASS] Kernel 4: exact IDs/ntpp/eids/expert_map, max_w_err={max_w_err4:.2e}, graph=bit-exact")
    report["fused_topk_softmax_renorm"] = verify_topk(DEVICE)
    report["fused_grouped_topk"] = verify_grouped_topk(DEVICE)
    if torch.musa.device_count() > 1 and torch.musa.current_device() == 0:
        device = torch.device("musa:1")
        report["musa:1_from_device_0"] = {
            "topk": verify_topk(device),
            "grouped_topk": verify_grouped_topk(device),
        }
        assert torch.musa.current_device() == 0
    return report


def run_benchmarks() -> dict:
    print("\n=== [2/2] Eager & MUSA Graph Latency / Bandwidth Benchmarks ===")
    results = {
        "kernel1_fused_moe_weighted_sum": [],
        "kernel2_fused_silu_mul_fp8_block_quant": [],
        "kernel3_fused_add_rmsnorm_fp8_group_quant": [],
        "kernel4_fused_topk_renorm_align": [],
    }

    # --- Kernel 1 ---
    print("\n--- Kernel 1: fused_moe_weighted_sum (top_k=8, BF16) ---")
    for H in [2048, 4096, 7168]:
        for bs in [1, 8, 32, 64, 128, 512]:
            x = torch.randn(bs, 8, H, device=DEVICE, dtype=torch.bfloat16)
            w = torch.softmax(torch.randn(bs, 8, device=DEVICE, dtype=torch.float32), dim=-1)
            out = torch.empty(bs, H, device=DEVICE, dtype=torch.bfloat16)
            bytes_u = bs * 8 * H * 2 + bs * H * 2
            bytes_w = bytes_u + bs * 8 * 4

            g_tsum = bench_graph(lambda: torch.sum(x, dim=1, out=out))
            g_twsum = bench_graph(lambda: torch.sum(x * w.to(torch.bfloat16).unsqueeze(-1), dim=1, out=out))
            g_vfast = bench_graph(lambda: maybe_fast_moe_sum(x, out))
            g_our_u = bench_graph(lambda: moe_fusion.fused_moe_weighted_sum(x, out=out))
            g_our_w = bench_graph(lambda: moe_fusion.fused_moe_weighted_sum(x, out=out, weights=w))

            e_twsum = bench_eager(lambda: torch.sum(x * w.to(torch.bfloat16).unsqueeze(-1), dim=1, out=out))
            e_our_w = bench_eager(lambda: moe_fusion.fused_moe_weighted_sum(x, out=out, weights=w))

            bw_g_w = bytes_w / (g_our_w * 1e-6) / 1e9
            bw_g_u = bytes_u / (g_our_u * 1e-6) / 1e9
            row = {
                "H": H, "BS": bs, "top_k": 8,
                "graph_us": {
                    "torch_sum": round(g_tsum, 2),
                    "torch_weighted_sum": round(g_twsum, 2),
                    "vllm_musa_fast_sum": round(g_vfast, 2),
                    "ours_unweighted": round(g_our_u, 2),
                    "ours_weighted": round(g_our_w, 2),
                },
                "eager_us": {
                    "torch_weighted_sum": round(e_twsum, 2),
                    "ours_weighted": round(e_our_w, 2),
                },
                "speedup_graph_vs_torch_wsum": round(g_twsum / g_our_w, 2),
                "speedup_graph_vs_torch_sum": round(g_tsum / g_our_u, 2),
                "speedup_graph_vs_vllm_fast": round(g_vfast / g_our_u, 2),
                "speedup_eager_vs_torch_wsum": round(e_twsum / e_our_w, 2),
                "bw_gbps_weighted": round(bw_g_w, 1),
                "bw_gbps_unweighted": round(bw_g_u, 1),
            }
            results["kernel1_fused_moe_weighted_sum"].append(row)
            print(
                f"  H={H} BS={bs:3d} | G: tsum={g_tsum:5.2f} twsum={g_twsum:6.2f} vfast={g_vfast:5.2f} "
                f"our_u={g_our_u:5.2f} our_w={g_our_w:5.2f}us ({g_twsum/g_our_w:.2f}x wsum, {g_tsum/g_our_u:.2f}x sum, {bw_g_w:6.1f} GB/s) "
                f"| E: {e_twsum:5.1f}->{e_our_w:5.1f}us ({e_twsum/e_our_w:.2f}x)"
            )

    # --- Kernel 2 ---
    print("\n--- Kernel 2: fused_silu_mul_fp8_block_quant (1x128 FP8 E4M3) ---")
    for N in [768, 1536, 2048]:
        for M in [8, 64, 256, 512, 1024, 4096]:
            x = torch.randn(M, 2 * N, device=DEVICE, dtype=torch.bfloat16)
            out_q = torch.empty(M, N, device=DEVICE, dtype=torch.float8_e4m3fn)
            out_s = torch.empty(M, N // 128, device=DEVICE, dtype=torch.float32)
            bytes_rw = M * 2 * N * 2 + M * N * 1 + M * (N // 128) * 4

            g_c = bench_graph(lambda: torch.ops._C.silu_and_mul_per_block_quant(out_q, x, out_s, 128, None, False))
            g_v2 = bench_graph(lambda: per_token_group_quant_8bit(x, out_q, out_s, 128, 1e-10, -448.0, 448.0, False, True))
            g_ours = bench_graph(lambda: moe_fusion.fused_silu_mul_fp8_block_quant(x, out_q=out_q, out_s=out_s))

            e_c = bench_eager(lambda: torch.ops._C.silu_and_mul_per_block_quant(out_q, x, out_s, 128, None, False))
            e_ours = bench_eager(lambda: moe_fusion.fused_silu_mul_fp8_block_quant(x, out_q=out_q, out_s=out_s))

            bw_g = bytes_rw / (g_ours * 1e-6) / 1e9
            row = {
                "N": N, "M": M, "group_size": 128,
                "graph_us": {
                    "vllm_C_per_block_quant": round(g_c, 2),
                    "vllm_musa_jit_quant_v2": round(g_v2, 2),
                    "ours": round(g_ours, 2),
                },
                "eager_us": {
                    "vllm_C_per_block_quant": round(e_c, 2),
                    "ours": round(e_ours, 2),
                },
                "speedup_graph_vs_C": round(g_c / g_ours, 2),
                "speedup_graph_vs_jit_v2": round(g_v2 / g_ours, 2),
                "speedup_eager_vs_C": round(e_c / e_ours, 2),
                "bw_gbps": round(bw_g, 1),
            }
            results["kernel2_fused_silu_mul_fp8_block_quant"].append(row)
            print(
                f"  N={N:4d} M={M:4d} | G: _C={g_c:7.2f} jit_v2={g_v2:5.2f} ours={g_ours:5.2f}us "
                f"({g_c/g_ours:5.2f}x vs _C, {g_v2/g_ours:.2f}x vs jit_v2, {bw_g:6.1f} GB/s) "
                f"| E: {e_c:6.1f}->{e_ours:5.1f}us ({e_c/e_ours:.2f}x)"
            )

    # --- Kernel 3 ---
    print("\n--- Kernel 3: fused_add_rmsnorm_fp8_group_quant (Add + RMSNorm + 1x128 FP8) ---")
    for H in [2048, 4096, 7168]:
        for bs in [1, 8, 32, 64, 128, 512]:
            x = torch.randn(bs, H, device=DEVICE, dtype=torch.bfloat16)
            res = torch.randn(bs, H, device=DEVICE, dtype=torch.bfloat16)
            w = torch.ones(H, device=DEVICE, dtype=torch.bfloat16)
            out_q = torch.empty(bs, H, device=DEVICE, dtype=torch.float8_e4m3fn)
            out_s = torch.empty(bs, H // 128, device=DEVICE, dtype=torch.float32)
            out_bf16 = torch.empty(bs, H, device=DEVICE, dtype=torch.bfloat16)
            bytes_rw = bs * H * (2 + 2 + 2 + 1) + H * 2 + bs * (H // 128) * 4

            def unfused_jit():
                fused_add_rmsnorm(x, res, w, 1e-6)
                per_token_group_quant_8bit(x, out_q, out_s, 128, 1e-10, -448.0, 448.0, False, False)

            def unfused_c():
                torch.ops._C.fused_add_rms_norm(x, res, w, 1e-6)
                per_token_group_quant_8bit(x, out_q, out_s, 128, 1e-10, -448.0, 448.0, False, False)

            g_uj = bench_graph(unfused_jit)
            g_uc = bench_graph(unfused_c)
            g_ours = bench_graph(lambda: moe_fusion.fused_add_rmsnorm_fp8_group_quant(x, res, w, out_q=out_q, out_s=out_s))
            g_dual = bench_graph(lambda: moe_fusion.fused_add_rmsnorm_fp8_group_quant(x, res, w, out_q=out_q, out_s=out_s, out_bf16=out_bf16))

            e_uj = bench_eager(unfused_jit)
            e_ours = bench_eager(lambda: moe_fusion.fused_add_rmsnorm_fp8_group_quant(x, res, w, out_q=out_q, out_s=out_s))

            bw_g = bytes_rw / (g_ours * 1e-6) / 1e9
            row = {
                "H": H, "BS": bs,
                "graph_us": {
                    "unfused_jit_norm_plus_quant": round(g_uj, 2),
                    "unfused_C_norm_plus_quant": round(g_uc, 2),
                    "ours_fp8_only": round(g_ours, 2),
                    "ours_fp8_plus_bf16_dual": round(g_dual, 2),
                },
                "eager_us": {
                    "unfused_jit_norm_plus_quant": round(e_uj, 2),
                    "ours_fp8_only": round(e_ours, 2),
                },
                "speedup_graph_vs_jit_unfused": round(g_uj / g_ours, 2),
                "speedup_graph_vs_C_unfused": round(g_uc / g_ours, 2),
                "speedup_eager_vs_jit_unfused": round(e_uj / e_ours, 2),
                "bw_gbps": round(bw_g, 1),
            }
            results["kernel3_fused_add_rmsnorm_fp8_group_quant"].append(row)
            print(
                f"  H={H} BS={bs:3d} | G: jit_2k={g_uj:5.2f} _C_2k={g_uc:5.2f} ours={g_ours:5.2f} dual={g_dual:5.2f}us "
                f"({g_uj/g_ours:.2f}x vs jit, {g_uc/g_ours:.2f}x vs _C, {bw_g:6.1f} GB/s) "
                f"| E: {e_uj:5.1f}->{e_ours:5.1f}us ({e_uj/e_ours:.2f}x)"
            )

    # --- Kernel 4 ---
    print("\n--- Kernel 4: fused_topk_renorm_align (E=128, K=8, block_size=16) ---")
    for bs in [1, 8, 32, 64, 128, 512]:
        logits = torch.randn(bs, 128, device=DEVICE, dtype=torch.float32)
        tw = torch.empty(bs, 8, device=DEVICE, dtype=torch.float32)
        ti = torch.empty(bs, 8, device=DEVICE, dtype=torch.int32)
        bufs = moe_fusion.allocate_align_buffers(bs, 128, 8, 16, DEVICE)
        bytes_rw = bs * 128 * 4 + bs * 8 * 8 + bufs[2].numel() * 4 + bufs[3].numel() * 4

        def base_both():
            musa_topk.topk_softmax(tw, ti, logits, renormalize=True)
            moe_align_block_size(ti, 16, 128)

        g_b_topk = bench_graph(lambda: musa_topk.topk_softmax(tw, ti, logits, renormalize=True))
        g_b_both = bench_graph(base_both)
        g_o_topk = bench_graph(lambda: moe_fusion.fused_topk_softmax_renorm(logits, topk_weights=tw, topk_ids=ti))
        g_o_fused = bench_graph(lambda: moe_fusion.fused_topk_renorm_align(logits, block_size=16, out_buffers=bufs))

        e_b_both = bench_eager(base_both)
        e_o_fused = bench_eager(lambda: moe_fusion.fused_topk_renorm_align(logits, block_size=16, out_buffers=bufs))

        bw_g = bytes_rw / (g_o_fused * 1e-6) / 1e9
        row = {
            "BS": bs, "E": 128, "top_k": 8, "block_size": 16,
            "graph_us": {
                "vllm_musa_topk_only": round(g_b_topk, 2),
                "vllm_musa_topk_plus_align": round(g_b_both, 2),
                "ours_topk_only": round(g_o_topk, 2),
                "ours_fused_topk_align": round(g_o_fused, 2),
            },
            "eager_us": {
                "vllm_musa_topk_plus_align": round(e_b_both, 2),
                "ours_fused_topk_align": round(e_o_fused, 2),
            },
            "speedup_graph_topk_only": round(g_b_topk / g_o_topk, 2),
            "speedup_graph_fused_vs_both": round(g_b_both / g_o_fused, 2),
            "speedup_eager_fused_vs_both": round(e_b_both / e_o_fused, 2),
            "bw_gbps": round(bw_g, 1),
        }
        results["kernel4_fused_topk_renorm_align"].append(row)
        print(
            f"  BS={bs:3d} | G: base_tk={g_b_topk:5.2f} our_tk={g_o_topk:5.2f} ({g_b_topk/g_o_topk:.2f}x) "
            f"| base_tk+al={g_b_both:5.2f} our_fused={g_o_fused:5.2f}us ({g_b_both/g_o_fused:.2f}x) "
            f"| E: {e_b_both:5.1f}->{e_o_fused:5.1f}us ({e_b_both/e_o_fused:.2f}x)"
        )

    return results


def compute_layer_budget_projection(bench_res: dict) -> dict:
    # Qwen3-30B-A3B-FP8: 48 layers, H=2048, moe_inter=768, E=128, top_k=8
    proj = {}
    for bs in [8, 32, 128]:
        k1 = next(r for r in bench_res["kernel1_fused_moe_weighted_sum"] if r["H"] == 2048 and r["BS"] == bs)
        m_act = min(bs * 8, 4096)  # active expert rows = BS * top_k
        k2 = next(r for r in bench_res["kernel2_fused_silu_mul_fp8_block_quant"] if r["N"] == 768 and r["M"] == m_act)
        k3 = next(r for r in bench_res["kernel3_fused_add_rmsnorm_fp8_group_quant"] if r["H"] == 2048 and r["BS"] == bs)
        k4 = next(r for r in bench_res["kernel4_fused_topk_renorm_align"] if r["BS"] == bs)

        # Per layer: 1x MoE weighted sum + 1x SiLU+Mul+FP8 + 2x (Add+RMSNorm+FP8) + 1x TopK+Align
        base_layer_us = (
            k1["graph_us"]["torch_sum"]
            + k2["graph_us"]["vllm_C_per_block_quant"]
            + 2.0 * k3["graph_us"]["unfused_C_norm_plus_quant"]
            + k4["graph_us"]["vllm_musa_topk_plus_align"]
        )
        base_jit_layer_us = (
            k1["graph_us"]["torch_sum"]
            + k2["graph_us"]["vllm_C_per_block_quant"]
            + 2.0 * k3["graph_us"]["unfused_jit_norm_plus_quant"]
            + k4["graph_us"]["vllm_musa_topk_plus_align"]
        )
        ours_layer_us = (
            k1["graph_us"]["ours_unweighted"]
            + k2["graph_us"]["ours"]
            + 2.0 * k3["graph_us"]["ours_fp8_only"]
            + k4["graph_us"]["ours_fused_topk_align"]
        )
        saved_layer_us = base_layer_us - ours_layer_us
        proj[f"BS={bs}"] = {
            "base_glue_us_per_layer": round(base_layer_us, 2),
            "base_jit_norm_glue_us_per_layer": round(base_jit_layer_us, 2),
            "ours_glue_us_per_layer": round(ours_layer_us, 2),
            "saved_us_per_layer": round(saved_layer_us, 2),
            "saved_ms_per_48L_step": round(saved_layer_us * 48 / 1000.0, 3),
            "glue_speedup_vs_mupti_baseline": round(base_layer_us / ours_layer_us, 2),
        }
    return proj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Skip latency benchmarks")
    parser.add_argument("--save-results", action="store_true", help=f"Write JSON to {RESULTS_PATH}")
    parser.add_argument("--out", type=Path, help="Write JSON to this path")
    args = parser.parse_args()
    moe_fusion.prewarm()
    props = torch.musa.get_device_properties(0)
    verification = verify_all()
    payload = {
        "metadata": {
            "track": "Track 1 - S5000 MoE Decode Fusion Kernels",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": props.name,
            "arch": f"mp_{props.major}{props.minor}",
            "mp_count": props.multi_processor_count,
            "l2_cache_mb": round(props.L2_cache_size / (1024 * 1024), 1),
            "torch_version": torch.__version__,
            "torch_musa_version": torch_musa.__version__,
            "compiler": "mcc 5.2.0 (--offload-arch=mp_31) + TVM FFI",
            "module_path": str(Path(moe_fusion.__file__).resolve()),
        },
        "verification": verification,
    }

    if not args.verify_only:
        benchmarks = run_benchmarks()
        projection = compute_layer_budget_projection(benchmarks)
        payload["benchmarks"] = benchmarks
        payload["qwen3_30b_a3b_48L_glue_projection"] = projection
        print("48-Layer Qwen3-30B-A3B-FP8 Glue Projection (MUSA Graph):")
        for k, v in projection.items():
            bg, og = v["base_glue_us_per_layer"], v["ours_glue_us_per_layer"]
            sp, sv = v["glue_speedup_vs_mupti_baseline"], v["saved_ms_per_48L_step"]
            print(f"  {k}: {bg}us -> {og}us/layer ({sp}x, saves {sv} ms/step across 48L)")

    out = args.out if args.out is not None else RESULTS_PATH if args.save_results else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\n=== Saved results to {out} ===")


if __name__ == "__main__":
    main()
