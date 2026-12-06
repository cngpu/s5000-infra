#!/usr/bin/env python3
"""End-to-end verification & strict alternating A/B benchmark for MP31 Blockwise FP8 GEMM release.

Covers all 12 19B Transformer FP8 training GEMMs (8 Mode A + 4 Mode B):
  1. Exhaustive accuracy & edge-case suite (unaligned 1793x1345, K=128/1664/2176, true zero blocks,
     1e-18 scale-underflow cliff, alpha/beta generality, TN/NT/NN, FP32/BF16, real 12 19B-Layer shapes)
  2. 100x continuous async stress test on BOTH Mode A and Mode B
  3. Strict alternating A/B benchmark (realistic signed randn*0.5, 128 MiB L2 flush, median of 12)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import mate
from fp8_blockwise_mp31 import gemm_fp8_blockwise_1x128x128, gemm_fp8_wgrad_1x1x128

MODE_A_SHAPES = [
    ("FF0_fwd", 49280, 28672,  5376, "fwd"),
    ("FF2_fwd", 49280,  5376, 14336, "fwd"),
    ("QKV_fwd", 49280, 21504,  5376, "fwd"),
    ("OUT_fwd", 49280,  7168,  5376, "fwd"),
    ("FF0_dX",  49280,  5376, 28672, "dX"),
    ("FF2_dX",  49280, 14336,  5376, "dX"),
    ("QKV_dX",  49280,  5376, 21504, "dX"),
    ("OUT_dX",  49280,  5376,  7168, "dX"),
]

MODE_B_SHAPES = [
    ("FF0_dW",  28672,  5376, 49280),
    ("FF2_dW",   5376, 14336, 49280),
    ("QKV_dW",  21504,  5376, 49280),
    ("OUT_dW",   5376,  7168, 49280),
]


def run_accuracy_suite():
    print("============================================================", flush=True)
    print("1. EXHAUSTIVE ACCURACY & EDGE-CASE SUITE (MODE A + MODE B)", flush=True)
    print("============================================================", flush=True)
    torch.manual_seed(123)

    # (a) Mode A edge cases
    for (M, N, K) in [(1793, 1344, 1024), (3840, 2560, 1536), (2432, 2048, 128), (2432, 2048, 1664)]:
        kt = K // 128
        nb = (N + 127) // 128
        A = (torch.randn(M, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_nt = (torch.randn(N, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_nn = B_nt.t().contiguous()
        sA = torch.empty(M, kt, device="musa", dtype=torch.float32).uniform_(0.1, 2.0)
        sB = torch.empty(nb, kt, device="musa", dtype=torch.float32).uniform_(0.1, 2.0)
        if kt >= 4:
            sA[17, 2] = 0.0; A[17, 2*128:3*128] = 0
            sB[1, 3] = 0.0;  B_nt[128:256, 3*128:4*128] = 0; B_nn[3*128:4*128, 128:256] = 0
        else:
            sB[1, 0] = 0.0;  B_nt[128:256, 0:128] = 0; B_nn[0:128, 128:256] = 0
        A_deq = (A.float().view(M, kt, 128) * sA.unsqueeze(-1)).view(M, K)
        B_pad = torch.zeros(nb * 128, K, device="musa", dtype=torch.float32)
        B_pad[:N] = B_nt.float()
        B_deq = (B_pad.view(nb, 128, kt, 128) * sB[:, None, :, None]).view(nb * 128, K)[:N]
        ref0 = (A_deq @ B_deq.t()) * 1.25
        C_init_bf = torch.randn(M, N, device="musa", dtype=torch.bfloat16) * 0.5
        C_init_f32 = C_init_bf.float().clone()

        for layout, Bt in [("nt", B_nt), ("nn", B_nn)]:
            o_bf = gemm_fp8_blockwise_1x128x128(A, Bt, sA, sB, layout=layout, alpha=1.25, beta=0.0, out_dtype=torch.bfloat16)
            o_b1 = C_init_bf.clone()
            gemm_fp8_blockwise_1x128x128(A, Bt, sA, sB, out=o_b1, layout=layout, alpha=1.25, beta=0.75, out_dtype=torch.bfloat16)
            o_f32 = C_init_f32.clone()
            gemm_fp8_blockwise_1x128x128(A, Bt, sA, sB, out=o_f32, layout=layout, alpha=1.25, beta=0.75, out_dtype=torch.float32)
            o_0sp = gemm_fp8_blockwise_1x128x128(A, Bt, sA, sB, layout=layout, alpha=1.25, beta=0.0, out_dtype=torch.bfloat16, zero_spill_only=True)
            torch.musa.synchronize()
            r_bf = (o_bf.float() - ref0).norm().item() / ref0.norm().item()
            r_b1 = (o_b1.float() - (ref0 + 0.75 * C_init_bf.float())).norm().item() / (ref0 + 0.75 * C_init_bf.float()).norm().item()
            r_f32 = (o_f32 - (ref0 + 0.75 * C_init_f32)).norm().item() / (ref0 + 0.75 * C_init_f32).norm().item()
            r_0sp = (o_0sp.float() - ref0).norm().item() / ref0.norm().item()
            print(f"  [ModeA Edge M={M} N={N} K={K} {layout}] bf16={r_bf:.6f} bf16_b1={r_b1:.6f} fp32_b1={r_f32:.6f} 512t={r_0sp:.6f}", flush=True)
            assert r_bf < 0.005 and r_b1 < 0.005 and r_f32 < 0.0005 and r_0sp < 0.005

    # (b) Mode A 1e-18 scale-underflow cliff test
    M, N, K = 1024, 1024, 512
    kt = K // 128
    A = (torch.randn(M, K, device="musa") * 10.0).to(torch.float8_e4m3fn)
    B = (torch.randn(N, K, device="musa") * 10.0).to(torch.float8_e4m3fn)
    sA = torch.full((M, kt), 1e-9, device="musa", dtype=torch.float32)
    sB = torch.full((N // 128, kt), 1e-9, device="musa", dtype=torch.float32)
    alpha_up = 1e18
    A_deq = (A.float().view(M, kt, 128) * sA.unsqueeze(-1)).view(M, K)
    B_deq = (B.float().view(N // 128, 128, kt, 128) * sB[:, None, :, None]).view(N, K)
    ref_u = (A_deq.double() @ B_deq.double().t() * alpha_up).float()
    o_ours = gemm_fp8_blockwise_1x128x128(A, B, sA, sB, layout="nt", alpha=alpha_up, out_dtype=torch.bfloat16)
    o_mudnn_raw = torch.empty(M, N, device="musa", dtype=torch.bfloat16)
    mate.gemm.gemm_fp8_nt_groupwise(A, B, sA, sB, out=o_mudnn_raw, scale_granularity_mnk=(1,128,128), backend="mudnn")
    torch.musa.synchronize()
    rel_ours_u = (o_ours.float() - ref_u).norm().item() / ref_u.norm().item()
    print(f"  [ModeA Underflow 1e-18] ours(alpha=1e18) rel={rel_ours_u:.6f} | mudnn(raw) max={o_mudnn_raw.float().abs().max().item():.3e}", flush=True)
    assert rel_ours_u < 0.005

    # (c) Mode B edge cases: unaligned 1793x1345, aligned non-256 1792x1344, K=128 true zero blocks, Split-Tail rem=24 odd K=2176, TN/NT, FP32/BF16
    for (M, N, K) in [(1793, 1345, 384), (1792, 1344, 512), (2432, 2048, 128), (3584, 1536, 2176)]:
        kt = K // 128
        A_tn = (torch.randn(K, M, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_tn = (torch.randn(K, N, device="musa") * 0.5).to(torch.float8_e4m3fn)
        A_nt = A_tn.t().contiguous()
        B_nt = B_tn.t().contiguous()
        sA = torch.empty(kt, M, device="musa", dtype=torch.float32).uniform_(0.1, 2.0)
        sB = torch.empty(kt, N, device="musa", dtype=torch.float32).uniform_(0.1, 2.0)
        sA[0, 17] = 0.0; A_tn[0:128, 17] = 0; A_nt[17, 0:128] = 0
        sB[kt - 1, 23] = 0.0; B_tn[(kt-1)*128:kt*128, 23] = 0; B_nt[23, (kt-1)*128:kt*128] = 0
        A_d = (A_tn.float().view(kt, 128, M) * sA.unsqueeze(1)).view(K, M)
        B_d = (B_tn.float().view(kt, 128, N) * sB.unsqueeze(1)).view(K, N)
        ref0 = (A_d.t() @ B_d) * 1.25
        C_init = torch.randn(M, N, device="musa", dtype=torch.float32) * 0.5
        C_init_bf = C_init.to(torch.bfloat16)

        o_b0 = gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, layout="tn", alpha=1.25, beta=0.0, out_dtype=torch.float32)
        o_b1 = C_init.clone()
        gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, out=o_b1, layout="tn", alpha=1.25, beta=1.0, out_dtype=torch.float32)
        o_bg = C_init.clone()
        gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, out=o_bg, layout="tn", alpha=1.25, beta=0.37, out_dtype=torch.float32)
        o_bf = C_init_bf.clone()
        gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, out=o_bf, layout="tn", alpha=1.25, beta=0.75, out_dtype=torch.bfloat16)
        o_nt = gemm_fp8_wgrad_1x1x128(A_nt, B_nt, sA, sB, layout="nt", alpha=1.25, beta=0.0, out_dtype=torch.bfloat16)
        torch.musa.synchronize()
        r0 = (o_b0 - ref0).norm().item() / ref0.norm().item()
        r1 = (o_b1 - (ref0 + C_init)).norm().item() / (ref0 + C_init).norm().item()
        rg = (o_bg - (ref0 + 0.37 * C_init)).norm().item() / (ref0 + 0.37 * C_init).norm().item()
        rbf = (o_bf.float() - (ref0 + 0.75 * C_init_bf.float())).norm().item() / (ref0 + 0.75 * C_init_bf.float()).norm().item()
        rnt = (o_nt.float() - ref0).norm().item() / ref0.norm().item()
        print(f"  [ModeB Edge M={M} N={N} K={K}] tn_b0={r0:.6f} tn_b1={r1:.6f} tn_b037={rg:.6f} tn_bf16={rbf:.6f} nt_bf16={rnt:.6f}", flush=True)
        assert r0 < 2e-4 and r1 < 2e-4 and rg < 2e-4 and rbf < 0.005 and rnt < 0.005

    # Mode B 1e-18 scale-underflow cliff
    M, N, K = 1024, 1024, 512
    kt = K // 128
    A_tn = (torch.randn(K, M, device="musa") * 10.0).to(torch.float8_e4m3fn)
    B_tn = (torch.randn(K, N, device="musa") * 10.0).to(torch.float8_e4m3fn)
    sA = torch.full((kt, M), 1e-9, device="musa", dtype=torch.float32)
    sB = torch.full((kt, N), 1e-9, device="musa", dtype=torch.float32)
    A_d = (A_tn.float().view(kt, 128, M) * sA.unsqueeze(1)).view(K, M)
    B_d = (B_tn.float().view(kt, 128, N) * sB.unsqueeze(1)).view(K, N)
    ref_bu = (A_d.double().t() @ B_d.double() * 1e18).float()
    o_bu = gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, layout="tn", alpha=1e18, beta=0.0, out_dtype=torch.float32)
    torch.musa.synchronize()
    rel_bu = (o_bu - ref_bu).norm().item() / ref_bu.norm().item()
    print(f"  [ModeB Underflow 1e-18] ours(alpha=1e18) rel={rel_bu:.6f}", flush=True)
    assert rel_bu < 2e-4

    # (d) Real 8 19B-Layer Mode A shapes vs mudnn
    print("  [Mode A Real 19B-Layer 8-shape check vs mudnn]", flush=True)
    for sname, M, N, K, kind in MODE_A_SHAPES:
        kt = K // 128
        A = (torch.randn(M, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_nt = (torch.randn(N, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_nn = B_nt.t().contiguous()
        sA = torch.empty(M, kt, device="musa", dtype=torch.float32).uniform_(0.2, 1.5)
        sB = torch.empty(N // 128, kt, device="musa", dtype=torch.float32).uniform_(0.2, 1.5)
        out_mu = torch.empty(M, N, device="musa", dtype=torch.bfloat16)
        mate.gemm.gemm_fp8_nt_groupwise(A, B_nt, sA, sB, out=out_mu, scale_granularity_mnk=(1,128,128), backend="mudnn")
        out_nt = gemm_fp8_blockwise_1x128x128(A, B_nt, sA, sB, layout="nt")
        out_nn = gemm_fp8_blockwise_1x128x128(A, B_nn, sA, sB, layout="nn")
        torch.musa.synchronize()
        rel_nt = (out_nt.float() - out_mu.float()).norm().item() / out_mu.float().norm().item()
        rel_nn = (out_nn.float() - out_mu.float()).norm().item() / out_mu.float().norm().item()
        print(f"    {sname:7s} ({M}x{N}x{K}): NT_vs_mudnn={rel_nt:.6f}  NN_vs_mudnn={rel_nn:.6f}", flush=True)
        assert rel_nt < 0.002 and rel_nn < 0.002
        del A, B_nt, B_nn, sA, sB, out_mu, out_nt, out_nn
        torch.musa.empty_cache()

    # (e) Real 4 19B-Layer Mode B shapes vs official .mubin (b1 +=, b0, BF16)
    print("  [Mode B Real 19B-Layer 4-shape Wgrad check vs official .mubin]", flush=True)
    for sname, M, N, K in MODE_B_SHAPES:
        kt = K // 128
        A_tn = (torch.randn(K, M, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_tn = (torch.randn(K, N, device="musa") * 0.5).to(torch.float8_e4m3fn)
        sA_km = torch.empty(kt, M, device="musa", dtype=torch.float32).uniform_(0.2, 1.5)
        sB_km = torch.empty(kt, N, device="musa", dtype=torch.float32).uniform_(0.2, 1.5)
        C_init = torch.randn(M, N, device="musa", dtype=torch.float32) * 0.5
        out_b1 = C_init.clone()
        gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA_km, sB_km, out=out_b1, layout="tn", alpha=1.0, beta=1.0, out_dtype=torch.float32)
        out_b0 = gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA_km, sB_km, layout="tn", alpha=1.0, beta=0.0, out_dtype=torch.float32)
        out_bf = gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA_km, sB_km, layout="tn", alpha=1.0, beta=0.0, out_dtype=torch.bfloat16)
        out_mubin = C_init.clone().unsqueeze(0)
        tokens = torch.tensor([K], device="musa", dtype=torch.int32)
        mate.gemm.ragged_k_moe_gemm_8bit_mubin((A_tn, sA_km), (B_tn, sB_km), tokens, (1, 1, 128), out_mubin)
        torch.musa.synchronize()
        ref_b1 = out_mubin[0]
        ref_b0 = ref_b1 - C_init
        rel_b1 = (out_b1 - ref_b1).norm().item() / ref_b1.norm().item()
        rel_b0 = (out_b0 - ref_b0).norm().item() / ref_b0.norm().item()
        rel_bf = (out_bf.float() - ref_b0).norm().item() / ref_b0.norm().item()
        print(f"    {sname:7s} ({M}x{N}x{K}): b1_vs_mubin={rel_b1:.6f}  b0_vs_mubin={rel_b0:.6f}  bf16_vs_mubin={rel_bf:.6f}", flush=True)
        assert rel_b1 < 0.001 and rel_b0 < 0.001 and rel_bf < 0.005
        del A_tn, B_tn, sA_km, sB_km, C_init, out_b1, out_b0, out_bf, out_mubin
        torch.musa.empty_cache()


def run_stress_test():
    print("\n============================================================", flush=True)
    print("2. ASYNC CONTINUOUS STRESS TEST (100x Mode A + 100x Mode B)", flush=True)
    print("============================================================", flush=True)
    M, N, K = 49280, 5376, 14336
    kt = K // 128
    A = (torch.randn(M, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
    B_nt = (torch.randn(N, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
    B_nn = B_nt.t().contiguous()
    sA = torch.empty(M, kt, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
    sB = torch.empty(N // 128, kt, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
    C = torch.empty(M, N, device="musa", dtype=torch.bfloat16)
    for i in range(100):
        gemm_fp8_blockwise_1x128x128(A, B_nt if (i % 2 == 0) else B_nn, sA, sB, out=C, layout="nt" if (i % 2 == 0) else "nn")
    torch.musa.synchronize()
    assert not torch.isnan(C.float()).any()
    print("  Mode A 100x async stress: PASS (0 NaN, 0 errors)", flush=True)
    del A, B_nt, B_nn, sA, sB, C
    torch.musa.empty_cache()

    M, N, K = 3584, 1536, 2176
    kt = K // 128
    A_tn = (torch.randn(K, M, device="musa") * 0.5).to(torch.float8_e4m3fn)
    B_tn = (torch.randn(K, N, device="musa") * 0.5).to(torch.float8_e4m3fn)
    sA = torch.empty(kt, M, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
    sB = torch.empty(kt, N, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    ref0 = gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, layout="tn", alpha=1.0, beta=0.0, out_dtype=torch.float32)
    for i in range(100):
        gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA, sB, out=C, layout="tn", alpha=1.0, beta=0.0 if (i == 0) else 1.0, out_dtype=torch.float32)
    torch.musa.synchronize()
    rel = (C - 100.0 * ref0).norm().item() / (100.0 * ref0).norm().item()
    assert not torch.isnan(C).any() and rel < 1e-4, f"Mode B 100x stress rel={rel}"
    print(f"  Mode B 100x async stress (Split-Tail + odd K): PASS (0 NaN, rel={rel:.6f})", flush=True)
    del A_tn, B_tn, sA, sB, C, ref0
    torch.musa.empty_cache()


def run_benchmark_12shapes():
    print("\n============================================================", flush=True)
    print("3. STRICT ALTERNATING A/B BENCHMARK — ALL 12 19B-Layer SHAPES", flush=True)
    print("   (Realistic signed randn*0.5, 128 MiB L2 flush, median of 12)", flush=True)
    print("============================================================", flush=True)
    l2 = torch.empty(128 * 1024 * 1024 // 4, device="musa", dtype=torch.float32)

    def bench_pair(fns, warmup=3, iters=12):
        for _ in range(warmup):
            for fn in fns:
                l2.zero_(); fn()
        torch.musa.synchronize()
        res = [[] for _ in fns]
        for _ in range(iters):
            for idx, fn in enumerate(fns):
                l2.zero_()
                e0 = torch.musa.Event(enable_timing=True)
                e1 = torch.musa.Event(enable_timing=True)
                e0.record(); fn(); e1.record()
                torch.musa.synchronize()
                res[idx].append(e0.elapsed_time(e1))
        return [sorted(r)[len(r) // 2] for r in res]

    print("\n--- Mode A (1, 128, 128): Fwd (NT) + dX (Native NN) vs mudnn ---", flush=True)
    print(f"{'Shape':8s} {'M x N x K':20s} | {'mudnn raw':>14s} | {'mudnn E2E*':>14s} | {'Ours 19B-Layer':>14s} | {'19B-Layer%':>7s} {'NT%':>6s} {'NN%':>6s} {'vsE2E*':>7s}", flush=True)
    tot_base_raw_ms = 0.0
    tot_base_e2e_ms = 0.0
    tot_ours_b1_ms = 0.0
    tot_ours_b0_ms = 0.0
    tot_flops = 0.0
    mode_a_layer12_pcts, mode_a_nt_pcts, mode_a_nn_pcts = [], [], []
    mode_a_raw_ms = mode_a_e2e_ms = mode_a_our_ms = mode_a_flops = 0.0

    for sname, M, N, K, kind in MODE_A_SHAPES:
        kt = K // 128
        A = (torch.randn(M, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_nt = (torch.randn(N, K, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_nn = B_nt.t().contiguous()
        sA = torch.empty(M, kt, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
        sB = torch.empty(N // 128, kt, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
        C = torch.empty(M, N, device="musa", dtype=torch.bfloat16)
        flops = 2.0 * M * N * K

        fn_mu_raw = lambda: mate.gemm.gemm_fp8_nt_groupwise(A, B_nt, sA, sB, out=C, scale_granularity_mnk=(1,128,128), backend="mudnn")
        if kind == "dX":
            def fn_mu_e2e():
                bt = B_nn.t().contiguous()
                mate.gemm.gemm_fp8_nt_groupwise(A, bt, sA, sB, out=C, scale_granularity_mnk=(1,128,128), backend="mudnn")
                C.mul_(1.0 / 65536.0)
            tag = "NN"
        else:
            def fn_mu_e2e():
                mate.gemm.gemm_fp8_nt_groupwise(A, B_nt, sA, sB, out=C, scale_granularity_mnk=(1,128,128), backend="mudnn")
                C.mul_(1.0 / 65536.0)
            tag = "NT"

        fn_nt = lambda: gemm_fp8_blockwise_1x128x128(A, B_nt, sA, sB, out=C, layout="nt", alpha=1.0 / 65536.0)
        fn_nn = lambda: gemm_fp8_blockwise_1x128x128(A, B_nn, sA, sB, out=C, layout="nn", alpha=1.0 / 65536.0)
        ms_raw, ms_e2e, ms_nt, ms_nn = bench_pair([fn_mu_raw, fn_mu_e2e, fn_nt, fn_nn])
        ms_our = ms_nn if kind == "dX" else ms_nt
        tf_raw = flops / (ms_raw * 1e9)
        tf_e2e = flops / (ms_e2e * 1e9)
        tf_our = flops / (ms_our * 1e9)
        tf_nt  = flops / (ms_nt * 1e9)
        tf_nn  = flops / (ms_nn * 1e9)
        p_layer12, p_nt, p_nn = 100*tf_our/tf_raw, 100*tf_nt/tf_raw, 100*tf_nn/tf_raw
        mode_a_layer12_pcts.append(p_layer12); mode_a_nt_pcts.append(p_nt); mode_a_nn_pcts.append(p_nn)
        mode_a_raw_ms += ms_raw; mode_a_e2e_ms += ms_e2e; mode_a_our_ms += ms_our; mode_a_flops += flops
        tot_base_raw_ms += ms_raw; tot_base_e2e_ms += ms_e2e; tot_ours_b1_ms += ms_our; tot_ours_b0_ms += ms_our; tot_flops += flops
        print(f"{sname:8s} {f'{M}x{N}x{K}':20s} | {tf_raw:6.1f}TF {ms_raw:5.2f}ms | {tf_e2e:6.1f}TF {ms_e2e:5.2f}ms | {tf_our:6.1f}TF {ms_our:5.2f}ms | {p_layer12:6.2f}% {p_nt:5.2f}% {p_nn:5.2f}% {100*tf_our/tf_e2e:6.1f}% ({tag})", flush=True)
        del A, B_nt, B_nn, sA, sB, C
        torch.musa.empty_cache()

    print(f"  [Mode A 8-Shape] mudnn_raw={mode_a_raw_ms:.2f}ms ({mode_a_flops/(mode_a_raw_ms*1e9):.1f} TF) | Ours_19B-Layer={mode_a_our_ms:.2f}ms ({mode_a_flops/(mode_a_our_ms*1e9):.1f} TF)", flush=True)
    print(f"  [Mode A Ratios]  19B-Layer_avg={sum(mode_a_layer12_pcts)/8:.2f}% | Pure-NT={sum(mode_a_nt_pcts)/8:.2f}% | Pure-NN={sum(mode_a_nn_pcts)/8:.2f}% | FLOPs-w={100.0*mode_a_raw_ms/mode_a_our_ms:.2f}% | vsE2E*={100.0*mode_a_e2e_ms/mode_a_our_ms:.2f}%", flush=True)

    print("\n--- Mode B (1, 1, 128): Wgrad dW (Native TN FP32 += / FP32 b0 / BF16) vs official .mubin ---", flush=True)
    print(f"{'Shape':8s} {'M x N x K':20s} | {'.mubin raw':>14s} | {'Ours b1 (+=)':>14s} | {'Ours b0':>14s} | {'Ours BF16':>14s} | {'b1%':>7s} {'b0%':>7s} {'bf16%':>7s}", flush=True)
    mb_mu_ms = mb_b1_ms = mb_b0_ms = mb_bf_ms = mb_flops = 0.0
    for sname, M, N, K in MODE_B_SHAPES:
        kt = K // 128
        A_tn = (torch.randn(K, M, device="musa") * 0.5).to(torch.float8_e4m3fn)
        B_tn = (torch.randn(K, N, device="musa") * 0.5).to(torch.float8_e4m3fn)
        sA_km = torch.empty(kt, M, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
        sB_km = torch.empty(kt, N, device="musa", dtype=torch.float32).uniform_(0.5, 1.5)
        C_mu = torch.zeros(1, M, N, device="musa", dtype=torch.float32)
        C_our = torch.zeros(M, N, device="musa", dtype=torch.float32)
        C_bf = torch.empty(M, N, device="musa", dtype=torch.bfloat16)
        tokens = torch.tensor([K], device="musa", dtype=torch.int32)
        flops = 2.0 * M * N * K

        fn_mubin = lambda: mate.gemm.ragged_k_moe_gemm_8bit_mubin((A_tn, sA_km), (B_tn, sB_km), tokens, (1, 1, 128), C_mu)
        fn_b1    = lambda: gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA_km, sB_km, out=C_our, layout="tn", alpha=1.0, beta=1.0, out_dtype=torch.float32)
        fn_b0    = lambda: gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA_km, sB_km, out=C_our, layout="tn", alpha=1.0, beta=0.0, out_dtype=torch.float32)
        fn_bf    = lambda: gemm_fp8_wgrad_1x1x128(A_tn, B_tn, sA_km, sB_km, out=C_bf,  layout="tn", alpha=1.0, beta=0.0, out_dtype=torch.bfloat16)
        ms_mu, ms_b1, ms_b0, ms_bf = bench_pair([fn_mubin, fn_b1, fn_b0, fn_bf])
        tf_mu, tf_b1, tf_b0, tf_bf = flops/(ms_mu*1e9), flops/(ms_b1*1e9), flops/(ms_b0*1e9), flops/(ms_bf*1e9)
        mb_mu_ms += ms_mu; mb_b1_ms += ms_b1; mb_b0_ms += ms_b0; mb_bf_ms += ms_bf; mb_flops += flops
        tot_base_raw_ms += ms_mu; tot_base_e2e_ms += ms_mu; tot_ours_b1_ms += ms_b1; tot_ours_b0_ms += ms_b0; tot_flops += flops
        print(f"{sname:8s} {f'{M}x{N}x{K}':20s} | {tf_mu:6.1f}TF {ms_mu:5.2f}ms | {tf_b1:6.1f}TF {ms_b1:5.2f}ms | {tf_b0:6.1f}TF {ms_b0:5.2f}ms | {tf_bf:6.1f}TF {ms_bf:5.2f}ms | {100*tf_b1/tf_mu:6.2f}% {100*tf_b0/tf_mu:6.2f}% {100*tf_bf/tf_mu:6.2f}%", flush=True)
        del A_tn, B_tn, sA_km, sB_km, C_mu, C_our, C_bf
        torch.musa.empty_cache()

    print(f"  [Mode B 4-Shape] .mubin={mb_mu_ms:.2f}ms ({mb_flops/(mb_mu_ms*1e9):.1f} TF) | b1={mb_b1_ms:.2f}ms ({mb_flops/(mb_b1_ms*1e9):.1f} TF, {100*mb_mu_ms/mb_b1_ms:.2f}%) | b0={mb_b0_ms:.2f}ms ({mb_flops/(mb_b0_ms*1e9):.1f} TF, {100*mb_mu_ms/mb_b0_ms:.2f}%) | BF16={mb_bf_ms:.2f}ms ({mb_flops/(mb_bf_ms*1e9):.1f} TF, {100*mb_mu_ms/mb_bf_ms:.2f}%)", flush=True)

    print("\n=== TOTAL 12-GEMM 19B-Layer TRANSFORMER LAYER SUMMARY ===", flush=True)
    print(f"  Official (mudnn raw + .mubin)   : {tot_base_raw_ms:6.2f} ms  ({tot_flops/(tot_base_raw_ms*1e9):6.1f} TF effective)", flush=True)
    print(f"  Official E2E* (incl. trans/mul) : {tot_base_e2e_ms:6.2f} ms  ({tot_flops/(tot_base_e2e_ms*1e9):6.1f} TF effective)", flush=True)
    print(f"  Ours Pure C++ + LLVM IR (dW +=) : {tot_ours_b1_ms:6.2f} ms  ({tot_flops/(tot_ours_b1_ms*1e9):6.1f} TF effective)", flush=True)
    print(f"  Ours Pure C++ + LLVM IR (dW b0) : {tot_ours_b0_ms:6.2f} ms  ({tot_flops/(tot_ours_b0_ms*1e9):6.1f} TF effective)", flush=True)
    print(f"  Ratio vs official raw (dW +=)   : {100.0 * tot_base_raw_ms / tot_ours_b1_ms:6.2f}%  ({tot_base_raw_ms / tot_ours_b1_ms:.3f}x)", flush=True)
    print(f"  Ratio vs official raw (dW b0)   : {100.0 * tot_base_raw_ms / tot_ours_b0_ms:6.2f}%  ({tot_base_raw_ms / tot_ours_b0_ms:.3f}x)", flush=True)
    print(f"  Speedup vs official E2E* (dW +=): {100.0 * tot_base_e2e_ms / tot_ours_b1_ms:6.2f}%  ({tot_base_e2e_ms / tot_ours_b1_ms:.3f}x)", flush=True)


if __name__ == "__main__":
    run_accuracy_suite()
    run_stress_test()
    run_benchmark_12shapes()
