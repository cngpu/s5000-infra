#!/usr/bin/env python3
"""
Comprehensive Dual-Denominator (@500T & @415.59T) Final Benchmark Suite for fa256_bwd_mp31:
  1. BWD-only: PyTorch SDPA vs MATE 0.2.5 (nondet & det) vs Ours (BHSD & BSHD: A3-pk1, A3-f32, DET)
  2. Packed Varlen BWD-only: MATE 0.2.5 Varlen vs Ours Varlen (A3-pk1, A3-f32, DET)
  3. End-to-End Forward + Backward (via patch_mate_d256_bwd): MATE F+B vs MATE FWD + Ours BWD
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
import mate

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fa256_bwd_mp31 as fa

PEAK_MARKETING_TF = 500.0
PEAK_MEASURED_TF = 415.59


def bwd_flops(B: int, H_q: int, S_q: int, S_kv: int, D: int, causal: bool) -> float:
    f = 10.0 * B * H_q * S_q * S_kv * D
    return f * 0.5 if causal else f


def fwd_flops(B: int, H_q: int, S_q: int, S_kv: int, D: int, causal: bool) -> float:
    f = 4.0 * B * H_q * S_q * S_kv * D
    return f * 0.5 if causal else f


def time_musa(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1))
    return statistics.median(times)


def fmt_mfu(tf: float) -> str:
    return f"{tf:6.2f} TF ({tf/PEAK_MARKETING_TF*100:4.1f}% / {tf/PEAK_MEASURED_TF*100:4.1f}%)"


def bench_fixed_bwd(dev: torch.device):
    shapes = [
        ("MHA_S2048_nc",       4,  8, 8,  2048, False),
        ("MHA_S2048_c",        4,  8, 8,  2048, True),
        ("MHA_S4096_nc",       2,  8, 8,  4096, False),
        ("MHA_S4096_c",        2,  8, 8,  4096, True),
        ("MHA_S8192_nc",       1,  8, 8,  8192, False),
        ("MHA_S8192_c",        1,  8, 8,  8192, True),
        ("MHA_S16384_nc_H8",   1,  8, 8, 16384, False),
        ("MHA_S16384_c_H8",    1,  8, 8, 16384, True),
        ("MHA_S16384_nc_H16",  1, 16, 16, 16384, False),
        ("MHA_S16384_c_H16",   1, 16, 16, 16384, True),
        ("GQA_S4096_c",        2, 16, 4,  4096, True),
        ("GQA_S8192_c",        1, 16, 4,  8192, True),
        ("GQA_S16384_c",       1, 16, 4, 16384, True),
    ]
    scale = 1.0 / math.sqrt(256.0)
    from mate.flash_attention.tilelang.flash_attention_varlen_bwd import flashattn_varlen_bwd_interface

    results = {}
    print("\n=== [1/3] FIXED-LENGTH BWD-ONLY BENCHMARK (BF16, @500T / @415.59T) ===", flush=True)
    hdr = f"{'Shape':<18} | {'SDPA':>8} | {'MATE nd':>8} | {'MATE det':>8} | {'Ours BHSD':>10} | {'Ours BSHD':>10} | {'Ours F32':>9} | {'Ours DET':>9} | {'vs MATE nd':>10}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for name, B, Hq, Hkv, S, causal in shapes:
        fl = bwd_flops(B, Hq, S, S, 256, causal)
        q_bshd = torch.randn((B, S, Hq, 256), device=dev, dtype=torch.bfloat16) * 0.5
        k_bshd = torch.randn((B, S, Hkv, 256), device=dev, dtype=torch.bfloat16) * 0.5
        v_bshd = torch.randn((B, S, Hkv, 256), device=dev, dtype=torch.bfloat16) * 0.5
        do_bshd = torch.randn((B, S, Hq, 256), device=dev, dtype=torch.bfloat16) * 0.5
        o_bshd, lse = mate.flash_attn_varlen_func(
            q_bshd, k_bshd, v_bshd, softmax_scale=scale, causal=causal, return_softmax_lse=True
        )

        q_bhsd = q_bshd.transpose(1, 2).contiguous()
        k_bhsd = k_bshd.transpose(1, 2).contiguous()
        v_bhsd = v_bshd.transpose(1, 2).contiguous()
        o_bhsd = o_bshd.transpose(1, 2).contiguous()
        do_bhsd = do_bshd.transpose(1, 2).contiguous()

        # PyTorch SDPA BWD (only for shapes where memory allows, BWD-only via autograd.grad)
        sdpa_tf = None
        if S <= 8192 or (S == 16384 and Hq <= 8):
            try:
                qs = q_bhsd.clone().requires_grad_(True)
                ks = k_bhsd.clone().requires_grad_(True)
                vs = v_bhsd.clone().requires_grad_(True)
                os_out = F.scaled_dot_product_attention(
                    qs, ks, vs, is_causal=causal, scale=scale, enable_gqa=(Hq != Hkv)
                )
                ms_sdpa = time_musa(lambda: torch.autograd.grad(os_out, (qs, ks, vs), do_bhsd, retain_graph=True), warmup=2, iters=6)
                sdpa_tf = fl / (ms_sdpa * 1e9)
                del qs, ks, vs, os_out
                torch.musa.empty_cache()
            except Exception:
                sdpa_tf = None

        ms_mate_nd = time_musa(lambda: flashattn_varlen_bwd_interface(
            q_bshd, k_bshd, v_bshd, o_bshd, do_bshd, lse, S, S,
            is_causal=causal, smscale=scale, is_bhsd=False, deterministic=False,
        ))
        ms_mate_det = time_musa(lambda: flashattn_varlen_bwd_interface(
            q_bshd, k_bshd, v_bshd, o_bshd, do_bshd, lse, S, S,
            is_causal=causal, smscale=scale, is_bhsd=False, deterministic=True,
        ))
        ms_bhsd = time_musa(lambda: fa.flash_attn_bwd_d256(
            q_bhsd, k_bhsd, v_bhsd, o_bhsd, do_bhsd, lse,
            causal=causal, softmax_scale=scale, deterministic=False, exact_fp32_atomic=False, layout="bhsd",
        ))
        ms_bshd = time_musa(lambda: fa.flash_attn_bwd_d256(
            q_bshd, k_bshd, v_bshd, o_bshd, do_bshd, lse,
            causal=causal, softmax_scale=scale, deterministic=False, exact_fp32_atomic=False, layout="bshd",
        ))
        ms_f32 = time_musa(lambda: fa.flash_attn_bwd_d256(
            q_bhsd, k_bhsd, v_bhsd, o_bhsd, do_bhsd, lse,
            causal=causal, softmax_scale=scale, deterministic=False, exact_fp32_atomic=True, layout="bhsd",
        ))
        ms_det_bhsd = time_musa(lambda: fa.flash_attn_bwd_d256(
            q_bhsd, k_bhsd, v_bhsd, o_bhsd, do_bhsd, lse,
            causal=causal, softmax_scale=scale, deterministic=True, layout="bhsd",
        ))
        ms_det_bshd = time_musa(lambda: fa.flash_attn_bwd_d256(
            q_bshd, k_bshd, v_bshd, o_bshd, do_bshd, lse,
            causal=causal, softmax_scale=scale, deterministic=True, layout="bshd",
        ))

        tf_mate_nd = fl / (ms_mate_nd * 1e9)
        tf_mate_det = fl / (ms_mate_det * 1e9)
        tf_bhsd = fl / (ms_bhsd * 1e9)
        tf_bshd = fl / (ms_bshd * 1e9)
        tf_f32 = fl / (ms_f32 * 1e9)
        tf_det_bhsd = fl / (ms_det_bhsd * 1e9)
        tf_det_bshd = fl / (ms_det_bshd * 1e9)

        sdpa_str = f"{sdpa_tf:8.2f}" if sdpa_tf is not None else f"{'N/A':>8}"
        speedup = (tf_bhsd / tf_mate_nd - 1.0) * 100.0
        print(
            f"{name:<18} | {sdpa_str} | {tf_mate_nd:8.2f} | {tf_mate_det:8.2f} | "
            f"{tf_bhsd:10.2f} | {tf_bshd:10.2f} | {tf_f32:9.2f} | {tf_det_bhsd:9.2f} | {speedup:+9.1f}%",
            flush=True,
        )
        results[name] = {
            "B": B, "Hq": Hq, "Hkv": Hkv, "S": S, "causal": causal,
            "sdpa_tf": sdpa_tf,
            "mate_nondet": {"ms": ms_mate_nd, "tflops": tf_mate_nd, "mfu500": tf_mate_nd / PEAK_MARKETING_TF, "mfu415": tf_mate_nd / PEAK_MEASURED_TF},
            "mate_det": {"ms": ms_mate_det, "tflops": tf_mate_det, "mfu500": tf_mate_det / PEAK_MARKETING_TF, "mfu415": tf_mate_det / PEAK_MEASURED_TF},
            "ours_bhsd_pk1": {"ms": ms_bhsd, "tflops": tf_bhsd, "mfu500": tf_bhsd / PEAK_MARKETING_TF, "mfu415": tf_bhsd / PEAK_MEASURED_TF},
            "ours_bshd_pk1": {"ms": ms_bshd, "tflops": tf_bshd, "mfu500": tf_bshd / PEAK_MARKETING_TF, "mfu415": tf_bshd / PEAK_MEASURED_TF},
            "ours_bhsd_f32": {"ms": ms_f32, "tflops": tf_f32, "mfu500": tf_f32 / PEAK_MARKETING_TF, "mfu415": tf_f32 / PEAK_MEASURED_TF},
            "ours_det_bhsd": {"ms": ms_det_bhsd, "tflops": tf_det_bhsd, "mfu500": tf_det_bhsd / PEAK_MARKETING_TF, "mfu415": tf_det_bhsd / PEAK_MEASURED_TF},
            "ours_det_bshd": {"ms": ms_det_bshd, "tflops": tf_det_bshd, "mfu500": tf_det_bshd / PEAK_MARKETING_TF, "mfu415": tf_det_bshd / PEAK_MEASURED_TF},
        }
        del q_bshd, k_bshd, v_bshd, do_bshd, o_bshd, lse, q_bhsd, k_bhsd, v_bhsd, o_bhsd, do_bhsd
        torch.musa.empty_cache()

    # Also spot-check FP16 peak shapes
    print("\n  [FP16 Spot-Check]", flush=True)
    fp16_res = {}
    for name, B, Hq, Hkv, S, causal in (
        ("FP16_MHA_S16384_nc_H16", 1, 16, 16, 16384, False),
        ("FP16_GQA_S16384_c",      1, 16,  4, 16384, True),
    ):
        fl = bwd_flops(B, Hq, S, S, 256, causal)
        q = torch.randn((B, Hq, S, 256), device=dev, dtype=torch.float16) * 0.5
        k = torch.randn((B, Hkv, S, 256), device=dev, dtype=torch.float16) * 0.5
        v = torch.randn((B, Hkv, S, 256), device=dev, dtype=torch.float16) * 0.5
        o = torch.randn((B, Hq, S, 256), device=dev, dtype=torch.float16) * 0.5
        do = torch.randn((B, Hq, S, 256), device=dev, dtype=torch.float16) * 0.5
        lse = torch.randn((B, Hq, S), device=dev, dtype=torch.float32)
        ms_pk1 = time_musa(lambda: fa.flash_attn_bwd_d256(q, k, v, o, do, lse, causal=causal, softmax_scale=scale))
        ms_det = time_musa(lambda: fa.flash_attn_bwd_d256(q, k, v, o, do, lse, causal=causal, softmax_scale=scale, deterministic=True))
        tf_pk1 = fl / (ms_pk1 * 1e9)
        tf_det = fl / (ms_det * 1e9)
        print(f"  {name:<24}: pk1={fmt_mfu(tf_pk1)} | det={fmt_mfu(tf_det)}", flush=True)
        fp16_res[name] = {"pk1_tf": tf_pk1, "det_tf": tf_det}
        del q, k, v, o, do, lse
        torch.musa.empty_cache()

    return results, fp16_res


def bench_varlen_bwd(dev: torch.device):
    scale = 1.0 / math.sqrt(256.0)
    from mate.flash_attention.tilelang.flash_attention_varlen_bwd import flashattn_varlen_bwd_interface

    cases = [
        ("VL_4x4096_MHA_nc",    8,  8, [4096, 4096, 4096, 4096], False),
        ("VL_4x4096_MHA_c",     8,  8, [4096, 4096, 4096, 4096], True),
        ("VL_4x4096_GQA_c",    16,  4, [4096, 4096, 4096, 4096], True),
        ("VL_mixed15k_MHA_c",   8,  8, [1024, 2048, 4096, 8192], True),
        ("VL_mixed15k_GQA_c",  16,  4, [1024, 2048, 4096, 8192], True),
    ]
    print("\n=== [2/3] PACKED VARLEN BWD-ONLY BENCHMARK (BF16, @500T / @415.59T) ===", flush=True)
    hdr = f"{'Varlen Case':<20} | {'MATE nd':>8} | {'MATE det':>8} | {'Ours pk1':>9} | {'Ours F32':>9} | {'Ours DET':>9} | {'vs MATE nd':>10}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    res = {}
    for name, Hq, Hkv, sqs, causal in cases:
        cu = torch.tensor([0] + list(torch.tensor(sqs).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        tot = int(cu[-1].item())
        msq = max(sqs)
        fl = sum(bwd_flops(1, Hq, s, s, 256, causal) for s in sqs)
        q = torch.randn((tot, Hq, 256), device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn((tot, Hkv, 256), device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn((tot, Hkv, 256), device=dev, dtype=torch.bfloat16) * 0.5
        do = torch.randn((tot, Hq, 256), device=dev, dtype=torch.bfloat16) * 0.5
        o, lse = mate.flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=msq, max_seqlen_k=msq,
            softmax_scale=scale, causal=causal, return_softmax_lse=True,
        )
        ms_m_nd = time_musa(lambda: flashattn_varlen_bwd_interface(
            q, k, v, o, do, lse, msq, msq, cu_seqlens_q=cu, cu_seqlens_k=cu,
            is_causal=causal, smscale=scale, is_bhsd=False, deterministic=False,
        ))
        ms_m_det = time_musa(lambda: flashattn_varlen_bwd_interface(
            q, k, v, o, do, lse, msq, msq, cu_seqlens_q=cu, cu_seqlens_k=cu,
            is_causal=causal, smscale=scale, is_bhsd=False, deterministic=True,
        ))
        ms_pk1 = time_musa(lambda: fa.flash_attn_varlen_bwd_d256(
            q, k, v, o, do, lse, cu, cu, msq, msq, causal=causal, softmax_scale=scale,
            deterministic=False, exact_fp32_atomic=False,
        ))
        ms_f32 = time_musa(lambda: fa.flash_attn_varlen_bwd_d256(
            q, k, v, o, do, lse, cu, cu, msq, msq, causal=causal, softmax_scale=scale,
            deterministic=False, exact_fp32_atomic=True,
        ))
        ms_det = time_musa(lambda: fa.flash_attn_varlen_bwd_d256(
            q, k, v, o, do, lse, cu, cu, msq, msq, causal=causal, softmax_scale=scale,
            deterministic=True,
        ))
        tf_m_nd = fl / (ms_m_nd * 1e9)
        tf_m_det = fl / (ms_m_det * 1e9)
        tf_pk1 = fl / (ms_pk1 * 1e9)
        tf_f32 = fl / (ms_f32 * 1e9)
        tf_det = fl / (ms_det * 1e9)
        sp = (tf_pk1 / tf_m_nd - 1.0) * 100.0
        print(
            f"{name:<20} | {tf_m_nd:8.2f} | {tf_m_det:8.2f} | {tf_pk1:9.2f} | {tf_f32:9.2f} | {tf_det:9.2f} | {sp:+9.1f}%",
            flush=True,
        )
        res[name] = {
            "mate_nd_tf": tf_m_nd, "mate_det_tf": tf_m_det,
            "ours_pk1_tf": tf_pk1, "ours_f32_tf": tf_f32, "ours_det_tf": tf_det,
            "ours_pk1_ms": ms_pk1, "ours_det_ms": ms_det,
        }
        del q, k, v, do, o, lse
        torch.musa.empty_cache()
    return res


def bench_e2e_fb(dev: torch.device):
    scale = 1.0 / math.sqrt(256.0)
    cases = [
        ("E2E_MHA_S8192_nc",   1,  8,  8,  8192, False),
        ("E2E_MHA_S8192_c",    1,  8,  8,  8192, True),
        ("E2E_MHA_S16384_nc",  1, 16, 16, 16384, False),
        ("E2E_MHA_S16384_c",   1, 16, 16, 16384, True),
        ("E2E_GQA_S16384_c",   1, 16,  4, 16384, True),
    ]
    print("\n=== [3/3] END-TO-END F+B BENCHMARK (MATE FWD + MATE BWD vs MATE FWD + Ours BWD) ===", flush=True)
    hdr = f"{'E2E Shape':<18} | {'MATE nd ms':>10} | {'Ours nd ms':>10} | {'Gain':>7} | {'Ours nd TF':>10} | {'MATE det ms':>11} | {'Ours det ms':>11} | {'Det Gain':>8}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    res = {}
    for name, B, Hq, Hkv, S, causal in cases:
        fl_tot = fwd_flops(B, Hq, S, S, 256, causal) + bwd_flops(B, Hq, S, S, 256, causal)
        q = (torch.randn((B, S, Hq, 256), device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        k = (torch.randn((B, S, Hkv, 256), device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        v = (torch.randn((B, S, Hkv, 256), device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        do = torch.randn((B, S, Hq, 256), device=dev, dtype=torch.bfloat16) * 0.5

        def run_step(det_flag: bool):
            out = mate.flash_attn_varlen_func(q, k, v, softmax_scale=scale, causal=causal, deterministic=det_flag)
            torch.autograd.grad(out, (q, k, v), do)

        fa.unpatch_mate_d256_bwd()
        ms_m_nd = time_musa(lambda: run_step(False), warmup=3, iters=8)
        ms_m_det = time_musa(lambda: run_step(True), warmup=3, iters=8)

        fa.patch_mate_d256_bwd()
        ms_o_nd = time_musa(lambda: run_step(False), warmup=3, iters=8)
        ms_o_det = time_musa(lambda: run_step(True), warmup=3, iters=8)
        fa.unpatch_mate_d256_bwd()

        tf_o_nd = fl_tot / (ms_o_nd * 1e9)
        tf_m_nd = fl_tot / (ms_m_nd * 1e9)
        tf_o_det = fl_tot / (ms_o_det * 1e9)
        tf_m_det = fl_tot / (ms_m_det * 1e9)
        g_nd = (ms_m_nd / ms_o_nd - 1.0) * 100.0
        g_det = (ms_m_det / ms_o_det - 1.0) * 100.0
        print(
            f"{name:<18} | {ms_m_nd:10.3f} | {ms_o_nd:10.3f} | {g_nd:+6.1f}% | {tf_o_nd:10.2f} | "
            f"{ms_m_det:11.3f} | {ms_o_det:11.3f} | {g_det:+7.1f}%",
            flush=True,
        )
        res[name] = {
            "mate_nd_ms": ms_m_nd, "ours_nd_ms": ms_o_nd, "mate_nd_tf": tf_m_nd, "ours_nd_tf": tf_o_nd,
            "mate_det_ms": ms_m_det, "ours_det_ms": ms_o_det, "mate_det_tf": tf_m_det, "ours_det_tf": tf_o_det,
        }
        del q, k, v, do
        torch.musa.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-json",
        type=str,
        default=str(Path(__file__).resolve().parent / "benchmark_results.json"),
    )
    args = ap.parse_args()

    fa.warmup_compile()
    dev = torch.device("musa")
    torch.manual_seed(123)

    fixed_res, fp16_res = bench_fixed_bwd(dev)
    varlen_res = bench_varlen_bwd(dev)
    e2e_res = bench_e2e_fb(dev)

    payload = {
        "peak_marketing_tflops": PEAK_MARKETING_TF,
        "peak_measured_tflops": PEAK_MEASURED_TF,
        "fixed_bwd_bf16": fixed_res,
        "fixed_bwd_fp16": fp16_res,
        "varlen_bwd_bf16": varlen_res,
        "e2e_fb_bf16": e2e_res,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full benchmark results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
