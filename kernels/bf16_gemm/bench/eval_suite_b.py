#!/usr/bin/env python3
"""
Thermal-invariant interleaved per-shape A/B evaluator for Suite B (17 extreme/small/unaligned shapes).
Strictly separate from Suite A (25 shapes). Gracefully records RC != 0 without crashing so baseline
and progress can be tracked cleanly.
"""
import argparse, ctypes, json, math, statistics, sys
from pathlib import Path
import torch

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
from shapes_suite_b import SHAPES_SUITE_B

LAYOUT_ID = {"TN": 0, "NN": 1, "NT": 2}


def make_inputs(M, N, K, layout):
    torch.manual_seed(42)
    scale = 1.0 / math.sqrt(K)
    if layout == "TN":
        A = (torch.randn((M, K), device="musa", dtype=torch.bfloat16) * scale).contiguous()
        B = (torch.randn((N, K), device="musa", dtype=torch.bfloat16) * scale).contiguous()
        ref_fn = lambda out: torch.matmul(A, B.t(), out=out)
    elif layout == "NN":
        A = (torch.randn((M, K), device="musa", dtype=torch.bfloat16) * scale).contiguous()
        B = (torch.randn((K, N), device="musa", dtype=torch.bfloat16) * scale).contiguous()
        ref_fn = lambda out: torch.matmul(A, B, out=out)
    else:
        A = (torch.randn((K, M), device="musa", dtype=torch.bfloat16) * scale).contiguous()
        B = (torch.randn((K, N), device="musa", dtype=torch.bfloat16) * scale).contiguous()
        ref_fn = lambda out: torch.matmul(A.t(), B, out=out)
    return A, B, ref_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(BENCH_DIR.parent / "libmp31_bf16_gemm_final.so"))
    ap.add_argument("--filter", default="")
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--async-stress", type=int, default=0)
    ap.add_argument("--strict-all", action="store_true", help="Exit 1 if any shape fails or returns RC!=0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lib = ctypes.CDLL(args.so)
    lib.bf16_gemm_launch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    lib.bf16_gemm_launch.restype = ctypes.c_int

    selected = list(SHAPES_SUITE_B)
    if args.filter:
        pats = [p.strip() for p in args.filter.split(",") if p.strip()]
        selected = [s for s in selected if any(p in s.name for p in pats)]
    assert selected, "No shapes selected!"

    flush_buf = torch.empty(32 * 1024 * 1024, device="musa", dtype=torch.int32)
    def flush_l2(): flush_buf.zero_()

    Aw = torch.randn((8192, 8192), device="musa", dtype=torch.bfloat16)
    Bw = torch.randn((8192, 8192), device="musa", dtype=torch.bfloat16)
    for _ in range(10):
        _ = torch.matmul(Aw, Bw.t())
    torch.musa.synchronize()
    del Aw, Bw
    torch.musa.empty_cache()

    results = []
    print(f"{'Shape':<16} {'Lay':>3} {'M':>6} {'N':>6} {'K':>6} | {'Asm(TF)':>8} {'Our(TF)':>8} {'%Asm':>7} | {'Status':>8}")
    print("-" * 92)

    all_ok = True
    for sp in selected:
        name, M, N, K, layout = sp.name, sp.M, sp.N, sp.K, sp.layout
        lid = LAYOUT_ID[layout]
        A, B, ref_fn = make_inputs(M, N, K, layout)
        C_asm = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
        C_our = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
        st = ctypes.c_void_p(torch.musa.current_stream().musa_stream)

        # Probe RC first
        rc = lib.bf16_gemm_launch(A.data_ptr(), B.data_ptr(), C_our.data_ptr(), M, N, K, lid, st)
        torch.musa.synchronize()
        if rc != 0:
            # Still time official asm for reference
            for _ in range(args.warmup): ref_fn(C_asm)
            torch.musa.synchronize()
            asm_ms = []
            for _ in range(args.iters):
                e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
                flush_l2(); e0.record(); ref_fn(C_asm); e1.record()
                torch.musa.synchronize()
                asm_ms.append(e0.elapsed_time(e1))
            a_tf = (2.0 * M * N * K) / (statistics.median(asm_ms) * 1e9)
            all_ok = False
            results.append({
                "name": name, "category": sp.category, "layout": layout, "M": M, "N": N, "K": K,
                "rc": rc, "ok": False, "asm_tflops_med": round(a_tf, 2), "our_tflops_med": 0.0, "pct_asm": 0.0,
            })
            print(f"{name:<16} {layout:>3} {M:>6} {N:>6} {K:>6} | {a_tf:>8.2f} {'---':>8} {'---':>7} | {'RC='+str(rc):>8}", flush=True)
            del A, B, C_asm, C_our
            continue

        ok = True
        rel_err = 0.0
        if args.verify:
            ref_fn(C_asm)
            torch.musa.synchronize()
            diff = (C_our.float() - C_asm.float())
            rel_err = float(diff.norm() / (C_asm.float().norm() + 1e-12))
            ok = (not torch.isnan(C_our).any().item()) and (rel_err < 0.015)
            all_ok = all_ok and ok

        if args.async_stress > 0:
            for _ in range(args.async_stress):
                rc2 = lib.bf16_gemm_launch(A.data_ptr(), B.data_ptr(), C_our.data_ptr(), M, N, K, lid, st)
                assert rc2 == 0
            torch.musa.synchronize()

        for _ in range(args.warmup):
            ref_fn(C_asm)
            lib.bf16_gemm_launch(A.data_ptr(), B.data_ptr(), C_our.data_ptr(), M, N, K, lid, st)
        torch.musa.synchronize()

        asm_ms, our_ms = [], []
        for i in range(args.iters):
            e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            f0, f1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            if (i & 1) == 0:
                flush_l2(); e0.record(); ref_fn(C_asm); e1.record()
                flush_l2(); f0.record(); lib.bf16_gemm_launch(A.data_ptr(), B.data_ptr(), C_our.data_ptr(), M, N, K, lid, st); f1.record()
            else:
                flush_l2(); f0.record(); lib.bf16_gemm_launch(A.data_ptr(), B.data_ptr(), C_our.data_ptr(), M, N, K, lid, st); f1.record()
                flush_l2(); e0.record(); ref_fn(C_asm); e1.record()
            torch.musa.synchronize()
            asm_ms.append(e0.elapsed_time(e1))
            our_ms.append(f0.elapsed_time(f1))

        flops = 2.0 * M * N * K
        a_med, o_med = statistics.median(asm_ms), statistics.median(our_ms)
        a_tf, o_tf = flops / (a_med * 1e9), flops / (o_med * 1e9)
        pct = 100.0 * o_tf / a_tf
        results.append({
            "name": name, "category": sp.category, "layout": layout, "M": M, "N": N, "K": K,
            "rc": 0, "ok": ok, "rel_vs_mublas": round(rel_err, 6),
            "asm_med_ms": round(a_med, 4), "asm_tflops_med": round(a_tf, 2),
            "our_med_ms": round(o_med, 4), "our_tflops_med": round(o_tf, 2),
            "pct_asm": round(pct, 2), "diff_tflops": round(o_tf - a_tf, 2),
        })
        print(f"{name:<16} {layout:>3} {M:>6} {N:>6} {K:>6} | {a_tf:>8.2f} {o_tf:>8.2f} {pct:>6.1f}% | {'PASS' if ok else 'FAIL':>8}", flush=True)
        del A, B, C_asm, C_our

    supported = [r for r in results if r["rc"] == 0 and r["ok"]]
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0
    pct_gm = gm([r["pct_asm"] for r in supported]) if supported else 0.0
    a_gm = gm([r["asm_tflops_med"] for r in supported]) if supported else 0.0
    o_gm = gm([r["our_tflops_med"] for r in supported]) if supported else 0.0
    summary = {
        "total": len(results),
        "supported_pass": len(supported),
        "rejected_rc": sum(1 for r in results if r["rc"] != 0),
        "all_ok": all_ok,
        "supported_geomean_pct_asm": round(pct_gm, 2),
        "supported_asm_geomean_tf": round(a_gm, 2),
        "supported_our_geomean_tf": round(o_gm, 2),
        "beat_asm_count": sum(1 for r in supported if r["our_tflops_med"] >= r["asm_tflops_med"]),
        "ge90_asm_count": sum(1 for r in supported if r["pct_asm"] >= 90.0),
    }
    print("-" * 92)
    print("SUITE_B SUMMARY:", json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    if args.strict_all and not all_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
