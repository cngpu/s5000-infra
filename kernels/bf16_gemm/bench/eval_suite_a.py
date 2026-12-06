#!/usr/bin/env python3
"""
Thermal-invariant interleaved per-shape A/B evaluator (default GPU 0, works on any assigned GPU).
Alternates Official Assembly (muBLAS) and Custom .so EVERY iteration with 128 MiB L2 flush.
"""
import argparse, ctypes, json, math, statistics, sys
from pathlib import Path
import torch

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
from shapes_suite_a import SHAPES

WEAK11 = {
    "sm_ffn_up_tn", "edge_2700_tn", "llm19b_proj_tn", "llm19b_up_tn",
    "sq_4096_tn", "sq_4096_nn", "sq_4096_nt", "dit_proj_tn",
    "dit_ffn_up_tn", "llm8b_up_tn", "dit_qkv_tn",
}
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
    ap.add_argument("--weak11", action="store_true", help="Benchmark only the 11 lagging (<95.5%) shapes")
    ap.add_argument("--filter", default="", help="Comma-separated substring filter")
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--verify", action="store_true", help="Also verify accuracy vs muBLAS")
    ap.add_argument("--async-stress", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lib = ctypes.CDLL(args.so)
    lib.bf16_gemm_launch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    lib.bf16_gemm_launch.restype = ctypes.c_int

    selected = list(SHAPES)
    if args.weak11:
        selected = [s for s in selected if s.name in WEAK11]
    if args.filter:
        pats = [p.strip() for p in args.filter.split(",") if p.strip()]
        selected = [s for s in selected if any(p in s.name for p in pats)]
    assert selected, "No shapes selected!"

    flush_buf = torch.empty(32 * 1024 * 1024, device="musa", dtype=torch.int32)
    def flush_l2(): flush_buf.zero_()

    # Thermal stabilization
    Aw = torch.randn((8192, 8192), device="musa", dtype=torch.bfloat16)
    Bw = torch.randn((8192, 8192), device="musa", dtype=torch.bfloat16)
    for _ in range(12):
        _ = torch.matmul(Aw, Bw.t())
    torch.musa.synchronize()
    del Aw, Bw
    torch.musa.empty_cache()

    results = []
    print(f"{'Shape':<16} {'Lay':>3} {'M':>5} {'N':>5} {'K':>5} | {'Asm(TF)':>8} {'Our(TF)':>8} {'%Asm':>6} {'%500T':>6} {'%415.6':>6} | {'Diff':>7} {'OK':>4}")
    print("-" * 102)

    all_ok = True
    for sp in selected:
        name, M, N, K, layout = sp.name, sp.M, sp.N, sp.K, sp.layout
        lid = LAYOUT_ID[layout]
        A, B, ref_fn = make_inputs(M, N, K, layout)
        C_asm = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
        C_our = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
        st = ctypes.c_void_p(torch.musa.current_stream().musa_stream)

        def run_our():
            rc = lib.bf16_gemm_launch(A.data_ptr(), B.data_ptr(), C_our.data_ptr(), M, N, K, lid, st)
            if rc != 0:
                raise RuntimeError(f"rc={rc} on {name}")

        ok = True
        rel_err = 0.0
        if args.verify:
            ref_fn(C_asm)
            run_our()
            torch.musa.synchronize()
            diff = (C_our.float() - C_asm.float())
            rel_err = float(diff.norm() / (C_asm.float().norm() + 1e-12))
            ok = (not torch.isnan(C_our).any().item()) and (rel_err < 0.01)
            all_ok = all_ok and ok

        if args.async_stress > 0:
            for _ in range(args.async_stress):
                run_our()
            torch.musa.synchronize()

        for _ in range(args.warmup):
            ref_fn(C_asm); run_our()
        torch.musa.synchronize()

        asm_ms, our_ms = [], []
        for i in range(args.iters):
            e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            f0, f1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            if (i & 1) == 0:
                flush_l2(); e0.record(); ref_fn(C_asm); e1.record()
                flush_l2(); f0.record(); run_our(); f1.record()
            else:
                flush_l2(); f0.record(); run_our(); f1.record()
                flush_l2(); e0.record(); ref_fn(C_asm); e1.record()
            torch.musa.synchronize()
            asm_ms.append(e0.elapsed_time(e1))
            our_ms.append(f0.elapsed_time(f1))

        flops = 2.0 * M * N * K
        a_med, o_med = statistics.median(asm_ms), statistics.median(our_ms)
        a_tf, o_tf = flops / (a_med * 1e9), flops / (o_med * 1e9)
        pct = 100.0 * o_tf / a_tf
        results.append({
            "name": name, "layout": layout, "M": M, "N": N, "K": K, "ok": ok, "rel_vs_mublas": round(rel_err, 6),
            "asm_med_ms": round(a_med, 4), "asm_tflops_med": round(a_tf, 2),
            "our_med_ms": round(o_med, 4), "our_tflops_med": round(o_tf, 2),
            "pct_asm": round(pct, 2), "pct_500t": round(100*o_tf/500, 2), "pct_415t": round(100*o_tf/415.59, 2),
            "diff_tflops": round(o_tf - a_tf, 2),
        })
        print(f"{name:<16} {layout:>3} {M:>5} {N:>5} {K:>5} | {a_tf:>8.2f} {o_tf:>8.2f} {pct:>5.1f}% {100*o_tf/500:>5.1f}% {100*o_tf/415.59:>5.1f}% | {o_tf-a_tf:>+7.2f} {'PASS' if ok else 'FAIL':>4}", flush=True)
        del A, B, C_asm, C_our

    gm = lambda xs: math.exp(sum(math.log(x) for x in xs)/len(xs))
    a_gm, o_gm = gm([r["asm_tflops_med"] for r in results]), gm([r["our_tflops_med"] for r in results])
    summary = {
        "count": len(results), "all_ok": all_ok,
        "asm_geomean_tflops": round(a_gm, 2), "our_geomean_tflops": round(o_gm, 2),
        "geomean_pct_asm": round(100.0 * o_gm / a_gm, 2),
        "our_peak_tflops": round(max(r["our_tflops_med"] for r in results), 2),
        "beat_asm_count": sum(1 for r in results if r["our_tflops_med"] >= r["asm_tflops_med"]),
        "ge98_asm_count": sum(1 for r in results if r["pct_asm"] >= 98.0),
        "ge95_asm_count": sum(1 for r in results if r["pct_asm"] >= 95.0),
    }
    print("-" * 102)
    print("SUMMARY:", json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    if not all_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
