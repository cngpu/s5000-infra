from pathlib import Path
import json
import math
import time
import torch
import torch_musa
import deep_gemm

def bench_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.musa.synchronize()
    return start.elapsed_time(end) / iters  # ms

def main():
    props = torch.musa.get_device_properties(0)
    print(f"=== Device: {props.name} | Arch: {props.major}.{props.minor} | MPs: {props.multi_processor_count} | L2: {props.L2_cache_size / (1024**2):.1f} MB | VRAM: {props.total_memory / (1024**3):.1f} GiB ===")
    results = {
        "device": {
            "name": props.name,
            "arch": f"{props.major}.{props.minor}",
            "num_mps": props.multi_processor_count,
            "l2_mb": round(props.L2_cache_size / (1024**2), 2),
            "vram_gib": round(props.total_memory / (1024**3), 2),
        },
        "memory_sweep": [],
        "bf16_gemm": [],
        "fp8_gemm": [],
        "fp8_grouped_gemm": [],
        "sm_scaling": [],
        "launch_overhead": {},
    }

    # 1. Memory / L2 Cache Hierarchy Bandwidth Sweep (elementwise copy: read + write = 2 * bytes)
    print("\n--- 1. Memory & L2 Cache Bandwidth Sweep (a = b + 1.0, read+write) ---")
    for mb in [1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024]:
        numel = (mb * 1024 * 1024) // 4
        a = torch.empty(numel, dtype=torch.float32, device="musa:0")
        b = torch.ones(numel, dtype=torch.float32, device="musa:0")
        ms = bench_fn(lambda: torch.add(b, 1.0, out=a), warmup=10, iters=40 if mb <= 128 else 20)
        total_bytes = 2 * numel * 4
        bw_gbs = total_bytes / (ms * 1e-3) / 1e9
        print(f"  Tensor={mb:4d} MB (2x={2*mb:4d} MB): {bw_gbs:7.1f} GB/s ({ms:.3f} ms)")
        results["memory_sweep"].append({"tensor_mb": mb, "rw_mb": 2*mb, "bw_gbs": round(bw_gbs, 2), "ms": round(ms, 4)})
        del a, b

    # 2. BF16 GEMM (mublas torch.mm vs deep_gemm.bf16_gemm_nt)
    print("\n--- 2. BF16 GEMM (torch.mm vs deep_gemm.bf16_gemm_nt) ---")
    shapes = [
        (1, 7168, 7168), (8, 7168, 7168), (16, 7168, 7168), (32, 7168, 7168),
        (64, 7168, 7168), (128, 7168, 7168), (512, 7168, 7168),
        (2048, 7168, 7168), (4096, 7168, 7168), (8192, 8192, 8192),
    ]
    for M, N, K in shapes:
        a = torch.randn(M, K, dtype=torch.bfloat16, device="musa:0")
        b_nt = torch.randn(N, K, dtype=torch.bfloat16, device="musa:0")
        b_nn = b_nt.t().contiguous()
        d = torch.empty(M, N, dtype=torch.bfloat16, device="musa:0")
        ms_mm = bench_fn(lambda: torch.mm(a, b_nn, out=d), warmup=5, iters=30)
        tf_mm = 2 * M * N * K / (ms_mm * 1e-3) / 1e12
        bw_mm = (M*K + K*N + M*N) * 2 / (ms_mm * 1e-3) / 1e9
        try:
            ms_dg = bench_fn(lambda: deep_gemm.bf16_gemm_nt(a, b_nt, d), warmup=5, iters=30)
            tf_dg = 2 * M * N * K / (ms_dg * 1e-3) / 1e12
        except Exception as e:
            ms_dg, tf_dg = -1.0, -1.0
        print(f"  ({M:4d}x{K:4d}x{N:4d}): torch.mm={tf_mm:6.1f} TFLOPS ({bw_mm:6.1f} GB/s, {ms_mm:.3f}ms) | deep_gemm={tf_dg:6.1f} TFLOPS ({ms_dg:.3f}ms)")
        results["bf16_gemm"].append({"M": M, "N": N, "K": K, "mm_tflops": round(tf_mm, 2), "mm_bw_gbs": round(bw_mm, 2), "mm_ms": round(ms_mm, 4), "dg_tflops": round(tf_dg, 2), "dg_ms": round(ms_dg, 4)})
        del a, b_nt, b_nn, d

    # 3. FP8 GEMM (deep_gemm.fp8_gemm_nt, 1x128 & 128x128 block-wise scaling)
    print("\n--- 3. FP8 GEMM (deep_gemm.fp8_gemm_nt, E4M3 block-wise) ---")
    for M, N, K in shapes:
        try:
            a_fp8 = torch.randn(M, K, dtype=torch.bfloat16, device="musa:0").to(torch.float8_e4m3fn)
            b_fp8 = torch.randn(N, K, dtype=torch.bfloat16, device="musa:0").to(torch.float8_e4m3fn)
            # 1x128 for A (M, K//128) -> col-major TMA aligned; 128x128 for B (N//128, K//128)
            sfa = torch.ones((M, K // 128), dtype=torch.float32, device="musa:0")
            sfa = deep_gemm.get_mn_major_tma_aligned_tensor(sfa)
            sfb = torch.ones((N // 128, K // 128), dtype=torch.float32, device="musa:0")
            d = torch.empty(M, N, dtype=torch.bfloat16, device="musa:0")
            ms_fp8 = bench_fn(lambda: deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d), warmup=5, iters=30)
            tf_fp8 = 2 * M * N * K / (ms_fp8 * 1e-3) / 1e12
            bw_fp8 = (M*K + K*N + 2*M*N) / (ms_fp8 * 1e-3) / 1e9
            print(f"  ({M:4d}x{K:4d}x{N:4d}): FP8 deep_gemm={tf_fp8:6.1f} TFLOPS ({bw_fp8:6.1f} GB/s, {ms_fp8:.3f}ms)")
            results["fp8_gemm"].append({"M": M, "N": N, "K": K, "tflops": round(tf_fp8, 2), "bw_gbs": round(bw_fp8, 2), "ms": round(ms_fp8, 4)})
            del a_fp8, b_fp8, sfa, sfb, d
        except Exception as e:
            print(f"  ({M:4d}x{K:4d}x{N:4d}): FP8 FAILED: {e}")

    # 4. FP8 MoE Masked Grouped GEMM (DeepSeek-V3/R1 EP8 local experts=32, Qwen3-MoE EP8 local experts=16)
    print("\n--- 4. FP8 MoE Masked Grouped GEMM (deep_gemm.m_grouped_fp8_gemm_nt_masked) ---")
    moe_configs = [
        ("DSv3-EP8-Up",   32, 32,  4096, 7168),
        ("DSv3-EP8-Down", 32, 32,  7168, 2048),
        ("DSv3-EP8-Down-M128", 32, 128, 7168, 2048),
        ("Qwen3-EP8-Up",  16, 64,  3072, 4096),
        ("Qwen3-EP8-Down",16, 64,  4096, 1536),
    ]
    for name, G, M_exp, N, K in moe_configs:
        try:
            a_fp8 = torch.randn(G, M_exp, K, dtype=torch.bfloat16, device="musa:0").to(torch.float8_e4m3fn)
            b_fp8 = torch.randn(G, N, K, dtype=torch.bfloat16, device="musa:0").to(torch.float8_e4m3fn)
            sfa = torch.ones((G, M_exp, K // 128), dtype=torch.float32, device="musa:0")
            sfa = deep_gemm.get_mn_major_tma_aligned_tensor(sfa)
            sfb = torch.ones((G, N // 128, K // 128), dtype=torch.float32, device="musa:0")
            d = torch.empty((G, M_exp, N), dtype=torch.bfloat16, device="musa:0")
            masked_m = torch.full((G,), M_exp, dtype=torch.int32, device="musa:0")
            ms_moe = bench_fn(lambda: deep_gemm.m_grouped_fp8_gemm_nt_masked((a_fp8, sfa), (b_fp8, sfb), d, masked_m, M_exp), warmup=5, iters=30)
            tf_moe = 2 * G * M_exp * N * K / (ms_moe * 1e-3) / 1e12
            print(f"  {name:18s} (G={G:2d}, M={M_exp:3d}, N={N:4d}, K={K:4d}): {tf_moe:6.1f} TFLOPS ({ms_moe:.3f} ms)")
            results["fp8_grouped_gemm"].append({"name": name, "G": G, "M": M_exp, "N": N, "K": K, "tflops": round(tf_moe, 2), "ms": round(ms_moe, 4)})
            del a_fp8, b_fp8, sfa, sfb, d, masked_m
        except Exception as e:
            print(f"  {name:18s}: FAILED: {e}")

    # 5. SM / MP Scaling via deep_gemm.set_num_sms (critical for SBO/TBO SM partitioning on 56 MPs!)
    print("\n--- 5. SM/MP Partitioning Scaling (FP8 4096x7168x7168 & MoE DSv3-EP8-Down-M128) ---")
    M, N, K = 4096, 7168, 7168
    a_fp8 = torch.randn(M, K, dtype=torch.bfloat16, device="musa:0").to(torch.float8_e4m3fn)
    b_fp8 = torch.randn(N, K, dtype=torch.bfloat16, device="musa:0").to(torch.float8_e4m3fn)
    sfa = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M, K // 128), dtype=torch.float32, device="musa:0"))
    sfb = torch.ones((N // 128, K // 128), dtype=torch.float32, device="musa:0")
    d = torch.empty(M, N, dtype=torch.bfloat16, device="musa:0")
    for n_sms in [56, 52, 48, 44, 40, 32, 28]:
        deep_gemm.set_num_sms(n_sms)
        ms = bench_fn(lambda: deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d), warmup=5, iters=25)
        tf = 2 * M * N * K / (ms * 1e-3) / 1e12
        print(f"  num_sms={n_sms:2d}/56 ({n_sms/56*100:5.1f}%): {tf:6.1f} TFLOPS ({ms:.3f} ms)")
        results["sm_scaling"].append({"num_sms": n_sms, "tflops": round(tf, 2), "ms": round(ms, 4)})
    deep_gemm.set_num_sms(None)

    # 6. Launch Overhead: Eager vs MUSA Graph
    print("\n--- 6. Kernel Launch Overhead (Eager vs MUSA Graph) ---")
    x = torch.ones(1024, dtype=torch.float32, device="musa:0")
    for n_ops in [50, 200, 1000]:
        def run_eager():
            for _ in range(n_ops):
                x.add_(1.0)
        ms_e = bench_fn(run_eager, warmup=3, iters=15)
        g = torch.musa.MUSAGraph()
        s = torch.musa.Stream()
        s.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(s):
            for _ in range(3): x.add_(1.0)
        torch.musa.current_stream().wait_stream(s)
        with torch.musa.graph(g):
            for _ in range(n_ops): x.add_(1.0)
        ms_g = bench_fn(lambda: g.replay(), warmup=5, iters=30)
        print(f"  chain={n_ops:4d} ops: eager={ms_e*1e3/n_ops:6.2f} us/op ({ms_e:.3f}ms) | graph={ms_g*1e3/n_ops:5.2f} us/op ({ms_g:.3f}ms) | speedup={ms_e/ms_g:.2f}x")
        results["launch_overhead"][str(n_ops)] = {"eager_us": round(ms_e*1e3/n_ops, 2), "graph_us": round(ms_g*1e3/n_ops, 2), "speedup": round(ms_e/ms_g, 2)}

    with open(str(Path(__file__).resolve().parents[1] / "results/01_roofline.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to /workspace/s5000-infer-opt/results/01_roofline.json")

if __name__ == "__main__":
    main()
