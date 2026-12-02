from pathlib import Path
import json
import torch
import torch_musa
import torch.distributed as dist
import deep_gemm

def sync_max_ms(ms_val):
    t = torch.tensor([ms_val], dtype=torch.float32, device="musa")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())

def bench_event(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return sync_max_ms(s.elapsed_time(e) / iters)

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.musa.set_device(rank)

    results = {"sm_check_deep": [], "overlap_cases": [], "graph_overlap": {}}

    # 0. Quick check: does deep_gemm.set_num_sms actually scale down to 16, 8, 4 MPs?
    if rank == 0:
        print("=== 0. Verify deep_gemm.set_num_sms() granular scaling (FP8 4096x7168x7168) ===")
    M, N, K = 4096, 7168, 7168
    a_fp8 = torch.randn(M, K, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    b_fp8 = torch.randn(N, K, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    sfa = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M, K // 128), dtype=torch.float32, device="musa"))
    sfb = torch.ones((N // 128, K // 128), dtype=torch.float32, device="musa")
    d_out = torch.empty(M, N, dtype=torch.bfloat16, device="musa")

    if rank == 0:
        for n_sms in [56, 48, 40, 32, 24, 16, 8, 4]:
            deep_gemm.set_num_sms(n_sms)
            s = torch.musa.Event(enable_timing=True)
            e = torch.musa.Event(enable_timing=True)
            for _ in range(5):
                deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d_out)
            torch.musa.synchronize()
            s.record()
            for _ in range(20):
                deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d_out)
            e.record()
            torch.musa.synchronize()
            ms = s.elapsed_time(e) / 20
            tf = 2 * M * N * K / (ms * 1e-3) / 1e12
            print(f"  num_sms={n_sms:2d}/56 (get_num_sms={deep_gemm.get_num_sms()}): {tf:6.1f} TFLOPS ({ms:.3f} ms)")
            results["sm_check_deep"].append({"num_sms": n_sms, "tflops": round(tf, 2), "ms": round(ms, 4)})
        deep_gemm.set_num_sms(None)
    dist.barrier()

    # Create compute stream & high-priority comm stream
    comp_stream = torch.musa.Stream(priority=0)
    comm_stream_hi = torch.musa.Stream(priority=-1)
    comm_stream_lo = torch.musa.Stream(priority=0)

    # Prepare MoE Grouped FP8 GEMM tensors (DSv3 EP8 Down M=128)
    G, M_exp, N_m, K_m = 32, 128, 7168, 2048
    ma = torch.randn(G, M_exp, K_m, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    mb = torch.randn(G, N_m, K_m, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    msfa = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((G, M_exp, K_m // 128), dtype=torch.float32, device="musa"))
    msfb = torch.ones((G, N_m // 128, K_m // 128), dtype=torch.float32, device="musa")
    md = torch.empty((G, M_exp, N_m), dtype=torch.bfloat16, device="musa")
    masked_m = torch.full((G,), M_exp, dtype=torch.int32, device="musa")

    # Comm buffers
    a2a_in_16m = torch.randn(16 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out_16m = torch.empty_like(a2a_in_16m)
    a2a_in_64m = torch.randn(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out_64m = torch.empty_like(a2a_in_64m)
    ar_16m = torch.randn(16 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")

    cases = [
        (
            "MoE_FP8_Grouped(0.36ms) + A2A_16MB(0.28ms)",
            lambda: deep_gemm.m_grouped_fp8_gemm_nt_masked((ma, msfa), (mb, msfb), md, masked_m, M_exp),
            lambda: dist.all_to_all_single(a2a_out_16m, a2a_in_16m),
        ),
        (
            "Dense_FP8_4K(0.65ms) + A2A_64MB(0.49ms)",
            lambda: deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d_out),
            lambda: dist.all_to_all_single(a2a_out_64m, a2a_in_64m),
        ),
        (
            "MoE_FP8_Grouped(0.36ms) + AllReduce_16MB(0.37ms)",
            lambda: deep_gemm.m_grouped_fp8_gemm_nt_masked((ma, msfa), (mb, msfb), md, masked_m, M_exp),
            lambda: dist.all_reduce(ar_16m),
        ),
    ]

    if rank == 0:
        print("\n=== 1. 2-Stream Compute + MCCL Communication Overlap Sweep ===")

    for case_name, comp_fn, comm_fn in cases:
        deep_gemm.set_num_sms(None)
        t_comp = bench_event(comp_fn, warmup=8, iters=25)
        t_comm = bench_event(comm_fn, warmup=8, iters=25)
        t_seq = t_comp + t_comm
        t_ideal = max(t_comp, t_comm)
        if rank == 0:
            print(f"\n[Case] {case_name}")
            print(f"  Baseline: T_comp={t_comp:.3f}ms, T_comm={t_comm:.3f}ms, T_seq={t_seq:.3f}ms, T_ideal={t_ideal:.3f}ms")

        case_rec = {"name": case_name, "t_comp": round(t_comp, 4), "t_comm": round(t_comm, 4), "t_seq": round(t_seq, 4), "sweeps": []}
        for prio_name, cstream in [("hi_prio", comm_stream_hi), ("def_prio", comm_stream_lo)]:
            for n_sms in [56, 52, 48, 44, 40, 32]:
                deep_gemm.set_num_sms(n_sms)
                ev_start = torch.musa.Event()
                ev_comm_done = torch.musa.Event()
                ev_comp_done = torch.musa.Event()

                def run_overlap():
                    cur = torch.musa.current_stream()
                    ev_start.record(cur)
                    cstream.wait_event(ev_start)
                    comp_stream.wait_event(ev_start)
                    with torch.musa.stream(cstream):
                        comm_fn()
                        ev_comm_done.record(cstream)
                    with torch.musa.stream(comp_stream):
                        comp_fn()
                        ev_comp_done.record(comp_stream)
                    cur.wait_event(ev_comm_done)
                    cur.wait_event(ev_comp_done)

                t_ov = bench_event(run_overlap, warmup=8, iters=25)
                saved = t_seq - t_ov
                eff = saved / min(t_comp, t_comm) * 100.0
                speedup = t_seq / t_ov
                if rank == 0:
                    print(f"  [{prio_name:8s} num_sms={n_sms:2d}] T_ov={t_ov:.3f}ms | speedup={speedup:.2f}x | overlap_eff={eff:5.1f}%")
                    case_rec["sweeps"].append({
                        "prio": prio_name, "num_sms": n_sms, "t_ov": round(t_ov, 4),
                        "speedup": round(speedup, 3), "overlap_eff_pct": round(eff, 1),
                    })
        deep_gemm.set_num_sms(None)
        if rank == 0:
            results["overlap_cases"].append(case_rec)

    # 2. MUSA Graph Capture of 2-Stream Overlap (FP8 Grouped GEMM + MCCL A2A 16MB)
    if rank == 0:
        print("\n=== 2. MUSA Graph Capture of 2-Stream Overlap ===")
    try:
        deep_gemm.set_num_sms(48)
        ev_s = torch.musa.Event()
        ev_c1 = torch.musa.Event()
        ev_c2 = torch.musa.Event()

        def step_overlap():
            cur = torch.musa.current_stream()
            ev_s.record(cur)
            comm_stream_hi.wait_event(ev_s)
            comp_stream.wait_event(ev_s)
            with torch.musa.stream(comm_stream_hi):
                dist.all_to_all_single(a2a_out_16m, a2a_in_16m)
                ev_c1.record(comm_stream_hi)
            with torch.musa.stream(comp_stream):
                deep_gemm.m_grouped_fp8_gemm_nt_masked((ma, msfa), (mb, msfb), md, masked_m, M_exp)
                ev_c2.record(comp_stream)
            cur.wait_event(ev_c1)
            cur.wait_event(ev_c2)

        # Warmup on capture stream
        cap_stream = torch.musa.Stream()
        cap_stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(cap_stream):
            for _ in range(5):
                step_overlap()
        torch.musa.current_stream().wait_stream(cap_stream)
        torch.musa.synchronize()
        dist.barrier()

        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g, stream=cap_stream):
            step_overlap()
        torch.musa.synchronize()
        dist.barrier()

        t_graph_ov = bench_event(lambda: g.replay(), warmup=10, iters=30)
        if rank == 0:
            print(f"  MUSA Graph 2-Stream Overlap SUCCESS! T_graph_ov={t_graph_ov:.3f}ms")
            results["graph_overlap"] = {"success": True, "t_graph_ov_ms": round(t_graph_ov, 4)}
    except Exception as e:
        if rank == 0:
            print(f"  MUSA Graph 2-Stream Overlap FAILED: {e}")
            results["graph_overlap"] = {"success": False, "error": str(e)}
    finally:
        deep_gemm.set_num_sms(None)

    if rank == 0:
        with open(str(Path(__file__).resolve().parents[1] / "results/03_overlap_feasibility.json"), "w") as f:
            json.dump(results, f, indent=2)
        print("\nSaved results to /workspace/s5000-infer-opt/results/03_overlap_feasibility.json")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
