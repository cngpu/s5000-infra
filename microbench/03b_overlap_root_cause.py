import os
import torch
import torch_musa
import torch.distributed as dist
import deep_gemm

def run_timeline_test(tag, comp_fn, comm_fn_async, use_async_op=True, iters=15):
    rank = dist.get_rank()
    comp_s = torch.musa.Stream()
    comm_s = torch.musa.Stream(priority=-1)

    # Warmup
    for _ in range(5):
        comp_fn()
        w = comm_fn_async(use_async_op)
        if w is not None: w.wait()
    torch.musa.synchronize()
    dist.barrier()

    # Solo timings
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record();
    for _ in range(iters): comp_fn()
    e1.record(); torch.musa.synchronize()
    t_comp_solo = e0.elapsed_time(e1) / iters

    dist.barrier()
    e0.record()
    for _ in range(iters):
        w = comm_fn_async(use_async_op)
        if w is not None: w.wait()
    e1.record(); torch.musa.synchronize()
    t_comm_solo = e0.elapsed_time(e1) / iters

    # Overlap with detailed timeline on last iteration
    dist.barrier()
    ev_t0 = torch.musa.Event(enable_timing=True)
    ev_cs = torch.musa.Event(enable_timing=True)
    ev_ce = torch.musa.Event(enable_timing=True)
    ev_ks = torch.musa.Event(enable_timing=True)
    ev_ke = torch.musa.Event(enable_timing=True)
    ev_end = torch.musa.Event(enable_timing=True)

    tot_list, comp_in_ov, comm_in_ov = [], [], []
    for _ in range(iters):
        cur = torch.musa.current_stream()
        ev_t0.record(cur)
        comm_s.wait_event(ev_t0)
        comp_s.wait_event(ev_t0)
        with torch.musa.stream(comm_s):
            ev_ks.record(comm_s)
            w = comm_fn_async(use_async_op)
            if w is not None:
                # wait() enqueues stream dependency on comm_s
                w.wait()
            ev_ke.record(comm_s)
        with torch.musa.stream(comp_s):
            ev_cs.record(comp_s)
            comp_fn()
            ev_ce.record(comp_s)
        cur.wait_event(ev_ke)
        cur.wait_event(ev_ce)
        ev_end.record(cur)
        torch.musa.synchronize()
        tot_list.append(ev_t0.elapsed_time(ev_end))
        comp_in_ov.append(ev_cs.elapsed_time(ev_ce))
        comm_in_ov.append(ev_ks.elapsed_time(ev_ke))

    t_ov = sum(tot_list[3:]) / len(tot_list[3:])
    t_comp_ov = sum(comp_in_ov[3:]) / len(comp_in_ov[3:])
    t_comm_ov = sum(comm_in_ov[3:]) / len(comm_in_ov[3:])
    c_start = ev_t0.elapsed_time(ev_cs)
    c_end = ev_t0.elapsed_time(ev_ce)
    k_start = ev_t0.elapsed_time(ev_ks)
    k_end = ev_t0.elapsed_time(ev_ke)
    t_seq = t_comp_solo + t_comm_solo
    eff = (t_seq - t_ov) / min(t_comp_solo, t_comm_solo) * 100.0
    if rank == 0:
        print(f"[{tag}] solo: comp={t_comp_solo:.3f}ms, comm={t_comm_solo:.3f}ms (seq={t_seq:.3f}ms)")
        print(f"   ov={t_ov:.3f}ms (speedup={t_seq/t_ov:.2f}x, eff={eff:5.1f}%) | inside_ov: comp={t_comp_ov:.3f}ms ({t_comp_ov/t_comp_solo:.2f}x), comm={t_comm_ov:.3f}ms ({t_comm_ov/t_comm_solo:.2f}x)")
        print(f"   last-iter timeline: comp=[{c_start:.3f}, {c_end:.3f}]ms | comm=[{k_start:.3f}, {k_end:.3f}]ms")

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    torch.musa.set_device(rank)

    # Test 0: Pure Compute 2-Stream concurrency on GPU0 (small GEMMs: 512x2048x2048)
    if rank == 0:
        s1, s2 = torch.musa.Stream(), torch.musa.Stream()
        a1 = torch.randn(256, 2048, dtype=torch.bfloat16, device="musa")
        b1 = torch.randn(2048, 2048, dtype=torch.bfloat16, device="musa")
        a2 = torch.randn(256, 2048, dtype=torch.bfloat16, device="musa")
        b2 = torch.randn(2048, 2048, dtype=torch.bfloat16, device="musa")
        for _ in range(5): torch.mm(a1, b1); torch.mm(a2, b2)
        torch.musa.synchronize()
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record()
        for _ in range(30): torch.mm(a1, b1); torch.mm(a2, b2)
        e1.record(); torch.musa.synchronize()
        t_seq_mm = e0.elapsed_time(e1) / 30
        e0.record()
        for _ in range(30):
            ev = torch.musa.Event(); ev.record()
            s1.wait_event(ev); s2.wait_event(ev)
            with torch.musa.stream(s1): torch.mm(a1, b1); ev1 = torch.musa.Event(); ev1.record(s1)
            with torch.musa.stream(s2): torch.mm(a2, b2); ev2 = torch.musa.Event(); ev2.record(s2)
            torch.musa.current_stream().wait_event(ev1)
            torch.musa.current_stream().wait_event(ev2)
        e1.record(); torch.musa.synchronize()
        t_par_mm = e0.elapsed_time(e1) / 30
        print(f"=== GPU0 2-Stream Small BF16 GEMM (256x2048x2048): seq={t_seq_mm:.3f}ms, 2-stream={t_par_mm:.3f}ms (speedup={t_seq_mm/t_par_mm:.2f}x) ===")
    dist.barrier()

    # Large FP8 GEMM (4096x7168x7168) + A2A 64MB
    M, N, K = 4096, 7168, 7168
    a_fp8 = torch.randn(M, K, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    b_fp8 = torch.randn(N, K, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    sfa = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M, K // 128), dtype=torch.float32, device="musa"))
    sfb = torch.ones((N // 128, K // 128), dtype=torch.float32, device="musa")
    d_out = torch.empty(M, N, dtype=torch.bfloat16, device="musa")

    a2a_in = torch.randn(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out = torch.empty_like(a2a_in)
    ar_buf = torch.randn(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")

    env_tag = f"ACE={os.environ.get('MCCL_ACE_LARGE_SIZE_THRESHOLD', 'def')},CH={os.environ.get('MCCL_MAX_NCHANNELS', 'def')}"
    run_timeline_test(f"{env_tag}|FP8_4K+A2A_64M|async", lambda: deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d_out), lambda ao: dist.all_to_all_single(a2a_out, a2a_in, async_op=ao), True)
    run_timeline_test(f"{env_tag}|FP8_4K+AR_64M|async", lambda: deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d_out), lambda ao: dist.all_reduce(ar_buf, async_op=ao), True)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
