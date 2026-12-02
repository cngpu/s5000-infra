import torch, torch_musa, torch.distributed as dist
import triton, triton.language as tl

@triton.jit
def spin_kernel(x_ptr, y_ptr, n_elements, iters: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    val = tl.load(x_ptr + offs, mask=mask)
    for _ in range(iters):
        val = val * 1.00001 + 0.00001
    tl.store(y_ptr + offs, val, mask=mask)

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    torch.musa.set_device(rank)

    comp_s = torch.musa.Stream()
    comm_s = torch.musa.Stream()

    x = torch.ones(28 * 256, dtype=torch.float32, device="musa")
    y = torch.empty_like(x)
    a2a_in = torch.randn(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out = torch.empty_like(a2a_in)

    # Also test launch order: comm-first vs comp-first!
    comp_fn = lambda: spin_kernel[(28,)](x, y, x.numel(), iters=20000, BLOCK=256)
    comm_fn = lambda: dist.all_to_all_single(a2a_out, a2a_in, async_op=True)

    for _ in range(5):
        comp_fn(); w = comm_fn(); w.wait()
    torch.musa.synchronize(); dist.barrier()

    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(15): comp_fn()
    e1.record(); torch.musa.synchronize()
    t_comp = e0.elapsed_time(e1)/15

    dist.barrier()
    e0.record()
    for _ in range(15): w = comm_fn(); w.wait()
    e1.record(); torch.musa.synchronize()
    t_comm = e0.elapsed_time(e1)/15

    for order in ["comm_first", "comp_first"]:
        dist.barrier()
        ev0, ev1, ev2 = torch.musa.Event(), torch.musa.Event(), torch.musa.Event()
        e0.record()
        for _ in range(15):
            cur = torch.musa.current_stream()
            ev0.record(cur)
            comp_s.wait_event(ev0); comm_s.wait_event(ev0)
            if order == "comm_first":
                with torch.musa.stream(comm_s):
                    w = comm_fn(); w.wait(); ev1.record(comm_s)
                with torch.musa.stream(comp_s):
                    comp_fn(); ev2.record(comp_s)
            else:
                with torch.musa.stream(comp_s):
                    comp_fn(); ev2.record(comp_s)
                with torch.musa.stream(comm_s):
                    w = comm_fn(); w.wait(); ev1.record(comm_s)
            cur.wait_event(ev1); cur.wait_event(ev2)
        e1.record(); torch.musa.synchronize()
        t_ov = e0.elapsed_time(e1)/15
        t_seq = t_comp + t_comm
        eff = (t_seq - t_ov) / min(t_comp, t_comm) * 100
        if rank == 0:
            print(f"[Triton_28blk + MCCL_A2A_64M | {order:10s}] t_comp={t_comp:.3f}ms, t_comm={t_comm:.3f}ms, seq={t_seq:.3f}ms | ov={t_ov:.3f}ms | speedup={t_seq/t_ov:.2f}x | eff={eff:.1f}%")

    # Also test: what about launching FP8 GEMM FIRST then MCCL (comp_first vs comm_first)?
    import deep_gemm
    M, N, K = 4096, 7168, 7168
    a_fp8 = torch.randn(M, K, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    b_fp8 = torch.randn(N, K, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    sfa = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M, K // 128), dtype=torch.float32, device="musa"))
    sfb = torch.ones((N // 128, K // 128), dtype=torch.float32, device="musa")
    d_out = torch.empty(M, N, dtype=torch.bfloat16, device="musa")
    gemm_fn = lambda: deep_gemm.fp8_gemm_nt((a_fp8, sfa), (b_fp8, sfb), d_out)

    for _ in range(5): gemm_fn()
    torch.musa.synchronize(); dist.barrier()
    e0.record()
    for _ in range(15): gemm_fn()
    e1.record(); torch.musa.synchronize()
    t_gemm = e0.elapsed_time(e1)/15

    for order in ["comm_first", "comp_first"]:
        dist.barrier()
        ev0, ev1, ev2 = torch.musa.Event(), torch.musa.Event(), torch.musa.Event()
        e0.record()
        for _ in range(15):
            cur = torch.musa.current_stream()
            ev0.record(cur)
            comp_s.wait_event(ev0); comm_s.wait_event(ev0)
            if order == "comm_first":
                with torch.musa.stream(comm_s):
                    w = comm_fn(); w.wait(); ev1.record(comm_s)
                with torch.musa.stream(comp_s):
                    gemm_fn(); ev2.record(comp_s)
            else:
                with torch.musa.stream(comp_s):
                    gemm_fn(); ev2.record(comp_s)
                with torch.musa.stream(comm_s):
                    w = comm_fn(); w.wait(); ev1.record(comm_s)
            cur.wait_event(ev1); cur.wait_event(ev2)
        e1.record(); torch.musa.synchronize()
        t_ov = e0.elapsed_time(e1)/15
        t_seq = t_gemm + t_comm
        eff = (t_seq - t_ov) / min(t_gemm, t_comm) * 100
        if rank == 0:
            print(f"[FP8_GEMM_4K + MCCL_A2A_64M  | {order:10s}] t_comp={t_gemm:.3f}ms, t_comm={t_comm:.3f}ms, seq={t_seq:.3f}ms | ov={t_ov:.3f}ms | speedup={t_seq/t_ov:.2f}x | eff={eff:.1f}%")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
