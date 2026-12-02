import torch, torch_musa, torch.distributed as dist
import triton, triton.language as tl

@triton.jit
def persistent_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    k_tiles = tl.cdiv(K, BLOCK_K)

    for tile_id in range(start_pid, num_tiles, NUM_SMS):
        pid_m = tile_id // num_pid_n
        pid_n = tile_id % num_pid_n
        offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, k_tiles):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + (offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn)
        tl.store(c_ptrs, acc.to(tl.bfloat16))

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    torch.musa.set_device(rank)

    M, N, K = 2048, 4096, 4096
    a = torch.randn(M, K, dtype=torch.bfloat16, device="musa")
    b = torch.randn(K, N, dtype=torch.bfloat16, device="musa")
    c = torch.empty(M, N, dtype=torch.bfloat16, device="musa")

    a2a_in = torch.randn(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out = torch.empty_like(a2a_in)

    comp_s = torch.musa.Stream()
    comm_s = torch.musa.Stream()

    comm_fn = lambda: dist.all_to_all_single(a2a_out, a2a_in, async_op=True)
    for _ in range(5): w = comm_fn(); w.wait()
    torch.musa.synchronize(); dist.barrier()
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(15): w = comm_fn(); w.wait()
    e1.record(); torch.musa.synchronize()
    t_comm = e0.elapsed_time(e1)/15

    if rank == 0:
        print(f"=== SM-Budgeted Persistent Tensor-Core BF16 GEMM (2048x4096x4096) + MCCL A2A 64MB (t_comm={t_comm:.3f}ms) ===")

    for num_sms in [56, 44, 36, 28, 20]:
        def gemm_fn(ns=num_sms):
            persistent_matmul_kernel[(ns,)](
                a, b, c, M, N, K,
                a.stride(0), a.stride(1),
                b.stride(0), b.stride(1),
                c.stride(0), c.stride(1),
                NUM_SMS=ns, BLOCK_M=128, BLOCK_N=128, BLOCK_K=32,
                num_warps=4, num_stages=2,
            )
        for _ in range(5): gemm_fn()
        torch.musa.synchronize(); dist.barrier()
        e0.record()
        for _ in range(15): gemm_fn()
        e1.record(); torch.musa.synchronize()
        t_comp = e0.elapsed_time(e1)/15
        tf = 2 * M * N * K / (t_comp * 1e-3) / 1e12

        dist.barrier()
        ev0, ev1, ev2 = torch.musa.Event(), torch.musa.Event(), torch.musa.Event()
        e0.record()
        for _ in range(15):
            cur = torch.musa.current_stream()
            ev0.record(cur)
            comp_s.wait_event(ev0); comm_s.wait_event(ev0)
            with torch.musa.stream(comp_s): gemm_fn(); ev2.record(comp_s)
            with torch.musa.stream(comm_s): w = comm_fn(); w.wait(); ev1.record(comm_s)
            cur.wait_event(ev1); cur.wait_event(ev2)
        e1.record(); torch.musa.synchronize()
        t_ov = e0.elapsed_time(e1)/15
        t_seq = t_comp + t_comm
        eff = (t_seq - t_ov) / min(t_comp, t_comm) * 100
        if rank == 0:
            print(f"  NUM_SMS={num_sms:2d}/56 ({tf:5.1f} TFLOPS): t_comp={t_comp:.3f}ms, t_comm={t_comm:.3f}ms, seq={t_seq:.3f}ms | ov={t_ov:.3f}ms | speedup={t_seq/t_ov:.2f}x | eff={eff:5.1f}%")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
