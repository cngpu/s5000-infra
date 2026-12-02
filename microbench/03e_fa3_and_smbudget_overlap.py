import torch, torch_musa, torch.distributed as dist
import mate, deep_gemm

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    torch.musa.set_device(rank)

    comp_s = torch.musa.Stream()
    comm_s = torch.musa.Stream()

    # 1. Test FlashAttention-3 (prefill/decode attention) + MCCL A2A 64MB!
    # Realistic GQA prefill: bs=4, seqlen=2048, nheads=32, nheads_k=8, headdim=128
    B, S, H, Hk, D = 4, 2048, 32, 8, 128
    q = torch.randn(B * S, H, D, dtype=torch.bfloat16, device="musa")
    k = torch.randn(B * S, Hk, D, dtype=torch.bfloat16, device="musa")
    v = torch.randn(B * S, Hk, D, dtype=torch.bfloat16, device="musa")
    cu = torch.arange(0, (B + 1) * S, S, dtype=torch.int32, device="musa")

    a2a_in = torch.randn(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out = torch.empty_like(a2a_in)

    def fa3_fn():
        return mate.flash_attn_varlen_func(q, k, v, cu, cu, S, S, causal=True)

    def comm_fn():
        return dist.all_to_all_single(a2a_out, a2a_in, async_op=True)

    # Also test smaller BF16 GEMM (Decode-like M=64, 128, 512, 1024) + MCCL A2A 16MB
    a2a_in16 = torch.randn(16 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out16 = torch.empty_like(a2a_in16)
    comm16_fn = lambda: dist.all_to_all_single(a2a_out16, a2a_in16, async_op=True)

    # Test cases
    M_s, N_s, K_s = 512, 7168, 7168
    a_s = torch.randn(M_s, K_s, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    b_s = torch.randn(N_s, K_s, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    sfa_s = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M_s, K_s // 128), dtype=torch.float32, device="musa"))
    sfb_s = torch.ones((N_s // 128, K_s // 128), dtype=torch.float32, device="musa")
    d_s = torch.empty(M_s, N_s, dtype=torch.bfloat16, device="musa")

    # Test BF16 torch.mm (2048x7168x7168) + MCCL A2A 64MB
    ab = torch.randn(2048, 7168, dtype=torch.bfloat16, device="musa")
    bb = torch.randn(7168, 7168, dtype=torch.bfloat16, device="musa")
    db = torch.empty(2048, 7168, dtype=torch.bfloat16, device="musa")

    pairs = [
        ("FA3_Prefill(4x2K) + A2A_64M", fa3_fn, comm_fn),
        ("FA3_Prefill(4x2K) + A2A_16M", fa3_fn, comm16_fn),
        ("BF16_torch.mm(2K) + A2A_64M", lambda: torch.mm(ab, bb, out=db), comm_fn),
        ("FP8_512x7Kx7K     + A2A_16M", lambda: deep_gemm.fp8_gemm_nt((a_s, sfa_s), (b_s, sfb_s), d_s), comm16_fn),
    ]

    for name, cfn, kfn in pairs:
        try:
            for _ in range(5):
                cfn(); w = kfn(); w.wait()
            torch.musa.synchronize(); dist.barrier()
            e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            e0.record()
            for _ in range(15): cfn()
            e1.record(); torch.musa.synchronize(); tc = e0.elapsed_time(e1)/15
            dist.barrier()
            e0.record()
            for _ in range(15): w = kfn(); w.wait()
            e1.record(); torch.musa.synchronize(); tk = e0.elapsed_time(e1)/15

            dist.barrier()
            ev0, ev1, ev2 = torch.musa.Event(), torch.musa.Event(), torch.musa.Event()
            e0.record()
            for _ in range(15):
                cur = torch.musa.current_stream()
                ev0.record(cur)
                comp_s.wait_event(ev0); comm_s.wait_event(ev0)
                with torch.musa.stream(comp_s): cfn(); ev2.record(comp_s)
                with torch.musa.stream(comm_s): w = kfn(); w.wait(); ev1.record(comm_s)
                cur.wait_event(ev1); cur.wait_event(ev2)
            e1.record(); torch.musa.synchronize(); tov = e0.elapsed_time(e1)/15
            tseq = tc + tk
            eff = (tseq - tov) / min(tc, tk) * 100
            if rank == 0:
                print(f"[{name:28s}] comp={tc:.3f}ms, comm={tk:.3f}ms, seq={tseq:.3f}ms | ov={tov:.3f}ms | speedup={tseq/tov:.2f}x | eff={eff:5.1f}%")
        except Exception as ex:
            if rank == 0:
                print(f"[{name:28s}] FAILED: {ex}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
