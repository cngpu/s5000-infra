from pathlib import Path
import json
import os
import torch
import torch_musa
import torch.distributed as dist
import deep_ep
import deep_gemm
import triton
import triton.language as tl


@triton.jit
def persistent_bf16_gemm_kernel(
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


def sync_max(val: float) -> float:
    vals = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(vals, float(val))
    return float(max(vals))


def bench_us(fn, warmup=5, iters=20):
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
    return sync_max((s.elapsed_time(e) * 1000.0) / iters)


def make_balanced_topk(num_tokens: int, num_experts: int, top_k: int, rank: int, seed: int = 888):
    g = torch.Generator(device="musa")
    g.manual_seed(seed + rank * 1009)
    scores = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="musa", generator=g) + 0.1
    topk_weights, topk_idx = torch.topk(scores, top_k, dim=-1, largest=True, sorted=False)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_idx.to(torch.int64).contiguous(), topk_weights.to(torch.float32).contiguous()


def measure_overlap(name, comm_alone_fn, comp_alone_fn, concurrent_fn, rank, warmup=5, iters=20):
    t_comm = bench_us(comm_alone_fn, warmup=warmup, iters=iters)
    t_comp = bench_us(comp_alone_fn, warmup=warmup, iters=iters)
    t_conc = bench_us(concurrent_fn, warmup=warmup, iters=iters)
    t_serial = t_comm + t_comp
    t_ideal = max(t_comm, t_comp)
    overlap_eff = (t_serial - t_conc) / min(t_comm, t_comp) * 100.0
    speedup = t_serial / t_conc
    rec = {
        "name": name,
        "comm_alone_us": round(t_comm, 2),
        "comp_alone_us": round(t_comp, 2),
        "serial_us": round(t_serial, 2),
        "ideal_us": round(t_ideal, 2),
        "concurrent_us": round(t_conc, 2),
        "overlap_eff_pct": round(overlap_eff, 2),
        "speedup_vs_serial": round(speedup, 3),
        "positive_overlap": bool(t_conc < t_serial),
    }
    if rank == 0:
        sign = "POSITIVE" if overlap_eff > 0 else "NEGATIVE"
        print(
            f"  [{sign:8s}] {name:58s} | comm={t_comm:6.1f}us comp={t_comp:6.1f}us | "
            f"serial={t_serial:6.1f}us conc={t_conc:6.1f}us | eff={overlap_eff:+6.1f}% ({speedup:.2f}x)",
            flush=True,
        )
    return rec


def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.musa.set_device(rank)
    group = dist.new_group(list(range(world_size)), backend="mccl")

    comp_stream = torch.musa.Stream(priority=0)
    comm_stream_hi = torch.musa.Stream(priority=-1)

    M2, N2, K2 = 1024, 7168, 7168
    a2 = torch.randn(M2, K2, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    b2 = torch.randn(N2, K2, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    sfa2 = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M2, K2 // 128), dtype=torch.float32, device="musa"))
    sfb2 = torch.ones((N2 // 128, K2 // 128), dtype=torch.float32, device="musa")
    d2 = torch.empty(M2, N2, dtype=torch.bfloat16, device="musa")

    G, M_exp, N_m, K_m = 32, 128, 7168, 2048
    ma = torch.randn(G, M_exp, K_m, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    mb = torch.randn(G, N_m, K_m, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    msfa = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((G, M_exp, K_m // 128), dtype=torch.float32, device="musa"))
    msfb = torch.ones((G, N_m // 128, K_m // 128), dtype=torch.float32, device="musa")
    md = torch.empty((G, M_exp, N_m), dtype=torch.bfloat16, device="musa")
    masked_m = torch.full((G,), M_exp, dtype=torch.int32, device="musa")

    Mt, Nt, Kt = 1024, 2048, 2048
    at = torch.randn(Mt, Kt, dtype=torch.bfloat16, device="musa")
    bt = torch.randn(Kt, Nt, dtype=torch.bfloat16, device="musa")
    ct = torch.empty(Mt, Nt, dtype=torch.bfloat16, device="musa")

    def run_triton_gemm(n_sms):
        persistent_bf16_gemm_kernel[(n_sms,)](
            at, bt, ct, Mt, Nt, Kt,
            at.stride(0), at.stride(1), bt.stride(0), bt.stride(1), ct.stride(0), ct.stride(1),
            NUM_SMS=n_sms, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
        )

    dg_dense_1k = lambda: deep_gemm.fp8_gemm_nt((a2, sfa2), (b2, sfb2), d2)
    dg_grouped = lambda: deep_gemm.m_grouped_fp8_gemm_nt_masked((ma, msfa), (mb, msfb), md, masked_m, M_exp)

    num_experts = 128
    top_k = 8
    hidden = 7168
    n_tok_ll = 128
    rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(n_tok_ll, hidden, world_size, num_experts)
    ll_buf = deep_ep.Buffer(
        group,
        num_rdma_bytes=rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=num_experts // world_size,
        allow_nvlink_for_low_latency_mode=True,
        explicitly_destroy=True,
    )
    ll_buf.clean_low_latency_buffer(n_tok_ll, hidden, num_experts)
    x_ll = torch.randn((n_tok_ll, hidden), dtype=torch.bfloat16, device="musa")
    topk_idx_ll, topk_w_ll = make_balanced_topk(n_tok_ll, num_experts, top_k, rank, seed=888)
    packed_x, _, handle_ll, _, _ = ll_buf.low_latency_dispatch(
        x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=False, async_finish=False, return_recv_hook=False
    )

    results = {
        "low_latency_hook_overlap": [],
        "low_latency_2stream_overlap": [],
    }

    # --- FIRST: Section 4 DualPipe return_recv_hook=True (single-stream, zero deadlock risk!) ---
    if rank == 0:
        print("=== SECTION 4: Low-Latency return_recv_hook=True (DualPipe pattern) ===", flush=True)
    os.environ.pop("DEEP_EP_LL_NUM_SMS", None)
    deep_gemm.set_num_sms(None)

    ll_disp_sync = lambda: ll_buf.low_latency_dispatch(
        x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
        async_finish=False, return_recv_hook=False
    )
    ll_comb_sync = lambda: ll_buf.low_latency_combine(
        packed_x, topk_idx_ll, topk_w_ll, handle_ll, async_finish=False, return_recv_hook=False
    )

    def ll_disp_hook(comp_fn):
        def _fn():
            out = ll_buf.low_latency_dispatch(
                x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
                async_finish=False, return_recv_hook=True
            )
            comp_fn()
            out[-1]()
        return _fn

    def ll_comb_hook(comp_fn):
        def _fn():
            out = ll_buf.low_latency_combine(
                packed_x, topk_idx_ll, topk_w_ll, handle_ll, async_finish=False, return_recv_hook=True
            )
            comp_fn()
            out[-1]()
        return _fn

    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_DispFP8(send)->Dense_FP8_1K->hook(recv)",
        ll_disp_sync, dg_dense_1k, ll_disp_hook(dg_dense_1k), rank
    ))
    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_DispFP8(send)->MoE_Grouped_FP8->hook(recv)",
        ll_disp_sync, dg_grouped, ll_disp_hook(dg_grouped), rank
    ))
    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_CombBF16(send)->MoE_Grouped_FP8->hook(recv)",
        ll_comb_sync, dg_grouped, ll_comb_hook(dg_grouped), rank
    ))
    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_CombBF16(send)->Triton_40SM->hook(recv)",
        ll_comb_sync, lambda: run_triton_gemm(40), ll_comb_hook(lambda: run_triton_gemm(40)), rank
    ))

    # --- SECOND: Section 3 Low-Latency 2-stream (strictly disjoint SM budgets + stock 56SM) ---
    if rank == 0:
        print("\n=== SECTION 3: Low-Latency 2-Stream Overlap (Disjoint SM & Stock 56SM) ===", flush=True)

    def make_2stream_conc(comm_fn, comp_fn, c_stream):
        ev0 = torch.musa.Event()
        ev_comm = torch.musa.Event()
        ev_comp = torch.musa.Event()
        def _conc():
            cur = torch.musa.current_stream()
            ev0.record(cur)
            c_stream.wait_event(ev0)
            comp_stream.wait_event(ev0)
            with torch.musa.stream(c_stream):
                comm_fn()
                ev_comm.record(c_stream)
            with torch.musa.stream(comp_stream):
                comp_fn()
                ev_comp.record(comp_stream)
            cur.wait_event(ev_comm)
            cur.wait_event(ev_comp)
        return _conc

    # Stock 56SM LL + deep_gemm
    os.environ.pop("DEEP_EP_LL_NUM_SMS", None)
    results["low_latency_2stream_overlap"].append(measure_overlap(
        "LL_DispFP8(ll=56SM,p=-1) + Dense_FP8_1K(dg=56SM)",
        ll_disp_sync, dg_dense_1k, make_2stream_conc(ll_disp_sync, dg_dense_1k, comm_stream_hi), rank
    ))
    results["low_latency_2stream_overlap"].append(measure_overlap(
        "LL_CombBF16(ll=56SM,p=-1) + MoE_Grouped_FP8(dg=56SM)",
        ll_comb_sync, dg_grouped, make_2stream_conc(ll_comb_sync, dg_grouped, comm_stream_hi), rank
    ))

    # Disjoint SM-budgeted LL_DispFP8 + Triton_GEMM (strictly ll_sms + comp_sms <= 48 < 56 -> NO deadlock!)
    for ll_sms, comp_sms in [(16, 32), (24, 24), (28, 24)]:
        os.environ["DEEP_EP_LL_NUM_SMS"] = str(ll_sms)
        results["low_latency_2stream_overlap"].append(measure_overlap(
            f"LL_DispFP8(ll={ll_sms:2d}SM,p=-1) + Triton_GEMM({comp_sms:2d}SM)",
            ll_disp_sync, lambda ns=comp_sms: run_triton_gemm(ns),
            make_2stream_conc(ll_disp_sync, lambda ns=comp_sms: run_triton_gemm(ns), comm_stream_hi), rank
        ))
        results["low_latency_2stream_overlap"].append(measure_overlap(
            f"LL_DispFP8(ll={ll_sms:2d}SM,p=-1) + Dense_FP8_1K(dg=56SM)",
            ll_disp_sync, dg_dense_1k, make_2stream_conc(ll_disp_sync, dg_dense_1k, comm_stream_hi), rank
        ))

    os.environ.pop("DEEP_EP_LL_NUM_SMS", None)
    ll_buf.destroy()
    del ll_buf
    dist.barrier()

    if rank == 0:
        out_path = str(Path(__file__).resolve().parent / "overlap_ll_results.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {out_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
