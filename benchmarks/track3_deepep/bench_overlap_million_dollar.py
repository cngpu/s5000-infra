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


def bench_us(fn, warmup=6, iters=25):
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


def make_balanced_topk(num_tokens: int, num_experts: int, top_k: int, rank: int, seed: int = 42):
    g = torch.Generator(device="musa")
    g.manual_seed(seed + rank * 1009)
    scores = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="musa", generator=g) + 0.1
    topk_weights, topk_idx = torch.topk(scores, top_k, dim=-1, largest=True, sorted=False)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_idx.to(torch.int64).contiguous(), topk_weights.to(torch.float32).contiguous()


def measure_overlap(name, comm_alone_fn, comp_alone_fn, concurrent_fn, rank, warmup=6, iters=25):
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

    total_sms = torch.musa.get_device_properties(0).multi_processor_count
    comp_stream = torch.musa.Stream(priority=0)
    comm_stream_hi = torch.musa.Stream(priority=-1)
    comm_stream_0 = torch.musa.Stream(priority=0)

    # --- Compute workloads ---
    M1, N1, K1 = 4096, 7168, 7168
    a1 = torch.randn(M1, K1, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    b1 = torch.randn(N1, K1, dtype=torch.bfloat16, device="musa").to(torch.float8_e4m3fn)
    sfa1 = deep_gemm.get_mn_major_tma_aligned_tensor(torch.ones((M1, K1 // 128), dtype=torch.float32, device="musa"))
    sfb1 = torch.ones((N1 // 128, K1 // 128), dtype=torch.float32, device="musa")
    d1 = torch.empty(M1, N1, dtype=torch.bfloat16, device="musa")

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

    # Triton persistent GEMM (exact SM count control, ~450-600us at 40-52 SMs)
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

    results = {
        "meta": {"world_size": world_size, "total_sms": total_sms},
        "control_mccl": [],
        "normal_mode_overlap": [],
        "low_latency_overlap": [],
        "low_latency_hook_overlap": [],
    }

    # =========================================================================
    # SECTION 1: CONTROL BASELINE — MCCL All-to-All + FP8 GEMM / Triton GEMM
    # =========================================================================
    if rank == 0:
        print("=== SECTION 1: Control Baseline — MCCL All-to-All + GEMM ===", flush=True)
    a2a_in_32m = torch.randn(32 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="musa")
    a2a_out_32m = torch.empty_like(a2a_in_32m)

    deep_gemm.set_num_sms(None)
    mccl_comm = lambda: dist.all_to_all_single(a2a_out_32m, a2a_in_32m, group=group)
    dg_dense_4k = lambda: deep_gemm.fp8_gemm_nt((a1, sfa1), (b1, sfb1), d1)
    dg_dense_1k = lambda: deep_gemm.fp8_gemm_nt((a2, sfa2), (b2, sfb2), d2)
    dg_grouped = lambda: deep_gemm.m_grouped_fp8_gemm_nt_masked((ma, msfa), (mb, msfb), md, masked_m, M_exp)

    def make_mccl_conc(comp_fn, c_stream):
        ev0 = torch.musa.Event()
        ev_comp = torch.musa.Event()
        def _conc():
            cur = torch.musa.current_stream()
            ev0.record(cur)
            c_stream.wait_event(ev0)
            comp_stream.wait_event(ev0)
            with torch.musa.stream(c_stream):
                work = dist.all_to_all_single(a2a_out_32m, a2a_in_32m, group=group, async_op=True)
            with torch.musa.stream(comp_stream):
                comp_fn()
                ev_comp.record(comp_stream)
            work.wait()
            cur.wait_event(ev_comp)
        return _conc

    results["control_mccl"].append(measure_overlap(
        "MCCL_A2A_32MB + Dense_FP8_4K (dg_sms=56, prio=-1)",
        mccl_comm, dg_dense_4k, make_mccl_conc(dg_dense_4k, comm_stream_hi), rank
    ))
    results["control_mccl"].append(measure_overlap(
        "MCCL_A2A_32MB + MoE_Grouped_FP8 (dg_sms=56, prio=-1)",
        mccl_comm, dg_grouped, make_mccl_conc(dg_grouped, comm_stream_hi), rank
    ))
    deep_gemm.set_num_sms(40)
    results["control_mccl"].append(measure_overlap(
        "MCCL_A2A_32MB + MoE_Grouped_FP8 (dg_sms=40, prio=-1)",
        mccl_comm, dg_grouped, make_mccl_conc(dg_grouped, comm_stream_hi), rank
    ))
    deep_gemm.set_num_sms(None)
    results["control_mccl"].append(measure_overlap(
        "MCCL_A2A_32MB + Triton_Persistent_GEMM(40SM, prio=-1)",
        mccl_comm, lambda: run_triton_gemm(40), make_mccl_conc(lambda: run_triton_gemm(40), comm_stream_hi), rank
    ))
    del a2a_in_32m, a2a_out_32m
    torch.musa.empty_cache()

    # =========================================================================
    # SECTION 2: MT-DeepEP NORMAL MODE (P2P MTLink) + GEMM OVERLAP SWEEP
    # =========================================================================
    if rank == 0:
        print("\n=== SECTION 2: MT-DeepEP Normal Mode (P2P MTLink) + GEMM ===", flush=True)
    num_experts = 128
    top_k = 8
    n_tok_norm = 1024
    hidden = 7168
    normal_buf = deep_ep.Buffer(group, num_nvl_bytes=int(2e9), num_rdma_bytes=0, explicitly_destroy=True)

    x_bf16 = torch.randn((n_tok_norm, hidden), dtype=torch.bfloat16, device="musa")
    x_fp8 = x_bf16.to(torch.float8_e4m3fn)
    x_sc = torch.ones((n_tok_norm, hidden // 128), dtype=torch.float32, device="musa")
    topk_idx, topk_weights = make_balanced_topk(n_tok_norm, num_experts, top_k, rank, seed=777)
    num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = normal_buf.get_dispatch_layout(topk_idx, num_experts)

    def make_normal_ep_conc(ep_async_fn, comp_fn):
        ev0_m = torch.musa.Event()
        ev_comp = torch.musa.Event()
        def _conc():
            cur = torch.musa.current_stream()
            ev0_m.record(cur)
            prev_ep = normal_buf.capture()
            comp_stream.wait_event(ev0_m)
            ep_ev = ep_async_fn(prev_ep)
            with torch.musa.stream(comp_stream):
                comp_fn()
                ev_comp.record(comp_stream)
            ep_ev.current_stream_wait()
            cur.wait_event(ev_comp)
        return _conc

    for ep_sms in [4, 8, 16, 24, 32, 48]:
        normal_buf.set_num_sms(ep_sms)
        disp_cfg = deep_ep.Buffer.get_dispatch_config(world_size)
        comb_cfg = deep_ep.Buffer.get_combine_config(world_size)
        comp_sms_disjoint = max(4, total_sms - ep_sms)
        recv_bf16, _, _, _, handle_bf16, _ = normal_buf.dispatch(
            x_bf16, topk_idx=topk_idx, topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_expert=num_tokens_per_expert,
            is_token_in_rank=is_token_in_rank, config=disp_cfg,
        )
        (recv_fp8, recv_fp8_sc), _, _, _, handle_fp8, _ = normal_buf.dispatch(
            (x_fp8, x_sc), topk_idx=topk_idx, topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_expert=num_tokens_per_expert,
            is_token_in_rank=is_token_in_rank, config=disp_cfg,
        )

        ep_disp_fp8_alone = lambda cfg=disp_cfg: normal_buf.dispatch((x_fp8, x_sc), handle=handle_fp8, config=cfg)
        ep_disp_fp8_async = lambda prev, cfg=disp_cfg: normal_buf.dispatch((x_fp8, x_sc), handle=handle_fp8, config=cfg, previous_event=prev, async_finish=True)[-1]

        ep_comb_bf16_alone = lambda cfg=comb_cfg: normal_buf.combine(recv_bf16, handle_bf16, config=cfg)
        ep_comb_bf16_async = lambda prev, cfg=comb_cfg: normal_buf.combine(recv_bf16, handle_bf16, config=cfg, previous_event=prev, async_finish=True)[-1]

        triton_fn = lambda ns=comp_sms_disjoint: run_triton_gemm(ns)

        # Normal Dispatch FP8 + deep_gemm (56SM & disjoint) AND Triton (disjoint)
        deep_gemm.set_num_sms(None)
        results["normal_mode_overlap"].append(measure_overlap(
            f"Normal_DispFP8(ep={ep_sms:2d}SM) + MoE_Grouped_FP8(dg=56SM)",
            ep_disp_fp8_alone, dg_grouped, make_normal_ep_conc(ep_disp_fp8_async, dg_grouped), rank
        ))
        deep_gemm.set_num_sms(comp_sms_disjoint)
        results["normal_mode_overlap"].append(measure_overlap(
            f"Normal_DispFP8(ep={ep_sms:2d}SM) + MoE_Grouped_FP8(dg={comp_sms_disjoint:2d}SM)",
            ep_disp_fp8_alone, dg_grouped, make_normal_ep_conc(ep_disp_fp8_async, dg_grouped), rank
        ))
        deep_gemm.set_num_sms(None)
        results["normal_mode_overlap"].append(measure_overlap(
            f"Normal_DispFP8(ep={ep_sms:2d}SM) + Triton_GEMM({comp_sms_disjoint:2d}SM)",
            ep_disp_fp8_alone, triton_fn, make_normal_ep_conc(ep_disp_fp8_async, triton_fn), rank
        ))

        # Normal Combine BF16 + Dense FP8 4K (56SM & disjoint) AND Triton (disjoint)
        deep_gemm.set_num_sms(None)
        results["normal_mode_overlap"].append(measure_overlap(
            f"Normal_CombBF16(ep={ep_sms:2d}SM) + Dense_FP8_4K(dg=56SM)",
            ep_comb_bf16_alone, dg_dense_4k, make_normal_ep_conc(ep_comb_bf16_async, dg_dense_4k), rank
        ))
        deep_gemm.set_num_sms(comp_sms_disjoint)
        results["normal_mode_overlap"].append(measure_overlap(
            f"Normal_CombBF16(ep={ep_sms:2d}SM) + Dense_FP8_4K(dg={comp_sms_disjoint:2d}SM)",
            ep_comb_bf16_alone, dg_dense_4k, make_normal_ep_conc(ep_comb_bf16_async, dg_dense_4k), rank
        ))
        deep_gemm.set_num_sms(None)
        results["normal_mode_overlap"].append(measure_overlap(
            f"Normal_CombBF16(ep={ep_sms:2d}SM) + Triton_GEMM({comp_sms_disjoint:2d}SM)",
            ep_comb_bf16_alone, triton_fn, make_normal_ep_conc(ep_comb_bf16_async, triton_fn), rank
        ))

    normal_buf.destroy()
    del normal_buf, x_bf16, x_fp8, x_sc, recv_bf16, recv_fp8, recv_fp8_sc
    torch.musa.empty_cache()
    dist.barrier()

    # =========================================================================
    # SECTION 3: MT-DeepEP LOW-LATENCY MODE (P2P MTLink) + GEMM OVERLAP
    # =========================================================================
    if rank == 0:
        print("\n=== SECTION 3: MT-DeepEP Low-Latency Mode (P2P MTLink) + GEMM ===", flush=True)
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

    os.environ.pop("DEEP_EP_LL_NUM_SMS", None)
    deep_gemm.set_num_sms(None)

    ll_disp_fp8 = lambda: ll_buf.low_latency_dispatch(
        x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
        async_finish=False, return_recv_hook=False
    )
    ll_comb = lambda: ll_buf.low_latency_combine(
        packed_x, topk_idx_ll, topk_w_ll, handle_ll, async_finish=False, return_recv_hook=False
    )

    # Stock 56-SM Low-Latency 2-stream tests
    results["low_latency_overlap"].append(measure_overlap(
        "LL_DispFP8(ll=56SM,p=-1) + Dense_FP8_1K(dg=56SM)",
        ll_disp_fp8, dg_dense_1k, make_2stream_conc(ll_disp_fp8, dg_dense_1k, comm_stream_hi), rank
    ))
    results["low_latency_overlap"].append(measure_overlap(
        "LL_DispFP8(ll=56SM,p=-1) + Triton_GEMM(28SM)",
        ll_disp_fp8, lambda: run_triton_gemm(28), make_2stream_conc(ll_disp_fp8, lambda: run_triton_gemm(28), comm_stream_hi), rank
    ))
    results["low_latency_overlap"].append(measure_overlap(
        "LL_CombBF16(ll=56SM,p=-1) + MoE_Grouped_FP8(dg=56SM)",
        ll_comb, dg_grouped, make_2stream_conc(ll_comb, dg_grouped, comm_stream_hi), rank
    ))
    results["low_latency_overlap"].append(measure_overlap(
        "LL_CombBF16(ll=56SM,p=0) + MoE_Grouped_FP8(dg=56SM)",
        ll_comb, dg_grouped, make_2stream_conc(ll_comb, dg_grouped, comm_stream_0), rank
    ))
    results["low_latency_overlap"].append(measure_overlap(
        "LL_CombBF16(ll=56SM,p=-1) + Triton_GEMM(28SM)",
        ll_comb, lambda: run_triton_gemm(28), make_2stream_conc(ll_comb, lambda: run_triton_gemm(28), comm_stream_hi), rank
    ))

    # SM-budgeted Low-Latency Dispatch (ll=28SM + Triton 28SM, ll=16SM + Triton 40SM)
    for ll_sms in [28, 16]:
        os.environ["DEEP_EP_LL_NUM_SMS"] = str(ll_sms)
        comp_sms = total_sms - ll_sms
        results["low_latency_overlap"].append(measure_overlap(
            f"LL_DispFP8(ll={ll_sms:2d}SM,p=-1) + Dense_FP8_1K(dg=56SM)",
            ll_disp_fp8, dg_dense_1k, make_2stream_conc(ll_disp_fp8, dg_dense_1k, comm_stream_hi), rank
        ))
        results["low_latency_overlap"].append(measure_overlap(
            f"LL_DispFP8(ll={ll_sms:2d}SM,p=-1) + Triton_GEMM({comp_sms:2d}SM)",
            ll_disp_fp8, lambda ns=comp_sms: run_triton_gemm(ns),
            make_2stream_conc(ll_disp_fp8, lambda ns=comp_sms: run_triton_gemm(ns), comm_stream_hi), rank
        ))

    # =========================================================================
    # SECTION 4: DualPipe Hook-Based Overlap (return_recv_hook=True)
    # =========================================================================
    if rank == 0:
        print("\n=== SECTION 4: Low-Latency return_recv_hook=True (DualPipe pattern) ===", flush=True)
    os.environ.pop("DEEP_EP_LL_NUM_SMS", None)
    deep_gemm.set_num_sms(None)
    ll_buf.clean_low_latency_buffer(n_tok_ll, hidden, num_experts)
    packed_x, _, handle_ll, _, _ = ll_buf.low_latency_dispatch(
        x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=False, async_finish=False, return_recv_hook=False
    )

    def ll_disp_hook_overlap_dg():
        _, _, _, _, hook = ll_buf.low_latency_dispatch(
            x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
            async_finish=False, return_recv_hook=True
        )
        dg_dense_1k()
        hook()

    def ll_disp_hook_overlap_triton():
        _, _, _, _, hook = ll_buf.low_latency_dispatch(
            x_ll, topk_idx_ll, n_tok_ll, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
            async_finish=False, return_recv_hook=True
        )
        run_triton_gemm(40)
        hook()

    def ll_comb_hook_overlap_dg():
        _, _, hook = ll_buf.low_latency_combine(
            packed_x, topk_idx_ll, topk_w_ll, handle_ll, async_finish=False, return_recv_hook=True
        )
        dg_grouped()
        hook()

    def ll_comb_hook_overlap_triton():
        _, _, hook = ll_buf.low_latency_combine(
            packed_x, topk_idx_ll, topk_w_ll, handle_ll, async_finish=False, return_recv_hook=True
        )
        run_triton_gemm(40)
        hook()

    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_DispFP8(send)->Dense_FP8_1K->hook(recv)",
        ll_disp_fp8, dg_dense_1k, ll_disp_hook_overlap_dg, rank
    ))
    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_DispFP8(send)->Triton_40SM->hook(recv)",
        ll_disp_fp8, lambda: run_triton_gemm(40), ll_disp_hook_overlap_triton, rank
    ))
    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_CombBF16(send)->MoE_Grouped_FP8->hook(recv)",
        ll_comb, dg_grouped, ll_comb_hook_overlap_dg, rank
    ))
    results["low_latency_hook_overlap"].append(measure_overlap(
        "DualPipe_Hook: LL_CombBF16(send)->Triton_40SM->hook(recv)",
        ll_comb, lambda: run_triton_gemm(40), ll_comb_hook_overlap_triton, rank
    ))

    ll_buf.destroy()
    del ll_buf
    dist.barrier()

    if rank == 0:
        out_path = str(Path(__file__).resolve().parent / "overlap_results.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {out_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
