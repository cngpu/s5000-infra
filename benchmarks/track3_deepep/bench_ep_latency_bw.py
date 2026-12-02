from pathlib import Path
import json
import os
import torch
import torch_musa
import torch.distributed as dist
import deep_ep


def sync_max(val: float) -> float:
    vals = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(vals, float(val))
    return float(max(vals))


def bench_us(fn, warmup=10, iters=50):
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
    avg_us = (s.elapsed_time(e) * 1000.0) / iters
    return sync_max(avg_us)


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double() + 1.0, y.double() + 1.0
    denom = (x * x + y * y).sum()
    sim = 2.0 * (x * y).sum() / denom
    return float((1.0 - sim).item())


def make_balanced_topk(num_tokens: int, num_experts: int, top_k: int, rank: int, seed: int = 42):
    g = torch.Generator(device="musa")
    g.manual_seed(seed + rank * 1009)
    scores = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="musa", generator=g) + 0.1
    topk_weights, topk_idx = torch.topk(scores, top_k, dim=-1, largest=True, sorted=False)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_idx.to(torch.int64).contiguous(), topk_weights.to(torch.float32).contiguous()


def verify_normal_mode(buf, group, rank, world_size, hidden, num_experts=128, top_k=8, num_tokens=128):
    torch.manual_seed(1234 + rank)
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="musa")
    topk_idx, topk_weights = make_balanced_topk(num_tokens, num_experts, top_k, rank, seed=100)

    x_fp32 = x_bf16.float().view(num_tokens, hidden // 128, 128)
    amax = x_fp32.abs().amax(dim=-1).clamp(min=1e-4)
    scale = amax / 448.0
    x_fp8 = (x_fp32 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).view(num_tokens, hidden).to(torch.float8_e4m3fn)
    x_scales = scale.contiguous()

    num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = buf.get_dispatch_layout(topk_idx, num_experts)
    recv_x, recv_topk_idx, recv_topk_weights, _, handle, _ = buf.dispatch(
        x_bf16,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_tokens_per_rank=num_tokens_per_rank,
        num_tokens_per_expert=num_tokens_per_expert,
        is_token_in_rank=is_token_in_rank,
    )
    comb_x, _, _ = buf.combine(recv_x, handle)
    expected_mult = is_token_in_rank.sum(dim=-1, keepdim=True).to(torch.bfloat16)
    ref_bf16 = x_bf16 * expected_mult
    bf16_diff = calc_diff(comb_x, ref_bf16)
    bf16_max_abs = float((comb_x.float() - ref_bf16.float()).abs().max().item())

    (recv_fp8, recv_sc), _, _, _, handle_fp8, _ = buf.dispatch(
        (x_fp8, x_scales),
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_tokens_per_rank=num_tokens_per_rank,
        num_tokens_per_expert=num_tokens_per_expert,
        is_token_in_rank=is_token_in_rank,
    )
    recv_deq = (recv_fp8.float().view(-1, hidden // 128, 128) * recv_sc.unsqueeze(-1)).view(-1, hidden).to(torch.bfloat16)
    comb_fp8, _, _ = buf.combine(recv_deq, handle_fp8)
    fp8_diff = calc_diff(comb_fp8, ref_bf16)

    return {
        "hidden": hidden,
        "bf16_cosine_diff": round(sync_max(bf16_diff), 8),
        "bf16_max_abs_err": round(sync_max(bf16_max_abs), 6),
        "fp8_cosine_diff": round(sync_max(fp8_diff), 8),
        "bf16_pass": sync_max(bf16_diff) < 1e-4,
        "fp8_pass": sync_max(fp8_diff) < 5e-3,
    }


def verify_low_latency_mode(buf, rank, world_size, hidden, num_experts=128, top_k=8, num_tokens=128):
    torch.manual_seed(5678 + rank)
    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="musa")
    topk_idx, topk_weights = make_balanced_topk(num_tokens, num_experts, top_k, rank, seed=200)

    packed_recv_x, recv_count, handle, _, _ = buf.low_latency_dispatch(
        x_bf16, topk_idx, num_tokens, num_experts, use_fp8=False, async_finish=False, return_recv_hook=False
    )
    combined_bf16, _, _ = buf.low_latency_combine(
        packed_recv_x, topk_idx, topk_weights, handle, async_finish=False, return_recv_hook=False
    )
    bf16_diff = calc_diff(combined_bf16, x_bf16)

    (packed_fp8, packed_scales), recv_count_fp8, handle_fp8, _, _ = buf.low_latency_dispatch(
        x_bf16, topk_idx, num_tokens, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
        async_finish=False, return_recv_hook=False
    )
    (packed_fp8_f32, packed_scales_f32), recv_count_f32, handle_f32, _, _ = buf.low_latency_dispatch(
        x_bf16, topk_idx, num_tokens, num_experts, use_fp8=True, round_scale=False, use_ue8m0=False,
        async_finish=False, return_recv_hook=False
    )
    num_local_exp = num_experts // world_size
    deq = (packed_fp8_f32.float().view(num_local_exp, -1, hidden // 128, 128) * packed_scales_f32.unsqueeze(-1)).view(num_local_exp, -1, hidden).to(torch.bfloat16)
    combined_fp8, _, _ = buf.low_latency_combine(
        deq, topk_idx, topk_weights, handle_f32, async_finish=False, return_recv_hook=False
    )
    fp8_diff = calc_diff(combined_fp8, x_bf16)

    return {
        "hidden": hidden,
        "bf16_cosine_diff": round(sync_max(bf16_diff), 8),
        "fp8_cosine_diff": round(sync_max(fp8_diff), 8),
        "ue8m0_recv_count_match": bool((recv_count_fp8 == recv_count_f32).all().item()),
        "bf16_pass": sync_max(bf16_diff) < 1e-4,
        "fp8_pass": sync_max(fp8_diff) < 5e-3,
    }


def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.musa.set_device(rank)
    group = dist.new_group(list(range(world_size)), backend="mccl")

    num_experts = 128
    top_k = 8
    token_list = [1, 8, 32, 64, 128, 512, 2048]
    hidden_list = [2048, 7168]

    out = {
        "meta": {
            "world_size": world_size,
            "num_experts": num_experts,
            "top_k": top_k,
            "device_name": torch.musa.get_device_name(0),
            "num_sms": torch.musa.get_device_properties(0).multi_processor_count,
            "torch_version": torch.__version__,
            "torch_musa_version": torch_musa.__version__,
        },
        "correctness": {"normal": [], "low_latency": []},
        "benchmarks": [],
    }

    # --- Phase 1: Normal Mode Buffer ---
    if rank == 0:
        print("=== Phase 1: Normal Mode Correctness & Benchmark ===", flush=True)
    num_sms = 48
    nvl_bytes = int(2e9)
    normal_buf = deep_ep.Buffer(group, num_nvl_bytes=nvl_bytes, num_rdma_bytes=0, explicitly_destroy=True)
    normal_buf.set_num_sms(num_sms)

    for hidden in hidden_list:
        c = verify_normal_mode(normal_buf, group, rank, world_size, hidden, num_experts, top_k, num_tokens=128)
        out["correctness"]["normal"].append(c)
        if rank == 0:
            print(f"[Correctness Normal hidden={hidden}] {c}", flush=True)

    normal_results = {}
    for hidden in hidden_list:
        for n_tok in token_list:
            x_bf16 = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device="musa")
            x_fp8 = x_bf16.to(torch.float8_e4m3fn)
            x_sc = torch.ones((n_tok, hidden // 128), dtype=torch.float32, device="musa")
            topk_idx, topk_weights = make_balanced_topk(n_tok, num_experts, top_k, rank, seed=300 + n_tok)

            num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = normal_buf.get_dispatch_layout(topk_idx, num_experts)
            iters = 60 if n_tok <= 128 else (30 if n_tok <= 512 else 20)

            recv_bf16, _, _, _, handle_bf16, _ = normal_buf.dispatch(
                x_bf16, topk_idx=topk_idx, topk_weights=topk_weights,
                num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_expert=num_tokens_per_expert,
                is_token_in_rank=is_token_in_rank,
            )
            (recv_fp8, recv_fp8_sc), _, _, _, handle_fp8, _ = normal_buf.dispatch(
                (x_fp8, x_sc), topk_idx=topk_idx, topk_weights=topk_weights,
                num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_expert=num_tokens_per_expert,
                is_token_in_rank=is_token_in_rank,
            )
            n_recv_tok = recv_bf16.size(0)
            bf16_bytes = n_recv_tok * hidden * 2
            fp8_bytes = n_recv_tok * (hidden * 1 + (hidden // 128) * 4)

            t_layout = bench_us(lambda: normal_buf.get_dispatch_layout(topk_idx, num_experts), warmup=5, iters=iters)
            t_disp_bf16 = bench_us(lambda: normal_buf.dispatch(x_bf16, handle=handle_bf16), warmup=5, iters=iters)
            t_disp_fp8 = bench_us(lambda: normal_buf.dispatch((x_fp8, x_sc), handle=handle_fp8), warmup=5, iters=iters)
            t_comb_bf16 = bench_us(lambda: normal_buf.combine(recv_bf16, handle_bf16), warmup=5, iters=iters)

            normal_results[(hidden, n_tok)] = {
                "recv_tokens": int(n_recv_tok),
                "layout_us": round(t_layout, 2),
                "dispatch_bf16_us": round(t_disp_bf16, 2),
                "dispatch_fp8_us": round(t_disp_fp8, 2),
                "combine_bf16_us": round(t_comb_bf16, 2),
                "dispatch_bf16_bw_gbs": round(bf16_bytes / (t_disp_bf16 * 1e-6) / 1e9, 2),
                "dispatch_fp8_bw_gbs": round(fp8_bytes / (t_disp_fp8 * 1e-6) / 1e9, 2),
                "combine_bf16_bw_gbs": round(bf16_bytes / (t_comb_bf16 * 1e-6) / 1e9, 2),
            }
            if rank == 0:
                r = normal_results[(hidden, n_tok)]
                print(
                    f"  [Normal h={hidden} T={n_tok:4d}] "
                    f"disp_bf16={r['dispatch_bf16_us']:7.1f}us ({r['dispatch_bf16_bw_gbs']:5.1f}GB/s) | "
                    f"disp_fp8={r['dispatch_fp8_us']:7.1f}us ({r['dispatch_fp8_bw_gbs']:5.1f}GB/s) | "
                    f"comb={r['combine_bf16_us']:7.1f}us ({r['combine_bf16_bw_gbs']:5.1f}GB/s)",
                    flush=True,
                )

    normal_buf.destroy()
    del normal_buf
    torch.musa.empty_cache()
    dist.barrier()

    # --- Phase 2: MCCL All-to-All Baseline ---
    if rank == 0:
        print("\n=== Phase 2: MCCL All-to-All Baseline ===", flush=True)
    mccl_results = {}
    for hidden in hidden_list:
        for n_tok in token_list:
            iters = 60 if n_tok <= 128 else (30 if n_tok <= 512 else 20)
            in_bf16 = torch.randn((n_tok * top_k, hidden), dtype=torch.bfloat16, device="musa")
            out_bf16 = torch.empty_like(in_bf16)
            in_fp8 = torch.empty((n_tok * top_k, hidden), dtype=torch.uint8, device="musa")
            out_fp8 = torch.empty_like(in_fp8)

            n_dedup = max(world_size, (normal_results[(hidden, n_tok)]["recv_tokens"] // world_size) * world_size)
            in_bf16_dedup = torch.randn((n_dedup, hidden), dtype=torch.bfloat16, device="musa")
            out_bf16_dedup = torch.empty_like(in_bf16_dedup)

            t_mccl_bf16_topk = bench_us(lambda: dist.all_to_all_single(out_bf16, in_bf16, group=group), warmup=5, iters=iters)
            t_mccl_fp8_topk = bench_us(lambda: dist.all_to_all_single(out_fp8, in_fp8, group=group), warmup=5, iters=iters)
            t_mccl_bf16_dedup = bench_us(lambda: dist.all_to_all_single(out_bf16_dedup, in_bf16_dedup, group=group), warmup=5, iters=iters)

            bytes_bf16_topk = n_tok * top_k * hidden * 2
            bytes_fp8_topk = n_tok * top_k * hidden * 1
            bytes_bf16_dedup = n_dedup * hidden * 2
            mccl_results[(hidden, n_tok)] = {
                "a2a_bf16_topk_us": round(t_mccl_bf16_topk, 2),
                "a2a_bf16_topk_bw_gbs": round(bytes_bf16_topk / (t_mccl_bf16_topk * 1e-6) / 1e9, 2),
                "a2a_fp8_topk_us": round(t_mccl_fp8_topk, 2),
                "a2a_fp8_topk_bw_gbs": round(bytes_fp8_topk / (t_mccl_fp8_topk * 1e-6) / 1e9, 2),
                "a2a_bf16_dedup_us": round(t_mccl_bf16_dedup, 2),
                "a2a_bf16_dedup_bw_gbs": round(bytes_bf16_dedup / (t_mccl_bf16_dedup * 1e-6) / 1e9, 2),
            }
            if rank == 0:
                r = mccl_results[(hidden, n_tok)]
                print(
                    f"  [MCCL   h={hidden} T={n_tok:4d}] "
                    f"bf16_topk={r['a2a_bf16_topk_us']:7.1f}us ({r['a2a_bf16_topk_bw_gbs']:5.1f}GB/s) | "
                    f"fp8_topk={r['a2a_fp8_topk_us']:7.1f}us ({r['a2a_fp8_topk_bw_gbs']:5.1f}GB/s) | "
                    f"bf16_dedup={r['a2a_bf16_dedup_us']:7.1f}us",
                    flush=True,
                )

    dist.barrier()

    # --- Phase 3: Low-Latency Mode ---
    if rank == 0:
        print("\n=== Phase 3: Low-Latency Mode Correctness & Benchmark ===", flush=True)
    hint_512 = deep_ep.Buffer.get_low_latency_rdma_size_hint(512, 7168, world_size, num_experts)
    hint_2048 = deep_ep.Buffer.get_low_latency_rdma_size_hint(2048, 7168, world_size, num_experts)
    if rank == 0:
        print(f"  LL buffer hint: T=512 -> {hint_512/1e6:.1f} MB, T=2048 -> {hint_2048/1e6:.1f} MB", flush=True)
    if hint_2048 < 16e9:
        max_ll_tok = 2048
        rdma_bytes = hint_2048
    else:
        max_ll_tok = 512
        rdma_bytes = hint_512

    ll_buf = deep_ep.Buffer(
        group,
        num_rdma_bytes=rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=num_experts // world_size,
        allow_nvlink_for_low_latency_mode=True,
        explicitly_destroy=True,
    )

    for hidden in hidden_list:
        ll_buf.clean_low_latency_buffer(128, hidden, num_experts)
        c = verify_low_latency_mode(ll_buf, rank, world_size, hidden, num_experts, top_k, num_tokens=128)
        out["correctness"]["low_latency"].append(c)
        if rank == 0:
            print(f"[Correctness LL hidden={hidden}] {c}", flush=True)

    ll_results = {}
    for hidden in hidden_list:
        for n_tok in token_list:
            if n_tok > max_ll_tok:
                ll_results[(hidden, n_tok)] = {"skipped": f"exceeds max_ll_tok={max_ll_tok}"}
                continue
            try:
                ll_buf.clean_low_latency_buffer(n_tok, hidden, num_experts)
                x_bf16 = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device="musa")
                topk_idx, topk_weights = make_balanced_topk(n_tok, num_experts, top_k, rank, seed=400 + n_tok)
                iters = 60 if n_tok <= 128 else (30 if n_tok <= 512 else 15)

                p_x, _, h_bf16, _, _ = ll_buf.low_latency_dispatch(
                    x_bf16, topk_idx, n_tok, num_experts, use_fp8=False, async_finish=False, return_recv_hook=False
                )
                c_x, _, _ = ll_buf.low_latency_combine(
                    p_x, topk_idx, topk_weights, h_bf16, async_finish=False, return_recv_hook=False
                )
                diff_check = sync_max(calc_diff(c_x, x_bf16))

                def run_disp_bf16():
                    return ll_buf.low_latency_dispatch(
                        x_bf16, topk_idx, n_tok, num_experts, use_fp8=False, async_finish=False, return_recv_hook=False
                    )

                def run_disp_fp8():
                    return ll_buf.low_latency_dispatch(
                        x_bf16, topk_idx, n_tok, num_experts, use_fp8=True, round_scale=True, use_ue8m0=True,
                        async_finish=False, return_recv_hook=False
                    )

                def run_comb():
                    return ll_buf.low_latency_combine(
                        p_x, topk_idx, topk_weights, h_bf16, async_finish=False, return_recv_hook=False
                    )

                t_ll_disp_bf16 = bench_us(run_disp_bf16, warmup=5, iters=iters)
                t_ll_disp_fp8 = bench_us(run_disp_fp8, warmup=5, iters=iters)
                t_ll_comb = bench_us(run_comb, warmup=5, iters=iters)

                bf16_bytes = n_tok * top_k * hidden * 2
                fp8_bytes = n_tok * top_k * (hidden * 1 + (hidden // 128) * 4)

                ll_results[(hidden, n_tok)] = {
                    "correctness_diff": round(diff_check, 8),
                    "pass": diff_check < 1e-4,
                    "dispatch_bf16_us": round(t_ll_disp_bf16, 2),
                    "dispatch_fp8_us": round(t_ll_disp_fp8, 2),
                    "combine_bf16_us": round(t_ll_comb, 2),
                    "dispatch_bf16_bw_gbs": round(bf16_bytes / (t_ll_disp_bf16 * 1e-6) / 1e9, 2),
                    "dispatch_fp8_bw_gbs": round(fp8_bytes / (t_ll_disp_fp8 * 1e-6) / 1e9, 2),
                    "combine_bf16_bw_gbs": round(bf16_bytes / (t_ll_comb * 1e-6) / 1e9, 2),
                }
                if rank == 0:
                    r = ll_results[(hidden, n_tok)]
                    print(
                        f"  [LL     h={hidden} T={n_tok:4d}] "
                        f"disp_bf16={r['dispatch_bf16_us']:7.1f}us ({r['dispatch_bf16_bw_gbs']:5.1f}GB/s) | "
                        f"disp_fp8={r['dispatch_fp8_us']:7.1f}us ({r['dispatch_fp8_bw_gbs']:5.1f}GB/s) | "
                        f"comb={r['combine_bf16_us']:7.1f}us ({r['combine_bf16_bw_gbs']:5.1f}GB/s) | pass={r['pass']}",
                        flush=True,
                    )
            except Exception as ex:
                ll_results[(hidden, n_tok)] = {"error": repr(ex)}
                if rank == 0:
                    print(f"  [LL     h={hidden} T={n_tok:4d}] ERROR: {repr(ex)}", flush=True)

    ll_buf.destroy()
    del ll_buf
    dist.barrier()

    for hidden in hidden_list:
        for n_tok in token_list:
            n_r = normal_results[(hidden, n_tok)]
            m_r = mccl_results[(hidden, n_tok)]
            l_r = ll_results[(hidden, n_tok)]
            entry = {
                "hidden": hidden,
                "num_tokens": n_tok,
                "normal": n_r,
                "low_latency": l_r,
                "mccl": m_r,
                "speedup_normal_fp8_disp_vs_mccl_fp8_topk": round(m_r["a2a_fp8_topk_us"] / n_r["dispatch_fp8_us"], 2),
                "speedup_normal_bf16_comb_vs_mccl_bf16_topk": round(m_r["a2a_bf16_topk_us"] / n_r["combine_bf16_us"], 2),
            }
            if "dispatch_fp8_us" in l_r:
                entry["speedup_ll_fp8_disp_vs_mccl_fp8_topk"] = round(m_r["a2a_fp8_topk_us"] / l_r["dispatch_fp8_us"], 2)
                entry["speedup_ll_bf16_comb_vs_mccl_bf16_topk"] = round(m_r["a2a_bf16_topk_us"] / l_r["combine_bf16_us"], 2)
            out["benchmarks"].append(entry)

    if rank == 0:
        out_path = str(Path(__file__).resolve().parent / "latency_bw_results.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved {out_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
