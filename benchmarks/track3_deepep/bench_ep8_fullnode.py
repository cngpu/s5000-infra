from pathlib import Path
import json, os
import torch, torch_musa
import torch.distributed as dist
import deep_ep

def sync_max_us(us_val):
    t = torch.tensor([us_val], dtype=torch.float32, device="musa")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())

def bench_us(fn, warmup=10, iters=40):
    for _ in range(warmup): fn()
    torch.musa.synchronize(); dist.barrier()
    s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    return sync_max_us(s.elapsed_time(e) * 1000.0 / iters)

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 8, f"Expected 8 GPUs, got {world_size}"
    torch.musa.set_device(rank)
    group = dist.group.WORLD

    num_experts, top_k = 128, 8
    results = {"world_size": 8, "num_experts": num_experts, "top_k": top_k, "configs": []}

    for hidden in [2048, 7168]:
        # Create LL buffer (max_tokens=128)
        ll_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(128, hidden, world_size, num_experts)
        ll_buf = deep_ep.Buffer(group, num_rdma_bytes=ll_bytes, low_latency_mode=True, num_qps_per_rank=num_experts // world_size)
        # Create Normal buffer
        norm_buf = deep_ep.Buffer(group, int(2e9), 0, low_latency_mode=False)

        if rank == 0:
            print(f"\n=== 8xS5000 EP8 Full-Mesh Benchmark (hidden={hidden}, E={num_experts}, top_k={top_k}) ===")
            print(f"  {'T':>4s} | {'LL_DispFP8':>11s} | {'LL_CombBF16':>11s} | {'Norm_DispFP8':>12s} | {'Norm_CombBF16':>13s} | {'MCCL_FP8/BF16':>15s} | {'Best_vs_MCCL':>14s}")

        rows = []
        for T in [1, 8, 32, 64, 128, 512, 2048]:
            x = torch.randn(T, hidden, dtype=torch.bfloat16, device="musa")
            # Uniform-ish random top-k routing
            scores = torch.randn(T, num_experts, dtype=torch.float32, device="musa")
            topk_w, topk_idx = torch.topk(torch.softmax(scores, dim=-1), top_k, dim=-1)
            topk_idx = topk_idx.to(torch.int64)

            # MCCL baseline on [T*top_k, hidden]
            n_fp8 = ((T * top_k * hidden) // world_size) * world_size
            m_in_fp8 = torch.empty(n_fp8, dtype=torch.uint8, device="musa")
            m_out_fp8 = torch.empty_like(m_in_fp8)
            m_in_bf16 = torch.empty(n_fp8, dtype=torch.bfloat16, device="musa")
            m_out_bf16 = torch.empty_like(m_in_bf16)
            iters = 40 if T <= 128 else 20
            mccl_fp8 = bench_us(lambda: dist.all_to_all_single(m_out_fp8, m_in_fp8), warmup=8, iters=iters)
            mccl_bf16 = bench_us(lambda: dist.all_to_all_single(m_out_bf16, m_in_bf16), warmup=8, iters=iters)

            # Low-Latency mode (T <= 128)
            ll_disp_us, ll_comb_us = None, None
            if T <= 128:
                recv_x, recv_cnt, handle, _, _ = ll_buf.low_latency_dispatch(x, topk_idx, 128, num_experts, use_fp8=True)
                ll_disp_us = bench_us(lambda: ll_buf.low_latency_dispatch(x, topk_idx, 128, num_experts, use_fp8=True), warmup=8, iters=iters)
                x_recv_bf16 = recv_x[0].to(torch.bfloat16) if isinstance(recv_x, tuple) else recv_x
                ll_comb_us = bench_us(lambda: ll_buf.low_latency_combine(x_recv_bf16, topk_idx, topk_w, handle), warmup=8, iters=iters)

            # Normal mode
            num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = norm_buf.get_dispatch_layout(topk_idx, num_experts)
            x_fp8 = x.to(torch.float8_e4m3fn)
            x_scales = torch.ones((T, hidden // 128), dtype=torch.float32, device="musa")
            r_x, _, r_topk_w, _, norm_handle, _ = norm_buf.dispatch((x_fp8, x_scales), num_tokens_per_rank=num_tokens_per_rank, is_token_in_rank=is_token_in_rank, num_tokens_per_expert=num_tokens_per_expert, topk_idx=topk_idx, topk_weights=topk_w)
            norm_disp_us = bench_us(lambda: norm_buf.dispatch((x_fp8, x_scales), handle=norm_handle), warmup=8, iters=iters)
            r_bf16 = r_x[0].to(torch.bfloat16)
            norm_comb_us = bench_us(lambda: norm_buf.combine(r_bf16, norm_handle, topk_weights=r_topk_w), warmup=8, iters=iters)

            best_disp = min(v for v in [ll_disp_us, norm_disp_us] if v is not None)
            best_comb = min(v for v in [ll_comb_us, norm_comb_us] if v is not None)
            sp_d = mccl_fp8 / best_disp
            sp_c = mccl_bf16 / best_comb

            if rank == 0:
                ld_s = f"{ll_disp_us:8.1f} us" if ll_disp_us else "        N/A"
                lc_s = f"{ll_comb_us:8.1f} us" if ll_comb_us else "        N/A"
                print(f"  {T:4d} | {ld_s} | {lc_s} | {norm_disp_us:9.1f} us | {norm_comb_us:10.1f} us | {mccl_fp8:6.1f} / {mccl_bf16:6.1f} | {sp_d:5.2f}x / {sp_c:5.2f}x")
                rows.append({
                    "T": T, "ll_disp_fp8_us": round(ll_disp_us, 2) if ll_disp_us else None,
                    "ll_comb_bf16_us": round(ll_comb_us, 2) if ll_comb_us else None,
                    "norm_disp_fp8_us": round(norm_disp_us, 2), "norm_comb_bf16_us": round(norm_comb_us, 2),
                    "mccl_fp8_us": round(mccl_fp8, 2), "mccl_bf16_us": round(mccl_bf16, 2),
                    "speedup_disp": round(sp_d, 2), "speedup_comb": round(sp_c, 2),
                })

        if rank == 0:
            results["configs"].append({"hidden": hidden, "rows": rows})
        del ll_buf, norm_buf
        torch.musa.empty_cache()

    if rank == 0:
        with open(str(Path(__file__).resolve().parents[2] / "results/track3_ep8_fullnode.json"), "w") as f:
            json.dump(results, f, indent=2)
        print("\nSaved 8-GPU EP8 benchmark to /workspace/s5000-infer-opt/results/track3_ep8_fullnode.json")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
