from pathlib import Path
import json
import os
import time

def bench_dist(fn, warmup=10, iters=50):
    import torch
    import torch.distributed as dist

    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.musa.synchronize()
    ms = start.elapsed_time(end) / iters
    # Take max across ranks
    t = torch.tensor([ms], dtype=torch.float32, device="musa")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())

def main():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 2:
        raise SystemExit(f"WORLD_SIZE={world_size}. Launch with torchrun --nproc-per-node=2 or more.")
    try:
        import torch
        import torch_musa
        import torch.distributed as dist
    except ImportError as exc:
        raise SystemExit(f"WORLD_SIZE={world_size}, but torch_musa is unavailable: {exc}") from None
    gpu_count = torch.musa.device_count()
    if not 0 <= local_rank < local_world_size <= gpu_count:
        raise SystemExit(f"WORLD_SIZE={world_size}, LOCAL_WORLD_SIZE={local_world_size}, "
                         f"LOCAL_RANK={local_rank}, visible MUSA GPUs={gpu_count}. "
                         "Use one process per visible GPU on this node.")
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()

    results = {"world_size": world_size, "all_reduce": [], "all_to_all": [], "all_gather": [], "reduce_scatter": []}

    sizes_bytes = [
        16 * 1024,          # 16 KB (decode bs=1 hidden=7168 bf16 = 14 KB)
        64 * 1024,          # 64 KB (decode bs=4)
        256 * 1024,         # 256 KB (decode bs=16)
        1024 * 1024,        # 1 MB (decode bs=64)
        4 * 1024 * 1024,    # 4 MB (decode bs=256)
        16 * 1024 * 1024,   # 16 MB (prefill 1K tokens)
        64 * 1024 * 1024,   # 64 MB (prefill 4K tokens)
        256 * 1024 * 1024,  # 256 MB (large prefill)
    ]

    if rank == 0:
        print(f"=== 8-GPU MTLink Communication Benchmark (world_size={world_size}, backend=mccl) ===")
        print("\n--- 1. MCCL AllReduce (BF16) ---")
    for nbytes in sizes_bytes:
        numel = nbytes // 2
        x = torch.randn(numel, dtype=torch.bfloat16, device="musa")
        iters = 50 if nbytes <= 16 * 1024 * 1024 else 20
        ms = bench_dist(lambda: dist.all_reduce(x), warmup=10, iters=iters)
        algbw = nbytes / (ms * 1e-3) / 1e9
        busbw = algbw * 2.0 * (world_size - 1) / world_size
        if rank == 0:
            print(f"  Size={nbytes/1024:9.1f} KB: {ms:7.3f} ms | algbw={algbw:6.1f} GB/s | busbw={busbw:6.1f} GB/s")
            results["all_reduce"].append({"bytes": nbytes, "ms": round(ms, 4), "algbw_gbs": round(algbw, 2), "busbw_gbs": round(busbw, 2)})
        del x

    if rank == 0:
        print("\n--- 2. MCCL All-to-All (BF16, total send per rank = Size) ---")
    for nbytes in sizes_bytes:
        # Ensure divisible by world_size
        numel = (nbytes // 2 // world_size) * world_size
        actual_bytes = numel * 2
        inp = torch.randn(numel, dtype=torch.bfloat16, device="musa")
        out = torch.empty_like(inp)
        iters = 50 if nbytes <= 16 * 1024 * 1024 else 20
        ms = bench_dist(lambda: dist.all_to_all_single(out, inp), warmup=10, iters=iters)
        # Unidirectional off-chip bytes sent per GPU = (W-1)/W * actual_bytes; bidirectional = 2x
        uni_bw = (actual_bytes * (world_size - 1) / world_size) / (ms * 1e-3) / 1e9
        bi_bw = 2.0 * uni_bw
        if rank == 0:
            print(f"  Size={actual_bytes/1024:9.1f} KB: {ms:7.3f} ms | uni_offchip={uni_bw:6.1f} GB/s | bi_offchip={bi_bw:6.1f} GB/s")
            results["all_to_all"].append({"bytes": actual_bytes, "ms": round(ms, 4), "uni_gbs": round(uni_bw, 2), "bi_gbs": round(bi_bw, 2)})
        del inp, out

    if rank == 0:
        print("\n--- 3. MCCL AllGather & ReduceScatter (BF16, total gathered = Size) ---")
    for nbytes in [1024*1024, 4*1024*1024, 16*1024*1024, 64*1024*1024, 256*1024*1024]:
        total_numel = (nbytes // 2 // world_size) * world_size
        shard_numel = total_numel // world_size
        actual_bytes = total_numel * 2
        shard = torch.randn(shard_numel, dtype=torch.bfloat16, device="musa")
        full = torch.empty(total_numel, dtype=torch.bfloat16, device="musa")
        iters = 40 if nbytes <= 16*1024*1024 else 15
        ms_ag = bench_dist(lambda: dist.all_gather_into_tensor(full, shard), warmup=8, iters=iters)
        ms_rs = bench_dist(lambda: dist.reduce_scatter_tensor(shard, full), warmup=8, iters=iters)
        bw_ag = (actual_bytes * (world_size - 1) / world_size) / (ms_ag * 1e-3) / 1e9
        bw_rs = (actual_bytes * (world_size - 1) / world_size) / (ms_rs * 1e-3) / 1e9
        if rank == 0:
            print(f"  Total={actual_bytes/1024/1024:6.1f} MB: AG={ms_ag:6.3f}ms ({bw_ag:5.1f} GB/s) | RS={ms_rs:6.3f}ms ({bw_rs:5.1f} GB/s)")
            results["all_gather"].append({"bytes": actual_bytes, "ms": round(ms_ag, 4), "busbw_gbs": round(bw_ag, 2)})
            results["reduce_scatter"].append({"bytes": actual_bytes, "ms": round(ms_rs, 4), "busbw_gbs": round(bw_rs, 2)})
        del shard, full

    if rank == 0:
        with open(str(Path(__file__).resolve().parents[1] / "results/02_comm_mtlink.json"), "w") as f:
            json.dump(results, f, indent=2)
        print("\nSaved results to results/02_comm_mtlink.json")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
