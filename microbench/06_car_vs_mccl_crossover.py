from pathlib import Path
import json
import os

def bench_dist(fn, warmup=10, iters=50, *, group=None):
    import torch
    import torch.distributed as dist

    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    dist.barrier(group=group)
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    ms = s.elapsed_time(e) / iters
    t = torch.tensor([ms], dtype=torch.float32, device="musa")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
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
    if local_world_size < 2:
        raise SystemExit(f"LOCAL_WORLD_SIZE={local_world_size}. CAR requires at least two processes per node.")
    torch.musa.set_device(local_rank)
    from vllm_musa.distributed.device_communicators.musa_jit_custom_all_reduce import MusaJitCustomAllreduce

    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    # CAR exchanges GPU IPC handles, so both timings must use the same node-local peers.
    if local_world_size < world_size:
        gpu_group, _ = dist.new_subgroups(group_size=local_world_size, backend="mccl")
        cpu_group, _ = dist.new_subgroups(group_size=local_world_size, backend="gloo")
    else:
        gpu_group = None
        cpu_group = dist.new_group(backend="gloo")

    # Initialize MusaJitCustomAllreduce (max_size=128MB)
    car = MusaJitCustomAllreduce(group=cpu_group, device=torch.device(f"musa:{local_rank}"), max_size=128 * 1024 * 1024)
    assert not car.disabled, "MusaJitCustomAllreduce disabled!"

    sizes = [
        4 * 1024,           # 4 KB  (BS=1, H=2048 BF16)
        16 * 1024,          # 16 KB (BS=4, H=2048)
        32 * 1024,          # 32 KB (BS=8, H=2048)
        64 * 1024,          # 64 KB (BS=16)
        128 * 1024,         # 128 KB (BS=32)
        256 * 1024,         # 256 KB (BS=64)
        512 * 1024,         # 512 KB (BS=128)
        1024 * 1024,        # 1 MB (256 tokens)
        2 * 1024 * 1024,    # 2 MB (512 tokens)
        4 * 1024 * 1024,    # 4 MB (1024 tokens prefill)
        8 * 1024 * 1024,    # 8 MB (2048 tokens prefill)
        16 * 1024 * 1024,   # 16 MB (4096 tokens prefill)
        32 * 1024 * 1024,   # 32 MB (8192 tokens prefill)
        64 * 1024 * 1024,   # 64 MB (16384 tokens prefill)
    ]

    if rank == 0:
        print(f"=== {local_world_size}xS5000 Crossover Benchmark: MusaJitCustomAllreduce vs MCCL AllReduce (BF16) ===")
        print(f"{'Size':>10s} | {'CAR (us)':>10s} | {'MCCL (us)':>10s} | {'Winner':>8s} | {'Speedup':>8s}")
        print("-" * 58)

    rows = []
    for nbytes in sizes:
        numel = nbytes // 2
        x = torch.randn(numel, dtype=torch.bfloat16, device="musa")
        iters = 60 if nbytes <= 4 * 1024 * 1024 else 25
        us_car = bench_dist(lambda: car.custom_all_reduce(x), warmup=10, iters=iters, group=gpu_group) * 1000.0
        us_mccl = bench_dist(lambda: dist.all_reduce(x, group=gpu_group), warmup=10, iters=iters, group=gpu_group) * 1000.0
        winner = "CAR" if us_car < us_mccl else "MCCL"
        ratio = max(us_car, us_mccl) / min(us_car, us_mccl)
        if rank == 0:
            sz_str = f"{nbytes//1024} KB" if nbytes < 1024*1024 else f"{nbytes//(1024*1024)} MB"
            print(f"{sz_str:>10s} | {us_car:10.1f} | {us_mccl:10.1f} | {winner:>8s} | {ratio:7.2f}x")
            rows.append({"bytes": nbytes, "size": sz_str, "car_us": round(us_car, 2), "mccl_us": round(us_mccl, 2), "winner": winner, "speedup": round(ratio, 2)})
        del x

    if rank == 0:
        with open(str(Path(__file__).resolve().parents[1] / "results/06_car_vs_mccl_crossover.json"), "w") as f:
            json.dump(rows, f, indent=2)
        print("\nSaved to results/06_car_vs_mccl_crossover.json")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
