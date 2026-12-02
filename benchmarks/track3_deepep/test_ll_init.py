import os, torch, torch_musa, torch.distributed as dist, deep_ep

def main():
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.musa.set_device(rank)
    g = dist.new_group(list(range(world)), backend="mccl")
    nbytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(128, 7168, world, 128)
    buf = deep_ep.Buffer(g, num_rdma_bytes=nbytes, low_latency_mode=True, num_qps_per_rank=32, allow_nvlink_for_low_latency_mode=True, explicitly_destroy=True)
    if rank == 0:
        print("SUCCESS: Buffer initialized in low_latency_mode over P2P!", flush=True)
    buf.destroy()
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
