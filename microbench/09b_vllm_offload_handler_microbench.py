"""Reproducible A/B microbenchmark of vLLM V1 SingleDirectionOffloadingHandler on MTT S5000.

Measures real 48-layer KV cache offloading/restoration directly through vLLM's own
`SingleDirectionOffloadingHandler` comparing:
  - Stock vLLM-MUSA (`ops.swap_blocks_batch` + H100-tuned `swap_blocks_triton`)
  - S5000-Infer-Opt Track 2 (`musa_kvcacheio` Mode B hooked via `s5000_opt.vllm_patch`)

Covers both:
  1. Per-layer layout (48 tensors x 8 KB/block = Qwen3-30B-A3B TP8 block_size=16)
  2. Cross-layer layout (1 tensor x 1.5 MB/block = vLLM 0.24 FA3 block_size=64 cross-layer KV)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch_musa  # noqa: F401
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler


def run_suite(label_prefix: str) -> list[dict]:
    rows = []
    configs = [
        # (name, num_tensors, page_bytes, num_blocks_pool, n_xfer)
        ("per_layer_48L_8KB_bs16_tp8", 48, 8192, 1024, 512),       # 201.3 MB
        ("cross_layer_1T_1.5MB_bs64_tp8", 1, 1572864, 360, 256),   # 402.7 MB (exact 16K Qwen3-30B-A3B)
    ]
    for cfg_name, num_tensors, page_bytes, pool_blocks, n_xfer in configs:
        gpu_ts = [
            torch.randint(0, 127, (pool_blocks, page_bytes), dtype=torch.int8, device="musa")
            for _ in range(num_tensors)
        ]
        cpu_ts = [
            torch.zeros((pool_blocks, page_bytes), dtype=torch.int8, pin_memory=True)
            for _ in range(num_tensors)
        ]
        refs = [[CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page_bytes) for i in range(num_tensors)]]
        d2h = SingleDirectionOffloadingHandler(gpu_ts, cpu_ts, 1, refs, gpu_to_cpu=True)
        h2d = SingleDirectionOffloadingHandler(gpu_ts, cpu_ts, 1, refs, gpu_to_cpu=False)

        rng = np.random.default_rng(42)
        gpu_ids = rng.choice(pool_blocks, size=n_xfer, replace=False).astype(np.int64)
        cpu_contig = np.arange(n_xfer, dtype=np.int64)
        cpu_scat = rng.choice(pool_blocks, size=n_xfer, replace=False).astype(np.int64)

        for pat_name, c_ids in [("host_contig_gpu_scat", cpu_contig), ("both_scattered", cpu_scat)]:
            torch.musa.synchronize()
            g_spec = GPULoadStoreSpec(block_ids=gpu_ids, group_sizes=(n_xfer,), block_indices=(0,))
            c_spec = CPULoadStoreSpec(block_ids=c_ids)

            d2h.transfer_async(1, (g_spec, c_spec))
            d2h.wait({1})
            _ = d2h.get_finished()
            assert torch.equal(gpu_ts[0][gpu_ids].cpu(), cpu_ts[0][c_ids])
            assert torch.equal(gpu_ts[-1][gpu_ids].cpu(), cpu_ts[-1][c_ids])

            d2h_s = []
            for j in range(10, 15):
                t0 = time.perf_counter()
                d2h.transfer_async(j, (g_spec, c_spec))
                d2h.wait({j})
                d2h_s.append(time.perf_counter() - t0)
                _ = d2h.get_finished()

            for t in gpu_ts:
                t.zero_(); torch.musa.synchronize()
            h2d.transfer_async(2, (c_spec, g_spec))
            h2d.wait({2})
            _ = h2d.get_finished()
            assert torch.equal(gpu_ts[0][gpu_ids].cpu(), cpu_ts[0][c_ids])
            assert torch.equal(gpu_ts[-1][gpu_ids].cpu(), cpu_ts[-1][c_ids])

            h2d_s = []
            for j in range(20, 25):
                t0 = time.perf_counter()
                h2d.transfer_async(j, (c_spec, g_spec))
                h2d.wait({j})
                h2d_s.append(time.perf_counter() - t0)
                _ = h2d.get_finished()

            total_bytes = n_xfer * num_tensors * page_bytes
            d2h_ms = float(np.median(d2h_s)) * 1000.0
            h2d_ms = float(np.median(h2d_s)) * 1000.0
            d2h_gbps = (total_bytes / 1e9) / (d2h_ms / 1e3)
            h2d_gbps = (total_bytes / 1e9) / (h2d_ms / 1e3)
            print(
                f"[{label_prefix:14s}] {cfg_name:30s} | {pat_name:20s} ({total_bytes/1e6:5.1f}MB): "
                f"D2H={d2h_ms:6.2f}ms ({d2h_gbps:5.2f} GB/s) | H2D={h2d_ms:6.2f}ms ({h2d_gbps:5.2f} GB/s)"
            )
            rows.append({
                "backend": label_prefix,
                "config": cfg_name,
                "pattern": pat_name,
                "total_mb": round(total_bytes / 1e6, 2),
                "d2h_ms": round(d2h_ms, 2),
                "d2h_gbps": round(d2h_gbps, 2),
                "h2d_ms": round(h2d_ms, 2),
                "h2d_gbps": round(h2d_gbps, 2),
                "bit_exact": True,
            })
        del gpu_ts, cpu_ts
        torch.musa.empty_cache()
    return rows


def main():
    import sys
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    stock_rows = run_suite("stock_vllm")
    import s5000_opt.vllm_patch as vp
    vp.install_kv_offload_patch(verbose=True)
    opt_rows = run_suite("musa_kvcacheio")

    out = {"stock": stock_rows, "musa_kvcacheio": opt_rows}
    out_path = repo / "results/09_handler_48l_ab.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
