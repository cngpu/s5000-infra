"""
musa_kvcacheio — S5000 Async Hierarchical KV Cache DMA Engine.

Drop-in MUSA-native paged KV cache CPU<->GPU DMA engine for Moore Threads MTT S5000:
  - Mode A: Contiguous-Run Coalesced musaMemcpyAsync (`transfer_kv_pages_coalesced`)
  - Mode B: GPU-Staged Vectorized uint4 Gather/Scatter + Bulk PCIe Gen5 DMA (`transfer_kv_pages_staged`)
  - Mode C: 48-Layer Double-Buffered Async Prefetch & Offload Pipeline (`AsyncLayerwiseKVPrefetcher`)
  - SGLang drop-in APIs: `transfer_kv_per_layer`, `transfer_kv_all_layer`
  - vLLM V1 Offloading adapter: `MusaKVOffloadingHandler`
"""

from .engine import (
    DIR_D2D,
    DIR_D2H,
    DIR_H2D,
    MusaKVOffloadingHandler,
    StagingPool,
    StagingSlotPool,
    alloc_pinned_tensor,
    get_staging_pool,
    get_staging_slot_pool,
    gpu_gather_kv_pages,
    gpu_scatter_kv_pages,
    transfer_kv_all_layer,
    transfer_kv_pages,
    transfer_kv_pages_coalesced,
    transfer_kv_pages_staged,
    transfer_kv_per_layer,
)
from .prefetcher import AsyncLayerwiseKVPrefetcher

__all__ = [
    "DIR_H2D",
    "DIR_D2H",
    "DIR_D2D",
    "StagingPool",
    "StagingSlotPool",
    "get_staging_pool",
    "get_staging_slot_pool",
    "alloc_pinned_tensor",
    "transfer_kv_pages_coalesced",
    "transfer_kv_pages_staged",
    "transfer_kv_pages",
    "gpu_gather_kv_pages",
    "gpu_scatter_kv_pages",
    "transfer_kv_per_layer",
    "transfer_kv_all_layer",
    "MusaKVOffloadingHandler",
    "AsyncLayerwiseKVPrefetcher",
]
