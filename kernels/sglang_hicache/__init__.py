from .jit import load_hicache_module

__all__ = ["load_hicache_module", "transfer_kv_pages"]


def transfer_kv_pages(src, dst, src_page_ids, dst_page_ids, **kwargs):
    """Enqueue scattered pinned-host ↔ GPU KV page transfers on the current MUSA stream."""
    from kernels.musa_kvcacheio.engine import transfer_kv_pages_staged

    return transfer_kv_pages_staged(src, dst, src_page_ids, dst_page_ids, **kwargs)
