"""Low-level ctypes bindings for libmusa_kvcacheio.so (ABI-independent MUSA C++ library)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch
import torch_musa  # noqa: F401

_LIB: Optional[ctypes.CDLL] = None


def _load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    so_path = Path(__file__).resolve().parent / "libmusa_kvcacheio.so"
    if not so_path.exists():
        raise FileNotFoundError(
            f"libmusa_kvcacheio.so not found at {so_path}. Run build.sh first."
        )

    lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)

    # Pinned memory helpers
    lib.musa_kv_alloc_pinned.argtypes = [ctypes.c_size_t]
    lib.musa_kv_alloc_pinned.restype = ctypes.c_void_p

    lib.musa_kv_free_pinned.argtypes = [ctypes.c_void_p]
    lib.musa_kv_free_pinned.restype = ctypes.c_int

    lib.musa_kv_register_host.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.musa_kv_register_host.restype = ctypes.c_int

    lib.musa_kv_unregister_host.argtypes = [ctypes.c_void_p]
    lib.musa_kv_unregister_host.restype = ctypes.c_int

    # Mode A: Contiguous-run coalesced musaMemcpyAsync
    lib.musa_kv_transfer_coalesced.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),  # src_ptrs
        ctypes.POINTER(ctypes.c_uint64),  # dst_ptrs
        ctypes.c_int,                     # num_tensors
        ctypes.POINTER(ctypes.c_int64),   # src_page_ids
        ctypes.POINTER(ctypes.c_int64),   # dst_page_ids
        ctypes.c_int,                     # num_pages
        ctypes.c_size_t,                  # page_bytes
        ctypes.c_size_t,                  # src_page_stride_bytes
        ctypes.c_size_t,                  # dst_page_stride_bytes
        ctypes.c_int,                     # direction (0=H2D, 1=D2H, 2=D2D)
        ctypes.c_int,                     # sort_for_coalesce
        ctypes.c_void_p,                  # musa_stream
        ctypes.POINTER(ctypes.c_int),     # out_num_runs
    ]
    lib.musa_kv_transfer_coalesced.restype = ctypes.c_int

    # Mode B: GPU-staged uint4 gather/scatter + single bulk DMA (incl. dual-scattered pipeline)
    lib.musa_kv_transfer_staged.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),  # src_ptrs
        ctypes.POINTER(ctypes.c_uint64),  # dst_ptrs
        ctypes.c_int,                     # num_tensors
        ctypes.POINTER(ctypes.c_int64),   # src_page_ids_h
        ctypes.POINTER(ctypes.c_int64),   # dst_page_ids_h
        ctypes.c_void_p,                  # gpu_page_ids_d (nullable)
        ctypes.c_int,                     # num_pages
        ctypes.c_size_t,                  # page_bytes
        ctypes.c_size_t,                  # src_page_stride_bytes
        ctypes.c_size_t,                  # dst_page_stride_bytes
        ctypes.c_int,                     # direction (0=H2D, 1=D2H)
        ctypes.c_void_p,                  # gpu_staging_buf
        ctypes.c_size_t,                  # gpu_staging_bytes
        ctypes.c_void_p,                  # host_staging_buf (nullable when host contiguous)
        ctypes.c_size_t,                  # host_staging_bytes
        ctypes.c_int,                     # host_is_contiguous (-1=auto, 0=no, 1=yes)
        ctypes.c_int,                     # num_host_threads
        ctypes.c_void_p,                  # musa_stream
    ]
    lib.musa_kv_transfer_staged.restype = ctypes.c_int

    # GPU-only uint4 gather/scatter (used by Mode C prefetcher)
    lib.musa_kv_gather_gpu_only.argtypes = [
        ctypes.c_void_p,                  # staging_dst
        ctypes.POINTER(ctypes.c_uint64),  # src_ptrs
        ctypes.c_int,                     # num_tensors
        ctypes.POINTER(ctypes.c_int64),   # src_page_ids_h
        ctypes.c_void_p,                  # src_page_ids_d (nullable)
        ctypes.c_int,                     # num_pages
        ctypes.c_size_t,                  # page_bytes
        ctypes.c_size_t,                  # src_page_stride_bytes
        ctypes.c_void_p,                  # musa_stream
    ]
    lib.musa_kv_gather_gpu_only.restype = ctypes.c_int

    lib.musa_kv_scatter_gpu_only.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),  # dst_ptrs
        ctypes.c_void_p,                  # staging_src
        ctypes.c_int,                     # num_tensors
        ctypes.POINTER(ctypes.c_int64),   # dst_page_ids_h
        ctypes.c_void_p,                  # dst_page_ids_d (nullable)
        ctypes.c_int,                     # num_pages
        ctypes.c_size_t,                  # page_bytes
        ctypes.c_size_t,                  # dst_page_stride_bytes
        ctypes.c_void_p,                  # musa_stream
    ]
    lib.musa_kv_scatter_gpu_only.restype = ctypes.c_int

    _LIB = lib
    return _LIB


def get_stream_ptr(stream: Optional[torch.musa.Stream] = None) -> ctypes.c_void_p:
    if stream is None:
        stream = torch.musa.current_stream()
    return ctypes.c_void_p(int(stream.musa_stream))


def check_musa_err(code: int, op_name: str) -> None:
    if code != 0:
        raise RuntimeError(f"musa_kvcacheio.{op_name} failed with MUSA error code {code}")
