"""Low-level ctypes bindings for libmusa_kvcacheio.so (ABI-independent MUSA C++ library)."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Optional

import torch
import torch_musa  # noqa: F401

_LIB: Optional[ctypes.CDLL] = None


def _secure_tmp_cache_dir() -> Path:
    import tempfile

    uid = os.getuid()
    user_tmp = Path(tempfile.gettempdir()) / f"s5000_opt_cache-{uid}"
    try:
        user_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = user_tmp.lstat()
        if st.st_uid == uid:
            if st.st_mode & 0o077:
                os.chmod(user_tmp, 0o700)
            target = user_tmp / "musa_kvcacheio"
            target.mkdir(mode=0o700, parents=True, exist_ok=True)
            return target
    except OSError:
        pass
    target = Path(tempfile.mkdtemp(prefix=f"s5000_opt_kvio_{uid}_"))
    return target


def _library_path() -> Path:
    source = Path(__file__).resolve().with_name("kvcacheio_kernels.mu")
    build_script = source.with_name("build.sh")
    so_path = source.with_name("libmusa_kvcacheio.so")
    if so_path.is_file() and so_path.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return so_path

    mcc_path = os.environ.get("MCC", "/usr/local/musa/bin/mcc")
    try:
        mcc_ver = subprocess.check_output([mcc_path, "--version"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        mcc_ver = mcc_path
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(b"\0")
    h.update(build_script.read_bytes())
    h.update(b"\0")
    h.update(mcc_ver.encode("utf-8", errors="replace"))
    src_hash = h.hexdigest()

    env_cache = os.environ.get("S5000_CACHE_DIR") or os.environ.get("S5000_BUILD_CACHE")
    cache_dir: Optional[Path] = None
    if env_cache:
        cache_dir = Path(env_cache).resolve() / "musa_kvcacheio"
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        try:
            cand = (Path.home() / ".cache" / "s5000_opt").resolve() / "musa_kvcacheio"
            cand.mkdir(parents=True, exist_ok=True)
            if os.access(cand, os.W_OK | os.X_OK):
                cache_dir = cand
        except (OSError, RuntimeError):
            cache_dir = None
        if cache_dir is None:
            cache_dir = _secure_tmp_cache_dir()

    so_path = cache_dir / f"libmusa_kvcacheio_{src_hash[:16]}.so"
    with so_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so_path.is_file():
            subprocess.run(["bash", str(build_script), str(so_path)], check=True)
    return so_path


def _load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib = ctypes.CDLL(str(_library_path()), mode=ctypes.RTLD_GLOBAL)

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
        ctypes.c_int,                     # device_id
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
        ctypes.c_int,                     # device_id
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
        ctypes.c_int,                     # device_id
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
        ctypes.c_int,                     # device_id
        ctypes.c_void_p,                  # musa_stream
    ]
    lib.musa_kv_scatter_gpu_only.restype = ctypes.c_int

    _LIB = lib
    return _LIB


def resolve_device(device: int | str | torch.device) -> torch.device:
    device = torch.device("musa", device) if isinstance(device, int) else torch.device(device)
    if device.type != "musa":
        raise ValueError(f"Expected a MUSA device, got {device}")
    if device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    return device


def resolve_stream(stream: Optional[torch.musa.Stream], device: torch.device) -> torch.musa.Stream:
    device = resolve_device(device)
    if stream is None:
        return torch.musa.current_stream(device)
    if stream.device != device:
        raise ValueError(f"Stream device {stream.device} does not match transfer device {device}")
    return stream


def get_stream_ptr(stream: Optional[torch.musa.Stream], device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(resolve_stream(stream, device).musa_stream))


def check_musa_err(code: int, op_name: str) -> None:
    if code != 0:
        raise RuntimeError(f"musa_kvcacheio.{op_name} failed with MUSA error code {code}")
