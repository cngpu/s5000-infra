"""Pure MUSA C++ + LLVM IR BF16 GEMM Python wrapper for Moore Threads MTT S5000 (MP31).

Layouts supported (output C[M, N] row-major, BF16):
  - layout="tn" (0): A[M, K] @ B[N, K]^T -> C[M, N]  (PyTorch F.linear forward)
  - layout="nn" (1): A[M, K] @ B[K, N]   -> C[M, N]  (Backward dX = dY @ W)
  - layout="nt" (2): A[K, M]^T @ B[K, N] -> C[M, N]  (Backward dW = dY^T @ X)
"""
from __future__ import annotations

import ctypes
import functools
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import torch

_DIR = Path(__file__).resolve().parent
_LAYOUT_TO_ID = {"tn": 0, "nn": 1, "nt": 2}


@functools.lru_cache(maxsize=1)
def load_bf16_gemm_lib(so_path: Optional[str | Path] = None) -> ctypes.CDLL:
    target = Path(so_path) if so_path else Path(
        os.environ.get("MP31_BF16_GEMM_SO", str(_DIR / "libmp31_bf16_gemm_final.so"))
    )
    if not target.exists():
        subprocess.run([sys.executable, str(_DIR / "build.py")], check=True)
    lib = ctypes.CDLL(str(target))
    lib.bf16_gemm_launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    lib.bf16_gemm_launch.restype = ctypes.c_int
    return lib


def bf16_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    layout: str = "tn",
) -> torch.Tensor:
    """Launch MP31 BF16 GEMM (`tn`, `nn`, or `nt`) on the current MUSA stream."""
    lay = layout.lower()
    if lay not in _LAYOUT_TO_ID:
        raise ValueError(f"Unsupported layout={layout!r}; expected one of ('tn', 'nn', 'nt').")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise TypeError(f"Expected torch.bfloat16 inputs, got {A.dtype} and {B.dtype}.")
    if not A.is_contiguous() or not B.is_contiguous():
        raise ValueError("A and B must be contiguous 2D tensors.")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got {A.shape} and {B.shape}.")

    if lay == "tn":
        M, K = A.shape
        N, Kb = B.shape
    elif lay == "nn":
        M, K = A.shape
        Kb, N = B.shape
    else:  # nt
        K, M = A.shape
        Kb, N = B.shape

    if K != Kb:
        raise ValueError(f"K dimension mismatch for layout={lay!r}: A={tuple(A.shape)}, B={tuple(B.shape)}")

    if out is None:
        out = torch.empty((M, N), device=A.device, dtype=torch.bfloat16)
    else:
        if out.shape != (M, N) or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError(f"Invalid output tensor: shape={tuple(out.shape)}, dtype={out.dtype}")

    lib = load_bf16_gemm_lib()
    stream = ctypes.c_void_p(torch.musa.current_stream(A.device).musa_stream)
    rc = lib.bf16_gemm_launch(
        A.data_ptr(),
        B.data_ptr(),
        out.data_ptr(),
        int(M),
        int(N),
        int(K),
        _LAYOUT_TO_ID[lay],
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"bf16_gemm_launch failed with rc={rc} for shape=({M}, {N}, {K}), layout={lay!r}")
    return out
