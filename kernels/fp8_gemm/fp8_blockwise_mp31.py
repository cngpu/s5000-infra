"""Pure MUSA C++ + LLVM IR Blockwise FP8 GEMM for MTT S5000 (MP31, MUSA 5.2.0).

Supports all 12 19B Transformer end-to-end FP8 training GEMMs (strict 0 B spill & 0 B static SMEM):
  - Mode A: (1, 128, 128) Blockwise FP8 GEMM (`gemm_fp8_blockwise_1x128x128`)
      * Native Row-Major scales `sA [M, K/128]`, `sB [N/128, K/128]` (exact mudnn API contract)
      * NT (`B [N, K]`) AND Native NN (`B [K, N]` — eliminates offline weight transpose on dX!)
      * In-kernel `alpha` (eliminates mudnn's 1e-16 scale-underflow cliff & `out.mul_(2^-16)`)
      * `beta = 0 / 1 / general`, `BF16` & `FP32` outputs, arbitrary `M`/`N` & true zero-block handling.
  - Mode B: (1, 1, 128) 1D×1D Wgrad FP8 GEMM (`gemm_fp8_wgrad_1x1x128`)
      * Native TN (`A [K, M]`, `B [K, N]`, scales `sA [K/128, M]`, `sB [K/128, N]`) & NT (`A [M, K]`, `B [N, K]`)
      * U3_B128_EALO + 177L full-burst SOA + G2/G3 auto-dispatch + Zero-Tax 2-Kernel Split-Tail SK
      * FP32 `+=` (`beta = 1.0`, PREBAR4 + stcs), FP32 overwrite (`beta = 0.0`), general `beta`, BF16 (RNE + stcs_i64)
      * Full unaligned fallback (`M%16!=0` / `N%16!=0`), arbitrary `alpha`/`beta`, 1e-18 underflow immune, 0 B workspace.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional

import torch

_DIR = Path(__file__).resolve().parent
_LIB_A = None
_LIB_B = None


def _get_lib_a() -> ctypes.CDLL:
    global _LIB_A
    if _LIB_A is None:
        so = _DIR / "build" / "libfp8_mode_a.so"
        if not so.exists():
            subprocess.run(["bash", str(_DIR / "build.sh")], check=True)
        lib = ctypes.CDLL(str(so))
        lib.run_fp8_mode_a.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.run_fp8_mode_a.restype = ctypes.c_int
        _LIB_A = lib
    return _LIB_A


def _get_lib_b() -> ctypes.CDLL:
    global _LIB_B
    if _LIB_B is None:
        so = _DIR / "build" / "libfp8_mode_b.so"
        if not so.exists():
            subprocess.run(["bash", str(_DIR / "build.sh")], check=True)
        lib = ctypes.CDLL(str(so))
        lib.run_fp8_mode_b.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.run_fp8_mode_b.restype = ctypes.c_int
        _LIB_B = lib
    return _LIB_B


def gemm_fp8_blockwise_1x128x128(
    A: torch.Tensor,
    B: torch.Tensor,
    sA_rm: torch.Tensor,
    sB_rm: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    layout: str = "nt",
    alpha: float = 1.0,
    beta: float = 0.0,
    out_dtype: torch.dtype = torch.bfloat16,
    zero_spill_only: bool = False,
) -> torch.Tensor:
    """Mode A (1, 128, 128) Blockwise FP8 GEMM."""
    assert A.is_contiguous() and B.is_contiguous() and sA_rm.is_contiguous() and sB_rm.is_contiguous()
    M, K = A.shape
    assert K % 128 == 0, f"K must be multiple of 128, got {K}"
    if layout == "nt":
        N, Kb = B.shape
        assert Kb == K
    elif layout == "nn":
        Kb, N = B.shape
        assert Kb == K
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    if out is None:
        out = torch.empty((M, N), device=A.device, dtype=out_dtype)
    else:
        out_dtype = out.dtype

    if zero_spill_only and out_dtype == torch.bfloat16:
        mode = 8 if layout == "nn" else 7
    elif layout == "nn":
        if out_dtype == torch.float32:
            mode = 6
        elif beta != 0.0:
            mode = 5
        else:
            mode = 4
    else:
        if out_dtype == torch.float32:
            mode = 3
        elif beta != 0.0:
            mode = 2
        elif N <= 5376 and K >= 20480:
            mode = 1
        else:
            mode = 0

    stream = torch.musa.current_stream(A.device).musa_stream
    rc = _get_lib_a().run_fp8_mode_a(
        mode, A.data_ptr(), B.data_ptr(), sA_rm.data_ptr(), sB_rm.data_ptr(), out.data_ptr(),
        M, N, K, float(alpha), float(beta), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"run_fp8_mode_a(mode={mode}) failed with rc={rc}")
    return out


def gemm_fp8_wgrad_1x1x128(
    A: torch.Tensor,
    B: torch.Tensor,
    sA_km: torch.Tensor,
    sB_km: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    layout: str = "tn",
    alpha: float = 1.0,
    beta: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Mode B (1, 1, 128) 1D×1D Wgrad FP8 GEMM (strict 0 B spill & 0 B smem)."""
    assert A.is_contiguous() and B.is_contiguous() and sA_km.is_contiguous() and sB_km.is_contiguous()
    if layout == "tn":
        K, M = A.shape
        Kb, N = B.shape
        assert Kb == K
    elif layout == "nt":
        M, K = A.shape
        N, Kb = B.shape
        assert Kb == K
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    assert K % 128 == 0, f"K must be multiple of 128, got {K}"

    if out is None:
        out = torch.zeros((M, N), device=A.device, dtype=out_dtype) if beta != 0.0 else torch.empty((M, N), device=A.device, dtype=out_dtype)
    else:
        out_dtype = out.dtype

    if layout == "tn":
        if out_dtype == torch.float32:
            mode = 0
        elif out_dtype == torch.bfloat16:
            mode = 1
        else:
            raise ValueError(f"Unsupported out_dtype: {out_dtype}")
    else:
        if out_dtype == torch.float32:
            mode = 2
        elif out_dtype == torch.bfloat16:
            mode = 3
        else:
            raise ValueError(f"Unsupported out_dtype: {out_dtype}")

    stream = torch.musa.current_stream(A.device).musa_stream
    rc = _get_lib_b().run_fp8_mode_b(
        mode, A.data_ptr(), B.data_ptr(), sA_km.data_ptr(), sB_km.data_ptr(), out.data_ptr(),
        M, N, K, float(alpha), float(beta), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"run_fp8_mode_b(mode={mode}) failed with rc={rc}")
    return out
