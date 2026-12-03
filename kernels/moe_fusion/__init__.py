"""S5000 MoE Decode Fusion Kernels (MUSA mp_31 + TVM FFI).

Drop-in, MUSA-Graph-safe fused kernels targeting MoE decode glue overhead on
Moore Threads MTT S5000 (mp_31):
  1. fused_moe_weighted_sum          : Vectorized bf16x8/fp16x8 top-k (weighted) sum
  2. fused_silu_mul_fp8_block_quant  : 2D-tiled SiLU*Mul + 1x128 FP8 E4M3 dynamic quant
  3. fused_add_rmsnorm_fp8_group_quant / fused_rmsnorm_fp8_group_quant :
                                       Single-pass register-resident (Add+)RMSNorm + 1x128 FP8 quant
  4. fused_topk_softmax_renorm / fused_topk_renorm_align :
                                       Ballot-Argmax half-warp Top-K + Renorm + single-CTA block align
"""
from __future__ import annotations

import functools
import math
from typing import Optional

import torch

from .jit import load_moe_fusion_module

_DUMMY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _dummy_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.empty((1, 1), device=device, dtype=dtype)
        _DUMMY_CACHE[key] = t
    return t


@functools.lru_cache(maxsize=1)
def _weighted_sum_mod():
    return load_moe_fusion_module("moe_weighted_sum", ("fused_moe_weighted_sum.mu",))


FP8_E4M3_MIN_SCALING_FACTOR = 1.0 / (448.0 * 512.0)


@functools.lru_cache(maxsize=1)
def _silu_fp8_mod():
    # Compile without -ffast-math / -fno-signed-zeros so expf(-gate), scale rounding,
    # signed zero propagation, and FP8 saturation match stock vLLM C++ / Triton bit-for-bit.
    return load_moe_fusion_module(
        "silu_mul_fp8_quant",
        ("fused_silu_mul_fp8_quant.mu",),
        fast_math=False,
    )


@functools.lru_cache(maxsize=1)
def _rmsnorm_fp8_mod():
    return load_moe_fusion_module("rmsnorm_fp8_quant", ("fused_rmsnorm_fp8_quant.mu",))


@functools.lru_cache(maxsize=1)
def _topk_align_mod():
    return load_moe_fusion_module("topk_renorm_align", ("fused_topk_renorm_align.mu",))


def prewarm() -> None:
    """JIT-compile and load all 4 MUSA modules ahead of MUSA Graph capture."""
    _weighted_sum_mod()
    _silu_fp8_mod()
    _rmsnorm_fp8_mod()
    _topk_align_mod()


def fused_moe_weighted_sum(
    x: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute out[t, h] = scale * sum_{k=0..K-1} x[t, k, h] * (weights[t, k] if given).

    Args:
        x: Contiguous (T, K, H) tensor in bfloat16 or float16, H % 8 == 0.
        out: Optional contiguous (T, H) output tensor (same dtype as x).
        weights: Optional contiguous (T, K) routing weights in float32, bfloat16, or float16.
        scale: Optional scalar multiplier applied to the sum.
    """
    if out is None:
        out = torch.empty((x.shape[0], x.shape[2]), device=x.device, dtype=x.dtype)
    has_w = weights is not None
    w_arg = weights if has_w else _dummy_tensor(x.device, torch.float32)
    _weighted_sum_mod().fused_moe_weighted_sum(x, out, w_arg, bool(has_w), float(scale))
    return out


def fused_silu_mul_fp8_block_quant(
    input: torch.Tensor,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    group_size: int = 128,
    eps: float = 1e-10,
    scale_ub: Optional[torch.Tensor] = None,
    is_scale_transposed: bool = False,
    scale_ue8m0: bool = False,
    min_scale: Optional[float] = None,
    narrow_silu_mul: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU(gate) * up + 1x128 dynamic FP8 E4M3 quantization.

    Drop-in replacement for torch.ops._C.silu_and_mul_per_block_quant (default:
    narrow_silu_mul=False, min_scale=1/(448*512)) and Triton
    silu_mul_per_token_group_quant_fp8_colmajor (narrow_silu_mul=True,
    min_scale=eps/448).
    """
    tokens = input.shape[0]
    hidden = input.shape[1] // 2
    num_groups = hidden // group_size
    if out_q is None:
        out_q = torch.empty((tokens, hidden), device=input.device, dtype=torch.float8_e4m3fn)
    if out_s is None:
        s_shape = (num_groups, tokens) if is_scale_transposed else (tokens, num_groups)
        out_s = torch.empty(s_shape, device=input.device, dtype=torch.float32)
    has_ub = scale_ub is not None
    ub_arg = scale_ub if has_ub else _dummy_tensor(input.device, torch.float32).view(-1)
    if min_scale is None:
        min_scale_eff = 0.0 if narrow_silu_mul else max(FP8_E4M3_MIN_SCALING_FACTOR, eps / 448.0)
    else:
        min_scale_eff = float(min_scale)
    _silu_fp8_mod().fused_silu_mul_fp8_block_quant(
        input,
        out_q,
        out_s,
        ub_arg,
        bool(has_ub),
        int(group_size),
        float(eps),
        float(min_scale_eff),
        bool(is_scale_transposed),
        bool(scale_ue8m0),
        bool(narrow_silu_mul),
    )
    return out_q, out_s


def fused_add_rmsnorm_fp8_group_quant(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    quant_eps: float = 1e-10,
    out_bf16: Optional[torch.Tensor] = None,
    is_scale_transposed: bool = False,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass Residual Add (in-place on residual) + RMSNorm + 1x128 FP8 E4M3 quant.

    Returns (out_q, out_s, residual). If out_bf16 is provided, also writes BF16/FP16
    normalized activations in the same pass (useful when MoE router needs BF16 alongside FP8).
    """
    tokens, hidden = input.shape
    num_groups = hidden // 128
    if out_q is None:
        out_q = torch.empty((tokens, hidden), device=input.device, dtype=torch.float8_e4m3fn)
    if out_s is None:
        s_shape = (num_groups, tokens) if is_scale_transposed else (tokens, num_groups)
        out_s = torch.empty(s_shape, device=input.device, dtype=torch.float32)
    write_bf16 = out_bf16 is not None
    bf16_arg = out_bf16 if write_bf16 else _dummy_tensor(input.device, input.dtype)
    _rmsnorm_fp8_mod().fused_rmsnorm_fp8_group_quant(
        input,
        residual,
        weight,
        out_q,
        out_s,
        bf16_arg,
        True,
        bool(write_bf16),
        float(eps),
        float(quant_eps),
        bool(is_scale_transposed),
        bool(scale_ue8m0),
    )
    return out_q, out_s, residual


def fused_rmsnorm_fp8_group_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    quant_eps: float = 1e-10,
    out_bf16: Optional[torch.Tensor] = None,
    is_scale_transposed: bool = False,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass standalone RMSNorm + 1x128 FP8 E4M3 quantization (no residual add)."""
    tokens, hidden = input.shape
    num_groups = hidden // 128
    if out_q is None:
        out_q = torch.empty((tokens, hidden), device=input.device, dtype=torch.float8_e4m3fn)
    if out_s is None:
        s_shape = (num_groups, tokens) if is_scale_transposed else (tokens, num_groups)
        out_s = torch.empty(s_shape, device=input.device, dtype=torch.float32)
    dummy = _dummy_tensor(input.device, input.dtype)
    write_bf16 = out_bf16 is not None
    bf16_arg = out_bf16 if write_bf16 else dummy
    _rmsnorm_fp8_mod().fused_rmsnorm_fp8_group_quant(
        input,
        dummy,
        weight,
        out_q,
        out_s,
        bf16_arg,
        False,
        bool(write_bf16),
        float(eps),
        float(quant_eps),
        bool(is_scale_transposed),
        bool(scale_ue8m0),
    )
    return out_q, out_s


def fused_topk_softmax_renorm(
    gating_output: torch.Tensor,
    topk_weights: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    topk: int = 8,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ballot-Argmax half-warp Top-K Softmax (+ Renormalize) for E=128, K=8."""
    tokens = gating_output.shape[0]
    if topk_weights is None:
        topk_weights = torch.empty((tokens, topk), device=gating_output.device, dtype=torch.float32)
    if topk_ids is None:
        topk_ids = torch.empty((tokens, topk), device=gating_output.device, dtype=torch.int32)
    _topk_align_mod().fused_topk_softmax_renorm(
        gating_output, topk_weights, topk_ids, bool(renormalize)
    )
    return topk_weights, topk_ids


def allocate_align_buffers(
    num_tokens: int,
    num_experts: int,
    topk: int,
    block_size: int,
    device: torch.device,
    pad_sorted_ids: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-allocate MUSA-Graph-safe buffers for fused_topk_renorm_align."""
    total_k = num_tokens * topk
    max_padded = total_k + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_padded = ((max_padded + block_size - 1) // block_size) * block_size
    if total_k < num_experts:
        max_padded = min(total_k * block_size, max_padded)
    max_blocks = math.ceil(max_padded / block_size)
    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    sorted_token_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=device)
    num_tokens_post_padded = torch.empty((1,), dtype=torch.int32, device=device)
    return topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded


def fused_topk_renorm_align(
    gating_output: torch.Tensor,
    block_size: int = 16,
    topk: int = 8,
    renormalize: bool = True,
    expert_map: Optional[torch.Tensor] = None,
    pad_sorted_ids: bool = False,
    out_buffers: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Top-K Softmax + Renorm + moe_align_block_size in a single CTA (BS<=64).

    Returns (topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded).
    Pass pre-allocated `out_buffers` from `allocate_align_buffers` for zero-alloc MUSA Graph capture.
    """
    tokens, num_experts = gating_output.shape
    if out_buffers is None:
        out_buffers = allocate_align_buffers(
            tokens, num_experts, topk, block_size, gating_output.device, pad_sorted_ids
        )
    topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded = out_buffers
    has_map = expert_map is not None
    map_arg = expert_map if has_map else _dummy_tensor(gating_output.device, torch.int32).view(-1)
    _topk_align_mod().fused_topk_renorm_align(
        gating_output,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        map_arg,
        bool(has_map),
        int(block_size),
        bool(renormalize),
    )
    return topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded


__all__ = [
    "prewarm",
    "fused_moe_weighted_sum",
    "fused_silu_mul_fp8_block_quant",
    "fused_add_rmsnorm_fp8_group_quant",
    "fused_rmsnorm_fp8_group_quant",
    "fused_topk_softmax_renorm",
    "fused_topk_renorm_align",
    "allocate_align_buffers",
]
