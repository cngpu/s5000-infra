"""Non-invasive runtime integration of S5000 Track 1 MoE Fusion kernels into vLLM-MUSA.

Activates automatically across all vLLM EngineCore + TP/EP Worker subprocesses when
`S5000_OPT_ENABLE=1` and `/workspace/s5000-infer-opt/s5000_opt/hook` is on `PYTHONPATH`,
or explicitly via `s5000_opt.vllm_patch.install()`.

Patched hot paths (all verified bit-exact / MUSA-Graph-safe on MTT S5000 mp_31):
  1. `vllm._custom_ops.silu_and_mul_per_block_quant` -> Track 1 `fused_silu_mul_fp8_block_quant`
     (3.1x - 51.7x faster than stock vllm::_C.silu_and_mul_per_block_quant)
  2. `vllm.model_executor.layers.quantization.utils.fp8_utils.silu_mul_per_token_group_quant_fp8_colmajor`
     -> Track 1 `fused_silu_mul_fp8_block_quant(..., is_scale_transposed=True)`
  3. `vllm_musa.jit_kernel.csrc.moe.maybe_fast_moe_sum` -> Track 1 `fused_moe_weighted_sum`
     (1.15x - 1.22x faster than vllm_musa fast sum, 2.9x - 3.7x faster than torch.sum)
  4. `vllm_musa.jit_kernel.csrc.topk.topk_softmax` -> Track 1 Ballot-Argmax `fused_topk_softmax_renorm`
     (1.12x - 1.18x faster than vllm_musa topk_gating.mu for E=128, K=8)
"""
from __future__ import annotations

import logging
import os
import sys

import torch

logger = logging.getLogger("s5000_opt.vllm_patch")

_INSTALLED = False
_PREWARMED = False
_CALL_COUNTS = {
    "silu_block_quant": 0,
    "silu_colmajor": 0,
    "moe_sum": 0,
    "topk_softmax": 0,
}


def _ensure_prewarmed() -> bool:
    global _PREWARMED
    if _PREWARMED:
        return True
    try:
        from kernels.moe_fusion import prewarm
        prewarm()
        _PREWARMED = True
        return True
    except Exception as exc:
        logger.warning("s5000_opt: failed to prewarm Track 1 kernels: %s", exc)
        return False


def get_patch_stats() -> dict[str, int]:
    return dict(_CALL_COUNTS)


def install(verbose: bool = False) -> bool:
    """Install Track 1 MoE Fusion hooks into vLLM / vllm-musa."""
    global _INSTALLED
    if _INSTALLED:
        return True

    # Ensure repo root is importable
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from kernels.moe_fusion import (
        fused_moe_weighted_sum,
        fused_silu_mul_fp8_block_quant,
        fused_topk_softmax_renorm,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    # Register torch.compile / MUSA-Graph-safe opaque custom ops
    def _s5000_moe_sum_op(out: torch.Tensor, x: torch.Tensor) -> None:
        fused_moe_weighted_sum(x, out=out, weights=None, scale=1.0)

    def _s5000_moe_sum_fake(out: torch.Tensor, x: torch.Tensor) -> None:
        return

    if not hasattr(torch.ops.vllm, "s5000_moe_sum"):
        direct_register_custom_op(
            op_name="s5000_moe_sum",
            op_func=_s5000_moe_sum_op,
            mutates_args=["out"],
            fake_impl=_s5000_moe_sum_fake,
        )

    def _s5000_topk_softmax_op(
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        gating_output: torch.Tensor,
        renormalize: bool = True,
    ) -> None:
        fused_topk_softmax_renorm(
            gating_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            topk=topk_ids.shape[-1],
            renormalize=renormalize,
        )

    def _s5000_topk_softmax_fake(
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        gating_output: torch.Tensor,
        renormalize: bool = True,
    ) -> None:
        return

    if not hasattr(torch.ops.vllm, "s5000_topk_softmax"):
        direct_register_custom_op(
            op_name="s5000_topk_softmax",
            op_func=_s5000_topk_softmax_op,
            mutates_args=["topk_weights", "topk_ids"],
            fake_impl=_s5000_topk_softmax_fake,
        )

    # 1. Patch vllm._custom_ops.silu_and_mul_per_block_quant
    import vllm._custom_ops as vllm_ops
    _orig_silu_block = vllm_ops.silu_and_mul_per_block_quant

    def _patched_silu_and_mul_per_block_quant(
        input: torch.Tensor,
        group_size: int,
        quant_dtype: torch.dtype,
        scale_ub: torch.Tensor | None = None,
        is_scale_transposed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            input.device.type == "musa"
            and input.ndim == 2
            and input.is_contiguous()
            and input.dtype in (torch.bfloat16, torch.float16)
            and quant_dtype == torch.float8_e4m3fn
            and group_size == 128
            and input.shape[-1] % 256 == 0
            and _ensure_prewarmed()
        ):
            _CALL_COUNTS["silu_block_quant"] += 1
            out_q, out_s = fused_silu_mul_fp8_block_quant(
                input,
                group_size=128,
                eps=1e-10,
                scale_ub=scale_ub,
                is_scale_transposed=is_scale_transposed,
                scale_ue8m0=False,
            )
            if is_scale_transposed:
                out_s = out_s.t()
            return out_q, out_s
        return _orig_silu_block(
            input, group_size, quant_dtype, scale_ub, is_scale_transposed
        )

    vllm_ops.silu_and_mul_per_block_quant = _patched_silu_and_mul_per_block_quant

    # 2. Patch colmajor DeepGEMM helper
    import vllm.model_executor.layers.quantization.utils.fp8_utils as up_fp8
    _orig_silu_colmajor = up_fp8.silu_mul_per_token_group_quant_fp8_colmajor

    def _patched_silu_colmajor(
        input: torch.Tensor,
        output: torch.Tensor | None = None,
        use_ue8m0: bool | None = None,
        eps: float = 1e-10,
        clamp_limit: float | None = None,
        group_size: int = 128,
        alpha: float = 1.0,
        beta: float = 0.0,
    ):
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
        ue8m0 = is_deep_gemm_e8m0_used() if use_ue8m0 is None else use_ue8m0
        if (
            input.device.type == "musa"
            and input.ndim == 2
            and input.is_contiguous()
            and input.dtype in (torch.bfloat16, torch.float16)
            and not ue8m0
            and clamp_limit is None
            and group_size == 128
            and alpha == 1.0
            and beta == 0.0
            and input.shape[-1] % 256 == 0
            and (output is None or (output.is_contiguous() and output.dtype == torch.float8_e4m3fn))
            and _ensure_prewarmed()
        ):
            _CALL_COUNTS["silu_colmajor"] += 1
            out_q, out_s = fused_silu_mul_fp8_block_quant(
                input,
                out_q=output,
                group_size=128,
                eps=eps,
                is_scale_transposed=True,
                scale_ue8m0=False,
            )
            return out_q, out_s.t()
        return _orig_silu_colmajor(
            input=input,
            output=output,
            use_ue8m0=use_ue8m0,
            eps=eps,
            clamp_limit=clamp_limit,
            group_size=group_size,
            alpha=alpha,
            beta=beta,
        )

    up_fp8.silu_mul_per_token_group_quant_fp8_colmajor = _patched_silu_colmajor
    try:
        import vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe as dg_moe
        dg_moe.silu_mul_per_token_group_quant_fp8_colmajor = _patched_silu_colmajor
    except Exception:
        pass

    # 3. Patch vllm_musa maybe_fast_moe_sum
    try:
        import vllm_musa.jit_kernel.csrc.moe as musa_moe
        _orig_maybe_sum = musa_moe.maybe_fast_moe_sum

        def _patched_maybe_fast_moe_sum(x: torch.Tensor, out: torch.Tensor) -> bool:
            if (
                x.device.type == "musa"
                and x.is_contiguous()
                and out.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float16)
                and x.dim() == 3
                and out.dim() == 2
                and x.shape[0] == out.shape[0]
                and x.shape[2] == out.shape[1]
                and x.shape[2] % 8 == 0
                and _ensure_prewarmed()
            ):
                _CALL_COUNTS["moe_sum"] += 1
                torch.ops.vllm.s5000_moe_sum(out, x)
                return True
            return _orig_maybe_sum(x, out)

        musa_moe.maybe_fast_moe_sum = _patched_maybe_fast_moe_sum
        try:
            import vllm_musa.model_executor.layers.fused_moe.fused_moe as vm_fmoe
            vm_fmoe.maybe_fast_moe_sum = _patched_maybe_fast_moe_sum
        except Exception:
            pass
    except Exception as exc:
        logger.debug("s5000_opt: skipping maybe_fast_moe_sum patch: %s", exc)

    # 4. Patch vllm_musa topk_softmax for E=128, K=8
    try:
        import vllm_musa.jit_kernel.csrc.topk as musa_topk
        _orig_topk_softmax = musa_topk.topk_softmax

        def _patched_topk_softmax(
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            gating_output: torch.Tensor,
            renormalize: bool = False,
            moe_softcapping: float = 0.0,
            correction_bias=None,
            shared_expert_gate_output=None,
            num_fused_shared_experts: int = 0,
        ) -> None:
            if (
                gating_output.device.type == "musa"
                and gating_output.is_contiguous()
                and gating_output.ndim == 2
                and gating_output.shape[-1] == 128
                and topk_ids.shape[-1] == 8
                and gating_output.dtype in (torch.float32, torch.bfloat16, torch.float16)
                and topk_weights.dtype == torch.float32
                and topk_ids.dtype == torch.int32
                and moe_softcapping == 0.0
                and correction_bias is None
                and shared_expert_gate_output is None
                and num_fused_shared_experts == 0
                and _ensure_prewarmed()
            ):
                _CALL_COUNTS["topk_softmax"] += 1
                torch.ops.vllm.s5000_topk_softmax(
                    topk_weights, topk_ids, gating_output, bool(renormalize)
                )
                return
            _orig_topk_softmax(
                topk_weights,
                topk_ids,
                gating_output,
                renormalize=renormalize,
                moe_softcapping=moe_softcapping,
                correction_bias=correction_bias,
                shared_expert_gate_output=shared_expert_gate_output,
                num_fused_shared_experts=num_fused_shared_experts,
            )

        musa_topk.topk_softmax = _patched_topk_softmax
        try:
            import vllm_musa.jit_kernel.csrc as vm_csrc
            vm_csrc.topk_softmax = _patched_topk_softmax
            import vllm_musa.jit_kernel as vm_jk
            vm_jk.topk_softmax = _patched_topk_softmax
        except Exception:
            pass
    except Exception as exc:
        logger.debug("s5000_opt: skipping topk_softmax patch: %s", exc)

    # Prewarm kernels eagerly so MUSA Graph capture never triggers compilation
    _ensure_prewarmed()
    _INSTALLED = True
    if verbose or os.environ.get("S5000_OPT_VERBOSE") == "1":
        print("[s5000_opt] Track 1 MoE Fusion kernels installed into vLLM-MUSA", flush=True)
    return True
