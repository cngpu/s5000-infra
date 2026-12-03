"""Non-invasive runtime integration of S5000 Track 1 (MoE Fusion) + Track 2 (musa_kvcacheio) into vLLM-MUSA.

Activates automatically across all vLLM EngineCore + TP/EP Worker subprocesses when
`S5000_OPT_ENABLE=1` and `/workspace/s5000-infer-opt/s5000_opt/hook` is on `PYTHONPATH`,
or explicitly via `s5000_opt.vllm_patch.install()`.

Patched hot paths (all verified bit-exact / MUSA-Graph-safe on MTT S5000 mp_31):
  1. `vllm._custom_ops.silu_and_mul_per_block_quant` -> Track 1 `fused_silu_mul_fp8_block_quant`
     (3.1x - 51.7x faster than stock vllm::_C.silu_and_mul_per_block_quant)
  2. `vllm.model_executor.layers.quantization.utils.fp8_utils.silu_mul_per_token_group_quant_fp8_colmajor`
     -> Track 1 `fused_silu_mul_fp8_block_quant(..., is_scale_transposed=True)`
  3. `vllm_musa.jit_kernel.csrc.moe.maybe_fast_moe_sum` -> Track 1 `fused_moe_weighted_sum`
     (1.14x - 1.15x faster than vllm_musa fast sum, 2.8x - 3.7x faster than torch.sum)
  4. `vllm_musa.jit_kernel.csrc.topk.topk_softmax` -> Track 1 Ballot-Argmax `fused_topk_softmax_renorm`
     (1.12x - 1.18x faster than vllm_musa topk_gating.mu for E=128, K=8)
  5. `vllm.v1.kv_offload.cpu.gpu_worker.SingleDirectionOffloadingHandler.transfer_async`
     -> Track 2 `musa_kvcacheio` Mode B (`uint4` GPU Gather/Scatter + Bulk PCIe Gen5 DMA)
     (4x - 20x faster than stock vLLM swap_blocks_batch / H100 Triton offload on S5000)
"""
from __future__ import annotations

import logging
import os
import sys

import torch

logger = logging.getLogger("s5000_opt.vllm_patch")

_INSTALLED = False
_PREWARMED = False
_KV_HOOK_INSTALLED = False
_CALL_COUNTS = {
    "silu_block_quant": 0,
    "silu_colmajor": 0,
    "moe_sum": 0,
    "topk_softmax": 0,
    "kv_offload_h2d": 0,
    "kv_offload_d2h": 0,
    "kv_offload_bytes": 0,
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


def install_kv_offload_patch(verbose: bool = False) -> bool:
    """Patch vLLM V1 CPU<->GPU SingleDirectionOffloadingHandler to use Track 2 musa_kvcacheio."""
    global _KV_HOOK_INSTALLED
    if _KV_HOOK_INSTALLED:
        return True
    if os.environ.get("S5000_OPT_DISABLE_KVIO") == "1":
        return False

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    try:
        from kernels.musa_kvcacheio import StagingPool, transfer_kv_pages
        from vllm.platforms import current_platform
        from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, GPULoadStoreSpec
        import vllm.v1.kv_offload.cpu.gpu_worker as gw
    except Exception as exc:
        logger.debug("s5000_opt: skipping Track 2 KV offload patch: %s", exc)
        return False

    _orig_transfer_async = gw.SingleDirectionOffloadingHandler.transfer_async
    _orig_shutdown = gw.SingleDirectionOffloadingHandler.shutdown

    def _musa_kvcacheio_transfer_async(self, job_id: int, transfer_spec) -> bool:
        if (
            not current_platform.is_musa()
            or self.src_block_size_factor != 1
            or self.dst_block_size_factor != 1
        ):
            return _orig_transfer_async(self, job_id, transfer_spec)

        src_spec, dst_spec = transfer_spec
        if not (
            isinstance(src_spec, BlockIDsLoadStoreSpec)
            and isinstance(dst_spec, BlockIDsLoadStoreSpec)
        ):
            return _orig_transfer_async(self, job_id, transfer_spec)

        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        if not isinstance(gpu_spec, GPULoadStoreSpec):
            return _orig_transfer_async(self, job_id, transfer_spec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        group_sizes = gpu_spec.group_sizes
        if len(src_blocks) == 0 or sum(group_sizes) == 0:
            return _orig_transfer_async(self, job_id, transfer_spec)

        plan = []
        offset = 0
        num_transfer_bytes = 0
        for group_size, group_data_refs in zip(
            group_sizes, self.kv_cache_groups_data_refs
        ):
            if group_size == 0:
                continue
            g_src = src_blocks[offset : offset + group_size]
            g_dst = dst_blocks[offset : offset + group_size]
            offset += group_size
            src_ts = [self.src_tensors[ref.tensor_idx] for ref in group_data_refs]
            dst_ts = [self.dst_tensors[ref.tensor_idx] for ref in group_data_refs]
            page_bytes = group_data_refs[0].page_size_bytes
            if (
                page_bytes < 16
                or page_bytes >= 256 * 1024
                or (page_bytes % 16) != 0
                or any(ref.page_size_bytes != page_bytes for ref in group_data_refs)
                or any(t.stride(0) != src_ts[0].stride(0) for t in src_ts)
                or any(t.stride(0) != dst_ts[0].stride(0) for t in dst_ts)
            ):
                return _orig_transfer_async(self, job_id, transfer_spec)
            num_transfer_bytes += group_size * len(group_data_refs) * page_bytes
            plan.append((src_ts, dst_ts, g_src, g_dst))

        if num_transfer_bytes < 64 * 1024:
            return _orig_transfer_async(self, job_id, transfer_spec)

        stream = (
            self._stream_pool.pop() if self._stream_pool else current_platform.Stream()
        )
        start_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )
        end_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

        if self.gpu_to_cpu:
            stream.wait_stream(current_platform.current_stream())
        if self._transfers:
            stream.wait_event(self._transfers[-1].end_event)

        gpu_ref_tensor = self.src_tensors[0] if self.gpu_to_cpu else self.dst_tensors[0]
        dev_idx = gpu_ref_tensor.device.index or 0
        # Dedicated per-handler StagingPool: D2H and H2D SingleDirectionOffloadingHandler
        # instances execute concurrently on independent MUSA streams and must never
        # share a GPU staging buffer.
        staging_pool = getattr(self, "_s5000_staging_pool", None)
        if staging_pool is None:
            staging_pool = StagingPool(device=dev_idx)
            self._s5000_staging_pool = staging_pool

        with current_platform.stream(stream):
            start_event.record(stream)
            for src_ts, dst_ts, g_src, g_dst in plan:
                transfer_kv_pages(
                    src_ts,
                    dst_ts,
                    g_src,
                    g_dst,
                    mode="staged",
                    stream=stream,
                    staging_pool=staging_pool,
                )
            end_event.record(stream)

        dummy = torch.empty(0, dtype=torch.int64)
        self._transfer_events[job_id] = end_event
        self._transfers.append(
            gw.Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                batch_src=dummy,
                batch_dst=dummy,
                batch_sizes=dummy,
            )
        )

        _CALL_COUNTS["kv_offload_d2h" if self.gpu_to_cpu else "kv_offload_h2d"] += 1
        _CALL_COUNTS["kv_offload_bytes"] += num_transfer_bytes
        return True

    def _musa_kvcacheio_shutdown(self):
        _orig_shutdown(self)
        staging_pool = getattr(self, "_s5000_staging_pool", None)
        if staging_pool is not None:
            staging_pool.release()
            self._s5000_staging_pool = None

    gw.SingleDirectionOffloadingHandler.transfer_async = _musa_kvcacheio_transfer_async
    gw.SingleDirectionOffloadingHandler.shutdown = _musa_kvcacheio_shutdown
    _KV_HOOK_INSTALLED = True
    if verbose or os.environ.get("S5000_OPT_VERBOSE") == "1":
        print(
            "[s5000_opt] Track 2 musa_kvcacheio installed into vLLM OffloadingConnector",
            flush=True,
        )
    return True


def install(verbose: bool = False) -> bool:
    """Install Track 1 (MoE Fusion) + Track 2 (musa_kvcacheio) hooks into vLLM / vllm-musa."""
    global _INSTALLED
    if _INSTALLED:
        install_kv_offload_patch(verbose=verbose)
        return True

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    if os.environ.get("S5000_OPT_DISABLE_MOE") != "1":
        from kernels.moe_fusion import (
            fused_moe_weighted_sum,
            fused_silu_mul_fp8_block_quant,
            fused_topk_softmax_renorm,
        )
        from vllm.utils.torch_utils import direct_register_custom_op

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
                    scale_ub=scale_ub,
                    is_scale_transposed=is_scale_transposed,
                    scale_ue8m0=False,
                    min_scale=1.0 / (448.0 * 512.0),
                    narrow_silu_mul=False,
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
                    min_scale=eps / 448.0,
                    narrow_silu_mul=True,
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

        _ensure_prewarmed()

    # 5. Patch vLLM V1 CPU<->GPU OffloadingConnector handler with Track 2 musa_kvcacheio
    install_kv_offload_patch(verbose=verbose)

    _INSTALLED = True
    if verbose or os.environ.get("S5000_OPT_VERBOSE") == "1":
        print("[s5000_opt] Track 1 (MoE Fusion) + Track 2 (musa_kvcacheio) installed into vLLM-MUSA", flush=True)
    return True
