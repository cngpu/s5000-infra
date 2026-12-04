"""Non-invasive runtime integration of Phase 1 + Track 1 (MoE Fusion) + Track 2 (musa_kvcacheio) into vLLM-MUSA.

Activates automatically across EngineCore and all TP/EP Worker subprocesses when
`S5000_OPT_ENABLE=1` (via `pip install -e .` autoload `.pth` or `PYTHONPATH=<repo>/s5000_opt/hook`),
or explicitly via `s5000_opt.install()`.
"""
from __future__ import annotations

import logging
import operator
import os
import sys

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .graph_budget import MUSA_SAFE_GRAPH_CAP, plan_musa_cudagraph_config

logger = logging.getLogger("s5000_opt.vllm_patch")

_INSTALLED = False
_PREWARMED = False
_PLATFORM_HOOK_INSTALLED = False
_AR_RMS_HOOK_INSTALLED = False
_KV_HOOK_INSTALLED = False
_DEEPGEMM_OP_HOOKS_INSTALLED = False
_DUMMY_I64: torch.Tensor | None = None

_CALL_COUNTS: dict[str, int] = {
    "graph_budget_applied": 0,
    "ar_rms_val_repaired": 0,
    "silu_block_quant": 0,
    "silu_colmajor": 0,
    "silu_musa_large": 0,
    "silu_deepgemm": 0,
    "add_rms_deepgemm": 0,
    "moe_sum": 0,
    "topk_softmax": 0,
    "grouped_topk": 0,
    "kv_offload_h2d": 0,
    "kv_offload_d2h": 0,
    "kv_offload_bytes": 0,
    "kv_offload_fallbacks": 0,
}


def _ensure_repo_on_path() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        import importlib.util

        if importlib.util.find_spec("kernels") is None:
            sys.path.append(repo_root)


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


def _postgrad_fusion_enabled() -> bool:
    return (
        os.environ.get("S5000_OPT_DISABLE_DEEPGEMM_FUSION") != "1"
        and os.environ.get("S5000_OPT_DISABLE_POSTGRAD_FUSION") != "1"
    )


def _install_postgrad_fusion_patch() -> None:
    import torch
    from vllm_musa.compilation.passes import pass_manager as pm

    manager = pm.MusaPostGradPassManager
    orig_configure = manager.configure
    if getattr(orig_configure, "_s5000_postgrad_patched", False):
        return

    def configure(self, config) -> None:
        orig_configure(self, config)
        if not (
            _postgrad_fusion_enabled()
            and getattr(config.model_config, "dtype", None) == torch.bfloat16
            and pm._has_validated_musa_device_capability()
            and pm._use_row_major_activation_scales(False)
        ):
            return
        for enabled, fusion in (
            (self.pass_config.fuse_act_quant, pm.MusaSiluDeepGemmFusionPass),
            (self.pass_config.fuse_norm_quant, pm.MusaRMSDeepGemmFusionPass),
        ):
            if enabled and not any(isinstance(p, fusion) for p in self.passes):
                with pm.set_current_vllm_config(config, check_compile=False):
                    self.passes.append(fusion(config))

    configure._s5000_postgrad_patched = True
    manager.configure = configure


def _hook_postgrad_pass_manager(platform) -> None:
    from vllm import envs

    original = platform.get_pass_manager_cls.__func__
    if getattr(original, "_s5000_postgrad_manager_hooked", False):
        return

    # The outer vLLM and AOT caches can load before Inductor checks the pass UUID.
    envs.environment_variables["S5000_OPT_POSTGRAD_CACHE_VERSION"] = (
        lambda: "2" if _postgrad_fusion_enabled() else "off"
    )
    envs.environment_variables.setdefault(
        "VLLM_MUSA_DEEPGEMM_ROW_MAJOR_ACT_SCALES",
        lambda: os.environ.get("VLLM_MUSA_DEEPGEMM_ROW_MAJOR_ACT_SCALES", "1"),
    )
    @classmethod
    def get_pass_manager_cls(cls) -> str:
        name = original(cls)
        if name == "vllm_musa.compilation.passes.MusaPostGradPassManager":
            _install_deepgemm_op_hooks()
            if _postgrad_fusion_enabled():
                _install_postgrad_fusion_patch()
        return name

    get_pass_manager_cls.__func__._s5000_postgrad_manager_hooked = True
    platform.get_pass_manager_cls = get_pass_manager_cls


def install_early_platform_patches(verbose: bool = False) -> bool:
    """Install EngineCore/Worker config hooks on MUSAPlatformBase before graph capture planning."""
    global _PLATFORM_HOOK_INSTALLED
    if _PLATFORM_HOOK_INSTALLED:
        return True

    _ensure_repo_on_path()
    from .bootstrap import _configure_single_node_mtshmem_defaults, _maybe_prepend_deepep_path
    from pathlib import Path

    _maybe_prepend_deepep_path(Path(__file__).resolve().parent.parent)
    _configure_single_node_mtshmem_defaults()

    try:
        import vllm_musa.platform as vmp
    except Exception as exc:
        logger.debug("s5000_opt: vllm_musa.platform not available yet: %s", exc)
        return False

    target_cls = getattr(vmp, "MUSAPlatformBase", None) or getattr(vmp, "MusaPlatform", None)
    if target_cls is None or getattr(target_cls, "_s5000_graph_budget_patched", False):
        _PLATFORM_HOOK_INSTALLED = True
        return True

    if hasattr(target_cls, "get_pass_manager_cls"):
        _hook_postgrad_pass_manager(target_cls)
    if os.environ.get("S5000_OPT_DISABLE_GRAPH_BUDGET") == "1":
        _PLATFORM_HOOK_INSTALLED = True
        return False

    def _maybe_apply_graph_budget(vllm_config) -> None:
        try:
            comp_cfg = getattr(vllm_config, "compilation_config", None)
            model_cfg = getattr(vllm_config, "model_config", None)
            spec_cfg = getattr(vllm_config, "speculative_config", None)
            use_dflash = getattr(spec_cfg, "use_dflash", None) if spec_cfg is not None else None
            is_dflash = bool(
                spec_cfg is not None
                and (use_dflash() if callable(use_dflash) else getattr(spec_cfg, "method", None) == "dflash")
            )
            if (
                comp_cfg is not None
                and model_cfg is not None
                and not is_dflash
                and getattr(comp_cfg, "cudagraph_capture_sizes", None) is None
                and getattr(comp_cfg, "cudagraph_mode", None) is None
                and os.environ.get("VLLM_MUSA_AUTO_GRAPH_BUDGET", "1") != "0"
            ):
                from vllm.config import CUDAGraphMode

                hf_cfg = getattr(model_cfg, "hf_config", None)
                txt_cfg = getattr(hf_cfg, "text_config", None)
                nlayers = int(
                    getattr(hf_cfg, "num_hidden_layers", None)
                    or getattr(txt_cfg, "num_hidden_layers", None)
                    or 32
                )
                safe_cap = max(1, int(os.environ.get("VLLM_MUSA_GRAPH_CAP", str(MUSA_SAFE_GRAPH_CAP))))
                sched_cfg = getattr(vllm_config, "scheduler_config", None)
                max_seqs = max(1, int(getattr(sched_cfg, "max_num_seqs", 512) or 512))
                prefer_full = os.environ.get("VLLM_MUSA_PREFER_FULL_DECODE_ONLY", "1") != "0"

                if (nlayers + 1) * 51 > safe_cap or os.environ.get("VLLM_MUSA_FORCE_GRAPH_BUDGET") == "1":
                    mode_name, sizes = plan_musa_cudagraph_config(
                        nlayers,
                        max_num_seqs=max_seqs,
                        prefer_full_decode_only=prefer_full,
                        safe_cap=safe_cap,
                    )
                    comp_cfg.cudagraph_mode = getattr(CUDAGraphMode, mode_name)
                    comp_cfg.cudagraph_capture_sizes = sizes
                    comp_cfg.max_cudagraph_capture_size = sizes[-1]
                    _CALL_COUNTS["graph_budget_applied"] += 1
                    msg = (
                        f"[s5000_opt] Auto graph-cap budget active "
                        f"(layers={nlayers}, cap={safe_cap}, max_seqs={max_seqs}): "
                        f"mode={mode_name}, sizes={sizes}"
                    )
                    logger.info(msg)
                    if os.environ.get("S5000_OPT_VERBOSE") == "1":
                        print(msg, flush=True)
        except Exception as exc:
            logger.warning("s5000_opt: graph budget planner skipped due to error: %s", exc)

    # Primary hook: `apply_config_platform_defaults` runs BEFORE vLLM populates default
    # `cudagraph_capture_sizes` / `cudagraph_mode` and BEFORE `IrOpPriorityConfig` selection,
    # allowing exact distinction between user defaults (`None`) and explicit overrides.
    if hasattr(target_cls, "apply_config_platform_defaults"):
        raw_def = target_cls.__dict__.get("apply_config_platform_defaults")
        orig_def = (
            raw_def.__func__
            if isinstance(raw_def, classmethod)
            else getattr(target_cls, "apply_config_platform_defaults")
        )

        @classmethod  # type: ignore[misc]
        def _patched_apply_defaults(cls, vllm_config) -> None:
            if isinstance(raw_def, classmethod):
                orig_def(cls, vllm_config)
            else:
                orig_def(vllm_config)
            _maybe_apply_graph_budget(vllm_config)

        target_cls.apply_config_platform_defaults = _patched_apply_defaults  # type: ignore[assignment]

    # Secondary hook: `check_and_update_config` for direct callers / unit tests that construct
    # `CompilationConfig()` without going through `apply_config_platform_defaults`.
    raw_attr = target_cls.__dict__.get("check_and_update_config")
    orig_fn = raw_attr.__func__ if isinstance(raw_attr, classmethod) else getattr(target_cls, "check_and_update_config")

    @classmethod  # type: ignore[misc]
    def _patched_check_and_update_config(cls, vllm_config) -> None:
        _maybe_apply_graph_budget(vllm_config)
        if isinstance(raw_attr, classmethod):
            return orig_fn(cls, vllm_config)
        return orig_fn(vllm_config)

    target_cls.check_and_update_config = _patched_check_and_update_config  # type: ignore[assignment]
    target_cls._s5000_graph_budget_patched = True  # type: ignore[attr-defined]
    _PLATFORM_HOOK_INSTALLED = True
    if verbose or os.environ.get("S5000_OPT_VERBOSE") == "1":
        print(f"[s5000_opt] Phase 1 auto graph-cap budget hooked onto {target_cls.__name__}", flush=True)
    return True


def install_ar_rms_val_patch(verbose: bool = False) -> bool:
    """Repair missing FX FakeTensor metadata ('val') on unpatched MusaAllReduceRMSNormFusionPass."""
    global _AR_RMS_HOOK_INSTALLED
    if _AR_RMS_HOOK_INSTALLED:
        return True
    if os.environ.get("S5000_OPT_DISABLE_AR_RMS_FIX") == "1":
        return False

    try:
        import torch
        import vllm_musa._inductor.musa_allreduce_rms_fusion as ar_mod
    except Exception as exc:
        logger.debug("s5000_opt: musa_allreduce_rms_fusion not imported yet: %s", exc)
        return False

    pass_cls = getattr(ar_mod, "MusaAllReduceRMSNormFusionPass", None)
    if pass_cls is None or getattr(pass_cls, "_s5000_val_patched", False):
        _AR_RMS_HOOK_INSTALLED = True
        return True

    orig_call = pass_cls.__call__

    def _patched_pass_call(self, graph):
        ret = orig_call(self, graph)
        op_raw = getattr(getattr(torch.ops, "vllm", None), "musa_fused_allreduce_residual_rms_norm", None)
        op_noraw = getattr(getattr(torch.ops, "vllm", None), "musa_fused_allreduce_residual_rms_norm_no_raw", None)
        targets_raw = {op_raw, getattr(op_raw, "default", None)} - {None}
        targets_noraw = {op_noraw, getattr(op_noraw, "default", None)} - {None}
        all_targets = targets_raw | targets_noraw
        if not all_targets:
            return ret

        for node in graph.nodes:
            if node.op != "call_function" or node.target not in all_targets:
                continue
            x_node = node.args[0] if len(node.args) > 0 else None
            res_node = node.args[1] if len(node.args) > 1 else None
            x_val = getattr(x_node, "meta", {}).get("val")
            res_val = getattr(res_node, "meta", {}).get("val")
            rms_val = res_val if res_val is not None else x_val
            raw_val = x_val if x_val is not None else res_val
            if rms_val is None:
                continue

            repaired = False
            if "val" not in node.meta:
                node.meta["val"] = (
                    (rms_val, rms_val, raw_val) if node.target in targets_raw else (rms_val, rms_val)
                )
                repaired = True
            tuple_val = node.meta.get("val")
            if isinstance(tuple_val, tuple):
                for user in node.users:
                    if (
                        user.op == "call_function"
                        and user.target is operator.getitem
                        and "val" not in user.meta
                        and len(user.args) >= 2
                        and isinstance(user.args[1], int)
                        and 0 <= user.args[1] < len(tuple_val)
                    ):
                        user.meta["val"] = tuple_val[user.args[1]]
                        repaired = True
            if repaired:
                _CALL_COUNTS["ar_rms_val_repaired"] += 1
        return ret

    pass_cls.__call__ = _patched_pass_call
    pass_cls._s5000_val_patched = True  # type: ignore[attr-defined]
    _AR_RMS_HOOK_INSTALLED = True
    if verbose or os.environ.get("S5000_OPT_VERBOSE") == "1":
        print("[s5000_opt] Phase 1 MusaAllReduceRMSNormFusionPass 'val' guard installed", flush=True)
    return True


def _is_contiguous_ids(ids) -> bool:
    return len(ids) <= 1 or bool(((ids[1:] - ids[:-1]) == 1).all())


def _kv_rows_match(tensors, page_bytes: int) -> bool:
    row_strides = set()
    for t in tensors:
        if t.ndim != 2 or t.stride(1) != 1 or t.shape[1] * t.element_size() != page_bytes:
            return False
        stride = t.stride(0) * t.element_size()
        if t.data_ptr() % 16 or stride % 16:
            return False
        row_strides.add(stride)
    return len(row_strides) == 1


def install_kv_offload_patch(verbose: bool = False) -> bool:
    """Patch vLLM V1 CPU<->GPU SingleDirectionOffloadingHandler to use Track 2 musa_kvcacheio."""
    global _KV_HOOK_INSTALLED, _DUMMY_I64
    if _KV_HOOK_INSTALLED:
        return True
    if os.environ.get("S5000_OPT_DISABLE_KVIO") == "1":
        return False

    _ensure_repo_on_path()

    try:
        import torch
        from kernels.musa_kvcacheio import StagingPool, transfer_kv_pages
        from vllm.platforms import current_platform
        from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, GPULoadStoreSpec
        import vllm.v1.kv_offload.cpu.gpu_worker as gw
    except Exception as exc:
        logger.debug("s5000_opt: skipping Track 2 KV offload patch: %s", exc)
        return False

    if _DUMMY_I64 is None:
        _DUMMY_I64 = torch.empty(0, dtype=torch.int64)

    _orig_transfer_async = gw.SingleDirectionOffloadingHandler.transfer_async
    _orig_shutdown = gw.SingleDirectionOffloadingHandler.shutdown

    def _musa_kvcacheio_transfer_async(self, job_id: int, transfer_spec) -> bool:
        tensors = (*self.src_tensors, *self.dst_tensors)
        device = next((t.device for t in tensors if t.device.type == "musa"), None)
        is_musa = current_platform.is_musa()
        strided = is_musa and any(t.ndim == 2 and t.stride(1) != 1 for t in tensors)

        def clean_pool(pool) -> None:
            pool[:] = [item for item in pool if item.device == device]

        def fallback() -> bool:
            if strided:
                raise ValueError("Non-unit KV column strides require matching 1:1 logical pages")
            _CALL_COUNTS["kv_offload_fallbacks"] += 1
            if device is None:
                return _orig_transfer_async(self, job_id, transfer_spec)
            with torch.musa.device(device):
                clean_pool(self._stream_pool)
                clean_pool(self._event_pool)
                return _orig_transfer_async(self, job_id, transfer_spec)

        if (
            device is None
            or not is_musa
            or self.src_block_size_factor != 1
            or self.dst_block_size_factor != 1
        ):
            return fallback()

        src_spec, dst_spec = transfer_spec
        if not (
            isinstance(src_spec, BlockIDsLoadStoreSpec)
            and isinstance(dst_spec, BlockIDsLoadStoreSpec)
        ):
            return fallback()

        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        if not isinstance(gpu_spec, GPULoadStoreSpec):
            return fallback()

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        group_sizes = gpu_spec.group_sizes
        total_group_blocks = sum(group_sizes)
        if (
            len(src_blocks) == 0
            or total_group_blocks == 0
            or len(src_blocks) != len(dst_blocks)
            or len(src_blocks) != total_group_blocks
            or len(group_sizes) != len(self.kv_cache_groups_data_refs)
        ):
            return fallback()

        plan = []
        offset = 0
        num_transfer_bytes = 0
        for group_size, group_data_refs in zip(
            group_sizes, self.kv_cache_groups_data_refs
        ):
            if group_size == 0:
                continue
            if not group_data_refs:
                return fallback()
            g_src = src_blocks[offset : offset + group_size]
            g_dst = dst_blocks[offset : offset + group_size]
            offset += group_size
            src_ts = [self.src_tensors[ref.tensor_idx] for ref in group_data_refs]
            dst_ts = [self.dst_tensors[ref.tensor_idx] for ref in group_data_refs]
            page_bytes = group_data_refs[0].page_size_bytes
            mode = "staged"
            if strided:
                # The stock DMA path also treats each page as contiguous bytes.
                if any(ref.page_size_bytes != page_bytes for ref in group_data_refs) or any(
                    t.ndim != 2 or t.shape[1] * t.element_size() != page_bytes for t in (*src_ts, *dst_ts)
                ):
                    return fallback()
                mode = "strided"
            else:
                if (
                    page_bytes < 16
                    or page_bytes > 512 * 1024
                    or page_bytes % 16
                    or any(ref.page_size_bytes != page_bytes for ref in group_data_refs)
                ):
                    return fallback()
                if len(src_ts) == 1 and _is_contiguous_ids(g_src) and _is_contiguous_ids(g_dst):
                    mode = "coalesced"
                elif page_bytes >= 256 * 1024:
                    host_ids = g_dst if self.gpu_to_cpu else g_src
                    if not _is_contiguous_ids(host_ids) or len(src_ts) * page_bytes > 32 * 1024 * 1024:
                        return fallback()
                if not _kv_rows_match(src_ts, page_bytes) or not _kv_rows_match(dst_ts, page_bytes):
                    return fallback()

            num_transfer_bytes += group_size * len(group_data_refs) * page_bytes
            plan.append((src_ts, dst_ts, g_src, g_dst, mode))

        if offset != total_group_blocks or (not strided and num_transfer_bytes < 64 * 1024):
            return fallback()

        with torch.musa.device(device):
            clean_pool(self._stream_pool)
            clean_pool(self._event_pool)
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

            staging_pool = getattr(self, "_s5000_staging_pool", None)
            if staging_pool is None and any(mode == "staged" for *_, mode in plan):
                staging_pool = StagingPool(device=device)
                self._s5000_staging_pool = staging_pool

            with current_platform.stream(stream):
                start_event.record(stream)
                for src_ts, dst_ts, g_src, g_dst, mode in plan:
                    if mode == "strided":
                        page_pairs = list(zip(g_src.tolist(), g_dst.tolist()))
                        for src, dst in zip(src_ts, dst_ts):
                            for src_id, dst_id in page_pairs:
                                dst[dst_id].copy_(src[src_id], non_blocking=True)
                    else:
                        transfer_kv_pages(
                            src_ts,
                            dst_ts,
                            g_src,
                            g_dst,
                            mode=mode,
                            stream=stream,
                            staging_pool=staging_pool,
                        )
                end_event.record(stream)

        # Recycle descriptor tuple from _buffer_pool if present so _buffer_pool stays <= 1 entry.
        batch_src, batch_dst, batch_sizes = (
            self._buffer_pool.pop()
            if self._buffer_pool
            else (_DUMMY_I64, _DUMMY_I64, _DUMMY_I64)
        )
        self._transfer_events[job_id] = end_event
        self._transfers.append(
            gw.Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                batch_src=batch_src,
                batch_dst=batch_dst,
                batch_sizes=batch_sizes,
            )
        )

        if strided:
            _CALL_COUNTS["kv_offload_fallbacks"] += 1
        else:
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


def _install_deepgemm_op_hooks() -> bool:
    global _DEEPGEMM_OP_HOOKS_INSTALLED
    if _DEEPGEMM_OP_HOOKS_INSTALLED:
        return True
    if not _postgrad_fusion_enabled():
        return False

    try:
        import torch
        import vllm_musa.model_executor.kernels.linear.scaled_mm.deep_gemm as vdg
        from kernels.moe_fusion import fused_add_rmsnorm_fp8_group_quant, fused_silu_mul_fp8_block_quant
        from vllm.platforms import current_platform
        from vllm.utils.torch_utils import vllm_lib

        # The bootstrap can run while the plugin is still importing this module.
        if not hasattr(vdg, "_musa_fused_add_rms_deepgemm_fp8_op"):
            return False

        _orig_add_rms_dg = vdg._musa_fused_add_rms_deepgemm_fp8_op
        _orig_silu_dg = vdg._musa_silu_deepgemm_fp8_op

        def _patched_add_rms_deepgemm_fp8_op(
            input: torch.Tensor,
            residual: torch.Tensor,
            norm_weight: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
            group_size: int,
            use_deep_gemm_e8m0: bool,
            epsilon: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if (
                input.device.type == "musa"
                and group_size == 128
                and not use_deep_gemm_e8m0
                and vdg._use_row_major_activation_scales(use_deep_gemm_e8m0)
                and input.ndim == 2
                and input.shape[-1] % 128 == 0
                and weight.ndim == 2
                and weight.shape[-1] == input.shape[-1]
                and residual.shape == input.shape
                and residual.device == input.device
                and norm_weight.device == input.device
                and norm_weight.ndim == 1
                and norm_weight.shape[0] == input.shape[-1]
                and input.dtype == torch.bfloat16
                and residual.dtype == input.dtype
                and norm_weight.dtype == input.dtype
                and input.is_contiguous()
                and residual.is_contiguous()
                and norm_weight.is_contiguous()
                and input.data_ptr() % 16 == 0
                and residual.data_ptr() % 16 == 0
                and norm_weight.data_ptr() % 16 == 0
                and _ensure_prewarmed()
            ):
                # The custom op returns the updated residual without mutating its input.
                residual_out = torch.empty_like(residual)
                if residual_out.data_ptr() % 16 == 0:
                    q_in, s_in, residual_out = fused_add_rmsnorm_fp8_group_quant(
                        input, residual, norm_weight, eps=epsilon, residual_out=residual_out,
                    )
                    output = torch.empty(
                        (input.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=input.device,
                    )
                    vdg.fp8_gemm_nt(
                        (q_in, s_in), (weight, weight_scale), output, is_deep_gemm_e8m0_used=False,
                    )
                    _CALL_COUNTS["add_rms_deepgemm"] += 1
                    return output, residual_out
            return _orig_add_rms_dg(
                input,
                residual,
                norm_weight,
                weight,
                weight_scale,
                group_size,
                use_deep_gemm_e8m0,
                epsilon,
            )

        def _patched_silu_deepgemm_fp8_op(
            input: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
            group_size: int,
            use_deep_gemm_e8m0: bool,
        ) -> torch.Tensor:
            hidden_size = input.shape[-1] // 2 if input.ndim == 2 else 0
            if (
                input.device.type == "musa"
                and group_size == 128
                and not use_deep_gemm_e8m0
                and vdg._use_row_major_activation_scales(use_deep_gemm_e8m0)
                and input.ndim == 2
                and input.shape[-1] % 256 == 0
                and weight.ndim == 2
                and hidden_size == weight.shape[-1]
                and input.dtype == torch.bfloat16
                and input.is_contiguous()
                and input.data_ptr() % 16 == 0
                and _ensure_prewarmed()
            ):
                _CALL_COUNTS["silu_deepgemm"] += 1
                q_in, s_in = fused_silu_mul_fp8_block_quant(
                    input,
                    group_size=128,
                    eps=1e-10,
                )
                output = torch.empty(
                    (q_in.shape[0], weight.shape[0]),
                    dtype=torch.bfloat16,
                    device=q_in.device,
                )
                vdg.fp8_gemm_nt(
                    (q_in, s_in),
                    (weight, weight_scale),
                    output,
                    is_deep_gemm_e8m0_used=False,
                )
                return output
            return _orig_silu_dg(input, weight, weight_scale, group_size, use_deep_gemm_e8m0)

        vdg._musa_fused_add_rms_deepgemm_fp8_op = _patched_add_rms_deepgemm_fp8_op
        vdg._musa_silu_deepgemm_fp8_op = _patched_silu_deepgemm_fp8_op
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"(?s).*Overriding a previously registered kernel.*",
                    category=UserWarning,
                )
                vllm_lib.impl(
                    "musa_fused_add_rms_deepgemm_fp8_op",
                    _patched_add_rms_deepgemm_fp8_op,
                    dispatch_key=current_platform.dispatch_key,
                    allow_override=True,
                )
                vllm_lib.impl(
                    "musa_silu_deepgemm_fp8_op",
                    _patched_silu_deepgemm_fp8_op,
                    dispatch_key=current_platform.dispatch_key,
                    allow_override=True,
                )
        except TypeError:
            pass
    except Exception as exc:
        logger.debug("s5000_opt: skipping DeepGEMM RMS/SiLU op override: %s", exc)
        return False

    _DEEPGEMM_OP_HOOKS_INSTALLED = True
    return True


def install(verbose: bool = False) -> bool:
    """Install Phase 1 + Track 1 (MoE/DeepGEMM Fusion) + Track 2 (musa_kvcacheio) hooks into vLLM-MUSA."""
    global _INSTALLED
    install_early_platform_patches(verbose=verbose)
    install_ar_rms_val_patch(verbose=verbose)

    if _INSTALLED:
        _install_deepgemm_op_hooks()
        install_kv_offload_patch(verbose=verbose)
        return True

    _ensure_repo_on_path()

    if os.environ.get("S5000_OPT_DISABLE_MOE") != "1":
        import torch

        # Expose `torch` in module globals so `torch._library.infer_schema` can resolve
        # stringified `torch.Tensor` annotations (`from __future__ import annotations`).
        globals()["torch"] = torch
        import kernels.moe_fusion as moe_fusion
        from kernels.moe_fusion import (
            fused_moe_weighted_sum,
            fused_silu_mul_fp8_block_quant,
            fused_topk_softmax_renorm,
        )
        from vllm.utils.torch_utils import direct_register_custom_op, vllm_lib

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
                and input.data_ptr() % 16 == 0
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

        # 2. Patch colmajor DeepGEMM helper (supports both ue8m0=False and ue8m0=True)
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

            ue8m0 = bool(is_deep_gemm_e8m0_used() if use_ue8m0 is None else use_ue8m0)
            if (
                input.device.type == "musa"
                and input.ndim == 2
                and input.is_contiguous()
                and input.data_ptr() % 16 == 0
                and input.dtype in (torch.bfloat16, torch.float16)
                and clamp_limit is None
                and group_size == 128
                and alpha == 1.0
                and beta == 0.0
                and input.shape[-1] % 256 == 0
                and (output is None or (
                    output.is_contiguous() and output.dtype == torch.float8_e4m3fn
                    and output.device == input.device and output.data_ptr() % 16 == 0
                ))
                and _ensure_prewarmed()
            ):
                _CALL_COUNTS["silu_colmajor"] += 1
                out_q, out_s = fused_silu_mul_fp8_block_quant(
                    input,
                    out_q=output,
                    group_size=128,
                    eps=eps,
                    is_scale_transposed=True,
                    scale_ue8m0=ue8m0,
                    min_scale=None,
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

        # 3. Patch vllm_musa contiguous MoE SiLU+FP8 helper for decode/small-chunk batches (M <= 256):
        #    tvm_ffi avoids JIT Python launch overhead at M <= 256 (1.38x-1.41x faster eager, 1.00x-1.01x Graph),
        #    while delegating M > 256 to vllm_musa's multi-row-tiled per_token_group_quant_8bit.
        if os.environ.get("S5000_OPT_DISABLE_SILU_MUSA_LARGE") != "1":
            try:
                import vllm_musa.model_executor.layers.fused_moe.fused_moe as vm_fmoe

                if hasattr(vm_fmoe, "_silu_mul_per_token_group_fp8_quant_musa_large"):
                    _orig_musa_large = vm_fmoe._silu_mul_per_token_group_fp8_quant_musa_large

                    def _patched_silu_musa_large(
                        input_tensor: torch.Tensor,
                        output: torch.Tensor,
                        group_size: int,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        if (
                            input_tensor.device.type == "musa"
                            and input_tensor.ndim == 2
                            and input_tensor.shape[0] <= 256
                            and input_tensor.is_contiguous()
                            and output.is_contiguous()
                            and input_tensor.data_ptr() % 16 == 0
                            and output.data_ptr() % 16 == 0
                            and output.device == input_tensor.device
                            and input_tensor.dtype in (torch.bfloat16, torch.float16)
                            and output.dtype == torch.float8_e4m3fn
                            and group_size == 128
                            and input_tensor.shape[-1] % 256 == 0
                            and _ensure_prewarmed()
                        ):
                            _CALL_COUNTS["silu_musa_large"] += 1
                            return fused_silu_mul_fp8_block_quant(
                                input_tensor,
                                out_q=output,
                                group_size=128,
                                eps=1e-10,
                                is_scale_transposed=False,
                                scale_ue8m0=False,
                                narrow_silu_mul=False,
                            )
                        return _orig_musa_large(input_tensor, output, group_size)

                    vm_fmoe._silu_mul_per_token_group_fp8_quant_musa_large = _patched_silu_musa_large
            except Exception as exc:
                logger.debug("s5000_opt: skipping _silu_mul_per_token_group_fp8_quant_musa_large patch: %s", exc)

        # 5. Patch vllm_musa maybe_fast_moe_sum
        try:
            import vllm_musa.jit_kernel.csrc.moe as musa_moe

            _orig_maybe_sum = musa_moe.maybe_fast_moe_sum

            def _patched_maybe_fast_moe_sum(x: torch.Tensor, out: torch.Tensor) -> bool:
                if (
                    x.device.type == "musa"
                    and x.is_contiguous()
                    and out.is_contiguous()
                    and x.data_ptr() % 16 == 0
                    and out.data_ptr() % 16 == 0
                    and out.device == x.device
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

        # 6. Patch vllm_musa topk_softmax (dynamically supporting generalized E/K when available)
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
                supported_e = getattr(moe_fusion, "SUPPORTED_TOPK_EXPERTS", (128,))
                supported_k = getattr(moe_fusion, "SUPPORTED_TOPK_KS", (8,))
                num_e = gating_output.shape[-1] if gating_output.ndim == 2 else -1
                num_k = topk_ids.shape[-1] if topk_ids.ndim == 2 else -1
                if (
                    gating_output.device.type == "musa"
                    and gating_output.is_contiguous()
                    and topk_weights.is_contiguous()
                    and topk_ids.is_contiguous()
                    and gating_output.ndim == 2
                    and num_e in supported_e
                    and num_k in supported_k
                    and num_k <= num_e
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

        # 7. Patch DeepSeek/Qwen grouped_topk router when fused_grouped_topk is available
        if (
            os.environ.get("S5000_OPT_DISABLE_GROUPED_TOPK") != "1"
            and hasattr(moe_fusion, "fused_grouped_topk")
        ):
            try:
                import vllm_musa.model_executor.layers.fused_moe.router.grouped_topk_router as gtr

                _orig_grouped_topk = gtr.grouped_topk
                fused_grouped_topk = moe_fusion.fused_grouped_topk

                def _s5000_grouped_topk_op(
                    gating_output: torch.Tensor,
                    correction_bias_or_empty: torch.Tensor,
                    has_bias: bool,
                    topk: int,
                    renormalize: bool,
                    num_expert_group: int,
                    topk_group: int,
                    is_sigmoid: bool,
                    routed_scaling_factor: float,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return fused_grouped_topk(
                        gating_output,
                        topk=topk,
                        renormalize=renormalize,
                        num_expert_group=num_expert_group,
                        topk_group=topk_group,
                        scoring_func="sigmoid" if is_sigmoid else "softmax",
                        routed_scaling_factor=routed_scaling_factor,
                        correction_bias=correction_bias_or_empty if has_bias else None,
                    )

                def _s5000_grouped_topk_fake(
                    gating_output: torch.Tensor,
                    correction_bias_or_empty: torch.Tensor,
                    has_bias: bool,
                    topk: int,
                    renormalize: bool,
                    num_expert_group: int,
                    topk_group: int,
                    is_sigmoid: bool,
                    routed_scaling_factor: float,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    n = gating_output.shape[0]
                    return (
                        torch.empty((n, topk), dtype=torch.float32, device=gating_output.device),
                        torch.empty((n, topk), dtype=torch.int32, device=gating_output.device),
                    )

                if not hasattr(torch.ops.vllm, "s5000_grouped_topk"):
                    direct_register_custom_op(
                        op_name="s5000_grouped_topk",
                        op_func=_s5000_grouped_topk_op,
                        fake_impl=_s5000_grouped_topk_fake,
                    )

                def _patched_grouped_topk(
                    hidden_states: torch.Tensor,
                    gating_output: torch.Tensor,
                    topk: int,
                    renormalize: bool,
                    num_expert_group: int = 0,
                    topk_group: int = 0,
                    scoring_func: str = "softmax",
                    routed_scaling_factor: float = 1.0,
                    e_score_correction_bias: torch.Tensor | None = None,
                    num_fused_shared_experts: int = 0,
                    **kwargs,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    supported_ge = getattr(moe_fusion, "SUPPORTED_GROUPED_EXPERTS", (128, 256))
                    num_e = gating_output.shape[-1] if gating_output.ndim == 2 else -1
                    ng = num_expert_group if num_expert_group > 0 else 1
                    tg = topk_group if topk_group > 0 else 1
                    if (
                        gating_output.device.type == "musa"
                        and gating_output.ndim == 2
                        and gating_output.is_contiguous()
                        and gating_output.dtype in (torch.float32, torch.bfloat16, torch.float16)
                        and num_e in supported_ge
                        and topk in (1, 2, 4, 6, 8)
                        and ng in (1, 2, 4, 8, 16)
                        and 1 <= tg <= ng
                        and (num_e // ng) * tg >= topk
                        and scoring_func in ("sigmoid", "softmax")
                        and num_fused_shared_experts == 0
                        and not kwargs
                        and (
                            e_score_correction_bias is None
                            or (
                                e_score_correction_bias.is_contiguous()
                                and e_score_correction_bias.ndim == 1
                                and e_score_correction_bias.shape[0] == num_e
                                and e_score_correction_bias.dtype in (torch.float32, torch.bfloat16, torch.float16)
                            )
                        )
                        and _ensure_prewarmed()
                    ):
                        _CALL_COUNTS["grouped_topk"] += 1
                        bias_arg = (
                            e_score_correction_bias
                            if e_score_correction_bias is not None
                            else gating_output.new_empty((0,), dtype=torch.float32)
                        )
                        return torch.ops.vllm.s5000_grouped_topk(
                            gating_output,
                            bias_arg,
                            e_score_correction_bias is not None,
                            int(topk),
                            bool(renormalize),
                            int(ng),
                            int(tg),
                            scoring_func == "sigmoid",
                            float(routed_scaling_factor),
                        )
                    return _orig_grouped_topk(
                        hidden_states=hidden_states,
                        gating_output=gating_output,
                        topk=topk,
                        renormalize=renormalize,
                        num_expert_group=num_expert_group,
                        topk_group=topk_group,
                        scoring_func=scoring_func,
                        routed_scaling_factor=routed_scaling_factor,
                        e_score_correction_bias=e_score_correction_bias,
                        num_fused_shared_experts=num_fused_shared_experts,
                        **kwargs,
                    )

                gtr.grouped_topk = _patched_grouped_topk
                try:
                    import vllm_musa.model_executor.layers.fused_moe.router.fused_topk_router as ftr

                    if hasattr(ftr, "grouped_topk"):
                        ftr.grouped_topk = _patched_grouped_topk
                except Exception:
                    pass
            except Exception as exc:
                logger.debug("s5000_opt: skipping grouped_topk patch: %s", exc)

        _ensure_prewarmed()

    _install_deepgemm_op_hooks()

    # 8. Patch vLLM V1 CPU<->GPU OffloadingConnector handler with Track 2 musa_kvcacheio
    install_kv_offload_patch(verbose=verbose)

    _INSTALLED = True
    if verbose or os.environ.get("S5000_OPT_VERBOSE") == "1":
        print(
            f"[s5000_opt pid={os.getpid()}] Phase 1 + Track 1 (MoE/DeepGEMM) + Track 2 (musa_kvcacheio) installed",
            flush=True,
        )
    return True
