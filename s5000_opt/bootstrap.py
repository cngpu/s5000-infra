"""Zero-touch process bootstrap for s5000_opt across EngineCore and TP/EP workers."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path

_ACTIVATED = False


def _maybe_prepend_deepep_path(repo_root: Path) -> None:
    deepep_dir = repo_root / "third_party" / "MT-DeepEP"
    if not (deepep_dir / "deep_ep").is_dir():
        return
    if not any(deepep_dir.glob("deep_ep_cpp*.so")):
        return
    deepep_str = str(deepep_dir)
    if deepep_str not in sys.path:
        sys.path.insert(0, deepep_str)


def _configure_single_node_mtshmem_defaults() -> None:
    nnodes_str = os.environ.get("NNODES") or os.environ.get("PET_NNODES") or "1"
    try:
        nnodes = int(nnodes_str)
    except ValueError:
        nnodes = 1
    if nnodes == 1:
        # Prevent MUSA 5.2.0 single-node P2P runs from dlopening stale MUSA 4.x IBGDA plugins.
        os.environ.setdefault("NVSHMEM_IB_ENABLE_IBGDA", "0")
        if os.environ.get("NVSHMEM_IB_ENABLE_IBGDA") == "0":
            os.environ.setdefault("NVSHMEM_REMOTE_TRANSPORT", "none")


class _PostLoadPatchLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: importlib.abc.Loader, callback):
        self._orig_loader = orig_loader
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig_loader.exec_module(module)
        self._callback(module)


class _S5000ImportFinder(importlib.abc.MetaPathFinder):
    _TARGETS = {
        "vllm_musa.platform": "_on_platform",
        "vllm_musa._inductor.musa_allreduce_rms_fusion": "_on_ar_rms",
        "vllm.model_executor.layers.fused_moe.experts.triton_moe": "_on_worker_moe",
        "vllm_musa.model_executor.layers.fused_moe.fused_moe": "_on_worker_moe",
        "vllm.device_allocator.cumem": "_on_vllm_cumem",
        "veomni.ops.kernel_registry": "_on_veomni",
        "veomni.models.auto": "_on_veomni",
    }

    def __init__(self) -> None:
        self._in_progress: set[str] = set()
        self._done: set[str] = set()

    def find_spec(self, fullname: str, path=None, target=None):
        handler_name = self._TARGETS.get(fullname)
        if handler_name is None or fullname in self._in_progress or fullname in self._done:
            return None

        self._in_progress.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self._in_progress.discard(fullname)

        if spec is None or spec.loader is None:
            return None

        callback = getattr(self, handler_name)
        spec.loader = _PostLoadPatchLoader(spec.loader, lambda mod, fn=fullname, cb=callback: self._run(fn, mod, cb))
        return spec

    def _run(self, fullname: str, module, callback) -> None:
        self._done.add(fullname)
        try:
            callback(module)
        except Exception as exc:
            print(f"[s5000_opt] bootstrap warning on {fullname}: {exc}", file=sys.stderr, flush=True)

    @staticmethod
    def _on_platform(_module) -> None:
        import s5000_opt.vllm_patch as vp
        vp.install_early_platform_patches(verbose=(os.environ.get("S5000_OPT_VERBOSE") == "1"))

    @staticmethod
    def _on_ar_rms(_module) -> None:
        import s5000_opt.vllm_patch as vp
        vp.install_ar_rms_val_patch(verbose=(os.environ.get("S5000_OPT_VERBOSE") == "1"))

    @staticmethod
    def _on_worker_moe(_module) -> None:
        import s5000_opt.vllm_patch as vp
        vp.install(verbose=(os.environ.get("S5000_OPT_VERBOSE") == "1"))

    @staticmethod
    def _on_vllm_cumem(_module) -> None:
        if os.environ.get("S5000_OPT_DISABLE_VMM_SLEEP") == "1":
            return
        from kernels.musa_vmm.vllm_sleep_patch import install_vllm_musa_sleep_mode
        install_vllm_musa_sleep_mode()

    @staticmethod
    def _on_veomni(_module) -> None:
        if os.environ.get("S5000_OPT_DISABLE_VEOMNI") == "1":
            return
        import s5000_opt.veomni_patch as vep
        vep.install()


def activate() -> bool:
    global _ACTIVATED
    if _ACTIVATED:
        return True
    if os.environ.get("S5000_OPT_ENABLE") != "1":
        return False

    repo_root = Path(__file__).resolve().parent.parent
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        import importlib.util

        if importlib.util.find_spec("kernels") is None:
            # Append rather than insert(0) so global .pth activation never shadows
            # top-level modules (e.g. `tests`, `scripts`) in unrelated working directories.
            sys.path.append(repo_str)

    _maybe_prepend_deepep_path(repo_root)
    _configure_single_node_mtshmem_defaults()

    sys.meta_path.insert(0, _S5000ImportFinder())

    # Also apply immediately for any target modules already imported before activate().
    verbose = os.environ.get("S5000_OPT_VERBOSE") == "1"
    if os.environ.get("S5000_OPT_DISABLE_SGLANG") != "1":
        try:
            import s5000_opt.sglang_patch as sp
            sp.install(verbose=verbose)
        except Exception as exc:
            print(f"[s5000_opt] bootstrap warning on sglang_patch: {exc}", file=sys.stderr, flush=True)

    if "vllm_musa.platform" in sys.modules:
        import s5000_opt.vllm_patch as vp
        vp.install_early_platform_patches(verbose=verbose)
    if "vllm_musa._inductor.musa_allreduce_rms_fusion" in sys.modules:
        import s5000_opt.vllm_patch as vp
        vp.install_ar_rms_val_patch(verbose=verbose)
    if (
        "vllm_musa.model_executor.layers.fused_moe.fused_moe" in sys.modules
        or "vllm.model_executor.layers.fused_moe.experts.triton_moe" in sys.modules
    ):
        import s5000_opt.vllm_patch as vp
        vp.install(verbose=verbose)
    if (
        "vllm.device_allocator.cumem" in sys.modules
        and os.environ.get("S5000_OPT_DISABLE_VMM_SLEEP") != "1"
    ):
        from kernels.musa_vmm.vllm_sleep_patch import install_vllm_musa_sleep_mode
        install_vllm_musa_sleep_mode()
    if (
        ("veomni.ops.kernel_registry" in sys.modules or "veomni.models.auto" in sys.modules)
        and os.environ.get("S5000_OPT_DISABLE_VEOMNI") != "1"
    ):
        import s5000_opt.veomni_patch as vep
        vep.install()

    _ACTIVATED = True
    return True
