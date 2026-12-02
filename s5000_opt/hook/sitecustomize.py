"""Auto-install s5000_opt Track 1 kernels in vLLM worker subprocesses when S5000_OPT_ENABLE=1."""
import os
import sys

if os.environ.get("S5000_OPT_ENABLE") == "1":
    _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

    # Install lazily right after vllm_musa initializes, via an import hook on vllm_musa.platform
    import importlib.abc
    import importlib.machinery

    class _S5000OptHook(importlib.abc.MetaPathFinder):
        _triggered = False

        def find_spec(self, fullname, path, target=None):
            if not self._triggered and fullname in (
                "vllm.model_executor.layers.fused_moe.experts.triton_moe",
                "vllm_musa.model_executor.layers.fused_moe.fused_moe",
            ):
                self._triggered = True
                # Remove ourselves first to prevent recursion
                try:
                    sys.meta_path.remove(self)
                except ValueError:
                    pass
                try:
                    import s5000_opt.vllm_patch as vp
                    vp.install(verbose=(os.environ.get("S5000_OPT_VERBOSE") == "1"))
                except Exception as exc:
                    print(f"[s5000_opt] hook warning: {exc}", file=sys.stderr, flush=True)
            return None

    sys.meta_path.insert(0, _S5000OptHook())
