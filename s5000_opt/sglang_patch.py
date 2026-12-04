"""Opt-in MTT S5000 hooks for SGLang's MUSA backend."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import logging
import os
import sys
from collections import Counter
from functools import wraps
from pathlib import Path
from threading import Lock

from s5000_opt.bootstrap import _PostLoadPatchLoader
from s5000_opt.graph_budget import (
    MUSA_SAFE_GRAPH_CAP,
    _subsample_ladder,
    estimate_musa_graphs,
)

_LOG = logging.getLogger(__name__)
_COUNTS = Counter()
_FINDER = None
_INSTALL_LOCK = Lock()
_HICACHE = "sglang.jit_kernel.hicache"
_HOST_POOL = "sglang.srt.mem_cache.memory_pool_host"
_DECODE = "sglang.srt.model_executor.cuda_graph_runner"
_MODEL = "sglang.srt.model_executor.model_runner"


def get_call_counts() -> dict[str, int]:
    return dict(_COUNTS)


def reset_call_counts() -> None:
    _COUNTS.clear()


def _mp31(device=None) -> bool:
    try:
        import torch

        musa = getattr(torch, "musa", None)
        return musa is not None and musa.get_device_capability(device) == (3, 1)
    except Exception:  # noqa: BLE001
        return False


def _unpack_mooncake_wheel(wheel):
    import hashlib
    import zipfile

    from tvm_ffi.utils import FileLock

    cache = os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
    cache_root = Path(cache) if cache else Path.home() / ".cache/s5000_opt"
    key = hashlib.sha256(wheel.read_bytes()).hexdigest()[:24]
    target = cache_root / "mooncake" / key
    target.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target / "wheel.lock")):
        ready = target / ".installed"
        if not ready.exists():
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(target)
            ready.touch()
    return target


def _prepend_mooncake_path():
    if "mooncake.engine" in sys.modules:
        return
    explicit = os.environ.get("S5000_MOONCAKE_PATH")
    vendor = Path(__file__).resolve().parents[1] / "third_party/Mooncake"
    if explicit:
        roots = [Path(explicit).expanduser()]
    else:
        roots = [vendor / "mooncake_install", vendor / "mooncake-wheel", vendor]
        for dist in (vendor / "dist", vendor / "mooncake_install/dist"):
            roots.extend(
                sorted(dist.glob("mooncake_transfer_engine-*.whl"), reverse=True)
            )
    for root in roots:
        root = root.resolve()
        if root.suffix == ".whl" and root.is_file():
            try:
                root = _unpack_mooncake_wheel(root).resolve()
            except Exception:  # noqa: BLE001
                _LOG.debug("Mooncake wheel could not be unpacked", exc_info=True)
                continue
        if root.name == "mooncake" and any(root.glob("engine*.so")):
            root = root.parent
        package = root / "mooncake"
        if any(package.glob("engine*.so")):
            path = str(root)
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
            loaded = sys.modules.get("mooncake")
            if loaded is not None and hasattr(loaded, "__path__"):
                loaded.__path__ = [
                    str(package),
                    *[p for p in loaded.__path__ if p != str(package)],
                ]
            _COUNTS["mooncake_path"] += 1
            return


class _HiCacheModule:
    def __init__(self, module):
        for name in ("launch_one", "launch_all", "launch_one_mla", "launch_all_mla"):
            setattr(self, name, self._count(name, getattr(module, name)))

    @staticmethod
    def _count(name, launch):
        @wraps(launch)
        def counted(*args):
            result = launch(*args)
            key = "hicache_" + name
            _COUNTS[key] += 1
            if _COUNTS[key] == 1 and os.environ.get("S5000_OPT_VERBOSE") == "1":
                _LOG.info("S5000 HiCache %s executed", name)
            return result

        return counted


def _patch_hicache(module):
    original = module._jit_hicache_module

    @module.cache_once
    def load(*, element_size, unroll, block_quota):
        config = {
            "element_size": element_size,
            "unroll": unroll,
            "block_quota": block_quota,
        }
        if _mp31():
            try:
                from kernels.sglang_hicache import load_hicache_module

                return _HiCacheModule(load_hicache_module(**config))
            except Exception:  # noqa: BLE001
                _LOG.debug("S5000 HiCache JIT failed", exc_info=True)
        return original(**config)

    @wraps(module.can_use_hicache_jit_kernel)
    def can_use(*, element_size, unroll=None, block_quota=None):
        if element_size <= 0:
            return False
        return can_use_original(
            element_size=element_size, unroll=unroll, block_quota=block_quota
        )

    can_use_original = module.can_use_hicache_jit_kernel
    module._jit_hicache_module = load
    module.can_use_hicache_jit_kernel = can_use


def _patch_host_pool(module):
    # This branch uses the platform flag only for the two HiCache JIT gates.
    if hasattr(module, "_is_cuda") and _mp31():
        module._is_cuda = True
        module.can_use_hicache_jit_kernel = sys.modules[
            _HICACHE
        ].can_use_hicache_jit_kernel


def _fit_sizes(sizes, graphs_per_size, reserved=0):
    available = max(0, MUSA_SAFE_GRAPH_CAP - reserved)
    if len(sizes) * graphs_per_size <= available:
        return sizes
    _COUNTS["graph_budget"] += 1
    slots = available // graphs_per_size
    if slots == 1:
        return sizes[-1:]
    return _subsample_ladder(sizes, slots) if slots else []


def _patch_decode(module):
    original = module.get_batch_sizes_to_capture

    @wraps(original)
    def capture_sizes(model_runner, *args, **kwargs):
        sizes, compile_sizes = original(model_runner, *args, **kwargs)
        try:
            if model_runner.device not in ("cuda", "musa") or not _mp31(
                model_runner.gpu_id
            ):
                return sizes, compile_sizes
            replicas = 2 if module.should_record_nolora_graph() else 1
            if model_runner.server_args.enable_pdmux:
                replicas *= max(1, len(module.get_stream_groups() or ()))
            selected = _fit_sizes(sizes, replicas) or sizes
            return selected, [size for size in compile_sizes if size in selected]
        except Exception:  # noqa: BLE001
            _LOG.debug("S5000 decode graph budgeting failed", exc_info=True)
            return sizes, compile_sizes

    module.get_batch_sizes_to_capture = capture_sizes


def _patch_piecewise(module):
    original = module.ModelRunner.init_piecewise_cuda_graphs

    @wraps(original)
    def init(runner):
        args = runner.server_args
        sizes = getattr(args, "piecewise_cuda_graph_tokens", None)
        if not sizes or getattr(args, "disable_piecewise_cuda_graph", False):
            return original(runner)
        try:
            on_mp31 = runner.device in ("cuda", "musa") and _mp31(runner.gpu_id)
        except Exception:  # noqa: BLE001
            on_mp31 = False
        if not on_mp31:
            return original(runner)
        try:
            layers = runner.model_config.num_hidden_layers
            graphs_per_size = estimate_musa_graphs("FULL_AND_PIECEWISE", layers, 1)
            decode_graphs = len(getattr(runner.graph_runner, "graphs", ()))
            if not args.enable_breakable_cuda_graph:
                pw = sys.modules[
                    "sglang.srt.model_executor.piecewise_cuda_graph_runner"
                ]
                backend = pw.get_moe_a2a_backend()
                if backend.is_deepep() or backend.is_mooncake():
                    graphs_per_size += layers
                if pw.require_gathered_buffer(args):
                    tp = pw.get_attention_tp_size()
                    cp = pw.get_attention_cp_size()
                    multiple = tp if tp % cp == 0 else tp * cp
                    sizes = [size for size in sizes if size % multiple == 0]
            selected = _fit_sizes(
                sorted(set(sizes)), max(1, graphs_per_size), decode_graphs
            )
        except Exception:  # noqa: BLE001
            _LOG.debug("S5000 piecewise graph budgeting failed", exc_info=True)
            selected = args.piecewise_cuda_graph_tokens

        original_sizes = args.piecewise_cuda_graph_tokens
        if selected == original_sizes:
            return original(runner)
        args.piecewise_cuda_graph_tokens = selected
        try:
            return original(runner)
        finally:
            args.piecewise_cuda_graph_tokens = original_sizes

    module.ModelRunner.init_piecewise_cuda_graphs = init


class _SGLangFinder(importlib.abc.MetaPathFinder):
    def __init__(self, hooks):
        self.hooks = hooks
        self.installed = set()

    def apply(self, module):
        if module.__name__ not in self.installed:
            self.hooks[module.__name__](module)
            self.installed.add(module.__name__)

    def apply_safely(self, module):
        try:
            self.apply(module)
        except Exception:  # noqa: BLE001
            _LOG.debug("S5000 hook failed for %s", module.__name__, exc_info=True)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.hooks or fullname in self.installed:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _PostLoadPatchLoader(spec.loader, self.apply_safely)
        return spec


def install(verbose: bool = False) -> bool:
    """Install hooks before SGLang builds its runners or HiCache host pools."""
    global _FINDER
    if os.environ.get("S5000_OPT_ENABLE") != "1":
        return False
    with _INSTALL_LOCK:
        if _FINDER is not None:
            return True

        if os.environ.get("S5000_OPT_SGLANG_MOONCAKE") != "0":
            try:
                _prepend_mooncake_path()
            except OSError:
                _LOG.debug("Mooncake path lookup failed", exc_info=True)

        hooks = {}
        if os.environ.get("S5000_OPT_SGLANG_HICACHE") != "0":
            hooks.update({_HICACHE: _patch_hicache, _HOST_POOL: _patch_host_pool})
        if os.environ.get("S5000_OPT_SGLANG_GRAPH_BUDGET") != "0":
            hooks.update({_DECODE: _patch_decode, _MODEL: _patch_piecewise})

        _FINDER = _SGLangFinder(hooks)
        sys.meta_path.insert(0, _FINDER)
        for name in hooks:
            if name in sys.modules:
                _FINDER.apply_safely(sys.modules[name])
        if verbose:
            _LOG.info("Installed S5000 SGLang hooks")
        return True
