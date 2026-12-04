"""Opt-in MTT S5000 hooks for SGLang's MUSA backend."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import logging
import math
import os
import sys
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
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
_GRAPH_BUDGET_LOCK = Lock()
_RESERVED_BY_RUNNER: dict[tuple[int, int], dict[str, int]] = {}
_HICACHE = "sglang.jit_kernel.hicache"
_HOST_POOL = "sglang.srt.mem_cache.memory_pool_host"
_DECODE = "sglang.srt.model_executor.cuda_graph_runner"
_MODEL = "sglang.srt.model_executor.model_runner"
_PIECEWISE = "sglang.srt.model_executor.piecewise_cuda_graph_runner"
_SPEC_RUNNERS = (
    "sglang.srt.speculative.eagle_draft_cuda_graph_runner",
    "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner",
    "sglang.srt.speculative.frozen_kv_mtp_cuda_graph_runner",
    "sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner",
)


def get_call_counts() -> dict[str, int]:
    return dict(_COUNTS)


def reset_call_counts() -> None:
    _COUNTS.clear()


def reset_graph_budget() -> None:
    with _GRAPH_BUDGET_LOCK:
        _RESERVED_BY_RUNNER.clear()


def _mp31(device=None) -> bool:
    try:
        import torch

        musa = getattr(torch, "musa", None)
        return musa is not None and musa.get_device_capability(device) == (3, 1)
    except Exception:  # noqa: BLE001
        return False


def _resolve_cache_root() -> Path:
    cache = os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
    if cache:
        root = Path(cache).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        return root
    try:
        root = Path.home() / ".cache" / "s5000_opt"
        root.mkdir(parents=True, exist_ok=True)
        if os.access(root, os.W_OK | os.X_OK):
            return root
    except (OSError, RuntimeError):
        pass
    uid = os.getuid()
    user_tmp = Path(tempfile.gettempdir()) / f"s5000_opt_cache-{uid}"
    try:
        user_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = user_tmp.lstat()
        if st.st_uid == uid:
            if st.st_mode & 0o077:
                os.chmod(user_tmp, 0o700)
            if os.access(user_tmp, os.W_OK | os.X_OK):
                return user_tmp
    except OSError:
        pass
    return Path(tempfile.mkdtemp(prefix=f"s5000_opt_cache_{uid}_"))


@contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _unpack_mooncake_wheel(wheel: Path) -> Path:
    cache_root = _resolve_cache_root()
    key = hashlib.sha256(wheel.read_bytes()).hexdigest()[:24]
    target = cache_root / "mooncake" / key
    target.mkdir(parents=True, exist_ok=True)
    with _file_lock(target / "wheel.lock"):
        ready = target / ".installed"
        if not ready.exists():
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(target)
            ready.touch()
    return target


def _prepend_mooncake_path():
    if "mooncake.engine" in sys.modules:
        _LOG.warning(
            "mooncake.engine was already imported before s5000_opt.sglang_patch; "
            "skipping Mooncake path override (%s)",
            getattr(sys.modules["mooncake.engine"], "__file__", "<unknown>"),
        )
        return
    explicit = os.environ.get("S5000_MOONCAKE_PATH")
    vendor = Path(__file__).resolve().parents[1] / "third_party/Mooncake"
    if explicit:
        explicit_path = Path(explicit).expanduser()
        roots = [explicit_path]
        if explicit_path.is_dir():
            for dist in (explicit_path / "dist", explicit_path):
                if dist.is_dir():
                    roots.extend(
                        sorted(
                            dist.glob("mooncake_transfer_engine-*.whl"), reverse=True
                        )
                    )
    else:
        roots = [vendor / "mooncake_install", vendor / "mooncake-wheel", vendor]
        for dist in (vendor / "dist", vendor / "mooncake_install/dist"):
            if dist.is_dir():
                roots.extend(
                    sorted(dist.glob("mooncake_transfer_engine-*.whl"), reverse=True)
                )
    for root in roots:
        try:
            root = root.resolve()
        except OSError:
            continue
        if root.suffix == ".whl" and root.is_file():
            try:
                root = _unpack_mooncake_wheel(root).resolve()
            except Exception:  # noqa: BLE001
                _LOG.warning("Mooncake wheel %s could not be unpacked", root, exc_info=True)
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
    if explicit:
        _LOG.warning(
            "S5000_MOONCAKE_PATH=%r does not contain a built mooncake/engine*.so "
            "extension or wheel; Mooncake override not applied",
            explicit,
        )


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
            from kernels.sglang_hicache import load_hicache_module

            try:
                return _HiCacheModule(load_hicache_module(**config))
            except Exception:  # noqa: BLE001
                _LOG.error(
                    "S5000 HiCache MUSA JIT failed for config=%s; refusing to fall "
                    "back to CUDA PTX kernel",
                    config,
                    exc_info=True,
                )
                raise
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
        hicache_mod = sys.modules.get(_HICACHE)
        if hicache_mod is not None:
            module.can_use_hicache_jit_kernel = hicache_mod.can_use_hicache_jit_kernel


def _fit_sizes(sizes, graphs_per_size, reserved=0):
    available = max(0, MUSA_SAFE_GRAPH_CAP - reserved)
    if len(sizes) * graphs_per_size <= available:
        return list(sizes)
    _COUNTS["graph_budget"] += 1
    slots = available // max(1, graphs_per_size)
    if slots == 1:
        return list(sizes[-1:])
    return _subsample_ladder(sizes, slots) if slots else []


def _resolve_gpu_key(runner) -> int:
    gpu_id = getattr(runner, "gpu_id", 0)
    return 0 if gpu_id is None else int(gpu_id)


def _resolve_effective_layers(runner) -> int:
    model_config = getattr(runner, "model_config", None)
    server_args = getattr(runner, "server_args", None)

    hidden_layers = 0
    attn_layers = 0
    if model_config is not None:
        for candidate in (
            model_config,
            getattr(model_config, "hf_text_config", None),
            getattr(getattr(model_config, "hf_config", None), "text_config", None),
            getattr(model_config, "hf_config", None),
        ):
            if candidate is None:
                continue
            if not hidden_layers:
                val = getattr(candidate, "num_hidden_layers", None)
                if isinstance(val, int) and val > 0:
                    hidden_layers = val
            if not attn_layers:
                val = getattr(candidate, "num_attention_layers", None)
                if isinstance(val, int) and val > 0:
                    attn_layers = val

    layers = max(hidden_layers, attn_layers)
    if layers <= 0:
        raise ValueError("Unable to resolve positive num_hidden_layers from model_config")

    start_layer = getattr(runner, "start_layer", None)
    end_layer = getattr(runner, "end_layer", None)
    pp_size = getattr(runner, "pp_size", None)
    if pp_size is None and server_args is not None:
        pp_size = getattr(server_args, "pp_size", 1)
    pp_size = int(pp_size or 1)

    if pp_size > 1:
        if (
            isinstance(start_layer, int)
            and isinstance(end_layer, int)
            and end_layer >= start_layer
        ):
            local_hidden = end_layer - start_layer + 1
            if hidden_layers > 0 and attn_layers > hidden_layers:
                ratio = math.ceil(attn_layers / hidden_layers)
                return max(1, local_hidden * ratio)
            return max(1, local_hidden)
        return max(1, math.ceil(layers / pp_size))

    return layers


def _reserved_graphs_for_gpu_locked(
    gpu_key: int, *, exclude_runner_id: int | None = None
) -> int:
    total = 0
    for (dev_key, runner_id), entry in _RESERVED_BY_RUNNER.items():
        if dev_key != gpu_key:
            continue
        if exclude_runner_id is not None and runner_id == exclude_runner_id:
            continue
        total += entry.get("decode", 0) + entry.get("piecewise", 0)
    return total


def _patch_decode(module):
    original = module.get_batch_sizes_to_capture

    @wraps(original)
    def capture_sizes(model_runner, *args, **kwargs):
        sizes, compile_sizes = original(model_runner, *args, **kwargs)
        try:
            if not sizes or model_runner.device not in ("cuda", "musa") or not _mp31(
                getattr(model_runner, "gpu_id", None)
            ):
                return sizes, compile_sizes

            server_args = model_runner.server_args
            replicas = 2 if module.should_record_nolora_graph() else 1
            if getattr(server_args, "enable_pdmux", False):
                replicas *= max(1, len(module.get_stream_groups() or ()))
            if getattr(model_runner, "is_draft_worker", False):
                spec_steps = int(getattr(server_args, "speculative_num_steps", 1) or 1)
                if spec_steps > 1:
                    replicas *= spec_steps

            gpu_key = _resolve_gpu_key(model_runner)
            runner_id = id(model_runner)
            live_graphs = len(
                getattr(getattr(model_runner, "graph_runner", None), "graphs", ())
            )
            with _GRAPH_BUDGET_LOCK:
                other_reserved = _reserved_graphs_for_gpu_locked(
                    gpu_key, exclude_runner_id=runner_id
                )
                own_prev = _RESERVED_BY_RUNNER.get((gpu_key, runner_id), {})
                own_reserved = max(
                    own_prev.get("decode", 0), live_graphs
                ) + own_prev.get("piecewise", 0)
                reserved = other_reserved + own_reserved
                selected = _fit_sizes(sizes, replicas, reserved=reserved)
                if not selected:
                    _LOG.warning(
                        "S5000 decode graph budget exhausted (gpu=%d, reserved=%d, "
                        "replicas=%d, cap=%d); clamping to smallest capture size [%s]",
                        gpu_key,
                        reserved,
                        replicas,
                        MUSA_SAFE_GRAPH_CAP,
                        sizes[0],
                    )
                    selected = [sizes[0]]
                elif len(selected) < len(sizes):
                    _LOG.warning(
                        "S5000 decode graph budget clamped capture sizes from %d to %d "
                        "(gpu=%d, replicas=%d, reserved=%d, cap=%d)",
                        len(sizes),
                        len(selected),
                        gpu_key,
                        replicas,
                        reserved,
                        MUSA_SAFE_GRAPH_CAP,
                    )
                entry = _RESERVED_BY_RUNNER.setdefault((gpu_key, runner_id), {})
                entry["decode"] = max(entry.get("decode", 0), live_graphs) + (
                    len(selected) * replicas
                )

            selected_set = set(selected)
            return selected, [size for size in compile_sizes if size in selected_set]
        except Exception:  # noqa: BLE001
            _LOG.warning("S5000 decode graph budgeting failed", exc_info=True)
            return sizes, compile_sizes

    module.get_batch_sizes_to_capture = capture_sizes
    for mod_name in _SPEC_RUNNERS:
        spec_mod = sys.modules.get(mod_name)
        if spec_mod is not None and hasattr(spec_mod, "get_batch_sizes_to_capture"):
            spec_mod.get_batch_sizes_to_capture = capture_sizes


def _patch_piecewise(module):
    original = module.ModelRunner.init_piecewise_cuda_graphs

    @wraps(original)
    def init(runner):
        args = runner.server_args
        sizes = getattr(args, "piecewise_cuda_graph_tokens", None)
        if not sizes or getattr(args, "disable_piecewise_cuda_graph", False):
            return original(runner)
        try:
            on_mp31 = runner.device in ("cuda", "musa") and _mp31(
                getattr(runner, "gpu_id", None)
            )
        except Exception:  # noqa: BLE001
            on_mp31 = False
        if not on_mp31:
            return original(runner)
        try:
            layers = _resolve_effective_layers(runner)
            graphs_per_size = estimate_musa_graphs("FULL_AND_PIECEWISE", layers, 1)
            gpu_key = _resolve_gpu_key(runner)
            runner_id = id(runner)
            graph_runner = getattr(runner, "graph_runner", None)
            has_live_decode = graph_runner is not None
            decode_graphs = len(getattr(graph_runner, "graphs", ()))
            with _GRAPH_BUDGET_LOCK:
                other_reserved = _reserved_graphs_for_gpu_locked(
                    gpu_key, exclude_runner_id=runner_id
                )
                own_entry = _RESERVED_BY_RUNNER.get((gpu_key, runner_id), {})
                own_decode = (
                    decode_graphs
                    if has_live_decode
                    else own_entry.get("decode", 0)
                )
                reserved = other_reserved + own_decode

            pw = importlib.import_module(_PIECEWISE)
            backend = pw.get_moe_a2a_backend()
            if backend.is_deepep() or backend.is_mooncake():
                graphs_per_size += layers
            if pw.require_gathered_buffer(args):
                tp = int(pw.get_attention_tp_size() or 1)
                cp = int(pw.get_attention_cp_size() or 1)
                multiple = tp if tp % cp == 0 else tp * cp
                sizes = [size for size in sizes if size % multiple == 0]

            unique_sizes = sorted(set(sizes))
            selected = _fit_sizes(
                unique_sizes, max(1, graphs_per_size), reserved=reserved
            )
            if len(selected) < len(unique_sizes):
                _LOG.warning(
                    "S5000 piecewise graph budget clamped token sizes from %d to %d "
                    "(gpu=%d, layers=%d, graphs_per_size=%d, reserved=%d, cap=%d)",
                    len(unique_sizes),
                    len(selected),
                    gpu_key,
                    layers,
                    graphs_per_size,
                    reserved,
                    MUSA_SAFE_GRAPH_CAP,
                )
            with _GRAPH_BUDGET_LOCK:
                entry = _RESERVED_BY_RUNNER.setdefault((gpu_key, runner_id), {})
                entry["decode"] = own_decode
                entry["piecewise"] = len(selected) * max(1, graphs_per_size)
        except Exception:  # noqa: BLE001
            _LOG.warning("S5000 piecewise graph budgeting failed", exc_info=True)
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
            _LOG.warning("S5000 hook failed for %s", module.__name__, exc_info=True)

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
                _LOG.warning("Mooncake path lookup failed", exc_info=True)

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
