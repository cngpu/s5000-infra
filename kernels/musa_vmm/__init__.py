"""MUSA virtual memory regions and a PyTorch allocator with sleep support."""

import gc
import sys
from contextlib import contextmanager, suppress
from itertools import count
from operator import index as integer_index
from threading import RLock
from typing import NamedTuple

from .jit import load


class _Region(NamedTuple):
    device: int
    size: int
    address: int
    generation: int
    mapped: bool

    @property
    def key(self):
        return self.address, self.generation


def _host_buffer(size, device):
    import torch

    with torch.musa.device(device):
        return torch.empty(size, dtype=torch.uint8, pin_memory=True)


def _enqueue(region, host, to_device):
    import torch

    stream = torch.musa.current_stream(region.device)
    load().copy_async(*region.key, host.data_ptr(), stream.musa_stream, to_device)
    return stream


def _enqueue_zero(region):
    import torch

    stream = torch.musa.current_stream(region.device)
    load().zero_async(*region.key, stream.musa_stream)
    return stream


def _empty_host_cache():
    from torch_musa import _MUSAC

    empty = getattr(_MUSAC, "_host_emptyCache", None)
    if empty is not None:
        empty()


class MusaVMMRegion:
    """Own a raw MUSA address. Keep GPU users idle during sleep, wake, and close."""

    def __init__(self, size: int, device=None):
        import torch
        import torch_musa  # noqa: F401

        size = integer_index(size)
        if size <= 0:
            raise ValueError("MUSA VMM region size must be positive")
        self._region = self._backup = None
        with torch.musa.device(device):
            self._region = _Region(*load().reserve(size, torch.musa.current_device()))

    def data_ptr(self):
        return self._require_open().address

    def _require_open(self):
        if self._region is None:
            raise RuntimeError("MUSA VMM region is closed")
        return self._region

    def copy_from_host(self, tensor):
        region = self._require_open()
        if tensor.device.type != "cpu" or tensor.nbytes != region.size or not tensor.is_contiguous():
            raise ValueError("Expected a contiguous CPU tensor matching the VMM region size")
        _enqueue(region, tensor, True).synchronize()

    def copy_to_host(self):
        region = self._require_open()
        backup = _host_buffer(region.size, region.device)
        _enqueue(region, backup, False).synchronize()
        return backup

    def sleep(self, offload=True):
        import torch

        region = self._require_open()
        if not offload and self._backup is not None:
            self._backup = None
            _empty_host_cache()
        if region.mapped:
            torch.musa.synchronize(region.device)
            if offload and self._backup is None:
                self._backup = self.copy_to_host()
            load().python_unmap_and_release(*region.key)
            self._region = region._replace(mapped=False)

    def wake_up(self):
        region = self._require_open()
        remapped = False
        if not region.mapped:
            load().python_create_and_map(*region.key)
            self._region = region = region._replace(mapped=True)
            remapped = True
        if self._backup is not None:
            _enqueue(region, self._backup, True).synchronize()
            self._backup = None
            _empty_host_cache()
        elif remapped:
            # MUSA muMemCreate can return dirty recycled pages; zero discarded regions.
            _enqueue_zero(region).synchronize()

    def close(self):
        if self._region is not None:
            import torch

            if self._region.mapped:
                torch.musa.synchronize(self._region.device)
            load().destroy(*self._region.key)
            had_backup = self._backup is not None
            self._region = self._backup = None
            if had_backup:
                _empty_host_cache()

    def __del__(self):
        if getattr(self, "_region", None) is not None and sys is not None and not sys.is_finalizing():
            with suppress(Exception):
                self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class CuMemAllocator:
    """Preserve virtual addresses across sleep cycles while tensor users are idle."""

    default_tag = "default"
    _instance = None
    _lock = RLock()
    _pool_ids = count(1)

    def __init__(self):
        import torch_musa
        from torch_musa.core.memory import MUSAPluggableAllocator

        native = load()
        self._musa = torch_musa.core.memory
        self._allocator = MUSAPluggableAllocator(native.__file__, "my_malloc", "my_free")
        self._pools = {}
        self._backups = {}
        self._active_contexts = 0

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @contextmanager
    def use_memory_pool(self, tag=None, *, device=None):
        import torch

        tag = self.default_tag if tag is None else tag
        if not isinstance(tag, str):
            raise TypeError("MUSA VMM pool tag must be a string")
        with torch.musa.device(device):
            index = torch.musa.current_device()
            with self._lock:
                if not self._active_contexts and self._backups:
                    self._release_idle_pools()
                regions = self._prune_backups()
                if any(not region.mapped or region.key in self._backups for _, region in regions):
                    raise RuntimeError("Wake all MUSA VMM pools before allocating")
                if (index, tag) not in self._pools:
                    self._pools[index, tag] = (
                        next(self._pool_ids), self._musa.MemPool(self._allocator.allocator())
                    )
                pool_id, pool = self._pools[index, tag]
                self._active_contexts += 1
            try:
                native = load()
                previous = native.init_module(index, pool_id)
                try:
                    with self._musa.use_mem_pool(pool, index):
                        yield
                finally:
                    native.init_module(index, previous)
            finally:
                with self._lock:
                    self._active_contexts -= 1

    def _regions(self):
        for (_, tag), (pool_id, _) in self._pools.items():
            for allocation in load().snapshot(pool_id):
                yield tag, _Region(*allocation)

    def _prune_backups(self):
        regions = list(self._regions())
        stale = self._backups.keys() - {region.key for _, region in regions}
        for key in stale:
            del self._backups[key]
        if stale:
            _empty_host_cache()
        return regions

    def _release_idle_pools(self):
        # The caching allocator can retain empty segments as long as a MemPool is held.
        for key in tuple(self._pools):
            if all(segment["active_size"] == 0 for segment in self._pools[key][1].snapshot()):
                del self._pools[key]

    def get_current_usage(self):
        with self._lock:
            return sum(region.size for _, region in self._regions())

    def _require_idle(self):
        if self._active_contexts:
            raise RuntimeError("Exit all MUSA VMM allocation scopes before changing sleep state")

    def sleep(self, offload_tags=None):
        """Back up the specified tags and discard the contents of the others."""
        import torch

        if offload_tags is None:
            offload_tags = (self.default_tag,)
        elif isinstance(offload_tags, str):
            offload_tags = (offload_tags,)
        with self._lock:
            self._require_idle()
            gc.collect()
            torch.musa.empty_cache()
            self._release_idle_pools()
            regions = self._prune_backups()
            if any(region.mapped for _, region in regions):
                load().synchronize_active_devices()
            try:
                for tag, region in regions:
                    if tag not in offload_tags:
                        self._backups.pop(region.key, None)
                    if not region.mapped:
                        continue
                    if tag in offload_tags and region.key not in self._backups:
                        self._backups[region.key] = _host_buffer(region.size, region.device)
                        try:
                            _enqueue(region, self._backups[region.key], False).synchronize()
                        except BaseException:
                            del self._backups[region.key]
                            raise
                    load().python_unmap_and_release(*region.key)
            finally:
                gc.collect()
                torch.musa.empty_cache()
                _empty_host_cache()

    def wake_up(self, tags=None):
        if isinstance(tags, str):
            tags = (tags,)
        with self._lock:
            self._require_idle()
            self._release_idle_pools()
            regions = self._prune_backups()
            streams = {}
            restored = []
            try:
                for tag, region in regions:
                    if tags is not None and tag not in tags:
                        continue
                    remapped = False
                    if not region.mapped:
                        load().python_create_and_map(*region.key)
                        remapped = True
                    if region.key in self._backups:
                        streams[region.device] = _enqueue(region, self._backups[region.key], True)
                        restored.append(region.key)
                    elif remapped:
                        # MUSA muMemCreate can return dirty recycled pages; zero discarded regions
                        # (e.g. KV cache) so attention/graph replay never observes residual garbage.
                        streams[region.device] = _enqueue_zero(region)
            finally:
                for stream in streams.values():
                    stream.synchronize()
            for key in restored:
                del self._backups[key]
            if restored:
                _empty_host_cache()
