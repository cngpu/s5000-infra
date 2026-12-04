"""Bind vLLM's sleep allocator to the native torch_musa MemPool implementation."""

from . import CuMemAllocator


def install_vllm_musa_sleep_mode() -> bool:
    try:
        import torch_musa  # noqa: F401
        from vllm.device_allocator import cumem
        from vllm.platforms import current_platform
    except ModuleNotFoundError as exc:
        if exc.name in {"torch_musa", "vllm"}:
            return False
        raise

    if current_platform.device_type != "musa" and "musa" not in type(current_platform).__module__:
        return False
    if cumem.CuMemAllocator is not CuMemAllocator:
        # Worker code can import the class before runtime patches are applied.
        cumem.CuMemAllocator.get_instance = staticmethod(CuMemAllocator.get_instance)
        cumem.CuMemAllocator = CuMemAllocator
    cumem.cumem_available = True
    return True
