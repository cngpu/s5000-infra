from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

_SOURCE = Path(__file__).resolve().parent / "csrc" / "hicache_musa.mu"


@functools.lru_cache(maxsize=64)
def load_hicache_module(
    *, element_size: int, unroll: int, block_quota: int, use_ldg: bool = False
):
    if (
        element_size <= 0
        or element_size % 128
        or unroll not in (1, 2, 4)
        or block_quota <= 0
    ):
        raise ValueError("Invalid HiCache kernel configuration")

    import tvm_ffi
    from sglang.jit_kernel.utils import DEFAULT_INCLUDE, load_jit, make_cpp_args
    from tvm_ffi.cpp.extension import _find_musa_home
    from tvm_ffi.utils import FileLock

    from kernels.moe_fusion.jit import _compiler_version

    args = make_cpp_args(element_size, unroll, block_quota, 1024)
    compiler = str(Path(_find_musa_home()) / "bin" / "mcc")
    config = (
        tuple(args),
        use_ldg,
        compiler,
        _compiler_version(compiler),
        tvm_ffi.__version__,
        os.environ.get("TVM_FFI_MUSA_ARCH_LIST"),
        os.environ.get("TORCH_MUSA_ARCH_LIST"),
    )
    digest = hashlib.sha256(repr(config).encode())
    digest.update(_SOURCE.read_bytes())
    for include in DEFAULT_INCLUDE:
        for header in sorted(Path(include).rglob("*.h*")):
            digest.update(header.read_bytes())
    key = digest.hexdigest()[:24]
    root = os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
    build_dir = (
        (Path(root) if root else Path.home() / ".cache/s5000_opt")
        / "sglang_hicache"
        / key
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(build_dir / "build.lock")):
        return load_jit(
            "s5000_hicache",
            key,
            cuda_files=[str(_SOURCE)],
            cuda_wrappers=[
                (f"launch_{name}", f"&HiCacheKernel<{args}>::run_{name}")
                for name in ("one", "all", "one_mla", "all_mla")
            ],
            extra_cuda_cflags=["-DS5000_HICACHE_LDG"] if use_ldg else [],
            build_directory=str(build_dir),
        )
