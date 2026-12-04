from __future__ import annotations

import functools
import hashlib
import os
import tempfile
from pathlib import Path

_SOURCE = Path(__file__).resolve().parent / "csrc" / "hicache_musa.mu"


def _resolve_build_dir(key: str) -> Path:
    variant = Path("sglang_hicache") / key
    root = os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
    if root:
        build_dir = Path(root) / variant
        build_dir.mkdir(parents=True, exist_ok=True)
        return build_dir
    try:
        build_dir = Path.home() / ".cache" / "s5000_opt" / variant
        build_dir.mkdir(parents=True, exist_ok=True)
        if os.access(build_dir, os.W_OK | os.X_OK):
            return build_dir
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
            build_dir = user_tmp / variant
            build_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            if os.access(build_dir, os.W_OK | os.X_OK):
                return build_dir
    except OSError:
        pass
    build_dir = Path(tempfile.mkdtemp(prefix=f"s5000_opt_cache_{uid}_")) / variant
    build_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return build_dir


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
        include_path = Path(include)
        headers = sorted(
            {
                *include_path.rglob("*.h*"),
                *include_path.rglob("*.cuh"),
            }
        )
        for header in headers:
            if header.is_file():
                digest.update(str(header.relative_to(include_path)).encode() + b"\0")
                digest.update(header.read_bytes())
    key = digest.hexdigest()[:24]
    build_dir = _resolve_build_dir(key)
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
