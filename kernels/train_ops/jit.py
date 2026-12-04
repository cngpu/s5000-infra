"""Build the mp_31 training operators on first use."""

import functools
import hashlib
import os
import subprocess
from pathlib import Path


@functools.cache
def load():
    import tvm_ffi
    from tvm_ffi.utils import FileLock

    from kernels.moe_fusion.jit import _compiler_version, _mcc, _ninja_content, _write_if_different

    name = "s5000_train_ops"
    source_dir = Path(__file__).parent / "csrc"
    sources = sorted(source_dir.glob("*.mu"))
    common = source_dir.parents[1] / "moe_fusion" / "csrc"
    flags = ("-ffp-contract=off",)
    root = Path(os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
                or Path.home() / ".cache" / "s5000_opt")
    compiler = _mcc()
    fingerprint = hashlib.sha256()
    fingerprint.update(_compiler_version(compiler).encode())
    fingerprint.update(_ninja_content(name, root, compiler, sources, flags, False).encode())
    for path in (*sources, common / "common.h"):
        fingerprint.update(path.read_bytes())
    build = root / "train_ops" / fingerprint.hexdigest()[:24]
    build.mkdir(parents=True, exist_ok=True)
    with FileLock(str(build / "build.lock")):
        _write_if_different(
            build / "build.ninja", _ninja_content(name, build, compiler, sources, flags, False)
        )
        subprocess.run(["ninja", "-C", str(build)], check=True)
    return tvm_ffi.load_module(str(build / f"{name}.so"))
