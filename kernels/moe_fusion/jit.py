from __future__ import annotations

import functools
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import tvm_ffi
import tvm_ffi.cpp.extension as tvm_ffi_ext
from tvm_ffi.libinfo import find_dlpack_include_path, find_include_path, find_libtvm_ffi
from tvm_ffi.utils import FileLock

_PKG_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _PKG_DIR / "csrc"
_ARCH = "mp_31"


@functools.cache
def _musa_home() -> Path:
    return Path(tvm_ffi_ext._find_musa_home())


def _mcc() -> str:
    compiler = os.environ.get("S5000_MCC", str(_musa_home() / "bin" / "mcc"))
    return os.path.abspath(shutil.which(compiler) or compiler)


@functools.cache
def _compiler_version(compiler: str) -> str:
    return subprocess.check_output([compiler, "--version"], text=True)


def _build_dir(
    name: str,
    sources: Sequence[Path],
    compiler: str,
    extra_musa_cflags: Sequence[str],
    fast_math: bool,
) -> Path:
    config = [compiler, _compiler_version(compiler), _ARCH, fast_math, extra_musa_cflags]
    fingerprint = hashlib.sha256(json.dumps(config).encode()).hexdigest()[:24]
    source_key = hashlib.sha256()
    for path in (*sources, *sorted(_CSRC_DIR.glob("*.h"))):
        source_key.update(str(path).encode() + b"\0")
        source_key.update(hashlib.sha256(path.read_bytes()).digest())
    variant = Path("moe_fusion") / fingerprint / source_key.hexdigest()[:24] / name
    root = os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
    if root is not None:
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
    import tempfile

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
            return build_dir
    except OSError:
        pass
    build_dir = Path(tempfile.mkdtemp(prefix=f"s5000_opt_cache_{uid}_")) / variant
    build_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return build_dir


def _escape(path: Path) -> str:
    return path.resolve().as_posix().replace("$", "$$").replace(" ", "$ ").replace(":", "$:")


def _write_if_different(path: Path, content: str) -> None:
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _ninja_content(
    name: str,
    build_dir: Path,
    compiler: str,
    sources: Sequence[Path],
    extra_musa_cflags: Sequence[str],
    fast_math: bool = True,
) -> str:
    musa_inc = _musa_home() / "include"
    musa_lib = _musa_home() / "lib"
    include_flags = [
        f"-I{find_include_path()}",
        f"-I{find_dlpack_include_path()}",
        f"-I{musa_inc}",
        f"-I{_CSRC_DIR}",
    ]
    fast_math_flags = (
        ["-ffast-math", "-fmusa-flush-denormals-to-zero", "-fno-signed-zeros"]
        if fast_math
        else []
    )
    musa_cflags = [
        "-std=c++17",
        "-fPIC",
        "-O3",
        *fast_math_flags,
        f"--offload-arch={_ARCH}",
        f"-D__MUSA_ARCH_LIST__={_ARCH.removeprefix('mp_')}0",
        "-Wno-error=address-of-temporary",
        "-mllvm", "-mtgpu-opt-level=1",
        "-mllvm", "-mtgpu-load-store-opt=1",
        "-mllvm", "-mtgpu-fold-global-ldst=1",
        "-mllvm", "-mtgpu-load-cluster-mutation=1",
        "-mllvm", "-mtgpu-store-cluster-mutation=1",
        "-mllvm", "-mtgpu-memory-sched-mutation=1",
        "-mllvm", "-mtgpu-alloc-shared-memory-from-zero=1",
        *extra_musa_cflags,
        *include_flags,
    ]
    libtvm = Path(find_libtvm_ffi())
    ldflags = [
        "-shared",
        f"-L{libtvm.parent}",
        "-ltvm_ffi",
        f"-L{musa_lib}",
        "-lmusa",
        "-lmusart",
    ]
    cxx_bin = os.environ.get("CXX", "c++")
    mcflags_str = shlex.join(musa_cflags).replace("$", "$$")
    ldflags_str = shlex.join(ldflags).replace("$", "$$")
    compiler = shlex.quote(compiler).replace("$", "$$")
    lines = [
        "ninja_required_version = 1.3",
        f"cxx = {cxx_bin}",
        f"mcc = {compiler}",
        f"musa_cflags = {mcflags_str}",
        f"ldflags = {ldflags_str}",
        "",
        "rule compile_musa",
        "  depfile = $out.d",
        "  deps = gcc",
        "  command = $mcc -MD -MF $out.d $musa_cflags -c $in -o $out",
        "",
        "rule link",
        "  command = $cxx $in $ldflags -o $out",
        "",
    ]
    objects: list[str] = []
    for source in sources:
        obj = build_dir / f"{source.stem}.musa.o"
        objects.append(_escape(obj))
        lines.append(f"build {objects[-1]}: compile_musa {_escape(source)}")
    output_so = _escape(build_dir / f"{name}.so")
    objs_str = " ".join(objects)
    lines += [
        "",
        f"build {output_so}: link {objs_str}",
        f"default {output_so}",
        "",
    ]
    return "\n".join(lines)


@functools.lru_cache(maxsize=16)
def load_moe_fusion_module(
    name: str,
    sources: tuple[str, ...],
    extra_musa_cflags: tuple[str, ...] = (),
    fast_math: bool = True,
):
    src_paths = [(_CSRC_DIR / s).resolve() for s in sources]
    compiler = _mcc()
    build_dir = _build_dir(name, src_paths, compiler, extra_musa_cflags, fast_math)
    lock_path = build_dir / "build.lock"
    with FileLock(str(lock_path)):
        ninja_file = build_dir / "build.ninja"
        _write_if_different(
            ninja_file,
            _ninja_content(name, build_dir, compiler, src_paths, extra_musa_cflags, fast_math),
        )
        subprocess.run(
            ["ninja", "-C", str(build_dir)],
            check=True,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        return tvm_ffi.load_module(str(build_dir / f"{name}.so"))
