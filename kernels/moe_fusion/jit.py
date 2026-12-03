from __future__ import annotations

import functools
import os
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
_BUILD_ROOT = _PKG_DIR / ".build_cache"


@functools.cache
def _musa_home() -> Path:
    return Path(tvm_ffi_ext._find_musa_home())


def _mcc() -> str:
    return os.environ.get("S5000_MCC", str(_musa_home() / "bin" / "mcc"))


def _escape(path: Path) -> str:
    return path.resolve().as_posix().replace(":", "$:")


def _write_if_different(path: Path, content: str) -> None:
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _ninja_content(
    name: str,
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
        "--offload-arch=mp_31",
        "-D__MUSA_ARCH_LIST__=310",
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
    build_dir = _BUILD_ROOT / name
    cxx_bin = os.environ.get("CXX", "c++")
    mcflags_str = " ".join(musa_cflags)
    ldflags_str = " ".join(ldflags)
    lines = [
        "ninja_required_version = 1.3",
        f"cxx = {cxx_bin}",
        f"mcc = {_mcc()}",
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
    build_dir = _BUILD_ROOT / name
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / "build.lock"
    with FileLock(str(lock_path)):
        ninja_file = build_dir / "build.ninja"
        _write_if_different(ninja_file, _ninja_content(name, src_paths, extra_musa_cflags, fast_math=fast_math))
        subprocess.run(
            ["ninja", "-C", str(build_dir)],
            check=True,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
    so_path = build_dir / f"{name}.so"
    return tvm_ffi.load_module(str(so_path))
