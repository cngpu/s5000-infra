"""Standalone mcc JIT compiler and atomic SHA256 cache for bsa_mp31 (zero TileLang dependency)."""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Sequence

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"


def find_mcc() -> str:
    env_mcc = os.environ.get("BSA_MP31_MCC") or os.environ.get("MCC")
    if env_mcc and Path(env_mcc).exists():
        return env_mcc
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    candidate = musa_home / "bin" / "mcc"
    if candidate.exists():
        return str(candidate)
    return "mcc"


def find_mutlass_include() -> Path:
    env_dir = os.environ.get("MUTLASS_INCLUDE_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    # Pure filesystem / spec discovery of MUTLASS headers (NEVER imports tilelang/mate at runtime!)
    import importlib.util, site, sys
    candidates = [
        Path("/usr/local/musa/include"),
        Path("/opt/mutlass/include"),
        Path("/usr/local/include/mutlass"),
    ]
    for sp in list(sys.path) + (site.getsitepackages() if hasattr(site, "getsitepackages") else []):
        if not sp:
            continue
        base = Path(sp)
        candidates.append(base / "mate" / "data" / "mutlass" / "include")
        candidates.append(base / "tilelang" / "3rdparty" / "mutlass" / "include")
    for pkg_name, rel in (
        ("mate", Path("data/mutlass/include")),
        ("tilelang", Path("3rdparty/mutlass/include")),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.origin:
                candidates.append(Path(spec.origin).resolve().parent / rel)
        except Exception:
            pass
    for c in candidates:
        if (c / "mute" / "arch" / "mma_mp31_sqmma.hpp").exists():
            return c
    raise FileNotFoundError(
        "Could not locate MUTLASS/MuTe headers (mute/arch/mma_mp31_sqmma.hpp). "
        "Set MUTLASS_INCLUDE_DIR=/path/to/mutlass/include."
    )


def get_cache_dir() -> Path:
    base = os.environ.get("BSA_MP31_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "bsa_mp31"
    )
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _hash_sources(
    sources: Sequence[Path],
    headers: Sequence[Path],
    extra_flags: Sequence[str],
    mcc: str,
) -> str:
    h = hashlib.sha256()
    h.update(mcc.encode())
    for fl in extra_flags:
        h.update(fl.encode())
        h.update(b"\0")
    for p in list(sources) + list(headers):
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def compile_and_load(
    name: str,
    sources: Sequence[str | Path],
    *,
    headers: Sequence[str | Path] = ("bsa_common.muh",),
    extra_flags: Sequence[str] = (),
    use_mutlass: bool = True,
) -> ctypes.CDLL:
    src_paths = [(_CSRC_DIR / s if not Path(s).is_absolute() else Path(s)) for s in sources]
    hdr_paths = [(_CSRC_DIR / h if not Path(h).is_absolute() else Path(h)) for h in headers]
    hdr_paths = [p for p in hdr_paths if p.exists()]

    mcc = find_mcc()
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))

    flags = [
        "-std=c++17",
        "-fPIC",
        "-shared",
        "--offload-arch=mp_31",
        "-Od3",
        "-O2",
        "-DNDEBUG",
        "-fmusa-flush-denormals-to-zero",
        "-fno-strict-aliasing",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-load-cluster-mutation=1",
        "-mllvm",
        "--num-dwords-of-load-in-mutation=64",
        f"-I{_CSRC_DIR}",
        f"-I{musa_home}/include",
        f"-L{musa_home}/lib",
        "-lmusa",
        "-lmusart",
    ]
    if use_mutlass:
        flags.append(f"-I{find_mutlass_include()}")
    flags.extend(extra_flags)

    digest = _hash_sources(src_paths, hdr_paths, flags, mcc)
    cache_dir = get_cache_dir()
    so_path = cache_dir / f"{name}_{digest}.so"

    if not so_path.exists():
        fd, tmp_name = tempfile.mkstemp(prefix=f".{name}_{digest}_", suffix=".so", dir=str(cache_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        cmd = [mcc, *[str(p) for p in src_paths], *flags, "-o", str(tmp_path)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"mcc compilation failed for {name}:\n"
                    f"CMD: {cmd}\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
            os.replace(tmp_path, so_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return ctypes.CDLL(str(so_path))
