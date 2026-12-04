"""Out-of-tree build of the driver-backed MUSA memory allocator."""

import functools
import hashlib
import importlib.util
import os
import subprocess
import sysconfig
from pathlib import Path


@functools.cache
def load():
    from filelock import FileLock

    source = Path(__file__).parent / "csrc" / "musa_cumem_allocator.mu"
    toolkit = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    compiler = os.environ.get("CXX", "c++")
    abi = sysconfig.get_config_var("SOABI")
    flags = [
        "-std=c++17", "-O3", "-shared", "-fPIC", "-pthread", "-x", "c++",
        f"-I{sysconfig.get_path('include')}", f"-I{toolkit / 'include'}",
        f"-L{toolkit / 'lib'}", f"-Wl,-rpath,{toolkit / 'lib'}",
    ]
    fingerprint = hashlib.sha256()
    fingerprint.update(repr((compiler, flags, abi)).encode())
    fingerprint.update(subprocess.check_output([compiler, "--version"]))
    for path in (source, toolkit / "include/musa.h", toolkit / "include/musa_runtime_api.h"):
        fingerprint.update(path.read_bytes())
    root = Path(os.environ.get("S5000_BUILD_CACHE") or os.environ.get("S5000_CACHE_DIR")
                or Path.home() / ".cache" / "s5000_opt")
    build = root / "musa_vmm" / fingerprint.hexdigest()[:24]
    build.mkdir(parents=True, exist_ok=True)
    name = "musa_cumem_allocator"
    library = build / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    with FileLock(str(build / "build.lock")):
        if not library.exists():
            temporary = library.with_suffix(".tmp")
            subprocess.run(
                [compiler, *flags, str(source), "-lmusa", "-lmusart", "-o", str(temporary)],
                check=True,
            )
            temporary.replace(library)
    spec = importlib.util.spec_from_file_location(name, library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
