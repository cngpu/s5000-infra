#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_dir=$(realpath "${1:?usage: build_mooncake_musa52.sh <scratch Mooncake clone> <output directory>}")
output_dir=$(realpath -m "${2:?specify an output directory}")
python_bin=$(command -v "${PYTHON:-python3}")
if [[ "$python_bin" != /* ]]; then
    python_bin="$PWD/$python_bin"
fi
musa_dir=${MUSA_HOME:-/usr/local/musa}
patch="$repo_dir/patches/0005-mooncake-musa52-and-ipc.patch"

if [[ ! -f "$musa_dir/lib/libmusart.so.5" ]]; then
    echo "MUSA 5 runtime missing under $musa_dir/lib" >&2
    exit 1
fi
if [[ ! -f "$source_dir/extern/pybind11/CMakeLists.txt" ]]; then
    git -C "$source_dir" submodule update --init --recursive -- extern/pybind11
fi
if ! git -C "$source_dir" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$source_dir" apply --check "$patch"
    git -C "$source_dir" apply "$patch"
fi

export LD_LIBRARY_PATH="$musa_dir/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$output_dir"
build_dir="$output_dir/.build"
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DPYBIND11_FINDPYTHON=ON \
    -DPython_EXECUTABLE="$python_bin" \
    -DUSE_MUSA=ON -DUSE_MNNVL=ON -DUSE_CUDA=OFF -DWITH_NVIDIA_PEERMEM=OFF \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DWITH_STORE=OFF -DWITH_METRICS=OFF
cmake --build "$build_dir" --target engine -j "${MOONCAKE_BUILD_JOBS:-8}"

ext_suffix=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")')
engine_so="$build_dir/mooncake-integration/engine${ext_suffix}"
if [[ ! -f "$engine_so" ]]; then
    echo "Expected built extension missing: $engine_so" >&2
    exit 1
fi

wheel_stage=$(mktemp -d "$output_dir/.wheel.XXXXXX")
trap 'rm -rf "$wheel_stage"' EXIT
wheel_src="$wheel_stage/src"
mkdir -p "$wheel_src/mooncake"
cp "$source_dir/mooncake-wheel/"{pyproject.toml,setup.py} "$wheel_src/"
cp "$source_dir/mooncake-wheel/mooncake/"*.py "$wheel_src/mooncake/"
cp "$engine_so" "$wheel_src/mooncake/engine.so"

wheel_out="$wheel_stage/out"
mkdir -p "$wheel_out"
"$python_bin" -m pip wheel --disable-pip-version-check --no-deps --no-build-isolation \
    --wheel-dir "$wheel_out" "$wheel_src"
wheel_file=$(ls "$wheel_out"/mooncake_transfer_engine-*.whl)
wheel=$(basename "$wheel_file")
mkdir -p "$output_dir/dist"
rm -f "$output_dir/dist"/mooncake_transfer_engine-*.whl
mv "$wheel_file" "$output_dir/dist/$wheel"
"$python_bin" -m pip install --disable-pip-version-check --no-index --no-deps \
    --upgrade --target "$output_dir" "$output_dir/dist/$wheel"
PYTHONPATH="$output_dir${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -c \
    'from mooncake import engine; print(engine.__file__)'
