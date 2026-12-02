#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="/usr/local/musa/lib:${LD_LIBRARY_PATH:-}"
/usr/local/musa/bin/mcc \
    --offload-arch=mp_31 \
    -O3 -std=c++17 -shared -fPIC -pthread \
    "${DIR}/kvcacheio_kernels.mu" \
    -o "${DIR}/libmusa_kvcacheio.so" \
    -L/usr/local/musa/lib -lmusart
echo "Built ${DIR}/libmusa_kvcacheio.so successfully."
ls -lh "${DIR}/libmusa_kvcacheio.so"
