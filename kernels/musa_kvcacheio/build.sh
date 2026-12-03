#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="${DIR}/kvcacheio_kernels.mu"
SO_PATH="${1:-${DIR}/libmusa_kvcacheio.so}"
if [[ -f "${SO_PATH}" && ! "${SOURCE}" -nt "${SO_PATH}" ]]; then
    echo "${SO_PATH} is up to date."
    exit 0
fi

export LD_LIBRARY_PATH="/usr/local/musa/lib:${LD_LIBRARY_PATH:-}"
TMP_DIR="$(mktemp -d "${SO_PATH}.XXXXXX")"
TMP_SO="${TMP_DIR}/libmusa_kvcacheio.so"
trap 'rm -f -- "${TMP_SO}"; rmdir -- "${TMP_DIR}"' EXIT
/usr/local/musa/bin/mcc \
    --offload-arch=mp_31 \
    -O3 -std=c++17 -shared -fPIC -pthread \
    "${SOURCE}" \
    -o "${TMP_SO}" \
    -L/usr/local/musa/lib -lmusart
mv -f -- "${TMP_SO}" "${SO_PATH}"
echo "Built ${SO_PATH} successfully."
