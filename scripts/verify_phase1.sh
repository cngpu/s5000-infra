#!/usr/bin/env bash
# One-click non-mutating verification of all Phase 1 + 1.5 components on Moore Threads MTT S5000.
# Pass S5000_RUN_BENCH=1 to also run full Track 1 microbenchmarks (still without mutating git-tracked JSON unless --save-results is passed directly).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_ROOT}/s5000_opt/hook:${REPO_ROOT}:${REPO_ROOT}/third_party/MT-DeepEP:${PYTHONPATH:-}"
export NVSHMEM_IB_ENABLE_IBGDA="${NVSHMEM_IB_ENABLE_IBGDA:-0}"
export NVSHMEM_REMOTE_TRANSPORT="${NVSHMEM_REMOTE_TRANSPORT:-none}"

echo "=== [1/5] Verify unified diff patches & graph_budget strict-cap invariants ==="
"${PYTHON_BIN}" -m pytest -q "${REPO_ROOT}/tests/test_graph_budget_and_patches.py"

echo "=== [2/5] Build & verify Track 2 (musa_kvcacheio single-GPU + multi-GPU) ==="
bash "${REPO_ROOT}/kernels/musa_kvcacheio/build.sh"
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${REPO_ROOT}/kernels/musa_kvcacheio/test_correctness.py"
"${PYTHON_BIN}" -m pytest -q "${REPO_ROOT}/tests/test_kvcacheio_multi_gpu.py"

echo "=== [3/5] Verify Track 1 (mp_31 MoE Decode Fusion Kernels) ==="
VERIFY_ARGS=(--verify-only)
if [ "${S5000_RUN_BENCH:-0}" = "1" ]; then
  VERIFY_ARGS=()
fi
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${REPO_ROOT}/kernels/moe_fusion/verify_and_bench.py" "${VERIFY_ARGS[@]}"
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" -m pytest -q "${REPO_ROOT}/tests/test_moe_fusion_suite.py"

echo "=== [4/5] Verify s5000_opt runtime hooks (Phase 1 + Track 1 + Track 2) ==="
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" -m pytest -q "${REPO_ROOT}/tests/test_runtime_hooks.py"

echo "=== [5/5] Verify Track 3 (MT-DeepEP MUSA 5.2.0) ==="
if [ -d "${REPO_ROOT}/third_party/MT-DeepEP" ]; then
  "${PYTHON_BIN}" -c "
import deep_ep
hint = deep_ep.Buffer.get_low_latency_rdma_size_hint(128, 2048, 8, 128)
assert hint > 0
print('deep_ep OK:', deep_ep.__file__, 'll_rdma_hint_bytes=', hint)
"
else
  echo "[SKIP] third_party/MT-DeepEP not present; clone MooreThreads/MT-DeepEP @ ca030a0 and apply patches/0003-mt-deepep-musa52-build.patch"
fi

echo "ALL S5000 VERIFICATION GATES PASSED!"
