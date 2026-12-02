#!/usr/bin/env bash
# One-click verification of all Phase 1 + 1.5 components on Moore Threads MTT S5000 (MUSA 5.2.0).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_ROOT}/s5000_opt/hook:${REPO_ROOT}:${REPO_ROOT}/third_party/MT-DeepEP:${PYTHONPATH:-}"
export NVSHMEM_IB_ENABLE_IBGDA=0
export NVSHMEM_REMOTE_TRANSPORT=none

echo "=== [1/4] Build & verify Track 2 (musa_kvcacheio) ==="
bash "${REPO_ROOT}/kernels/musa_kvcacheio/build.sh"
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${REPO_ROOT}/kernels/musa_kvcacheio/test_correctness.py"

echo "=== [2/4] Verify & benchmark Track 1 (mp_31 MoE Decode Fusion Kernels) ==="
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${REPO_ROOT}/kernels/moe_fusion/verify_and_bench.py"

echo "=== [3/4] Verify s5000_opt vLLM runtime hook (Track 1 + Track 2) ==="
MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}" S5000_OPT_ENABLE=1 S5000_OPT_VERBOSE=1 "${PYTHON_BIN}" -c "import torch, torch_musa, vllm, s5000_opt; s5000_opt.install(verbose=True); print('s5000_opt hook OK:', s5000_opt.get_patch_stats())"

echo "=== [4/4] Verify Track 3 (MT-DeepEP MUSA 5.2.0) if built ==="
if [ -d "${REPO_ROOT}/third_party/MT-DeepEP" ]; then
  "${PYTHON_BIN}" -c "import deep_ep; print('deep_ep OK:', deep_ep.__file__)"
  echo "To run full 8-GPU EP8 benchmark:"
  echo "  torchrun --nproc_per_node=8 ${REPO_ROOT}/benchmarks/track3_deepep/bench_ep8_fullnode.py"
else
  echo "third_party/MT-DeepEP not cloned yet; see README.md to build with patches/0003-mt-deepep-musa52-build.patch"
fi

echo "ALL PHASE 1 CHECKS PASSED!"
