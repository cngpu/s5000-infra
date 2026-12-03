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

echo "=== [3/4] Verify s5000_opt vLLM runtime hook & graph_budget (Track 1 + Track 2) ==="
"${PYTHON_BIN}" -c "
from s5000_opt.graph_budget import plan_musa_cudagraph_config
assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=True)[1][-1] == 512
assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=False, safe_cap=49) == ('FULL_AND_PIECEWISE', [1])
assert plan_musa_cudagraph_config(2000, 512, prefer_full_decode_only=False, safe_cap=1750) == ('FULL_AND_PIECEWISE', [1])
assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=False, safe_cap=100) == ('FULL_AND_PIECEWISE', [1, 512])
assert plan_musa_cudagraph_config(48, 1, prefer_full_decode_only=False, safe_cap=10) == ('FULL_AND_PIECEWISE', [1])
print('graph_budget boundary tests OK!')
"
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
