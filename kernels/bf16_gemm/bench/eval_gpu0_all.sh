#!/usr/bin/env bash
set -euo pipefail
BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$BENCH_DIR/.." && pwd)"
source "$ROOT_DIR/env_mp31.sh" "${1:-0}"
SO_PATH="${MP31_BF16_GEMM_SO:-$ROOT_DIR/libmp31_bf16_gemm_final.so}"
if [ ! -f "$SO_PATH" ]; then
  echo "=== Building libmp31_bf16_gemm_final.so from source ==="
  python3 "$ROOT_DIR/build.py"
fi
echo "=== [1/2] Suite A (25 Standard Shapes) ==="
python3 "$BENCH_DIR/eval_suite_a.py" --so "$SO_PATH" --verify --async-stress 50
echo "=== [2/2] Suite B (17 Extreme / MoE / LoRA / Unaligned Shapes) ==="
python3 "$BENCH_DIR/eval_suite_b.py" --so "$SO_PATH" --verify --async-stress 50 --strict-all
