#!/usr/bin/env bash
# Reproducible LLVM IR build for MP31 Blockwise FP8 GEMM (Mode A + Mode B)
# ZERO .mubin / muBLAS / muBLASLt / mudnn / MATE / Triton GEMM dependencies.
# Strict 0 B register spill AND 0 B static SMEM enforced for EVERY kernel.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/build}"
WORK_DIR="${WORK_DIR:-/tmp/fp8_bw_release_build}"
LLVM_BUILD="${LLVM_BUILD:-$SCRIPT_DIR/tools/llvm_build.py}"

mkdir -p "$OUT_DIR" "$WORK_DIR/mode_a" "$WORK_DIR/mode_b"

OPT_LITE="-passes=function(sccp,instcombine,adce)"

# Mode A champion flags (verified 8/8 0 B spill / 0 B smem, 98.94% 19B-Layer / 99.68% Pure-NN)
LLC_MODE_A="--mtgpu-alloc-shared-memory-from-zero --mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-memory-sched-mutation=false --mtgpu-enable-hg-fence-opt=true --mtgpu-enable-load-hidden=true --mtgpu-tiny-offset-hint=true --mtgpu-enable-lsu-imm-offset=true --mtgpu-control-flow-mode=0 --mtgpu-fastmath=true --mtgpu-tme-load-opt=true --mtgpu-sqmma-sl-opt=false --mtgpu-postra-sched-max-look-ahead=128"

# Mode B C2_R6_R12 champion flags (177L full-burst SOA + U3_B128_EALO + G2/G3 + 2-Kernel Split-Tail SK)
LLC_MODE_B="--mtgpu-alloc-shared-memory-from-zero --mtgpu-combine-fop-instr=true --mtgpu-combine-instr-with-burst=true --mtgpu-enable-postra-sched=true --mtgpu-memory-sched-mutation=false --mtgpu-enable-hg-fence-opt=true --mtgpu-enable-load-hidden=true --mtgpu-tiny-offset-hint=true --mtgpu-enable-lsu-imm-offset=true --mtgpu-control-flow-mode=0 --mtgpu-fastmath=true --mtgpu-tme-load-opt=true --mtgpu-sqmma-sl-opt=false --mtgpu-use-sl=true --mtgpu-prera-internal-opt=true --mtgpu-enable-internal-regs-ra=true --mtgpu-inst-move-limit=false --enable-misched=false --mtgpu-latency-hidden-mutation=true --mtgpu-expand-fast-div32=true --mtgpu-use-fast-div32=true"

echo "=== [1/2] Building Mode A (1,128,128) Fwd/dX library (strict 0 B spill & 0 B smem) ==="
OUT_A=$(python3 "$LLVM_BUILD" \
  --src "$SCRIPT_DIR/fp8_blockwise_mode_a.mu" \
  --out "$OUT_DIR/libfp8_mode_a.so" \
  --work "$WORK_DIR/mode_a" \
  --opt-flags="$OPT_LITE" \
  --llc-flags="$LLC_MODE_A")
echo "$OUT_A"
if echo "$OUT_A" | grep -E "spill_B=[1-9]"; then
  echo "ERROR: Mode A kernel spilled registers!" >&2
  exit 1
fi
if echo "$OUT_A" | grep -E "smem_B=[1-9]"; then
  echo "ERROR: Mode A kernel allocated static SMEM!" >&2
  exit 1
fi

echo "=== [2/2] Building Mode B (1,1,128) Wgrad dW library (strict 0 B spill & 0 B smem) ==="
OUT_B=$(python3 "$LLVM_BUILD" \
  --src "$SCRIPT_DIR/fp8_blockwise_mode_b.mu" \
  --out "$OUT_DIR/libfp8_mode_b.so" \
  --work "$WORK_DIR/mode_b" \
  --opt-flags="$OPT_LITE" \
  --llc-flags="$LLC_MODE_B")
echo "$OUT_B"
if echo "$OUT_B" | grep -E "spill_B=[1-9]"; then
  echo "ERROR: Mode B kernel spilled registers!" >&2
  exit 1
fi
if echo "$OUT_B" | grep -E "smem_B=[1-9]"; then
  echo "ERROR: Mode B kernel allocated static SMEM!" >&2
  exit 1
fi

echo "=== Build complete: $OUT_DIR/libfp8_mode_a.so & $OUT_DIR/libfp8_mode_b.so (ALL 0 B spill, 0 B smem) ==="
