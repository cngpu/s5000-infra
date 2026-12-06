#!/usr/bin/env bash
export GPU_ID="${1:-0}"
export MUSA_HOME="${MUSA_HOME:-${MUSA_SDK:-/usr/local/musa}}"
export MUSA_SDK="$MUSA_HOME"
export PATH="$MUSA_HOME/bin:${PATH:-}"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export TORCH_COMPILE_DISABLE=1
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export MUSA_VISIBLE_DEVICES="$GPU_ID"
export MTHREADS_VISIBLE_DEVICES="$GPU_ID"
export LOCAL_WORK="${LOCAL_WORK:-/tmp/mp31_bf16_gemm_build_$(id -u)_g${GPU_ID}}"
mkdir -p "$LOCAL_WORK"
