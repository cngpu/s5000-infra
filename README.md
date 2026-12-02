# S5000-Infer-Opt: Dissecting & Optimizing Moore Threads MTT S5000 for Production LLM Inference

An open-source hardware characterization suite, systems root-cause analysis, and production optimization toolkit for **Moore Threads MTT S5000 (`PH100` / MUSA 4th-gen `mp_31`)** — inspired by DeepSeek `DeepInfer` hardware-first systems engineering.

## Hardware Profile (Measured on 8x MTT S5000 + 8x 400Gbps ConnectX-7 RoCEv2)
- **Compute / Memory**: 56 MPs, 60 MB L2 (**3,006 GB/s**), 80 GiB VRAM (**1,335 GB/s** effective / 1,600 GB/s spec), BF16 GEMM **379.4 TFLOPS**, FP8 DeepGEMM **694.5 TFLOPS**
- **Kernel Launch Cliff**: Eager **16.04 us/op** vs MUSA Graph **1.94 us/op** (**8.27x**)
- **MTLink `MT2` (14 links/GPU full-mesh)**: Naive PyTorch `copy_` serializes at **35.6 GB/s**; MCCL All-to-All hits **321.1 GB/s** bi-dir; `MusaJitCustomAllreduce` beats MCCL up to **8.34x** (`21.6 us` vs `180.2 us` at 512 KB) with crossover at **64 MB**.

## Key Discoveries & Optimizations (Phase 1: Single-Node 8xS5000)
1. **Multi-Stream Overlap Law (Anti-Pattern vs Real Win)**:
   - `FP8 GEMM + PCIe Pinned H2D DMA`: **+89.4% overlap (1.81x)** ✅
   - `Triton 28-block + MCCL A2A`: **+73.6% overlap (1.38x)** ✅
   - `Tensor-Core GEMM / FA3 + intra-node MCCL A2A/AR`: **-62.9% to -192.9% negative overlap (0.67x-0.77x)** ❌ due to 60 MB L2 & memory-pipeline contention (even with 36/56 MPs idle).
2. **MUSA Graph-Cap (`cap=1900`) Budget Planner (`patches/0002-musa-auto-graph-cap-budget.patch`)**:
   - Eliminates `torchada graph-exec rotation` on >=37-layer models (`Qwen3-30B-A3B-FP8` 48L):
     - Graph capture: **655s -> 20s (32.8x)** | Cold start: **832.8s -> 84.8s-132s (6.3x-9.8x)**
     - Graph VRAM: **11.72 GiB -> 3.75 GiB (+64 GiB/node extra KV cache)**
     - Decode latency: `BS=1` **147.4 -> 19.29 ms/tok (7.6x)**, `BS=8` **722.6 -> 25.5-26.7 ms/tok (27x)**
3. **`vllm_musa` `fuse_allreduce_rms` Inductor Pass Bug Fix (`patches/0001-fix-musa-allreduce-rms-fusion-meta-val.patch`)**:
   - Fixes `InductorError: KeyError: "val"` in `_manual_rewrite_residual_musa_jit_car_rmsnorm` by propagating FX fake-tensor metadata.
   - Delivers consistent **+2.1% to +3.3%** steady-state throughput gain on real `Qwen3-30B-A3B-FP8` weights (up to **3,231 out tok/s / 19,569 total tok/s** at BS=128).
4. **Silent First-Prefill JIT Cliff & Warmup Tool (`scripts/warmup_prefill_shapes.py`)**:
   - Eliminates unlogged **18s-84s** first-time prefill shape JIT spikes before serving live traffic.

## Roadmap (Phase 2: Multi-Node 2-4x 8xS5000)
- Leverage 8x 400Gbps ConnectX-7 RoCEv2 (`mt_peermem` GPUDirect RDMA, 3.2 Tbps/node) — off-chip PCIe DMA matching our +89.4% overlap regime — for **Inter-Node Large-EP (EP16/EP32) TBO** and **Mooncake PD Disaggregation** (completing the online serving layer omitted by DeepInfer).

## Repository Layout
- `microbench/`: Reproducible hardware, MTLink, overlap, and end-to-end vLLM-MUSA benchmarks (`01`..`07`)
- `patches/`: Upstream-ready patches for `vllm-musa`
- `s5000_opt/`: Graph-Cap Budget Planner utility
- `scripts/`: Production prefill warmup script
- `results/`: Raw JSON benchmark datasets from 8x MTT S5000
