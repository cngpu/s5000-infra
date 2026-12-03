# s5000-infra: Dissecting & Optimizing Moore Threads MTT S5000 for Production LLM Inference

> **Blog write-up (EN / 中文 / Brief):** [ravenembodied-blog.chengpy23.workers.dev/posts/dissecting-mtt-s5000](https://ravenembodied-blog.chengpy23.workers.dev/posts/dissecting-mtt-s5000)

An open-source hardware characterization suite, custom MUSA `mp_31` kernel library, PCIe Gen5 async KV cache DMA engine, MUSA 5.2.0 `MT-DeepEP` bring-up, and production `vLLM-MUSA` optimization toolkit for **Moore Threads MTT S5000 (`PH100` / 4th-gen MUSA "PingHu" `mp_31`)** — inspired by DeepSeek `DeepInfer` hardware-first systems engineering.

---

## Hardware Profile (Measured on 8× MTT S5000 + 8× 400Gbps ConnectX-7 RoCEv2)

- **Compute & Memory**: `56 MPs`, `60.0 MB L2` (**`3,006.4 GB/s`**), `80 GiB VRAM` per GPU (`640 GiB`/node, **`1,334.8 GB/s`** effective / `1,600 GB/s` spec), BF16 GEMM **`379.4 TFLOPS`**, FP8 DeepGEMM **`694.5 TFLOPS`** (ridge point `M ≈ 256`).
- **Kernel Launch Cliff**: Eager **`16.04 μs/op`** vs MUSA Graph **`1.94 μs/op`** (**`8.27×`**).
- **MTLink `MT2` (14 links/GPU full-mesh)**:
  - Naive PyTorch `copy_` serializes at **`35.6 GB/s`** (even across 7 concurrent peer streams!).
  - `MCCL All-to-All` reaches **`321.1 GB/s`** bi-dir (`160.6 GB/s` uni-dir); `MCCL AllReduce` reaches **`200.6 GB/s`** busbw.
  - `MusaJitCustomAllreduce` beats MCCL up to **`8.34×`** (`21.6 μs` vs `180.2 μs` at 512 KB), crossover at **`64 MB`**.
- **PCIe Gen5 x16 DMA**: **`56.05 GB/s`** H2D / **`56.79 GB/s`** D2H pinned bulk transfer with 2 independent copy engines (`1.0 TiB` host RAM).

---

## End-to-End 8×S5000 Results (`Qwen3-30B-A3B-FP8`, 48L, 128 Experts, Top-8, TP8+EP8)

Back-to-back warm-cache benchmarks on real 32 GB FP8 weights (`in ≈ 646 tok/req`, `out = 128 tok/req`):

| Configuration | Init / Capture | Graph VRAM | BS=1 (`tok/s` / `ms`) | BS=8 (`tok/s`) | BS=32 (`tok/s`) | BS=64 (`tok/s`) | BS=128 (`out` / `total tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `vLLM-MUSA` Default** (51 sizes, `cap=1900` thrashing) | `832.8s` / `655s` | `11.72 GiB` | `6.8` (`147.4 ms`) | `11.1` (`722.6 ms`) | — | — | — |
| **Phase 1 Opt** (12 sizes `FULL_DECODE_ONLY` + fixed `fuse_ar_rms`) | `77.5s` / `20s` | `<2 GiB` | `51.6` (`19.38 ms`) | `316.1` | `1,332.0` | `2,427.4` | `3,179.6` / `19,255` |
| **Phase 1.5 Full Stack** (`+ s5000_opt` Track 1 `mp_31` MoE Kernels) | **`76.4s`** / `20s` | `<2 GiB` | **`54.5` (`18.36 ms`)** | **`329.6`** | **`1,444.6`** | **`2,751.7`** | **`3,258.6` / `19,734`** |
| **Gain: Phase 1.5 vs Phase 1 (Warm A/B)** | — | — | **+5.6%** (`-1.02 ms`) | **+4.3%** (`-1.04 ms`) | **+8.5%** (`-1.87 ms`) | **+13.4%** (`-3.11 ms`) | **+2.5%** (`-0.98 ms`) |
| **Gain: Phase 1.5 vs Stock Default** | **`10.9×`** / **`32.8×`** | **`-9.7 GiB/GPU`** | **`8.0×`** | **`29.7×`** | — | — | — |

---

## Core Engineering Contributions (Phase 1 + 3 Deep-Water Tracks)

### 0. Phase 1 Production `vLLM-MUSA` Fixes & Characterization (`microbench/`, `patches/0001..0002`, `s5000_opt/graph_budget.py`)
1. **MUSA Graph-Cap (`cap=1900`) Budget Planner**: Eliminates `torchada graph-exec rotation` on ≥37-layer models (`655s → 20s` capture, `-8+ GiB` VRAM/GPU, `7.6×–27×` decode recovery).
2. **`fuse_allreduce_rms` FX Metadata Fix (`patches/0001`)**: Fixes `InductorError: KeyError: 'val'` in `vllm_musa/_inductor/musa_allreduce_rms_fusion.py` (`+2.1%–3.3%` steady-state gain).
3. **Silent First-Prefill JIT Cliff Mitigator (`scripts/warmup_prefill_shapes.py`)**: Eliminates unlogged `18s–84s` cold prefill shape JIT spikes.

### 1. Track 1: Custom MUSA `mp_31` MoE Decode Fusion Kernels (`kernels/moe_fusion/`, `s5000_opt/vllm_patch.py`)
Four hand-tuned MUSA C++ (`mcc --offload-arch=mp_31` + `tvm_ffi`) kernels directly attacking the top non-GEMM hotspots from our 8-GPU MUPTI profile (100% MUSA-Graph bit-exact, **0 / 602,112 differing FP8 bytes & 0 / 4,704 differing FP32 scales** vs stock `vllm::_C` and Triton `colmajor`, `0 / 42.5M` differing FP8 bytes on live 8×S5000 `Qwen3-30B-A3B-FP8`, `100.00%` Top-K ID exact match):
- **`fused_silu_mul_fp8_block_quant`**: **2.02×–21.29×** (`N=768`) up to **31.29×** (`N=2048`, `1,122.1 GB/s`) faster than `vllm::_C.silu_and_mul_per_block_quant` (which consumed 6.44% of total GPU time in MUPTI). Key `mp_31` insights: power-of-2 grid tiling (eliminating int64 division boosted BW `538 → 1,287 GB/s`), and avoiding `tanhf(0.5*x)` in favor of cancellation-free `(g * u) / (1.0f + expf(-g))` with exact `min_scaling_factor`, `scale_ub` on `group_scale`, and `narrow_silu_mul=True` for Triton `colmajor` bit-exactness.
- **`fused_moe_weighted_sum`**: **2.78×–3.02×** vs weighted `torch.sum` (up to `1,822.8 GB/s`), **1.14×–1.15×** faster than `vllm_musa` fast sum.
- **`fused_add_rmsnorm_fp8_group_quant`**: Single-pass register-resident Add+RMSNorm+1×128 FP8 quant (+ optional dual BF16 router output): **1.50×–1.81×** vs `vllm_musa` JIT norm+quant (**1.75×–4.04×** vs `_C`, `1,401.9 GB/s`).
- **`fused_topk_renorm_align`**: Ballot-Argmax (`__ballot_sync`/`__ffs`) half-warp Top-K + Renorm + single-CTA `moe_align_block_size` (`E=128, K=8`, EP8 `expert_map`): **1.62×–1.86×** Graph (**3.41×–5.12×** Eager); standalone Top-K beats `vllm_musa` `topk_gating.mu` by **1.12×–1.18×**.
- **Combined 48L MoE Glue Projection**: **1.96×** at `BS=8` (`-1.74 ms/step`), **2.65×** at `BS=32` (`-2.95 ms/step`), **4.45×** at `BS=128` (`-7.17 ms/step`).
- **Zero-Touch vLLM Integration**: Activate in all TP/EP workers via `S5000_OPT_ENABLE=1 PYTHONPATH=$(pwd)/s5000_opt/hook:...` → verified **+3.5% to +13.3%** real E2E speedup (`BS=1..64`) on 8×S5000!

### 2. Track 2: `musa_kvcacheio` — Async Hierarchical KV Cache DMA Engine (`kernels/musa_kvcacheio/`)
Pure `extern "C"` ABI MUSA C++ library (immune to PyTorch C++ ABI drift) exploiting S5000's **`+89.4%` PCIe Gen5 DMA + Compute overlap** and `1.0 TiB` Host RAM:
- **Mode B (`uint4` GPU Gather/Scatter + Single 56 GB/s Bulk PCIe DMA)**: Solves MUSA 5.2.0 `musaMemcpyBatchAsync` scattered descriptor bottleneck (`10–11.8 GB/s`), achieving **46.8–51.5 GB/s** on TP8 scattered KV pages (**7.13×–8.99×** vs coalesced C++ DMA, **21.4×–27.1×** vs naive Python).
- **Mode C (48-Layer Real `Qwen3-30B-A3B-FP8` `deep_gemm` + `FA3` Double-Buffered Prefetch)**:
  - **16K ctx**: `86.7%` overlap (`99.15 → 74.04 ms`, `1.34×`), **6.53×** TTFT speedup vs full prefill recompute (`483.3 → 74.0 ms`).
  - **32K ctx**: `~100%` overlap (`191.99 → 128.39 ms`, `1.50×`), **12.87×** TTFT speedup (`1,652.9 → 128.4 ms`).
  - **64K ctx**: `96.2%` overlap (`362.81 → 251.96 ms`, `1.44×`), **23.20×** TTFT speedup (`5,846.4 → 252.0 ms`, **`-5.59 s`** saved) with **24× less KV VRAM** via 2-slot ping-pong staging!
- **Live `vLLM 0.24.1` `OffloadingConnector` Auto-Hook (`s5000_opt/vllm_patch.py`)**:
  - Automatically accelerates `SingleDirectionOffloadingHandler` when `S5000_OPT_ENABLE=1` with **dedicated per-handler isolated `StagingPool`s** (released on `shutdown()`, verified **0 / 96** concurrent bidirectional D2H+H2D duplex corruptions across 32/128/512 pages × 48 layers): on 48-layer per-layer KV (`8 KB/block`, `201 MB`), speeds up D2H offload by **`12.9×–18.3×`** (`1.81 → 23.3–33.2 GB/s`) and H2D restore by **`4.28×–4.30×`** (`7.95 → 34.0–34.3 GB/s`), while auto-routing `≥256 KB` cross-layer blocks (`1.5 MB`) directly to native bulk DMA (`35.8 / 39.7 GB/s`, verified live on 8×S5000 15.3K-token eviction-restore with `3.0×` steady-state TTFT speedup).
- Includes SGLang-compatible `transfer_kv_per_layer`/`transfer_kv_all_layer` & vLLM V1 `MusaKVOffloadingHandler`.

### 3. Track 3: `MT-DeepEP` MUSA 5.2.0 Bring-Up, 8-GPU EP8 & Breaking the Negative-Overlap Curse (`patches/0003`, `benchmarks/track3_deepep/`)
Rebuilt `MooreThreads/MT-DeepEP` (`ca030a0`) cleanly from source against MUSA 5.2.0 (`libmusart.so.5`) + static `mtshmem 3.1.7` (`patches/0003-mt-deepep-musa52-build.patch`), fixing the container's broken `libmusart.so.4` ABI mismatch:
- **Official Test Suites**: **24/24 PASS** (`test_intranode.py`) + **16/16 PASS** (`test_low_latency.py`).
- **8×S5000 Full-Mesh EP8 Benchmark (`results/track3_ep8_fullnode.json`)**:
  - **Decode Low-Latency (`T=1..128`)**: `MT-DeepEP LL` hits **`24.7–64.6 μs`** combine & **`31.7–48.5 μs`** dispatch (`H=2048`), beating 8-GPU MCCL All-to-All by **`1.70×–2.67×`** (`H=7168`: **`1.43×–2.08×`**).
  - **Prefill Large-Batch (`T=512..2048`, 8-GPU)**: `MCCL All-to-All` (`341–417 μs` at `H=2048, T=2048`) outperforms 20-SM `MT-DeepEP Normal` (`764–777 μs`), establishing a clear **Hybrid EP8 Routing Policy**: `MT-DeepEP LL` for `T ≤ 128` Decode; `MCCL` (or SM-budgeted `MT-DeepEP Normal` when overlapped) for `T ≥ 512` Prefill.
- **Breaking S5000's Negative-Overlap Curse (`+87.4%` True Compute-Comm Overlap!)**:
  - Discovered that `deep_gemm.set_num_sms(N)` (`mate.set_num_mps`) is a **no-op** on S5000 (`364 μs` at 56 SMs vs `369 μs` at 8 SMs), causing stock `deep_gemm` to flood all 56 MPs and starve cross-GPU spin-wait barriers (`-96.6%` overlap).
  - When compute respects strict SM disjointness (`Triton Persistent GEMM (40 SMs)` + `MT-DeepEP Normal_CombBF16 (16 SMs)`), S5000 achieves **`+87.4%` overlap (`1.50×`, `1495.5 → 994.0 μs`)** vs MCCL's `+45.3%` on the exact same GEMM!

---

## Quick Start & Reproducibility

```bash
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$(pwd)/s5000_opt/hook:$(pwd):$(pwd)/third_party/MT-DeepEP:$PYTHONPATH

# 0. One-click full Phase 1 verification & summary table
bash scripts/verify_phase1.sh
python scripts/summarize_results.py

# 1. Run Track 1 MoE Fusion verification + Graph/Eager benchmark
python kernels/moe_fusion/verify_and_bench.py

# 2. Build & benchmark Track 2 musa_kvcacheio (48L async prefetch + TTFT)
bash kernels/musa_kvcacheio/build.sh
python kernels/musa_kvcacheio/test_correctness.py
python kernels/musa_kvcacheio/bench_kvcacheio.py

# 3. Rebuild Track 3 MT-DeepEP for MUSA 5.2.0 & run 8-GPU EP8 benchmark
git clone https://github.com/MooreThreads/MT-DeepEP.git third_party/MT-DeepEP
(cd third_party/MT-DeepEP && git apply ../../patches/0003-mt-deepep-musa52-build.patch && MUSA_ARCH=31 python setup.py build_ext --inplace)
NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=none \
  torchrun --nproc_per_node=8 benchmarks/track3_deepep/bench_ep8_fullnode.py

# 4. Run 8xS5000 Real Qwen3-30B-A3B-FP8 E2E with Track 1 Hooks + Graph Budget + AR+RMS Fix
S5000_OPT_ENABLE=1 NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=none \
  python microbench/07_real_qwen3_ablation.py --tag phase15 --fuse-ar-rms --full-decode-only
```

---

## Phase 2 Roadmap: 2–4× 8×S5000 Multi-Node Cluster (3.2 Tbps RoCEv2 + Mooncake PD)

Hardware audit confirms **8× 400Gbps ConnectX-7 RoCEv2 (`MT4129`, 1:1 `MPB` per GPU)** + `mt_peermem` + `mtshmem` IBGDA ready on every node. Phase 2 extends this foundation to:
1. **Inter-Node Large-EP (EP16/EP32)** using rebuilt `MT-DeepEP` + RoCEv2 IBGDA (`nvshmem_transport_ibgda.so` rebuilt for MUSA 5.2.0) + SM-disjoint overlap (`+87.4%` proven mechanism).
2. **Mooncake Cross-Node RDMA KV Transfer & 1P1D / 1P2D PD Disaggregation** layered directly on `musa_kvcacheio`'s async PCIe/RDMA transfer abstraction.
