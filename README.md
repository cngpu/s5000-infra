# s5000-infra: Production Inference, KV/RDMA Engines, RL Sleep-Mode & Training Toolkit for Moore Threads MTT S5000

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

> **CNGPU Ecosystem:** [cngpu.org](https://cngpu.org) · Canonical cards, errata & baselines in [`cngpu/cngpu-data`](https://github.com/cngpu/cngpu-data) · Unified agent CLI in [`cngpu/cngpu-kit`](https://github.com/cngpu/cngpu-kit)
>
> **Blog write-up (EN / 中文 / Brief):** [ravenembodied-blog.chengpy23.workers.dev/posts/dissecting-mtt-s5000](https://ravenembodied-blog.chengpy23.workers.dev/posts/dissecting-mtt-s5000)

An open-source hardware characterization suite, custom MUSA `mp_31` kernel library, multi-GPU PCIe Gen5 async KV cache DMA engine, MUSA 5.2.0 `MT-DeepEP` & `Mooncake` IPC/RDMA bring-up, `vLLM-MUSA` + `SGLang-MUSA` zero-touch runtime optimizer, native MUSA VMM RL `sleep_mode` allocator, `VeOmni`/PyTorch training operators, and `s5000-opt doctor` / `profile` diagnostics CLI for **Moore Threads MTT S5000 (`PH100` / 4th-gen MUSA "PingHu" `mp_31`)**.

---

## Hardware Profile (Measured on 8× MTT S5000 + 8× 400Gbps ConnectX-7 RoCEv2)

- **Compute & Memory**: `56 MPs`, `60.0 MB L2` (**`3,006.4 GB/s`**), `80 GiB VRAM` per GPU (`640 GiB`/node, **`1,334.8 GB/s`** effective / `1,600 GB/s` spec), BF16 GEMM **`379.4 TFLOPS`**, FP8 DeepGEMM **`694.5 TFLOPS`** (ridge point `M ≈ 256`).
- **Kernel Launch Cliff**: Eager **`16.04 μs/op`** vs MUSA Graph **`1.94 μs/op`** (**`8.27×`**).
- **MTLink `MT2` (14 links/GPU full-mesh)**:
  - Naive PyTorch `copy_` serializes at **`35.6 GB/s`** (even across 7 concurrent peer streams).
  - `MCCL All-to-All` reaches **`321.1 GB/s`** bi-dir (`160.6 GB/s` uni-dir); `MCCL AllReduce` reaches **`200.6 GB/s`** busbw.
  - `MusaJitCustomAllreduce` beats MCCL up to **`8.34×`** (`21.6 μs` vs `180.2 μs` at 512 KB), crossover at **`64 MB`**.
- **PCIe Gen5 x16 DMA & Drivers**: **`56.05 GB/s`** H2D / **`56.79 GB/s`** D2H pinned bulk transfer with 2 independent copy engines (`1.0 TiB` host RAM); `VMM_SUPPORTED=1`, `DMA_BUF_SUPPORTED=1`, `GPUDIRECT_RDMA_SUPPORTED=1`, `mt_peermem` loaded across 8× 400Gbps RoCEv2 (`mlx5_10..17`).

---

## End-to-End 8×S5000 Results (`Qwen3-30B-A3B-FP8`, 48L, 128 Experts, Top-8, TP8+EP8)

Back-to-back warm-cache benchmarks on real 32 GB FP8 weights (`in ≈ 646 tok/req`, `out = 128 tok/req`, raw JSONs in `results/07_real_full_arrms1_*.json`):

| Configuration | Init / Capture | Graph VRAM | BS=1 (`tok/s` / `ms`) | BS=8 (`tok/s`) | BS=32 (`tok/s`) | BS=64 (`tok/s`) | BS=128 (`out` / `total tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `vLLM-MUSA` Default** (51 sizes, `cap=1900` thrashing) | `832.8s` / `655s` | `11.72 GiB` | `6.8` (`147.4 ms`) | `11.1` (`722.6 ms`) | — | — | — |
| **Phase 1 Opt** (12 sizes `FULL_DECODE_ONLY` + fixed `fuse_ar_rms`) | `77.5s` / `20s` | `<2 GiB` | `51.6` (`19.38 ms`) | `316.1` | `1,332.0` | `2,427.3` | `3,179.6` / `19,255` |
| **Phase 1.5 Full Stack** (`+ s5000_opt` Track 1 `mp_31` MoE Kernels) | **`77.6s`** / `20s` | `<2 GiB` | **`54.2` (`18.45 ms`)** | **`327.3`** | **`1,424.1`** | **`2,750.2`** | **`3,184.5` / `19,284`** |
| **Gain: Phase 1.5 vs Phase 1 (Warm A/B)** | — | — | **+5.0%** (`-0.93 ms`) | **+3.5%** (`-0.87 ms`) | **+6.9%** (`-1.55 ms`) | **+13.3%** (`-3.10 ms`) | **+0.2%** (`-0.06 ms`) |
| **Gain: Phase 1.5 vs Stock Default** | **`10.7×`** / **`32.8×`** | **`-9.7 GiB/GPU`** | **`8.0×`** | **`29.5×`** | — | — | — |

---

## Core Engineering Contributions & Runtime Coverage

### 0. Onboarding Diagnostics CLI & Phase 1 `vLLM-MUSA` Fixes (`s5000_opt/`, `patches/0001..0002`, `microbench/`)
1. **`s5000-opt doctor` & `s5000-opt profile` CLI (`s5000_opt/doctor.py`, `s5000_opt/profiler.py`, `s5000_opt/cli.py`)**:
   - `s5000-opt doctor [--json]`: Zero-side-effect inspection of Python/MUSA versions, loadable MUSA 5.2 libraries (`libmusart.so.5`, `libmusa.so`, `libmupti.so`, `libmccl.so`), per-GPU `mp_31` topology, PCIe Gen5 width, driver VMM/DMA-BUF/GPUDirect RDMA flags, `mt_peermem` + 8× 400Gbps RoCEv2 port states, `deep_ep` / `mooncake` MUSA 5.2 ABI readiness, JIT caches, and ready-to-run 1-GPU/8-GPU/RL/SGLang cookbooks.
   - `s5000-opt profile [--top N] [--json-out FILE] -- script.py [args...]`: Captures `PrivateUse1` MUPTI device kernel durations, correlates eager `musaLaunchKernel` vs `musaGraphLaunch` replays, and automatically flags `Eager Launch Cliff`, unfused SwiGLU / RMSNorm+FP8 quant fallbacks, and serialized `aten::copy_` P2P copies.
2. **MUSA Graph-Cap (`cap=1900`) Budget Planner (`s5000_opt/graph_budget.py`, `patches/0002`)**: Eliminates `torchada graph-exec rotation` on ≥37-layer models (`655s → 20s` capture, `-9.7 GiB` VRAM/GPU on 8×TP8; `-7.3 GiB` VRAM and `64.1s → 48.6s` warm init on single-GPU TP1 `Qwen3-30B-A3B-FP8` reaching `71.8 / 459.5 / 1,127.0 / 1,501.8 out tok/s` at `BS=1/8/32/64`), strictly enforcing `estimate_musa_graphs(...) <= safe_cap`.
3. **`fuse_allreduce_rms` FX Metadata Fix (`patches/0001` + runtime guard)** & **Prefill JIT Warmup (`scripts/warmup_prefill_shapes.py`)**: Fixes `InductorError: KeyError: 'val'` (`+2.1%–3.3%` steady-state gain) and removes unlogged `18s–84s` cold prefill shape JIT spikes. All `microbench/` scripts support `--tp 1` single-GPU execution with clear world-size diagnostics.

### 1. Track 1 & Track A: Custom MUSA `mp_31` MoE + Dense/MoE Post-Grad DeepGEMM Fusions (`kernels/moe_fusion/`, `s5000_opt/vllm_patch.py`)
Five hand-tuned MUSA C++ (`mcc --offload-arch=mp_31` + `tvm_ffi`) kernels compiled into an out-of-tree config-fingerprinted cache (`~/.cache/s5000_opt/moe_fusion`):
- **Full BF16 FP8 Post-Grad DeepGEMM Coverage (`MusaPostGradPassManager`, `results/track_a_single_gpu.json`)**: Unlocks `MusaRMSDeepGemmFusionPass` and `MusaSiluDeepGemmFusionPass` across **all** BF16 FP8 `mp_31` models (Dense LLMs & MoE Attention QKV) with `PassManager.uuid()` cache isolation, strict `row_major_scales` / `!e8m0` / `16B` alignment guards, and out-of-place `residual_out` in `fused_rmsnorm_fp8_quant.mu` (eliminating `residual.clone()`). Accelerates `add_rms_deepgemm` by **`1.77×–2.27×` vs unfused** across `H ∈ {2048, 2560, 4096, 5120, 7168}` (`1.79×–2.21×` vs stock fused op on `H != 4096`, `1.02×–1.11×` on `H=4096`) and `silu_deepgemm` by **`1.24×–1.41×` vs unfused**.
- **`fused_silu_mul_fp8_block_quant`**: **1.74×–28.10×** (`1,007.8 GB/s`) faster than `vllm::_C.silu_and_mul_per_block_quant` and **1.38×–1.41×** lower eager latency than `vllm_musa` `jit_quant_v2` at `M ≤ 256`; bit-exact (`0` differing FP8 bytes & `0` differing FP32 scale bits across all 65,280 finite BF16 and 63,488 finite FP16 patterns; `0 / 42.5M` differing FP8 bytes on live 8×S5000 `Qwen3-30B-A3B-FP8` prefill).
- **`fused_moe_weighted_sum`**: **2.78×–3.02×** vs weighted `torch.sum` (up to `1,822.8 GB/s`), **1.14×–1.15×** faster than `vllm_musa` fast sum.
- **`fused_topk_softmax_renorm`, `fused_topk_renorm_align`, & `fused_grouped_topk`**: Generalized warp/subwarp Ballot-Argmax Top-K supporting **`E ∈ {8, 16, 32, 64, 128, 256}`, `K ∈ {1, 2, 4, 6, 8}`**, MUSA-Graph-safe `grouped_topk` (`E ∈ {128, 256}`), and single-CTA `moe_align_block_size` (**1.62×–1.86×** Graph).

### 2. Track 2: `musa_kvcacheio` — Multi-GPU Async Hierarchical KV Cache DMA Engine (`kernels/musa_kvcacheio/`)
Pure `extern "C"` ABI MUSA C++ library with RAII per-device guards, stream-synchronized `StagingPool` / 4-slot `StagingSlotPool`, and multi-GPU thread-safe `HostThreadPool`:
- **Mode B (`uint4` GPU Gather/Scatter + Single 56 GB/s Bulk PCIe DMA, `results/track2_kvcacheio.json`)**: Reaches **46.8–51.8 GB/s** (**8.99×–10.17×** vs coalesced C++ DMA, **27.1×–30.1×** vs naive Python) on `16 KB` `qwen3_tp8_hkv1` pages (`52.2 GB/s` on `128 KB` `qwen3_tp1_hkv4` pages).
- **Live `vLLM 0.24.1` `OffloadingConnector` Auto-Hook (`s5000_opt/vllm_patch.py`)**: Extended up to **`≤ 512 KiB`** contiguous-host KV pages (`12.9×–18.3×` D2H and `4.3×` H2D on `8 KB` TP8 pages; `+29%–72%` on `256–512 KiB` single-GPU pages), while delegating `both_scat`, strided/padded hybrid-attention groups, and `> 512 KiB` cross-layer FA3 blocks (`1.5 MB`) to native DMA with per-device stream/event pool sanitization.
- **Mode C (`AsyncLayerwiseKVPrefetcher`)**: `86.7%–100%` DMA-compute overlap (**`6.53×–23.20×` TTFT speedup** vs full prefill recompute on 16K–64K context).

### 3. Track 3: `MT-DeepEP` MUSA 5.2.0 Bring-Up, 8-GPU EP8 & SM-Disjoint Overlap (`patches/0003`, `benchmarks/track3_deepep/`)
Rebuilt `MooreThreads/MT-DeepEP` (`ca030a0`) against MUSA 5.2.0 (`libmusart.so.5`) + static `mtshmem 3.1.7`:
- **Official Test Suites**: **24/24 PASS** (`test_intranode.py`) + **16/16 PASS** (`test_low_latency.py`), auto-loaded under `S5000_OPT_ENABLE=1`.
- **8×S5000 Full-Mesh EP8 Crossover (`results/track3_ep8_fullnode.json`)**: `MT-DeepEP LL` wins decode (`T ≤ 128`, `24.7–64.6 μs`, **`1.70×–2.67×`** vs MCCL); `MCCL` wins standalone prefill (`T ≥ 512`); SM-disjoint `Triton Persistent GEMM (40 SM) + MT-DeepEP Normal (16 SM)` achieves **`+87.4%` overlap (`1.50×`)**.

### 4. Track 4: `SGLang-MUSA` `mp_31` HiCache, Graph-Cap Guard & `Mooncake` MUSA 5.2 IPC/RDMA (`kernels/sglang_hicache/`, `patches/0004..0005`, `s5000_opt/sglang_patch.py`)
Fixes broken `SGLang` hierarchical KV caching and `Mooncake` transfer engine binaries on MUSA 5.2 (`results/track4_sglang_mooncake.json`):
- **Native `mp_31` SGLang HiCache JIT Kernel (`kernels/sglang_hicache/`, `patches/0004`)**: Replaces hardcoded CUDA PTX `ld.global.L1::no_allocate` and `kDLCUDA` checks with vectorized `mp_31` loads (`uint4/uint2/uint32_t`), `kDLExtDev` (`12`), RAII `MusaDeviceGuard`, and cross-GPU tensor verification (`10/10` upstream SGLang `test_hicache.py` PASS, bit-exact across `musa:0` and `musa:1`). Live `Qwen3-30B-A3B-FP8` (`TP=1`) restores evicted 752-token prompts from host RAM in **`260.5 ms` warm** (`61.4 tok/s`, **100% greedy token match**; uncached `BS=4`: **`237.9 tok/s`**).
- **SGLang Shared Graph-Cap Protection (`s5000_opt/sglang_patch.py`)**: Enforces a shared per-GPU `cap=1750` budget across decode, piecewise (`num_hidden_layers`/`num_attention_layers`/`pp_size` + DeepEP/Mooncake extra splits), and speculative EAGLE/MTP draft runners automatically under `S5000_OPT_ENABLE=1`.
- **Mooncake MUSA 5.2.0 & `MTLink MT2` IPC (`patches/0005`, `scripts/build_mooncake_musa52.sh`)**: Rebuilds `mooncake.engine` against `libmusart.so.5`, adds MUSA IPC sub-slice / PyTorch Caching Allocator offset resolution via `muMemGetAddressRange_v2` with refcounted handle deduplication, invalidates freed/re-registered buffers via POSIX shm atomic epochs, and batches multi-slice copies on per-device non-blocking streams (**`6.0×–6.4×` batch speedup**: `64 × 64 KiB` reaches **`9.78 GB/s` write / `10.32 GB/s` read**; `32 MiB` `MT2` IPC reaches **`29.14 GB/s` write / `37.56 GB/s` read**, plus 400Gbps ConnectX-7 RoCEv2 DRAM & `mt_peermem` GPUDirect RDMA, `0` byte diffs).

### 5. Track 5: Native MUSA VMM `sleep_mode` Allocator for RL & `VeOmni` Training Operators (`kernels/musa_vmm/`, `kernels/train_ops/`, `s5000_opt/veomni_patch.py`)
Unblocks co-located RL rollout/training (`verl` / `OpenRLHF` / `TRL`) and multimodal MoE training on S5000 (`results/track5_vmm_and_train.json`):
- **MUSA VMM `CuMemAllocator` (`kernels/musa_vmm/`)**: Implements `muMemAddressReserve` / `muMemCreate` / `muMemMap` / multi-GPU peer `muMemSetAccess` (`PROT_READWRITE` across visible GPUs for `MusaJitCustomAllreduce` / MCCL P2P) + `torch_musa` `MemPool` integration, active-context-only synchronization (`muDevicePrimaryCtxGetState`), and `zero_async` clearing of dirty recycled `muMemCreate` pages on unbacked wake regions. Auto-hooked into `vllm.device_allocator.cumem` under `S5000_OPT_ENABLE=1`:
  - **Live `vLLM` `Qwen3-30B-A3B-FP8` `TP=2` (`CustomAllReduce` ON)**: **Level-1 sleep** frees **`98.62 GiB`** (`49.31 GiB/GPU`, wake **`1.04s`**); **Level-2 sleep** frees **`98.78 GiB`** (sleep `148 ms`, wake **`370 ms`**, weight reload `19.74s`) — **100% greedy token match**, **`0` MUSA Graph recaptures**, `0` VRAM / host-pinned leak (`TP=1`: frees `48.57 / 48.65 GiB`, wake `1.51s / 216 ms`, `0` recaptures).
- **S5000 Training Kernels & `VeOmni` Hooks (`kernels/train_ops/`, `s5000_opt/veomni_patch.py`)**:
  - **`fused_swiglu` (`fwd+bwd`)**: Overflow-safe MUSA C++ autograd kernel beating both eager and `torch.compile` across aligned (`4096×4096`: **`1.30×–1.70×`**) and unaligned (`1025×1537`: **`1.09×–1.16×`**) BF16/FP16/FP32 shapes.
  - **`fused_vision_rope_3d` (`fwd+bwd`)**: 128-bit vectorized `Pack8`/`float4` MUSA kernel supporting non-contiguous `Qwen3-VL` / `Qwen3.5` `qkv.unbind()` views directly (**`3.98×–5.82×` vs eager**, and **up to `1.25×` faster than `VeOmni` `muDNN`**).
  - **`musa_moe_grouped_gemm` (`fwd+bwd`)**: `MATE` MUBIN grouped GEMM autograd op with GPU-resident expert token counts (zero CPU sync, empty-expert safe): **`2.08×–2.55×` `fwd+bwd` speedup vs eager** (`4.2×–10.7×` faster than `torch._grouped_mm` on raw primitives).

### 6. Track 6: Pure MUSA C++ + LLVM IR Core Training GEMM & Attention Kernels (`kernels/bf16_gemm/`, `kernels/fp8_gemm/`, `kernels/fa256_bwd/`, `kernels/bsa_mp31/`)
Zero-`.mubin` / zero-`muBLAS`-fallback / zero-Triton pure-source `mp_31` compute kernels built directly on MUTLASS/MuTe TME + SQMMA + MTGPU `llc` backend passes (all verified on single MTT S5000 with 128 MiB L2 flush and alternating A/B timing):
- **BF16 GEMM (`kernels/bf16_gemm/`)**: 19 TUs / 174 kernels (`0 B` spill across all kernels) covering `TN`/`NN`/`NT`, MoE small-M, LoRA skinny-N/short-K, arbitrary odd/non-16B-aligned shapes, and partition-camping-immune DP+Stream-K:
  - **Suite A (25 standard LLM/DiT shapes)**: geomean **`378.67 TF` (`97.99%` of official assembly**; 25/25 ≥ 95.1%, peak `404.52 TF` / `101.8%`).
  - **Suite B (17 extreme/MoE/LoRA/unaligned shapes)**: **17/17 PASS**, geomean **`235.14 TF` (`104.18%` of official assembly**; `odd_m3333_nt 134.6%`, `moe_m64_tn 129.5%`, `small_m512_nn 114.1%`).
  - **`8192×8192×16384` (TN/NN/NT 3-buffer)**: **9/9 beat official assembly (`101.0%–101.8%`)**.
- **Blockwise FP8 GEMM (`kernels/fp8_gemm/`)**: Both training granularities with **26/26 kernels strictly `0 B` spill & `0 B` static SMEM**:
  - **Mode A `(1, 128, 128)`** (Fwd `NT` + native transpose-free `dX NN` + fused in-kernel `alpha` eliminating `1e-16` underflow cliffs): **`714.8–732.8 TF`** (**`98.6%`** raw `mudnn`, **`113.1%–113.6%`** E2E including eliminated transpose & scaling).
  - **Mode B `(1, 1, 128)` Wgrad `dW`** (native `TN`/`NT`, FP32 `+=` `beta=1.0`, `beta=0.0`, BF16 RNE 16B `stcs_v4i32`, zero-TME unaligned fallback, `0 B` workspace): **`682.0–727.7 TF`** (**`119.2%–124.6%`** vs official `.mubin`; full 12-GEMM Transformer layer **`1.155×` E2E**).
- **`head_dim=256` FlashAttention Backward (`kernels/fa256_bwd/`)**: Pure MUSA C++ `BHSD`/`BSHD` zero-copy, Packed `Varlen`, exact FP32 `dQ` atomic, and **100% bit-exact deterministic dual-kernel** modes with one-line `patch_mate_d256_bwd()` hot-swap:
  - Peak **`289.07 TF`** (`69.6% @415.6T`, **`+74.9%`** vs `mate 0.2.5`); GQA Causal `16K` **`258.19 TF`** (**`+45.8%`**); deterministic up to **`225.61 TF`** (13/13 wins); `296/296` blocking verify + `250/250` async stress + `0` memcheck errors.
- **Block-Sparse Attention (`kernels/bsa_mp31/`)**: Standalone pure MUSA C++ FWD + BWD + GPU CSR/CSC metadata for block sizes `(128, 64)`, `(128, 128)`, and `(64, 64)` (`D=128`, `BF16`/`FP16`, MHA/GQA, Causal, arbitrary `valid_bits`):
  - `(128, 64)` FWD up to **`303.9 TF`** and zero-`k2q`-transpose 7-WarpSquad Q-Outer BWD up to **`330.7 TF`** (`79.6% @415.6T`); `(64, 64)` fine-grained F+B achieves **`1.24×–1.33×`** speedup over TileLang baselines.

---

## Repository Layout & Patches Index

| Path | Purpose |
| :--- | :--- |
| `s5000_opt/` | Opt-in `.pth` autoload bootstrap (`bootstrap.py`), `vLLM` (`vllm_patch.py`), `SGLang` (`sglang_patch.py`), `VeOmni` (`veomni_patch.py`), graph budgeter (`graph_budget.py`), and `s5000-opt doctor` / `profile` CLI (`doctor.py`, `profiler.py`, `cli.py`). |
| `kernels/moe_fusion/` | Custom `mp_31` MUSA C++ (`tvm_ffi`) kernels for FP8 SwiGLU block/colmajor quant, out-of-place Add+RMSNorm+FP8 quant, MoE weighted sum, Ballot-Argmax `topk_softmax`, `grouped_topk`, and single-CTA `moe_align_block_size`. |
| `kernels/musa_kvcacheio/` | Pure `extern "C"` multi-GPU PCIe Gen5 async KV DMA engine (Mode A/B/C) + `vLLM V1` & `SGLang` adapters. |
| `kernels/sglang_hicache/` | Native `mp_31` vectorized `SGLang` HiCache JIT kernels (`uint4/uint2/uint32_t` + `kDLExtDev` + RAII `MusaDeviceGuard`). |
| `kernels/musa_vmm/` | Native MUSA VMM `CuMemAllocator` (`muMemAddressReserve`/`Create`/`Map`/`SetAccess` + `MemPool` + `zero_async`) powering `vLLM` RL `sleep_mode`. |
| `kernels/train_ops/` | `mp_31` autograd kernels (`fused_swiglu`, `fused_vision_rope_3d` for non-contiguous `qkv.unbind()`, and `MATE` MUBIN `musa_moe_grouped_gemm`). |
| `kernels/bf16_gemm/` | Pure MUSA C++ + LLVM IR BF16 GEMM (19 TUs / 174 0-spill kernels, `TN`/`NN`/`NT`, MoE/LoRA/unaligned & DP+Stream-K). |
| `kernels/fp8_gemm/` | Pure MUSA C++ + LLVM IR Blockwise FP8 GEMM: Mode A `(1,128,128)` (`NT` + native `NN` + fused `alpha`) & Mode B `(1,1,128)` Wgrad `dW`. |
| `kernels/fa256_bwd/` | Pure MUSA C++ FlashAttention Backward (`head_dim=256`, zero-copy `BHSD`/`BSHD`, Packed `Varlen`, 100% bit-exact deterministic mode, `mate` hot-swap). |
| `kernels/bsa_mp31/` | Standalone pure MUSA C++ Block-Sparse Attention (`(128,64)`, `(128,128)`, `(64,64)`, Q-Outer fused BWD, GPU CSR/CSC builder). |
| `patches/0001..0005` | Upstream unified diffs: `0001` (`vllm-musa` `fuse_allreduce_rms`), `0002` (`vllm-musa` auto graph budget), `0003` (`MT-DeepEP` MUSA 5.2.0), `0004` (`SGLang` `mp_31` HiCache), `0005` (`Mooncake` MUSA 5.2.0 & offset/epoch-safe IPC). |
| `microbench/` & `benchmarks/` | Reproducible 1-GPU / 2-GPU / 8-GPU hardware roofline, MTLink/CAR, overlap, `MT-DeepEP`, `SGLang`+`Mooncake`, and VMM+Training benchmarks (`results/*.json`). |
| `tests/` | 7 `pytest` suites (179 tests across 1-GPU, 2-GPU P2P/IPC/VMM, and CPU-only fallback) executed by `scripts/verify_phase1.sh`. |

### Runtime Environment Knobs

| Variable | Default | Description |
| :--- | :---: | :--- |
| `S5000_OPT_ENABLE` | `0` | Set to `1` to activate all `s5000_opt` runtime hooks (`vLLM`, `SGLang`, `Mooncake`, VMM `sleep_mode`, `VeOmni`) automatically via `s5000_opt_autoload.pth`. |
| `S5000_OPT_VERBOSE` | `0` | Set to `1` to log activated patches and first-invocation kernel dispatches. |
| `S5000_MOONCAKE_PATH` | `third_party/Mooncake` | Optional override path to a rebuilt MUSA 5.2 `Mooncake` directory or `.whl`. |
| `S5000_BUILD_CACHE` | `~/.cache/s5000_opt` | Directory for out-of-tree `mcc` / `tvm_ffi` compiled `.so` artifacts (falls back to `/tmp` if `$HOME` is read-only). |
| `S5000_OPT_DISABLE_*` | `0` | Fine-grained opt-out flags: `GRAPH_BUDGET`, `MOE`, `DEEPGEMM_FUSION`, `POSTGRAD_FUSION`, `KVIO`, `SGLANG`, `VMM_SLEEP`, `VEOMNI`. |

---

## Verified Environment & Quick Start

Validated against **MUSA 5.2.0**, `torch 2.11.0.post2`, `torch_musa 2.11.0.post2+7896673`, `vllm 0.24.1.dev0` (`vllm-musa @ 2733b6f`), `sglang @ cf872e688`, `Mooncake @ cdb2fa05`, `VeOmni`, `mtshmem 3.1.7`, and `MooreThreads/MT-DeepEP @ ca030a0`.

```bash
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}

# 0. Editable install (installs opt-in s5000_opt_autoload.pth + s5000-opt CLI; zero PYTHONPATH needed!)
pip install --no-build-isolation --no-deps -e .

# 1. Inspect S5000 hardware/ABI readiness & run full 8-stage verification gate + benchmark summary
s5000-opt doctor
MUSA_VISIBLE_DEVICES=0 bash scripts/verify_phase1.sh
python scripts/summarize_results.py

# 2. Profile MUPTI device kernels (eager vs MUSA Graph replay) on any script
MUSA_VISIBLE_DEVICES=0 s5000-opt profile --top 20 -- your_script.py

# 3. (Optional) Build MUSA 5.2.0 MT-DeepEP & Mooncake Transfer Engine (auto-discovered under S5000_OPT_ENABLE=1)
git clone https://github.com/MooreThreads/MT-DeepEP.git third_party/MT-DeepEP
(
  cd third_party/MT-DeepEP && git checkout ca030a0 && \
  git apply ../../patches/0003-mt-deepep-musa52-build.patch && \
  NVSHMEM_DIR=/usr/local/mtshmem MUSA_ARCH=31 python setup.py build_ext --inplace
)
git clone https://github.com/kvcache-ai/Mooncake.git /tmp/mooncake-src
bash scripts/build_mooncake_musa52.sh /tmp/mooncake-src third_party/Mooncake/mooncake_install && rm -rf /tmp/mooncake-src

# 4. Serve vLLM (1-GPU, 8-GPU TP8+EP8, or RL Sleep-Mode) & SGLang HiCache with zero manual code edits
MUSA_VISIBLE_DEVICES=0 S5000_OPT_ENABLE=1 vllm serve /workspace/models/Qwen3-30B-A3B-FP8 \
  --tensor-parallel-size 1 --compilation-config '{"pass_config":{"fuse_norm_quant":true,"fuse_act_quant":true}}'

S5000_OPT_ENABLE=1 vllm serve /workspace/models/Qwen3-30B-A3B-FP8 \
  --tensor-parallel-size 2 --enable-sleep-mode

MUSA_VISIBLE_DEVICES=0 S5000_OPT_ENABLE=1 python3 -m sglang.launch_server \
  --model-path /workspace/models/Qwen3-30B-A3B-FP8 --tp 1 \
  --enable-hierarchical-cache --hicache-io-backend kernel --hicache-mem-layout layer_first
```

---

## Phase 2 Roadmap: Multi-Node Cluster (3.2 Tbps RoCEv2 + Disaggregated PD)

1. **Inter-Node Large-EP (EP16/EP32)** using rebuilt `MT-DeepEP` + RoCEv2 IBGDA (`nvshmem_transport_ibgda.so` rebuilt for MUSA 5.2.0) + online prefill/decode hybrid EP routing.
2. **Multi-Node Mooncake PD Disaggregation** over 8× 400Gbps ConnectX-7 RoCEv2 + `mt_peermem` GPUDirect RDMA.
