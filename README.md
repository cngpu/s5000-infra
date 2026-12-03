# s5000-infra: Dissecting & Optimizing Moore Threads MTT S5000 for Production LLM Inference

> **Blog write-up (EN / 中文 / Brief):** [ravenembodied-blog.chengpy23.workers.dev/posts/dissecting-mtt-s5000](https://ravenembodied-blog.chengpy23.workers.dev/posts/dissecting-mtt-s5000)

An open-source hardware characterization suite, custom MUSA `mp_31` kernel library, multi-GPU PCIe Gen5 async KV cache DMA engine, MUSA 5.2.0 `MT-DeepEP` bring-up, and zero-touch `vLLM-MUSA` runtime optimization toolkit for **Moore Threads MTT S5000 (`PH100` / 4th-gen MUSA "PingHu" `mp_31`)**.

---

## Hardware Profile (Measured on 8× MTT S5000 + 8× 400Gbps ConnectX-7 RoCEv2)

- **Compute & Memory**: `56 MPs`, `60.0 MB L2` (**`3,006.4 GB/s`**), `80 GiB VRAM` per GPU (`640 GiB`/node, **`1,334.8 GB/s`** effective / `1,600 GB/s` spec), BF16 GEMM **`379.4 TFLOPS`**, FP8 DeepGEMM **`694.5 TFLOPS`** (ridge point `M ≈ 256`).
- **Kernel Launch Cliff**: Eager **`16.04 μs/op`** vs MUSA Graph **`1.94 μs/op`** (**`8.27×`**).
- **MTLink `MT2` (14 links/GPU full-mesh)**:
  - Naive PyTorch `copy_` serializes at **`35.6 GB/s`** (even across 7 concurrent peer streams).
  - `MCCL All-to-All` reaches **`321.1 GB/s`** bi-dir (`160.6 GB/s` uni-dir); `MCCL AllReduce` reaches **`200.6 GB/s`** busbw.
  - `MusaJitCustomAllreduce` beats MCCL up to **`8.34×`** (`21.6 μs` vs `180.2 μs` at 512 KB), crossover at **`64 MB`**.
- **PCIe Gen5 x16 DMA**: **`56.05 GB/s`** H2D / **`56.79 GB/s`** D2H pinned bulk transfer with 2 independent copy engines (`1.0 TiB` host RAM).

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

### 0. Phase 1 Production `vLLM-MUSA` Fixes (`s5000_opt/`, `patches/0001..0002`, `microbench/`)
1. **MUSA Graph-Cap (`cap=1900`) Budget Planner (`s5000_opt/graph_budget.py`, `patches/0002`)**: Eliminates `torchada graph-exec rotation` on ≥37-layer models (`655s → 20s` capture, `-9.7 GiB` VRAM/GPU, `7.6×–29.5×` decode recovery), strictly enforcing `estimate_musa_graphs(...) <= safe_cap`. Automatically hooked onto `MUSAPlatformBase.apply_config_platform_defaults` when `S5000_OPT_ENABLE=1`.
2. **`fuse_allreduce_rms` FX Metadata Fix (`patches/0001` + runtime guard)**: Fixes `InductorError: KeyError: 'val'` in `vllm_musa/_inductor/musa_allreduce_rms_fusion.py` (`+2.1%–3.3%` steady-state gain), also auto-repaired at runtime when `S5000_OPT_ENABLE=1` on unpatched `vllm-musa`.
3. **Silent First-Prefill JIT Cliff Mitigator (`scripts/warmup_prefill_shapes.py`)**: Eliminates unlogged `18s–84s` cold prefill shape JIT spikes.

### 1. Track 1: Custom MUSA `mp_31` MoE & DeepGEMM Fusion Kernels (`kernels/moe_fusion/`, `s5000_opt/vllm_patch.py`)
Five hand-tuned MUSA C++ (`mcc --offload-arch=mp_31` + `tvm_ffi`) kernels compiled into an out-of-tree config-fingerprinted cache (`~/.cache/s5000_opt/moe_fusion`):
- **`fused_silu_mul_fp8_block_quant`** *(online-hooked for `vllm._custom_ops`, `colmajor` `use_ue8m0=False/True`, `fused_moe` at `M ≤ 256`, and `musa_silu_deepgemm_fp8_op`)*: **1.74×–19.53×** (`N=768`) up to **28.10×** (`N=2048`, `1,007.8 GB/s`) faster than `vllm::_C.silu_and_mul_per_block_quant`, **1.09×–1.18×** faster on `musa_silu_deepgemm_fp8_op`, and **1.38×–1.41×** lower eager latency than `vllm_musa` `jit_quant_v2` at `M ≤ 256` (while delegating `M > 256` to `jit_quant_v2`'s multi-row-tiled kernel, which leads by `1.28×–1.85×` inside MUSA Graphs at `M ≥ 512`). Bit-exact (`0` differing FP8 bytes & `0` differing FP32 scale bits across all 65,280 finite BF16 patterns, all 63,488 finite FP16 patterns, and `4096×1536` random FP16/BF16 sweeps vs both `vllm::_C` and Triton `colmajor` `ue8m0=False/True`; `0 / 42.5M` differing FP8 bytes on live 8×S5000 `Qwen3-30B-A3B-FP8` prefill; `results/07_real_full_arrms1_phase15.json` matches `results/07_real_full_decode_ar_rms_fused.json` across the first 52 greedy TP8+EP8 tokens before diverging at token 53, whereas repeated unpatched TP8+EP8 runs themselves diverge across runs—e.g. at token 5 between `07_real_full_arrms1_ctrl_warm.json` and `07_real_full_decode_ar_rms_fused.json`, and at token 54 across back-to-back single-prompt audit runs).
- **`fused_moe_weighted_sum`** *(online-hooked for `maybe_fast_moe_sum`; weighted mode available via Python API)*: **2.78×–3.02×** vs weighted `torch.sum` (up to `1,822.8 GB/s`), **1.14×–1.15×** faster than `vllm_musa` fast sum.
- **`fused_add_rmsnorm_fp8_group_quant`** *(online-hooked for `musa_fused_add_rms_deepgemm_fp8_op` across all `H % 128 == 0`)*: Single-pass register-resident Add+RMSNorm+1×128 FP8 quant: **1.50×–1.81×** vs `vllm_musa` JIT norm+quant (**1.75×–4.04×** vs `_C`), accelerating `musa_fused_add_rms_deepgemm_fp8_op` by **3.70×–3.98×** on `H=2048/7168` and **1.11×–1.14×** on `H=4096`.
- **`fused_topk_softmax_renorm` & `fused_topk_renorm_align`**: Generalized warp/subwarp Ballot-Argmax Top-K supporting **`E ∈ {8, 16, 32, 64, 128, 256}` and `K ∈ {1, 2, 4, 6, 8}`** (`-inf`/`NaN` mask-safe, online-hooked for `topk_softmax`), plus single-CTA fused `moe_align_block_size` (`E=128, K=8`, **1.62×–1.86×** Graph) via library API.
- **`fused_grouped_topk`** *(online-hooked for `grouped_topk`)*: MUSA-Graph-safe group-limited routing (`E ∈ {128, 256}`, `sigmoid`/`softmax`, optional `correction_bias`, `routed_scaling_factor`) for DeepSeek-V3/R1 and Qwen3.5 MoE.
- **Combined 48L MoE Glue Projection (`results/track1_moe_fusion.json`)**: **1.89×** at `BS=8` (`-1.69 ms/step`), **2.56×** at `BS=32` (`-2.90 ms/step`), **4.23×** at `BS=128` (`-7.05 ms/step`).

### 2. Track 2: `musa_kvcacheio` — Multi-GPU Async Hierarchical KV Cache DMA Engine (`kernels/musa_kvcacheio/`)
Pure `extern "C"` ABI MUSA C++ library with RAII per-device guards, stream-synchronized `StagingPool` / 4-slot `StagingSlotPool`, and multi-GPU thread-safe `HostThreadPool`:
- **Mode B (`uint4` GPU Gather/Scatter + Single 56 GB/s Bulk PCIe DMA, `results/track2_kvcacheio.json`)**: On `qwen3_tp8_hkv1` (`16 KB` page) `host_contig_gpu_scattered` transfers, reaches **46.8–51.8 GB/s** (**8.99×–10.17×** vs coalesced C++ DMA, **27.1×–30.1×** vs naive Python) across `512–2,048` blocks (`28.9–51.8 GB/s`, `5.98×–10.17×` vs coalesced, `16.9×–30.1×` vs naive across the full `64–2,048` block sweep; up to **52.2 GB/s** on `128 KB` `qwen3_tp1_hkv4` pages).
- **Live `vLLM 0.24.1` `OffloadingConnector` Auto-Hook (`s5000_opt/vllm_patch.py`)**: Accelerates `SingleDirectionOffloadingHandler` on `<256 KB` per-layer unpadded KV blocks by **`12.9×–18.3×`** D2H (`1.81 → 23.3–33.2 GB/s`) and **`4.28×–4.30×`** H2D (`7.95 → 34.0–34.3 GB/s`), while safely delegating `≥256 KB` cross-layer FA3 blocks (`1.5 MB`) and padded hybrid-attention KV groups to native vLLM transfer.
- **Mode C (`AsyncLayerwiseKVPrefetcher` Library API & 48L Benchmark)**: Demonstrates `86.7%–100%` DMA-compute overlap (`6.53×–23.20×` TTFT speedup vs full prefill recompute on 16K–64K context with 2-slot ping-pong staging).
- Includes SGLang-compatible `transfer_kv_per_layer` / `transfer_kv_all_layer` & `MusaKVOffloadingHandler`.

### 3. Track 3: `MT-DeepEP` MUSA 5.2.0 Bring-Up, 8-GPU EP8 & SM-Disjoint Overlap (`patches/0003`, `benchmarks/track3_deepep/`)
Rebuilt `MooreThreads/MT-DeepEP` (`ca030a0`) against MUSA 5.2.0 (`libmusart.so.5`) + static `mtshmem 3.1.7` (`patches/0003-mt-deepep-musa52-build.patch`):
- **Official Test Suites**: **24/24 PASS** (`test_intranode.py`) + **16/16 PASS** (`test_low_latency.py`), plus auto path/env resolution under `S5000_OPT_ENABLE=1` (`microbench/08_vllm_deepep_smoke.py` with `all2all_backend="deepep_low_latency"`).
- **8×S5000 Full-Mesh EP8 Benchmark (`results/track3_ep8_fullnode.json`)**:
  - **Decode Low-Latency (`T=1..128`)**: `MT-DeepEP LL` hits **`24.7–64.6 μs`** combine & **`31.7–48.5 μs`** dispatch (`H=2048`), beating 8-GPU MCCL All-to-All by **`1.70×–2.67×`** (`H=7168`: **`1.43×–2.08×`**).
  - **Prefill Large-Batch (`T=512..2048`)**: `MCCL All-to-All` (`341–417 μs` at `H=2048, T=2048`) outperforms 20-SM `MT-DeepEP Normal` (`764–777 μs`).
- **SM-Disjoint Compute-Comm Overlap**: `Triton Persistent GEMM (40 SMs)` + `MT-DeepEP Normal_CombBF16 (16 SMs)` achieves **`+87.4%` overlap (`1.50×`, `1495.5 → 994.0 μs`)**, overcoming stock `deep_gemm`'s 56-MP saturation (`-96.6%`).

---

## Verified Environment & Quick Start

Validated against **MUSA 5.2.0**, `torch 2.11.0.post2`, `torch_musa 2.11.0.post2+7896673`, `vllm 0.24.1.dev0` (`vllm-musa @ 2733b6f`), `mtshmem 3.1.7`, and `MooreThreads/MT-DeepEP @ ca030a0`.

```bash
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}

# 0. Editable install (installs opt-in s5000_opt_autoload.pth; zero PYTHONPATH boilerplate needed!)
pip install --no-build-isolation --no-deps -e .

# 1. Run full non-mutating verification suite (patches, graph_budget, single/multi-GPU DMA, MoE kernels, runtime hooks)
bash scripts/verify_phase1.sh
python scripts/summarize_results.py

# 2. (Optional) Rebuild Track 3 MT-DeepEP for MUSA 5.2.0 & run 8-GPU EP8 benchmark + vLLM DeepEP LL smoke
git clone https://github.com/MooreThreads/MT-DeepEP.git third_party/MT-DeepEP
(
  cd third_party/MT-DeepEP && git checkout ca030a0 && \
  git apply ../../patches/0003-mt-deepep-musa52-build.patch && \
  NVSHMEM_DIR=/usr/local/mtshmem MUSA_ARCH=31 python setup.py build_ext --inplace
)
torchrun --nproc_per_node=8 benchmarks/track3_deepep/bench_ep8_fullnode.py
S5000_OPT_ENABLE=1 S5000_MODEL_PATH=/path/to/Qwen3-30B-A3B-FP8 python microbench/08_vllm_deepep_smoke.py

# 3. Serve or benchmark any vLLM-MUSA workload with Phase 1 + Track 1 + Track 2 active automatically
S5000_OPT_ENABLE=1 S5000_MODEL_PATH=/path/to/Qwen3-30B-A3B-FP8 \
  python microbench/07_real_qwen3_ablation.py --tag phase15 --fuse-ar-rms --full-decode-only
```

---

## Phase 2 Roadmap: Multi-Node Cluster (3.2 Tbps RoCEv2 + Mooncake PD)

1. **Inter-Node Large-EP (EP16/EP32)** using rebuilt `MT-DeepEP` + RoCEv2 IBGDA (`nvshmem_transport_ibgda.so` rebuilt for MUSA 5.2.0) + online prefill/decode hybrid EP routing.
2. **Mooncake Cross-Node RDMA KV Transfer & PD Disaggregation** layered on `musa_kvcacheio`'s async DMA abstraction.
