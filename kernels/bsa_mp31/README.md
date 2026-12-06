# `bsa_mp31` — MTT S5000 (MP31) 纯 MUSA C++ Block-Sparse Attention

面向摩尔线程 **MTT S5000 (`mp_31`)** 的独立纯 MUSA C++ (`mcc 5.2.0` + MUTLASS/MuTe TME + SQMMA + Warp Specialization) 块稀疏注意力（Block-Sparse Attention）算子库，**运行时零 TileLang、零 MATE 依赖**，支持完整前向、反向与稀疏路由元数据构建。

---

## 一、支持特性范围

- **硬件目标**：摩尔线程 MTT S5000 (`--offload-arch=mp_31`)
- **块尺寸（`(block_m, block_n)`）**：`(128, 64)`、`(128, 128)`、`(64, 64)`
- **头维度**：`D = 128`
- **数据类型**：`torch.bfloat16`、`torch.float16`（内部全程 FP32 online softmax 与 SQMMA FP32 累加）
- **注意力与路由模式**：
  - MHA 与 GQA（`H_q % H_kv == 0`），`causal = False / True`
  - 变长 CSR（`q2k_indptr` / `q2k_indices`）
  - cuDNN BSA / FastVideo 风格稠密块索引（`q2k_block_index` / `q2k_block_num`，反向自动在 GPU 上高速转置生成 `k2q`）
  - 布尔块掩码 `block_mask`、每块有效长度 `block_sizes`、以及任意逐 token 有效位图 `q_valid_bits` / `kv_valid_bits`

---

## 二、目录结构

```text
block_sparse_attention/
├── README.md
├── __init__.py
├── bsa_mp31/
│   ├── __init__.py
│   ├── api.py                        # PyTorch Autograd 封装与多格式路由适配
│   ├── jit_build.py                  # 自动探测 mcc / MUTLASS 与原子 SHA-256 本地缓存编译
│   └── csrc/
│       ├── bsa_common.muh
│       ├── bsa_meta.mu               # 128-col 向量化 CSR/CSC 构建与 q2k->k2q 自动转置核
│       ├── bsa_fwd_mp31.mu           # 动态原子工作队列前向引擎 (DYN_T2C2_K2V2)
│       ├── bsa_bwd_128x64_qouter.muh # (128,64)/(128,128) 896 线程 7-Squad Q-Outer 融合反向引擎
│       ├── bsa_bwd_128x64.muh        # KV-Outer 辅助反向模板
│       └── bsa_bwd_mp31.mu           # (64,64) 640 线程 5-Squad 融合 5-GEMM 反向引擎
├── test_bsa_mp31.py                  # 全块尺寸、GQA、Causal、空行/空块、逐位掩码与梯度对比单测
├── bench_fwd.py                      # 前向独立基准测试
├── bench_bwd.py                      # 反向独立基准测试
└── bench_e2e.py                      # PyTorch Autograd 前反向端到端基准测试
```

---

## 三、快速上手与验证

```bash
export MUSA_HOME=${MUSA_HOME:-/usr/local/musa} MKL_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1

# 1) 同步模式下运行完整前反向数值与边界单测
MUSA_LAUNCH_BLOCKING=1 python3 test_bsa_mp31.py

# 2) 运行端到端 Autograd (FWD + BWD) 性能基准
python3 bench_e2e.py
```

Python 调用示例：
```python
import torch
from kernels.bsa_mp31 import BSA, block_sparse_attention, fine_attention_bsa_mp31

# cuDNN BSA / FastVideo 风格通用块稀疏注意力（支持 (128, 64), (128, 128), (64, 64)）
out = block_sparse_attention(
    q, k, v,                      # [B, H_q/H_kv, S, 128], bf16 或 fp16
    q2k_block_index=q2k_idx,      # [B, H_q, N_q, max_sel] int32
    q2k_block_num=q2k_num,        # 可选 [B, H_q, N_q] int32
    block_size=(128, 64),
    causal=False,
)
```

---

## 四、核心架构与 MTT S5000 实测性能

参考峰值：BF16 标称峰值 **`500 TFLOPS`** | 同卡 `muBLAS` 实测峰值 **`415.59 TFLOPS`**。

### 1. 微架构亮点
- **前向（`bsa_fwd_mp31.mu`）**：Persistent 动态原子队列（`176 KiB` SMEM，1 CTA/MP），Producer/Consumer TME 与 SQMMA 深度重叠，流式非污染输出写回保护热 K/V 驻留 L2。
- **`(128, 64)` / `(128, 128)` 原生 Q-Outer 反向（`bsa_bwd_128x64_qouter.muh`）**：896 线程 7-WarpSquad（`192 KiB` SMEM，`136 regs/thread`，`0 B` spill），将 `Q` 与 `dO` 常驻 SMEM（`128 KiB`），每步仅通过硬件重排 TME 加载 `48 KiB` KV 块，**彻底省去 `k2q` 反向转置与任务展开开销**；配合 `__musa_lma_wait()` 硬件共享内存栅栏、128B 合并 `packed BF16x2` 原子累加（`__musa_atomic_add_bf32`）与 Burst-4 ALU 指令。
- **`(64, 64)` 细粒度反向（`bsa_bwd_mp31.mu`）**：640 线程 5-WarpSquad（`184 KiB` SMEM，`123 regs/thread`，`0 B` spill）融合 5-GEMM 引擎，支持动态 FIFO 队列负载均衡与 `BSA_MP31_BWD_DQ_FP32=1` 全精度 `dQ` 累加切换。

### 2. 通用 BSA 端到端实测（`B=1, H=24, D=128, BF16`, `BSA` + `out.backward`）

| 测试负载 | 块尺寸 | 活跃块数 | Forward | Backward (Autograd) |
| :--- | :---: | :---: | :--- | :--- |
| `S16384_dense` | `(128, 64)` | Dense (`k=256`) | `10.86 ms` (`303.9 TF`, `60.8%@500T / 73.1%@415.6T`) | **`24.94 ms` (`330.7 TF`, `66.1%@500T / 79.6%@415.6T`)** |
| `S43776_k96_clus` | `(128, 64)` | `k = 96` (clustered) | `11.47 ms` (`288.2 TF`, `57.6%@500T / 69.4%@415.6T`) | **`26.93 ms` (`306.9 TF`, `61.4%@500T / 73.8%@415.6T`)** |
| `S84736_k64_clus` | `(128, 64)` | `k = 64` (clustered) | `15.14 ms` (`281.7 TF`, `56.3%@500T / 67.8%@415.6T`) | **`36.50 ms` (`292.1 TF`, `58.4%@500T / 70.3%@415.6T`)** |
| `S43776_k48_clus` | `(128, 64)` | `k = 48` (clustered) | `6.21 ms` (`266.1 TF`, `53.2%@500T / 64.0%@415.6T`) | **`15.03 ms` (`274.9 TF`, `55.0%@500T / 66.1%@415.6T`)** |
| `S43776_k48_rand` | `(128, 64)` | `k = 48` (random) | `7.28 ms` (`227.1 TF`, `45.4%@500T / 54.6%@415.6T`) | **`17.15 ms` (`240.9 TF`, `48.2%@500T / 58.0%@415.6T`)** |
| `128x128_k24_rand` | `(128, 128)` | `k = 24` (random) | `7.46 ms` (`221.5 TF`, `44.3%@500T / 53.3%@415.6T`) | **`17.06 ms` (`242.1 TF`, `48.4%@500T / 58.3%@415.6T`)** |
| `64x64_k48_rand` | `(64, 64)` | `k = 48` (random) | `10.59 ms` (`156.1 TF`, `31.2%@500T / 37.6%@415.6T`) | `31.23 ms` (`132.3 TF`, `26.5%@500T / 31.8%@415.6T`) |

### 3. 长序列 `(64, 64)` 细粒度注意力端到端对比 TileLang 基线（`H=24, D=128, BF16`）

| 序列规模 | 阶段 | 纯 MUSA C++ (`bsa_mp31`) | TileLang 基线 | 加速比 |
| :--- | :--- | :--- | :--- | :---: |
| `S = 52,992` (`N = 828`) | Forward + Backward 合计 | **`36.60 ms` (`144.9 TF`)** | `45.35 ms` (`118.2 TF`) | **`1.24×`** |
| `S = 102,144` (`N = 1,596`) | Forward + Backward 合计 | **`68.08 ms` (`141.5 TF`)** | `90.23 ms` (`107.1 TF`) | **`1.33×`** |
