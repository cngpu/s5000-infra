# `fa256_bwd_mp31` — MTT S5000 (MP31) 纯 MUSA C++ FlashAttention Backward (`head_dim = 256`)

面向摩尔线程 **MTT S5000 (MP31)** 的纯 MUSA C++ (`mcc 5.2.0 --offload-arch=mp_31`) FlashAttention 反向 (`head_dim = 256`) 实现。基于 **MUTLASS / MuTe TME + SQMMA + MP31 硬件原语** 编写，**反向运行时零 TileLang / Triton / MATE 依赖**，可独立调用，也可通过一行接口直接热替换 `mate.flash_attn_varlen_func` 的 `d=256` 反向，与 MATE 现有的 MUSA C++ (`mutlass`) `d=256` 前向组成完整的高吞吐端到端方案。

---

## 一、核心指标摘要（单卡 MTT S5000，BF16）

MFU 均采用双口径标注：`@500T`（标称 BF16 理论峰值 `500.0 TFLOPS`）/ `@415.59T`（同卡实测 BF16 GEMM 硅片峰值 `415.59 TFLOPS`），基线为 `mate 0.2.5`（TileLang BWD）。

- **Non-Causal 峰值（MHA `1×16×16384`）**：**`289.07 TFLOPS`**（`57.8% @500T / 69.6% @415.59T`），较 MATE 0.2.5 提升 **`+74.9%`**；精确 FP32 原子加模式下亦达 **`287.10 TFLOPS`**（`69.1% @415.59T`）。
- **GQA Causal 长序列（Qwen3.5-9B 同构 `Hq=16, Hkv=4`）**：
  - `S=16384`：BSHD **`258.19 TFLOPS`**（`51.6% @500T / 62.1% @415.59T`，较 MATE **`+45.8%`**）/ BHSD **`254.30 TFLOPS`**。
  - `S=8192`：BHSD **`230.46 TFLOPS`**（`46.1% @500T / 55.5% @415.59T`，较 MATE **`+42.5%`**）/ BSHD **`225.48 TFLOPS`**。
- **100% 比特级确定性双核（`deterministic=True`，零原子加）**：最高 **`225.61 TFLOPS`**（`54.3% @415.59T`），固定长 **13/13** 全胜 MATE 0.2.5 deterministic（最高 **`+35.0%`**）。
- **Packed Varlen**：5/5 全胜 MATE 0.2.5 nondet，最高 **`224.19 TFLOPS`**（`53.9% @415.59T`，较 MATE **`+36.9%`**）。
- **端到端 Forward + Backward（MATE C++ FWD + 本纯 MUSA C++ BWD）**：nondet 与 det **10/10** 全胜 MATE 0.2.5，最高提速 **`+32.6%`**，整条 F+B 达 **`265.42 TFLOPS`**（`63.9% @415.59T`）。
- **全量质量门禁**：`296/296` 同步验收通过（`MUSA_LAUNCH_BLOCKING=1`）、`250/250` 异步压测零死锁零 NaN、`mt-compute-sanitizer 1.1.1 --tool memcheck` 72 次模板核发射 **`0 error`**、全系对齐主干 kernel **`0B` 局部栈溢出**。

---

## 二、目录结构

```text
fa256_bwd_mp31/
├── README.md                    # 本文档
├── __init__.py                  # 包导出入口
├── fa256_bwd_mp31.py            # 按需 JIT 编译封装、Python/Autograd API 与 MATE 热替换接口
├── csrc/
│   ├── fa256_bwd_common.muh     # 公共类型、TME/SQMMA 工具、preprocess / finalize / GQA reduce 辅助核
│   ├── fa256_bwd_a3.mu          # 高性能单核（BHSD/BSHD 零拷贝，packed 2x16b 与 exact FP32 atomic）
│   ├── fa256_bwd_det.mu         # 100% 比特级确定性双核（split_dkdv + RF-prefetched split_dq，零原子加）
│   └── fa256_bwd_varlen.mu      # Packed Varlen 单核（高性能）与双核（确定性）实现
├── test_verify_and_stress.py    # 296 项正确性/确定性/Autograd 验证、异步压测与 memcheck 入口
├── bench_all.py                 # 固定长 BHSD/BSHD、Varlen 与 E2E F+B 双口径基准测试脚本
└── benchmark_results.json       # MTT S5000 实测原始 JSON 数据
```

---

## 三、核心架构与 MP31 / `mcc 5.2.0` 关键优化说明

### 1. 高性能单核架构（`fa256_bwd_a3.mu`，默认模式）
- **512 线程 Warp-Specialized 流水线**（`1×Producer + 3×Consumer`，192 KiB 共享内存）：每块沿 KV=128 驻留 `K/V`，一次遍历完成 `dK`、`dV` 与 `dQ` 全量计算。`MSYS 1.8.1` 实测主 kernel 占整个反向耗时 **`97.3%`**，`MP Active = 99.73%`。
- **原生 3D 批处理 TME 零拷贝**：同时支持 `BHSD` 与 `BSHD` 布局，无需外层 `.transpose().contiguous()`。
- **双精度档位 `dQ` 累加**：
  - `exact_fp32_atomic=False`（默认）：`packed 2×BF16/FP16` 原子加（吞吐最高，`rel_l2 ≤ 0.0044`）。
  - `exact_fp32_atomic=True`：全精度 FP32 `atomicAdd` 累加再规约回 BF16/FP16（Non-Causal 仍达 `287.10 TFLOPS`，精度更贴近 FP32 参考）。

### 2. 100% 比特级确定性双核（`fa256_bwd_det.mu`，`deterministic=True`）
- 拆分为 `split_dkdv_a3_kernel`（无原子加直出 `dK`/`dV`）与 `split_dq_a3_kernel`（无原子加直出 `dQ`），同输入重复执行满足 `torch.equal` 逐比特一致。
- `split_dq` 采用 **1-Warp 纯 TME Producer + 寄存器预取对称 `WS2`/`WS3`**：在 `C0` 计算期间直接将 L2 热的 `K0`/`K1` 预取到 `uint4 kv_reg[8]`，不额外占用共享内存且消除跨 Warp 竞争，仅用 **`192 regs/thread`**、`0B` 局部栈溢出。

### 3. `mcc 5.2.0` 寄存器溢出悬崖与反 LICM 屏障（供编译器团队参考）
- 通过解析编译后 fatbin `.note` msgpack 元数据（`.private_memory_size`）并结合 `MCU 1.3.1`（`L1 Cache Throughput` 与 `Hit Rate`）发现：
  - 在 `BSHD causal` 与 `Varlen` 内核中，LLVM LICM 会将标量 batch/head 坐标解包外提到主循环之前，导致活跃寄存器恰好越过 MP31 `240`-reg 上限，触发 **`256B/thread`** 局部栈溢出（整块 64-float SQMMA 累加器被溢出到 local memory）。
  - 若在循环内直接用整数除法重算坐标可消除溢出，但除法延迟会拖慢 TME 发射。
  - **最终解法**：将 `(b_idx << 16) | (h_kv << 8) | h_q` 打包为单个 `uint32_t packed_bh`，在循环内与零值哨兵做单周期异或（`packed_bh ^ uint32_t(licm_z)`）以阻断 LICM 误外提；同时为 Varlen 增加零 ABI 破坏的 `IsAligned` 快速路径。
  - **实测效果**：所有对齐主干核（固定长 BHSD/BSHD、DET、Varlen）全部降至 **`.private_memory_size = 0B`**；`BSHD causal`（`1×16×4096`）单核耗时由 `2.69 ms` 降至 **`1.95 ms`**（`L1 Thru 20.30% → 10.02%`，`L1 Hit 64.40% → 84.66%`），长序列 `BSHD GQA causal` 提升 **`+48%`**，Varlen 提升 **`+67% ~ +81%`**。

### 4. 编译参数说明
本包按需通过 `/usr/local/musa/bin/mcc` 编译为共享库，并启用实测安全有效的后端优化参数（`BURST_MUT128`）：
```text
-std=c++17 -fPIC -shared --offload-arch=mp_31 -Od3 -O2 -DNDEBUG
-fmusa-flush-denormals-to-zero -fno-strict-aliasing -fno-signed-zeros
-mllvm -mtgpu-alloc-shared-memory-from-zero=1
-mllvm -mtgpu-combine-instr-with-burst=1
-mllvm -mtgpu-enable-load-hidden=1
-mllvm -mtgpu-enable-int-hidden=1
-mllvm -mtgpu-enable-ldlms-opt=1
-mllvm -mtgpu-load-cluster-mutation=1
-mllvm -mtgpu-combine-fop-instr=1
-mllvm --num-dwords-of-load-in-mutation=128
```
> 注：实测 `-mtgpu-control-flow-mode=0` 在多 Warp-Specialized 屏障核上会引入控制流异常，已严格禁用。

---

## 四、环境要求与快速上手

### 环境依赖
- **硬件**：摩尔线程 MTT S5000 (MP31)
- **软件栈**（已验证版本）：MUSA Toolkit / `mcc 5.2.0`、`torch 2.9.1` + `torch_musa`、MUTLASS/MuTe 头文件（自动从已安装的 `mate` / `tilelang` / `/usr/local/musa/include` 探测，也可通过 `FA256_MUTLASS_INCLUDE` 手动指定）。
- **推荐运行时环境变量**：
  ```bash
  export MKL_NUM_THREADS=1
  export TORCH_COMPILE_DISABLE=1
  export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
  ```
- **可选配置**：
  - `FA256_BWD_CACHE_DIR`：JIT `.so` 编译缓存目录，默认节点本地 `/tmp/fa256_bwd_mp31_cache_<uid>`（多机环境下请保持在节点本地目录，避免共享文件系统锁/缓存冲突）。
  - `FA256_MUTLASS_INCLUDE`：手动指定 MUTLASS/MuTe `include/` 路径（需包含 `mute/arch/mma_mp31_sqmma.hpp`）。
  - `FA256_MCC_BIN`：指定 `mcc` 路径（默认 `/usr/local/musa/bin/mcc`）。

### Python 调用示例

```python
import torch
import torch_musa
from fa256_bwd_mp31 import (
    warmup_compile,
    flash_attn_bwd_d256,
    flash_attn_varlen_bwd_d256,
    flash_attn_d256_func,
    flash_attn_d256_varlen_func,
    patch_mate_d256_bwd,
    unpatch_mate_d256_bwd,
)

# 1) 可选：并行预编译 3 个 MUSA C++ 共享库到节点本地 /tmp 缓存
warmup_compile()

# 2) 直接调用固定长反向（支持 layout="bhsd" 或 "bshd"，BF16/FP16，MHA/GQA）
dq, dk, dv = flash_attn_bwd_d256(
    q, k, v, out, dout, softmax_lse,
    causal=True,
    deterministic=False,      # True 切换 100% 比特级确定性双核（零原子加）
    exact_fp32_atomic=False,  # True 切换精确 FP32 dQ 原子加
    layout="bhsd",
)

# 3) 直接调用 Packed Varlen 反向（支持非对齐长度与空序列）
dq, dk, dv = flash_attn_varlen_bwd_d256(
    q_pack, k_pack, v_pack, out_pack, dout_pack, lse_pack,
    cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    causal=True,
    deterministic=False,
)

# 4) 一行热替换 MATE 的 D=256 反向（同时接管 4D BSHD 与 3D Varlen，保留 MATE FWD）
patch_mate_d256_bwd()
# ... 后续调用 mate.flash_attn_varlen_func(...) 将自动走「MATE C++ FWD + 本纯 MUSA C++ BWD」 ...
unpatch_mate_d256_bwd()
```

---

## 五、一键复现验证、内存检查与性能基准

进入解压后的 `fa256_bwd_mp31/` 目录执行：

```bash
# 1) 296 项全量同步正确性 + 比特级确定性 + Autograd/MATE 热替换验证
MUSA_LAUNCH_BLOCKING=1 python3 test_verify_and_stress.py --mode verify

# 2) 250 轮高并发异步压测（验证无死锁、无 NaN）
python3 test_verify_and_stress.py --mode stress --iters 250

# 3) mt-compute-sanitizer 全模板内存安全检查（72 次核发射）
mt-compute-sanitizer --tool memcheck python3 test_verify_and_stress.py --mode memcheck

# 4) 全套双口径基准对比（需环境已安装 mate，结果默认写入当前目录 benchmark_results.json）
python3 bench_all.py
```

---

## 六、完整实测数据（MTT S5000，`mcc 5.2.0`，对比 `mate 0.2.5`）

原始数据保存在包内 `benchmark_results.json`。

### 1. 固定长 BF16 反向（BWD-Only，单位：TFLOPS）

| 形状 (`B×Hq(Hkv)×S`) | PyTorch SDPA | MATE 0.2.5 nd | MATE 0.2.5 det | **Ours BHSD (pk1)** | **Ours BSHD (pk1)** | **Ours F32 (BHSD)** | **Ours DET (BHSD)** | BHSD vs MATE nd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MHA_S2048_nc` (`4×8×2048`) | 85.79 | 138.93 | 155.02 | **216.35** (`43.3% / 52.1%`) | **210.45** | 216.08 | 178.59 | **+55.7%** |
| `MHA_S2048_c` (`4×8×2048`) | 46.04 | 119.87 | 93.96 | **155.05** (`31.0% / 37.3%`) | **154.30** | 134.79 | 113.21 | **+29.3%** |
| `MHA_S4096_nc` (`2×8×4096`) | 98.25 | 160.22 | 179.12 | **254.05** (`50.8% / 61.1%`) | **238.17** | 248.51 | 197.78 | **+58.6%** |
| `MHA_S4096_c` (`2×8×4096`) | 49.56 | 151.91 | 120.46 | **185.20** (`37.0% / 44.6%`) | **188.17** | 170.92 | 134.08 | **+21.9%** |
| `MHA_S8192_nc` (`1×8×8192`) | 101.73 | 169.49 | 193.35 | **273.93** (`54.8% / 65.9%`) | **256.61** | 267.14 | 207.28 | **+61.6%** |
| `MHA_S8192_c` (`1×8×8192`) | 51.09 | 167.96 | 113.95 | **212.54** (`42.5% / 51.1%`) | **221.70** | 194.92 | 148.49 | **+26.5%** |
| `MHA_S16384_nc_H8` (`1×8×16384`) | 104.98 | 171.82 | 206.85 | **286.47** (`57.3% / 68.9%`) | **247.17** | 278.16 | 221.11 | **+66.7%** |
| `MHA_S16384_c_H8` (`1×8×16384`) | 52.86 | 177.38 | 159.33 | **248.30** (`49.7% / 59.7%`) | **252.74** | 228.24 | 167.93 | **+40.0%** |
| `MHA_S16384_nc_H16` (`1×16×16384`) | OOM | 165.26 | 211.68 | **289.07** (`57.8% / 69.6%`) | **231.36** | **287.10** (`69.1%`) | **225.61** (`54.3%`) | **+74.9%** |
| `MHA_S16384_c_H16` (`1×16×16384`) | OOM | 181.76 | 162.01 | **251.18** (`50.2% / 60.4%`) | **241.48** | 226.81 | 171.31 | **+38.2%** |
| `GQA_S4096_c` (`2×16(4)×4096`) | 49.78 | 134.61 | 113.77 | **203.67** (`40.7% / 49.0%`) | **196.03** | 182.80 | 146.92 | **+51.3%** |
| `GQA_S8192_c` (`1×16(4)×8192`) | 51.43 | 161.76 | 133.39 | **230.46** (`46.1% / 55.5%`) | **225.48** | 194.37 | 168.18 | **+42.5%** |
| `GQA_S16384_c` (`1×16(4)×16384`) | OOM | 177.04 | 158.10 | **254.30** (`50.9% / 61.2%`) | **258.19** (`62.1%`) | 230.27 | 178.73 | **+43.6%** (BSHD **+45.8%**) |

> FP16 抽检：`MHA_S16384_nc_H16` 达 **`283.03 TFLOPS`**（`56.6% / 68.1%`），DET **`218.50 TFLOPS`**；`GQA_S16384_c` 达 **`243.09 TFLOPS`**（`48.6% / 58.5%`），DET **`178.63 TFLOPS`**。

### 2. Packed Varlen BF16 反向（BWD-Only，单位：TFLOPS）

| Varlen 用例 | MATE 0.2.5 nd | MATE 0.2.5 det | **Ours pk1** | **Ours F32** | **Ours DET** | pk1 vs MATE nd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `VL_4x4096_MHA_nc` | 162.85 | 189.81 | **222.92** (`44.6% / 53.6%`) | **224.19** (`53.9%`) | 166.27 | **+36.9%** |
| `VL_4x4096_MHA_c` | 153.04 | 129.43 | **177.51** (`35.5% / 42.7%`) | 158.21 | **137.56** | **+16.0%** |
| `VL_4x4096_GQA_c` | 137.83 | 117.38 | **185.33** (`37.1% / 44.6%`) | 163.96 | **147.44** | **+34.5%** |
| `VL_mixed15k_MHA_c` (`[1k,2k,4k,8k]`) | 158.80 | 96.38 | **166.22** (`33.2% / 40.0%`) | 146.71 | **134.18** | **+4.7%** |
| `VL_mixed15k_GQA_c` (`[1k,2k,4k,8k]`) | 149.40 | 95.00 | **177.15** (`35.4% / 42.6%`) | 153.91 | **139.91** | **+18.6%** |

### 3. 端到端 Forward + Backward（BF16 BSHD，MATE C++ FWD + 各自 BWD）

| 端到端形状 | MATE nd (ms) | **Ours nd (ms)** | nd 提速 | **Ours nd TF (`@500T / @415.6T`)** | MATE det (ms) | **Ours det (ms)** | det 提速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E2E_MHA_S8192_nc` | 9.661 | **7.283** | **+32.6%** | **264.19** (`52.8% / 63.6%`) | 8.768 | **8.620** | **+1.7%** |
| `E2E_MHA_S8192_c` | 5.318 | **4.397** | **+20.9%** | **218.79** (`43.8% / 52.6%`) | 7.117 | **5.698** | **+24.9%** |
| `E2E_MHA_S16384_nc` | 78.303 | **60.176** | **+30.1%** | **255.80** (`51.2% / 61.6%`) | 65.056 | **64.497** | **+0.9%** |
| `E2E_MHA_S16384_c` | 38.149 | **30.544** | **+24.9%** | **251.98** (`50.4% / 60.6%`) | 42.217 | **39.578** | **+6.7%** |
| `E2E_GQA_S16384_c` | 38.442 | **28.998** | **+32.6%** | **265.42** (`53.1% / 63.9%`) | 42.249 | **37.681** | **+12.1%** |

---

## 七、验证与硬件画像（`MSYS 1.8.1` + `MCU 1.3.1` + `mt-compute-sanitizer 1.1.1`）

- **同步正确性（`MUSA_LAUNCH_BLOCKING=1`）**：**`296 / 296 PASS`**（Fixed BHSD+BSHD `216/216`、Packed Varlen `48/48`、Bit-Exact Determinism `12/12`、Autograd & MATE 热替换 `20/20`），相对 FP32 参考最大 `rel_l2`：`dQ ≤ 0.00436`、`dK ≤ 0.00304`、`dV ≤ 0.00299`。
- **异步压测**：**`250 / 250 PASS`**（`4.99 s`，零死锁、零 NaN/Inf）。
- **内存安全检查（`mt-compute-sanitizer --tool memcheck`）**：覆盖 Fixed BHSD/BSHD（对齐与非对齐）及 Varlen（混合变长与空序列）、BF16/FP16、MHA/GQA、Causal/NC 与全部三模式共 72 次发射，**`ERROR SUMMARY: 0 error`**。
- **硬件计数器实测**：
  - `fa256_bwd_a3_kernel` (`BHSD nc 1×16×8192`)：主核占反向 GPU 时间 `97.3%`，`MP Active = 99.73%`，`L1 Hit = 95.35%`，`L2 Hit = 79.17%`，`DDR = 3.63% (55.78 GB/s)`，`240 regs/thread`，`0B` spill。
  - `fa256_bwd_a3_kernel` (`BSHD causal 1×16×4096`)：`Duration = 1.95 ms`，`L1 Thru = 10.02%`，`L1 Hit = 84.66%`，`240 regs/thread`，`0B` spill。
  - `fa256_bwd_varlen_a3_kernel` (`4×4096 MHA nc`)：`Duration = 6.25 ms`，`L1 Thru = 10.72%`，`L1 Hit = 91.53%`，`L2 Hit = 80.27%`，`DDR = 6.31% (96.96 GB/s)`，`240 regs/thread`，`0B` spill。
  - `split_dkdv_a3_kernel` / `split_dq_a3_kernel` (`1×16×8192 nc`)：`MP Active = 99.73% / 99.53%`，`DDR = 2.70% / 2.81%`，`240 / 192 regs/thread`，均 `0B` spill。

---

## 八、当前支持范围与边界

- **已支持**：`head_dim == 256`、`BF16` / `FP16`、MHA 与 GQA（`H_q % H_kv == 0`）、全注意力与因果注意力（含 `S_q != S_kv` 右下对齐因果偏移）、Fixed `BHSD` / `BSHD`（均零拷贝）及 Packed `Varlen`（含非对齐长度与空序列）。
- **暂不支持（热替换模式下会自动回退原实现）**：sliding window（局部窗口）、`softcap != 0`、`seqused_q/k`、dropout、ALiBi、FP8 以及非 `256` 的 head_dim。
- **模式选型建议**：
  - 追求极致训练吞吐：默认 `deterministic=False, exact_fp32_atomic=False`（`packed 2×16b` atomic）。
  - 要求 dQ 累加完全 FP32 精度：`deterministic=False, exact_fp32_atomic=True`。
  - 要求严格复现（逐比特一致）：`deterministic=True`（零原子加双核）。
