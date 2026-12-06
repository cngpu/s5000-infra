# `fp8_gemm` — MTT S5000 (MP31) 纯 MUSA C++ + LLVM IR Blockwise FP8 GEMM

面向摩尔线程 **MTT S5000 (`mp_31`, MUSA 5.2.0)** 的纯 MUSA C++ + LLVM IR (`llc` MP31 后端) 块级缩放（Blockwise Scaling）FP8 (`E4M3`) GEMM 实现，完整覆盖大模型端到端 FP8 训练所需的两种量化粒度：

- **Mode A `(1, 128, 128)`**（`fp8_blockwise_mode_a.mu` → `build/libfp8_mode_a.so`）：激活按 token `1×128` 缩放、权重按块 `128×128` 缩放。支持前向 `NT` 与反向激活梯度 **`dX` 原生 `NN`**（免除离线权重转置显存/带宽开销），并内置核内 `alpha` 融合（消除官方 `mudnn` 在 `1e-16` 缩放量级下的下溢断崖与核外 `mul_` 开销）。
- **Mode B `(1, 1, 128)`**（`fp8_blockwise_mode_b.mu` → `build/libfp8_mode_b.so`）：双输入沿 `K` 维 `1×128` 缩放，专用于反向权重梯度 **Wgrad `dW`**。原生支持 `TN` / `NT`、**FP32 原位累加（`beta = 1.0, +=`）**、`beta = 0.0`、任意 `alpha/beta`、BF16 RNE 16B 流式写回（`stcs_v4i32`），以及任意非对齐 `M, N` 的零 TME 兜底核（`0 B` 额外 workspace 显存）。

**硬性保证**：
- **零外部闭源核依赖**：不链接、不调用任何 `.mubin`、`mudnn`、`muBLAS`、`muBLASLt`、`MATE` 或 `Triton` GEMM（经 `ldd`、`nm -D` 与 `MSYS 1.8.1` 验证）。
- **26 / 26 个内核严格 `spill_B = 0` 且 `smem_B = 0`**（在 `build.sh` 构建期强制校验）。

---

## 一、快速构建与全量验证

```bash
export MUSA_HOME=${MUSA_HOME:-/usr/local/musa} MKL_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
bash build.sh
python3 verify_release_12shapes.py
```

`verify_release_12shapes.py` 包含三部分：
1. **边界与精度测试**：非对齐 shape（如 `1793×1345`）、短/奇数块 `K`、真实全零块、`1e-18` 极端缩放下溢边界、任意 `alpha/beta`、`TN/NT/NN` 与 `FP32/BF16` 全组合校验。
2. **异步稳定性压测**：Mode A 与 Mode B 连续 `100×` 异步发射压测（零死锁、零 NaN、零显存泄漏）。
3. **12-GEMM Transformer 层严格交替 A/B 基准**：真实有符号分布（`randn * 0.5`）、每次计时前 `128 MiB` L2 Flush、同卡奇偶轮严格交替取中位数。

---

## 二、Python API

```python
import torch
from fp8_blockwise_mp31 import gemm_fp8_blockwise_1x128x128, gemm_fp8_wgrad_1x1x128

# 1) Mode A (1, 128, 128): Fwd (layout="nt") 或 dX 原生免转置 (layout="nn")
out = gemm_fp8_blockwise_1x128x128(
    A_fp8, B_fp8, sA_rm, sB_rm,
    layout="nn",
    alpha=1.0,
    beta=0.0,
    out_dtype=torch.bfloat16,
)

# 2) Mode B (1, 1, 128): Wgrad dW 原位累加到 FP32 主梯度 (beta=1.0) 或写出 BF16
gemm_fp8_wgrad_1x1x128(
    A_tn_fp8, B_tn_fp8, sA_km, sB_km,
    out=dW_fp32,
    layout="tn",
    alpha=1.0,
    beta=1.0,
    out_dtype=torch.float32,
)
```

---

## 三、MTT S5000 实测性能（19B Transformer 层 12 个真实训练 GEMM）

对比基线：Mode A 对比官方 `mudnn` Blockwise FP8（`E2E*` 计入 `mudnn` 必需的 `dX` 权重转置与核外 `alpha` 缩放耗时）；Mode B 对比官方闭源 `.mubin` Blockwise Wgrad 核。

| 测试卡档位 | Mode A 8-Shape (Fwd + dX) | Mode B `beta=1 (+=)` (4-Shape) | Mode B `beta=0` (4-Shape) | Mode B `BF16` (4-Shape) | 12-GEMM 整层合计 (`dW +=`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MTT S5000 (高频档)** | `732.8 TF`（`98.62%` raw / `99.13%` NN / **`113.58%` E2E\***） | **`701.0 TF` (`119.15%`)** | **`727.7 TF` (`123.69%`)** | `686.2 TF` (`116.63%`) | **`157.84 ms` (`721.9 TF`, `105.67%` raw / `1.155×` E2E\*)** |
| **MTT S5000 (标准频档)** | `714.8 TF`（`98.56%` raw / `98.93%` NN / **`113.11%` E2E\***） | **`682.0 TF` (`120.15%`)** | **`707.3 TF` (`124.59%`)** | **`690.3 TF` (`121.61%`)** | **`161.95 ms` (`703.5 TF`, `105.98%` raw / `1.155×` E2E\*)** |

## 四、关键微架构设计

- **SOA 缩放布局 + 4-Wide Burst 累加**：将 blockwise scale 按 SOA 对齐预取，配合 MTGPU `combine-instr-with-burst` 与双缓冲寄存器累加消除每 K-tile 缩放开销。
- **双核解耦 Split-Tail Stream-K（Mode B）**：将主规整波次与尾波切片拆分为独立轻量尾核，保持主核循环绝对纯净（零动态分支税、零额外全局缓冲区）。
- **非污染流式写回（`__musa_stcs_v4i32`）**：大尺寸 `dW` 写回采用 16 字节宽流式写，保护 60 MiB L2 Cache 中的活跃输入分块不被冲刷。
