# `bf16_gemm` — MTT S5000 (MP31) 纯 MUSA C++ + LLVM IR BF16 GEMM

面向摩尔线程 **MTT S5000 (`mp_31`)** 的纯 MUSA C++ 硬件原语 + LLVM IR (`llc` MTGPU 后端) BF16 通用矩阵乘实现，导出单库 `libmp31_bf16_gemm_final.so`（**19 个 TU / 174 个 kernel，全部 `0 B` 寄存器溢出**，零 `.mubin` / 零 `muBLAS` / 零 Triton 依赖）。

## 一、核心实测指标（单卡 MTT S5000，128 MiB L2 Flush，严格逐 shape 交替）

- **Suite A（25 个标准 LLM / DiT 训练 shape，覆盖 `TN` / `NN` / `NT`）**：几何平均 **`378.67 / 386.42 TFLOPS = 97.99%` 官方汇编**（`75.7% @500T / 91.1% @415.59T`；**25/25 全部 ≥ 95.1%**，**14/25 ≥ 98.0%**，`llm70b_dx_nn` 达 **`404.52 TF` / `101.8%`**，`edge_2700_tn` 达 **`101.2%`**）。
- **Suite B（17 个极端 / MoE 小 M / LoRA 窄 N 短 K / 奇数与非 16B 对齐 shape）**：**17/17 全部通过**，几何平均 **`235.14 / 225.70 TFLOPS = 104.18%` 官方汇编**（9/17 反超官方汇编：`odd_m3333_nt 134.6%`、`moe_m64_tn 129.5%`、`small_m512_nn 114.1%`、`moe_m128_tn 113.8%`、`lora_n64_tn 107.9%`）。
- **大尺寸 2 次幂分片冲突复核（`8192×8192×16384`）**：`TN` / `NN` / `NT` 3-buffer 全部 **9/9 反超官方汇编（`101.0%–101.8%`）**。

## 二、目录结构

- `bf16_gemm_mp31.py` / `__init__.py`：Python 调用封装（`bf16_gemm(A, B, out=None, layout="tn")`）
- `libmp31_bf16_gemm_final.so`：预编译统一共享库（导出 C ABI `bf16_gemm_launch`）
- `build.py` + `build_metadata.json`：从 `.mu` 源码一键并行重编（自动探测 `MUSA_HOME` 与 MUTLASS 头文件，自动断言全核 `0 B` spill）
- `src/`：MUSA C++ 硬件原语内核（`baremetal/`、`epilogue/`、`mutlass/`）与几何分派器 `dispatch.mu`
- `tools/`：自包含 LLVM IR 改写与 MTGPU `llc` 构建管线（`llvm_build.py`、`ir_opt_v6.py` 等）
- `bench/`：Suite A / Suite B 基准配置与严格交替验证脚本（`eval_suite_a.py`、`eval_suite_b.py`、`eval_gpu0_all.sh`）
- `docs/`：`MP31_INTRINSIC_TREASURE_MAP.md`（MP31 硬件原语速查）与 `llc_all_mtgpu_flags.txt`（166 个 MTGPU 后端参数清单）
- `results/`：GPU 实测 JSON、`MSYS 1.8.1` 全 42 shape 零官方汇编溯源记录与 `MCU 1.3.1` 计数器对比

## 三、构建、验证与调用

```bash
# 1) 初始化环境并从源码重编（可选，默认已附带预编译 .so）
source env_mp31.sh 0
python3 build.py

# 2) 运行 Suite A (25 shapes) + Suite B (17 shapes) 精度校验、异步压测与交替基准
bash bench/eval_gpu0_all.sh 0
```

Python 调用：
```python
import torch
from bf16_gemm import bf16_gemm

A = torch.randn(4096, 8192, device="musa", dtype=torch.bfloat16)
B = torch.randn(14336, 8192, device="musa", dtype=torch.bfloat16)
C = bf16_gemm(A, B, layout="tn")  # "tn": A @ B.T, "nn": A @ B, "nt": A.T @ B
```

## 四、关键技术要点

1. **分片冲突免疫混合 DP + Stream-K（`tu_w3_dpsk_g2_a23.mu`）**：通过单共享工作区、分组蛇形 L2 swizzle（`G=2..4`）与内外层非对称 `TME::CacheHint::CACHE_PERSIST` 消除 2 次幂长步幅下的 L2 分片聚集冲突。
2. **零溢出跨 Tile 异步 TME 写回与 `fix_epi_smem_as3` IR Pass**：利用 `address_space(3)` 指针属性恢复与逐 kernel `llvm-extract` 定制后端调度，实现全库 174 个内核严格 `0 B` 局部内存溢出。
3. **全形状覆盖**：MoE 小 M（`64×96` / `128×96` Warp-Specialized 核）、LoRA 窄 N（`320×64` 核）以及非 16 字节对齐维度的零填充描述符快速兜底，消除 `K % 64 != 0` 与奇数维退化。
