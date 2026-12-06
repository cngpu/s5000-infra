# MP31 (MTT S5000) Complete LLVM Intrinsic & Builtin Treasure Map

Mined from `BuiltinsMTGPU.def` (2,728 lines: 1,563 MP31-eligible builtins, 250 MP32+/MP4x-only), `IntrinsicsMUSA.td`, `mp_ext_32_intrinsics.h`, `copy_mp31_desc.hpp`, and empirically verified via `mcc --offload-arch=mp_31` + `llc -march=mtgpu -mcpu=mp_31 --print-after=mtgpu-linear-scan-fence-setting`.

## 1. Packed F32 -> BF16 Conversion (VERIFIED 1-Instruction Hardware Burst!)
- **4x F32 -> 4x BF16 in ONE hardware instruction (`MOV_BST41_DST0_BF`)**:
  - C++: `__builtin_convertvector(v4f, v4bf)` (LLVM IR: `fptrunc <4 x float> to <4 x bfloat>`).
  - Proven MIR: `early-clobber $attr2_attr3 = MOV_BST41_DST0_BF $temp0_temp1_temp2_temp3` (1 instruction vs 4x `MOV__DST0_BF`!).
  - Also supports `v2f -> v2bf` (`MOV_BST21_DST0_BF`) and `v3f -> v3bf` (`MOV_BST31_DST0_BF`), plus `FTZ` variants!
- **Fused alpha * 4x F32 -> 4x BF16 in ONE instruction (`FMUL_BST4_SRC1__DST0_BFF`)**:
  - Builtin: `__musa_mul_bff_bst4_sv(float alpha, v4f x)` -> `v4bf` (and `__musa_mul_bff_bst2_sv` for `v2f`).
  - Proven MIR: `FMUL_BST4_SRC1__DST0_BFF $const1, $temp0_temp1_temp2_temp3`.
- **NOT on MP31**: `__musa_f2bf16_rs_bst{2,4}` (stochastic rounding) is `MP_43`-only!

## 2. 128-bit / Wide Streaming & Cache-Hint Stores (VERIFIED MIR!)
- `__musa_stcs_v4i32(V4i val, V4i* ptr)` -> `LSU_ST_B128` with streaming cache hint `(1, 1, 0, 0, 0)` (no L2 pollution!).
- `__musa_stwt_v4i32(V4i val, V4i* ptr)` -> `LSU_ST_VOLATILE_B128` (write-through volatile).
- `__musa_stcg_v4i32(V4i val, V4i* ptr)` -> `LSU_ST_B128` with cache-global `(4, 2, 1, 1, 0)`.
- `__musa_stwb_v4i32(V4i val, V4i* ptr)` -> `LSU_ST_B128` with write-back `(4, 2, 0, 0, 0)`.
- Custom cache-hint stores (`<mp_ext_32_intrinsics.h>`): `__lsu_st_cache_hint(ptr, val, innerPersistence, outerPersistence, chrnt, l2)` -> `__musa_lsu_st_cache_hint_{ui4,f4,us4,ull2,...}` (all `MP_31`).
- Robust bounds-checked 128-bit store: `__musa_st_v4_robust_with_cache_hint_v4i32` (`mp_31|mp_32`).
- Two `MOV_BST41_DST0_BF` + one `__musa_stcs_v4i32` converts and stores **8 BF16 elements (16 B) in 3 instructions** (vs 16 instructions for scalar `f32_to_bf16_u16` + `stcs_u16`).
- Hardware MIR also supports `LSU_ST_B256` / `LSU_LD_B256` (32-byte) for aligned 256-bit vector ops.

## 3. Fine-Grained TCE / SQMMA Pipeline Wait & Async Barriers (MP31)
- **Pipelined TCE Group Wait**:
  - `__musa_tce_commit_group()` (`MP_31`, `IntrConvergent`)
  - `__musa_tce_wait_group(uint imm_N)` (`MP_31`, `ImmArg<0>`) — waits until `<= N` TCE groups remain in flight. Tracked by `llc` `MTGPU Instr Dependency Setting - LINEAR SCAN`.
- **Async Barrier (`SINCE_MP_31`)**:
  - `__musa_async_arrive_none_phaseid(int bar)` — arrive WITHOUT writing phase ID register!
  - `__musa_async_read_bar(int bar)` -> `V2i`, `__musa_async_init_arrival_dmkill(int bar, int cnt)`, `__musa_async_add_trans`, `__musa_async_decrease_trans`, `__musa_workgroup_barrier()`.
  - (`__musa_async_arrive_wait` / `arrive_add_trans` are `SINCE_MP_42`, NOT MP31.)
- **Fences & Scheduling Hints**:
  - `__musa_syncthreads_lm()`, `__musa_barrier_slc()`, `__musa_barrier_ext()`, `__musa_membar_cta()`, `__musa_membar_gl_noflush()`, `__musa_membar_gl_release()`, `__musa_fence_{acq,rel,acq_rel}()`, `__musa_lma_wait()`.
  - `__musa_nanosleep(uint cycles)` (`SINCE_MP_31` -> `SLEEP_CYCLE`).
  - `__musa_setipfmode(uint imm)` (`SINCE_MP_31` -> `SETIPFMODE`).

## 4. TME Cache Hints, Prefetch-Only & Async TME Store (MP31)
- `mute::TME::CacheHint`: `CACHE_NONE=0`, `CACHE_ONCE=1`, `CACHE_NORMAL=2`, `CACHE_PERSIST=3`.
- `mute::PrefetchSize`: `NONE=0`, `B64=64`, `B128=128`.
- **TME L2-Only Prefetch**: `__musa_tme_tile_prefetch_only_2d(uint64 desc, v2i dim, v2i crd, ...)` (`MP_31`), `__musa_tme_blk_prefetch_only`, `__musa_tme_desc_prefetch()`.
- **Async TME Store**: `__musa_tme_st_2d(...)`, `__musa_tme_store_commit()`, `__musa_tme_store_read_wait()`.
- **NOT on MP31**: `__musa_tme_tensor_tile_reduce_*` and vectorized `atomic_add_v{2,4,8}bf16` / `v{2,4}f32` are `SINCE_MP_32`! Only scalar `__musa_atomic_add_{bf16,bf32,hf16,hf32}` exist on MP31.

## 5. Register Reallocation / WarpSquad Budget (CONFIRMED NEGATIVE on MP31)
- **NO `setmaxnreg` on MP31**: `setmaxnreg` in `llc` binary is strictly NVPTX backend only. MP31 hardware has uniform per-CTA `.temp_reg_count` / `.temp_reg_max_num`.
- Register caps/spills are controlled via `__launch_bounds__(maxThreads, minBlocks)` and `llc` flags.
