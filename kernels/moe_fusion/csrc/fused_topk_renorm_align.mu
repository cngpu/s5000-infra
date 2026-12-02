#include <cfloat>
#include "common.h"

namespace moe_fusion {

// Ultra-fast Branchless Ballot-Argmax Half-Warp Top-8 + Softmax (+ Renorm) on E=128!
// 16 threads per token (half-warp -> 8 floats/thread = 2x float4 loads):
//   1. Value-only 4-step fmaxf butterfly (__shfl_xor_sync 8,4,2,1) — ZERO idx shuffles, ZERO branches!
//   2. 1-instruction __ballot_sync + __ffs resolves winning lane (exact tie-break by smallest index!).
//   3. Exact renorm identity: expf() evaluated ONLY on the 8 winners (16x fewer SFUs!).
//   4. 16 threads/token -> 1024-thread CTA processes 64 tokens IN ONE SINGLE WAVE!
template <typename T, bool RENORMALIZE>
__device__ __forceinline__ void halfwarp_ballot_topk_e128_k8(
    const T* __restrict__ row_ptr,
    float& out_w_lane,
    int& out_id_lane) {
  constexpr int TOPK = 8;
  const int warp_lane = static_cast<int>(threadIdx.x) & 31;
  const int half_id = warp_lane >> 4;        // 0 or 1 within warp
  const int lane16 = warp_lane & 15;         // 0..15 within half-warp
  const int half_shift = half_id << 4;       // 0 or 16
  const int base_idx = lane16 * 8;

  // Load 8 logits in 2x float4 (or 1x int4 for bf16/fp16)
  float v0, v1, v2, v3, v4, v5, v6, v7;
  if constexpr (std::is_same_v<T, float>) {
    const float4 a = *reinterpret_cast<const float4*>(row_ptr + base_idx);
    const float4 b = *reinterpret_cast<const float4*>(row_ptr + base_idx + 4);
    v0 = a.x; v1 = a.y; v2 = a.z; v3 = a.w;
    v4 = b.x; v5 = b.y; v6 = b.z; v7 = b.w;
  } else {
    Pack8<T> p;
    p.v = ld_global_b128_cached(row_ptr + base_idx);
    float f[8];
    unpack8_to_float(p, f);
    v0 = f[0]; v1 = f[1]; v2 = f[2]; v3 = f[3];
    v4 = f[4]; v5 = f[5]; v6 = f[6]; v7 = f[7];
  }

  float full_max = 0.0f;
  float full_inv_sum = 1.0f;
  if constexpr (!RENORMALIZE) {
    float lm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                     fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    full_max = subwarp_reduce_max<16>(lm);
    float ls = expf(v0 - full_max) + expf(v1 - full_max) +
               expf(v2 - full_max) + expf(v3 - full_max) +
               expf(v4 - full_max) + expf(v5 - full_max) +
               expf(v6 - full_max) + expf(v7 - full_max);
    ls += __shfl_xor_sync(0xffffffffu, ls, 8);
    ls += __shfl_xor_sync(0xffffffffu, ls, 4);
    ls += __shfl_xor_sync(0xffffffffu, ls, 2);
    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
    full_inv_sum = 1.0f / ls;
  }

  float my_top_val = -FLT_MAX;
  int my_top_idx = 0;

#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    // Branchless local max of 8 scalars in registers
    const float lm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                           fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    // Value-only 4-step half-warp max butterfly (ZERO branches, ZERO idx shuffles!)
    float gm = lm;
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));

    // Hardware ballot finds lowest lane holding gm (exact tie-break!)
    const uint32_t ballot = __ballot_sync(0xffffffffu, lm == gm);
    const uint32_t hw_ballot = (ballot >> half_shift) & 0xffffu;
    const int win_lane = __ffs(hw_ballot) - 1;

    int local_win_idx = 0;
    if (lane16 == win_lane) {
      if (v0 == gm)      { local_win_idx = base_idx + 0; v0 = -FLT_MAX; }
      else if (v1 == gm) { local_win_idx = base_idx + 1; v1 = -FLT_MAX; }
      else if (v2 == gm) { local_win_idx = base_idx + 2; v2 = -FLT_MAX; }
      else if (v3 == gm) { local_win_idx = base_idx + 3; v3 = -FLT_MAX; }
      else if (v4 == gm) { local_win_idx = base_idx + 4; v4 = -FLT_MAX; }
      else if (v5 == gm) { local_win_idx = base_idx + 5; v5 = -FLT_MAX; }
      else if (v6 == gm) { local_win_idx = base_idx + 6; v6 = -FLT_MAX; }
      else               { local_win_idx = base_idx + 7; v7 = -FLT_MAX; }
    }
    const int win_idx = __shfl_sync(0xffffffffu, local_win_idx, half_shift + win_lane);

    if (lane16 == k) {
      my_top_val = gm;
      my_top_idx = win_idx;
    }
  }

  // Final softmax/renorm on lanes 0..7 only (1 expf per active lane!)
  if constexpr (RENORMALIZE) {
    const float top0 = __shfl_sync(0xffffffffu, my_top_val, half_shift);
    const float my_e = (lane16 < TOPK) ? expf(my_top_val - top0) : 0.0f;
    float s = my_e;
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    out_w_lane = my_e / s;
  } else {
    out_w_lane = (lane16 < TOPK) ? (expf(my_top_val - full_max) * full_inv_sum) : 0.0f;
  }
  out_id_lane = my_top_idx;
}

// Standalone multi-CTA TopK + Softmax + Renorm (16 threads/token -> 2 tokens/warp)
template <typename T, int TOKENS_PER_BLOCK, bool RENORMALIZE>
__global__ __launch_bounds__(TOKENS_PER_BLOCK * 16)
void fused_topk_softmax_renorm_kernel(
    const T* __restrict__ gating_output,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int num_tokens) {
  constexpr int NUM_EXPERTS = 128;
  constexpr int TOPK = 8;
  const int tok_in_blk = static_cast<int>(threadIdx.x) >> 4;
  const int lane16 = static_cast<int>(threadIdx.x) & 15;
  const int token = static_cast<int>(blockIdx.x) * TOKENS_PER_BLOCK + tok_in_blk;
  if (token >= num_tokens) {
    return;
  }

  float w_lane;
  int id_lane;
  halfwarp_ballot_topk_e128_k8<T, RENORMALIZE>(
      gating_output + static_cast<int64_t>(token) * NUM_EXPERTS, w_lane, id_lane);

  if (lane16 < TOPK) {
    topk_weights[token * TOPK + lane16] = w_lane;
    topk_ids[token * TOPK + lane16] = id_lane;
  }
}

// Single-CTA Fused TopK + Softmax + Renorm + Expert Histogram + Prefix Sum + Block Align + Scatter!
// With 16 threads/token:
//   - 128 threads -> 8 tokens/wave (perfect for BS <= 8!)
//   - 512 threads -> 32 tokens/wave (perfect for BS <= 32!)
//   - 1024 threads -> 64 tokens/wave (BS=64 in 1 wave, BS=128 in 2 waves!)
template <typename T, int NUM_THREADS, bool RENORMALIZE, bool HAS_EXPERT_MAP>
__global__ __launch_bounds__(NUM_THREADS)
void fused_topk_renorm_align_single_cta_kernel(
    const T* __restrict__ gating_output,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    const int32_t* __restrict__ expert_map,
    int num_tokens,
    int block_size,
    int max_num_tokens_padded,
    int max_num_m_blocks) {
  constexpr int NUM_EXPERTS = 128;
  constexpr int TOPK = 8;
  constexpr int TOKENS_PER_WAVE = NUM_THREADS / 16;

  __shared__ int32_t smem_counts[NUM_EXPERTS];
  __shared__ int32_t smem_offsets[NUM_EXPERTS + 1];
  __shared__ int32_t smem_write_pos[NUM_EXPERTS];
  __shared__ int32_t smem_warp_totals[4];
  extern __shared__ int32_t smem_topk_ids[];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tok_slot = tid >> 4;
  const int lane16 = tid & 15;

  if (tid < NUM_EXPERTS) {
    smem_counts[tid] = 0;
    smem_write_pos[tid] = 0;
  }
  __syncthreads_lm();

  // Phase 1: Half-warp parallel Ballot-Argmax Top-8 + Renorm + Shared Histogram
  for (int token = tok_slot; token < num_tokens; token += TOKENS_PER_WAVE) {
    float w_lane;
    int id_lane;
    halfwarp_ballot_topk_e128_k8<T, RENORMALIZE>(
        gating_output + static_cast<int64_t>(token) * NUM_EXPERTS, w_lane, id_lane);

    if (lane16 < TOPK) {
      const int flat = token * TOPK + lane16;
      topk_weights[flat] = w_lane;
      topk_ids[flat] = id_lane;
      smem_topk_ids[flat] = id_lane;
      atomicAdd(&smem_counts[id_lane], 1);
    }
  }
  __syncthreads_lm();

  // Phase 2: 128-expert prefix sum (4 warps)
  int my_nblocks = 0;
  int warp_incl = 0;
  if (tid < NUM_EXPERTS) {
    const int cnt = smem_counts[tid];
    my_nblocks = (cnt + block_size - 1) / block_size;
    warp_incl = my_nblocks;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, warp_incl, delta);
      if (lane >= delta) {
        warp_incl += up;
      }
    }
    if (lane == 31) {
      smem_warp_totals[warp_id] = warp_incl;
    }
  }
  __syncthreads_lm();

  if (warp_id == 0 && lane < 4) {
    int wt = smem_warp_totals[lane];
    const int up1 = __shfl_up_sync(0xfu, wt, 1);
    if (lane >= 1) wt += up1;
    const int up2 = __shfl_up_sync(0xfu, wt, 2);
    if (lane >= 2) wt += up2;
    smem_warp_totals[lane] = wt;
  }
  __syncthreads_lm();

  if (tid < NUM_EXPERTS) {
    const int warp_base = (warp_id > 0) ? smem_warp_totals[warp_id - 1] : 0;
    const int incl = warp_base + warp_incl;
    const int excl = incl - my_nblocks;
    smem_offsets[tid] = excl;
    if (tid == NUM_EXPERTS - 1) {
      smem_offsets[NUM_EXPERTS] = incl;
      *num_tokens_post_padded = incl * block_size;
    }
  }
  __syncthreads_lm();

  // Phase 3: Vectorized fill of sorted_token_ids padding + expert_ids
  const int total_blocks = smem_offsets[NUM_EXPERTS];
  const int total_tokens_k = num_tokens * TOPK;
  const int pad_val = total_tokens_k;

  const int vec4_count = max_num_tokens_padded >> 2;
  const int4 pad4 = make_int4(pad_val, pad_val, pad_val, pad_val);
  int4* sid4 = reinterpret_cast<int4*>(sorted_token_ids);
  for (int i = tid; i < vec4_count; i += NUM_THREADS) {
    sid4[i] = pad4;
  }
  for (int i = (vec4_count << 2) + tid; i < max_num_tokens_padded; i += NUM_THREADS) {
    sorted_token_ids[i] = pad_val;
  }

  if (tid < NUM_EXPERTS) {
    const int b0 = smem_offsets[tid];
    const int b1 = smem_offsets[tid + 1];
    if (b1 > b0) {
      const int32_t mapped_e = HAS_EXPERT_MAP ? expert_map[tid] : tid;
      for (int b = b0; b < b1; ++b) {
        expert_ids[b] = mapped_e;
      }
    }
  }
  for (int b = total_blocks + tid; b < max_num_m_blocks; b += NUM_THREADS) {
    expert_ids[b] = -1;
  }
  __syncthreads_lm();

  // Phase 4: Parallel scatter of (T * 8) tokens into aligned expert blocks
  for (int flat = tid; flat < total_tokens_k; flat += NUM_THREADS) {
    const int e = smem_topk_ids[flat];
    const int pos = smem_offsets[e] * block_size + atomicAdd(&smem_write_pos[e], 1);
    sorted_token_ids[pos] = flat;
  }
}

// Fast 1-CTA alignment kernel for large BS (> 128) paired with multi-CTA topk_softmax_renorm!
template <int NUM_THREADS, bool HAS_EXPERT_MAP>
__global__ __launch_bounds__(NUM_THREADS)
void align_only_single_cta_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    const int32_t* __restrict__ expert_map,
    int total_tokens_k,
    int block_size,
    int max_num_tokens_padded,
    int max_num_m_blocks) {
  constexpr int NUM_EXPERTS = 128;
  __shared__ int32_t smem_counts[NUM_EXPERTS];
  __shared__ int32_t smem_offsets[NUM_EXPERTS + 1];
  __shared__ int32_t smem_write_pos[NUM_EXPERTS];
  __shared__ int32_t smem_warp_totals[4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid < NUM_EXPERTS) {
    smem_counts[tid] = 0;
    smem_write_pos[tid] = 0;
  }
  __syncthreads_lm();

  for (int flat = tid; flat < total_tokens_k; flat += NUM_THREADS) {
    atomicAdd(&smem_counts[topk_ids[flat]], 1);
  }
  __syncthreads_lm();

  int my_nblocks = 0;
  int warp_incl = 0;
  if (tid < NUM_EXPERTS) {
    const int cnt = smem_counts[tid];
    my_nblocks = (cnt + block_size - 1) / block_size;
    warp_incl = my_nblocks;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, warp_incl, delta);
      if (lane >= delta) warp_incl += up;
    }
    if (lane == 31) smem_warp_totals[warp_id] = warp_incl;
  }
  __syncthreads_lm();

  if (warp_id == 0 && lane < 4) {
    int wt = smem_warp_totals[lane];
    const int up1 = __shfl_up_sync(0xfu, wt, 1);
    if (lane >= 1) wt += up1;
    const int up2 = __shfl_up_sync(0xfu, wt, 2);
    if (lane >= 2) wt += up2;
    smem_warp_totals[lane] = wt;
  }
  __syncthreads_lm();

  if (tid < NUM_EXPERTS) {
    const int warp_base = (warp_id > 0) ? smem_warp_totals[warp_id - 1] : 0;
    const int incl = warp_base + warp_incl;
    smem_offsets[tid] = incl - my_nblocks;
    if (tid == NUM_EXPERTS - 1) {
      smem_offsets[NUM_EXPERTS] = incl;
      *num_tokens_post_padded = incl * block_size;
    }
  }
  __syncthreads_lm();

  const int total_blocks = smem_offsets[NUM_EXPERTS];
  const int pad_val = total_tokens_k;
  const int vec4_count = max_num_tokens_padded >> 2;
  const int4 pad4 = make_int4(pad_val, pad_val, pad_val, pad_val);
  int4* sid4 = reinterpret_cast<int4*>(sorted_token_ids);
  for (int i = tid; i < vec4_count; i += NUM_THREADS) sid4[i] = pad4;
  for (int i = (vec4_count << 2) + tid; i < max_num_tokens_padded; i += NUM_THREADS) sorted_token_ids[i] = pad_val;

  if (tid < NUM_EXPERTS) {
    const int b0 = smem_offsets[tid];
    const int b1 = smem_offsets[tid + 1];
    if (b1 > b0) {
      const int32_t mapped_e = HAS_EXPERT_MAP ? expert_map[tid] : tid;
      for (int b = b0; b < b1; ++b) expert_ids[b] = mapped_e;
    }
  }
  for (int b = total_blocks + tid; b < max_num_m_blocks; b += NUM_THREADS) expert_ids[b] = -1;
  __syncthreads_lm();

  for (int flat = tid; flat < total_tokens_k; flat += NUM_THREADS) {
    const int e = topk_ids[flat];
    const int pos = smem_offsets[e] * block_size + atomicAdd(&smem_write_pos[e], 1);
    sorted_token_ids[pos] = flat;
  }
}

void fused_topk_softmax_renorm_entry(
    tvm::ffi::TensorView gating_output,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids,
    bool renormalize) {
  MF_CHECK_MUSA_CONTIGUOUS(gating_output);
  MF_CHECK_MUSA_CONTIGUOUS(topk_weights);
  MF_CHECK_MUSA_CONTIGUOUS(topk_ids);
  TVM_FFI_ICHECK_EQ(gating_output.ndim(), 2);
  const int num_tokens = static_cast<int>(gating_output.size(0));
  const int num_experts = static_cast<int>(gating_output.size(1));
  const int topk = static_cast<int>(topk_weights.size(1));
  TVM_FFI_ICHECK_EQ(num_experts, 128);
  TVM_FFI_ICHECK_EQ(topk, 8);
  if (num_tokens == 0) return;

  tvm::ffi::MUSADeviceGuard guard(gating_output.device().device_id);
  musaStream_t stream = current_musa_stream(gating_output.device().device_id);

  auto* tw_ptr = static_cast<float*>(topk_weights.data_ptr());
  auto* ti_ptr = static_cast<int32_t*>(topk_ids.data_ptr());
  const DLDataType dt = gating_output.dtype();

  auto launch = [&](auto type_tag) {
    using T = decltype(type_tag);
    const T* g_ptr = static_cast<const T*>(gating_output.data_ptr());
    if (num_tokens <= 64) {
      constexpr int TPB = 2;  // 32 threads (1 warp) -> spreads across MPs
      const dim3 grid((num_tokens + TPB - 1) / TPB);
      if (renormalize) {
        fused_topk_softmax_renorm_kernel<T, TPB, true><<<grid, dim3(TPB * 16), 0, stream>>>(
            g_ptr, tw_ptr, ti_ptr, num_tokens);
      } else {
        fused_topk_softmax_renorm_kernel<T, TPB, false><<<grid, dim3(TPB * 16), 0, stream>>>(
            g_ptr, tw_ptr, ti_ptr, num_tokens);
      }
    } else {
      constexpr int TPB = 8;  // 128 threads (4 warps)
      const dim3 grid((num_tokens + TPB - 1) / TPB);
      if (renormalize) {
        fused_topk_softmax_renorm_kernel<T, TPB, true><<<grid, dim3(TPB * 16), 0, stream>>>(
            g_ptr, tw_ptr, ti_ptr, num_tokens);
      } else {
        fused_topk_softmax_renorm_kernel<T, TPB, false><<<grid, dim3(TPB * 16), 0, stream>>>(
            g_ptr, tw_ptr, ti_ptr, num_tokens);
      }
    }
  };

  if (dt.code == kDLFloat && dt.bits == 32) {
    launch(float{});
  } else if (dt.code == kDLBfloat && dt.bits == 16) {
    launch(__mt_bfloat16{});
  } else if (dt.code == kDLFloat && dt.bits == 16) {
    launch(half{});
  } else {
    TVM_FFI_THROW(ValueError) << "Unsupported gating_output dtype";
  }
  check_musa_last_error("fused_topk_softmax_renorm");
}

void fused_topk_renorm_align_entry(
    tvm::ffi::TensorView gating_output,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView expert_map,
    bool has_expert_map,
    int64_t block_size,
    bool renormalize) {
  MF_CHECK_MUSA_CONTIGUOUS(gating_output);
  MF_CHECK_MUSA_CONTIGUOUS(topk_weights);
  MF_CHECK_MUSA_CONTIGUOUS(topk_ids);
  MF_CHECK_MUSA_CONTIGUOUS(sorted_token_ids);
  MF_CHECK_MUSA_CONTIGUOUS(expert_ids);
  MF_CHECK_MUSA_CONTIGUOUS(num_tokens_post_padded);

  const int num_tokens = static_cast<int>(gating_output.size(0));
  const int num_experts = static_cast<int>(gating_output.size(1));
  const int topk = static_cast<int>(topk_weights.size(1));
  TVM_FFI_ICHECK_EQ(num_experts, 128);
  TVM_FFI_ICHECK_EQ(topk, 8);

  const int max_num_tokens_padded = static_cast<int>(sorted_token_ids.size(0));
  const int max_num_m_blocks = static_cast<int>(expert_ids.size(0));
  const int bs = static_cast<int>(block_size);

  tvm::ffi::MUSADeviceGuard guard(gating_output.device().device_id);
  musaStream_t stream = current_musa_stream(gating_output.device().device_id);

  auto* tw_ptr = static_cast<float*>(topk_weights.data_ptr());
  auto* ti_ptr = static_cast<int32_t*>(topk_ids.data_ptr());
  auto* sid_ptr = static_cast<int32_t*>(sorted_token_ids.data_ptr());
  auto* eid_ptr = static_cast<int32_t*>(expert_ids.data_ptr());
  auto* ntpp_ptr = static_cast<int32_t*>(num_tokens_post_padded.data_ptr());
  const int32_t* emap_ptr = has_expert_map ? static_cast<const int32_t*>(expert_map.data_ptr()) : nullptr;

  const DLDataType dt = gating_output.dtype();

  // For BS <= 128: Single-CTA fused kernel (zero intermediate global round-trips!)
  // For BS > 128: Multi-CTA parallel TopK across all 56 MPs + fast 1-CTA vectorized align!
  if (num_tokens <= 64) {
    const size_t smem_bytes = static_cast<size_t>(num_tokens) * topk * sizeof(int32_t);
    auto launch_single = [&](auto type_tag) {
      using T = decltype(type_tag);
      const T* g_ptr = static_cast<const T*>(gating_output.data_ptr());
      auto run = [&](auto th_tag, auto renorm_tag, auto map_tag) {
        constexpr int NT = decltype(th_tag)::value;
        constexpr bool RN = decltype(renorm_tag)::value;
        constexpr bool HM = decltype(map_tag)::value;
        fused_topk_renorm_align_single_cta_kernel<T, NT, RN, HM>
            <<<dim3(1), dim3(NT), smem_bytes, stream>>>(
                g_ptr, tw_ptr, ti_ptr, sid_ptr, eid_ptr, ntpp_ptr, emap_ptr,
                num_tokens, bs, max_num_tokens_padded, max_num_m_blocks);
      };
      auto dispatch_flags = [&](auto th_tag) {
        if (renormalize && !has_expert_map) run(th_tag, std::true_type{}, std::false_type{});
        else if (renormalize && has_expert_map) run(th_tag, std::true_type{}, std::true_type{});
        else if (!renormalize && !has_expert_map) run(th_tag, std::false_type{}, std::false_type{});
        else run(th_tag, std::false_type{}, std::true_type{});
      };
      if (num_tokens <= 8) {
        dispatch_flags(std::integral_constant<int, 128>{});   // 8 tokens in 1 wave!
      } else if (num_tokens <= 32) {
        dispatch_flags(std::integral_constant<int, 512>{});   // 32 tokens in 1 wave!
      } else {
        dispatch_flags(std::integral_constant<int, 1024>{});  // 64 tokens/wave (128 in 2 waves!)
      }
    };
    if (dt.code == kDLFloat && dt.bits == 32) launch_single(float{});
    else if (dt.code == kDLBfloat && dt.bits == 16) launch_single(__mt_bfloat16{});
    else if (dt.code == kDLFloat && dt.bits == 16) launch_single(half{});
    else TVM_FFI_THROW(ValueError) << "Unsupported gating_output dtype";
  } else {
    fused_topk_softmax_renorm_entry(gating_output, topk_weights, topk_ids, renormalize);
    const int total_k = num_tokens * topk;
    if (has_expert_map) {
      align_only_single_cta_kernel<512, true><<<dim3(1), dim3(512), 0, stream>>>(
          ti_ptr, sid_ptr, eid_ptr, ntpp_ptr, emap_ptr, total_k, bs, max_num_tokens_padded, max_num_m_blocks);
    } else {
      align_only_single_cta_kernel<512, false><<<dim3(1), dim3(512), 0, stream>>>(
          ti_ptr, sid_ptr, eid_ptr, ntpp_ptr, emap_ptr, total_k, bs, max_num_tokens_padded, max_num_m_blocks);
    }
  }
  check_musa_last_error("fused_topk_renorm_align");
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_topk_softmax_renorm, fused_topk_softmax_renorm_entry);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_topk_renorm_align, fused_topk_renorm_align_entry);

}  // namespace moe_fusion
