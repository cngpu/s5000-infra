#include "common.h"

namespace moe_fusion {

template <int LANES>
__device__ __forceinline__ float subwarp_sum(float val) {
#pragma unroll
  for (int delta = LANES / 2; delta > 0; delta >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, delta);
  }
  return val;
}

__device__ __forceinline__ float softmax_mass(float value, float max_value) {
  const uint32_t bits = __float_as_uint(max_value);
  if ((bits & 0x7fffffffu) == 0x7f800000u) {
    return bits == 0x7f800000u && __float_as_uint(value) == bits ? 1.0f : 0.0f;
  }
  return expf(value - max_value);
}

template <int ELEMS>
__device__ __forceinline__ float local_max(const float (&v)[ELEMS]) {
  if constexpr (ELEMS == 8) {
    return fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                 fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
  } else if constexpr (ELEMS == 4) {
    return fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
  } else if constexpr (ELEMS == 2) {
    return fmaxf(v[0], v[1]);
  } else {
    return v[0];
  }
}

template <typename T, int LANES, int ELEMS, bool RENORMALIZE, int FIXED_K>
__device__ __forceinline__ void subwarp_ballot_topk(
    const T* __restrict__ row_ptr, int topk, float& out_w_lane, int& out_id_lane) {
  constexpr float neg_inf = -__builtin_inff();
  constexpr uint32_t lane_mask = 0xffffffffu >> (32 - LANES);
  const int warp_lane = static_cast<int>(threadIdx.x) & 31;
  const int lane = warp_lane & (LANES - 1);
  const int shift = warp_lane - lane;
  const T* src = row_ptr + lane * ELEMS;
  float values[ELEMS];
  if constexpr (ELEMS == 8 && std::is_same_v<T, float>) {
    const float4 a = reinterpret_cast<const float4*>(src)[0];
    const float4 b = reinterpret_cast<const float4*>(src)[1];
    values[0] = a.x; values[1] = a.y; values[2] = a.z; values[3] = a.w;
    values[4] = b.x; values[5] = b.y; values[6] = b.z; values[7] = b.w;
  } else if constexpr (ELEMS == 8) {
    Pack8<T> p;
    p.v = ld_global_b128_cached(src);
    unpack8_to_float(p, values);
  } else {
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) values[i] = to_float(src[i]);
  }

#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    if ((__float_as_uint(values[i]) & 0x7fffffffu) > 0x7f800000u) {
      values[i] = neg_inf;
    }
  }

  float full_max = 0.0f;
  float full_sum = 0.0f;
  if constexpr (!RENORMALIZE) {
    full_max = subwarp_reduce_max<LANES>(local_max(values));
    float ls = 0.0f;
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) ls += softmax_mass(values[i], full_max);
    full_sum = subwarp_sum<LANES>(ls);
  }

  static_assert(FIXED_K == 0 || FIXED_K <= ELEMS, "ELEMS==8 ballot elision requires topk <= ELEMS");
  uint32_t available = (1u << ELEMS) - 1;
  float my_top_val = neg_inf;
  float first_val = neg_inf;
  int my_top_idx = 0;
  auto select = [&](int k) {
    const float lm = local_max(values);
    const float gm = subwarp_reduce_max<LANES>(lm);
    // Note: when ELEMS == 8, topk <= 8 <= ELEMS guarantees no single lane can exhaust all 8 slots before k == topk.
    const uint32_t ballot = __ballot_sync(0xffffffffu, (ELEMS == 8 || available != 0) && lm == gm);
    const int win_lane = __ffs((ballot >> shift) & lane_mask) - 1;
    uint32_t ties = 0;
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) ties |= static_cast<uint32_t>(values[i] == gm) << i;
    const uint32_t eligible = ties & available;
    const uint32_t picked = lane == win_lane ? eligible & -eligible : 0u;
    available ^= picked;
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      if (picked & (1u << i)) values[i] = neg_inf;
    }
    const int idx = __shfl_sync(0xffffffffu, __ffs(eligible) - 1, shift + win_lane);
    if (lane == k) {
      my_top_val = gm;
      my_top_idx = win_lane * ELEMS + idx;
    }
    if (k == 0) first_val = gm;
  };
  if constexpr (FIXED_K != 0) {
#pragma unroll
    for (int k = 0; k < FIXED_K; ++k) select(k);
  } else {
    for (int k = 0; k < topk; ++k) select(k);
  }

  if constexpr (RENORMALIZE) {
    const float mass = softmax_mass(my_top_val, first_val);
    const float sum = subwarp_sum<8>(mass);
    out_w_lane = sum > 0.0f ? mass / sum : 0.0f;
  } else {
    out_w_lane = full_sum > 0.0f ? softmax_mass(my_top_val, full_max) / full_sum : 0.0f;
  }
  out_id_lane = my_top_idx;
}

template <typename T, int EXPERTS, int LANES, int WARPS, bool RENORMALIZE, int FIXED_K = 0>
__global__ __launch_bounds__(WARPS * 32)
void fused_topk_softmax_renorm_kernel(
    const T* __restrict__ gating_output,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int num_tokens,
    int topk) {
  constexpr int TOKENS_PER_BLOCK = WARPS * 32 / LANES;
  const int token = static_cast<int>(blockIdx.x) * TOKENS_PER_BLOCK +
                    static_cast<int>(threadIdx.x) / LANES;
  const int lane = static_cast<int>(threadIdx.x) & (LANES - 1);
  if (token - (static_cast<int>(threadIdx.x) & 31) / LANES >= num_tokens) return;
  const int row = min(token, num_tokens - 1);
  const T* logits = gating_output + static_cast<int64_t>(row) * EXPERTS;
  float weight;
  int expert;
  subwarp_ballot_topk<T, LANES, EXPERTS / LANES, RENORMALIZE, FIXED_K>(
      logits, topk, weight, expert);

  if constexpr (FIXED_K != 0) topk = FIXED_K;
  if (token < num_tokens && lane < topk) {
    topk_weights[token * topk + lane] = weight;
    topk_ids[token * topk + lane] = expert;
  }
}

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

  __shared__ int32_t smem_counts[NUM_EXPERTS];
  __shared__ int32_t smem_offsets[NUM_EXPERTS + 1];
  __shared__ int32_t smem_warp_totals[4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int token = tid >> 4;
  const int lane16 = tid & 15;

  if (tid < NUM_EXPERTS) {
    smem_counts[tid] = 0;
  }
  __syncthreads_lm();

  // Phase 1: Half-warp parallel Ballot-Argmax Top-8 + Renorm + Shared Histogram
  int picked_expert = -1;
  if ((token & ~1) < num_tokens) {
    const int row = min(token, num_tokens - 1);
    float w_lane;
    int id_lane;
    subwarp_ballot_topk<T, 16, 8, RENORMALIZE, 8>(
        gating_output + static_cast<int64_t>(row) * NUM_EXPERTS, TOPK, w_lane, id_lane);

    if (token < num_tokens && lane16 < TOPK) {
      const int flat = token * TOPK + lane16;
      topk_weights[flat] = w_lane;
      topk_ids[flat] = id_lane;
      atomicAdd(&smem_counts[id_lane], 1);
      picked_expert = id_lane;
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

  if (tid < NUM_EXPERTS) {
    int warp_base = 0;
#pragma unroll
    for (int prev = 0; prev < 3; ++prev) {
      if (prev < warp_id) warp_base += smem_warp_totals[prev];
    }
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
  if (picked_expert >= 0) {
    const int e = picked_expert;
    const int pos = smem_offsets[e] * block_size + atomicAdd(&smem_counts[e], -1) - 1;
    sorted_token_ids[pos] = token * TOPK + lane16;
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
  __shared__ int32_t smem_warp_totals[4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid < NUM_EXPERTS) {
    smem_counts[tid] = 0;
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

  if (tid < NUM_EXPERTS) {
    int warp_base = 0;
#pragma unroll
    for (int prev = 0; prev < 3; ++prev) {
      if (prev < warp_id) warp_base += smem_warp_totals[prev];
    }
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
    const int pos = smem_offsets[e] * block_size + atomicAdd(&smem_counts[e], -1) - 1;
    sorted_token_ids[pos] = flat;
  }
}

template <typename T, int EXPERTS, int LANES>
void launch_topk_softmax(
    const T* logits, float* weights, int32_t* ids,
    int tokens, int topk, bool renormalize, musaStream_t stream) {
  auto run = [&](auto warps_tag, auto renorm_tag) {
    constexpr int WARPS = decltype(warps_tag)::value;
    constexpr bool RENORMALIZE = decltype(renorm_tag)::value;
    constexpr int TPB = WARPS * 32 / LANES;
    const int blocks = (tokens + TPB - 1) / TPB;
    if constexpr (EXPERTS == 128) {
      if (topk == 8) {
        fused_topk_softmax_renorm_kernel<T, EXPERTS, LANES, WARPS, RENORMALIZE, 8>
            <<<blocks, WARPS * 32, 0, stream>>>(logits, weights, ids, tokens, topk);
        return;
      }
    }
    fused_topk_softmax_renorm_kernel<T, EXPERTS, LANES, WARPS, RENORMALIZE>
        <<<blocks, WARPS * 32, 0, stream>>>(logits, weights, ids, tokens, topk);
  };
  auto dispatch = [&](auto warps_tag) {
    if (renormalize) run(warps_tag, std::true_type{});
    else run(warps_tag, std::false_type{});
  };
  if (tokens <= 64) dispatch(std::integral_constant<int, 1>{});
  else dispatch(std::integral_constant<int, 4>{});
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
  TVM_FFI_ICHECK_EQ(topk_weights.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2);
  const int num_tokens = static_cast<int>(gating_output.size(0));
  const int num_experts = static_cast<int>(gating_output.size(1));
  const int topk = static_cast<int>(topk_weights.size(1));
  const int device_id = gating_output.device().device_id;
  TVM_FFI_ICHECK_EQ(topk_weights.device().device_id, device_id);
  TVM_FFI_ICHECK_EQ(topk_ids.device().device_id, device_id);
  TVM_FFI_ICHECK_EQ(topk_weights.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(topk_ids.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(topk_ids.size(1), topk);
  TVM_FFI_ICHECK(topk == 1 || topk == 2 || topk == 4 || topk == 6 || topk == 8)
      << "Unsupported topk";
  TVM_FFI_ICHECK_EQ(topk_weights.dtype().code, kDLFloat);
  TVM_FFI_ICHECK_EQ(topk_weights.dtype().bits, 32);
  TVM_FFI_ICHECK_EQ(topk_ids.dtype().code, kDLInt);
  TVM_FFI_ICHECK_EQ(topk_ids.dtype().bits, 32);
  if (num_tokens == 0) return;

  tvm::ffi::MUSADeviceGuard guard(device_id);
  musaStream_t stream = current_musa_stream(device_id);
  auto* weights = static_cast<float*>(topk_weights.data_ptr());
  auto* ids = static_cast<int32_t*>(topk_ids.data_ptr());
  const DLDataType dt = gating_output.dtype();
  auto dispatch = [&](auto type_tag) {
    using T = decltype(type_tag);
    const auto* logits = static_cast<const T*>(gating_output.data_ptr());
    auto launch = [&](auto experts_tag, auto lanes_tag) {
      launch_topk_softmax<T, decltype(experts_tag)::value, decltype(lanes_tag)::value>(
          logits, weights, ids, num_tokens, topk, renormalize, stream);
    };
    using L8 = std::integral_constant<int, 8>;
    switch (num_experts) {
      case 8: launch(L8{}, L8{}); break;
      case 16: launch(std::integral_constant<int, 16>{}, L8{}); break;
      case 32: launch(std::integral_constant<int, 32>{}, L8{}); break;
      case 64: launch(std::integral_constant<int, 64>{}, L8{}); break;
      case 128: launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{}); break;
      case 256: launch(std::integral_constant<int, 256>{}, std::integral_constant<int, 32>{}); break;
      default: TVM_FFI_THROW(ValueError) << "Unsupported expert count";
    }
  };

  if (dt.code == kDLFloat && dt.bits == 32) dispatch(float{});
  else if (dt.code == kDLBfloat && dt.bits == 16) dispatch(__mt_bfloat16{});
  else if (dt.code == kDLFloat && dt.bits == 16) dispatch(half{});
  else TVM_FFI_THROW(ValueError) << "Unsupported gating_output dtype";
  check_musa_last_error("fused_topk_softmax_renorm");
}

template <typename T, int NUM_EXPERTS>
__global__ void fused_grouped_topk_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ correction_bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int topk,
    int num_groups,
    int topk_group,
    bool sigmoid,
    bool renormalize,
    float routed_scaling_factor) {
  constexpr int VALUES_PER_LANE = NUM_EXPERTS / kWarpSize;
  constexpr unsigned FULL_WARP = 0xffffffffu;
  __shared__ float group_scores[NUM_EXPERTS];
  __shared__ float selected_weights[NUM_EXPERTS];
  const int lane = threadIdx.x;
  const int first_expert = lane * VALUES_PER_LANE;
  const T* row = logits + static_cast<int64_t>(blockIdx.x) * NUM_EXPERTS;
  const int64_t output_offset = static_cast<int64_t>(blockIdx.x) * topk;
  const bool biased = correction_bias != nullptr;

  unsigned masked = 0;
  float weights[VALUES_PER_LANE];
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    const float logit = to_float(row[first_expert + i]);
    const uint32_t bits = __float_as_uint(logit);
    const bool is_masked = bits == 0xff800000u || (bits & 0x7fffffffu) > 0x7f800000u;
    weights[i] = is_masked ? -INFINITY : logit;
    masked |= static_cast<unsigned>(is_masked) << i;
  }
  if (sigmoid) {
#pragma unroll
    for (int i = 0; i < VALUES_PER_LANE; ++i) {
      const float denom = 1.0f + __musa_exp2_f(-weights[i] * 1.4426950408889634f);
      const float inv = __frcp_rn(denom);
      weights[i] = __float_as_uint(denom) == 0x7f800000u ? 0.0f : inv * (2.0f - denom * inv);
    }
  } else {
    float local_max = -INFINITY;
#pragma unroll
    for (int i = 0; i < VALUES_PER_LANE; ++i) {
      local_max = fmaxf(local_max, weights[i]);
    }
    const float row_max = subwarp_reduce_max<kWarpSize>(local_max);
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VALUES_PER_LANE; ++i) {
      weights[i] = softmax_mass(weights[i], row_max);
      local_sum += weights[i];
    }
    const float row_sum = warp_reduce_sum(local_sum);
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
#pragma unroll
    for (int i = 0; i < VALUES_PER_LANE; ++i) {
      weights[i] *= inv_sum;
    }
  }

  float choices[VALUES_PER_LANE];
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    const float choice = biased ? weights[i] + correction_bias[first_expert + i] : weights[i];
    const uint32_t bits = __float_as_uint(choice);
    const bool is_masked = (masked & (1u << i)) || bits == 0xff800000u ||
        (bits & 0x7fffffffu) > 0x7f800000u;
    choices[i] = is_masked ? -INFINITY : choice;
    weights[i] = is_masked ? 0.0f : weights[i];
  }

  const int group_size = NUM_EXPERTS / num_groups;
  const int group_shift = __ffs(group_size) - 1;
  const int experts_per_chunk = min(VALUES_PER_LANE, group_size);
  const int lanes_per_group = max(1, group_size / VALUES_PER_LANE);
  for (int chunk = 0; chunk < VALUES_PER_LANE; chunk += experts_per_chunk) {
    float best = -INFINITY;
    float second = -INFINITY;
    for (int i = chunk; i < chunk + experts_per_chunk; ++i) {
      second = fmaxf(second, fminf(best, choices[i]));
      best = fmaxf(best, choices[i]);
    }
    for (int offset = lanes_per_group / 2; offset > 0; offset >>= 1) {
      const float peer_best = __shfl_xor_sync(FULL_WARP, best, offset);
      if (biased) {
        const float peer_second = __shfl_xor_sync(FULL_WARP, second, offset);
        second = fmaxf(fmaxf(second, peer_second), fminf(best, peer_best));
      }
      best = fmaxf(best, peer_best);
    }
    if ((lane & (lanes_per_group - 1)) == 0) {
      const bool sum_best_two = biased && __float_as_uint(best) != 0x7f800000u;
      group_scores[(first_expert + chunk) >> group_shift] = sum_best_two ? best + second : best;
    }
  }
  __syncthreads_lm();

  unsigned available = 0;
  for (int chunk = 0; chunk < VALUES_PER_LANE; chunk += experts_per_chunk) {
    const int group = (first_expert + chunk) >> group_shift;
    const float score = group_scores[group];
    int rank = 0;
    for (int other = 0; other < num_groups; ++other) {
      const float peer = group_scores[other];
      rank += peer > score || (peer == score && other < group);
    }
    if (rank < topk_group) {
      available |= ((1u << experts_per_chunk) - 1) << chunk;
    }
  }

  float weight_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < VALUES_PER_LANE; ++i) {
    if (!(available & (1u << i))) {
      choices[i] = -INFINITY;
    }
  }
  for (int k = 0; k < topk; ++k) {
    float best = -INFINITY;
#pragma unroll
    for (int i = 0; i < VALUES_PER_LANE; ++i) {
      best = fmaxf(best, choices[i]);
    }
    const float max_choice = subwarp_reduce_max<kWarpSize>(best);
    const int winning_lane = __ffs(__ballot_sync(FULL_WARP, best == max_choice && available != 0)) - 1;
    int local_expert = 0;
    float local_weight = 0.0f;
    if (lane == winning_lane) {
      unsigned ties = 0;
#pragma unroll
      for (int i = 0; i < VALUES_PER_LANE; ++i) {
        ties |= static_cast<unsigned>(choices[i] == max_choice) << i;
      }
      local_expert = __ffs(ties & available) - 1;
      available &= ~(1u << local_expert);
#pragma unroll
      for (int i = 0; i < VALUES_PER_LANE; ++i) {
        if (i == local_expert) {
          choices[i] = -INFINITY;
          local_weight = weights[i];
        }
      }
    }
    const int winning_expert = winning_lane * VALUES_PER_LANE +
        __shfl_sync(FULL_WARP, local_expert, winning_lane);
    const float weight = __shfl_sync(FULL_WARP, local_weight, winning_lane);
    weight_sum += weight;
    if (lane == k % kWarpSize) {
      topk_ids[output_offset + k] = winning_expert;
      selected_weights[k] = weight;
    }
  }
  __syncthreads_lm();
  const float inv_sum = !renormalize ? 1.0f : weight_sum > 0.0f ? 1.0f / weight_sum : 0.0f;
  for (int k = lane; k < topk; k += kWarpSize) {
    topk_weights[output_offset + k] = selected_weights[k] * inv_sum * routed_scaling_factor;
  }
}

void fused_grouped_topk_entry(
    tvm::ffi::TensorView gating_output,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> correction_bias,
    int64_t num_groups,
    int64_t topk_group,
    bool sigmoid,
    bool renormalize,
    double routed_scaling_factor) {
  MF_CHECK_MUSA_CONTIGUOUS(gating_output);
  MF_CHECK_MUSA_CONTIGUOUS(topk_weights);
  MF_CHECK_MUSA_CONTIGUOUS(topk_ids);
  TVM_FFI_ICHECK_EQ(gating_output.ndim(), 2);
  const int64_t num_tokens = gating_output.size(0);
  const int64_t num_experts = gating_output.size(1);
  const int device_id = gating_output.device().device_id;
  TVM_FFI_ICHECK(num_experts == 128 || num_experts == 256);
  TVM_FFI_ICHECK(num_groups > 0 && num_experts % num_groups == 0);
  TVM_FFI_ICHECK(topk_group > 0 && topk_group <= num_groups);
  TVM_FFI_ICHECK_EQ(topk_weights.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2);
  const int64_t topk = topk_weights.size(1);
  const int64_t group_size = num_experts / num_groups;
  TVM_FFI_ICHECK(topk > 0 && topk <= group_size * topk_group);
  TVM_FFI_ICHECK(topk_weights.size(0) == num_tokens && topk_ids.size(0) == num_tokens);
  TVM_FFI_ICHECK_EQ(topk_ids.size(1), topk);
  TVM_FFI_ICHECK(topk_weights.dtype() == DLDataType({kDLFloat, 32, 1}));
  TVM_FFI_ICHECK(topk_ids.dtype() == DLDataType({kDLInt, 32, 1}));
  TVM_FFI_ICHECK(topk_weights.device().device_id == device_id && topk_ids.device().device_id == device_id);
  const float* bias = nullptr;
  if (correction_bias.has_value()) {
    const auto& tensor = correction_bias.value();
    MF_CHECK_MUSA_CONTIGUOUS(tensor);
    TVM_FFI_ICHECK(group_size >= 2);
    TVM_FFI_ICHECK(tensor.ndim() == 1 && tensor.size(0) == num_experts);
    TVM_FFI_ICHECK(tensor.dtype() == DLDataType({kDLFloat, 32, 1}));
    TVM_FFI_ICHECK_EQ(tensor.device().device_id, device_id);
    bias = static_cast<const float*>(tensor.data_ptr());
  }

  if (num_tokens == 0) {
    return;
  }
  tvm::ffi::MUSADeviceGuard guard(device_id);
  const musaStream_t stream = current_musa_stream(device_id);
  auto launch = [&](auto type_tag, auto experts_tag) {
    using T = decltype(type_tag);
    constexpr int EXPERTS = decltype(experts_tag)::value;
    fused_grouped_topk_kernel<T, EXPERTS><<<num_tokens, kWarpSize, 0, stream>>>(
        static_cast<const T*>(gating_output.data_ptr()), bias,
        static_cast<float*>(topk_weights.data_ptr()), static_cast<int32_t*>(topk_ids.data_ptr()),
        topk, num_groups, topk_group, sigmoid, renormalize, routed_scaling_factor);
  };
  auto dispatch = [&](auto type_tag) {
    if (num_experts == 128) {
      launch(type_tag, std::integral_constant<int, 128>{});
    } else {
      launch(type_tag, std::integral_constant<int, 256>{});
    }
  };
  const DLDataType dt = gating_output.dtype();
  if (dt == DLDataType({kDLFloat, 32, 1})) {
    dispatch(float{});
  } else if (dt == DLDataType({kDLBfloat, 16, 1})) {
    dispatch(__mt_bfloat16{});
  } else if (dt == DLDataType({kDLFloat, 16, 1})) {
    dispatch(half{});
  } else {
    TVM_FFI_THROW(ValueError) << "Unsupported gating_output dtype";
  }
  check_musa_last_error("fused_grouped_topk");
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
    auto launch_single = [&](auto type_tag) {
      using T = decltype(type_tag);
      const T* g_ptr = static_cast<const T*>(gating_output.data_ptr());
      auto run = [&](auto th_tag, auto renorm_tag, auto map_tag) {
        constexpr int NT = decltype(th_tag)::value;
        constexpr bool RN = decltype(renorm_tag)::value;
        constexpr bool HM = decltype(map_tag)::value;
        fused_topk_renorm_align_single_cta_kernel<T, NT, RN, HM>
            <<<dim3(1), dim3(NT), 0, stream>>>(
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
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_grouped_topk, fused_grouped_topk_entry);

}  // namespace moe_fusion
