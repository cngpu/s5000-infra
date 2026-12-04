#include "common.h"

namespace moe_fusion {

constexpr float kFp8Max = 448.0f;
constexpr float kFp8MaxInv = 1.0f / 448.0f;

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum_fast(float val, float* smem_warps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem_warps[warp] = val;
  }
  __syncthreads_lm();

  if (warp == 0) {
    float v = (lane < NUM_WARPS) ? smem_warps[lane] : 0.0f;
    if constexpr (NUM_WARPS > 16) v += __shfl_xor_sync(0xffffffffu, v, 16);
    if constexpr (NUM_WARPS > 8)  v += __shfl_xor_sync(0xffffffffu, v, 8);
    if constexpr (NUM_WARPS > 4)  v += __shfl_xor_sync(0xffffffffu, v, 4);
    if constexpr (NUM_WARPS > 2)  v += __shfl_xor_sync(0xffffffffu, v, 2);
    if constexpr (NUM_WARPS > 1)  v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (lane == 0) {
      smem_warps[0] = v;
    }
  }
  __syncthreads_lm();
  return smem_warps[0];
}

// Single-pass register-resident Fused (Residual Add +) RMSNorm + 1x128 FP8 E4M3 Group Quant!
// Grid: (num_tokens,), Block: (NUM_WARPS * 32,)
// Each 16-thread half-warp owns GROUPS_PER_SUBWARP contiguous 128-element groups.
// Every element is read ONCE from global memory, kept in FP32 registers across the
// single block_reduce_sum_fast, normalized, half-warp max-reduced (zero barrier!),
// and written directly to FP8 E4M3 via LSU.ST.B64 (slc=new) + FP32 scale!
template <
    typename T,
    int HIDDEN_SIZE,
    int NUM_WARPS,
    int GROUPS_PER_SUBWARP,
    bool HAS_RESIDUAL,
    bool WRITE_BF16_OUT,
    bool TRANSPOSED_SCALE,
    bool SCALE_UE8M0>
__global__ __launch_bounds__(NUM_WARPS * 32)
void fused_rmsnorm_fp8_g128_reg_kernel(
    const T* input,
    const T* residual,
    T* residual_out,
    const T* __restrict__ weight,
    __mt_fp8_e4m3* __restrict__ out_q,
    float* __restrict__ out_s,
    T* __restrict__ out_bf16,
    int num_tokens,
    float eps,
    float quant_eps) {
  constexpr int GROUP_SIZE = 128;
  constexpr int ELEMS = 8;
  constexpr int NUM_SUBWARPS = NUM_WARPS * 2;
  constexpr int NUM_GROUPS = HIDDEN_SIZE / GROUP_SIZE;
  static_assert(NUM_SUBWARPS * GROUPS_PER_SUBWARP == NUM_GROUPS);

  __shared__ float smem_warps[NUM_WARPS];

  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int subwarp_id = tid >> 4;
  const int lane = tid & 15;

  const int64_t row_off = static_cast<int64_t>(token) * HIDDEN_SIZE;
  const T* x_row = input + row_off;
  const T* res_row = HAS_RESIDUAL ? (residual + row_off) : nullptr;
  T* res_out_row = HAS_RESIDUAL ? (residual_out + row_off) : nullptr;
  __mt_fp8_e4m3* q_row = out_q + row_off;
  T* bf16_row = WRITE_BF16_OUT ? (out_bf16 + row_off) : nullptr;

  float h_reg[GROUPS_PER_SUBWARP][ELEMS];
  float w_reg[GROUPS_PER_SUBWARP][ELEMS];
  float local_sq = 0.0f;

  // Pass 1: Single global load + residual add + residual store + sum_sq
#pragma unroll
  for (int g_it = 0; g_it < GROUPS_PER_SUBWARP; ++g_it) {
    const int group_idx = subwarp_id + g_it * NUM_SUBWARPS;
    const int col = group_idx * GROUP_SIZE + lane * ELEMS;

    Pack8<T> x_pack;
    x_pack.v = ld_global_b128_byp(x_row + col);
    Pack8<T> w_pack;
    w_pack.v = ld_global_b128_cached(weight + col);

    float xf[ELEMS];
    unpack8_to_float(x_pack, xf);
    unpack8_to_float(w_pack, w_reg[g_it]);

    if constexpr (HAS_RESIDUAL) {
      Pack8<T> r_pack;
      r_pack.v = ld_global_b128_byp(res_row + col);
      float rf[ELEMS];
      unpack8_to_float(r_pack, rf);
#pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        const float sum_v = xf[i] + rf[i];
        h_reg[g_it][i] = sum_v;
        local_sq = fmaf(sum_v, sum_v, local_sq);
      }
      Pack8<T> new_res = pack8_from_float<T>(h_reg[g_it]);
      st_global_b128(res_out_row + col, new_res.v);
    } else {
#pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        h_reg[g_it][i] = xf[i];
        local_sq = fmaf(xf[i], xf[i], local_sq);
      }
    }
  }

  // Block-wide variance reduction
  const float total_sq = block_reduce_sum_fast<NUM_WARPS>(local_sq, smem_warps);
  constexpr float kInvH = 1.0f / static_cast<float>(HIDDEN_SIZE);
  const float inv_rms = fast_rsqrt(total_sq * kInvH + eps);

  // Pass 2: Normalize + 1x128 FP8 quant strictly in registers (ZERO global reads!)
#pragma unroll
  for (int g_it = 0; g_it < GROUPS_PER_SUBWARP; ++g_it) {
    const int group_idx = subwarp_id + g_it * NUM_SUBWARPS;
    const int col = group_idx * GROUP_SIZE + lane * ELEMS;

    float y[ELEMS];
    float local_amax = quant_eps;
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      const float val = (h_reg[g_it][i] * inv_rms) * w_reg[g_it][i];
      y[i] = val;
      local_amax = fmaxf(local_amax, fabsf(val));
    }

    if constexpr (WRITE_BF16_OUT) {
      Pack8<T> bf16_pack = pack8_from_float<T>(y);
      st_global_b128(bf16_row + col, bf16_pack.v);
    }

    const float group_amax = fmaxf(subwarp_reduce_max<16>(local_amax), quant_eps);

    float scale_out, inv_scale;
    if constexpr (SCALE_UE8M0) {
      const int exp_s = fast_log2_ceil(group_amax * kFp8MaxInv);
      scale_out = fast_pow2(exp_s);
      inv_scale = fast_pow2(-exp_s);
    } else {
      scale_out = group_amax * kFp8MaxInv;
      inv_scale = kFp8Max / group_amax;
    }

    if (lane == 0) {
      if constexpr (TRANSPOSED_SCALE) {
        out_s[static_cast<int64_t>(group_idx) * num_tokens + token] = scale_out;
      } else {
        out_s[static_cast<int64_t>(token) * NUM_GROUPS + group_idx] = scale_out;
      }
    }

    const uint64_t packed_fp8 = pack_fp8x8(y, inv_scale);
    st_global_b64_slc_new(reinterpret_cast<uint64_t*>(q_row + col), packed_fp8);
  }
}

// Generic fallback for any hidden_size % 128 == 0
template <
    typename T,
    bool HAS_RESIDUAL,
    bool WRITE_BF16_OUT,
    bool TRANSPOSED_SCALE,
    bool SCALE_UE8M0>
__global__ __launch_bounds__(256)
void fused_rmsnorm_fp8_g128_generic_kernel(
    const T* input,
    const T* residual,
    T* residual_out,
    const T* __restrict__ weight,
    __mt_fp8_e4m3* __restrict__ out_q,
    float* __restrict__ out_s,
    T* __restrict__ out_bf16,
    int num_tokens,
    int hidden_size,
    float eps,
    float quant_eps) {
  constexpr int NUM_WARPS = 8;
  constexpr int NUM_SUBWARPS = 16;
  constexpr int GROUP_SIZE = 128;
  constexpr int ELEMS = 8;

  __shared__ float smem_warps[NUM_WARPS];

  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int subwarp_id = tid >> 4;
  const int lane = tid & 15;
  const int num_groups = hidden_size / GROUP_SIZE;

  const int64_t row_off = static_cast<int64_t>(token) * hidden_size;
  const T* x_row = input + row_off;
  const T* res_row = HAS_RESIDUAL ? (residual + row_off) : nullptr;
  T* res_out_row = HAS_RESIDUAL ? (residual_out + row_off) : nullptr;
  __mt_fp8_e4m3* q_row = out_q + row_off;
  T* bf16_row = WRITE_BF16_OUT ? (out_bf16 + row_off) : nullptr;

  float local_sq = 0.0f;
  for (int group_idx = subwarp_id; group_idx < num_groups; group_idx += NUM_SUBWARPS) {
    const int col = group_idx * GROUP_SIZE + lane * ELEMS;
    Pack8<T> x_pack;
    x_pack.v = ld_global_b128_cached(x_row + col);
    float xf[ELEMS];
    unpack8_to_float(x_pack, xf);
    if constexpr (HAS_RESIDUAL) {
      Pack8<T> r_pack;
      r_pack.v = ld_global_b128_cached(res_row + col);
      float rf[ELEMS];
      unpack8_to_float(r_pack, rf);
      float hf[ELEMS];
#pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        hf[i] = xf[i] + rf[i];
        local_sq = fmaf(hf[i], hf[i], local_sq);
      }
      Pack8<T> new_res = pack8_from_float<T>(hf);
      st_global_b128(res_out_row + col, new_res.v);
    } else {
#pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        local_sq = fmaf(xf[i], xf[i], local_sq);
      }
    }
  }

  const float total_sq = block_reduce_sum_fast<NUM_WARPS>(local_sq, smem_warps);
  const float inv_rms = fast_rsqrt(total_sq / static_cast<float>(hidden_size) + eps);

  for (int group_idx = subwarp_id; group_idx < num_groups; group_idx += NUM_SUBWARPS) {
    const int col = group_idx * GROUP_SIZE + lane * ELEMS;
    Pack8<T> h_pack, w_pack;
    h_pack.v = ld_global_b128_cached((HAS_RESIDUAL ? res_out_row : x_row) + col);
    w_pack.v = ld_global_b128_cached(weight + col);
    float hf[ELEMS], wf[ELEMS], y[ELEMS];
    unpack8_to_float(h_pack, hf);
    unpack8_to_float(w_pack, wf);
    float local_amax = quant_eps;
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      const float val = (hf[i] * inv_rms) * wf[i];
      y[i] = val;
      local_amax = fmaxf(local_amax, fabsf(val));
    }
    if constexpr (WRITE_BF16_OUT) {
      Pack8<T> bf16_pack = pack8_from_float<T>(y);
      st_global_b128(bf16_row + col, bf16_pack.v);
    }
    const float group_amax = fmaxf(subwarp_reduce_max<16>(local_amax), quant_eps);
    float scale_out, inv_scale;
    if constexpr (SCALE_UE8M0) {
      const int exp_s = fast_log2_ceil(group_amax * kFp8MaxInv);
      scale_out = fast_pow2(exp_s);
      inv_scale = fast_pow2(-exp_s);
    } else {
      scale_out = group_amax * kFp8MaxInv;
      inv_scale = kFp8Max / group_amax;
    }
    if (lane == 0) {
      if constexpr (TRANSPOSED_SCALE) {
        out_s[static_cast<int64_t>(group_idx) * num_tokens + token] = scale_out;
      } else {
        out_s[static_cast<int64_t>(token) * num_groups + group_idx] = scale_out;
      }
    }
    const uint64_t packed_fp8 = pack_fp8x8(y, inv_scale);
    st_global_b64_slc_new(reinterpret_cast<uint64_t*>(q_row + col), packed_fp8);
  }
}

template <typename T, bool HAS_RESIDUAL, bool WRITE_BF16_OUT, bool TRANSPOSED_SCALE, bool SCALE_UE8M0>
void launch_rmsnorm_fp8_g128(
    const T* input_ptr,
    const T* res_ptr,
    T* res_out_ptr,
    const T* weight_ptr,
    __mt_fp8_e4m3* out_q_ptr,
    float* out_s_ptr,
    T* out_bf16_ptr,
    int num_tokens,
    int hidden_size,
    float eps,
    float quant_eps,
    musaStream_t stream) {
  const dim3 grid(num_tokens);
  if (hidden_size == 2048) {
    fused_rmsnorm_fp8_g128_reg_kernel<T, 2048, 8, 1, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(256), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, eps, quant_eps);
  } else if (hidden_size == 4096) {
    fused_rmsnorm_fp8_g128_reg_kernel<T, 4096, 16, 1, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(512), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, eps, quant_eps);
  } else if (hidden_size == 7168) {
    fused_rmsnorm_fp8_g128_reg_kernel<T, 7168, 14, 2, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(448), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, eps, quant_eps);
  } else if (hidden_size == 1024) {
    fused_rmsnorm_fp8_g128_reg_kernel<T, 1024, 4, 1, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(128), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, eps, quant_eps);
  } else if (hidden_size == 3072) {
    fused_rmsnorm_fp8_g128_reg_kernel<T, 3072, 12, 1, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(384), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, eps, quant_eps);
  } else if (hidden_size == 5120) {
    fused_rmsnorm_fp8_g128_reg_kernel<T, 5120, 10, 2, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(320), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, eps, quant_eps);
  } else {
    fused_rmsnorm_fp8_g128_generic_kernel<T, HAS_RESIDUAL, WRITE_BF16_OUT, TRANSPOSED_SCALE, SCALE_UE8M0>
        <<<grid, dim3(256), 0, stream>>>(
            input_ptr, res_ptr, res_out_ptr, weight_ptr, out_q_ptr, out_s_ptr, out_bf16_ptr, num_tokens, hidden_size, eps, quant_eps);
  }
  check_musa_last_error("fused_rmsnorm_fp8_g128");
}

void fused_rmsnorm_fp8_group_quant_entry(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView residual_out,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_s,
    tvm::ffi::TensorView out_bf16,
    bool has_residual,
    bool write_bf16_out,
    double eps,
    double quant_eps,
    bool is_scale_transposed,
    bool scale_ue8m0) {
  MF_CHECK_MUSA_CONTIGUOUS(input);
  MF_CHECK_MUSA_CONTIGUOUS(weight);
  MF_CHECK_MUSA_CONTIGUOUS(out_q);
  MF_CHECK_MUSA_CONTIGUOUS(out_s);
  TVM_FFI_ICHECK_EQ(input.ndim(), 2);
  TVM_FFI_ICHECK_EQ(weight.ndim(), 1);
  TVM_FFI_ICHECK_EQ(out_q.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_s.ndim(), 2);

  const int num_tokens = static_cast<int>(input.size(0));
  const int hidden_size = static_cast<int>(input.size(1));
  TVM_FFI_ICHECK_EQ(hidden_size % 128, 0);
  TVM_FFI_ICHECK_EQ(weight.size(0), hidden_size);
  TVM_FFI_ICHECK_EQ(out_q.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out_q.size(1), hidden_size);
  const int num_groups = hidden_size / 128;

  if (is_scale_transposed) {
    TVM_FFI_ICHECK_EQ(out_s.size(0), num_groups);
    TVM_FFI_ICHECK_EQ(out_s.size(1), num_tokens);
  } else {
    TVM_FFI_ICHECK_EQ(out_s.size(0), num_tokens);
    TVM_FFI_ICHECK_EQ(out_s.size(1), num_groups);
  }
  if (has_residual) {
    MF_CHECK_MUSA_CONTIGUOUS(residual);
    MF_CHECK_MUSA_CONTIGUOUS(residual_out);
    TVM_FFI_ICHECK_EQ(residual.ndim(), 2);
    TVM_FFI_ICHECK_EQ(residual.size(0), num_tokens);
    TVM_FFI_ICHECK_EQ(residual.size(1), hidden_size);
    TVM_FFI_ICHECK_EQ(residual.device().device_id, input.device().device_id);
    TVM_FFI_ICHECK_EQ(residual.dtype().code, input.dtype().code);
    TVM_FFI_ICHECK_EQ(residual.dtype().bits, input.dtype().bits);
    TVM_FFI_ICHECK_EQ(residual.dtype().lanes, input.dtype().lanes);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16, 0);
    TVM_FFI_ICHECK_EQ(residual_out.ndim(), 2);
    TVM_FFI_ICHECK_EQ(residual_out.size(0), num_tokens);
    TVM_FFI_ICHECK_EQ(residual_out.size(1), hidden_size);
    TVM_FFI_ICHECK_EQ(residual_out.device().device_id, input.device().device_id);
    TVM_FFI_ICHECK_EQ(residual_out.dtype().code, input.dtype().code);
    TVM_FFI_ICHECK_EQ(residual_out.dtype().bits, input.dtype().bits);
    TVM_FFI_ICHECK_EQ(residual_out.dtype().lanes, input.dtype().lanes);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(residual_out.data_ptr()) % 16, 0);
  }
  if (write_bf16_out) {
    MF_CHECK_MUSA_CONTIGUOUS(out_bf16);
    TVM_FFI_ICHECK_EQ(out_bf16.size(0), num_tokens);
    TVM_FFI_ICHECK_EQ(out_bf16.size(1), hidden_size);
  }

  if (num_tokens == 0 || hidden_size == 0) {
    return;
  }

  tvm::ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = current_musa_stream(input.device().device_id);

  auto* out_q_ptr = static_cast<__mt_fp8_e4m3*>(out_q.data_ptr());
  auto* out_s_ptr = static_cast<float*>(out_s.data_ptr());
  const float eps_f = static_cast<float>(eps);
  const float qeps_f = static_cast<float>(quant_eps);
  const DLDataType dt = input.dtype();

  auto dispatch_all = [&](auto type_tag) {
    using T = decltype(type_tag);
    const T* in_ptr = static_cast<const T*>(input.data_ptr());
    const T* res_ptr = has_residual ? static_cast<const T*>(residual.data_ptr()) : nullptr;
    T* res_out_ptr = has_residual ? static_cast<T*>(residual_out.data_ptr()) : nullptr;
    const T* w_ptr = static_cast<const T*>(weight.data_ptr());
    T* bf16_ptr = write_bf16_out ? static_cast<T*>(out_bf16.data_ptr()) : nullptr;

    auto dispatch_s = [&](auto hr_tag, auto wb_tag) {
      constexpr bool HR = decltype(hr_tag)::value;
      constexpr bool WB = decltype(wb_tag)::value;
      if (!is_scale_transposed && !scale_ue8m0) {
        launch_rmsnorm_fp8_g128<T, HR, WB, false, false>(
            in_ptr, res_ptr, res_out_ptr, w_ptr, out_q_ptr, out_s_ptr, bf16_ptr, num_tokens, hidden_size, eps_f, qeps_f, stream);
      } else if (is_scale_transposed && !scale_ue8m0) {
        launch_rmsnorm_fp8_g128<T, HR, WB, true, false>(
            in_ptr, res_ptr, res_out_ptr, w_ptr, out_q_ptr, out_s_ptr, bf16_ptr, num_tokens, hidden_size, eps_f, qeps_f, stream);
      } else if (!is_scale_transposed && scale_ue8m0) {
        launch_rmsnorm_fp8_g128<T, HR, WB, false, true>(
            in_ptr, res_ptr, res_out_ptr, w_ptr, out_q_ptr, out_s_ptr, bf16_ptr, num_tokens, hidden_size, eps_f, qeps_f, stream);
      } else {
        launch_rmsnorm_fp8_g128<T, HR, WB, true, true>(
            in_ptr, res_ptr, res_out_ptr, w_ptr, out_q_ptr, out_s_ptr, bf16_ptr, num_tokens, hidden_size, eps_f, qeps_f, stream);
      }
    };

    if (has_residual && !write_bf16_out) {
      dispatch_s(std::true_type{}, std::false_type{});
    } else if (has_residual && write_bf16_out) {
      dispatch_s(std::true_type{}, std::true_type{});
    } else if (!has_residual && !write_bf16_out) {
      dispatch_s(std::false_type{}, std::false_type{});
    } else {
      dispatch_s(std::false_type{}, std::true_type{});
    }
  };

  if (dt.code == kDLBfloat && dt.bits == 16) {
    dispatch_all(__mt_bfloat16{});
  } else if (dt.code == kDLFloat && dt.bits == 16) {
    dispatch_all(half{});
  } else {
    TVM_FFI_THROW(ValueError) << "Unsupported dtype (expected bf16 or fp16)";
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_rmsnorm_fp8_group_quant, fused_rmsnorm_fp8_group_quant_entry);

}  // namespace moe_fusion
