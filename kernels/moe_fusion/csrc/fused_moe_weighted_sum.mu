#include "common.h"

namespace moe_fusion {

template <typename WType>
__device__ __forceinline__ float load_weight_fp32(const WType* ptr, int64_t idx) {
  return to_float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_weight_fp32<float>(const float* ptr, int64_t idx) {
  return ptr[idx];
}

// Specialized vectorized bf16x8/fp16x8 MoE weighted/unweighted top-k reduction.
// Grid: (ceil((H/8) / BLOCK_SIZE), T), Block: (BLOCK_SIZE,)
// All threads in a CTA share the same token t, so weights[t, 0..K-1] hit L1/scalar broadcast.
template <typename T, typename WType, int TOPK, bool HAS_WEIGHTS, bool USE_BYP>
__global__ void fused_moe_weighted_sum_vec8_fixed_k_kernel(
    const T* __restrict__ input,
    const WType* __restrict__ weights,
    T* __restrict__ output,
    int64_t hidden_dim,
    int64_t stride_token,
    int64_t stride_topk,
    int64_t out_stride_token,
    float scale) {
  constexpr int VEC = 8;
  const int64_t token = static_cast<int64_t>(blockIdx.y);
  const int64_t chunk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t d = chunk * VEC;
  if (d >= hidden_dim) {
    return;
  }

  const T* base_ptr = input + token * stride_token + d;

  float w_reg[TOPK];
  if constexpr (HAS_WEIGHTS) {
    const WType* w_base = weights + token * TOPK;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      w_reg[k] = load_weight_fp32(w_base, k) * scale;
    }
  }

  float acc[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    acc[i] = 0.0f;
  }

  // Pipelined 4-way load batching for high memory-level parallelism on S5000
  if constexpr (TOPK == 8) {
    Pack8<T> p0, p1, p2, p3;
    if constexpr (USE_BYP) {
      p0.v = ld_global_b128_byp(base_ptr + 0 * stride_topk);
      p1.v = ld_global_b128_byp(base_ptr + 1 * stride_topk);
      p2.v = ld_global_b128_byp(base_ptr + 2 * stride_topk);
      p3.v = ld_global_b128_byp(base_ptr + 3 * stride_topk);
    } else {
      p0.v = ld_global_b128_cached(base_ptr + 0 * stride_topk);
      p1.v = ld_global_b128_cached(base_ptr + 1 * stride_topk);
      p2.v = ld_global_b128_cached(base_ptr + 2 * stride_topk);
      p3.v = ld_global_b128_cached(base_ptr + 3 * stride_topk);
    }

    auto accum_pack = [&](const Pack8<T>& p, int k) {
      float f[VEC];
      unpack8_to_float(p, f);
      if constexpr (HAS_WEIGHTS) {
        const float wk = w_reg[k];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] = fmaf(f[i], wk, acc[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] += f[i];
        }
      }
    };

    accum_pack(p0, 0);
    accum_pack(p1, 1);
    accum_pack(p2, 2);
    accum_pack(p3, 3);

    if constexpr (USE_BYP) {
      p0.v = ld_global_b128_byp(base_ptr + 4 * stride_topk);
      p1.v = ld_global_b128_byp(base_ptr + 5 * stride_topk);
      p2.v = ld_global_b128_byp(base_ptr + 6 * stride_topk);
      p3.v = ld_global_b128_byp(base_ptr + 7 * stride_topk);
    } else {
      p0.v = ld_global_b128_cached(base_ptr + 4 * stride_topk);
      p1.v = ld_global_b128_cached(base_ptr + 5 * stride_topk);
      p2.v = ld_global_b128_cached(base_ptr + 6 * stride_topk);
      p3.v = ld_global_b128_cached(base_ptr + 7 * stride_topk);
    }

    accum_pack(p0, 4);
    accum_pack(p1, 5);
    accum_pack(p2, 6);
    accum_pack(p3, 7);
  } else {
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      Pack8<T> p;
      if constexpr (USE_BYP) {
        p.v = ld_global_b128_byp(base_ptr + static_cast<int64_t>(k) * stride_topk);
      } else {
        p.v = ld_global_b128_cached(base_ptr + static_cast<int64_t>(k) * stride_topk);
      }
      float f[VEC];
      unpack8_to_float(p, f);
      if constexpr (HAS_WEIGHTS) {
        const float wk = w_reg[k];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] = fmaf(f[i], wk, acc[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] += f[i];
        }
      }
    }
  }

  if constexpr (!HAS_WEIGHTS) {
    if (scale != 1.0f) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[i] *= scale;
      }
    }
  }

  Pack8<T> out_pack = pack8_from_float<T>(acc);
  st_global_b128(output + token * out_stride_token + d, out_pack.v);
}

// Generic fallback for arbitrary top_k (still vec8)
template <typename T, typename WType, bool HAS_WEIGHTS>
__global__ void fused_moe_weighted_sum_vec8_generic_kernel(
    const T* __restrict__ input,
    const WType* __restrict__ weights,
    T* __restrict__ output,
    int64_t hidden_dim,
    int64_t topk_num,
    int64_t stride_token,
    int64_t stride_topk,
    int64_t out_stride_token,
    float scale) {
  constexpr int VEC = 8;
  const int64_t token = static_cast<int64_t>(blockIdx.y);
  const int64_t chunk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t d = chunk * VEC;
  if (d >= hidden_dim) {
    return;
  }

  const T* base_ptr = input + token * stride_token + d;
  float acc[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    acc[i] = 0.0f;
  }

  for (int64_t k = 0; k < topk_num; ++k) {
    Pack8<T> p;
    p.v = ld_global_b128_byp(base_ptr + k * stride_topk);
    float f[VEC];
    unpack8_to_float(p, f);
    if constexpr (HAS_WEIGHTS) {
      const float wk = load_weight_fp32(weights, token * topk_num + k) * scale;
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[i] = fmaf(f[i], wk, acc[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[i] += f[i];
      }
    }
  }

  if constexpr (!HAS_WEIGHTS) {
    if (scale != 1.0f) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[i] *= scale;
      }
    }
  }

  Pack8<T> out_pack = pack8_from_float<T>(acc);
  st_global_b128(output + token * out_stride_token + d, out_pack.v);
}

inline int choose_block_size(int64_t token_num, int64_t chunks) {
  // Aim to expose >= 56 CTAs to saturate all 56 MPs on MTT S5000
  if (token_num <= 2) {
    return 32;
  } else if (token_num <= 16) {
    return 64;
  } else if (token_num <= 64) {
    return 128;
  }
  return 256;
}

template <typename T, typename WType, bool HAS_WEIGHTS>
void dispatch_moe_weighted_sum(
    const T* input_ptr,
    const WType* weights_ptr,
    T* output_ptr,
    int64_t token_num,
    int64_t topk_num,
    int64_t hidden_dim,
    int64_t stride_token,
    int64_t stride_topk,
    int64_t out_stride_token,
    float scale,
    musaStream_t stream) {
  const int64_t chunks = hidden_dim / 8;
  const int block_size = choose_block_size(token_num, chunks);
  const int grid_x = static_cast<int>((chunks + block_size - 1) / block_size);
  const dim3 grid(grid_x, static_cast<unsigned int>(token_num));
  const dim3 block(block_size);

  if (topk_num == 8) {
    fused_moe_weighted_sum_vec8_fixed_k_kernel<T, WType, 8, HAS_WEIGHTS, true>
        <<<grid, block, 0, stream>>>(
            input_ptr, weights_ptr, output_ptr, hidden_dim,
            stride_token, stride_topk, out_stride_token, scale);
  } else if (topk_num == 4) {
    fused_moe_weighted_sum_vec8_fixed_k_kernel<T, WType, 4, HAS_WEIGHTS, true>
        <<<grid, block, 0, stream>>>(
            input_ptr, weights_ptr, output_ptr, hidden_dim,
            stride_token, stride_topk, out_stride_token, scale);
  } else if (topk_num == 2) {
    fused_moe_weighted_sum_vec8_fixed_k_kernel<T, WType, 2, HAS_WEIGHTS, true>
        <<<grid, block, 0, stream>>>(
            input_ptr, weights_ptr, output_ptr, hidden_dim,
            stride_token, stride_topk, out_stride_token, scale);
  } else if (topk_num == 6) {
    fused_moe_weighted_sum_vec8_fixed_k_kernel<T, WType, 6, HAS_WEIGHTS, true>
        <<<grid, block, 0, stream>>>(
            input_ptr, weights_ptr, output_ptr, hidden_dim,
            stride_token, stride_topk, out_stride_token, scale);
  } else {
    fused_moe_weighted_sum_vec8_generic_kernel<T, WType, HAS_WEIGHTS>
        <<<grid, block, 0, stream>>>(
            input_ptr, weights_ptr, output_ptr, hidden_dim, topk_num,
            stride_token, stride_topk, out_stride_token, scale);
  }
  check_musa_last_error("fused_moe_weighted_sum");
}

void fused_moe_weighted_sum_entry(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView weights,
    bool has_weights,
    double scale) {
  MF_CHECK_MUSA_CONTIGUOUS(input);
  MF_CHECK_MUSA_CONTIGUOUS(output);
  TVM_FFI_ICHECK_EQ(input.ndim(), 3);
  TVM_FFI_ICHECK_EQ(output.ndim(), 2);

  const int64_t token_num = input.size(0);
  const int64_t topk_num = input.size(1);
  const int64_t hidden_dim = input.size(2);
  TVM_FFI_ICHECK_EQ(output.size(0), token_num);
  TVM_FFI_ICHECK_EQ(output.size(1), hidden_dim);
  TVM_FFI_ICHECK_EQ(hidden_dim % 8, 0) << "hidden_dim must be divisible by 8";

  if (token_num == 0 || hidden_dim == 0) {
    return;
  }

  tvm::ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = current_musa_stream(input.device().device_id);

  const int64_t stride_token = input.stride(0);
  const int64_t stride_topk = input.stride(1);
  const int64_t out_stride_token = output.stride(0);
  const float scale_f = static_cast<float>(scale);

  const DLDataType dt = input.dtype();
  TVM_FFI_ICHECK(dt.code == output.dtype().code && dt.bits == output.dtype().bits);

  auto launch_for_type = [&](auto type_tag) {
    using T = decltype(type_tag);
    const T* in_ptr = static_cast<const T*>(input.data_ptr());
    T* out_ptr = static_cast<T*>(output.data_ptr());
    if (!has_weights) {
      dispatch_moe_weighted_sum<T, float, false>(
          in_ptr, nullptr, out_ptr, token_num, topk_num, hidden_dim,
          stride_token, stride_topk, out_stride_token, scale_f, stream);
    } else {
      MF_CHECK_MUSA_CONTIGUOUS(weights);
      TVM_FFI_ICHECK_EQ(weights.ndim(), 2);
      TVM_FFI_ICHECK_EQ(weights.size(0), token_num);
      TVM_FFI_ICHECK_EQ(weights.size(1), topk_num);
      const DLDataType wdt = weights.dtype();
      if (wdt.code == kDLFloat && wdt.bits == 32) {
        dispatch_moe_weighted_sum<T, float, true>(
            in_ptr, static_cast<const float*>(weights.data_ptr()), out_ptr,
            token_num, topk_num, hidden_dim, stride_token, stride_topk,
            out_stride_token, scale_f, stream);
      } else if (wdt.code == kDLBfloat && wdt.bits == 16) {
        dispatch_moe_weighted_sum<T, __mt_bfloat16, true>(
            in_ptr, static_cast<const __mt_bfloat16*>(weights.data_ptr()), out_ptr,
            token_num, topk_num, hidden_dim, stride_token, stride_topk,
            out_stride_token, scale_f, stream);
      } else if (wdt.code == kDLFloat && wdt.bits == 16) {
        dispatch_moe_weighted_sum<T, half, true>(
            in_ptr, static_cast<const half*>(weights.data_ptr()), out_ptr,
            token_num, topk_num, hidden_dim, stride_token, stride_topk,
            out_stride_token, scale_f, stream);
      } else {
        TVM_FFI_THROW(ValueError) << "Unsupported weights dtype";
      }
    }
  };

  if (dt.code == kDLBfloat && dt.bits == 16) {
    launch_for_type(__mt_bfloat16{});
  } else if (dt.code == kDLFloat && dt.bits == 16) {
    launch_for_type(half{});
  } else {
    TVM_FFI_THROW(ValueError) << "Unsupported input dtype (expected bf16 or fp16)";
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_moe_weighted_sum, fused_moe_weighted_sum_entry);

}  // namespace moe_fusion
