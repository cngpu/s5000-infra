#include "common.h"

namespace moe_fusion {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8E4M3MaxInv = 1.0f / 448.0f;

// Zero-division power-of-2 H_TILE 2D-tiled vectorized SiLU(gate)*up + 1x128 FP8 E4M3 quantization.
// 16 threads (half-warp) per 128-element group -> 8 BF16/FP16 elements/thread:
//   2x 128-bit loads (gate + up), pure FP32 fast_silu(gate)*up via tanhf,
//   4-step subwarp __shfl_xor_sync max reduction (zero shared mem / barrier),
//   2x __musa_cvt_float4_to_fp8x4 + 1x LSU.ST.B64 (slc=new).
template <typename T, int H_TILE_LOG2, int T_TILE, bool TRANSPOSED_SCALE, bool SCALE_UE8M0, bool HAS_SCALE_UB>
__global__ __launch_bounds__((1 << H_TILE_LOG2) * T_TILE * 16)
void fused_silu_mul_fp8_g128_2d_kernel(
    const T* __restrict__ input,
    __mt_fp8_e4m3* __restrict__ out_q,
    float* __restrict__ out_s,
    const float* __restrict__ scale_ub_ptr,
    int num_tokens,
    int num_groups,
    float eps) {
  constexpr int H_TILE = 1 << H_TILE_LOG2;
  constexpr int H_MASK = H_TILE - 1;
  constexpr int THREADS_PER_GROUP = 16;
  constexpr int GROUP_SIZE = 128;
  constexpr int ELEMS_PER_THREAD = 8;

  const int subwarp_id = static_cast<int>(threadIdx.x) >> 4;
  const int lane = static_cast<int>(threadIdx.x) & 15;

  const int t_local = subwarp_id >> H_TILE_LOG2;
  const int h_local = subwarp_id & H_MASK;

  const int token_idx = static_cast<int>(blockIdx.y) * T_TILE + t_local;
  const int group_idx = static_cast<int>(blockIdx.x) * H_TILE + h_local;

  if (token_idx >= num_tokens || group_idx >= num_groups) {
    return;
  }

  const int hidden = num_groups * GROUP_SIZE;
  const int elem_col = group_idx * GROUP_SIZE + lane * ELEMS_PER_THREAD;
  const int in_row_off = token_idx * (hidden << 1) + elem_col;
  const T* gate_ptr = input + in_row_off;
  const T* up_ptr = gate_ptr + hidden;

  Pack8<T> gate_pack, up_pack;
  gate_pack.v = ld_global_b128_cached(gate_ptr);
  up_pack.v = ld_global_b128_cached(up_ptr);

  float g[ELEMS_PER_THREAD];
  float u[ELEMS_PER_THREAD];
  unpack8_to_float(gate_pack, g);
  unpack8_to_float(up_pack, u);

  float y[ELEMS_PER_THREAD];
  float local_amax = eps;
#pragma unroll
  for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
    const float half_g = 0.5f * g[i];
    const float val = (half_g * (1.0f + tanhf(half_g))) * u[i];
    y[i] = val;
    local_amax = fmaxf(local_amax, fabsf(val));
  }

  float group_amax = subwarp_reduce_max<THREADS_PER_GROUP>(local_amax);
  if constexpr (HAS_SCALE_UB) {
    group_amax = fminf(group_amax, *scale_ub_ptr);
  }
  group_amax = fmaxf(group_amax, eps);

  float scale_out, inv_scale;
  if constexpr (SCALE_UE8M0) {
    const int exp_s = fast_log2_ceil(group_amax * kFp8E4M3MaxInv);
    scale_out = fast_pow2(exp_s);
    inv_scale = fast_pow2(-exp_s);
  } else {
    scale_out = group_amax * kFp8E4M3MaxInv;
    inv_scale = kFp8E4M3Max / group_amax;
  }

  if (lane == 0) {
    if constexpr (TRANSPOSED_SCALE) {
      out_s[group_idx * num_tokens + token_idx] = scale_out;
    } else {
      out_s[token_idx * num_groups + group_idx] = scale_out;
    }
  }

  const uint64_t packed_fp8 = pack_fp8x8(y, inv_scale);
  __mt_fp8_e4m3* dst_ptr = out_q + token_idx * hidden + elem_col;
  st_global_b64_slc_new(reinterpret_cast<uint64_t*>(dst_ptr), packed_fp8);
}

template <typename T, bool TRANSPOSED_SCALE, bool SCALE_UE8M0, bool HAS_SCALE_UB>
void launch_silu_mul_fp8_g128(
    const T* input_ptr,
    __mt_fp8_e4m3* out_q_ptr,
    float* out_s_ptr,
    const float* scale_ub_ptr,
    int num_tokens,
    int num_groups,
    float eps,
    musaStream_t stream) {
  auto launch = [&](auto h_log2_tag, auto t_tag) {
    constexpr int HLOG2 = decltype(h_log2_tag)::value;
    constexpr int HT = 1 << HLOG2;
    constexpr int TT = decltype(t_tag)::value;
    const dim3 grid((num_groups + HT - 1) / HT, (num_tokens + TT - 1) / TT);
    const dim3 block(HT * TT * 16);
    fused_silu_mul_fp8_g128_2d_kernel<T, HLOG2, TT, TRANSPOSED_SCALE, SCALE_UE8M0, HAS_SCALE_UB>
        <<<grid, block, 0, stream>>>(
            input_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps);
  };

  if (num_groups % 16 == 0) {
    if (num_tokens <= 16) {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});  // 32 th
    } else if (num_tokens <= 64) {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});  // 64 th
    } else if (num_tokens <= 256) {
      launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});  // 128 th
    } else {
      launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});  // 256 th
    }
  } else if (num_groups % 4 == 0) {
    if (num_tokens <= 16) {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});  // 32 th
    } else if (num_tokens <= 64) {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});  // 64 th
    } else if (num_tokens <= 256) {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});  // 128 th
    } else {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});  // 256 th
    }
  } else if (num_groups % 2 == 0) {
    if (num_tokens <= 16) {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});  // 32 th
    } else if (num_tokens <= 64) {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});  // 64 th
    } else if (num_tokens <= 256) {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});  // 128 th
    } else {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});  // 256 th
    }
  } else {
    launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});    // 128 th
  }
  check_musa_last_error("fused_silu_mul_fp8_g128");
}

void fused_silu_mul_fp8_block_quant_entry(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_s,
    tvm::ffi::TensorView scale_ub,
    bool has_scale_ub,
    int64_t group_size,
    double eps,
    bool is_scale_transposed,
    bool scale_ue8m0) {
  MF_CHECK_MUSA_CONTIGUOUS(input);
  MF_CHECK_MUSA_CONTIGUOUS(out_q);
  MF_CHECK_MUSA_CONTIGUOUS(out_s);
  TVM_FFI_ICHECK_EQ(group_size, 128) << "Only group_size=128 is supported";
  TVM_FFI_ICHECK_EQ(input.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_q.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_s.ndim(), 2);

  const int num_tokens = static_cast<int>(input.size(0));
  const int hidden = static_cast<int>(out_q.size(1));
  TVM_FFI_ICHECK_EQ(input.size(1), static_cast<int64_t>(hidden) * 2);
  TVM_FFI_ICHECK_EQ(out_q.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(hidden % 128, 0);
  const int num_groups = hidden / 128;

  if (is_scale_transposed) {
    TVM_FFI_ICHECK_EQ(out_s.size(0), num_groups);
    TVM_FFI_ICHECK_EQ(out_s.size(1), num_tokens);
  } else {
    TVM_FFI_ICHECK_EQ(out_s.size(0), num_tokens);
    TVM_FFI_ICHECK_EQ(out_s.size(1), num_groups);
  }

  if (num_tokens == 0 || hidden == 0) {
    return;
  }

  tvm::ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = current_musa_stream(input.device().device_id);

  auto* out_q_ptr = static_cast<__mt_fp8_e4m3*>(out_q.data_ptr());
  auto* out_s_ptr = static_cast<float*>(out_s.data_ptr());
  const float* scale_ub_ptr = has_scale_ub ? static_cast<const float*>(scale_ub.data_ptr()) : nullptr;
  const float eps_f = static_cast<float>(eps);

  const DLDataType dt = input.dtype();

  auto dispatch_flags = [&](auto type_tag) {
    using T = decltype(type_tag);
    const T* in_ptr = static_cast<const T*>(input.data_ptr());
    if (!is_scale_transposed && !scale_ue8m0 && !has_scale_ub) {
      launch_silu_mul_fp8_g128<T, false, false, false>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else if (is_scale_transposed && !scale_ue8m0 && !has_scale_ub) {
      launch_silu_mul_fp8_g128<T, true, false, false>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else if (!is_scale_transposed && scale_ue8m0 && !has_scale_ub) {
      launch_silu_mul_fp8_g128<T, false, true, false>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else if (!is_scale_transposed && !scale_ue8m0 && has_scale_ub) {
      launch_silu_mul_fp8_g128<T, false, false, true>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else if (is_scale_transposed && !scale_ue8m0 && has_scale_ub) {
      launch_silu_mul_fp8_g128<T, true, false, true>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else if (is_scale_transposed && scale_ue8m0 && !has_scale_ub) {
      launch_silu_mul_fp8_g128<T, true, true, false>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else if (!is_scale_transposed && scale_ue8m0 && has_scale_ub) {
      launch_silu_mul_fp8_g128<T, false, true, true>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    } else {
      launch_silu_mul_fp8_g128<T, true, true, true>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, stream);
    }
  };

  if (dt.code == kDLBfloat && dt.bits == 16) {
    dispatch_flags(__mt_bfloat16{});
  } else if (dt.code == kDLFloat && dt.bits == 16) {
    dispatch_flags(half{});
  } else {
    TVM_FFI_THROW(ValueError) << "Unsupported input dtype (expected bf16 or fp16)";
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_silu_mul_fp8_block_quant, fused_silu_mul_fp8_block_quant_entry);

}  // namespace moe_fusion
