#include "common.h"

namespace moe_fusion {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kInvFp8E4M3Max = 1.0f / 448.0f;
constexpr float kLog2E = 0x1.715476p+0f;

// Zero-division power-of-2 H_TILE 2D-tiled vectorized SiLU(gate)*up + 1x128 FP8 E4M3 quantization.
// 16 threads (half-warp) per 128-element group -> 8 BF16/FP16 elements/thread:
//   2x 128-bit loads (gate + up), FP32 SiLU activation,
//   optional input-dtype narrowing before multiply (NARROW_SILU_MUL=true matches vLLM Triton colmajor),
//   4-step subwarp __shfl_xor_sync max reduction (zero shared mem / barrier),
//   exact scale clamping (scale_ub on group_scale, min_scale/eps floor),
//   2x __musa_cvt_float4_to_fp8x4 + 1x LSU.ST.B64 (slc=new).
template <
    typename T,
    int H_TILE_LOG2,
    int T_TILE,
    bool TRANSPOSED_SCALE,
    bool SCALE_UE8M0,
    bool HAS_SCALE_UB,
    bool NARROW_SILU_MUL>
__global__ __launch_bounds__((1 << H_TILE_LOG2) * T_TILE * 16)
void fused_silu_mul_fp8_g128_2d_kernel(
    const T* __restrict__ input,
    __mt_fp8_e4m3* __restrict__ out_q,
    float* __restrict__ out_s,
    const float* __restrict__ scale_ub_ptr,
    int num_tokens,
    int num_groups,
    float eps,
    float min_scale) {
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
  // vLLM _C applies scale_ub before flooring, so fminf maps an all-NaN group to the bound.
  float local_amax = !NARROW_SILU_MUL && HAS_SCALE_UB ? NAN : 0.0f;
#pragma unroll
  for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
    float val;
    if constexpr (NARROW_SILU_MUL) {
      // vLLM Triton's tl.exp lowers to exp2 with a rounded FP32 log2(e) multiply.
      const float silu_g = g[i] / (1.0f + exp2f(-g[i] * kLog2E));
      const float glu_narrow = to_float(from_float<T>(silu_g));
      // Triton adds beta=+0.0, which converts an up value of -0.0 to +0.0.
      const float up_pos0 = (u[i] == 0.0f) ? 0.0f : u[i];
      val = to_float(from_float<T>(glu_narrow * up_pos0));
    } else {
      // Match compiled vLLM-MUSA C++ silu_and_mul_per_block_quant bit-for-bit:
      //   sigmoid_gate = 1.0f / (1.0f + __expf(-gate))
      //   result       = (gate * up) * sigmoid_gate
      const float sigmoid_gate = 1.0f / (1.0f + __expf(-g[i]));
      val = (g[i] * u[i]) * sigmoid_gate;
    }
    y[i] = val;
    local_amax = fmaxf(local_amax, fabsf(val));
  }

  const float group_amax = subwarp_reduce_max<THREADS_PER_GROUP>(local_amax);
  float group_scale;
  if constexpr (NARROW_SILU_MUL) {
    // Match Triton colmajor: _absmax = max(max(|y|), eps); scale_raw = _absmax * (1.0 / fp8_max)
    const float absmax_clamped = fmaxf(group_amax, eps);
    group_scale = absmax_clamped * kInvFp8E4M3Max;
    if constexpr (HAS_SCALE_UB) {
      group_scale = fminf(group_scale, *scale_ub_ptr);
    }
    if (min_scale > 0.0f) {
      group_scale = fmaxf(group_scale, min_scale);
    }
  } else {
    group_scale = group_amax / kFp8E4M3Max;
    if constexpr (HAS_SCALE_UB) {
      group_scale = fminf(group_scale, *scale_ub_ptr);
    }
    group_scale = fmaxf(group_scale, min_scale);
  }

  float scale_out;
  uint64_t packed_fp8;
  if constexpr (SCALE_UE8M0) {
    const int exp_s = fast_log2_ceil(group_scale);
    scale_out = fast_pow2(exp_s);
    packed_fp8 = pack_fp8x8_div<NARROW_SILU_MUL>(y, scale_out);
  } else {
    scale_out = group_scale;
    packed_fp8 = pack_fp8x8_div<NARROW_SILU_MUL>(y, scale_out);
  }

  if (lane == 0) {
    if constexpr (TRANSPOSED_SCALE) {
      out_s[group_idx * num_tokens + token_idx] = scale_out;
    } else {
      out_s[token_idx * num_groups + group_idx] = scale_out;
    }
  }

  __mt_fp8_e4m3* dst_ptr = out_q + token_idx * hidden + elem_col;
  *reinterpret_cast<uint64_t*>(dst_ptr) = packed_fp8;
}

template <
    typename T,
    bool TRANSPOSED_SCALE,
    bool SCALE_UE8M0,
    bool HAS_SCALE_UB,
    bool NARROW_SILU_MUL>
void launch_silu_mul_fp8_g128(
    const T* input_ptr,
    __mt_fp8_e4m3* out_q_ptr,
    float* out_s_ptr,
    const float* scale_ub_ptr,
    int num_tokens,
    int num_groups,
    float eps,
    float min_scale,
    musaStream_t stream) {
  auto launch = [&](auto h_log2_tag, auto t_tag) {
    constexpr int HLOG2 = decltype(h_log2_tag)::value;
    constexpr int HT = 1 << HLOG2;
    constexpr int TT = decltype(t_tag)::value;
    const dim3 grid((num_groups + HT - 1) / HT, (num_tokens + TT - 1) / TT);
    const dim3 block(HT * TT * 16);
    fused_silu_mul_fp8_g128_2d_kernel<
        T,
        HLOG2,
        TT,
        TRANSPOSED_SCALE,
        SCALE_UE8M0,
        HAS_SCALE_UB,
        NARROW_SILU_MUL><<<grid, block, 0, stream>>>(
        input_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps, min_scale);
  };

  if (num_tokens <= 16) {
    if (num_groups >= 8) {
      launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});  // 256 th
    } else if (num_groups >= 4) {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});  // 128 th
    } else {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});  // 128 th
    }
  } else if (num_tokens <= 128) {
    if (num_groups >= 4) {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});  // 256 th
    } else {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});  // 256 th
    }
  } else if (num_groups >= 4) {
    if (num_tokens >= 512) {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});  // 256 th
    } else {
      launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});  // 256 th
    }
  } else if (num_groups >= 2) {
    if (num_tokens >= 512) {
      launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});  // 256 th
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
    double min_scale,
    bool is_scale_transposed,
    bool scale_ue8m0,
    bool narrow_silu_mul) {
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
  const float min_scale_f = static_cast<float>(min_scale);

  const DLDataType dt = input.dtype();

  auto dispatch_narrow = [&](auto type_tag, auto trans_tag, auto ue8m0_tag, auto ub_tag) {
    using T = decltype(type_tag);
    constexpr bool TR = decltype(trans_tag)::value;
    constexpr bool UE = decltype(ue8m0_tag)::value;
    constexpr bool UB = decltype(ub_tag)::value;
    const T* in_ptr = static_cast<const T*>(input.data_ptr());
    if (narrow_silu_mul) {
      launch_silu_mul_fp8_g128<T, TR, UE, UB, true>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, min_scale_f, stream);
    } else {
      launch_silu_mul_fp8_g128<T, TR, UE, UB, false>(
          in_ptr, out_q_ptr, out_s_ptr, scale_ub_ptr, num_tokens, num_groups, eps_f, min_scale_f, stream);
    }
  };

  auto dispatch_flags = [&](auto type_tag) {
    if (!is_scale_transposed && !scale_ue8m0 && !has_scale_ub) {
      dispatch_narrow(type_tag, std::false_type{}, std::false_type{}, std::false_type{});
    } else if (is_scale_transposed && !scale_ue8m0 && !has_scale_ub) {
      dispatch_narrow(type_tag, std::true_type{}, std::false_type{}, std::false_type{});
    } else if (!is_scale_transposed && scale_ue8m0 && !has_scale_ub) {
      dispatch_narrow(type_tag, std::false_type{}, std::true_type{}, std::false_type{});
    } else if (!is_scale_transposed && !scale_ue8m0 && has_scale_ub) {
      dispatch_narrow(type_tag, std::false_type{}, std::false_type{}, std::true_type{});
    } else if (is_scale_transposed && !scale_ue8m0 && has_scale_ub) {
      dispatch_narrow(type_tag, std::true_type{}, std::false_type{}, std::true_type{});
    } else if (is_scale_transposed && scale_ue8m0 && !has_scale_ub) {
      dispatch_narrow(type_tag, std::true_type{}, std::true_type{}, std::false_type{});
    } else if (!is_scale_transposed && scale_ue8m0 && has_scale_ub) {
      dispatch_narrow(type_tag, std::false_type{}, std::true_type{}, std::true_type{});
    } else {
      dispatch_narrow(type_tag, std::true_type{}, std::true_type{}, std::true_type{});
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
