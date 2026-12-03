#pragma once

#include <cstdint>
#include <type_traits>

#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

namespace moe_fusion {

constexpr int kWarpSize = 32;

inline musaStream_t current_musa_stream(int device_id) {
  return static_cast<musaStream_t>(TVMFFIEnvGetStream(kDLExtDev, device_id));
}

inline void check_musa_last_error(const char* kernel_name) {
  musaError_t err = musaGetLastError();
  TVM_FFI_ICHECK(err == musaSuccess)
      << kernel_name << " launch failed: " << musaGetErrorString(err);
}

#define MF_CHECK_MUSA_CONTIGUOUS(x)                                            \
  do {                                                                         \
    TVM_FFI_ICHECK_EQ((x).device().device_type, kDLExtDev);                    \
    TVM_FFI_ICHECK((x).IsContiguous());                                        \
  } while (0)

// 128-bit streaming global load (bypass SLC/L1 on mp_31)
__device__ __forceinline__ int4 ld_global_b128_byp(const void* ptr) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  int4 dst;
  asm volatile(
      "LSU.LD.B128 %0, %1, _, 16, 1, 1, inner_persist=0, outer_persist=2, "
      "chrnt=l2_l3, slc=byp, persist=0, stride_add_first=0"
      : "=R"(dst)
      : "R"(ptr));
  return dst;
#else
  return *reinterpret_cast<const int4*>(ptr);
#endif
}

// 128-bit cached global load (for reused weights)
__device__ __forceinline__ int4 ld_global_b128_cached(const void* ptr) {
  return *reinterpret_cast<const int4*>(ptr);
}

// 128-bit global store
__device__ __forceinline__ void st_global_b128(void* ptr, const int4& val) {
  *reinterpret_cast<int4*>(ptr) = val;
}

// 64-bit global store with slc=new on mp_31 (matches vllm_musa quant fast path)
__device__ __forceinline__ void st_global_b64_slc_new(uint64_t* ptr,
                                                      const uint64_t val) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  asm volatile(
      "LSU.ST.B64 %1, %0, _, 8, 1, 1, inner_persist=4, outer_persist=2, "
      "chrnt=l2_l3, slc=new, persist=0, stride_add_first=0"
      :
      : "R"(ptr), "R"(val));
#else
  *ptr = val;
#endif
}

// Fast rsqrt on mp_31 (1 Newton-Raphson refinement)
__device__ __forceinline__ float fast_rsqrt(float x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  const float half_x = 0.5f * x;
  float y = __frsqrt_rn(x);
  y = y * (1.5f - half_x * y * y);
  return y;
#else
  return rsqrtf(x);
#endif
}

// Exact cancellation-free SiLU in FP32 (avoids 1 + tanh(x/2) cancellation for x < 0)
__device__ __forceinline__ float fast_silu(float x) {
  return x * (1.0f / (1.0f + expf(-x)));
}

// Type conversion helpers
template <typename T>
__device__ __forceinline__ float to_float(T v) {
  if constexpr (std::is_same_v<T, __mt_bfloat16>) {
    return __bfloat162float(v);
  } else if constexpr (std::is_same_v<T, half>) {
    return __half2float(v);
  } else {
    return static_cast<float>(v);
  }
}

template <typename T>
__device__ __forceinline__ T from_float(float v) {
  if constexpr (std::is_same_v<T, __mt_bfloat16>) {
    return __float2bfloat16_rn(v);
  } else if constexpr (std::is_same_v<T, half>) {
    return __float2half_rn(v);
  } else {
    return static_cast<T>(v);
  }
}

// 16-byte packed 8x bf16/fp16 vector
template <typename T>
union Pack8 {
  int4 v;
  T e[8];
  uint32_t u32[4];
};

// Packed pair conversion for bf16/fp16 -> float2
template <typename T>
__device__ __forceinline__ void unpack8_to_float(const Pack8<T>& p, float dst[8]) {
  if constexpr (std::is_same_v<T, __mt_bfloat16>) {
    const __mt_bfloat162* p2 = reinterpret_cast<const __mt_bfloat162*>(&p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f2 = __bfloat1622float2(p2[i]);
      dst[2 * i] = f2.x;
      dst[2 * i + 1] = f2.y;
    }
  } else if constexpr (std::is_same_v<T, half>) {
    const half2* p2 = reinterpret_cast<const half2*>(&p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f2 = __half22float2(p2[i]);
      dst[2 * i] = f2.x;
      dst[2 * i + 1] = f2.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[i] = to_float(p.e[i]);
    }
  }
}

template <typename T>
__device__ __forceinline__ Pack8<T> pack8_from_float(const float src[8]) {
  Pack8<T> p;
  if constexpr (std::is_same_v<T, __mt_bfloat16>) {
    __mt_bfloat162* p2 = reinterpret_cast<__mt_bfloat162*>(&p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p2[i] = __float22bfloat162_rn(make_float2(src[2 * i], src[2 * i + 1]));
    }
  } else if constexpr (std::is_same_v<T, half>) {
    half2* p2 = reinterpret_cast<half2*>(&p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p2[i] = __float22half2_rn(make_float2(src[2 * i], src[2 * i + 1]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p.e[i] = from_float<T>(src[i]);
    }
  }
  return p;
}

// Fast power-of-2 helpers for optional UE8M0 scales
__device__ __forceinline__ float fast_pow2(int x) {
  if (x <= -127) {
    return 0.0f;
  }
  if (x >= 128) {
    return __int_as_float(0x7f800000);
  }
  uint32_t bits_x = static_cast<uint32_t>(x + 127) << 23;
  return *reinterpret_cast<float*>(&bits_x);
}

__device__ __forceinline__ int fast_log2_ceil(float x) {
  uint32_t bits_x = *reinterpret_cast<uint32_t*>(&x);
  int exp_x = static_cast<int>((bits_x >> 23) & 0xffu);
  if (exp_x == 0xff) {
    return 128;
  }
  uint32_t man_bits = bits_x & ((1u << 23) - 1u);
  return exp_x - 127 + (man_bits != 0u ? 1 : 0);
}

template <int THREADS_PER_SUBWARP>
__device__ __forceinline__ float subwarp_reduce_max(float val) {
  if constexpr (THREADS_PER_SUBWARP >= 32)
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 16));
  if constexpr (THREADS_PER_SUBWARP >= 16)
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 8));
  if constexpr (THREADS_PER_SUBWARP >= 8)
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 4));
  if constexpr (THREADS_PER_SUBWARP >= 4)
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
  if constexpr (THREADS_PER_SUBWARP >= 2)
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

// Saturate to FP8 E4M3 finite range [-448, 448].
// Uses IEEE bit-check for NaN so NaN handling is deterministic under any compile flags:
//   NAN_TO_NEG_MAX=false: matches vllm::float_to_fp8 (fmax(-448, fmin(x, 448)) -> +448.0f)
//   NAN_TO_NEG_MAX=true : matches Triton tl.clamp(x, -448, 448) (fmin(fmax(x, -448), 448) -> -448.0f)
template <bool NAN_TO_NEG_MAX = false>
__device__ __forceinline__ float clamp_fp8_e4m3_finite(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return NAN_TO_NEG_MAX ? -448.0f : 448.0f;
  }
  return fmaxf(-448.0f, fminf(x, 448.0f));
}

// Pack 8 FP32 values scaled by inv_scale into uint64_t of 8x FP8 E4M3
template <bool NAN_TO_NEG_MAX = false>
__device__ __forceinline__ uint64_t pack_fp8x8(const float vals[8], float inv_scale) {
  const float4 f0 = make_float4(
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[0] * inv_scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[1] * inv_scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[2] * inv_scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[3] * inv_scale));
  const float4 f1 = make_float4(
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[4] * inv_scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[5] * inv_scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[6] * inv_scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[7] * inv_scale));
  const uint32_t q0 = __musa_cvt_float4_to_fp8x4(f0, __MT_SATFINITE, __MT_E4M3);
  const uint32_t q1 = __musa_cvt_float4_to_fp8x4(f1, __MT_SATFINITE, __MT_E4M3);
  return static_cast<uint64_t>(q0) | (static_cast<uint64_t>(q1) << 32);
}

// Exact-division FP8 E4M3 packing matching vllm::ScaledQuant / Triton (y / scale)
template <bool NAN_TO_NEG_MAX = false>
__device__ __forceinline__ uint64_t pack_fp8x8_div(const float vals[8], float scale) {
  const float4 f0 = make_float4(
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[0] / scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[1] / scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[2] / scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[3] / scale));
  const float4 f1 = make_float4(
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[4] / scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[5] / scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[6] / scale),
      clamp_fp8_e4m3_finite<NAN_TO_NEG_MAX>(vals[7] / scale));
  const uint32_t q0 = __musa_cvt_float4_to_fp8x4(f0, __MT_SATFINITE, __MT_E4M3);
  const uint32_t q1 = __musa_cvt_float4_to_fp8x4(f1, __MT_SATFINITE, __MT_E4M3);
  return static_cast<uint64_t>(q0) | (static_cast<uint64_t>(q1) << 32);
}

}  // namespace moe_fusion
