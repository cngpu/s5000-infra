#include "common.h"

namespace {
using namespace moe_fusion;

enum Output { Activation = 0, Gate = 1, Up = 2 };

template <int Outputs>
__device__ __noinline__ float2 wide_swiglu(float gate, float up, float grad) {
    // Binary64 keeps a tiny activation or derivative until after multiplication.
    const double g = gate;
    const double e = exp(-fabs(g));
    const double inv = 1.0 / (1.0 + e);
    const double sig = g < 0.0 ? e * inv : inv;
    const double silu = g * sig;
    float2 out{};
    if constexpr (Outputs == Activation) out.x = silu * double(up);
    if constexpr (Outputs & Gate) {
        const double dsilu = sig * (1.0 + g * (g < 0.0 ? inv : e * inv));
        out.x = double(grad) * dsilu * double(up);
    }
    if constexpr (Outputs & Up) out.y = double(grad) * silu;
    return out;
}

template <typename T, int Outputs>
__device__ __forceinline__ void swiglu(float gate, float up, float grad, float& first, float& second) {
    if constexpr (!std::is_same_v<T, half>) {
        if ((gate < -80.f || ((Outputs & Gate) && (fabsf(grad) > 1e18f || fabsf(up) > 1e18f))) &&
            isfinite(gate) && isfinite(up) && isfinite(grad)) {
            const float2 out = wide_swiglu<Outputs>(gate, up, grad);
            first = out.x;
            second = out.y;
            return;
        }
    }
    const float e = expf(-fabsf(gate));
    const float inv = __frcp_rn(1.f + e);
    const float sig = gate < 0.f ? e * inv : inv;
    const float silu = gate * sig;
    if constexpr (Outputs == Activation) first = silu * up;
    if constexpr (Outputs & Gate) {
        const float dsilu = sig * (1.f + gate * (gate < 0.f ? inv : e * inv));
        first = (grad * dsilu) * up;
    }
    if constexpr (Outputs & Up) second = grad * silu;
}

template <int Outputs, typename T>
__device__ __forceinline__ void scalar(const T* g, const T* u, const T* dy, T* a, T* b, int64_t i) {
    float first, second;
    swiglu<T, Outputs>(to_float(g[i]), Outputs != Up ? to_float(u[i]) : 0.f,
                       Outputs != Activation ? to_float(dy[i]) : 0.f, first, second);
    if constexpr (Outputs != Up) a[i] = from_float<T>(first);
    if constexpr (Outputs & Up) b[i] = from_float<T>(second);
}

template <typename T, int Outputs, bool Vectorized>
__global__ void kernel(const T* g, const T* u, const T* dy, T* a, T* b, int64_t n) {
    constexpr int width = Vectorized ? 16 / sizeof(T) : 1;
    const int64_t offset = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * width;
    if (offset >= n) return;
    if constexpr (Vectorized) {
        if (offset + width <= n) {
            alignas(16) float gates[width], ups[width], grads[width], first[width], second[width];
            if constexpr (sizeof(T) == 2) {
                Pack8<T> pack;
                pack.v = ld_global_b128_cached(g + offset);
                unpack8_to_float(pack, gates);
                if constexpr (Outputs != Up) {
                    pack.v = ld_global_b128_cached(u + offset);
                    unpack8_to_float(pack, ups);
                }
                if constexpr (Outputs != Activation) {
                    pack.v = ld_global_b128_cached(dy + offset);
                    unpack8_to_float(pack, grads);
                }
            } else {
                st_global_b128(gates, ld_global_b128_cached(g + offset));
                if constexpr (Outputs != Up) st_global_b128(ups, ld_global_b128_cached(u + offset));
                if constexpr (Outputs != Activation) st_global_b128(grads, ld_global_b128_cached(dy + offset));
            }
#pragma unroll
            for (int lane = 0; lane < width; ++lane) {
                swiglu<T, Outputs>(gates[lane], Outputs != Up ? ups[lane] : 0.f,
                                   Outputs != Activation ? grads[lane] : 0.f, first[lane], second[lane]);
            }
            if constexpr (sizeof(T) == 2) {
                if constexpr (Outputs != Up) st_global_b128(a + offset, pack8_from_float<T>(first).v);
                if constexpr (Outputs & Up) st_global_b128(b + offset, pack8_from_float<T>(second).v);
            } else {
                if constexpr (Outputs != Up) st_global_b128(a + offset, ld_global_b128_cached(first));
                if constexpr (Outputs & Up) st_global_b128(b + offset, ld_global_b128_cached(second));
            }
            return;
        }
        for (int64_t i = offset; i < n; ++i) scalar<Outputs>(g, u, dy, a, b, i);
    } else {
        scalar<Outputs>(g, u, dy, a, b, offset);
    }
}

struct SwiGLU {
    int64_t gate, up, grad, first, second, n;
};

template <typename T, int Outputs>
void launch(SwiGLU io, musaStream_t stream) {
    constexpr int threads = 128;
    constexpr int width = 16 / sizeof(T);
    const auto* g = reinterpret_cast<const T*>(io.gate);
    const auto* u = reinterpret_cast<const T*>(io.up);
    const auto* dy = reinterpret_cast<const T*>(io.grad);
    auto* a = reinterpret_cast<T*>(io.first);
    auto* b = reinterpret_cast<T*>(io.second);
    const int64_t n = io.n;
    const auto addresses = io.gate | io.up | io.grad | io.first | io.second;
    if (n >= width && (addresses & 15) == 0) {
        kernel<T, Outputs, true><<<(n + width * threads - 1) / (width * threads), threads, 0, stream>>>(
            g, u, dy, a, b, n);
    } else if (n) {
        kernel<T, Outputs, false><<<(n + threads - 1) / threads, threads, 0, stream>>>(
            g, u, dy, a, b, n);
    }
    check_musa_last_error("swiglu");
}

template <int Outputs>
void dispatch(SwiGLU io, int dtype, musaStream_t stream) {
    if (dtype == 0) {
        launch<__mt_bfloat16, Outputs>(io, stream);
    } else if (dtype == 1) {
        launch<half, Outputs>(io, stream);
    } else {
        TVM_FFI_ICHECK_EQ(dtype, 2);
        launch<float, Outputs>(io, stream);
    }
}

void forward(int64_t g, int64_t u, int64_t y, int64_t n, int dtype, int device, int64_t stream_handle) {
    tvm::ffi::MUSADeviceGuard guard(device);
    dispatch<Activation>({g, u, 0, y, 0, n}, dtype, reinterpret_cast<musaStream_t>(stream_handle));
}

void backward(int64_t g, int64_t u, int64_t dy, int64_t dg, int64_t du, int64_t n,
              int dtype, int device, int64_t stream_handle) {
    tvm::ffi::MUSADeviceGuard guard(device);
    auto stream = reinterpret_cast<musaStream_t>(stream_handle);
    const SwiGLU io{g, u, dy, dg, du, n};
    if (!dg && !du) return;
    if (!du) {
        dispatch<Gate>(io, dtype, stream);
    } else if (!dg) {
        dispatch<Up>(io, dtype, stream);
    } else {
        dispatch<Gate | Up>(io, dtype, stream);
    }
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_forward, forward);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_backward, backward);
