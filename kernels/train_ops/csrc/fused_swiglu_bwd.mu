#include "common.h"

namespace {
using namespace moe_fusion;
using tvm::ffi::TensorView;

template <bool Backward>
__device__ void swiglu(float gate, float up, float grad, float& first, float& second) {
    const float denom = 1.0f + expf(-gate);
    if constexpr (Backward) {
        const float sigmoid = 1.0f / denom;
        first = (grad * up) * sigmoid * (1.0f + gate * (1.0f - sigmoid));
        second = grad * (gate * sigmoid);
    } else {
        first = (gate * up) / denom;
    }
}

template <typename T, bool Backward, bool Vectorized>
__global__ void kernel(const T* gate, const T* up, const T* grad, T* first, T* second, int64_t n) {
    constexpr int width = Vectorized ? 8 : 1;
    const int64_t offset = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * width;
    if (offset >= n) return;
    if constexpr (Vectorized) {
        if (offset + width > n) {
            for (int64_t i = offset; i < n; ++i) {
                float out1, out2;
                swiglu<Backward>(to_float(gate[i]), to_float(up[i]),
                                 Backward ? to_float(grad[i]) : 0.f, out1, out2);
                first[i] = from_float<T>(out1);
                if constexpr (Backward) second[i] = from_float<T>(out2);
            }
            return;
        }
        Pack8<T> gate_pack, up_pack, grad_pack;
        gate_pack.v = ld_global_b128_cached(gate + offset);
        up_pack.v = ld_global_b128_cached(up + offset);
        float g[8], u[8], dy[8], out1[8], out2[8];
        unpack8_to_float(gate_pack, g);
        unpack8_to_float(up_pack, u);
        if constexpr (Backward) {
            grad_pack.v = ld_global_b128_cached(grad + offset);
            unpack8_to_float(grad_pack, dy);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            swiglu<Backward>(g[i], u[i], Backward ? dy[i] : 0.f, out1[i], out2[i]);
        }
        st_global_b128(first + offset, pack8_from_float<T>(out1).v);
        if constexpr (Backward) st_global_b128(second + offset, pack8_from_float<T>(out2).v);
    } else {
        float out1, out2;
        swiglu<Backward>(to_float(gate[offset]), to_float(up[offset]),
                         Backward ? to_float(grad[offset]) : 0.f, out1, out2);
        first[offset] = from_float<T>(out1);
        if constexpr (Backward) second[offset] = from_float<T>(out2);
    }
}

template <typename T, bool Backward>
void launch(TensorView gate, TensorView up, TensorView grad, TensorView first, TensorView second,
            musaStream_t stream) {
    constexpr int threads = 256;
    const T* g = static_cast<const T*>(gate.data_ptr());
    const T* u = static_cast<const T*>(up.data_ptr());
    const T* dy = Backward ? static_cast<const T*>(grad.data_ptr()) : nullptr;
    T* a = static_cast<T*>(first.data_ptr());
    T* b = Backward ? static_cast<T*>(second.data_ptr()) : nullptr;
    const int64_t n = gate.numel();
    if constexpr (sizeof(T) == 2) {
        const auto addresses = reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u) |
                               reinterpret_cast<uintptr_t>(dy) | reinterpret_cast<uintptr_t>(a) |
                               reinterpret_cast<uintptr_t>(b);
        if ((addresses & 15) == 0 && n >= 8) {
            kernel<T, Backward, true><<<(n + 8 * threads - 1) / (8 * threads), threads, 0, stream>>>(
                g, u, dy, a, b, n);
            check_musa_last_error("swiglu_vector");
            return;
        }
    }
    if (n) {
        kernel<T, Backward, false><<<(n + threads - 1) / threads, threads, 0, stream>>>(
            g, u, dy, a, b, n);
        check_musa_last_error("swiglu_scalar");
    }
}

template <bool Backward>
void dispatch(TensorView gate, TensorView up, TensorView grad, TensorView first, TensorView second,
              int64_t stream_handle) {
    tvm::ffi::MUSADeviceGuard guard(gate.device().device_id);
    auto stream = reinterpret_cast<musaStream_t>(stream_handle);
    const auto dtype = gate.dtype();
    if (dtype.code == kDLBfloat && dtype.bits == 16) {
        launch<__mt_bfloat16, Backward>(gate, up, grad, first, second, stream);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
        launch<half, Backward>(gate, up, grad, first, second, stream);
    } else {
        TVM_FFI_ICHECK(dtype.code == kDLFloat && dtype.bits == 32);
        launch<float, Backward>(gate, up, grad, first, second, stream);
    }
}

void forward(TensorView g, TensorView u, TensorView y, int64_t stream) {
    dispatch<false>(g, u, g, y, y, stream);
}

void backward(TensorView g, TensorView u, TensorView dy, TensorView dg, TensorView du, int64_t stream) {
    dispatch<true>(g, u, dy, dg, du, stream);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_forward, forward);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_backward, backward);
