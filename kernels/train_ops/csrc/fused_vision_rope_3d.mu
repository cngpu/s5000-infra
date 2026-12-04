#include "common.h"

#include <algorithm>

namespace {
using namespace moe_fusion;
using tvm::ffi::TensorView;

struct InputLayout {
    int64_t batch, token, head, dim;
};

struct PhaseLayout {
    int64_t batch, token, dim;
};

template <typename T, typename C, typename S, bool Contiguous>
__global__ void rope(const T* x, const C* cos, const S* sin, T* output, InputLayout in,
                     PhaseLayout cl, PhaseLayout sl, int64_t batches, int64_t seq,
                     int heads, int half_dim, bool backward) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= heads * half_dim) return;
    const int head = p / half_dim;
    const int feature = p % half_dim;
    const int64_t right = Contiguous ? half_dim : half_dim * in.dim;
    for (int64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        for (int64_t token = blockIdx.y; token < seq; token += gridDim.y) {
            const int64_t out = ((batch * seq + token) * heads + head) * (2 * half_dim) + feature;
            const int64_t input = Contiguous ? out :
                batch * in.batch + token * in.token + head * in.head + feature * in.dim;
            const int64_t ci = batch * cl.batch + token * cl.token + feature * cl.dim;
            const int64_t si = batch * sl.batch + token * sl.token + feature * sl.dim;
            const float left = to_float(x[input]);
            const float r = to_float(x[input + right]);
            const float c0 = to_float(cos[ci]);
            const float c1 = to_float(cos[ci + half_dim * cl.dim]);
            const float s0 = to_float(sin[si]);
            const float s1 = to_float(sin[si + half_dim * sl.dim]);
            output[out] = from_float<T>(backward ? left * c0 + r * s1 : left * c0 - r * s0);
            output[out + half_dim] = from_float<T>(backward ? r * c1 - left * s0 : r * c1 + left * s1);
        }
    }
}

PhaseLayout phase_layout(TensorView phase) {
    return {phase.shape()[0] == 1 ? 0 : phase.strides()[0], phase.strides()[1], phase.strides()[2]};
}

template <typename T, typename C, typename S>
void launch(TensorView x, TensorView cos, TensorView sin, TensorView out, musaStream_t stream, bool backward) {
    if (x.numel() == 0) return;
    const auto strides = x.strides();
    const InputLayout in{strides[0], strides[1], strides[2], strides[3]};
    const auto cl = phase_layout(cos);
    const auto sl = phase_layout(sin);
    const auto shape = x.shape();
    const auto* input = static_cast<const T*>(x.data_ptr());
    const auto* c = static_cast<const C*>(cos.data_ptr());
    const auto* s = static_cast<const S*>(sin.data_ptr());
    auto* output = static_cast<T*>(out.data_ptr());
    constexpr int threads = 128;
    const dim3 blocks((shape[2] * (shape[3] / 2) + threads - 1) / threads,
                      std::min<int64_t>(shape[1], 65535), std::min<int64_t>(shape[0], 65535));
    if (x.IsContiguous()) {
        rope<T, C, S, true><<<blocks, threads, 0, stream>>>(
            input, c, s, output, in, cl, sl, shape[0], shape[1], shape[2], shape[3] / 2, backward);
    } else {
        rope<T, C, S, false><<<blocks, threads, 0, stream>>>(
            input, c, s, output, in, cl, sl, shape[0], shape[1], shape[2], shape[3] / 2, backward);
    }
    check_musa_last_error("vision_rope");
}

template <typename Function>
void with_type(DLDataType dtype, Function&& fn) {
    if (dtype.code == kDLBfloat && dtype.bits == 16) {
        fn(static_cast<__mt_bfloat16*>(nullptr));
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
        fn(static_cast<half*>(nullptr));
    } else {
        TVM_FFI_ICHECK(dtype.code == kDLFloat && dtype.bits == 32);
        fn(static_cast<float*>(nullptr));
    }
}

void apply(TensorView x, TensorView cos, TensorView sin, TensorView out, bool backward, int64_t stream_handle) {
    tvm::ffi::MUSADeviceGuard guard(x.device().device_id);
    auto stream = reinterpret_cast<musaStream_t>(stream_handle);
    with_type(x.dtype(), [&](auto* t) {
        with_type(cos.dtype(), [&](auto* c) {
            with_type(sin.dtype(), [&](auto* s) {
                launch<std::remove_pointer_t<decltype(t)>, std::remove_pointer_t<decltype(c)>,
                       std::remove_pointer_t<decltype(s)>>(x, cos, sin, out, stream, backward);
            });
        });
    });
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(vision_rope, apply);
