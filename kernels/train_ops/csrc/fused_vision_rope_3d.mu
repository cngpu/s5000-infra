#include "common.h"

#include <algorithm>

namespace {
using namespace moe_fusion;

template <typename T>
struct Input {
    const T* x;
    T* out;
    int64_t batch, token, head, dim;
    int heads;
};

struct Phase {
    int64_t batch, token, dim;
};

template <typename U, int Width, bool Vectorized>
__device__ __forceinline__ void load_to_float(const U* ptr, int64_t stride, float dst[Width]) {
    if constexpr (Vectorized && std::is_same_v<U, float> && (Width % 4 == 0)) {
        if (stride == 1 && (reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
#pragma unroll
            for (int i = 0; i < Width; i += 4) {
                const int4 v = ld_global_b128_cached(ptr + i);
                st_global_b128(dst + i, v);
            }
            return;
        }
    } else if constexpr (Vectorized && sizeof(U) == 2 && Width == 8) {
        if (stride == 1 && (reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
            Pack8<U> p;
            p.v = ld_global_b128_cached(ptr);
            unpack8_to_float(p, dst);
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < Width; ++i) dst[i] = to_float(ptr[i * stride]);
}

template <typename T, int Width, bool Vectorized>
__device__ __forceinline__ void store_from_float(T* dst, const float src[Width]) {
    if constexpr (Vectorized && sizeof(T) == 2 && Width == 8) {
        st_global_b128(dst, pack8_from_float<T>(src).v);
    } else if constexpr (Vectorized && std::is_same_v<T, float> && Width == 4) {
        st_global_b128(dst, ld_global_b128_cached(src));
    } else {
#pragma unroll
        for (int i = 0; i < Width; ++i) dst[i] = from_float<T>(src[i]);
    }
}

template <typename T, typename C, typename S, bool Vectorized, bool Backward>
__global__ void rope(Input<T> q, Input<T> k, const C* cos, const S* sin, Phase cl, Phase sl,
                     int batches, int seq, int64_t positions, int half_dim, int feat_groups,
                     int head_chunk, int chunks) {
    constexpr int width = Vectorized ? 16 / sizeof(T) : 1;
    const int64_t total_work = positions * feat_groups * chunks;
    const int64_t stride_work = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int total_heads = q.heads + k.heads;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_work; idx += stride_work) {
        const int fg = static_cast<int>(idx % feat_groups);
        const int64_t tmp = idx / feat_groups;
        const int64_t pos = tmp % positions;
        const int chunk = static_cast<int>(tmp / positions);

        const int feature = fg * width;
        const int64_t batch = (batches == 1) ? 0 : (pos / seq);
        const int64_t token = (batches == 1) ? pos : (pos - batch * seq);

        const int64_t ci = batch * cl.batch + token * cl.token + feature * cl.dim;
        const int64_t si = batch * sl.batch + token * sl.token + feature * sl.dim;
        alignas(16) float fc0[width], fc1[width], fs0[width], fs1[width];
        load_to_float<C, width, Vectorized>(cos + ci, cl.dim, fc0);
        load_to_float<C, width, Vectorized>(cos + ci + half_dim * cl.dim, cl.dim, fc1);
        load_to_float<S, width, Vectorized>(sin + si, sl.dim, fs0);
        load_to_float<S, width, Vectorized>(sin + si + half_dim * sl.dim, sl.dim, fs1);

        const int h_begin = chunk * head_chunk;
        const int h_end = min(h_begin + head_chunk, total_heads);

        // Process Q heads in this chunk.
        const int q_end = min(h_end, q.heads);
        if (h_begin < q_end) {
            const int64_t base_in = batch * q.batch + token * q.token + feature * q.dim;
            const int64_t right_off = half_dim * q.dim;
            T* base_out = q.out + pos * q.heads * (2 * half_dim) + feature;
            for (int h = h_begin; h < q_end; ++h) {
                const int64_t off = base_in + h * q.head;
                alignas(16) float a[width], b[width], o0[width], o1[width];
                load_to_float<T, width, Vectorized>(q.x + off, q.dim, a);
                load_to_float<T, width, Vectorized>(q.x + off + right_off, q.dim, b);
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    if constexpr (Backward) {
                        o0[i] = a[i] * fc0[i] + b[i] * fs1[i];
                        o1[i] = b[i] * fc1[i] - a[i] * fs0[i];
                    } else {
                        o0[i] = a[i] * fc0[i] - b[i] * fs0[i];
                        o1[i] = b[i] * fc1[i] + a[i] * fs1[i];
                    }
                }
                T* out = base_out + static_cast<int64_t>(h) * (2 * half_dim);
                store_from_float<T, width, Vectorized>(out, o0);
                store_from_float<T, width, Vectorized>(out + half_dim, o1);
            }
        }

        // Process K heads in this chunk.
        const int k_begin = max(h_begin, q.heads);
        if (k_begin < h_end) {
            const int64_t base_in = batch * k.batch + token * k.token + feature * k.dim;
            const int64_t right_off = half_dim * k.dim;
            T* base_out = k.out + pos * k.heads * (2 * half_dim) + feature;
            for (int h = k_begin; h < h_end; ++h) {
                const int kh = h - q.heads;
                const int64_t off = base_in + kh * k.head;
                alignas(16) float a[width], b[width], o0[width], o1[width];
                load_to_float<T, width, Vectorized>(k.x + off, k.dim, a);
                load_to_float<T, width, Vectorized>(k.x + off + right_off, k.dim, b);
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    if constexpr (Backward) {
                        o0[i] = a[i] * fc0[i] + b[i] * fs1[i];
                        o1[i] = b[i] * fc1[i] - a[i] * fs0[i];
                    } else {
                        o0[i] = a[i] * fc0[i] - b[i] * fs0[i];
                        o1[i] = b[i] * fc1[i] + a[i] * fs1[i];
                    }
                }
                T* out = base_out + static_cast<int64_t>(kh) * (2 * half_dim);
                store_from_float<T, width, Vectorized>(out, o0);
                store_from_float<T, width, Vectorized>(out + half_dim, o1);
            }
        }
    }
}

template <typename T>
bool packable(Input<T> in) {
    constexpr int width = 16 / sizeof(T);
    return !in.heads || (in.dim == 1 && (in.batch | in.token | in.head) % width == 0 &&
                          ((reinterpret_cast<uintptr_t>(in.x) | reinterpret_cast<uintptr_t>(in.out)) & 15) == 0);
}

template <typename T, typename C, typename S, bool Vectorized>
void launch(Input<T> q, Input<T> k, const C* c, const S* s, Phase cl, Phase sl,
            int batches, int seq, int half_dim, musaStream_t stream, bool backward) {
    const int total_heads = q.heads + k.heads;
    const int64_t positions = static_cast<int64_t>(batches) * seq;
    if (!total_heads || !positions) return;
    constexpr int width = Vectorized ? 16 / sizeof(T) : 1;
    const int feat_groups = half_dim / width;
    const int64_t base_threads = positions * feat_groups;
    // Reuse cos/sin in registers across heads while maintaining high MP occupancy (~65K threads).
    constexpr int64_t target_threads = 65536;
    const int desired_chunks = static_cast<int>((target_threads + base_threads - 1) / base_threads);
    const int chunks = std::max(1, std::min(total_heads, desired_chunks));
    const int head_chunk = (total_heads + chunks - 1) / chunks;
    const int actual_chunks = (total_heads + head_chunk - 1) / head_chunk;
    const int64_t total_work = base_threads * actual_chunks;

    constexpr int threads = 128;
    const int blocks = static_cast<int>(std::min<int64_t>((total_work + threads - 1) / threads, 65535));
    if (backward) {
        rope<T, C, S, Vectorized, true><<<blocks, threads, 0, stream>>>(
            q, k, c, s, cl, sl, batches, seq, positions, half_dim, feat_groups, head_chunk, actual_chunks);
    } else {
        rope<T, C, S, Vectorized, false><<<blocks, threads, 0, stream>>>(
            q, k, c, s, cl, sl, batches, seq, positions, half_dim, feat_groups, head_chunk, actual_chunks);
    }
    check_musa_last_error("vision_rope");
}

template <typename Function>
void with_code(int code, Function&& fn) {
    if (code == 0) {
        fn(static_cast<__mt_bfloat16*>(nullptr));
    } else if (code == 1) {
        fn(static_cast<half*>(nullptr));
    } else {
        TVM_FFI_ICHECK_EQ(code, 2);
        fn(static_cast<float*>(nullptr));
    }
}

void apply_raw(
    int64_t q_ptr, int64_t y_ptr, int64_t qb, int64_t qt, int64_t qh, int64_t qd, int q_heads,
    int64_t k_ptr, int64_t z_ptr, int64_t kb, int64_t kt, int64_t kh, int64_t kd, int k_heads,
    int64_t c_ptr, int64_t cb, int64_t ct, int64_t cd,
    int64_t s_ptr, int64_t sb, int64_t st, int64_t sd,
    int batches, int seq, int half_dim, int x_dtype, int c_dtype, int s_dtype,
    bool backward, int device, int64_t stream_handle) {
    if (!batches || !seq || (!q_heads && !k_heads)) return;
    tvm::ffi::MUSADeviceGuard guard(device);
    auto stream = reinterpret_cast<musaStream_t>(stream_handle);
    const Phase cl{cb, ct, cd};
    const Phase sl{sb, st, sd};
    with_code(x_dtype, [&](auto* t) {
        using T = std::remove_pointer_t<decltype(t)>;
        const Input<T> qi{reinterpret_cast<const T*>(q_ptr), reinterpret_cast<T*>(y_ptr),
                          qb, qt, qh, qd, q_heads};
        const Input<T> ki{reinterpret_cast<const T*>(k_ptr), reinterpret_cast<T*>(z_ptr),
                          kb, kt, kh, kd, k_heads};
        with_code(c_dtype, [&](auto* c) {
            using C = std::remove_pointer_t<decltype(c)>;
            with_code(s_dtype, [&](auto* s) {
                using S = std::remove_pointer_t<decltype(s)>;
                if (half_dim % (16 / sizeof(T)) == 0 && packable(qi) && packable(ki)) {
                    launch<T, C, S, true>(qi, ki, reinterpret_cast<const C*>(c_ptr),
                                          reinterpret_cast<const S*>(s_ptr), cl, sl,
                                          batches, seq, half_dim, stream, backward);
                } else {
                    launch<T, C, S, false>(qi, ki, reinterpret_cast<const C*>(c_ptr),
                                           reinterpret_cast<const S*>(s_ptr), cl, sl,
                                           batches, seq, half_dim, stream, backward);
                }
            });
        });
    });
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(vision_rope, apply_raw);
