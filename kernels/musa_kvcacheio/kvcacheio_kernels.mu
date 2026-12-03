/*
 * musa_kvcacheio — S5000 Async Hierarchical KV Cache DMA Engine
 *
 * Pure MUSA C++ shared library (zero torch_musa C++ ABI dependency) for MTT S5000 (mp_31).
 * Exploits S5000 PCIe Gen5 x16 (~56 GB/s bulk H2D/D2H), 1.32 TB/s HBM3e uint4 gather/scatter,
 * dual async copy engines (asyncEngineCount=2), and multi-core host DDR5 pipelining.
 */

#include <musa_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace musa_kvcacheio {

// ============================================================================
// Persistent Low-Latency Host Worker Pool (for dual-scattered DDR5 gather/scatter)
// ============================================================================
class HostThreadPool {
public:
    explicit HostThreadPool(int n_threads) : stop_(false), generation_(0), active_tasks_(0) {
        n_threads = std::max(1, std::min(n_threads, 64));
        num_workers_ = n_threads;
        workers_.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.emplace_back([this, i]() { this->worker_loop(i); });
        }
    }

    ~HostThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            generation_++;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void parallel_for(int n_tasks, int max_threads, const std::function<void(int, int)>& fn) {
        if (n_tasks <= 0) return;
        int max_total = num_workers_ + 1;
        int nt = std::min(max_total, std::min(n_tasks, max_threads > 0 ? max_threads : max_total));
        if (nt <= 1) {
            fn(0, n_tasks);
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_mu_);
        int n_bg = nt - 1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_fn_ = &fn;
            current_n_ = n_tasks;
            current_nt_ = nt;
            active_tasks_.store(n_bg, std::memory_order_release);
            generation_++;
        }
        cv_work_.notify_all();

        // Main thread immediately executes slice 0 (zero wakeup latency!)
        int s0 = 0;
        int e0 = (int)((int64_t)n_tasks / nt);
        if (s0 < e0) fn(s0, e0);

        while (active_tasks_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

    int size() const { return num_workers_; }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            int n = 0, nt = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                fn = current_fn_;
                n = current_n_;
                nt = current_nt_;
            }
            int slice_id = tid + 1;
            if (slice_id < nt && fn != nullptr) {
                int start = (int)((int64_t)slice_id * n / nt);
                int end = (int)((int64_t)(slice_id + 1) * n / nt);
                if (start < end) {
                    (*fn)(start, end);
                }
                active_tasks_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    std::vector<std::thread> workers_;
    int num_workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    bool stop_;
    uint64_t generation_;
    std::atomic<int> active_tasks_;
    const std::function<void(int, int)>* current_fn_ = nullptr;
    int current_n_ = 0;
    int current_nt_ = 0;
};

static HostThreadPool& get_host_pool() {
    static HostThreadPool pool(5);
    return pool;
}

class MusaDeviceGuard {
public:
    explicit MusaDeviceGuard(int device_id) {
        status = musaGetDevice(&previous_);
        if (status == musaSuccess && previous_ != device_id) {
            status = musaSetDevice(device_id);
            changed_ = status == musaSuccess;
        }
    }

    ~MusaDeviceGuard() {
        if (changed_) musaSetDevice(previous_);
    }

    musaError_t status;

private:
    int previous_ = 0;
    bool changed_ = false;
};

// ============================================================================
// Per-Device Ring-Buffered Scratch (eliminates async overwrite races across layers!)
// ============================================================================
static constexpr int kRingSlots = 64;

struct EngineScratch {
    // Ring of page_id upload slots (used only when caller does not supply device page_ids)
    int64_t* d_page_ids_ring[kRingSlots] = {};
    int64_t* h_page_ids_ring[kRingSlots] = {};
    size_t page_ids_cap[kRingSlots] = {};
    musaEvent_t page_ids_ev[kRingSlots] = {};
    bool page_ids_in_flight[kRingSlots] = {};
    int page_ring_cursor = 0;

    // Ring of tensor_ptr upload slots (used only when num_tensors > 8)
    uint64_t* d_tensor_ptrs_ring[kRingSlots] = {};
    uint64_t* h_tensor_ptrs_ring[kRingSlots] = {};
    size_t tensor_ptrs_cap[kRingSlots] = {};
    musaEvent_t tensor_ptrs_ev[kRingSlots] = {};
    bool tensor_ptrs_in_flight[kRingSlots] = {};
    int tensor_ring_cursor = 0;

    musaEvent_t ev_pipe[2] = {nullptr, nullptr};
    bool events_init = false;
    std::mutex mu;

    musaError_t ensure_events() {
        if (events_init) return musaSuccess;
        for (int i = 0; i < 2; ++i) {
            musaError_t e = musaEventCreateWithFlags(&ev_pipe[i], musaEventDisableTiming);
            if (e != musaSuccess) return e;
        }
        for (int i = 0; i < kRingSlots; ++i) {
            musaError_t e = musaEventCreateWithFlags(&page_ids_ev[i], musaEventDisableTiming);
            if (e != musaSuccess) return e;
            e = musaEventCreateWithFlags(&tensor_ptrs_ev[i], musaEventDisableTiming);
            if (e != musaSuccess) return e;
        }
        events_init = true;
        return musaSuccess;
    }

    musaError_t upload_page_ids(const int64_t* h_ids, int num_pages, musaStream_t stream, const int64_t** out_d_ids, int* out_slot) {
        musaError_t e = ensure_events();
        if (e != musaSuccess) return e;
        int slot = page_ring_cursor;
        page_ring_cursor = (page_ring_cursor + 1) % kRingSlots;

        if (page_ids_in_flight[slot]) {
            e = musaEventSynchronize(page_ids_ev[slot]);
            if (e != musaSuccess) return e;
            page_ids_in_flight[slot] = false;
        }
        if ((size_t)num_pages > page_ids_cap[slot]) {
            if (d_page_ids_ring[slot]) musaFree(d_page_ids_ring[slot]);
            if (h_page_ids_ring[slot]) musaFreeHost(h_page_ids_ring[slot]);
            size_t cap = std::max<size_t>(num_pages, 4096);
            e = musaMalloc(&d_page_ids_ring[slot], cap * sizeof(int64_t));
            if (e != musaSuccess) return e;
            e = musaHostAlloc(&h_page_ids_ring[slot], cap * sizeof(int64_t), musaHostAllocDefault);
            if (e != musaSuccess) return e;
            page_ids_cap[slot] = cap;
        }
        memcpy(h_page_ids_ring[slot], h_ids, (size_t)num_pages * sizeof(int64_t));
        e = musaMemcpyAsync(d_page_ids_ring[slot], h_page_ids_ring[slot], (size_t)num_pages * sizeof(int64_t), musaMemcpyHostToDevice, stream);
        if (e != musaSuccess) return e;
        *out_d_ids = d_page_ids_ring[slot];
        *out_slot = slot;
        return musaSuccess;
    }

    musaError_t mark_page_ids_done(int slot, musaStream_t stream) {
        if (slot < 0) return musaSuccess;
        musaError_t e = musaEventRecord(page_ids_ev[slot], stream);
        if (e == musaSuccess) page_ids_in_flight[slot] = true;
        return e;
    }

    musaError_t upload_tensor_ptrs(const uint64_t* h_ptrs, int num_tensors, musaStream_t stream, const uint64_t** out_d_ptrs, int* out_slot) {
        musaError_t e = ensure_events();
        if (e != musaSuccess) return e;
        int slot = tensor_ring_cursor;
        tensor_ring_cursor = (tensor_ring_cursor + 1) % kRingSlots;

        if (tensor_ptrs_in_flight[slot]) {
            e = musaEventSynchronize(tensor_ptrs_ev[slot]);
            if (e != musaSuccess) return e;
            tensor_ptrs_in_flight[slot] = false;
        }
        if ((size_t)num_tensors > tensor_ptrs_cap[slot]) {
            if (d_tensor_ptrs_ring[slot]) musaFree(d_tensor_ptrs_ring[slot]);
            if (h_tensor_ptrs_ring[slot]) musaFreeHost(h_tensor_ptrs_ring[slot]);
            size_t cap = std::max<size_t>(num_tensors, 256);
            e = musaMalloc(&d_tensor_ptrs_ring[slot], cap * sizeof(uint64_t));
            if (e != musaSuccess) return e;
            e = musaHostAlloc(&h_tensor_ptrs_ring[slot], cap * sizeof(uint64_t), musaHostAllocDefault);
            if (e != musaSuccess) return e;
            tensor_ptrs_cap[slot] = cap;
        }
        memcpy(h_tensor_ptrs_ring[slot], h_ptrs, (size_t)num_tensors * sizeof(uint64_t));
        e = musaMemcpyAsync(d_tensor_ptrs_ring[slot], h_tensor_ptrs_ring[slot], (size_t)num_tensors * sizeof(uint64_t), musaMemcpyHostToDevice, stream);
        if (e != musaSuccess) return e;
        *out_d_ptrs = d_tensor_ptrs_ring[slot];
        *out_slot = slot;
        return musaSuccess;
    }

    musaError_t mark_tensor_ptrs_done(int slot, musaStream_t stream) {
        if (slot < 0) return musaSuccess;
        musaError_t e = musaEventRecord(tensor_ptrs_ev[slot], stream);
        if (e == musaSuccess) tensor_ptrs_in_flight[slot] = true;
        return e;
    }
};

static EngineScratch& get_scratch(int dev) {
    static EngineScratch scratches[16];
    return scratches[(dev >= 0 && dev < 16) ? dev : 0];
}

// ============================================================================
// Vectorized 128-bit (uint4) MUSA Gather / Scatter Kernels
//   - Fast by-value TensorPtrs8 path for num_tensors <= 8 (zero extra H2D copy, 100% async race-free!)
//   - General pointer-array path for num_tensors > 8 (e.g. 96-tensor all-layer batches)
// ============================================================================
struct TensorPtrs8 {
    uint64_t ptrs[8];
};

__global__ void kv_gather_pages_u128_inline_kernel(
    uint8_t* __restrict__ staging_dst,
    TensorPtrs8 src_ptrs,
    const int64_t* __restrict__ src_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes
) {
    int p = blockIdx.x;
    int t = blockIdx.y;
    if (p >= num_pages) return;

    int64_t page_id = src_page_ids[p];
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(src_ptrs.ptrs[t])
                            + (size_t)page_id * src_page_stride_bytes;
    uint8_t* dst_base = staging_dst + ((size_t)t * (size_t)num_pages + (size_t)p) * page_bytes;

    size_t n_vec = page_bytes >> 4;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src_base);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst_base);

    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    size_t tail_off = n_vec << 4;
    for (size_t i = tail_off + threadIdx.x; i < page_bytes; i += blockDim.x) {
        dst_base[i] = src_base[i];
    }
}

__global__ void kv_scatter_pages_u128_inline_kernel(
    TensorPtrs8 dst_ptrs,
    const uint8_t* __restrict__ staging_src,
    const int64_t* __restrict__ dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes
) {
    int p = blockIdx.x;
    int t = blockIdx.y;
    if (p >= num_pages) return;

    int64_t page_id = dst_page_ids[p];
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_ptrs.ptrs[t])
                      + (size_t)page_id * dst_page_stride_bytes;
    const uint8_t* src_base = staging_src + ((size_t)t * (size_t)num_pages + (size_t)p) * page_bytes;

    size_t n_vec = page_bytes >> 4;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src_base);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst_base);

    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    size_t tail_off = n_vec << 4;
    for (size_t i = tail_off + threadIdx.x; i < page_bytes; i += blockDim.x) {
        dst_base[i] = src_base[i];
    }
}

__global__ void kv_gather_pages_u128_kernel(
    uint8_t* __restrict__ staging_dst,
    const uint64_t* __restrict__ src_tensor_ptrs,
    const int64_t* __restrict__ src_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes
) {
    int p = blockIdx.x;
    int t = blockIdx.y;
    if (p >= num_pages) return;

    int64_t page_id = src_page_ids[p];
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(src_tensor_ptrs[t])
                            + (size_t)page_id * src_page_stride_bytes;
    uint8_t* dst_base = staging_dst + ((size_t)t * (size_t)num_pages + (size_t)p) * page_bytes;

    size_t n_vec = page_bytes >> 4;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src_base);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst_base);

    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    size_t tail_off = n_vec << 4;
    for (size_t i = tail_off + threadIdx.x; i < page_bytes; i += blockDim.x) {
        dst_base[i] = src_base[i];
    }
}

__global__ void kv_scatter_pages_u128_kernel(
    const uint64_t* __restrict__ dst_tensor_ptrs,
    const uint8_t* __restrict__ staging_src,
    const int64_t* __restrict__ dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes
) {
    int p = blockIdx.x;
    int t = blockIdx.y;
    if (p >= num_pages) return;

    int64_t page_id = dst_page_ids[p];
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_tensor_ptrs[t])
                      + (size_t)page_id * dst_page_stride_bytes;
    const uint8_t* src_base = staging_src + ((size_t)t * (size_t)num_pages + (size_t)p) * page_bytes;

    size_t n_vec = page_bytes >> 4;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src_base);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst_base);

    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    size_t tail_off = n_vec << 4;
    for (size_t i = tail_off + threadIdx.x; i < page_bytes; i += blockDim.x) {
        dst_base[i] = src_base[i];
    }
}

static inline bool is_contiguous_range(const int64_t* ids, int n) {
    if (n <= 1) return true;
    int64_t first = ids[0];
    for (int i = 1; i < n; ++i) {
        if (ids[i] != first + i) return false;
    }
    return true;
}

static musaError_t launch_gpu_gather_dispatch(
    uint8_t* staging_dst,
    const uint64_t* h_tensor_ptrs,
    const uint64_t* d_tensor_ptrs,
    int num_tensors,
    const int64_t* d_page_ids,
    int chunk_pages,
    size_t page_bytes,
    size_t page_stride_bytes,
    musaStream_t stream
) {
    dim3 grid((unsigned int)chunk_pages, (unsigned int)num_tensors, 1);
    dim3 block(256, 1, 1);
    if (num_tensors <= 8) {
        TensorPtrs8 tp = {};
        for (int i = 0; i < num_tensors; ++i) tp.ptrs[i] = h_tensor_ptrs[i];
        kv_gather_pages_u128_inline_kernel<<<grid, block, 0, stream>>>(
            staging_dst, tp, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    } else {
        kv_gather_pages_u128_kernel<<<grid, block, 0, stream>>>(
            staging_dst, d_tensor_ptrs, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    }
    return musaGetLastError();
}

static musaError_t launch_gpu_scatter_dispatch(
    const uint64_t* h_tensor_ptrs,
    const uint64_t* d_tensor_ptrs,
    const uint8_t* staging_src,
    int num_tensors,
    const int64_t* d_page_ids,
    int chunk_pages,
    size_t page_bytes,
    size_t page_stride_bytes,
    musaStream_t stream
) {
    dim3 grid((unsigned int)chunk_pages, (unsigned int)num_tensors, 1);
    dim3 block(256, 1, 1);
    if (num_tensors <= 8) {
        TensorPtrs8 tp = {};
        for (int i = 0; i < num_tensors; ++i) tp.ptrs[i] = h_tensor_ptrs[i];
        kv_scatter_pages_u128_inline_kernel<<<grid, block, 0, stream>>>(
            tp, staging_src, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    } else {
        kv_scatter_pages_u128_kernel<<<grid, block, 0, stream>>>(
            d_tensor_ptrs, staging_src, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    }
    return musaGetLastError();
}

} // namespace musa_kvcacheio

using namespace musa_kvcacheio;

extern "C" {

// ============================================================================
// Pinned Host Memory Utilities
// ============================================================================
void* musa_kv_alloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    if (musaHostAlloc(&ptr, bytes, musaHostAllocDefault) != musaSuccess) {
        return nullptr;
    }
    return ptr;
}

int musa_kv_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return (int)musaFreeHost(ptr);
}

int musa_kv_register_host(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    return (int)musaHostRegister(ptr, bytes, musaHostRegisterDefault);
}

int musa_kv_unregister_host(void* ptr) {
    if (!ptr) return 0;
    return (int)musaHostUnregister(ptr);
}

// ============================================================================
// Mode A: Contiguous-Run Coalesced musaMemcpyAsync Engine
// ============================================================================
int musa_kv_transfer_coalesced(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    int num_tensors,
    const int64_t* src_page_ids,
    const int64_t* dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    size_t dst_page_stride_bytes,
    int direction,
    int sort_for_coalesce,
    int device_id,
    void* musa_stream,
    int* out_num_runs
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) {
        if (out_num_runs) *out_num_runs = 0;
        return 0;
    }

    MusaDeviceGuard device(device_id);
    if (device.status != musaSuccess) return (int)device.status;
    musaStream_t stream = reinterpret_cast<musaStream_t>(musa_stream);
    musaMemcpyKind kind = (direction == 0) ? musaMemcpyHostToDevice
                        : (direction == 1) ? musaMemcpyDeviceToHost
                                           : musaMemcpyDeviceToDevice;

    bool can_coalesce = (src_page_stride_bytes == page_bytes) && (dst_page_stride_bytes == page_bytes);

    if (can_coalesce && is_contiguous_range(src_page_ids, num_pages) && is_contiguous_range(dst_page_ids, num_pages)) {
        size_t total_bytes = (size_t)num_pages * page_bytes;
        size_t s_off = (size_t)src_page_ids[0] * src_page_stride_bytes;
        size_t d_off = (size_t)dst_page_ids[0] * dst_page_stride_bytes;
        for (int t = 0; t < num_tensors; ++t) {
            musaError_t e = musaMemcpyAsync(
                reinterpret_cast<void*>(dst_ptrs[t] + d_off),
                reinterpret_cast<const void*>(src_ptrs[t] + s_off),
                total_bytes, kind, stream
            );
            if (e != musaSuccess) return (int)e;
        }
        if (out_num_runs) *out_num_runs = 1;
        return 0;
    }

    struct Run { int64_t src_start; int64_t dst_start; int count; };
    thread_local std::vector<std::pair<int64_t, int64_t>> pairs;
    thread_local std::vector<Run> runs;
    runs.clear();

    if (can_coalesce && sort_for_coalesce) {
        pairs.resize(num_pages);
        for (int i = 0; i < num_pages; ++i) {
            pairs[i] = {src_page_ids[i], dst_page_ids[i]};
        }
        std::sort(pairs.begin(), pairs.end());

        int64_t s0 = pairs[0].first;
        int64_t d0 = pairs[0].second;
        int cnt = 1;
        for (int i = 1; i < num_pages; ++i) {
            if (pairs[i].first == s0 + cnt && pairs[i].second == d0 + cnt) {
                cnt++;
            } else {
                runs.push_back({s0, d0, cnt});
                s0 = pairs[i].first;
                d0 = pairs[i].second;
                cnt = 1;
            }
        }
        runs.push_back({s0, d0, cnt});
    } else if (can_coalesce) {
        int64_t s0 = src_page_ids[0];
        int64_t d0 = dst_page_ids[0];
        int cnt = 1;
        for (int i = 1; i < num_pages; ++i) {
            if (src_page_ids[i] == s0 + cnt && dst_page_ids[i] == d0 + cnt) {
                cnt++;
            } else {
                runs.push_back({s0, d0, cnt});
                s0 = src_page_ids[i];
                d0 = dst_page_ids[i];
                cnt = 1;
            }
        }
        runs.push_back({s0, d0, cnt});
    } else {
        runs.reserve(num_pages);
        for (int i = 0; i < num_pages; ++i) {
            runs.push_back({src_page_ids[i], dst_page_ids[i], 1});
        }
    }

    for (int t = 0; t < num_tensors; ++t) {
        uint64_t sb = src_ptrs[t];
        uint64_t db = dst_ptrs[t];
        for (const auto& r : runs) {
            musaError_t e = musaMemcpyAsync(
                reinterpret_cast<void*>(db + (size_t)r.dst_start * dst_page_stride_bytes),
                reinterpret_cast<const void*>(sb + (size_t)r.src_start * src_page_stride_bytes),
                (size_t)r.count * page_bytes,
                kind,
                stream
            );
            if (e != musaSuccess) return (int)e;
        }
    }

    if (out_num_runs) *out_num_runs = (int)runs.size();
    return 0;
}

// ============================================================================
// GPU-only Vectorized uint4 Gather / Scatter (zero-race by-value fast path!)
// ============================================================================
int musa_kv_gather_gpu_only(
    void* staging_dst,
    const uint64_t* src_ptrs,
    int num_tensors,
    const int64_t* src_page_ids_h,
    const int64_t* src_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    int device_id,
    void* musa_stream
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) return 0;
    MusaDeviceGuard device(device_id);
    if (device.status != musaSuccess) return (int)device.status;
    musaStream_t stream = reinterpret_cast<musaStream_t>(musa_stream);

    // Fast path: num_tensors <= 8 AND caller provided device page_ids -> ZERO lock, ZERO H2D copy!
    if (num_tensors <= 8 && src_page_ids_d != nullptr) {
        return (int)launch_gpu_gather_dispatch(
            reinterpret_cast<uint8_t*>(staging_dst),
            src_ptrs, nullptr, num_tensors, src_page_ids_d,
            num_pages, page_bytes, src_page_stride_bytes, stream
        );
    }

    auto& sc = get_scratch(device_id);
    std::lock_guard<std::mutex> lk(sc.mu);

    const uint64_t* d_ptrs = nullptr;
    int ptr_slot = -1;
    musaError_t e = musaSuccess;
    if (num_tensors > 8) {
        e = sc.upload_tensor_ptrs(src_ptrs, num_tensors, stream, &d_ptrs, &ptr_slot);
        if (e != musaSuccess) return (int)e;
    }

    const int64_t* d_ids = src_page_ids_d;
    int id_slot = -1;
    if (!d_ids) {
        e = sc.upload_page_ids(src_page_ids_h, num_pages, stream, &d_ids, &id_slot);
        if (e != musaSuccess) return (int)e;
    }

    e = launch_gpu_gather_dispatch(
        reinterpret_cast<uint8_t*>(staging_dst),
        src_ptrs, d_ptrs, num_tensors, d_ids,
        num_pages, page_bytes, src_page_stride_bytes, stream
    );
    if (e != musaSuccess) return (int)e;
    if (ptr_slot >= 0) sc.mark_tensor_ptrs_done(ptr_slot, stream);
    if (id_slot >= 0) sc.mark_page_ids_done(id_slot, stream);
    return 0;
}

int musa_kv_scatter_gpu_only(
    const uint64_t* dst_ptrs,
    const void* staging_src,
    int num_tensors,
    const int64_t* dst_page_ids_h,
    const int64_t* dst_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes,
    int device_id,
    void* musa_stream
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) return 0;
    MusaDeviceGuard device(device_id);
    if (device.status != musaSuccess) return (int)device.status;
    musaStream_t stream = reinterpret_cast<musaStream_t>(musa_stream);

    if (num_tensors <= 8 && dst_page_ids_d != nullptr) {
        return (int)launch_gpu_scatter_dispatch(
            dst_ptrs, nullptr, reinterpret_cast<const uint8_t*>(staging_src),
            num_tensors, dst_page_ids_d, num_pages, page_bytes, dst_page_stride_bytes, stream
        );
    }

    auto& sc = get_scratch(device_id);
    std::lock_guard<std::mutex> lk(sc.mu);

    const uint64_t* d_ptrs = nullptr;
    int ptr_slot = -1;
    musaError_t e = musaSuccess;
    if (num_tensors > 8) {
        e = sc.upload_tensor_ptrs(dst_ptrs, num_tensors, stream, &d_ptrs, &ptr_slot);
        if (e != musaSuccess) return (int)e;
    }

    const int64_t* d_ids = dst_page_ids_d;
    int id_slot = -1;
    if (!d_ids) {
        e = sc.upload_page_ids(dst_page_ids_h, num_pages, stream, &d_ids, &id_slot);
        if (e != musaSuccess) return (int)e;
    }

    e = launch_gpu_scatter_dispatch(
        dst_ptrs, d_ptrs, reinterpret_cast<const uint8_t*>(staging_src),
        num_tensors, d_ids, num_pages, page_bytes, dst_page_stride_bytes, stream
    );
    if (e != musaSuccess) return (int)e;
    if (ptr_slot >= 0) sc.mark_tensor_ptrs_done(ptr_slot, stream);
    if (id_slot >= 0) sc.mark_page_ids_done(id_slot, stream);
    return 0;
}

// ============================================================================
// Mode B: GPU-Staged Gather/Scatter + Single Bulk DMA Engine
// ============================================================================
int musa_kv_transfer_staged(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    int num_tensors,
    const int64_t* src_page_ids_h,
    const int64_t* dst_page_ids_h,
    const int64_t* gpu_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    size_t dst_page_stride_bytes,
    int direction,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    void* host_staging_buf,
    size_t host_staging_bytes,
    int host_is_contiguous,
    int num_host_threads,
    int device_id,
    void* musa_stream
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) return 0;
    if (!gpu_staging_buf || gpu_staging_bytes < (size_t)num_tensors * page_bytes) {
        return (int)musaErrorInvalidValue;
    }

    MusaDeviceGuard device(device_id);
    if (device.status != musaSuccess) return (int)device.status;
    auto& sc = get_scratch(device_id);
    std::lock_guard<std::mutex> lk(sc.mu);

    musaStream_t stream = reinterpret_cast<musaStream_t>(musa_stream);
    const bool is_h2d = (direction == 0);
    const uint64_t* gpu_ptrs = is_h2d ? dst_ptrs : src_ptrs;
    const uint64_t* host_ptrs = is_h2d ? src_ptrs : dst_ptrs;
    const int64_t* gpu_ids_h = is_h2d ? dst_page_ids_h : src_page_ids_h;
    const int64_t* host_ids_h = is_h2d ? src_page_ids_h : dst_page_ids_h;
    size_t gpu_stride = is_h2d ? dst_page_stride_bytes : src_page_stride_bytes;
    size_t host_stride = is_h2d ? src_page_stride_bytes : dst_page_stride_bytes;

    const uint64_t* d_gpu_ptrs = nullptr;
    int ptr_slot = -1;
    musaError_t e = musaSuccess;
    if (num_tensors > 8) {
        e = sc.upload_tensor_ptrs(gpu_ptrs, num_tensors, stream, &d_gpu_ptrs, &ptr_slot);
        if (e != musaSuccess) return (int)e;
    }

    const int64_t* d_gpu_ids = gpu_page_ids_d;
    int id_slot = -1;
    if (!d_gpu_ids) {
        e = sc.upload_page_ids(gpu_ids_h, num_pages, stream, &d_gpu_ids, &id_slot);
        if (e != musaSuccess) return (int)e;
    }

    bool host_contig = false;
    if (host_is_contiguous == 1) {
        host_contig = (host_stride == page_bytes);
    } else if (host_is_contiguous == -1) {
        host_contig = (host_stride == page_bytes) && is_contiguous_range(host_ids_h, num_pages);
    }

    // Subcase B1: Host Contiguous, GPU Scattered -> Bulk DMA + Vectorized GPU Kernel
    if (host_contig) {
        size_t bytes_per_page_all_t = (size_t)num_tensors * page_bytes;
        int max_pages_chunk = (int)(gpu_staging_bytes / bytes_per_page_all_t);
        if (max_pages_chunk <= 0) return (int)musaErrorInvalidValue;

        uint8_t* g_stage = reinterpret_cast<uint8_t*>(gpu_staging_buf);
        int64_t host_base_page = host_ids_h[0];

        bool host_tensors_packed = (num_tensors > 1) && (host_base_page == 0);
        for (int t = 1; t < num_tensors && host_tensors_packed; ++t) {
            if (host_ptrs[t] != host_ptrs[t - 1] + (size_t)num_pages * page_bytes) {
                host_tensors_packed = false;
            }
        }

        for (int off = 0; off < num_pages; off += max_pages_chunk) {
            int cur_pages = std::min(max_pages_chunk, num_pages - off);
            size_t tensor_chunk_bytes = (size_t)cur_pages * page_bytes;

            if (is_h2d) {
                if (host_tensors_packed && cur_pages == num_pages) {
                    e = musaMemcpyAsync(
                        g_stage,
                        reinterpret_cast<const void*>(host_ptrs[0] + (size_t)(host_base_page + off) * page_bytes),
                        (size_t)num_tensors * tensor_chunk_bytes,
                        musaMemcpyHostToDevice,
                        stream
                    );
                    if (e != musaSuccess) return (int)e;
                } else {
                    for (int t = 0; t < num_tensors; ++t) {
                        e = musaMemcpyAsync(
                            g_stage + (size_t)t * tensor_chunk_bytes,
                            reinterpret_cast<const void*>(host_ptrs[t] + (size_t)(host_base_page + off) * page_bytes),
                            tensor_chunk_bytes,
                            musaMemcpyHostToDevice,
                            stream
                        );
                        if (e != musaSuccess) return (int)e;
                    }
                }
                e = launch_gpu_scatter_dispatch(
                    gpu_ptrs, d_gpu_ptrs, g_stage, num_tensors,
                    d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
                );
                if (e != musaSuccess) return (int)e;
            } else {
                e = launch_gpu_gather_dispatch(
                    g_stage, gpu_ptrs, d_gpu_ptrs, num_tensors,
                    d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
                );
                if (e != musaSuccess) return (int)e;

                if (host_tensors_packed && cur_pages == num_pages) {
                    e = musaMemcpyAsync(
                        reinterpret_cast<void*>(host_ptrs[0] + (size_t)(host_base_page + off) * page_bytes),
                        g_stage,
                        (size_t)num_tensors * tensor_chunk_bytes,
                        musaMemcpyDeviceToHost,
                        stream
                    );
                    if (e != musaSuccess) return (int)e;
                } else {
                    for (int t = 0; t < num_tensors; ++t) {
                        e = musaMemcpyAsync(
                            reinterpret_cast<void*>(host_ptrs[t] + (size_t)(host_base_page + off) * page_bytes),
                            g_stage + (size_t)t * tensor_chunk_bytes,
                            tensor_chunk_bytes,
                            musaMemcpyDeviceToHost,
                            stream
                        );
                        if (e != musaSuccess) return (int)e;
                    }
                }
            }
        }
        if (ptr_slot >= 0) sc.mark_tensor_ptrs_done(ptr_slot, stream);
        if (id_slot >= 0) sc.mark_page_ids_done(id_slot, stream);
        return 0;
    }

    // Subcase B2: BOTH Host & GPU Scattered -> Double-Buffered Chunk-Pipelined
    if (!host_staging_buf || host_staging_bytes < (size_t)num_tensors * page_bytes) {
        return (int)musaErrorInvalidValue;
    }
    e = sc.ensure_events();
    if (e != musaSuccess) return (int)e;

    size_t bytes_per_page_all_t = (size_t)num_tensors * page_bytes;
    size_t min_stage_bytes = std::min(gpu_staging_bytes, host_staging_bytes);
    size_t total_bytes = (size_t)num_pages * bytes_per_page_all_t;

    int num_slots = (min_stage_bytes >= 2 * bytes_per_page_all_t && total_bytes >= 16ULL * 1024 * 1024) ? 2 : 1;
    size_t slot_cap_bytes = min_stage_bytes / num_slots;
    size_t target_chunk_bytes = (num_slots == 2) ? std::min(slot_cap_bytes, (size_t)(16ULL * 1024 * 1024)) : slot_cap_bytes;
    int chunk_pages = std::max(1, (int)(target_chunk_bytes / bytes_per_page_all_t));
    if (num_slots == 2 && num_pages >= 64) {
        int desired_chunks = (total_bytes >= 64ULL * 1024 * 1024) ? 4 : 2;
        chunk_pages = std::min(chunk_pages, std::max(16, (num_pages + desired_chunks - 1) / desired_chunks));
    }

    uint8_t* g_slots[2] = {
        reinterpret_cast<uint8_t*>(gpu_staging_buf),
        reinterpret_cast<uint8_t*>(gpu_staging_buf) + (num_slots == 2 ? slot_cap_bytes : 0)
    };
    uint8_t* h_slots[2] = {
        reinterpret_cast<uint8_t*>(host_staging_buf),
        reinterpret_cast<uint8_t*>(host_staging_buf) + (num_slots == 2 ? slot_cap_bytes : 0)
    };

    auto& pool = get_host_pool();
    int n_threads = (num_host_threads > 0) ? num_host_threads : ((total_bytes <= 4ULL * 1024 * 1024) ? 2 : ((total_bytes <= 16ULL * 1024 * 1024) ? 4 : 6));

    if (is_h2d) {
        bool slot_in_flight[2] = {false, false};
        int chunk_idx = 0;
        for (int off = 0; off < num_pages; off += chunk_pages, ++chunk_idx) {
            int cur_pages = std::min(chunk_pages, num_pages - off);
            int slot = (num_slots == 2) ? (chunk_idx & 1) : 0;
            size_t tensor_chunk_bytes = (size_t)cur_pages * page_bytes;
            size_t chunk_total_bytes = (size_t)num_tensors * tensor_chunk_bytes;

            if (slot_in_flight[slot]) {
                e = musaEventSynchronize(sc.ev_pipe[slot]);
                if (e != musaSuccess) break;
                slot_in_flight[slot] = false;
            }

            uint8_t* h_dst_base = h_slots[slot];
            int total_work = num_tensors * cur_pages;
            pool.parallel_for(total_work, n_threads, [&](int w_start, int w_end) {
                for (int w = w_start; w < w_end; ++w) {
                    int t = w / cur_pages;
                    int p = w - t * cur_pages;
                    int64_t h_id = host_ids_h[off + p];
                    const void* s = reinterpret_cast<const void*>(host_ptrs[t] + (size_t)h_id * host_stride);
                    void* d = h_dst_base + ((size_t)t * (size_t)cur_pages + (size_t)p) * page_bytes;
                    memcpy(d, s, page_bytes);
                }
            });

            e = musaMemcpyAsync(g_slots[slot], h_dst_base, chunk_total_bytes, musaMemcpyHostToDevice, stream);
            if (e != musaSuccess) break;
            e = musaEventRecord(sc.ev_pipe[slot], stream);
            if (e != musaSuccess) {
                musaStreamSynchronize(stream);
                break;
            }
            slot_in_flight[slot] = true;

            e = launch_gpu_scatter_dispatch(
                gpu_ptrs, d_gpu_ptrs, g_slots[slot], num_tensors,
                d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
            );
            if (e != musaSuccess) break;
        }
        for (int s = 0; s < num_slots; ++s) {
            if (slot_in_flight[s]) {
                musaError_t drain = musaEventSynchronize(sc.ev_pipe[s]);
                if (e == musaSuccess) e = drain;
            }
        }
    } else {
        struct PendingChunk { int off; int cur_pages; int slot; bool valid; };
        PendingChunk prev = {0, 0, 0, false};

        auto do_host_scatter = [&](const PendingChunk& pc) -> musaError_t {
            musaError_t err = musaEventSynchronize(sc.ev_pipe[pc.slot]);
            if (err != musaSuccess) return err;
            const uint8_t* h_src_base = h_slots[pc.slot];
            int total_work = num_tensors * pc.cur_pages;
            pool.parallel_for(total_work, n_threads, [&](int w_start, int w_end) {
                for (int w = w_start; w < w_end; ++w) {
                    int t = w / pc.cur_pages;
                    int p = w - t * pc.cur_pages;
                    int64_t h_id = host_ids_h[pc.off + p];
                    void* d = reinterpret_cast<void*>(host_ptrs[t] + (size_t)h_id * host_stride);
                    const void* s = h_src_base + ((size_t)t * (size_t)pc.cur_pages + (size_t)p) * page_bytes;
                    memcpy(d, s, page_bytes);
                }
            });
            return musaSuccess;
        };

        int chunk_idx = 0;
        for (int off = 0; off < num_pages; off += chunk_pages, ++chunk_idx) {
            int cur_pages = std::min(chunk_pages, num_pages - off);
            int slot = (num_slots == 2) ? (chunk_idx & 1) : 0;
            size_t chunk_total_bytes = (size_t)num_tensors * (size_t)cur_pages * page_bytes;

            if (num_slots == 1 && prev.valid) {
                e = do_host_scatter(prev);
                if (e != musaSuccess) return (int)e;
                prev.valid = false;
            }

            e = launch_gpu_gather_dispatch(
                g_slots[slot], gpu_ptrs, d_gpu_ptrs, num_tensors,
                d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
            );
            if (e != musaSuccess) return (int)e;

            e = musaMemcpyAsync(h_slots[slot], g_slots[slot], chunk_total_bytes, musaMemcpyDeviceToHost, stream);
            if (e != musaSuccess) return (int)e;
            e = musaEventRecord(sc.ev_pipe[slot], stream);
            if (e != musaSuccess) return (int)e;

            if (prev.valid) {
                e = do_host_scatter(prev);
                if (e != musaSuccess) return (int)e;
            }
            prev = {off, cur_pages, slot, true};
        }
        if (prev.valid) {
            e = do_host_scatter(prev);
            if (e != musaSuccess) return (int)e;
        }
    }

    if (ptr_slot >= 0) sc.mark_tensor_ptrs_done(ptr_slot, stream);
    if (id_slot >= 0) sc.mark_page_ids_done(id_slot, stream);
    return (int)e;
}

} // extern "C"
