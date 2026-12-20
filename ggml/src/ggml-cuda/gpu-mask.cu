// Vectorized device-side causal and sliding-window attention mask generation
// (LLAMA_NANO_GPU_MASK=1 / GGML_CUDA_GPU_MASK=1, default OFF).
//
// Fills contiguous F16 or F32 [n_kv, n_rows] masks directly in device memory:
//   dst[row, j] = (j < sink_end || (j >= win_beg && j < win_end)) ? 0.0 : -INF
//
// - Vectorized 16-byte (uint4: 8 halfs / 4 floats) multi-CTA stores when row pointer is 16-byte aligned.
// - Inline by-value row descriptors for n_rows <= 32 (zero host ring, zero event sync, zero mutex,
//   100% CUDA-graph capture safe).
// - Mapped pinned ring fallback for n_rows > 32 (refuses cleanly during stream capture so no
//   cudaEventSynchronize ever runs under capture).
// - Device-counter mode reads a 32-byte ggml_gpu_mask_counter in device/mapped memory directly
//   inside the kernel so captured CUDA graphs regenerate updated masks with zero host sync.

#include "gpu-mask.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

struct ggml_gpu_mask_inline_args {
    ggml_gpu_mask_row rows[GGML_GPU_MASK_INLINE_MAX_ROWS];
};

static std::atomic<int64_t> g_gpu_mask_launches{0};

int64_t ggml_cuda_gpu_mask_launch_count() {
    return g_gpu_mask_launches.load(std::memory_order_relaxed);
}

static bool gpu_mask_trace() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_GPU_MASK_TRACE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

static __device__ __forceinline__ uint32_t gm_pack_half2(int64_t j, ggml_gpu_mask_row row) {
    const uint32_t lo = ggml_gpu_mask_cell_visible(row, j + 0) ? GGML_GPU_MASK_F16_KEEP : GGML_GPU_MASK_F16_DROP;
    const uint32_t hi = ggml_gpu_mask_cell_visible(row, j + 1) ? GGML_GPU_MASK_F16_KEEP : GGML_GPU_MASK_F16_DROP;
    return lo | (hi << 16);
}

static __device__ __forceinline__ void gm_fill_row_f16(
        half * __restrict__ r, int64_t n_kv, ggml_gpu_mask_row raw_row) {
    const ggml_gpu_mask_row row = ggml_gpu_mask_normalize_row(raw_row, n_kv);
    const __half_raw keep_raw = { (unsigned short) GGML_GPU_MASK_F16_KEEP };
    const __half_raw drop_raw = { (unsigned short) GGML_GPU_MASK_F16_DROP };
    const half keep = half(keep_raw);
    const half drop = half(drop_raw);

    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x  * blockDim.x;

    const int64_t s = (int64_t) row.sink_end;
    const int64_t b = (int64_t) row.win_beg;
    const int64_t e = (int64_t) row.win_end;

    if ((((uintptr_t) r) & 15u) == 0u) {
        const int64_t n_vec = n_kv >> 3;
        const uint4 v_keep = make_uint4(0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u);
        const uint4 v_drop = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
        uint4 * __restrict__ rv = (uint4 *) r;

        for (int64_t idx = tid; idx < n_vec; idx += stride) {
            const int64_t j0 = idx << 3;
            const int64_t j1 = j0 + 8;
            if (j1 <= s || (j0 >= b && j1 <= e)) {
                rv[idx] = v_keep;
            } else if (j0 >= s && (j1 <= b || j0 >= e || b >= e)) {
                rv[idx] = v_drop;
            } else {
                rv[idx] = make_uint4(
                    gm_pack_half2(j0 + 0, row),
                    gm_pack_half2(j0 + 2, row),
                    gm_pack_half2(j0 + 4, row),
                    gm_pack_half2(j0 + 6, row));
            }
        }

        if (blockIdx.x == 0) {
            for (int64_t tail_j = (n_vec << 3) + threadIdx.x; tail_j < n_kv; tail_j += blockDim.x) {
                r[tail_j] = ggml_gpu_mask_cell_visible(row, tail_j) ? keep : drop;
            }
        }
    } else {
        for (int64_t j = tid; j < n_kv; j += stride) {
            r[j] = ggml_gpu_mask_cell_visible(row, j) ? keep : drop;
        }
    }
}

static __device__ __forceinline__ void gm_fill_row_f32(
        uint32_t * __restrict__ r, int64_t n_kv, ggml_gpu_mask_row raw_row) {
    const ggml_gpu_mask_row row = ggml_gpu_mask_normalize_row(raw_row, n_kv);
    const uint32_t keep = GGML_GPU_MASK_F32_KEEP;
    const uint32_t drop = GGML_GPU_MASK_F32_DROP;

    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x  * blockDim.x;

    const int64_t s = (int64_t) row.sink_end;
    const int64_t b = (int64_t) row.win_beg;
    const int64_t e = (int64_t) row.win_end;

    if ((((uintptr_t) r) & 15u) == 0u) {
        const int64_t n_vec = n_kv >> 2;
        const uint4 v_keep = make_uint4(keep, keep, keep, keep);
        const uint4 v_drop = make_uint4(drop, drop, drop, drop);
        uint4 * __restrict__ rv = (uint4 *) r;

        for (int64_t idx = tid; idx < n_vec; idx += stride) {
            const int64_t j0 = idx << 2;
            const int64_t j1 = j0 + 4;
            if (j1 <= s || (j0 >= b && j1 <= e)) {
                rv[idx] = v_keep;
            } else if (j0 >= s && (j1 <= b || j0 >= e || b >= e)) {
                rv[idx] = v_drop;
            } else {
                rv[idx] = make_uint4(
                    ggml_gpu_mask_cell_visible(row, j0 + 0) ? keep : drop,
                    ggml_gpu_mask_cell_visible(row, j0 + 1) ? keep : drop,
                    ggml_gpu_mask_cell_visible(row, j0 + 2) ? keep : drop,
                    ggml_gpu_mask_cell_visible(row, j0 + 3) ? keep : drop);
            }
        }

        if (blockIdx.x == 0) {
            for (int64_t tail_j = (n_vec << 2) + threadIdx.x; tail_j < n_kv; tail_j += blockDim.x) {
                r[tail_j] = ggml_gpu_mask_cell_visible(row, tail_j) ? keep : drop;
            }
        }
    } else {
        for (int64_t j = tid; j < n_kv; j += stride) {
            r[j] = ggml_gpu_mask_cell_visible(row, j) ? keep : drop;
        }
    }
}

static __global__ void k_gpu_mask_fill_rows_inline_f16(
        half * __restrict__ dst, const ggml_gpu_mask_inline_args args, int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) {
        return;
    }
    gm_fill_row_f16(dst + row * n_kv, n_kv, args.rows[row]);
}

static __global__ void k_gpu_mask_fill_rows_inline_f32(
        uint32_t * __restrict__ dst, const ggml_gpu_mask_inline_args args, int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) {
        return;
    }
    gm_fill_row_f32(dst + row * n_kv, n_kv, args.rows[row]);
}

static __global__ void k_gpu_mask_fill_rows_ring_f16(
        half * __restrict__ dst, const ggml_gpu_mask_row * __restrict__ rows, int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) {
        return;
    }
    gm_fill_row_f16(dst + row * n_kv, n_kv, rows[row]);
}

static __global__ void k_gpu_mask_fill_rows_ring_f32(
        uint32_t * __restrict__ dst, const ggml_gpu_mask_row * __restrict__ rows, int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) {
        return;
    }
    gm_fill_row_f32(dst + row * n_kv, n_kv, rows[row]);
}

static __global__ void k_gpu_mask_fill_counter_f16(
        half * __restrict__ dst, const ggml_gpu_mask_counter * __restrict__ d_ctr, int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) {
        return;
    }
    const ggml_gpu_mask_counter ctr = *d_ctr;
    gm_fill_row_f16(dst + row * n_kv, n_kv, ggml_gpu_mask_counter_to_row(ctr, row, n_kv));
}

static __global__ void k_gpu_mask_fill_counter_f32(
        uint32_t * __restrict__ dst, const ggml_gpu_mask_counter * __restrict__ d_ctr, int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) {
        return;
    }
    const ggml_gpu_mask_counter ctr = *d_ctr;
    gm_fill_row_f32(dst + row * n_kv, n_kv, ggml_gpu_mask_counter_to_row(ctr, row, n_kv));
}

static inline dim3 gm_grid_for(ggml_type type, int64_t n_kv, int64_t n_rows) {
    constexpr int threads = 256;
    const int64_t vec_w  = (type == GGML_TYPE_F16) ? 8 : 4;
    const int64_t n_work = n_kv >= vec_w ? (n_kv + vec_w - 1) / vec_w : n_kv;
    const unsigned blocks_x = (unsigned) std::min<int64_t>(64, std::max<int64_t>(1, (n_work + threads - 1) / threads));
    return dim3(blocks_x, (unsigned) n_rows);
}

bool ggml_backend_cuda_gpu_mask_fill_rows(
        ggml_backend_t            backend,
        ggml_tensor *             dst,
        const ggml_gpu_mask_row * rows,
        int64_t                   n_rows,
        int64_t                   n_kv) {
    constexpr int    N_SLOTS    = 4;
    constexpr size_t SLOT_BYTES = (size_t) GGML_GPU_MASK_MAX_ROWS * sizeof(ggml_gpu_mask_row);
    constexpr int    threads    = 256;

    if (!backend || !ggml_backend_is_cuda(backend) || !dst || !dst->data || !rows ||
            (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) ||
            !ggml_is_contiguous(dst) || dst->ne[0] != n_kv ||
            n_kv <= 0 || n_rows <= 0 || n_rows > GGML_GPU_MASK_MAX_ROWS ||
            n_rows != dst->ne[1] * dst->ne[2] * dst->ne[3]) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx->scratch_borrowed) {
        return false;
    }

    static std::once_flag once_log;
    std::call_once(once_log, [] {
        GGML_LOG_WARN("[NANO_GPU_MASK] active: vectorized device causal/SWA mask fill (LLAMA_NANO_GPU_MASK=1)\n");
    });

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    const dim3 grid = gm_grid_for(dst->type, n_kv, n_rows);

    const bool use_inline = n_rows <= GGML_GPU_MASK_INLINE_MAX_ROWS;
    if (use_inline) {
        ggml_gpu_mask_inline_args args = {};
        for (int64_t i = 0; i < n_rows; ++i) {
            args.rows[i] = rows[i];
        }
        if (dst->type == GGML_TYPE_F16) {
            k_gpu_mask_fill_rows_inline_f16<<<grid, threads, 0, stream>>>((half *) dst->data, args, n_kv, n_rows);
        } else {
            k_gpu_mask_fill_rows_inline_f32<<<grid, threads, 0, stream>>>((uint32_t *) dst->data, args, n_kv, n_rows);
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        // Never call cudaEventSynchronize/cudaEventRecord inside CUDA stream capture.
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        struct ring {
            std::mutex  mu;
            bool        failed = false;
            char      * host   = nullptr;
            char      * dev    = nullptr;
            cudaEvent_t ev[N_SLOTS] = {};
            int         next   = 0;
        };
        static ring rings[GGML_CUDA_MAX_DEVICES];
        auto & r = rings[ctx->device];
        std::lock_guard<std::mutex> lock(r.mu);
        if (r.failed) {
            return false;
        }
        if (!r.host) {
            if (cudaHostAlloc((void **) &r.host, N_SLOTS * SLOT_BYTES, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void **) &r.dev, r.host, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                r.failed = true;
                GGML_LOG_WARN("%s: no mapped row ring; falling back to host mask fill\n", __func__);
                return false;
            }
            for (auto & e : r.ev) {
                CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            }
        }
        const int slot = r.next;
        r.next = (r.next + 1) % N_SLOTS;
        CUDA_CHECK(cudaEventSynchronize(r.ev[slot]));
        std::memcpy(r.host + slot * SLOT_BYTES, rows, (size_t) n_rows * sizeof(ggml_gpu_mask_row));
        const auto * d_rows = (const ggml_gpu_mask_row *) (r.dev + slot * SLOT_BYTES);
        if (dst->type == GGML_TYPE_F16) {
            k_gpu_mask_fill_rows_ring_f16<<<grid, threads, 0, stream>>>((half *) dst->data, d_rows, n_kv, n_rows);
        } else {
            k_gpu_mask_fill_rows_ring_f32<<<grid, threads, 0, stream>>>((uint32_t *) dst->data, d_rows, n_kv, n_rows);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(r.ev[slot], stream));
    }

    const int64_t launch_idx = g_gpu_mask_launches.fetch_add(1, std::memory_order_relaxed) + 1;
    if (gpu_mask_trace() && launch_idx <= 64) {
        GGML_LOG_INFO("[NANO_GPU_MASK] launch#%lld path=%s type=%s n_rows=%lld n_kv=%lld grid=(%u,%u) r0=[s=%d,%d..%d)\n",
                (long long) launch_idx, use_inline ? "inline" : "ring",
                dst->type == GGML_TYPE_F16 ? "f16" : "f32",
                (long long) n_rows, (long long) n_kv, grid.x, grid.y,
                rows[0].sink_end, rows[0].win_beg, rows[0].win_end);
    }
    return true;
}

bool ggml_backend_cuda_gpu_mask_fill_counter(
        ggml_backend_t                backend,
        ggml_tensor *                 dst,
        const ggml_gpu_mask_counter * d_ctr,
        int64_t                       n_rows,
        int64_t                       n_kv) {
    constexpr int threads = 256;

    if (!backend || !ggml_backend_is_cuda(backend) || !dst || !dst->data || !d_ctr ||
            (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) ||
            !ggml_is_contiguous(dst) || dst->ne[0] != n_kv ||
            n_kv <= 0 || n_rows <= 0 || n_rows > GGML_GPU_MASK_MAX_ROWS ||
            n_rows != dst->ne[1] * dst->ne[2] * dst->ne[3]) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx->scratch_borrowed) {
        return false;
    }

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    const dim3 grid = gm_grid_for(dst->type, n_kv, n_rows);

    if (dst->type == GGML_TYPE_F16) {
        k_gpu_mask_fill_counter_f16<<<grid, threads, 0, stream>>>((half *) dst->data, d_ctr, n_kv, n_rows);
    } else {
        k_gpu_mask_fill_counter_f32<<<grid, threads, 0, stream>>>((uint32_t *) dst->data, d_ctr, n_kv, n_rows);
    }
    CUDA_CHECK(cudaGetLastError());
    g_gpu_mask_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}
