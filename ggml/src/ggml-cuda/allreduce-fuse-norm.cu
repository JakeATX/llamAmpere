#include "allreduce-fuse-norm.cuh"

#if !defined(GGML_USE_MUSA)

#include "allreduce-fuse.cuh"
#include "convert.cuh"

#include <cstring>

// System-scope release store to mapped pinned host memory or peer BAR1 VRAM.
static __device__ __forceinline__ void ggml_cuda_ar_fn_store_release_sys(uint32_t * p, uint32_t val) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(val) : "memory");
#else
    __threadfence_system();
    *(volatile uint32_t *) p = val;
    __threadfence_system();
#endif
}

// System-scope relaxed load for arrival polling without per-poll full fences.
static __device__ __forceinline__ uint32_t ggml_cuda_ar_fn_load_relaxed_sys(const uint32_t * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(p));
    return val;
#else
    return *(const volatile uint32_t *) p;
#endif
}

// System-scope acquire fence executed once after the spin exits, strictly
// before __syncthreads() so every thread in the CTA causally observes host_other.
static __device__ __forceinline__ void ggml_cuda_ar_fn_fence_acq_rel_sys() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

// Cache-bypassing global load (.cv) for Phase 3 reads from mapped pinned host
// memory or peer-written VRAM, preventing stale L1 reads across slot reuses.
template <int nbytes>
static __device__ __forceinline__ void ggml_cuda_ar_fn_load_cv(void * __restrict__ dst, const void * __restrict__ src) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    if constexpr (nbytes == 16) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src));
        memcpy(dst, &v, 16);
    } else if constexpr (nbytes == 2) {
        uint16_t v;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(src));
        memcpy(dst, &v, 2);
    } else {
        ggml_cuda_memcpy_1<nbytes>(dst, src);
    }
#else
    ggml_cuda_memcpy_1<nbytes>(dst, src);
#endif
}

// Capture-safe 2-GPU BF16-wire AllReduce + Residual ADD + RMSNorm * gamma.
// Each CTA owns one complete token row (row = blockIdx.x) from Phase 1 push
// through Phase 2 peer arrival wait to Phase 3 fused reduce + add + RMSNorm.
// Because nrows <= GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS (8), each CTA uses its
// own (slot, rank, row) arrival word and monotonic local VRAM counter with
// zero cross-CTA synchronization.
template <int block_size, bool sandwich, bool P2P_SPIN>
static __global__ void __launch_bounds__(block_size) ggml_cuda_ar_fuse_norm_kernel(
        const float       *                p_own,
        const float       *                x_res,
        float             *                res_dst,
        const float       * __restrict__   gamma,
        float             *                norm_dst,
        nv_bfloat16       * __restrict__   host_mine,
        const nv_bfloat16 * __restrict__   host_other,
        const int                          ncols,
        const int                          row_wire_stride,
        const float                        eps,
        uint32_t          * __restrict__   dev_counter_mine,
        uint32_t          *                arrival_mine,
        const uint32_t    *                arrival_other,
        const uint64_t                     timeout_ns,
        uint32_t          *                err_mine,
        const ggml_cuda_ar_sandwich_args   sw) {
    constexpr int ELEMS_PER_VEC = 8; // 16 bytes = 8 x nv_bfloat16
    constexpr int ARRIVAL_WORDS = (int) (GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE / sizeof(uint32_t));

    const int tid = threadIdx.x;
    const int row = blockIdx.x;

    extern __shared__ uint4 s_peer_raw[];
    nv_bfloat16 * s_peer = reinterpret_cast<nv_bfloat16 *>(s_peer_raw);
    __shared__ float s_sum[32];
    __shared__ int   s_timed_out;

    const int64_t row_off  = static_cast<int64_t>(row) * ncols;
    const int64_t wire_off = static_cast<int64_t>(row) * row_wire_stride;

    const float       * p_row     = p_own    + row_off;
    const float       * x_row     = x_res    + row_off;
    float             * r_row     = res_dst  + row_off;
    float             * n_row     = norm_dst + row_off;
    nv_bfloat16       * mine_row  = host_mine  + wire_off;
    const nv_bfloat16 * other_row = host_other + wire_off;

    // Advance this (slot, rank, row) monotonic counter in local VRAM; single
    // writer on a FIFO stream, unsigned wrap is well-defined and safe with !=.
    uint32_t next_tok = 0;
    if (tid == 0) {
        next_tok = dev_counter_mine[row] + 1u;
        dev_counter_mine[row] = next_tok;
    }

    // Phase 1: push this row's FP32 partial as coalesced 16-byte BF16 vectors.
    const int ncols_vec = ncols / ELEMS_PER_VEC;
    const int tail      = ncols_vec * ELEMS_PER_VEC;
    for (int v = tid; v < ncols_vec; v += block_size) {
        const int off = v * ELEMS_PER_VEC;
        alignas(16) nv_bfloat16 wire[ELEMS_PER_VEC];
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
            wire[k] = ggml_cuda_cast<nv_bfloat16>(p_row[off + k]);
        }
        ggml_cuda_memcpy_1<sizeof(wire)>(&mine_row[off], wire);
    }
    if (tid < ncols - tail) {
        mine_row[tail + tid] = ggml_cuda_cast<nv_bfloat16>(p_row[tail + tid]);
    }

    // Wait for all threads in this CTA to issue Phase 1 stores.
    __syncthreads();

    // Phase 2: thread 0 publishes next_tok with system-scope release, spins on
    // peer's counter with backoff + optional bounded timeout, then acquires
    // strictly BEFORE __syncthreads() so every thread causally observes other_row.
    if (tid == 0) {
        uint32_t       * my_slot    = arrival_mine  + row * ARRIVAL_WORDS;
        const uint32_t * other_slot = arrival_other + row * ARRIVAL_WORDS;

        ggml_cuda_ar_fn_store_release_sys(my_slot, next_tok);

        int            timed_out = 0;
        const uint64_t t0        = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
        int            spins     = 0;
        while (ggml_cuda_ar_fn_load_relaxed_sys(other_slot) != next_tok) {
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_LOCKSTEP)) {
                timed_out = 1;
                break;
            }
#ifdef GGML_USE_HIP
            if (spins < 32) {
                __builtin_amdgcn_s_sleep(4);
            } else if (spins < 128) {
                __builtin_amdgcn_s_sleep(16);
            } else {
                __builtin_amdgcn_s_sleep(40);
            }
            ++spins;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            if constexpr (P2P_SPIN) {
                if (spins >= 128) {
                    __nanosleep(spins < 256 ? 32u : (spins < 512 ? 256u : 1000u));
                }
            } else {
                __nanosleep(spins < 32 ? 100u : (spins < 128 ? 400u : 1000u));
            }
            if (spins < 512) {
                ++spins;
            }
#else
            GGML_UNUSED(spins);
            NO_DEVICE_CODE;
#endif
        }

        ggml_cuda_ar_fn_fence_acq_rel_sys();
        s_timed_out = timed_out;
    }

    __syncthreads();

    if (s_timed_out) {
        return; // peer never arrived: host aborts on the error word
    }

    // Phase 3a: pull peer's BF16 row into shared memory using 16-byte
    // cache-bypassing loads so PCIe reads stay coalesced while Phase 3b
    // preserves the exact scalar block_size stride of rms_norm_f32.
    for (int v = tid; v < ncols_vec; v += block_size) {
        const int off = v * ELEMS_PER_VEC;
        ggml_cuda_ar_fn_load_cv<ELEMS_PER_VEC * sizeof(nv_bfloat16)>(&s_peer[off], &other_row[off]);
    }
    if (tid < ncols - tail) {
        ggml_cuda_ar_fn_load_cv<sizeof(nv_bfloat16)>(&s_peer[tail + tid], &other_row[tail + tid]);
    }

    __syncthreads();

    if constexpr (sandwich) {
        const auto ar_sum = [&](const int col) {
            return ggml_cuda_ar_fadd_rn(
                ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(p_row[col])),
                ggml_cuda_cast<float>(s_peer[col]));
        };
        ggml_cuda_ar_sandwich_epilogue<block_size>(ar_sum, x_row, r_row, n_row, gamma, sw, ncols, eps, s_sum);
        return;
    }

    // Phase 3b: compute deterministic BF16-wire sum + residual ADD, write the
    // residual output r_row (needed by the next skip connection), and accumulate
    // sum-of-squares in exact rms_norm_f32<block_size, 1, false> order.
    // Safe when r_row aliases p_row or x_row exactly: each thread reads p_row[col]
    // and x_row[col] before writing r_row[col] to the same index.
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const nv_bfloat16 p_own_bf16  = ggml_cuda_cast<nv_bfloat16>(p_row[col]);
        const nv_bfloat16 p_peer_bf16 = s_peer[col];
        const float ar_sum = ggml_cuda_ar_fadd_rn(
            ggml_cuda_cast<float>(p_own_bf16),
            ggml_cuda_cast<float>(p_peer_bf16));
        const float xi = ggml_cuda_ar_fadd_rn(x_row[col], ar_sum);
        r_row[col] = xi;
        tmp += xi * xi;
    }

    // block_reduce synchronizes all warps via __syncthreads() (block_size is 256 or 1024),
    // ensuring all Phase 3b reads of p_row/x_row complete before Phase 3c writes n_row.
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    // Phase 3c: write normalized output n_row = scale * r_row * gamma.
    for (int col = tid; col < ncols; col += block_size) {
        n_row[col] = scale * r_row[col] * gamma[col];
    }
}

void ggml_cuda_ar_fuse_norm_launch(
        const float    * p_own,
        const float    * x_res,
        float          * res_dst,
        const float    * gamma,
        float          * norm_dst,
        void           * host_mine,
        const void     * host_other,
        int              ncols,
        int              nrows,
        float            eps,
        uint32_t       * dev_counter_mine,
        uint32_t       * arrival_mine,
        const uint32_t * arrival_other,
        uint64_t         timeout_ns,
        uint32_t       * err_mine,
        cudaStream_t     stream,
        const ggml_cuda_ar_sandwich_args * sw,
        bool             is_p2p) {
    GGML_ASSERT(ncols > 0 && ncols <= GGML_CUDA_AR_FUSE_NORM_MAX_COLS);
    GGML_ASSERT(nrows > 0 && nrows <= GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS);

    const int    row_wire_stride = static_cast<int>(ggml_cuda_ar_fuse_norm_row_stride(ncols));
    const size_t smem_bytes      = static_cast<size_t>(row_wire_stride) * sizeof(nv_bfloat16);

    const ggml_cuda_ar_sandwich_args sw_val = sw != nullptr ? *sw : ggml_cuda_ar_sandwich_args{};
#define GGML_CUDA_AR_FN_LAUNCH(BS, SW, P2P)                                                     \
    ggml_cuda_ar_fuse_norm_kernel<BS, SW, P2P><<<dim3(nrows), dim3(BS), smem_bytes, stream>>>( \
        p_own, x_res, res_dst, gamma, norm_dst,                                                 \
        reinterpret_cast<nv_bfloat16 *>(host_mine),                                             \
        reinterpret_cast<const nv_bfloat16 *>(host_other),                                      \
        ncols, row_wire_stride, eps,                                                            \
        dev_counter_mine, arrival_mine, arrival_other,                                          \
        timeout_ns, err_mine, sw_val)
    if (ncols < 1024) {
        if (sw != nullptr) {
            if (is_p2p) { GGML_CUDA_AR_FN_LAUNCH(256, true, true); } else { GGML_CUDA_AR_FN_LAUNCH(256, true, false); }
        } else {
            if (is_p2p) { GGML_CUDA_AR_FN_LAUNCH(256, false, true); } else { GGML_CUDA_AR_FN_LAUNCH(256, false, false); }
        }
    } else {
        if (sw != nullptr) {
            if (is_p2p) { GGML_CUDA_AR_FN_LAUNCH(1024, true, true); } else { GGML_CUDA_AR_FN_LAUNCH(1024, true, false); }
        } else {
            if (is_p2p) { GGML_CUDA_AR_FN_LAUNCH(1024, false, true); } else { GGML_CUDA_AR_FN_LAUNCH(1024, false, false); }
        }
    }
#undef GGML_CUDA_AR_FN_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

#else // defined(GGML_USE_MUSA)

void ggml_cuda_ar_fuse_norm_launch(
        const float *, const float *, float *, const float *, float *,
        void *, const void *, int, int, float,
        uint32_t *, uint32_t *, const uint32_t *, uint64_t, uint32_t *, cudaStream_t,
        const ggml_cuda_ar_sandwich_args *, bool) {
    GGML_ABORT("allreduce-fuse-norm: unsupported on MUSA");
}

#endif // !defined(GGML_USE_MUSA)
