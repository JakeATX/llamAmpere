#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// Layout-matched L2 weight pre-warm during AllReduce wait (GGML_CUDA_AR_L2PF=1)
//
// Extra CTAs (blockIdx.x >= n_ar_blocks) inside the AllReduce kernel prefetch
// up to ~4.5 MiB (clamped to <= 75% of device L2) of the immediately-following
// MUL_MAT weight tensor using prefetch.global.L2::evict_last while CTAs
// 0..n_ar_blocks-1 execute the PCIe AllReduce protocol untouched.
//
// Consumer layout matching:
//   - AIT2/3/4/2P (k_ait_mmv, T=1..8): strided per-warp item ranges matching
//     ait.cu's exact warp partition (shared helpers below + dispatch query).
//   - AIT5_U (k_ai5_verify_imma) and other row/slab-major weights: contiguous
//     128 B cache lines from byte 0 (slabs scheduled in blockIdx order).
// ---------------------------------------------------------------------------

// Shared AIT tile-chain (k_ait_mmv) layout helpers used by both ait.cu and
// allreduce-l2pf.cu so consumer and prefetcher share one source of truth.
static constexpr __host__ __device__ __forceinline__ int ggml_cuda_ait_mmv_chunk_stride(int kb) {
    return 2048 * kb + 64;
}

static __host__ __device__ __forceinline__ void ggml_cuda_ait_mmv_warp_range(
        int w, int items, int total_warps, int & i0, int & i1) {
    i0 = (int) ((int64_t) w * items / total_warps);
    i1 = (int) ((int64_t) (w + 1) * items / total_warps);
}

// Query the exact total_warps (W_ = gridDim.x * nw) that ait.cu's k_ait_mmv
// dispatches for (device, M, K, T, k, code). Returns 0 when k_ait_mmv would
// not be dispatched for this shape/config. Implemented in ait.cu.
GGML_BACKEND_API int ggml_cuda_ait_mmv_dispatch_warps(int device, int M, int K, int T, int k, int code);

enum ggml_cuda_ar_l2pf_mode : uint8_t {
    GGML_CUDA_AR_L2PF_NONE             = 0,
    GGML_CUDA_AR_L2PF_CONTIG           = 1,
    GGML_CUDA_AR_L2PF_AIT_WARP_STRIDED = 2,
};

struct ggml_cuda_ar_l2pf_desc {
    const uint8_t * base;         // device weight base pointer (nullptr => no-op)
    size_t          total_bytes;  // exact tensor byte size (hard upper bound)
    size_t          budget_bytes; // L2 prefetch cap (auto <= 4.5 MiB / 75% L2; env override <= 87.5% L2)
    int32_t         items;        // k_ait_mmv: (M / 32) * (K / 512)
    int32_t         total_warps;  // k_ait_mmv: W_ = gridDim.x * nw
    int32_t         chunk_stride; // k_ait_mmv: CS = 2048 * KB + 64
    int32_t         warp_lines;   // k_ait_mmv: 128 B cache lines per warp
    uint8_t         mode;         // ggml_cuda_ar_l2pf_mode
};

static __device__ __forceinline__ void ggml_cuda_ar_l2pf_line(const void * ptr) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
#  if __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(ptr));
#  elif __CUDA_ARCH__ >= 500
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#  else
    (void) ptr;
#  endif
#else
    (void) ptr;
#endif
}

// Executed exclusively by extra CTAs (blockIdx.x >= n_ar_blocks).
// Never touches AR buffers, counters, or arrival flags; returns immediately
// after issuing bounded non-blocking L2 prefetch instructions.
static __device__ __forceinline__ void ggml_cuda_ar_l2pf_run(
        const ggml_cuda_ar_l2pf_desc & desc,
        int                            pf_bid,
        int                            n_pf_blocks) {
    if (desc.base == nullptr || desc.budget_bytes == 0 || desc.mode == GGML_CUDA_AR_L2PF_NONE || n_pf_blocks <= 0) {
        return;
    }

    const int nt   = blockDim.x;
    const int gtid = pf_bid * nt + threadIdx.x;
    const int gnt  = n_pf_blocks * nt;

    if (desc.mode == GGML_CUDA_AR_L2PF_CONTIG) {
        const size_t lim     = desc.budget_bytes < desc.total_bytes ? desc.budget_bytes : desc.total_bytes;
        const size_t n_lines = lim >> 7;
        for (size_t line = (size_t) gtid; line < n_lines; line += (size_t) gnt) {
            ggml_cuda_ar_l2pf_line(desc.base + (line << 7));
        }
    } else if (desc.mode == GGML_CUDA_AR_L2PF_AIT_WARP_STRIDED) {
        if (desc.total_warps <= 0 || desc.warp_lines <= 0 || desc.items <= 0 || desc.chunk_stride <= 0) {
            return;
        }
        const int64_t total_tasks = (int64_t) desc.total_warps * (int64_t) desc.warp_lines;
        for (int64_t task = (int64_t) gtid; task < total_tasks; task += (int64_t) gnt) {
            const int w    = (int) (task / desc.warp_lines);
            const int lidx = (int) (task - (int64_t) w * desc.warp_lines);
            int i0 = 0;
            int i1 = 0;
            ggml_cuda_ait_mmv_warp_range(w, desc.items, desc.total_warps, i0, i1);
            if (i0 >= i1) {
                continue;
            }
            const size_t start_off = (size_t) i0 * (size_t) desc.chunk_stride;
            const size_t start_128 = start_off & ~(size_t) 127u;
            const size_t end_off   = (size_t) i1 * (size_t) desc.chunk_stride;
            const size_t off       = start_128 + ((size_t) lidx << 7);
            if (off < end_off && off < desc.total_bytes) {
                ggml_cuda_ar_l2pf_line(desc.base + off);
            }
        }
    }
}

// Compute the safe per-device L2 prefetch byte budget (auto: min(4.5 MiB, 75% L2);
// optional GGML_CUDA_AR_L2PF_KB override clamped safely to <= 87.5% L2).
GGML_BACKEND_API size_t ggml_cuda_ar_l2pf_budget_bytes(int device);

// Compute number of extra prefetch CTAs that stay co-resident with n_ar_blocks
// in Wave 0 (n_ar_blocks + extra <= nsm, capped at 64).
GGML_BACKEND_API int ggml_cuda_ar_l2pf_extra_blocks(int device, int n_ar_blocks);

// Plan a layout-matched L2 prefetch descriptor for `next_mm` on `device`.
// Returns true iff a valid, bounds-checked device-resident weight plan is built.
GGML_BACKEND_API bool ggml_cuda_ar_l2pf_plan(
    int                      device,
    ggml_backend_t           backend,
    const ggml_tensor      * next_mm,
    size_t                   budget_cap_bytes,
    ggml_cuda_ar_l2pf_desc * out);

// Human-readable mode name for logging/diagnostics.
GGML_BACKEND_API const char * ggml_cuda_ar_l2pf_mode_name(uint8_t mode);
