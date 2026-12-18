#pragma once

#include "common.cuh"
#include "allreduce-lockstep.cuh"
#include "allreduce-fuse-sandwich.cuh"

#include <cstddef>
#include <cstdint>

// Maximum hidden dimension supported by the shared-memory peer-row buffer
// in ggml_cuda_ar_fuse_norm_kernel (16384 * 2 B = 32 KiB <= 48 KiB default smem).
static constexpr int GGML_CUDA_AR_FUSE_NORM_MAX_COLS = 16384;

// Per-row wire stride in BF16 elements (padded to 8 BF16 = 16 bytes for
// coalesced 16-byte PCIe stores and cache-bypassing loads on every row).
static inline size_t ggml_cuda_ar_fuse_norm_row_stride(int ncols) {
    return (static_cast<size_t>(ncols) + 7u) & ~static_cast<size_t>(7u);
}

// Launch capture-safe fused 2-GPU BF16-wire AllReduce + Residual ADD + RMSNorm * gamma.
// Computes per row r in [0, nrows):
//   ar_sum[c]   = fl(float(bf16(p_own[r, c])) + float(bf16(p_peer[r, c])))
//   res_dst[c]  = fl(x_res[r, c] + ar_sum[c])
//   norm_dst[c] = rsqrtf(mean(res_dst[r, :]^2) + eps) * res_dst[r, c] * gamma[c]
// Uses 1 CTA per row (1 <= nrows <= GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS) and
// block_size = (ncols < 1024 ? 256 : 1024), matching rms_norm_f32's exact
// FP32 reduction tree and rsqrtf precision while guaranteeing dev0 == dev1
// bit-for-bit. Works identically over mapped pinned host RAM or direct BAR1 P2P.
//
// Aliasing preconditions (verified by caller):
//   - p_own and x_res are disjoint.
//   - res_dst is disjoint from norm_dst and gamma; may alias p_own or x_res exactly.
//   - norm_dst is disjoint from res_dst and gamma; may alias p_own or x_res exactly.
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
    const ggml_cuda_ar_sandwich_args * sw = nullptr, // non-null: sandwich-norm epilogue (allreduce-fuse-sandwich.cuh)
    bool             is_p2p = false);
