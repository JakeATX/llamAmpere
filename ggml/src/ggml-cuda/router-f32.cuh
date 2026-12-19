#pragma once

#include "common.cuh"
#include "topk-moe.cuh"

#include <cstdlib>

// GGML_CUDA_ROUTERT_V2=1 combines the F32 MMVF and sigmoid top-k launches for 1..8 rows.
// The last expert block runs one warp per token with the same logits and row code as the separate kernels.
static inline bool ggml_cuda_router_f32_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ROUTERT_V2");
        return e && atoi(e) != 0;
    }();
    return on;
}

// w = F32 [ncols, n_expert] (contiguous), y = F32 [ncols, n_rows]; n_expert 256 / 512, n_rows 1..8, and
// mul_mat_vec_f must pick its 256-thread block for ncols (else its per-thread order differs from this kernel's).
bool ggml_cuda_router_f32_supported(const ggml_tensor * w, const ggml_tensor * y, int64_t n_expert_used, int64_t n_rows,
                                    int warp_size);

// as ggml_cuda_op_router_t (fuse-routert.cuh); returns false (launches nothing) without a counter on the main stream
bool ggml_cuda_op_router_f32(ggml_backend_cuda_context &     ctx,
                             const ggml_tensor *             w,
                             const ggml_tensor *             y,
                             ggml_tensor *                   logits,
                             ggml_tensor *                   weights,
                             ggml_tensor *                   ids,
                             const ggml_tensor *             clamp,
                             const ggml_tensor *             scale,
                             const ggml_tensor *             bias,
                             const ggml_cuda_topk_moe_args & args);
