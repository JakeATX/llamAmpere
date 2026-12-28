#pragma once

#include "common.cuh"
#include "topk-moe.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <cstdlib>

// The F32 router product and the top-k launch (softmax or sigmoid) in one launch for 1..8 rows, 1..4 with 64 or 128 experts.
// On by default, GGML_CUDA_ROUTERT_V2=0 or LLAMA_DEFAULTS=legacy: two launches.
// The last expert block runs one warp per token with the same logits and row code as the separate kernels.
static inline bool ggml_cuda_router_f32_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ROUTERT_V2");
        return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on;
}

// GGML_CUDA_ROUTER_EXACT=1: also where the product alone would go to the tile kernel, which reads F32 values with 11 bits (TF32), i.e. 256 and
// 512 experts from 4 rows on. The logits are then those of mul_mat_vec_f. A router graph on an RTX 3090 (300 W, top-k and norm included), tiles against
// this: 256 experts x 4 rows 21.8 and 14.7 us, x 8 27.1 and 22.7, 512 x 4 31.6 and 27.2, x 7 35.5 and 33.5, x 8 35.7 and 43.1. The launch has a block per expert and takes more turns on a card with fewer SMs, so the limit falls with
// their number (82 on that card, not measured on a smaller one). Off until measured on models.
static inline bool ggml_cuda_router_f32_exact(const int64_t n_expert, const int64_t n_rows, const int nsm) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ROUTER_EXACT");
        return e && atoi(e) != 0;
    }();
    return on && n_expert*n_rows < std::min<int64_t>(8*512, (int64_t) 50*nsm);
}

// w = F32 [ncols, n_expert] (contiguous), y = F32 [ncols, n_rows]; n_expert 64 / 128 / 256 / 512, and
// mul_mat_vec_f must pick its 256-thread block for ncols (else its per-thread order differs from this kernel's).
bool ggml_cuda_router_f32_supported(const ggml_tensor * w, const ggml_tensor * y, int64_t n_expert_used, int64_t n_rows,
                                    int warp_size);

// y is not computed yet (amp-router.cuh): the next ggml_cuda_op_router_f32 on this thread computes it with the router
struct ggml_cuda_amp_router_norm;
void ggml_cuda_router_f32_set_norm(const ggml_cuda_amp_router_norm * norm);
bool ggml_cuda_router_f32_norm_done(); // it did; clears the state either way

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
