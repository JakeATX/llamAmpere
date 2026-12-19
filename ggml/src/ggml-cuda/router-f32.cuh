#pragma once

#include "common.cuh"
#include "topk-moe.cuh"

#include <cstdlib>

// [ROUTERT_V2] (GGML_CUDA_ROUTERT_V2=1, default off; needs the INKROUTER fusion switch, default on): the decode MoE router
// with F32 gate weights (NemoChonk Nano: 512 experts, K 3072, sigmoid + score-space bias + norm + scale, top-10) at 1..8
// rows, in one launch: MUL_MAT(F32 ffn_gate_inp, x) + the sigmoid topk-moe chain. Block `e` repeats mul_mat_vec_f<float,
// float, n_rows, 256>'s block `e` (same per-thread accumulation order, warp and block reductions), so the logits are the
// bits the unfused MMVF writes; the last block to finish runs topk_moe_cuda's row code (one warp per row), so ids and
// weights are the bits the unfused topk_moe_cuda writes. Taken only where the node's own route is MMVF.
static inline bool ggml_cuda_router_f32_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ROUTERT_V2");
        return e && atoi(e) != 0;
    }();
    return on;
}

// w = F32 [ncols, n_expert] (contiguous), y = F32 [ncols, n_rows]; n_expert 256 / 512, n_rows 1..8, and
// mul_mat_vec_f must pick its 256-thread block for ncols (else its per-thread order differs from this kernel's).
bool ggml_cuda_router_f32_supported(const ggml_tensor * w, const ggml_tensor * y, int n_expert_used, int n_rows, int cc,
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
