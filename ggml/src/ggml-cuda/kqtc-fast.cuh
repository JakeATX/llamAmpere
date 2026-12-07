#pragma once
#include "common.cuh"

// [KQTC-FAST] Ampere warp-cooperative cp.async.cg.L2::evict_first double-buffered Q5_K Tensor Core kernels
// for T = 2..8 (single projection + fused Gate+Up+SwiGLU).
bool ggml_cuda_kqtc_q5k_fast_enabled();

bool ggml_cuda_kqtc_q5k_fast_try(
        ggml_backend_cuda_context & ctx,
        const char                * vx,
        const block_q8_1          * vy,
        float                     * dst,
        int                         nsb,
        int                         nrows,
        int                         ncols_dst,
        size_t                      stride_row_x,
        int                         stride_col_y,
        int                         stride_col_dst,
        cudaStream_t                stream);

bool ggml_cuda_kqtc_q5k_glu_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * gate_w,
        const ggml_tensor         * up_w,
        const ggml_tensor         * src1,
        ggml_tensor               * dst);

bool ggml_cuda_kqtc_q40_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst);
