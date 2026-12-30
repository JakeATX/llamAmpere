#pragma once

#include "common.cuh"
#include "ai4-kern.cuh"

// Fast dense decode/verify kernels for GGML_TYPE_AIT3_U2_512 (3.03125 bpw) on NVIDIA Ampere+.
//   - N == 1: 4-warp collaborative block-shared-scale ring with pure __dp4a decoding.
//   - N = 2..8: 4-warp collaborative block-shared-scale ring with m16n8k32 IMMA and wider register budget.
// GGML_CUDA_AIT3_FAST_DENSE=1 turns it on (off by default).

bool ggml_cuda_ait3_fast_dense_enabled();

bool ggml_cuda_ait3_fast_dense_try(
        ggml_backend_cuda_context & ctx,
        ggml_type t,
        const uint8_t * W,
        const int8_t  * xq,
        const float   * xs,
        float         * y_out,
        int M, int N, int K,
        int xsh);
