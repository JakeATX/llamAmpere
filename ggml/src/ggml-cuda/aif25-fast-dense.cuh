#pragma once

#include "common.cuh"

#include <cstdint>

// Fast Stream-K dense small-N (N in [1..8]) dispatch for GGML_TYPE_AIF25_V3 (SPAN=256)
// and GGML_TYPE_AIF25_V3_128 (SPAN=128) on NVIDIA Ampere (SM >= 8.0).
// Eliminates SM tail-wave imbalance when M/16 under-fills or unevenly fills the GPU SMs.
// Kill switch: GGML_CUDA_AIF25_FAST_DENSE=0 (default ON = 1).
bool ggml_cuda_aif25_fast_dense_try(
        ggml_backend_cuda_context & ctx,
        int span,
        const uint8_t * W,
        const int8_t  * X_q8,
        const float2  * X_ds,
        float         * Y,
        int M, int K, int N,
        cudaStream_t stream);
