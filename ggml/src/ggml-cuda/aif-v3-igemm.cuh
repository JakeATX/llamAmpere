#pragma once

#include "common.cuh"
#include <cstdint>

// Predecoded-fragment 128x128 8-warp 3-stage cp.async IGEMM prefill for AIF25_V3 and AIF35_V3
// (SPAN=256 and SPAN=128) on Ampere SM 8.0 / 8.6. Bit-exact to k_aif25v3_prefill_imma /
// k_aif35v3_prefill_imma (identical int32 per-chunk sums and float epilogue order).
// Default ON on >= 20 GiB cards; GGML_CUDA_AIF_V3_IGEMM=0 disables, =1 forces on smaller cards.
bool ggml_cuda_aif_v3_igemm_try(
        ggml_backend_cuda_context & ctx,
        bool is_35,
        int span,
        const uint8_t * W,
        const int8_t * X_q8,
        const float2 * X_ds,
        float * Y,
        int M,
        int N,
        int K,
        cudaStream_t stream);
