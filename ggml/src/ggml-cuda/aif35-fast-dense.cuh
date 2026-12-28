#pragma once

#include "common.cuh"

#include <stdint.h>

// Fast dense N=1 and N<=8 IMMA kernels for AIF35_V3 (SPAN=256) and AIF35_V3_128 (SPAN=128).
// Uses algebraic nibble-sum reduction (ab - 15 * ((ab >> 4) & 0x0F0F0F0F)) and 0x0101 lane
// folding to cut PRMT pressure by 25% and keep register count <= 64 (full 32 warps/SM on sm_86).
// Kill switch: GGML_CUDA_AIF35_FAST_DENSE=0 (default ON = 1).

bool ggml_cuda_aif35_fast_dense_enabled();

bool ggml_cuda_aif35_fast_dense_t1_try(
        int span,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, bool allow_splitk, bool use_splitk, cudaStream_t stream);

bool ggml_cuda_aif35_fast_dense_t8_try(
        int span,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, int N, bool use_splitk, cudaStream_t stream);
