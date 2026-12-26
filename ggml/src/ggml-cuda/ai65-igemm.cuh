#pragma once

#include "common.cuh"

#include <cstdint>

// fork G15PF: AI6.5NL dense prefill on the predecoded-fragment IGEMM (ai4-igemm.cuh); GGML_CUDA_AI65_IGEMM=0 = kill switch
bool ggml_cuda_ai65_igemm_on();
uint64_t ggml_cuda_ai65_igemm_fires();

// Y[n*M + m] = W x for a dense AI6.5NL weight from pre-quantized s8 activations (per-128 scales) at N >= 512 tokens;
// false = not taken (caller runs its default GEMM)
bool ggml_cuda_ai65_igemm_try(
        ggml_cuda_pool & pool,
        int device,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        float * Y,
        int64_t M,
        int N,
        int64_t K,
        cudaStream_t stream);
