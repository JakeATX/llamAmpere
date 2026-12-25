#pragma once

#include "common.cuh"

#include <cstdint>

// fork G15PF: AI8H dense prefill IGEMM (ai8h-igemm.cuh); GGML_CUDA_AI8H_IGEMM=0 = kill switch
bool ggml_cuda_ai8h_igemm_on();

// Y[n*M + m] = W x from the 128-span rot-quant activations at N >= 512 tokens; false = not taken (caller runs k_ai8h_coop)
bool ggml_cuda_ai8h_igemm_try(
        int device,
        const void * W,
        const int8_t * Xq,
        const float * Xs,
        float * Y,
        int M,
        int N,
        int K,
        int xs_stride,
        cudaStream_t stream);
