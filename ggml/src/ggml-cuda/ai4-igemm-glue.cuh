#pragma once

#include "common.cuh"

#include <cstdint>

// fork G15PF: AI+ trellis prefill IGEMM (ai4-igemm.cuh); GGML_CUDA_AI4_IGEMM=0 = kill switch
bool ggml_cuda_ai4_igemm_on();

// default-on gate shared by the AI4 / AI65 IGEMMs (they borrow up to GGML_CUDA_AI4_IGEMM_STRIP_MB of pool scratch):
// env unset = on only on cards with >= 20 GiB (small-card fit lines are tight), env >= 1 = forced on, 0 = off
bool ggml_cuda_igemm_vram_ok(int device);
uint64_t ggml_cuda_ai4_igemm_fires();

// Y[n*M + m] = W x for an AIT4_U2_512 dense weight at N >= 512 tokens; false = not taken (caller runs its default)
bool ggml_cuda_ai4_igemm_try(
        ggml_backend_cuda_context & ctx,
        ggml_type w_type,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        float * Y,
        int M,
        int N,
        int K,
        int xsh,
        cudaStream_t stream);
