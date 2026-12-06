#pragma once

#include "common.cuh"

#include <cstdint>

// Opt-in decode-once BN=256 (or BN=128 for small M) IMMA prefill GEMM extension
// for dense AIT4_U2_512, AIT5_U, and AIT4_U2 projections (N >= 512 on Ampere SM 8.0/8.6).
// Controlled by GGML_CUDA_AI4_PREFILL_V2_EXT=1 (default 0 = OFF).
bool ggml_cuda_ai4_prefill_v2_ext_on();
uint64_t ggml_cuda_ai4_prefill_v2_ext_fires();

// Returns true if handled (launches decode + predecoded IMMA across balanced M-strips),
// false to fall through to the existing dense path untouched.
bool ggml_cuda_ai4_prefill_v2_ext_try(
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
