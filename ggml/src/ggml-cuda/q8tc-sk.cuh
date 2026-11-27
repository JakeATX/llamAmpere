#pragma once
// Split-K dense Q8_0 f16 tensor-core matmul for few-row, long-K shapes at T = 4..8 (GGML_CUDA_Q8TC_SK=1, default off).
#include "common.cuh"
#include "q8a16-kern.cuh"

bool ggml_cuda_q8tc_sk_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, const ggml_tensor * w, bool group);
