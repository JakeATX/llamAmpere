#pragma once
// Width-stable verify bit 1 (GGML_CUDA_WSTABLE & 1): dense Q8_0 matvec (rows <= 16384, T = 9..64).

#include "common.cuh"

bool ggml_cuda_wstable_q8_try(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
