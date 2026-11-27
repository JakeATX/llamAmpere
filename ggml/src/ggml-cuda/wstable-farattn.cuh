#pragma once
// Width-stable verify (GGML_CUDA_WSTABLE bit 16): slices 9..64-row SJ-KVaRN 4/4 far-attention
// nodes into balanced <= 8-row decode launches of the width-5 path.

#include "common.cuh"

bool ggml_cuda_wstable_farattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
