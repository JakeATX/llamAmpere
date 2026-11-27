#pragma once

#include "common.cuh"

// INKATTN-SR (fork, D1): SM86 paired shared-KV tensor-core decode attention for 6..8 rows/stream (g*T > 16, T <= 8).
// Default OFF; GGML_CUDA_INKATTN_SR=1 enables it. Unset preserves base behavior bit-for-bit.
bool ggml_cuda_inkattn_sr_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_inkattn_sr_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
