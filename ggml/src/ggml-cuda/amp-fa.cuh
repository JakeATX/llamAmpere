#pragma once
// Prompt attention on Ampere tensor cores for F16 K and V (head sizes 64, 128, 256): one head and 128 queries per block, two warp groups that
// take turns on the tensor cores, F32 sums of P V. Same products as the generic kernel (F16 q, k, v and p), but p keeps its small values and the
// sums are F32, so the result is closer to the exact one. GGML_CUDA_AMP_FA=0 or LLAMA_DEFAULTS=legacy: the generic kernel.
#include "common.cuh"

bool ggml_cuda_amp_fa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
