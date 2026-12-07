#pragma once

#include "common.cuh"

// CUDA kernels for packed 32-bit grammar bitmask and multi-row exact sparse penalties
// (dispatched from top-k-mask.cu when dst->op_params[0] != 0).
void ggml_cuda_op_sampler_tool(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
