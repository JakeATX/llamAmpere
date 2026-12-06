#pragma once

#include "common.cuh"

bool ggml_cuda_qsa_pool_update_supported(const ggml_tensor * op);
void ggml_cuda_qsa_pool_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
