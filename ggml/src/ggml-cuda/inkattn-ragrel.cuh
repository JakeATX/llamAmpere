#pragma once

#include "common.cuh"

bool ggml_cuda_inkattn_ragrel_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_inkattn_ragrel_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
