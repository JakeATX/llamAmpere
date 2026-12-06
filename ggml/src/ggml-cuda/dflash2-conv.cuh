#pragma once

#include "common.cuh"

bool ggml_cuda_dflash2_conv_supported(const ggml_tensor * op);
void ggml_cuda_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
