#pragma once

#include "common.cuh"

bool ggml_cuda_qwen4_mtp_comb_supported(const ggml_tensor * op);
void ggml_cuda_qwen4_mtp_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
