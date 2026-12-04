#pragma once

#include "common.cuh"

bool ggml_cuda_qwen4_attn_gate_mul_supported(const ggml_tensor * op);
void ggml_cuda_qwen4_attn_gate_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
