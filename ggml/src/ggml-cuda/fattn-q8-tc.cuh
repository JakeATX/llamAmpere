#pragma once

#include "common.cuh"

// Fast SM 8.6 Tensor Core Q8_0 / Q4_0 KV decode attention (D=128, g*T <= 32).
// Shares every quantized KV read across all GQA heads x T verify/draft tokens (e.g. DSpark L1: 24 queries).
// Env: GGML_CUDA_FATTN_Q8_TC=0 (off), 1 (on).
bool ggml_cuda_fattn_q8_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
