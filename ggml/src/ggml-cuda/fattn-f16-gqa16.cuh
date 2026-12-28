#pragma once

#include "common.cuh"

// Single-pass Ampere (sm_86+) F16 KV FlashAttention for D=128, GQA=16, n_q in 5..32.
// Reads K and V once per KV head across all 16 Q heads and up to 32 query rows
// (2x-8x less GDDR6X KV traffic than generic (8,8) tiles).
// Kill switch: GGML_CUDA_FA_F16_GQA16=0 (or LLAMA_DEFAULTS=legacy).
bool ggml_cuda_fattn_f16_gqa16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool preserve_cand);
