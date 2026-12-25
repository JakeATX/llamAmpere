#pragma once

#include "common.cuh"

// Direct SM 8.0+ Tensor Core Q8_0 / Q4_0 KV verify FlashAttention (D=128, T <= 32, arbitrary GQA).
// Reads raw quantized K/V once per CTA across up to 128 query rows (e.g. GQA=16 x T=8) via cp.async +
// bank-swizzled SMEM dequant + m16n8k16 F16 MMA, avoiding full-cache F16 conversion every round.
// Default ON on sm_80+; kill switch: GGML_CUDA_FATTN_Q8_VERIFY=0.
bool ggml_cuda_fattn_q8_verify_would_run(int device, const ggml_tensor * dst);
bool ggml_cuda_fattn_q8_verify_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
