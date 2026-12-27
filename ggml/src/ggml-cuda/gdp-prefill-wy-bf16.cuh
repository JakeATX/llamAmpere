#pragma once

#include "common.cuh"

// Split-BF16 Tensor Core variant of the chunked WY prefill for GGML_OP_GDP_NET (D=128, R=3, sm_80+).
// Every FP32 operand x is carried as hi = bf16(x) plus lo = bf16(x - hi), and each product runs as
// lo*hi + hi*lo + hi*hi (mode 1) or additionally lo*lo (mode 2) on m16n8k16 with FP32 accumulation.
// Returns false when the shape, alignment or arch is not covered, so the caller can fall back.
bool ggml_cuda_gdp_prefill_wy_bf16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode);
