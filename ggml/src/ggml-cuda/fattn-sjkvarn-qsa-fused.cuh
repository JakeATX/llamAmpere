#pragma once

#include "common.cuh"

// [Q4_SJQSA_FUSED] Opt-in fused sparse QSA SJ-KVaRN 4/4 Split-K decode/verify Flash Attention
// (T = 1..8, D = 256). Decodes fragment-order 4-bit SJ-KVaRN records inline into a single
// aliased swizzled SMEM tile using coalesced 4-token pool loads and LOP3 nibble extraction,
// eliminating the global F16 gather write/read round-trip and dense 100K fallback.
// Switch: GGML_CUDA_Q4_SJQSA_FUSED=1 (default OFF).

bool ggml_cuda_q4_sjqsa_fused_enabled();

bool ggml_cuda_q4_sjqsa_fused_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_q4_sjqsa_fused_alloc_size(int device, const ggml_tensor * dst);

bool ggml_cuda_q4_sjqsa_fused_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
