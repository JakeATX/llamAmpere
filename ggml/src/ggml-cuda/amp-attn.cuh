#pragma once
// Decode attention for one query token on Ampere tensor cores: F16 K/V, head size 64 or 128, 2 to 8 query heads per KV head (with one
// the generic vector kernel sums in FP32 and stays).
// K and V go from memory straight into the fragments of m16n8k16 products with 16-byte loads, the partial results of the blocks are
// merged inside the same launch. GGML_CUDA_AMP_ATTN=0 or LLAMA_DEFAULTS=legacy: the generic kernel and its fixup launch.
#include "common.cuh"

bool ggml_cuda_amp_attn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_amp_attn_free(const ggml_backend_cuda_context * ctx);
