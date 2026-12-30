#pragma once
// Reply path of mixture-of-experts models on Ampere: the products of 1 to 8 tokens with their selected experts (MUL_MAT_ID) with the wide-load
// kernels of amp-mv.cuh, and the down projection together with the weighted sum over the experts in one launch.
// Dispatch is by weight type, shape and card, like amp-mv. GGML_CUDA_AMP_ME=0: the generic kernels, GGML_CUDA_AMP_ME_SUM=0: the sum on its own.
#include "common.cuh"

#define GGML_CUDA_AMP_ME_TOKENS 8
// without a gate shorter rows stay with the generic kernel
#define GGML_CUDA_AMP_ME_MIN_COLS 2048

// one MUL_MAT_ID, optionally with its GLU gate (fused); false: not taken, nothing launched
bool ggml_cuda_amp_me_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                          ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

// whether the products of weight w take this path. max_tokens: more than GGML_CUDA_AMP_ME_TOKENS only for amp-mew.cu
bool ggml_cuda_amp_me_can(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
                          int64_t max_tokens = GGML_CUDA_AMP_ME_TOKENS);

// dst[rows, tokens] = residual (or 0) + sum over the selected experts e of weights[e, token] * (src0[id] h + bias[:, id]), h = src1[:, e, token],
// bias [rows, experts] or nullptr
bool ggml_cuda_amp_me_sum_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                              const ggml_tensor * bias, const ggml_tensor * weights, const ggml_tensor * residual, ggml_tensor * dst,
                              int64_t max_tokens = GGML_CUDA_AMP_ME_TOKENS);
