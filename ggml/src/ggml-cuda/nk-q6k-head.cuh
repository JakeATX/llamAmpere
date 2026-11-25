#pragma once

#include "common.cuh"

// GGML_CUDA_NK_Q6K_HEAD=1: opt-in Ampere 0-SMEM streaming DP4A kernel for Q6_K
// verify heads (e.g. 248320x5120 at T=4..8). Default OFF.
// GGML_CUDA_NK_Q6K_HEAD_MIN_ROWS: minimum weight rows (default 16385).
// GGML_CUDA_NK_Q6K_HEAD_MINT: minimum batch width T (default 4).
// GGML_CUDA_NK_Q6K_HEAD_L2: L2::evict_first cache hint (default 1).
bool    ggml_cuda_nk_q6k_head_enabled();
bool    ggml_cuda_nk_q6k_head_takes_rows(int64_t nrows);
int64_t ggml_cuda_nk_q6k_head_count();
void    ggml_cuda_nk_q6k_head_set_suppress(bool suppress);

bool ggml_cuda_nk_q6k_head_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor       * dst,
    bool                force_enable = false,
    bool                respect_mint = true);
