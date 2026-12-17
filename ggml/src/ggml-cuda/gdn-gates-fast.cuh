#pragma once

#include "common.cuh"

// Coalesced multi-warp Ampere (SM >= 8.0) Q8_0 GDN gate projection + epilogue (T = 1..32):
//   gate = softplus(W_alpha y + dt) * a
//   beta = sigmoid(W_beta y)
//
// Switch: GGML_CUDA_GDNG_FAST=0|1|2|3|4|5 (default 0 = off: the legacy gate kernel; 1 = auto-tuned on SM >= 8.0).
//   1 = auto-tuned fast path (T = 1..32)
//   2 = 8-warp, TB=8, 1 row/CTA
//   3 = 8-warp, TB=4, paired alpha+beta (2 rows/CTA sharing y_f32 loads)
//   4 = 4-warp, TB=8, 1 row/CTA
//   5 = 4-warp, TB=4, 1 row/CTA

int  ggml_cuda_gdng_fast_mode();
bool ggml_cuda_gdng_fast_enabled();
bool ggml_cuda_gdng_fast_wide_enabled();
int64_t ggml_cuda_gdng_fast_count();

bool ggml_cuda_gdng_fast_can_use(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               w_alpha,
        const ggml_tensor *               w_beta,
        const ggml_tensor *               y);

bool ggml_cuda_gdng_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         w_alpha,
        int64_t                     row_off_alpha,
        const ggml_tensor *         w_beta,
        int64_t                     row_off_beta,
        int64_t                     nrows,
        const ggml_tensor *         y,
        const ggml_tensor *         dt,
        const ggml_tensor *         a,
        float *                     gate_dst,
        float *                     beta_dst);
