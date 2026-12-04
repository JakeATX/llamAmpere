#pragma once

#include "common.cuh"

// [Q4P-GDNG] Opt-in Q8_0 gated-delta-net gates in one launch (GGML_CUDA_Q4P_GDNG=1|check, default off):
//   gate = softplus(W_alpha y + dt) * a
//   beta = sigmoid(W_beta y)
// Supports both merged ssm_beta_alpha_cat ([K, 2*H] Q8_0) and separate ssm_alpha / ssm_beta ([K, H] Q8_0)
// for T = 1..8 tokens. Matches the exact unfused CUDA GEMV path (k_q8a16 when GGML_CUDA_Q8A16 takes the
// weight, or mul_mat_vec_q with q8_cache / exact quantize_q8_1 fallback otherwise) and epilogue rounding
// (0 ULP vs unfused).

int ggml_cuda_q4p_gdng_mode();
int64_t ggml_cuda_q4p_gdng_count();

bool ggml_cuda_q4p_gdn_gates_q8_can_fuse(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               w_alpha,
        const ggml_tensor *               w_beta,
        const ggml_tensor *               y);

bool ggml_cuda_q4p_gdn_gates_q8_supported(
        int                 device,
        const ggml_tensor * w_alpha,
        int64_t             row_off_alpha,
        const ggml_tensor * w_beta,
        int64_t             row_off_beta,
        int64_t             nrows,
        const ggml_tensor * y,
        const ggml_tensor * dt,
        const ggml_tensor * a,
        const ggml_tensor * gate,
        const ggml_tensor * beta,
        bool                any_width = false);

void ggml_cuda_q4p_gdn_gates_q8(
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

void ggml_cuda_q4p_gdn_gates_bits_check(
        const float * actual,
        const float * reference,
        int64_t       n,
        cudaStream_t  stream);
