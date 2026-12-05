#pragma once

#include "common.cuh"

// [Q4-GDNG-BF16] Fused BF16 GDN gate controls (GGML_CUDA_Q4_GDNG_BF16=0|1|2, default off).
// Collapses MUL_MAT(ssm_beta_alpha_cat, y) [BF16] -> ADD(dt) -> SOFTPLUS -> MUL(a) + SIGMOID
// into one launch per GDN layer (eliminates 4 tiny elementwise launches/layer = 120 launches/round).
int ggml_cuda_q4_gdng_bf16_mode();

bool ggml_cuda_q4_gdn_gates_bf16_supported(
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

void ggml_cuda_q4_gdn_gates_bf16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_alpha,
        int64_t             row_off_alpha,
        const ggml_tensor * w_beta,
        int64_t             row_off_beta,
        int64_t             nrows,
        const ggml_tensor * y,
        const ggml_tensor * dt,
        const ggml_tensor * a,
        ggml_tensor       * gate,
        ggml_tensor       * beta);
