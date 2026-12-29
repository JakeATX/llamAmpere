#pragma once

#include "ai4_v3_encode.h"
#include "ggml-aitvl.h"

#include <cstddef>
#include <cstdint>

// CPU + Ampere CUDA encoders for the 4 next-gen Vernier low-bit formats:
//   GGML_TYPE_AIT2V  (134), GGML_TYPE_AIT25V (135), GGML_TYPE_AIT3V (136), GGML_TYPE_AIT35V (137).
// All 4 formats consume:
//   - col_plan (S_ch diagonal curvature weights in rotated H256 order)
//   - row_plan (U_O two-sided row-block LDLQ feedback)
//   - opts.row_w (per-row weighting)
//   - pis (column pre-scaling W / pis)

bool aitvl_extract_col_weights(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        std::vector<float> & col_w_out);

// Reconstruct exact per-block SPD Hessians H_b [n_blk, B, B] in rotated H256 order
// from plan->S_ch plus plan->U_rot (when !is_diag_only) or plan->G01_diag (when is_diag_only && rb==256).
// Returns false if plan lacks Hessian curvature matrices.
bool aitvl_build_h_blocks(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        int B,
        std::vector<float> & h_blocks_out);

bool aitvl_cpu_encode_tensor_ex(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes);

bool aitvl_cpu_encode_twosided(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes);

#ifdef GGML_USE_CUDA
int aitvl_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

int aitvl_cuda_encode_twosided(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);
#endif
