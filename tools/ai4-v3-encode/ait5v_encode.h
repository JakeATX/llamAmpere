#pragma once

#include "ai4_v3_encode.h"
#include "ggml-ait5v.h"

#include <cstddef>
#include <cstdint>

// CPU + Ampere CUDA encoder for GGML_TYPE_AIT5V_U2_512 (type 132, 5.03125 bpw, 16x512 slabs).
// Supports both pure L2 and full/diag Hessian Block-LDLQ (ai4_v3_hess_plan) with exact FP16 row-scale refit.

void ait5v_apply_ldlq_feedback_cpu(
        const ai4_v3_hess_plan * plan,
        int64_t bi, int64_t M, int64_t K,
        const float * E_all,
        float * Y_blk);

bool ait5v_cpu_encode_tensor_ex(
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes,
        int keep = 1024, int starts = 1);

#ifdef GGML_USE_CUDA
int ait5v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr,
        int keep = 1024, int starts = 1);
#endif
