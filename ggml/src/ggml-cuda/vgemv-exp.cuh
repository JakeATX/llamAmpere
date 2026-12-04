#pragma once

#include "common.cuh"

#include <cstdint>

// Opt-in grouped Ampere (sm_86+) verify-window routed-expert GEMV for IQ4_XS and Q4_K (GGML_CUDA_VGEMV_EXP=1).
// Returns true if the kernel handled the MUL_MAT_ID op (fused gate+up+GLU or standalone), false to fall back.
bool ggml_cuda_vgemv_exp_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion);

// Launch counter for test-backend-ops engage checks ("vgemv_exp" in ggml_backend_cuda_fusion_count).
int64_t ggml_cuda_vgemv_exp_count();
