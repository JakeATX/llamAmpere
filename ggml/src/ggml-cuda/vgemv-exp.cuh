#pragma once

#include "common.cuh"

#include <cstdint>

// Opt-in grouped Ampere (sm_86+) routed-expert GEMV for IQ4_XS and Q4_K (GGML_CUDA_VGEMV_EXP=1).
// Consumes the pre-quantized q8_1 activation image produced by ggml_cuda_mul_mat_vec_q (swizzled for IQ4_XS,
// plain for Q4_K), deduplicates experts across routes in a single launch with zero shared memory and zero
// block barriers, and decodes each unique expert's weights once for all routes that select it.
bool ggml_cuda_vgemv_exp_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const void * src1_q8_1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        int64_t stride_channel_y,
        int64_t stride_col_y,
        int64_t stride_channel_dst,
        int64_t stride_col_dst,
        int64_t ids_stride);

// Launch counter for test-backend-ops engage checks ("vgemv_exp" in ggml_backend_cuda_fusion_count).
int64_t ggml_cuda_vgemv_exp_count();
