#pragma once

#include "common.cuh"

// Standalone NVIDIA Ampere (SM >= 8.0) kernels for GGML_TYPE_AIT4V_U2_512 (type 133, 4.03125 bpw).
// Dispatched from ait5v.cu when src0->type == GGML_TYPE_AIT4V_U2_512 so AIT5V_U2_512 keeps its
// Pass 3 specialized SMEM/GLU/IGEMM kernels untouched.

void ggml_cuda_op_mul_mat_ait4v(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_mul_mat_id_ait4v(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);
