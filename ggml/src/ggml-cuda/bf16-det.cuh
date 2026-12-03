#pragma once

#include "common.cuh"

// [UBKLD2] batch-invariant small-M BF16 / Q8_0 x F32 matmul (see bf16-det.cu). Opt-in GGML_CUDA_BF16_DET=1.
bool ggml_cuda_bf16_det_enabled();
bool ggml_cuda_bf16_det_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst);
