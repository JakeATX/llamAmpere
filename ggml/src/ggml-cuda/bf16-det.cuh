#pragma once

#include "common.cuh"

// [UBKLD2] batch-invariant small-M BF16 / Q8_0 x F32 matmul (see bf16-det.cu). Default off; GGML_CUDA_BF16_DET=1 / 3 / on =
// the GDN alpha / beta projections (tensor cores on Ampere+, the gated scope); =9 / =8 = ungated expert scopes (every small-M
// BF16 / Q8_0 weight, tensor-core or F32 CUDA-core kernel).
bool ggml_cuda_bf16_det_enabled();
// true if this weight (src0 of a MUL_MAT) is routed to the batch-invariant kernel when the shape and token count allow it
bool ggml_cuda_bf16_det_takes(const ggml_tensor * w);
bool ggml_cuda_bf16_det_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst);
