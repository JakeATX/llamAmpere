#pragma once

#include "common.cuh"

// [SMALLGEMV] Constant-trip-count K=2048 small GEMVs for T <= 4 (GGML_CUDA_SMALLGEMV=1, default off).
// Bit-identical (0 ULP) replacements for:
//   - mul_mat_vec_f (T = 1..4, BF16 / F32 weights, K = 2048, nrows <= 512)
//   - frows_kernel  (T = 2..4, BF16 F32-order / F32 weights, K = 2048, nrows <= 512, NT = 128)
//   - shexp_gate_kernel (T = 1..4, F32 gate row K = 2048, fused sigmoid + mul + add)

bool ggml_cuda_small_gemv_try_frows(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_small_gemv_try_mmvf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_small_gemv_try_shexp_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * y,
        const ggml_tensor * x, const ggml_tensor * other, ggml_tensor * dst);

int64_t ggml_cuda_small_gemv_count();
int64_t ggml_cuda_small_gemv_router_count();
int64_t ggml_cuda_small_gemv_shexp_count();
