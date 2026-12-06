#pragma once
#include "common.cuh"

// [W-WSTABLE-AI] GGML_CUDA_WSTABLE bit 64 "dense-ai" (default off): an AI+ dense MUL_MAT (unit AITk_U or trellis
// AIT2/3/4/2P weights) of 9..64 tokens runs as balanced <= 8-column slices through ggml_cuda_mul_mat_ai4 /
// ggml_cuda_mul_mat_ait. Returns false (nothing launched) when the bit is off or
// the product does not qualify; the caller then runs its normal route.
bool ggml_cuda_wstable_ai_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                  ggml_tensor * dst);
