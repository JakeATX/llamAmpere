#pragma once
// Plain K-quant weights (Q4_K, Q5_K, Q6_K) times 2 to 8 F32 rows on the int8 tensor cores of Ampere (amp-mt-kernel.cuh): several users at
// once, draft checks. One MUL_MAT, or the fused forms with bias and GLU gate. false: not taken, nothing launched.
// GGML_CUDA_AMP_MT=0 or LLAMA_DEFAULTS=legacy: the generic kernels; a number > 1: the fewest rows that take this path.
#include "common.cuh"

bool ggml_cuda_amp_mt_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);
// whether the plain product w * x takes this path
bool ggml_cuda_amp_mt_can(int device, const ggml_tensor * w, const ggml_tensor * x);
