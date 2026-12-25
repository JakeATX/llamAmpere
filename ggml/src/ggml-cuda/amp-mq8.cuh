#pragma once
// Plain Q8_0 weights times 2 to 8 F32 rows on the tensor cores of Ampere, F16 products with F32 sums (amp-mq8-kernel.cuh): several users at
// once. One MUL_MAT with 3 rows and more, or gate + up + GLU with 2 and more. false: not taken, nothing launched.
// GGML_CUDA_AMP_MQ8=0 or LLAMA_DEFAULTS=legacy: the kernels that read the activation as F32 (q8a16.cu); a number > 1: the fewest rows.
#include "common.cuh"

bool ggml_cuda_amp_mq8_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_cuda_mm_fusion_args_host * fusion);
// whether the product w * x takes this path; glu: as gate or up of a GLU
bool ggml_cuda_amp_mq8_can(int device, const ggml_tensor * w, const ggml_tensor * x, bool glu);

// layout GGML_CUDA_AMP_FMT_F16 of n consecutive rows
void ggml_cuda_amp_mq8_quantize(const float * x, char * act, size_t stride, int64_t K, int64_t n, cudaStream_t stream);
