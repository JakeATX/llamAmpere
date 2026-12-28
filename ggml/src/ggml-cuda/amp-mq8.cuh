#pragma once
// Plain Q8_0 weights times 2 to 8 F32 rows on the tensor cores of Ampere, F16 products with F32 sums (amp-mq8-kernel.cuh): several users at
// once. One MUL_MAT with 3 rows and more, or gate + up + GLU with 2 and more. false: not taken, nothing launched.
// GGML_CUDA_AMP_MQ8=0 or LLAMA_DEFAULTS=legacy: the kernels that read the activation as F32 (q8a16.cu); a number > 1: the fewest rows.
#include "common.cuh"

bool ggml_cuda_amp_mq8_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_cuda_mm_fusion_args_host * fusion);
// whether the product w * x takes this path; glu: as gate or up of a GLU
bool ggml_cuda_amp_mq8_can(int device, const ggml_tensor * w, const ggml_tensor * x, bool glu);

// Several of them on the same rows x (Q, K and V of a layer) in one launch (amp-mq8g.cu), 3 rows and more. GGML_CUDA_AMP_MQ8_GROUP=1, default 0. Every w must pass
// ggml_cuda_amp_mq8_can with x, every dst be contiguous F32
struct ggml_cuda_amp_mt_member;
bool ggml_cuda_amp_mq8_group_on();
int  ggml_cuda_amp_mq8_group_fits(const ggml_cuda_amp_mt_member * it, int n); // how many from the first one on
void ggml_cuda_amp_mq8_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, int n, const ggml_tensor * x);

// layout GGML_CUDA_AMP_FMT_F16 of n consecutive rows
void ggml_cuda_amp_mq8_quantize(const float * x, char * act, size_t stride, int64_t K, int64_t n, cudaStream_t stream);
