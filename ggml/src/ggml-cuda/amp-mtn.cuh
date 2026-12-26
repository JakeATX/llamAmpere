#pragma once
// Plain Q4_K, Q5_K and Q6_K weights times 9 to 32 F32 rows on the int8 tensor cores of Ampere (amp-mtn-kernel.cuh): the next turn of a chat, a tool result.
// One pass over the weights for all rows. It reads the activation of the generic path, which the norm or the GLU in front may have written.
// GGML_CUDA_AMP_MTN: 1 one matrix a launch, 2 also Q, K and V in one launch, 0 (default) mmq-few.cu and the generic kernels.
#include "amp-mm.cuh"
#include "amp-mt.cuh"

// whether n rows on weights of this type take this path
bool ggml_cuda_amp_mtn_takes(int device, ggml_type type, int64_t n);
// false: not taken, nothing launched
bool ggml_cuda_amp_mtn_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream);

// Several weights on the same rows x in one launch: whether w may join, how many of the n members fit from the first one on (one type), the launch
bool ggml_cuda_amp_mtn_groups(int device, const ggml_tensor * w, const ggml_tensor * x);
int  ggml_cuda_amp_mtn_group_fits(const ggml_cuda_amp_mt_member * it, int n);
void ggml_cuda_amp_mtn_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, int n, const ggml_tensor * x);
