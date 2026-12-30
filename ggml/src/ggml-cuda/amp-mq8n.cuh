#pragma once
// Plain Q8_0 weights times 2 to 8 F32 rows where a row is not a multiple of 256 values, so that amp-mq8 does not take it (amp-mq8n-kernel.cuh): several products
// on the same rows x (Q, K and V of a layer), each with or without a bias, in one launch, or one MUL_MAT of up to AMP_MQ8N_ROWS rows. RTX 3090 Ti, 4 columns of
// 2880 values: 4096 + 512 + 512 rows in 24.0 us against 45.4 in three launches of q8a16.cu, 4096 rows 20.7 against 26.3. An output matrix of 201088 rows is
// no faster (971 against 913) and stays there.
// GGML_CUDA_AMP_MQ8N, default 0 until measured: 1 single products, 2 joined ones, 3 both. false or 0: not taken, nothing launched
#include "common.cuh"
#include "amp-mt.cuh"

bool ggml_cuda_amp_mq8n_can(int device, const ggml_tensor * w, const ggml_tensor * x, bool group);
bool ggml_cuda_amp_mq8n_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// Every member must pass ggml_cuda_amp_mq8n_can with x, every dst be contiguous F32. How many, from the first one on, went into the launch
int  ggml_cuda_amp_mq8n_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, int n, const ggml_tensor * x);
