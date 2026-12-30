#pragma once

#include "common.cuh"

// The 128 x 128 prompt product of ait5v-igemm.cu with another order of work. A warp there multiplies its 64 rows by 256 values of K and then scales all
// 64 x 32 sums while the tensor cores have nothing to do. Here the sums of 16 rows are scaled while the next 16 rows are multiplied, those of the last 16
// under the products of the next step. Same integer sums, and each value adds the same floats in the same order: the same bits.
//
//   GGML_CUDA_AIT5V_IGEMM_OVERLAP=0 = the order of ait5v-igemm.cu (default 1, 0 with LLAMA_DEFAULTS=legacy)
bool ggml_cuda_ait5v_igemm2_on();

// Shared memory of a block: as in ait5v-igemm.cu. D = fragments made by k_ait5v_decode_frag there. One strip, W / D / Y at its first row
void ggml_cuda_ait5v_igemm2_launch(const uint8_t * W, const uint4 * D, const int8_t * Xq, const float * Xd, const float * Xs,
                                   float * Y, int64_t ldy, int M, int N, int K, cudaStream_t stream);
