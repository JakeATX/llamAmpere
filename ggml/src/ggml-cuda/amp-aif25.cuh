// AIF25_V3 / AIF25_V3_128 times 1 to 4 tokens without unpacking the weights
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

// GGML_CUDA_AMP_AIF25=1 (off by default): true if the launch was made. W: M rows of K weights, scales every span columns;
// X_q8, X_ds: what k_aif25v3_prep_q8_1 writes; Y: M floats for each token. Same bits as k_aif25v3_decode_t8_imma
bool ggml_cuda_amp_aif25_try(const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y, int M, int K, int N, int span,
                             cudaStream_t stream);
