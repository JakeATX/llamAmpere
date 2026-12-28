#pragma once

#include "ggml-logit-filter.h"
#include "common.cuh"

// The highest K <= 64 values of each row of logits for the filter in batched-logit-filter.cu, same ids, values and order as its two top-64 kernels
// (higher value first, then the lower id; NaN or +INF in a row = count -1). GGML_CUDA_AMP_TOP64=1 (default off).

// all rows of the batch ask for a top K <= 64 and the vocabulary is large enough for the group maxima to be of use
bool ggml_cuda_amp_top64_fits(int64_t n_vocab, const ggml_blf_batch_params * params);

// bytes of device memory the launch needs beside the output rows
size_t ggml_cuda_amp_top64_ws_bytes(int n_rows);

void ggml_cuda_amp_top64_launch(const float * logits, int64_t n_vocab, const ggml_blf_batch_params & params, void * ws, uint8_t * out, cudaStream_t stream);
