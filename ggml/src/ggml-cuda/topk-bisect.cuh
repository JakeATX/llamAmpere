#pragma once

#include "common.cuh"

// GGML_CUDA_TOPK_BISECT=1: exact top-k for wide rows at 64 < k <= 128 (two-stage bisection over unique keys, output in
// stable descending order); 2: also k <= 64 (comparison against the split path). 0 (default) off.
int  ggml_cuda_topk_bisect_mode();
bool ggml_cuda_topk_bisect_try(ggml_cuda_pool & pool, const float * src, int * dst, int64_t ncols, int64_t nrows, int64_t k,
                               cudaStream_t stream);
