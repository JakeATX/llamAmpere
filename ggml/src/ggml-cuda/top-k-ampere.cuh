#pragma once

#include "common.cuh"

bool ggml_cuda_top_k_ampere_launch(
        const float * src,
        int *         dst,
        int64_t       ncols,
        int64_t       nrows,
        int64_t       k,
        cudaStream_t  stream);
