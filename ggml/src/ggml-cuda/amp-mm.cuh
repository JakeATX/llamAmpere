#pragma once
// Prompt mat-mul of plain K-quant weights on Ampere (amp-mm-kernel.cuh): Q4_K and Q5_K times many F32 rows, on the activation the
// generic path has quantized. GGML_CUDA_AMP_MM=0 or LLAMA_DEFAULTS=legacy: the generic kernels.
#include "common.cuh"

struct ggml_cuda_amp_mm {
    ggml_type    type;
    const char * x;     // weights [m][K]
    size_t       nbx;   // bytes from row to row
    const char * y;     // block_q8_1_mmq [K/128][n], scales and sums as F16 pairs
    float *      dst;   // [n][ld]
    int64_t      ld, m, n, K;
};

bool ggml_cuda_amp_mm_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream);
