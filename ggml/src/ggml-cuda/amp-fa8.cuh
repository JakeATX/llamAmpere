#pragma once
// Prompt attention with Q K^T in int8, see amp-fa8-kernel.cuh. Called by amp-fa.cu
#include "common.cuh"

struct amp_fa_args;

// bytes for the 8-bit rows of n_k rows of K and n_q rows of Q (both over all heads of the launch)
struct ggml_cuda_amp_fa8_rows {
    int8_t * k, * q;
    float  * k_scale, * k_bias, * q_scale, * mean;

    ggml_cuda_amp_fa8_rows(char * p, int D, int64_t n_kv, int64_t n_q, int hkv, int gqa);
    static size_t bytes(int D, int64_t n_kv, int64_t n_q, int hkv, int gqa);
};

// writes the rows of hkv heads of K and the hkv*a.gqa heads of Q that read them, returns the arguments for ggml_cuda_amp_fa8_launch
amp_fa_args ggml_cuda_amp_fa8_prep(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const ggml_cuda_amp_fa8_rows & r, int D, int hkv);
void ggml_cuda_amp_fa8_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, int D, int sums, dim3 grid);
