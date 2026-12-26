#pragma once
// Prompt side of Q, K and V on Ampere: RMS norm over each head, rotation and F16 cache write in one launch. A warp takes up to eight heads of a token, computes the
// angles of that token once and holds a head in its lanes, so the launch is bound by the memory it reads and writes. The matcher is qknr-q4p.cu;
// GGML_CUDA_AMP_QKP=0 (or LLAMA_DEFAULTS=legacy): its own kernel, one block of 256 threads per head.
#include "common.cuh"

struct ggml_cuda_amp_qkp_rows { // the heads of n tokens
    const float *   x;           // nullptr: no such part
    int64_t         sx1, sx2;    // values from head to head and from token to token
    const float *   gamma;       // [D], or nullptr: no norm and no rotation
    float           eps;
    float *         dst;         // or nullptr
    int64_t         sd1, sd2;
    char *          cache;       // F16 rows, or nullptr
    size_t          cache_nb;
    const void *    idx;         // cache row of a token
    int64_t         idx_step;
    bool            idx_i64;
    int             D, H, n;
    // rotation
    const int32_t * pos;
    const float *   freq_factors;
    int             mode;        // 0 pairs (2i, 2i + 1), 1 pairs (i, i + D/2), 2 / 3 the same with positions by section
    int             sec[4];
    float           freq_scale, ext_factor, attn_factor, corr0, corr1, theta_scale;
};

// q, and k with v behind it; false: a shape without a kernel, nothing launched
bool ggml_cuda_amp_qkp(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_qkp_rows (&part)[3]);
