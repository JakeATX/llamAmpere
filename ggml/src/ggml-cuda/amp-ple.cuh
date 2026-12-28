#pragma once
// The gate of a per-layer embedding, dst = gelu(W*h) * v with a small Q8_0 matrix W, for one token or up to eight, in one launch instead of three; together with it
// the norm and residual in front, h = o normed * gamma + res (four launches in one). The same bits as the launches it replaces.
// GGML_CUDA_AMP_PLE: bit 0 = the gate, bit 1 = with the norm in front. Off until measured
#include "common.cuh"

struct ggml_cuda_amp_ple_norm {
    const float * o;     // nullptr: no such part
    const float * gamma;
    const float * res;
    float         eps;
};

int  ggml_cuda_amp_ple_mode(int device);
bool ggml_cuda_amp_ple_fits(const ggml_tensor * w, int64_t n_tokens);
// h: the activation, an output if norm.o. late: a result lies on an input
void ggml_cuda_amp_ple(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_ple_norm & norm, float * h, const ggml_tensor * w, const float * v, int64_t sv, float * dst,
        int64_t n_tokens, bool late);
