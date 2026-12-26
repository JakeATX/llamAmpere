#pragma once
// Both ends of a prompt batch's attention on an SJ-KVaRN 4/4 cache of paired 128-wide heads (inksjd128.cu does the middle). In front of the attention the
// graph adds the bias, rotates the queries by position, pads each head to its half of a pair, copies, applies the Hadamard rotation of the cache and drops
// the padding again; behind it the padding comes back, then the rotation back and the join of the halves. One launch for each end instead.
// GGML_CUDA_AMP_SJP=0 (or GGML_CUDA_AMP_SJ=0, LLAMA_DEFAULTS=legacy): the nodes one by one.
#include "common.cuh"

struct ggml_cuda_amp_sjp_run {
    const ggml_tensor * fa;   // the attention node of the 256-wide pairs; its queries and its result are never written
    const ggml_tensor * x;    // [128*H, T] or [128, H, T] F32, rows without a gap: queries ahead of bias and rope
    const ggml_tensor * bias; // [128*H] F32, or nullptr
    const ggml_tensor * rope; // ROPE node (its input is not read), or nullptr
    ggml_tensor *       dst;  // [128, H, T] F32
    int                 H, T;
};

bool ggml_cuda_amp_sjp_on(int device);
bool ggml_cuda_amp_sjp_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run);
void ggml_cuda_amp_sjp_in (ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run, float * q);                          // q: [128, T, H]
void ggml_cuda_amp_sjp_out(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run, const float * o, int h0, int n_h); // o: [128, n_h, T]
