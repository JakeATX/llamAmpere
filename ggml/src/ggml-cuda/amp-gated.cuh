#pragma once
// The end of a gated block in front of its output projection: RMS norm over each head of 128 times gamma (a delta-net layer) or no norm (an attention
// with a gate), times silu or sigmoid of the gate, and the 8-bit rows of the mat-vec that reads the result, in one launch instead of two to four.
// The same bits as the separate launches. GGML_CUDA_AMP_GATED=1 turns it on, default 0: the nodes one by one.
#include "amp-mv.cuh"
#include "amp-pf.cuh"

struct ggml_cuda_amp_gated_run {
    const ggml_tensor * x;     // [128, H, T] F32 (T may be tokens x sequences), or without a norm rows of 128*H values
    const ggml_tensor * gamma; // [128] F32, or nullptr: no norm
    float               eps;
    const ggml_tensor * gate;  // shape of x
    bool                silu;  // or sigmoid
    ggml_tensor *       dst;   // shape of x, no gaps
    int64_t             H, T;
};

bool ggml_cuda_amp_gated_on(int device);
bool ggml_cuda_amp_gated_fits(const ggml_cuda_amp_gated_run & run);
bool ggml_cuda_amp_gated_act_fits(const ggml_cuda_amp_gated_run & run, ggml_cuda_amp_fmt fmt); // the launch can write 8-bit rows of this form
// act: where these rows go (one per row of dst, act_stride bytes apart), or nullptr; pf: what the next launch reads first
void ggml_cuda_amp_gated(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_gated_run & run, char * act, ggml_cuda_amp_fmt fmt, size_t act_stride, const ggml_cuda_amp_pf & pf);
