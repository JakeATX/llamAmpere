#pragma once
// Mixture-of-experts reply on Ampere: the RMS norm ahead of an F32 router, the activation it writes for the experts, the router product and the
// selection of the experts in one launch (amp-router.cu). GGML_CUDA_AMP_ROUTER=0: the norm keeps its own launch ahead of router-f32.cu.
#include "amp-mv.cuh"

// an RMS_NORM + MUL that is not launched yet; dst and act are as in ggml_cuda_amp_norm_quantize
struct ggml_cuda_amp_router_norm {
    const float *     x;
    const float *     gamma;
    float             eps;
    float *           dst;
    char *            act;
    ggml_cuda_amp_fmt fmt;
    int64_t           K;
    int64_t           n;
};

struct topk_moe_config; // topk-moe-device.cuh
struct ggml_cuda_amp_router_args {
    const float *   w;
    float *         logits;
    float *         weights;
    int32_t *       ids;
    int             n_expert_used;
    float           clamp_val;
    float           scale_val;
    const topk_moe_config * config; // nullptr: selection on the logits, softmax over the selected experts
    unsigned int *  done;
    const float *   logit_bias; // added to the router product ahead of the selection, or nullptr
};

// whether the shape has a kernel: K values, n tokens
bool ggml_cuda_amp_router_fits(int64_t K, int64_t n_experts, int64_t n);
void ggml_cuda_amp_router(const ggml_cuda_amp_router_norm & a, const ggml_cuda_amp_router_args & r, int n_experts, cudaStream_t stream);
