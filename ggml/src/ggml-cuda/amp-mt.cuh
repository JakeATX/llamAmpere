#pragma once
// Plain K-quant weights (Q4_K, Q5_K, Q6_K) times 2 to 8 F32 rows on the int8 tensor cores of Ampere (amp-mt-kernel.cuh): several users at
// once, draft checks. One MUL_MAT, or the fused forms with bias and GLU gate. false: not taken, nothing launched.
// GGML_CUDA_AMP_MT=0 or LLAMA_DEFAULTS=legacy: the generic kernels; a number > 1: the fewest rows that take this path.
// IQ4_XS weights the same way (amp-mt-iq4.cu): GGML_CUDA_AMP_MT_IQ4 = most rows, 1 = all 8; off (0) until measured.
#include "common.cuh"
#include "amp-mv.cuh"

bool ggml_cuda_amp_mt_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);
// Plain products that read the same rows x, several matrices in one launch (Q, K and V of a layer), each with or without a bias (F32, one value per
// row). Every w must pass ggml_cuda_amp_mt_can with x, every dst be contiguous F32. GGML_CUDA_AMP_MT_GROUP=0: one launch each.
struct ggml_cuda_amp_mt_member {
    const ggml_tensor * w;
    const ggml_tensor * bias; // or nullptr
    ggml_tensor *       dst;
};
bool ggml_cuda_amp_mt_group_on();
// how many of the n members, from the first one on, fit one launch (0 or 1: no group)
int  ggml_cuda_amp_mt_group_fits(const ggml_cuda_amp_mt_member * it, int n, const ggml_tensor * x);
void ggml_cuda_amp_mt_group(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mt_member * it, int n, const ggml_tensor * x);

// the layout of the activation that weights of this type read (amp-mv.cuh)
ggml_cuda_amp_fmt ggml_cuda_amp_mt_fmt(ggml_type type);
// whether the plain product w * x takes this path
bool ggml_cuda_amp_mt_can(int device, const ggml_tensor * w, const ggml_tensor * x);
