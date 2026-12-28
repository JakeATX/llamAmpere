#pragma once
// What lies between the last product of Q and the attention of a latent KV head (deepseek2 family with split K_B and V_B weights), for one token or 2 to 8 rows
// in one launch: the per-head product of Q with K_B, the rotation of Q's position part and the row of both, the product that makes the latent K, its RMS norm,
// the rotation of its position part and the F16 cache row. GGML_CUDA_AMP_MLA_FRONT=1 turns it on, 2 also says why it was not taken.
#include "common.cuh"

// node i is the MUL_MAT with K_B; returns the nodes to skip after i, 0 = not taken
int ggml_cuda_amp_mla_front_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// The other end: the per-head product of the attention's result with V_B and its copy into one row per token, in one launch behind amp-attn-mla.cu, whose result
// then stays in a buffer of its own. GGML_CUDA_AMP_MLA_BACK=1 turns it on, 2 also says why it was not taken. Node i is the attention; returns the nodes to skip
int ggml_cuda_amp_mla_back_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
