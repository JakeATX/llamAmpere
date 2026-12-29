#pragma once
// What lies between the last product of Q and the attention of a latent KV head (deepseek2 family with split K_B and V_B weights), for one token or 2 to 8 rows
// in one launch: the per-head product of Q with K_B, the rotation of Q's position part and the row of both, the product that makes the latent K, its RMS norm,
// the rotation of its position part and the F16 cache row. When the product of the latent K has run before, in one launch with Q's on the same input, only its
// result is read. GGML_CUDA_AMP_MLA_FRONT=1 turns it on, 2 also says why it was not taken.
#include "common.cuh"
#include "ggml-backend-impl.h"

// node i is the MUL_MAT with K_B; returns the nodes to skip after i, 0 = not taken
int ggml_cuda_amp_mla_front_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// The other end: the per-head product of the attention's result with V_B and its copy into one row per token, in one launch behind amp-attn-mla.cu, whose result
// then stays in a buffer of its own; behind another attention kernel it reads that one's result, which the allocator keeps until the row is written.
// GGML_CUDA_AMP_MLA_BACK=1 turns it on, 2 also says why it was not taken. Node i is the attention or, in the second form, the MUL_MAT; returns the nodes to skip
int ggml_cuda_amp_mla_back_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_amp_mla_back_keep(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params); // for graph_optimize
