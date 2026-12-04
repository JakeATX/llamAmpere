#pragma once

#include "ggml.h"
#include "ggml-backend-impl.h"

struct ggml_backend_cuda_context;

// Gate for GGML_CUDA_Q4P_ROUND=1 (default off).
bool ggml_cuda_q4p_round_enabled();

// Extend input/output lifetimes across each matched llama_mtp_chain_sample_graph subgraph
// so ggml-alloc never aliases inputs onto the fused outputs.
void ggml_cuda_q4p_round_chain_sample_optimize(
        ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params);

// If node i starts a llama_mtp_chain_sample_graph subgraph (at lk_0 = GET_ROWS(logits, cand)),
// launch the single-warp fused sampler and return end_idx - i (nodes to skip after i). Returns 0 otherwise.
int ggml_cuda_try_fuse_q4p_round_chain_sample(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph * cgraph,
        int i);
