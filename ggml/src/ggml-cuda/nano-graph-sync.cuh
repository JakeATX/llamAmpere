#pragma once

#include "common.cuh"
#include "ggml-nano-graph-sync.h"

// Automatic ggml-cuda graph-level fusion for NemoChonk router + latent_down (T = 1..8).
// Controlled by LLAMA_NANO_FUSED_ROUTER (default ON unless =0 or LLAMA_DEFAULTS=legacy).
// Lifecycle mirrors ggml_cuda_routergate_* so CUDA graph capture sees one fused kernel
// launch and zero host allocations during capture.

void ggml_cuda_nano_fused_router_eval_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_nano_fused_router_eval_end(ggml_backend_cuda_context & ctx, bool graph_failed);
void ggml_cuda_nano_fused_router_ctx_free(const ggml_backend_cuda_context * ctx);

bool ggml_cuda_nano_fused_router_try_skip(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

bool ggml_cuda_nano_fused_router_try_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         node_idx,
        bool                        pf_on);
