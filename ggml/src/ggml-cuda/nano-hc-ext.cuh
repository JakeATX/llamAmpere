#pragma once

#include "common.cuh"
#include "nano-hc-ext-common.h"

struct ggml_backend_graph_optimize_params;

// [NANO-HC-EXT] Opt-in extended 3-stream hyper-connection residual + dual-RMSNorm +
// pre-add + post-mix + inline AI65 S128 activation prep fusion.
// Controlled by GGML_CUDA_NANO_HC_FUSE_EXT=1 (default OFF).

bool ggml_cuda_nano_hc_ext_enabled();

// Try fusing an extended HC subgraph starting at cgraph->nodes[i].
// Returns extra nodes consumed (n_nodes - 1), or 0 if not matched / disabled / no extended feature applies.
int ggml_cuda_try_fuse_nano_hc_ext(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Register allocation dependencies during ggml_cuda_graph_optimize so ggml_gallocr
// never aliases any fused output onto any fused input or onto another output.
void ggml_cuda_nano_hc_ext_add_alloc_deps(
        const ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params);
