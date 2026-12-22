#pragma once

#include "common.cuh"
#include "nano-bucket-remap-common.h"

struct ggml_backend_graph_optimize_params;

// [NANO-BUCKET-REMAP] Opt-in fused B2 hot/cold MoE bucket ID remap.
// Controlled by GGML_CUDA_NANO_BUCKET_REMAP=1 (default OFF).

bool ggml_cuda_nano_bucket_remap_enabled();

// Try fusing a llama_moe_bucket_remap_ids subgraph starting at cgraph->nodes[i].
// Returns extra nodes consumed (n_nodes - 1), or 0 if not matched / disabled / unsafe.
int ggml_cuda_try_fuse_nano_bucket_remap(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Register allocation dependencies during ggml_cuda_graph_optimize so ggml_gallocr
// never aliases dst onto src_ids or map_f32.
void ggml_cuda_nano_bucket_remap_add_alloc_deps(
        const ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params);
