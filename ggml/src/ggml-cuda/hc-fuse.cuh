#pragma once

#include "common.cuh"
#include "hc-fuse-common.h"

struct ggml_backend_graph_optimize_params;

bool ggml_cuda_hc_fuse_enabled();

// Multi-node fusion entry called from ggml_cuda_try_fuse().
// Returns nodes_to_skip (n_nodes - 1 >= 1) on match+launch, or 0 if not fused.
int ggml_cuda_try_fuse_hc(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Single-node fast path for standalone 3x3 HC stream mix (MUL_MAT(mix[3,3], streams[3,N])).
// Returns true if launched.
bool ggml_cuda_try_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * node);

// Allocator dependency registration called from ggml_backend_cuda_graph_optimize().
void ggml_cuda_hc_fuse_add_alloc_deps(const ggml_cgraph * cgraph,
                                      ggml_backend_graph_optimize_params * params);
