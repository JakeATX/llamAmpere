#pragma once

#include "common.cuh"
#include "nano-relu-prep-common.h"

struct ggml_backend_graph_optimize_params;

// [NANO-RELU-PREP] Opt-in fused clamped squared-ReLU + inline AI65 S128_256 activation prep.
// Controlled by GGML_CUDA_NANO_RELU_SQR_PREP=1 (default OFF).

bool ggml_cuda_nano_relu_prep_enabled();

// Try fusing SCALE(1/L) -> TANH -> SCALE(L) -> RELU -> SQR starting at cgraph->nodes[i].
// Returns extra nodes consumed (4), or 0 if not matched / disabled / unsafe.
int ggml_cuda_try_fuse_nano_relu_prep(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Register allocation dependencies during ggml_cuda_graph_optimize.
void ggml_cuda_nano_relu_prep_add_alloc_deps(
        const ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params);
