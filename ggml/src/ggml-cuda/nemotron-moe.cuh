#pragma once

#include "common.cuh"

// GGML_CUDA_NEMOTRON_MOE=1: MUL_MAT_ID + weights + sum fusion (reads the f32 activation of the MUL_MAT_ID).
bool ggml_cuda_nemotron_moe_enabled();

// Returns the number of following graph nodes consumed, or -1 when the graph uses the ordinary path.
int ggml_cuda_fuse_nemotron_moe(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int index);
