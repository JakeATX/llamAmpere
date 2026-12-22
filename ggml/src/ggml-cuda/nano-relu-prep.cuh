#pragma once

#include "common.cuh"
#include "nano-relu-prep-common.h"

// [NANO-RELU-PREP] Opt-in fused clamped squared-ReLU + inline AI65 S128_256 activation prep.
// Controlled by GGML_CUDA_NANO_RELU_SQR_PREP=1 (default OFF).
//
// No add_alloc_dep pass is needed: all 5 matched ops (SCALE, TANH, SCALE, RELU, SQR) are
// ggml_op_can_inplace with identical layout, so ggml_gallocr either runs the chain exact
// in-place (dst == src) or allocates a disjoint buffer reused across all 5 ops. Adding a
// src -> dst alloc dep would block in-place reuse and double peak prefill VRAM (up to +640 MiB).

bool ggml_cuda_nano_relu_prep_enabled();

// Try fusing SCALE(1/L) -> TANH -> SCALE(L) -> RELU -> SQR starting at cgraph->nodes[i].
// Returns extra nodes consumed (4), or 0 if not matched / disabled / unsafe.
int ggml_cuda_try_fuse_nano_relu_prep(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
