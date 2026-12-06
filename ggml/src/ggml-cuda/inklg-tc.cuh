#pragma once

#include "common.cuh"

// BF16 Tensor Core HILO loop-gate kernels (down + apply) for G=1..4 gates on sm_86.
// Covers both single LOOP_GATE (loop-gate.cu) and grouped LOOP_GATE x G (inkglue.cu).
// Opt-in via GGML_CUDA_INK_LG_TC=1 (default off until verified).
bool ggml_cuda_ink_lg_tc_try_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_ink_lg_tc_try_multi (ggml_backend_cuda_context & ctx, ggml_tensor * const * gates, int G);
