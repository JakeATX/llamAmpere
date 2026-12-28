#pragma once

// Grouped routed-expert matvec for small batches (MUL_MAT_ID with 2..16 tokens, at most 256 routes).
// One launch compacts the ids into expert groups (moe-smem-compact.cuh), a second runs the matvec once per
// expert row and group. Default on for Ampere; GGML_CUDA_MOE_SMEM_COMPACT=0 or LLAMA_DEFAULTS=legacy disables.
// Only rows of K >= 1024 weights are claimed (GGML_CUDA_MOE_SMEM_MIN_K); with GGML_CUDA_MOE_SMEM_NARROW=1 (default 0) also rows of 512
// and more in blocks of 32 values, and the types Q5_0 and Q5_1. ggml_cuda_mul_mat_id tries it in place of the
// per-route MMVQ (up to get_mmvq_mmid_max_batch tokens) and, past that, only where MMQ would not run.
// The group map is cached per context and reused by the next MUL_MAT_ID that reads the same ids tensor in the same
// graph eval (ffn up -> down); GGML_CUDA_MOE_ROUTE_REUSE=0 rebuilds it every time.

#include "common.cuh"

bool ggml_cuda_moe_coalesced_would_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
bool ggml_cuda_moe_coalesced_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Allocates the per-context group-map buffer when cgraph has a MUL_MAT_ID; call outside stream capture.
void ggml_cuda_moe_coalesced_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
void ggml_cuda_moe_coalesced_on_ctx_free(ggml_backend_cuda_context * ctx);
