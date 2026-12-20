#pragma once

#include "common.cuh"

// Clean-room Ampere (sm_86) 64x64 cp.async split-FP16 Tensor-Core QSA block scorer
// and single-pass fused 11-bit histogram + radix-select Top-K.
// Kill switch: GGML_CUDA_QSA_PREFILL_TC=0 (default ON).
// Diagnostic check mode: GGML_CUDA_QSA_PREFILL_TC=2.

bool ggml_cuda_qsa_prefill_tc_enabled();

// 64x64 double-buffered cp.async split-FP16 TC scorer for (n_embd=128, n_head=4) QSA indexer.
// Returns true if handled; false falls through to existing lightning-indexer dispatch untouched.
bool ggml_cuda_qsa_prefill_tc_indexer_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst);

// Single-pass fused 11-bit histogram + in-SMEM radix-select Top-K (prefill + optional multi-CTA decode).
// Bit-for-bit identical to topk_ampere on all float32 bit patterns (ties, -0/+0, -Inf, NaN).
// Returns true if handled; false falls through to existing top-k dispatch untouched.
bool ggml_cuda_qsa_prefill_tc_topk_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst);

// Extended entry point allowing k <= 2048 and nrows >= 1 when explicitly requested (e.g. opt-in radix top-2048).
bool ggml_cuda_qsa_prefill_tc_topk_try_ex(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst,
        bool                        allow_k2048);
