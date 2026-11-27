#pragma once

#include "ggml.h"

struct ggml_backend_cuda_context;

// Fast Ampere SM >= 8.0 dense T=2..8 verify path for GGML_TYPE_AI65NL:
//   - Shares activation prep via ctx.ai_prep_cache (exact AI65 S128 + cross-format AI4_PREP_PLAIN reuse)
//   - Single-launch inline-WHT dp4a kernel + zero-memset deterministic SPLIT_K=2 for narrow M <= 2048
//   - Cached IMMA.16832.S8 kernel with 4 KB SMEM LUT + L2::evict_first + SPLIT_K=2 for narrow M <= 2048
//   - Single-launch grouped IMMA.16832.S8 kernel across up to 6 projections sharing src1
// Kill switch: GGML_CUDA_AI65NL_VERIFY_FAST=0|1 (default 1).

bool ggml_cuda_ai65nl_verify_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_ai65nl_verify_fast_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n);
