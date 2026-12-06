#pragma once

#include "common.cuh"

// [Q4P_MU] Opt-in multi-user Qwen4 decode optimizations (GGML_CUDA_Q4P_MU=1 or LLAMA_Q4P_MU=1, default OFF):
//  - Direct-gather range-aware exact lightning indexer (n_embd=128, n_head=4, n_batch=8..64, mrange=true)
//  - Range-aware Ampere register/streaming top-k for pooled indexer scores (reads pool_mask [lo, hi))
//  - Multi-CTA split top-k for wide vocab logits (ncols > 32768, 1 <= k <= 64)
// All paths preserve exact bit-identical outputs per user vs stock Ampere/exact kernels.

bool ggml_cuda_q4p_mu_enabled();

bool ggml_cuda_q4p_mu_lightning_indexer_can_run(
        int                 cc,
        const ggml_tensor * lid,
        ggml_type           eff_k_type);

bool ggml_cuda_q4p_mu_lightning_indexer_try(
        ggml_backend_cuda_context &                   ctx,
        ggml_tensor *                                 dst,
        ggml_backend_cuda_context::lid_gather_entry * gather_e);

bool ggml_cuda_q4p_mu_top_k_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               dst);
