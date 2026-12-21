#pragma once

#include "common.cuh"
#include "topk-hist-direct-common.h"

#include <cstdint>
#include <vector>

struct ggml_backend_graph_optimize_params;

// [TOPK_HIST_DIRECT] Opt-in (GGML_CUDA_TOPK_HIST_DIRECT=1, default OFF):
// 1. Multi-CTA 12-bit histogram Top-K selector for k <= 2048, nrows <= 32, ncols up to 16M (exact tie-break, ascending col output).
// 2. Direct sparse-index builder for FlashAttention (replaces O(n_kv) flash_attn_mask_to_sparse_indices) + optional TOP_K_MASK elision at ncols1==1.

bool ggml_cuda_topk_hist_direct_enabled();

// Returns true if dst (GGML_OP_TOP_K) was handled by the multi-CTA histogram selector (or identity fast path).
bool ggml_cuda_topk_hist_direct_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Extended entry point allowing explicit opt-in callers (e.g. batched radix top-2048) to invoke the
// multi-CTA 12-bit histogram selector (with mrange dead-tile skipping) even when GGML_CUDA_TOPK_HIST_DIRECT is unset.
bool ggml_cuda_topk_hist_direct_try_ex(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool force_enable);

// Registers ggml_gallocr alloc_deps so top_k and orig_mask stay alive until their consuming FLASH_ATTN_EXT finishes.
void ggml_cuda_topk_hist_direct_add_alloc_deps(
        const ggml_cgraph *                 cgraph,
        ggml_backend_graph_optimize_params * params);

// Builds per-eval plan in ctx.topk_hist_direct_fas and marks elidable TOP_K_MASK nodes in skip_mask.
void ggml_cuda_topk_hist_direct_plan(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        std::vector<uint8_t> &      skip_mask);

// Clears per-eval plan at end of graph evaluation; with check_consumed, aborts if an elided
// TOP_K_MASK's FA never took the sparse ncols1 == 1 route (it would have read the unwritten mask).
void ggml_cuda_topk_hist_direct_finish(ggml_backend_cuda_context & ctx, bool check_consumed);

// If fa's TOP_K_MASK was elided for ncols1 == 1 sparse FA, returns orig_mask (sel->src[0]); otherwise nullptr.
const ggml_tensor * ggml_cuda_topk_hist_direct_effective_mask(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               fa,
        int                               ncols1);

// Builds (indices, counts) directly from (orig_mask, top_k) without scanning n_kv mask columns.
// Returns true if handled; false falls back to stock ggml_cuda_flash_attn_ext_compact_mask.
bool ggml_cuda_topk_hist_direct_sparse_indices(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         fa,
        int32_t *                   indices,
        int32_t *                   counts,
        int32_t                     n_queries,
        int32_t                     ncols1,
        int32_t                     n_kv_max,
        int64_t                     n_lists);

// [UNION-SFA] Looks up (orig_mask, top_k) planned for fa by TOPK_HIST_DIRECT and marks any elided
// TOP_K_MASK as consumed. Caller must only invoke once committed to executing fa without reading sel->data.
bool ggml_cuda_topk_hist_direct_get_for_union(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               fa,
        const ggml_tensor **              out_orig_mask,
        const ggml_tensor **              out_top_k);
