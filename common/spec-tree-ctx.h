#pragma once

#include <cstdint>

// LLAMA_SPEC_TREE_CTX=1 (default off): context-dependent tree width. Extra tree paths are throttled as the KV depth
// grows, because each extra verify row costs more at long context. Both limits depend only on the context depth and
// on the drafter's own candidate probabilities, never on the target's draws, so the verified output is unchanged.
//
//  - reach threshold: an extra path is kept only if the reach probability of its first new node (the product of the
//    drafter marginals along it) is at least min_reach(n_past), ramped linearly from grow_lo at ctx_lo to grow_hi
//    at ctx_hi (LLAMA_SPEC_TREE_CTX_GROW=lo,hi, default 0.01,0.10; LLAMA_SPEC_TREE_CTX_RANGE=lo,hi, default 16384,131072)
//  - verify-cost budget: at most budget_ms / row_ms(n_past) extra verify rows per round, with row_ms linear in the
//    context through (ctx_lo, ms_lo) and (ctx_hi, ms_hi) (LLAMA_SPEC_TREE_CTX_ROW_MS=lo,hi, default 1.5,4.5 as
//    measured on an RTX 3090; LLAMA_SPEC_TREE_CTX_BUDGET_MS, default 24)
struct common_spec_tree_ctx_cfg {
    bool    on        = false;
    double  grow_lo   = 0.01;
    double  grow_hi   = 0.10;
    int64_t ctx_lo    = 16384;
    int64_t ctx_hi    = 131072;
    double  ms_lo     = 1.5;
    double  ms_hi     = 4.5;
    double  budget_ms = 24.0;
};

const common_spec_tree_ctx_cfg & common_spec_tree_ctx();

double  common_spec_tree_ctx_min_reach(const common_spec_tree_ctx_cfg & cfg, int64_t n_past);
double  common_spec_tree_ctx_row_ms   (const common_spec_tree_ctx_cfg & cfg, int64_t n_past);
// extra verify rows allowed this round (>= 0)
int32_t common_spec_tree_ctx_max_rows (const common_spec_tree_ctx_cfg & cfg, int64_t n_past);
