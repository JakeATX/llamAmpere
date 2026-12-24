#pragma once
// [Q4-HOTCOLD-HEAD] 2-Stage Exact Lazy-Exit Split Hot/Cold AI65NL Output Head
// (GGML_CUDA_Q4_HOTCOLD_HEAD=0|1|2, default 0).
//   mode 1: zero-reencode bit-exact row permutation on existing AI65NL output.weight
//   mode 2: mixed-precision OUTCOLD (2.125 bpw) compressed cold tail + exact lazy-exit

#include "common.cuh"
#include "outcold-ai8h.cuh"

#include <cstdint>

extern bool g_ggml_cuda_hotcold_head_on;
// [OUTCOLD] shares the split-head guards: planners that skip a hotcold head also skip an OUTCOLD head
static inline bool ggml_cuda_hotcold_head_active() {
    return g_ggml_cuda_hotcold_head_on || g_ggml_cuda_outcold_on;
}

struct ggml_cuda_hotcold_stats {
    uint64_t calls;
    uint64_t cols;
    uint64_t cold_slabs_total;
    uint64_t cold_slabs_kept;
    uint64_t lazy_exit_calls;
};

// MUL_MAT on a prepared hot/cold head: runs 2-stage lazy-exit forward and returns true.
// Any other non-passthrough op reading a prepared head aborts cleanly (rows are permuted/compressed).
bool ggml_cuda_hotcold_head_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// True when node reads a prepared head (the graph fusion / borrowed-scratch planners skip it).
bool ggml_cuda_hotcold_head_touches(const ggml_tensor * node);

// Prepare an AI65NL output head for 2-stage hot/cold execution.
//   mode 1: zero-reencode bit-exact AI65NL row partition ([hot_slabs | cold_slabs_sorted])
//   mode 2: AI65NL hot slabs + OUTCOLD (2.125 bpw) cold slabs
//   hot_ids[0..n_hot-1]: preferred hot token indices (16-aligned; remaining rows become cold)
//   top_k > 0: exact top-K pruning (pruned rows set to -inf); top_k == 0: softmax mass mode (delta)
//   subspace_r: 0 (pure L2), 1 (cold-mean centered), or >1 (orthonormal subspace up to 16)
bool ggml_cuda_hotcold_head_prepare(
        ggml_tensor   * t,
        int             mode,
        int             device,
        const int32_t * hot_ids,
        int64_t         n_hot,
        int             top_k,
        float           delta,
        int             subspace_r);

// Release backend resources when a model unloads.
void ggml_cuda_hotcold_head_release(const ggml_tensor * t);

// Map original token IDs to physical row indices (for draft shortlist compacting over a permuted head).
// Returns false if t is not prepared.
bool ggml_cuda_hotcold_head_map_ids(
        const ggml_tensor * t,
        const int32_t     * orig_ids,
        int64_t             n_ids,
        int32_t           * out_rows,
        int64_t           * n_hot_out,
        int               * mode_out);

ggml_cuda_hotcold_stats ggml_cuda_hotcold_head_get_stats();
void                    ggml_cuda_hotcold_head_reset_stats();
