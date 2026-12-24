#pragma once
// [OUTCOLD] usage-ranked hot/cold AI8H output head with exact rescoring (GGML_CUDA_OUTCOLD=1, default off).
// Runtime only, no file change. See outcold-ref.h for the algorithm and the packed layout.

#include "common.cuh"

#include <cstdint>

extern bool g_ggml_cuda_outcold_on;

struct ggml_cuda_outcold_params {
    int   bits;        // 4 (OC4, 4.5 bpw) or 2 (OC2, 2.5 bpw) cold copy
    float z;           // statistical margin in sigmas
    float L;           // mass rule: rescore every cold token that could carry p >= e^-L (when the sampler needs full logits)
    int   topk_stats;  // k for the "cold token reaches the top k" counter
    int   cmax;        // candidate cap per column; above it the column rescoring all cold rows exactly
    int   verify;      // 1: also score every cold row exactly and count misses (slow; test only)
};

// MUL_MAT on the prepared head (full tensor, not a view): runs the hot/cold forward and returns true. Anything else: false.
bool ggml_cuda_outcold_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// True when node reads the prepared head (fusion / scratch planners leave it alone). Other readers of the head run normally
// on the permuted original rows (llama maps token ids to rows through ggml_cuda_outcold_map_ids).
bool ggml_cuda_outcold_touches(const ggml_tensor * node);

// Permute an AI8H head into [hot | cold] rows in place and build the cold copy. hot_ids[n_ids]: token ids in priority
// order; hot rows past the list are filled with ascending ids; n_hot is rounded down to a multiple of 16.
// false (head untouched) on any refusal.
bool ggml_cuda_outcold_prepare(ggml_tensor * t, int device, const int32_t * hot_ids, int64_t n_ids, int64_t n_hot,
                               const ggml_cuda_outcold_params & p);

// Restores nothing (the model is being freed): prints the counters and frees the cold copy.
void ggml_cuda_outcold_release(const ggml_tensor * t);

// token id -> physical row; n_hot_out = hot rows. false when t is not prepared.
bool ggml_cuda_outcold_map_ids(const ggml_tensor * t, const int32_t * orig_ids, int64_t n_ids, int32_t * out_rows,
                               int64_t * n_hot_out);
