#pragma once

#include "common.cuh"

#include <cstdint>

// Single-kernel / 2-stage GPU Compact Nucleus sampler (top_k <= 64, top_p, optional min_p, optional temp, dist).
//
// Collapses the ~26-op backend sampler chain (top_k + gather + top_p + [min_p] + [temp] + dist)
// into 2 CUDA kernels directly from [n_vocab, n_rows] logits (or 1 single-CTA kernel when starting
// from already-truncated [K, n_rows] logits), with zero host logit download and exact parity with
// the CPU llama_sampler chain (exact lowest-index tie-break and exact per-row uniform inverse-CDF).
//
// Kill switches:
//   GGML_CUDA_COMPACT_NUCLEUS=0 / LLAMA_NANO_COMPACT_NUCLEUS=0 / LLAMA_DEFAULTS=legacy

static constexpr int GGML_CUDA_COMPACT_NUCLEUS_MAX_K    = 64;
static constexpr int GGML_CUDA_COMPACT_NUCLEUS_MAX_ROWS = 64;

bool ggml_cuda_compact_nucleus_enabled();

uint64_t ggml_cuda_compact_nucleus_fire_count();

// Attempts to fuse a backend compact-nucleus sampler chain starting at cgraph->nodes[i].
// Returns the number of extra nodes consumed after i (so 0 means not fused; > 0 means nodes
// [i .. i + ret] were executed by the fused kernel).
int ggml_cuda_try_fuse_compact_nucleus(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         i);

// Direct launcher exposed for unit tests and microbenchmarks (via CUDA registry proc address).
// Computes exact top_k (<= 64) + top_p + min_p + temp + softmax + inverse-CDF sample on GPU.
//   logits_d      : [n_vocab, n_rows] F32 device pointer
//   ids_map_d     : optional [n_vocab] I32 device pointer (nullptr = identity 0..n_vocab-1)
//   uniforms_d    : [n_rows] F32 device pointer (in [0, 1))
//   n_vocab       : columns per row (>= 1)
//   n_rows        : batch rows (1..64)
//   top_k         : 1..min(64, n_vocab)
//   top_p         : nucleus cutoff (<= 0 keeps top-1; >= 1.0 disables)
//   min_p         : relative min-p cutoff (<= 0.0 disables)
//   temp          : temperature (> 0.0; 1.0 = no scaling)
//   out_cands_d   : optional [top_k, n_rows] I32 sorted candidate token IDs
//   out_logits_d  : optional [top_k, n_rows] F32 post-filter/scaled logits (-INF for masked)
//   out_probs_d   : optional [top_k, n_rows] F32 normalized softmax probabilities
//   out_sampled_d : optional [n_rows] I32 sampled token IDs
bool ggml_cuda_compact_nucleus_launch_direct(
        const float   * logits_d,
        const int32_t * ids_map_d,
        const float   * uniforms_d,
        int64_t         n_vocab,
        int64_t         n_rows,
        int32_t         top_k,
        float           top_p,
        float           min_p,
        float           temp,
        int32_t       * out_cands_d,
        float         * out_logits_d,
        float         * out_probs_d,
        int32_t       * out_sampled_d,
        void          * stream_ptr);
