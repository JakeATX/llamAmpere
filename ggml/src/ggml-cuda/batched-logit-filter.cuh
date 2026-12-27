#pragma once

#include "ggml-backend.h"
#include "ggml-logit-filter.h"

#include <cstdint>

// Single-sync batched GPU logit filter for Ampere (sm_86) and general CUDA devices.
// Filters n_rows <= 32 output rows directly from t_logits on GPU and asynchronously copies
// one compact packed buffer (~4-16 KiB for 8 verify rows) to pinned host memory.
//
// Kill switches:
//   LLAMA_GPU_LOGIT_FILTER=0 / GGML_CUDA_BATCHED_LOGIT_FILTER=0 / LLAMA_DEFAULTS=legacy

bool ggml_cuda_batched_logit_filter_enabled();

uint64_t ggml_cuda_batched_logit_filter_fire_count();

// Backend-integrated async launcher called right after graph compute on the same CUDA stream.
// Issues zero host synchronizations; caller synchronizes once before reading host_out_pinned.
bool ggml_cuda_batched_logit_filter_async(
        ggml_backend_t                backend,
        const ggml_tensor           * t_logits,
        const ggml_blf_batch_params * params,
        void                        * host_out_pinned);

// Direct CUDA-stream launcher for unit tests and microbenchmarks.
bool ggml_cuda_batched_logit_filter_direct(
        const float                 * logits_d,
        int64_t                       n_vocab,
        int64_t                       n_total_rows,
        const ggml_blf_batch_params * params,
        void                        * host_out_pinned,
        void                        * stream_ptr);
