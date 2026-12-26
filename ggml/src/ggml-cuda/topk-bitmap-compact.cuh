#pragma once

#include "topk-bitmap-compact-common.h"

#include <cstdint>

// default on, GGML_CUDA_TOPK_BITMAP_COMPACT=0 disables
bool ggml_cuda_topk_bitmap_compact_enabled();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>

// One block per output list, no staging buffers. orig_mask is F16, strides are in elements.
// Returns false (nothing launched) for an ineligible shape.
bool ggml_cuda_topk_bitmap_compact_launch(
        const void *    orig_mask,
        const int32_t * top_k,
        int32_t *       indices,
        int32_t *       counts,
        int32_t         n_kv,
        int32_t         n_queries,
        int32_t         n_seqs,
        int32_t         n_top,
        int32_t         ncols1,
        int32_t         n_kv_max,
        int32_t         m1,
        int32_t         m3,
        int64_t         sm1,
        int64_t         sm3,
        int64_t         sk1,
        int64_t         sk3,
        cudaStream_t    stream);
#endif
