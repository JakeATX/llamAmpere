#pragma once

#include "common.cuh"

// [Q4_QSA_TOPK_SPLIT] Opt-in multi-CTA bit-exact 2-stage radix top-k for QSA indexer scores
// (ncols in [8193, 65536], k in [65, 1024], nrows in [1, 32]). Default OFF until gated.
bool ggml_cuda_q4_qsa_topk_split_enabled();

bool ggml_cuda_q4_qsa_topk_split_try(
        ggml_cuda_pool & pool,
        const float    * src,
        int            * dst,
        int64_t          ncols,
        int64_t          nrows,
        int64_t          k,
        cudaStream_t     stream);
