#pragma once

#include "common.cuh"

#include <cstdint>

// Fast bit-exact Ampere (sm_80+) finalize kernel for TOPK_HIST_DIRECT (Mistral 5 Nano).
// Controlled by GGML_CUDA_NANO_TOPK_SORT (default OFF; flag-off byte-identical to stock k_topk_hist12_finalize).
// Replaces the 66-barrier SMEM bitonic sort of 2048 int32s with a 128-elem/warp register bitonic sort
// (14 barriers total, 0 extra SMEM, exact ascending int32 output).

bool ggml_cuda_nano_topk_finalize_try(
        ggml_backend_cuda_context & ctx,
        const float    * src,
        const int32_t  * g_meta,
        const uint32_t * eq_key,
        const int32_t  * eq_col,
        int32_t        * dst,
        int              ncols,
        int              k,
        int              nrows,
        cudaStream_t     stream);
