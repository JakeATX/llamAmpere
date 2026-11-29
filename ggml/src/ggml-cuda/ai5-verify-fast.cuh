#pragma once

#include "common.cuh"

// GGML_TYPE_AIT5_U (type 114, 5.125 bpw) Ampere (SM >= 8.0) T=1..8 Verify Fast Path:
//   - L2::evict_first contiguous 1,312 B unit streaming (zero separate scale cp.async4)
//   - Zero-memset deterministic SPLIT_K=2 for narrow M <= nsm * 16 (saturates all 82 SMs on 3090)
//   - Single-launch grouped IMMA.16832.S8 across 2..6 projections sharing src1 + ai_prep_cache
//   - Default-ON fused dense gate+up+SwiGLU dispatch flag (kill switch: GGML_CUDA_AI5_VERIFY_FAST=0)

bool ggml_cuda_ai5_verify_fast_enabled();
bool ggml_cuda_ai5_verify_glu_enabled();

bool ggml_cuda_ai5_verify_fast_try(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W,
        const int8_t  * Xq,
        const float   * Xs,
        float         * Y,
        int             M,
        int             N,
        int             K,
        int             xsh);

bool ggml_cuda_ai5_verify_fast_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const       * dsts,
        int                         n,
        const int8_t              * Xq,
        const float               * Xs,
        int                         N,
        int                         K,
        int                         xsh);

extern "C" GGML_BACKEND_API uint64_t ggml_cuda_ai5_verify_fast_fire_count(int which);
extern "C" GGML_BACKEND_API void     ggml_cuda_ai5_verify_fast_reset_fire_count(void);

void ggml_cuda_ai5_sk_free_ctx(const ggml_backend_cuda_context * ctx);
