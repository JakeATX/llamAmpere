#pragma once

#include "ggml.h"

struct ggml_backend_cuda_context;
template <typename T> struct ggml_cuda_pool_alloc;

// Fast Ampere SM >= 8.0 dense T=1 (large M*K >= 32M) & T=2..8 verify path for GGML_TYPE_AI65NL:
//   - Shares activation prep via ctx.ai_prep_cache (exact AI65 S128 + cross-format AI4_PREP_PLAIN reuse)
//   - T=1 pre-quantized dp4a kernel (4 KB SMEM LUT, L2::evict_first, SPLIT_K=2 on M <= 4096 && K >= 8192)
//     for single, grouped, and fused-GLU dense projections (leaves small M*K < 32M on ai65a16)
//   - Single-launch inline-WHT dp4a kernel + zero-memset deterministic SPLIT_K=2 for narrow / long-K shapes
//   - Cached IMMA.16832.S8 kernel with 4 KB SMEM LUT + L2::evict_first + SPLIT_K=2
//   - Single-launch grouped IMMA.16832.S8 kernel across up to 6 projections sharing src1
// Kill switch: GGML_CUDA_AI65NL_VERIFY_FAST=0|1 (default 1).

bool ggml_cuda_ai65nl_verify_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_ai65nl_verify_fast_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n);

bool ggml_cuda_ai65nl_verify_fast_glu_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * gate_w,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        enum ggml_glu_op glu_op,
        float glu_limit);

void ggml_cuda_ai65nl_act_s128_rot256(
        ggml_backend_cuda_context & ctx,
        const float               * X,
        int8_t                    * Xq,
        float                     * Xs,
        int                         K,
        int                         T);

void ggml_cuda_ai65_sk_free_ctx(const ggml_backend_cuda_context * ctx);

bool ggml_cuda_ai65nl_verify_prep_s128(
        ggml_backend_cuda_context    & ctx,
        const ggml_tensor            * key,
        const float                  * X,
        int                            T,
        int                            K,
        ggml_cuda_pool_alloc<int8_t> & qa,
        ggml_cuda_pool_alloc<float>  & sa,
        int8_t                     * & q_out,
        float                      * & s_out,
        bool                         & is_s256_out);
