#pragma once

// Clean-room online 6-sigma INT8 activation outlier splitting with sparse FP32 sidecar
// epilogue for rotated S128 activations (AI65NL).
//
// Kill switches:
//   GGML_CUDA_AI_ACT_OUTLIER_SPLIT=0|1   : enable online outlier splitting (default 0 = off)
//   GGML_CUDA_AI_ACT_OUTLIER_SIGMA=6.0   : RMS threshold multiplier (clamped [3.5, 20.0])

#include "common.cuh"
#include "ai-act-outlier-ref.h"

#include <cstdint>

bool     ggml_cuda_ai_act_outlier_split_on();
float    ggml_cuda_ai_act_outlier_sigma();
uint64_t ggml_cuda_ai_act_outlier_fire_count();
void     ggml_cuda_ai_act_outlier_fire_reset();
void     ggml_cuda_ai_act_outlier_log_stats();

static inline uint32_t ggml_cuda_ai_act_outlier_max_per_tok(int K) {
    return static_cast<uint32_t>((K >> 7) * AI_ACT_OUTLIER_MAX_PER_128);
}

// Rotates X[T, K] (H256 if K%256==0 else H128), extracts per-128 outliers exceeding sigma*rms
// into fixed per-group slots out_entries[T, K/128, AI_ACT_OUTLIER_MAX_PER_128] (100% deterministic,
// zero atomicAdd) with per-group counts grp_cnt[T, K/128] and per-token flag tok_any[T],
// zeroes marked lanes, and quantizes remaining clean lanes into AI65NL S128 layout (Xq[T, K], Xs[T, K/128]).
void ggml_cuda_ai65nl_launch_act_s128_outlier_split(
        const float          * X,
        int8_t               * Xq,
        float                * Xs,
        ai_act_outlier_entry * out_entries,
        uint8_t              * grp_cnt,
        uint32_t             * tok_any,
        int K,
        int T,
        float sigma,
        cudaStream_t stream);

// Accumulates exact FP32 sparse correction Y[tok, m] += sum_i W'[m, k_col_i] * val_i
// in deterministic ascending k_col order for AI65NL dense weights W[M, K].
// Zero host sync; immediate fast early exit when tok_any[tok] == 0.
void ggml_cuda_ai65nl_launch_outlier_epilogue(
        const uint8_t              * W,
        const ai_act_outlier_entry * out_entries,
        const uint8_t              * grp_cnt,
        const uint32_t             * tok_any,
        float                      * Y,
        int M,
        int T,
        int K,
        cudaStream_t stream);
