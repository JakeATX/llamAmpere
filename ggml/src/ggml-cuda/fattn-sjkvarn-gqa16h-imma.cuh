#pragma once

#include "common.cuh"

// Ampere INT8 IMMA single-pass GQA-16-per-half (and paired basis128 GQA-32) reader for SJ-KVaRN 4/4.
// Replaces FP32-accum HMMA (71 TFLOPS) with u8.s8 / u8.u8 INT8 IMMA (284 TOPS) on raw 4-bit codes.
// Modes via GGML_SJKVARN_GQA16H_IMMA:
//   0 = off (HMMA GQA16H)
//   1 = IMMA u8.s8 K + IMMA u8.u8 V (284 TOPS on both K and V)
//   2 = IMMA u8.s8 K + FP32-accum HMMA V
bool ggml_cuda_fattn_sj_kvarn_gqa16h_imma_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int half);
