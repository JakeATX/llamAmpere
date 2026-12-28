#pragma once

#include "common.cuh"

// Single-pass GQA-16-per-half (and paired basis128 GQA-32) reader for SJ-KVaRN 4/4 (D=256 head pairs).
// Default OFF (GGML_SJKVARN_GQA16H=0). Modes 1/2/3:
//   1 = FP32-accum HMMA on K (raw_pairs) and V (raw_pairs)
//   2 = FP32-accum HMMA on K (raw_pairs, exact LSE) + FP16-accum HMMA on decoded V -> FP32 acc
//   3 = FP16-accum HMMA on decoded K and decoded V -> FP32 acc
bool ggml_cuda_fattn_sj_kvarn_gqa16h_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int half);
// GGML_SJKVARN_GQA16H_SPARSE=1 (default 0, needs GGML_SJKVARN_GQA16H=1): the same reader on the LSA live-strip walk. Called
// by the SJ-KVaRN stream launcher while its live-record list is set (ggml_cuda_fattn_sj_live_records); false = not taken.
bool ggml_cuda_fattn_sj_kvarn_gqa16h_sparse_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int half);
