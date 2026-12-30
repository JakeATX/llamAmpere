#pragma once

#include "common.cuh"
#include "ggml-aitvl.h"

#include <cstddef>
#include <cstdint>

namespace aitvl_pc {
struct cache_key;
}

// Batched, CUDA-graph-safe on-the-fly IGEMM prefill for MoE MUL_MAT_ID across all 8 Vernier formats:
//   GGML_TYPE_AIT175V (138), AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137),
//   AIT3V2 (139), AIT35V2 (140), AIT25V2 (141).
// Zero D2H syncs, zero stream syncs, 0 B register spills on SM 8.6.
//
// Kill switch & tuning env vars:
//   GGML_CUDA_AITVL_MMID_IGEMM=0|1         (default 1 = ON unless legacy defaults)
//   GGML_CUDA_AITVL_MMID_IGEMM_MIN_AVG=<n> (default 6: requires n_tok*n_used >= n*n_expert and n_tok >= 16)
//   GGML_CUDA_AITVL_MMID_IGEMM_BN=64|128   (default 0 = auto: BN=128 if avg>=48 else BN=64)

bool   ggml_cuda_aitvl_mmid_igemm_enabled();
int    ggml_cuda_aitvl_mmid_igemm_min_avg();
size_t ggml_cuda_aitvl_mmid_scratch_bytes(
        enum ggml_type type, int64_t n_expert, int64_t ne11, int64_t n_tok, int64_t n_used, int64_t K);

// Returns true if launched, false (no launch) if disabled, ineligible, under threshold, or scratch too small.
bool ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
        enum ggml_type type,
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key,
        cudaStream_t stream);
