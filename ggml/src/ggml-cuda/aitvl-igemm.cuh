#pragma once

#include "common.cuh"
#include "ggml-aitvl.h"

#include <cstddef>
#include <cstdint>

// On-the-fly 128x128 8-warp cp.async IGEMM prefill for all 5 Vernier low-bit formats:
//   GGML_TYPE_AIT175V (138), AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137).
// Handles any M % 16 == 0, K % 256 == 0, N >= 1 on Ampere SM 8.0 / 8.6 with 0 register spills.
// Decodes compressed Vernier weights directly inside the K-loop (no 48 MiB DRAM decode strip).
//
// Kill switches:
//   GGML_CUDA_AITVL_IGEMM=0             (default ON for N >= min_n).
//   GGML_CUDA_AITVL_IGEMM_ONTHEFLY=0|1  (default auto: ON for N <= 256, or N <= 512 with K >= 16384;
//                                        strip otherwise where redundant tile decode loses to pre-decode).
// Threshold override: GGML_CUDA_AITVL_IGEMM_MIN_N (default 97, tuned on RTX 3090).

bool   ggml_cuda_aitvl_igemm_enabled();
bool   ggml_cuda_aitvl_igemm_onthefly_enabled();
bool   ggml_cuda_aitvl_igemm_onthefly_for(int64_t N, int64_t K);
int    ggml_cuda_aitvl_igemm_min_n();
size_t ggml_cuda_aitvl_igemm_scratch_bytes(int64_t M, int64_t N, int64_t K);

// Raw launcher taking FP32 row-major X [N, K], writing FP32 column-major Y [M, N] with stride ldy.
// Alignment requirement: W, X, and scratch must all be 16-byte aligned; M % 16 == 0, K % 256 == 0, ldy >= M.
// On-the-fly mode (default for N <= 256 or (N <= 512 && K >= 16384), or forced via ONTHEFLY=1) requires scratch >= prep_bytes(N, K) only;
// legacy strip mode adds up to 48 MiB.
// Returns false (no launch) if disabled, unsupported, N < min_n (when respect_env), scratch too small,
// or mandatory dynamic shared-memory opt-in fails.
bool ggml_cuda_aitvl_igemm_mul_mat_f32(
        enum ggml_type w_type,
        const uint8_t * W,
        const float   * X,
        float         * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        bool respect_env,
        cudaStream_t stream);
