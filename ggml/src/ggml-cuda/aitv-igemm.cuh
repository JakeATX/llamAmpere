#pragma once

#include "common.cuh"
#include <cstdint>

// Predecoded-fragment 128x128 8-warp 3-stage cp.async IGEMM prefill for AIT4V_U2_512 and AIT5V_U2_512 on Ampere
// SM 8.0 / 8.6 (default N >= 257; GGML_CUDA_AITV_IGEMM_MIN_N overrides). Consumes the ggml_cuda_ait5v_prep_q8 activations (natural-order Xq, per-H256 Xd / Xs).
// Default ON on >= 20 GiB cards; GGML_CUDA_AITV_IGEMM=0 disables, =1 forces on smaller cards, unset/2 = VRAM gate.
// false = not taken (caller runs its default path).
bool ggml_cuda_aitv_igemm_try(
        ggml_backend_cuda_context & ctx,
        ggml_type w_type,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xd,
        const float * Xs,
        float * Y,
        int64_t M,
        int64_t N,
        int64_t K,
        int64_t ldy,
        cudaStream_t stream);

// Direct entry point for standalone parity / throughput benches: no env, arch or VRAM gate and no N floor.
// scratch must be 16 B aligned and hold >= 128 * K bytes (one 128-row tile); more scratch = fewer M-strips.
// false = shape / alignment rejected, nothing launched.
bool ggml_cuda_aitv_igemm_raw(
        ggml_type w_type,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xd,
        const float * Xs,
        float * Y,
        int64_t M,
        int64_t N,
        int64_t K,
        int64_t ldy,
        void * scratch,
        size_t scratch_bytes,
        cudaStream_t stream);
