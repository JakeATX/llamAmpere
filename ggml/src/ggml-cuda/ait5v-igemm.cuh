#pragma once

#include "common.cuh"

// AIT5V_U2_512 strip-staged prefill IGEMM (ait5v-igemm.cu). Per M strip: one pass decodes the 16 x 512 blocks once into
// fragment-major u8 m16n8k32 A fragments (1 B per weight), then a u8 x s8 IMMA GEMM (BM 128, BN 128, BK 128, 3-stage
// cp.async ring) reads them. Integer sums per (row, token, H256) are exact and the FP32 epilogue is the one of
// k_ait5v_prefill_imma in the same H256 order, so the output is bit-identical to it.
//
//   GGML_CUDA_AIT5V_IGEMM        unset = on for N >= MIN_N on cards with >= 20 GiB, 1 = force on, 0 = off
//                                (LLAMA_DEFAULTS=legacy turns the default off)
//   GGML_CUDA_AIT5V_IGEMM_MIN_N  smallest token count that takes the IGEMM (default 512, never below 17)
//   GGML_CUDA_AIT5V_IGEMM_STRIP_MB  fragment scratch cap per strip (default 48)

// Y[n*ldy + m] for the prepped activations of ggml_cuda_ait5v_prep_q8. Returns false (nothing launched) when the
// IGEMM does not take this shape.
bool ggml_cuda_ait5v_igemm_try(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        cudaStream_t stream);

// Direct entry (bench / parity): runs the IGEMM regardless of the env and N gates. D is fragment scratch of
// D_bytes (>= 128*K, 16-B aligned); the M strips are sized to fit it.
void ggml_cuda_ait5v_igemm_raw(
        const uint8_t * W, void * D, size_t D_bytes,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        cudaStream_t stream);
