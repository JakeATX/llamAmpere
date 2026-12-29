#pragma once

#include "common.cuh"
#include "ggml-aitvl.h"

// Standalone NVIDIA Ampere (SM >= 8.0) kernels for the 4 next-gen Vernier low-bit formats:
//   GGML_TYPE_AIT2V  (134): 2.002 bpw linear row-stream IH4_ROT_0C (K % 256 == 0)
//   GGML_TYPE_AIT25V (135): 2.508 bpw tail-biting V=2,k=5 IH4 (R=512 or R=256, K % 256 == 0)
//   GGML_TYPE_AIT3V  (136): 3.001 bpw 2+1 Vernier IH4 + 1b fine (R=512 or R=256, K % 256 == 0)
//   GGML_TYPE_AIT35V (137): 3.502 bpw exact V=2,k=7 IH4_4b (R=512 or R=256, K % 256 == 0)

bool ggml_cuda_aitvl_supported(const ggml_tensor * op, int cc);
bool ggml_cuda_aitvl_id_needs_sync(int cc, enum ggml_type type);

void ggml_cuda_op_mul_mat_aitvl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_mul_mat_id_aitvl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);

// Per-format raw launch entry points (also used by parity & benchmark harnesses).
// Input X is FP32 [N, K] row-major (token-major, contiguous K). Output Y is FP32 [N, M] with column stride ldy.
// Works for all M % 16 == 0, K % 256 == 0, and any N >= 1 (chunks of 16 for N > 16).
void ggml_cuda_ait2v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream);

void ggml_cuda_ait25v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream);

void ggml_cuda_ait3v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream);

void ggml_cuda_ait35v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream);

// Scratch bytes required for any ggml_cuda_ait*v_mul_mat_f32 call (always >= actual need).
size_t ggml_cuda_aitvl_scratch_bytes(enum ggml_type type, int64_t N, int64_t K);
