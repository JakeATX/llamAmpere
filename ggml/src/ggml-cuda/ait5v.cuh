#pragma once

#include "common.cuh"

// Standalone NVIDIA Ampere (SM >= 8.0) kernels for GGML_TYPE_AIT5V_U2_512 (type 132, 5.03125 bpw)
// and GGML_TYPE_AIT4V_U2_512 (type 133, 4.03125 bpw); supported/op/id entry points accept both types.
// Zero-SMEM-table, zero-sign-flip mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 & dp4a.u32.s32
// with exact FP32-scale factored-centre epilogue.

bool ggml_cuda_ait5v_supported(const ggml_tensor * op, int cc);
bool ggml_cuda_ait5v_id_needs_sync(int cc, enum ggml_type type);

void ggml_cuda_op_mul_mat_ait5v(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_mul_mat_id_ait5v(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);

// Direct launch entry points (also used by standalone parity & u8-vs-s8 MMA benchmarks):
void ggml_cuda_ait5v_prep_q8(
        const float * X, int64_t N, int64_t K,
        int8_t * Xq, float * Xd, float * Xs,
        cudaStream_t stream);

// mode: 0 = default native u8 x s8 (mma.s32.u8.s8 / dp4a.u32.s32, 0 sign-flip XOR),
//       1 = A/B control s8 x s8 (mma.s32.s8.s8 / dp4a.s32.s32 + ^0x80808080u sign-flip).
void ggml_cuda_ait5v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream);

// Same contract as ggml_cuda_ait5v_mul_mat_raw for GGML_TYPE_AIT4V_U2_512 weights (shared prep_q8 activations).
void ggml_cuda_ait4v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream);
