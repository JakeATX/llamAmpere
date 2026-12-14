#pragma once

#include "common.cuh"

// [Q8P-WIDE] Wide planar Q8_0 decode/verify GEMV for T = 9..32 (multi-user verify: 2u w4..w7 = 10..16,
// 4u w2..w7 = 12..32), avoiding quantize_mmq_q8_1 + mul_mat_q + mul_mat_q_stream_k_fixup.
// Modes (GGML_CUDA_Q8P_WIDE, default 1; GGML_CUDA_Q8P_WIDE=0 or GGML_CUDA_Q4_MU_WIDE=0 disables):
//   1 = Ampere FP16 Tensor Core HILO (f16 + f16 residual, ~21-bit mantissa precision, 1 launch) [default]
//   2 = Ampere FP16 Tensor Core plain FP16 (1 launch)
//   3 = balanced <=8-column scalar k_q8p_mmv slices (0-ULP bit-identical to k_q8p_mmv)
bool ggml_cuda_q8p_wide_enabled();

bool ggml_cuda_q8p_wide_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);
