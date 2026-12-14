#pragma once

#include "common.cuh"

// [Q4-HC-Q8-TC] Ampere Tensor Core Q8_0 hyper-connection kernels for T = 2..8 (and T = 9..32 via wide IMMA2) tokens
// (default: 15-bit 2-slice per-32 IMMA.16832.S8; fallback: TF32 m16n8k8; cp.async.cg.L2::evict_first).
//
// Kill switch:
//   GGML_CUDA_Q4_HC_Q8_DP4A=0|1|2|3|4 (default 1 = IMMA2-15b; 2 = TF32 fallback; 3 = down only; 4 = up only; 0 = off)

//   GGML_CUDA_Q4_HC_WIDE=0|1 (default 1 = wide IMMA2 T=9..32; 0 = off)

bool ggml_cuda_q4_hc_q8_dp4a_enabled();
bool ggml_cuda_q4_hc_q8_wide_enabled();
bool ggml_cuda_q4_hc_q8_wide_down_op_ok(const ggml_tensor * op, int device = -1);
bool ggml_cuda_q4_hc_q8_wide_up_op_ok(const ggml_tensor * op, int device = -1);

bool ggml_cuda_q4_hc_q8_dp4a_down_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_q4_hc_q8_dp4a_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost);

bool ggml_cuda_q4_hc_q8_dp4a_up_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
bool ggml_cuda_q4_hc_q8_dp4a_up_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
bool ggml_cuda_q4_hc_q8_dp4a_up_aiprep_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

void ggml_cuda_q4_hc_q8_dp4a_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle);
void ggml_cuda_q4_hc_q8_dp4a_up_aiprep(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int8_t * ai_q, float * ai_s, bool linear);
