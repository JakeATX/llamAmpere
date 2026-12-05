#pragma once

#include "common.cuh"

// [Q4P-HC] Opt-in Ampere fused hyper-connection kernels for Q8_0 down/inject + Q6_K up (GGML_CUDA_Q4P_HC=1).
// Optional GGML_CUDA_Q4P_HC_EXACT=1 (default off) matches the unfused CUDA Q8_1 W_up (mul_mat_kq_tc<Q6_K>),
// sequential hc_pre_gated stream sum, deferred Q8_0 block scale, and epilogue op barriers.
bool ggml_cuda_q4p_hc_enabled();
bool ggml_cuda_q4p_hc_exact_enabled();
bool ggml_cuda_q4p_hc_up_q6k_supported(const ggml_tensor * op);
bool ggml_cuda_q4p_hc_up_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

void ggml_cuda_q4p_hc_down_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost);
void ggml_cuda_q4p_hc_up_q6k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle);
