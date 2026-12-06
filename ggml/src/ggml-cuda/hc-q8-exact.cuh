#pragma once

#include "common.cuh"

#include <cstdint>

// [Q4-HC-Q8-EXACT] 0-ULP bit-exact Ampere Q8_0 hyper-connection kernels (GGML_CUDA_Q4_HC_Q8_EXACT, default OFF, =1 on):
//   - hc_down: full-row rms_norm (matching norm.cu) + k_q8a16 stride-8 dot order + isolated scale/silu/sigmoid epilogue.
//   - hc_up:   1 warp per (col, stream) matching k_q8a16 order + exact sequential s=0..3 sum + optional q8_1 / H256 AIPrep epilogue.

bool ggml_cuda_q4_hc_q8_exact_enabled();
int64_t ggml_cuda_q4_hc_q8_exact_down_count();
int64_t ggml_cuda_q4_hc_q8_exact_up_count();

bool ggml_cuda_q8_exact_hc_down_supported(const ggml_tensor * op);
bool ggml_cuda_q8_exact_hc_up_supported(const ggml_tensor * op);
bool ggml_cuda_q8_exact_hc_up_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
bool ggml_cuda_q8_exact_hc_up_aiprep_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

void ggml_cuda_q8_exact_hc_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost);
void ggml_cuda_q8_exact_hc_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle);
void ggml_cuda_q8_exact_hc_up_aiprep(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int8_t * ai_q, float * ai_s, bool linear);
