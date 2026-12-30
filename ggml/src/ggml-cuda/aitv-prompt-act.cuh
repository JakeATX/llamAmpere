#pragma once

#include "common.cuh"

// Prompts, weights of the types AIT4V_U2_512 / AIT5V_U2_512: the 8-bit activation of a mat-mul (Hadamard transform, scale and rounding per
// 256 values) is made by the launch in front of it, straight from that launch's registers, instead of from F32 rows written to memory and
// read again. Same arithmetic in the same order as the separate launches, so the same bits. The F32 rows are not written: only where every
// reader of them is one of the mat-muls run here.
//
//   GGML_CUDA_AITV_PROMPT_ACT  bit 1: GLU -> down, bit 2: norm, residual, norm -> the mat-muls behind it. 0 = separate launches. Default 3
//                              for AIT5V_U2_512 (AIT4V_U2_512 only when set by hand: not measured), 0 with LLAMA_DEFAULTS=legacy

int ggml_cuda_aitv_prompt_act_mode();

// glu, then mm = W * glu. false: nothing launched
bool ggml_cuda_aitv_glu_mm_try(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mm);

// The chain of ggml_cuda_g15_sandwich_ok: sum = rms_norm(x)*post + res, h = rms_norm(sum)*gamma, then the mat-muls mm[0..n) = W * h.
// false: nothing launched
bool ggml_cuda_aitv_norm_mm_try(ggml_backend_cuda_context & ctx, ggml_tensor * const * chain, ggml_tensor * const * mm, int n);

// The launches alone (tests): rows of K values one behind the other
GGML_BACKEND_API void ggml_cuda_aitv_glu_prep(
        ggml_glu_op op, const float * g, const float * u, float alpha, float limit, int64_t N, int64_t K,
        int8_t * Xq, float * Xd, float * Xs, cudaStream_t stream);
GGML_BACKEND_API bool ggml_cuda_aitv_norm_prep(
        const float * x, const float * post, const float * res, float * sum, const float * gamma, float eps1, float eps2, int64_t N, int64_t K,
        int8_t * Xq, float * Xd, float * Xs, cudaStream_t stream);
