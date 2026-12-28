#pragma once

#include "common.cuh"

// AIT5V_U2_512 decode / verify launches over several weights that read one activation (ait5v-glu.cu):
//   - grouped MUL_MATs (attn q / k / v, ffn gate / up): one prep and, at N <= 16, one launch over all members' slabs
//   - fused dense {ffn_gate, ffn_up, GLU} at N <= 16: one CTA decodes the same slab of both weights against the same
//     activation registers and writes only the GLU output
// The per-output arithmetic is the one of k_ait5v_decode_t1 / k_ait5v_verify_imma, so the results are bit-identical
// to the separate launches; weights stream with L2::evict_first.
//
//   GGML_CUDA_AIT5V_GLU    fused dense GLU (default 1, 0 = off)
//   GGML_CUDA_AIT5V_GROUP  grouped MUL_MATs (default 1, 0 = off)
//   GGML_CUDA_AIT5V_EF     single MUL_MATs at N <= 16 also use these kernels (default 1, 0 = the original kernels)
// LLAMA_DEFAULTS=legacy turns all three defaults off.

#define GGML_CUDA_AIT5V_GRP_MAX 8

enum ggml_cuda_ait5v_glu_op {
    GGML_CUDA_AIT5V_GLU_SWIGLU       = 0,
    GGML_CUDA_AIT5V_GLU_GEGLU        = 1,
    GGML_CUDA_AIT5V_GLU_SWIGLU_OAI   = 2,
    GGML_CUDA_AIT5V_GLU_SWIGLU_CLAMP = 3,
};

bool ggml_cuda_ait5v_glu_enabled();
bool ggml_cuda_ait5v_group_enabled();
bool ggml_cuda_ait5v_ef_enabled();
int64_t ggml_cuda_ait5v_small_max_n();

// Y[i][n*ldy[i] + m] = W[i] x for n members (n <= GGML_CUDA_AIT5V_GRP_MAX) at 1 <= N <= small_max_n(), all with row length K
void ggml_cuda_ait5v_mm_small(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream);

// Y[n*ldy + m] = glu(Wg x, Wu x) at 1 <= N <= small_max_n()
void ggml_cuda_ait5v_glu_small(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream);

// Same contracts as ggml_cuda_ait5v_{mm,glu}_small for GGML_TYPE_AIT4V_U2_512 weights at 1 <= N <= 16 (ait4v-glu.cu).
void ggml_cuda_ait4v_mm_small(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream);

void ggml_cuda_ait4v_glu_small(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream);

// graph entries: false = nothing launched, run the nodes as usual
bool ggml_cuda_ait5v_dense_glu_try(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);
bool ggml_cuda_ait5v_group_try(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
