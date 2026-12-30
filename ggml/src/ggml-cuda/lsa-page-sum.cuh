#pragma once

#include "common.cuh"

// LSA compact page summaries (LLAMA_LSA_PAGE_SUM, ggml-lsa-page.h) inside GGML_OP_LSA_BLOCK_SELECT: the writer mode,
// the score mode and the page-summary select (scores here, then the regular select kernel).

bool ggml_cuda_lsa_page_supported(const ggml_tensor * op);

// writer (param 5 = GGML_LSA_PAGE_MODE_WRITE): one CTA per listed page, duplicates written once
void ggml_cuda_lsa_page_write(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// page scores of q (op->src[0], F32 [d, T]) against the summary in op->src[5]: out F32 [op->ne[0], T]
void ggml_cuda_lsa_page_score(ggml_backend_cuda_context & ctx, const ggml_tensor * op, float * out);

// LLAMA_LSA_PAGE_SUM=256 (GGML_LSA_SUB8_*): int8 query rows for the sub-page dot, from one quantize launch.
// q8w[T][16] int8x4 words, sf[T] score factor (ggml_lsa_page_quant_q, bits 4), qoff[T] = 8*sum(q8)
struct lsa_sub8_q {
    const int   * q8w;
    const float * sf;
    const int   * qoff;
};

void ggml_cuda_lsa_sub8_quant(const float * Q, int T, float tau, int * q8w, float * sf, int * qoff, cudaStream_t stream);

// sub-page page scores out F32 [nbs, T] (summary I32 [ldw, nbs], 16-byte aligned rows)
void ggml_cuda_lsa_sub8_score(const uint32_t * ps, int ldw, const lsa_sub8_q & q, int T, float * out, int nbs,
        cudaStream_t stream);

// LLAMA_LSA_PAGE_SUM=272 / 528 (param 10 = GGML_LSA_PAGE_FMT_BOX4 / _HYB) z-max page scores of op (score, select or
// rerank node; ggml_lsa_zmax_ref) from the int8 query rows q: out F32 [op->ne[0], T]
void ggml_cuda_lsa_box_score(ggml_backend_cuda_context & ctx, const ggml_tensor * op, const lsa_sub8_q & q, float * out);

// best sub-page dot of one page (64 words = 16 uint4) against one query row: max over the 8 sub-pages of
// sum(q8*u) (u = stored nibble); the score is __fmul_rn((float) (best - qoff), sf)
static __device__ __forceinline__ int lsa_sub8_best(const uint4 * __restrict__ w, const int * __restrict__ q8w) {
    int best = INT_MIN;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint4 a = w[2*s], b = w[2*s + 1];
        const uint32_t u[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        int acc = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = ggml_cuda_dp4a((int) (u[j] & 0x0F0F0F0Fu),        q8w[2*j],     acc);
            acc = ggml_cuda_dp4a((int) ((u[j] >> 4) & 0x0F0F0F0Fu), q8w[2*j + 1], acc);
        }
        best = max(best, acc);
    }
    return best;
}
