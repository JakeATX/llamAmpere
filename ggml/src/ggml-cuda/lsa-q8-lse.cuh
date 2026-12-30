#pragma once

#include "common.cuh"

// Logsumexp of 128-cell pages of a Q8_0 d = 64 LSA index (68 B rows): out[t*ld_out + page] = logsumexp over the page's
// cells c of tau*(q_t . row_c) + mask[t][c] (-inf if every cell is -inf). Row dot = sum over the two 32-channel blocks
// in order of scale * sum(q*int8), as the CPU op. One CTA per page; cand != nullptr: only the pages cand[0, *cand_cnt)
// (device count, grid max_cand, CUDA-graph safe), other outputs untouched.
#define LSA_Q8LSE_D     64
#define LSA_Q8LSE_CELLS 128

bool ggml_cuda_lsa_q8_lse_ok(const ggml_tensor * k, int F);

void ggml_cuda_lsa_q8_lse(const char * K, size_t knb1, const float * Q, int T, const char * M, size_t mnb1, bool m_f16,
        float * out, int n_pages, int ld_out, float tau, const int32_t * cand, const int32_t * cand_cnt, int max_cand,
        cudaStream_t stream);
