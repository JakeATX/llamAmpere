#pragma once

#include "common.cuh"

// [MTPLIM] Opt-in coalesced streaming F16 multi-user lightning indexer kernel
// (GGML_CUDA_Q4P_MU_LID_FAST=1, default OFF; =2 runs device-side check against exact).
int ggml_cuda_q4p_mu_lid_fast_mode();

bool ggml_cuda_q4p_mu_lid_fast_f16_launch(
        const float *   Q,
        const char *    K,
        const int32_t * K_rows,
        const float *   W,
        const int32_t * M,
        float *         dst,
        int64_t         n_batch,
        int64_t         n_kv,
        size_t          nb1,
        size_t          nbq1,
        size_t          nbq2,
        size_t          nbk2,
        size_t          nbw1,
        size_t          nbm1,
        cudaStream_t    stream);

void ggml_cuda_q4p_mu_lid_fast_check(
        const float * ref_out,
        const char *  act_out,
        int64_t       n_batch,
        int64_t       n_kv,
        size_t        act_nb1,
        cudaStream_t  stream);
