#pragma once

#include "common.cuh"

// [Q4_FA_FIXUP_FAST] Shared-metadata, empty-split-skipping uniform Stream-K fixup for D=256 (!compact_q5g6).
// Eliminates 256x redundant expf() SFU stalls and skips global loads of empty Stream-K splits (0-ULP bit-exact).
// Switch: GGML_CUDA_Q4_FA_FIXUP_FAST=0|1|2 (default 0; =2 compares every output bit against stock fixup).

int ggml_cuda_q4_fa_fixup_fast_mode();

bool ggml_cuda_q4_fa_fixup_uniform_256_try(
        float        * dst,
        const float2 * dst_fixup,
        int            ne01,
        int            ne02,
        int            ne12,
        int            nblocks_stream_k,
        int            gqa_ratio,
        int            blocks_per_tile,
        int            ntiles_dst,
        int            ncols1,
        int            ncols2,
        uint3          fd_iter_j_z_ne12,
        uint3          fd_iter_j_z,
        uint3          fd_iter_j,
        float        * lse,
        cudaStream_t   stream);

void ggml_cuda_q4_fa_fixup_cmp_u32(
        const void * got,
        const void * ref,
        size_t       n_u32,
        int          tag,
        cudaStream_t stream);
