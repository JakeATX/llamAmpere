#pragma once

#include "common.cuh"

// [LSA_IDX_Q4] Q4_0 x q8_1 mat-vec for K=64 index scans (GGML_LSA_IDX_Q4_FAST=1, default off).
// One CTA stages 256 rows (36 B each) and the y blocks in shared memory with coalesced loads, then one thread per row.
// Bit-exact with mul_mat_vec_q: same vec dot and the same summation order as its warp reduction.
// Returns false (nothing launched) when the gate is off or the shape does not match.
bool ggml_cuda_lsa_idx_q4_dot_try(
        const ggml_tensor * src0, const void * src1_q8_1, float * dst,
        int64_t ncols_dst, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);
