#pragma once

#include "common.cuh"

// Fast warp-per-block Q8_0 SET_ROWS for small decode batches (e.g. DSpark KV writes).
// Kill switch: GGML_CUDA_SET_ROWS_Q8_FAST=1 (default off).
bool ggml_cuda_set_rows_q8_fast_try(
        const float * src0_d, const void * src1_d, bool idx_is_i64, void * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3,
        cudaStream_t stream,
        int64_t dst_row_base, bool has_dst_row_base);
