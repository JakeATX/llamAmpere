#pragma once

#include "common.cuh"

// TREELITE-b tree-leaf short conv (GGML_CUDA_CONV_RING_LEAF=1, default off): SSM_CONV op_params[0] = leaf_p1 > 0 means the
// last of the n_t rows is a tree leaf whose parent is row leaf_p1 - 1, so its window is conv-input columns
// [leaf_p1 .. leaf_p1 + d_conv - 2] plus the leaf column itself. Rows 0..n_t-2 are the ordinary chain.
// Separate kernels: the chain kernels of ssm-conv.cu stay byte-identical; these are launched only for leaf_p1 > 0.
// Shapes: d_conv 4, n_s 1, 2 <= n_t (<= 32 unfused, <= GGML_CUDA_CONV_RING_MAX_T ring), 1 <= leaf_p1 < n_t, nr % 128 == 0.

// unfused SSM_CONV (src0 = the computed CONCAT [d_conv - 1 + n_t, nr, n_s])
void ggml_cuda_ssm_conv_leaf_f32(bool apply_silu, const float * src0, const float * src1, const float * bias,
        int src0_nb1, int src0_nb2, int src1_nb1, float * dst, int dst_nb0, int dst_nb1, int dst_nb2,
        int64_t nr, int64_t n_t, int64_t n_s, int leaf_p1, cudaStream_t stream);

// planned conv ring (CONCAT operands + snapshot windows); epi: the Inkling SCALE(ADD(x, conv)) [+ res] epilogue
void ggml_cuda_ssm_conv_ring_leaf_f32(bool apply_silu, bool epi, const ggml_cuda_conv_ring_args & args,
        const float * w, int w_nb1, const float * bias, float * dst, int dst_nb1, int dst_nb2,
        int64_t nr, int64_t n_t, int64_t n_s, float epi_scale, float epi_bias, const float * epi_res,
        int leaf_p1, cudaStream_t stream);
