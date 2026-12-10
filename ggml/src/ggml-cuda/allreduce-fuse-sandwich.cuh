#pragma once

#include "common.cuh"

// Sandwich-norm epilogue of the fused 2-GPU BF16-wire AllReduce kernels (allreduce-fuse-norm.cu,
// allreduce-tag3.cu), used only with GGML_CUDA_AR_FUSE_SANDWICH=1 (default off). It serves blocks that
// normalize the reduced output before the residual add and again after it (Gemma 2/3/4):
//   s = AR(P)
//   r = rms_norm(s, eps_post) * gamma_post + X        (then r = r * out_scale[0] if out_scale is set)
//   n = rms_norm(r, eps) * gamma
// The unfused graph runs RMS_NORM -> MUL -> ADD as rms_norm_f32<block_size, 1, false, true, true>
// (scale * x * mul + add), the optional MUL as a broadcast multiply, and RMS_NORM -> MUL as
// rms_norm_f32<block_size, 1, false, true> (scale * x * mul). The expressions and the column-strided
// reduction order below are the same, so the fused result matches the unfused one.
struct ggml_cuda_ar_sandwich_args {
    const float * gamma_post = nullptr; // weight of the norm on the reduced sum (attn_post_norm / ffn_post_norm)
    const float * out_scale  = nullptr; // optional one-element multiplier after the residual ADD (layer_output_scale)
    float         eps_post   = 0.0f;
};

// ar_sum(col) returns the reduced BF16-wire value of column col (bit-identical on both GPUs).
// p and x are read (via ar_sum and x_row) only before the last block_reduce, and each thread writes
// r_row[col] only after reading column col itself, so r_row and n_row may alias P or X exactly.
template <int block_size, typename F>
static __device__ __forceinline__ void ggml_cuda_ar_sandwich_epilogue(
        const F & ar_sum, const float * x_row, float * r_row, float * n_row, const float * gamma,
        const ggml_cuda_ar_sandwich_args & sw, const int ncols, const float eps, float * s_sum) {
    const int tid = threadIdx.x;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float s = ar_sum(col);
        tmp += s * s;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float mean_post  = tmp / ncols;
    const float scale_post = rsqrtf(mean_post + sw.eps_post);
    __syncthreads(); // s_sum is reused by the second block_reduce

    const float out_s = sw.out_scale != nullptr ? sw.out_scale[0] : 1.0f; // loaded once: r_row may alias p/x
    tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float xi = scale_post * ar_sum(col) * sw.gamma_post[col] + x_row[col];
        if (sw.out_scale != nullptr) {
            xi = xi * out_s;
        }
        r_row[col] = xi;
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        n_row[col] = scale * r_row[col] * gamma[col];
    }
}
