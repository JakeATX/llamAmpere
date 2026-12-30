#pragma once
// The kernels of amp-mew.cu for one weight type, for amp-mew-*.cu: one file for each type, because a file is loaded as a whole when its first kernel runs
#include "amp-mew-kernel.cuh"

// P warps and R rows a block
template <typename C, int P, int R>
void amp_mew_glu(const amp_me_args & a, const amp_mew_tile * tiles, const uint32_t tokens, const ggml_glu_op op, const float limit, cudaStream_t stream) {
    const uint32_t blocks = (a.nrows + R - 1)/R, group = ggml_cuda_amp_me_group(blocks, tokens);
    const ggml_cuda_kernel_launch_params lp(dim3(group, a.n_used*tokens, (blocks + group - 1)/group), dim3(32, P, 1), 0, stream);
    if (op == GGML_GLU_OP_SWIGLU) {
        ggml_cuda_kernel_launch(amp_mew_kernel<C, P, R, 1>, lp, a, tiles, op, limit);
    } else {
        ggml_cuda_kernel_launch(amp_mew_kernel<C, P, R, 2>, lp, a, tiles, op, limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

#define AMP_MEW_INSTANCE(C, P, R) \
    template void amp_mew_glu<C, P, R>(const amp_me_args & a, const amp_mew_tile * tiles, uint32_t tokens, ggml_glu_op op, float limit, cudaStream_t stream)
