// GLU launches of amp-mv.cu whose gate and up weights are two different K-quant types (files that pick a type per tensor)
#include "amp-mv-kernel.cuh"

template <typename C, typename G>
static void amp_mix_launch(const amp_mv_args & a, const char * act, const int64_t K, const size_t row_bytes, cudaStream_t stream) {
    if constexpr (!std::is_same_v<C, G>) {
        constexpr int P = 4;
        const ggml_cuda_kernel_launch_params lp(dim3(a.m[0].nrows, 1, 1), dim3(32, P, 1), 0, stream);
        ggml_cuda_kernel_launch(amp_mv_kernel<C, P, 1, false, G>, lp, a, act, (int) K, row_bytes, GGML_GLU_OP_SWIGLU, 0.0f);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename C>
static void amp_mix_gate(const ggml_type gate, const amp_mv_args & a, const char * act, const int64_t K, const size_t row_bytes, cudaStream_t stream) {
    switch (gate) {
        case GGML_TYPE_Q4_K: amp_mix_launch<C, amp_q4_k>(a, act, K, row_bytes, stream); break;
        case GGML_TYPE_Q5_K: amp_mix_launch<C, amp_q5_k>(a, act, K, row_bytes, stream); break;
        case GGML_TYPE_Q6_K: amp_mix_launch<C, amp_q6_k>(a, act, K, row_bytes, stream); break;
        default: GGML_ABORT("amp-mv: unsupported gate type");
    }
}

void ggml_cuda_amp_mv_launch_mix(const ggml_type up, const ggml_type gate, const amp_mv_args & a, const char * act, const int64_t K,
                                 const size_t row_bytes, cudaStream_t stream) {
    switch (up) {
        case GGML_TYPE_Q4_K: amp_mix_gate<amp_q4_k>(gate, a, act, K, row_bytes, stream); break;
        case GGML_TYPE_Q5_K: amp_mix_gate<amp_q5_k>(gate, a, act, K, row_bytes, stream); break;
        case GGML_TYPE_Q6_K: amp_mix_gate<amp_q6_k>(gate, a, act, K, row_bytes, stream); break;
        default: GGML_ABORT("amp-mv: unsupported weight type");
    }
}
