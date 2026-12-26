// Launches of amp-mv.cu that read two different K-quant types (files that pick a type per tensor): gate and up of a GLU, or a group of mat-vecs
#include "amp-mv-kernel.cuh"

#include <atomic>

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
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MV] gate and up of two weight types in one launch (first: %s, %s)\n", ggml_type_name(gate), ggml_type_name(up));
    }
}

template <typename C, typename D>
static void amp_group_mix_launch(amp_mv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    if constexpr (!std::is_same_v<C, D>) {
        constexpr int P = 4, R = 2;
        uint32_t blk = 0;
        for (int i = 0; i < a.n; ++i) {
            blk += (a.m[i].nrows + R - 1)/R;
            a.m[i].blk_end = blk;
        }
        const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
        ggml_cuda_kernel_launch(amp_mv_rows_mix_kernel<C, D, P, R>, lp, a, act, (int) K, n1, rb1, rb2);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename C>
static void amp_group_mix_second(const ggml_type t2, amp_mv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    switch (t2) {
        case GGML_TYPE_Q4_K: amp_group_mix_launch<C, amp_q4_k>(a, n1, act, K, rb1, rb2, stream); break;
        case GGML_TYPE_Q5_K: amp_group_mix_launch<C, amp_q5_k>(a, n1, act, K, rb1, rb2, stream); break;
        case GGML_TYPE_Q6_K: amp_group_mix_launch<C, amp_q6_k>(a, n1, act, K, rb1, rb2, stream); break;
        default: GGML_ABORT("amp-mv: unsupported weight type");
    }
}

void ggml_cuda_amp_mv_launch_group_mix(const ggml_type t1, const ggml_type t2, amp_mv_args & a, const int n1, const char * act, const int64_t K,
                                       const size_t row_bytes1, const size_t row_bytes2, cudaStream_t stream) {
    switch (t1) {
        case GGML_TYPE_Q4_K: amp_group_mix_second<amp_q4_k>(t2, a, n1, act, K, row_bytes1, row_bytes2, stream); break;
        case GGML_TYPE_Q5_K: amp_group_mix_second<amp_q5_k>(t2, a, n1, act, K, row_bytes1, row_bytes2, stream); break;
        case GGML_TYPE_Q6_K: amp_group_mix_second<amp_q6_k>(t2, a, n1, act, K, row_bytes1, row_bytes2, stream); break;
        default: GGML_ABORT("amp-mv: unsupported weight type");
    }
}
