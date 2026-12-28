// Q, K and V of one token in one launch when some of the weights are Q8_0, whose products take the activation in F32 (q8a16.cu): they share the launch of amp-qkv.cu with
// weights of one K-quant type, or run without any. Files of the Gemma 4 E family keep K and V in Q8_0 beside a Q4_K or Q5_K Q.
#include "amp-qkv-kernel.cuh"
#include "amp-q8f.cuh"

// members [0, n1) of type C on act, the others Q8_0 on x
template <typename C, int P, int NP>
__launch_bounds__(32*P, 1)
static __global__ void amp_qkv_f32_kernel(const amp_qkv_args a, const char * __restrict__ act, const char * __restrict__ x, const int K, const int n1, const size_t row_bytes1, const size_t row_bytes2) {
    if (blockIdx.x < a.m[n1 - 1].blk_end) {
        amp_qkv<C, P, NP>(a, act, K, row_bytes1);
    } else {
        amp_qkv<amp_q8_0f, P, NP>(a, x, K, row_bytes2);
    }
    amp_qkv_prefetch<P>(a);
}

bool ggml_cuda_amp_qkv_f32_first(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

void ggml_cuda_amp_qkv_f32_launch(amp_qkv_args & a, const int n1, const ggml_type t1, const char * act, const float * x, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    constexpr int P = 2, NP = 2;
    const uint32_t blk = amp_qkv_blocks(a, NP);
    amp_qkv_prefetch_from(a, blk, 32*P);
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    const char * xc = (const char *) x;
    if (n1 == 0) {
        ggml_cuda_kernel_launch(amp_qkv_kernel<amp_q8_0f, P, NP>, lp, a, xc, (int) K, rb2);
    } else if (t1 == GGML_TYPE_Q4_K) {
        ggml_cuda_kernel_launch(amp_qkv_f32_kernel<amp_q4_k, P, NP>, lp, a, act, xc, (int) K, n1, rb1, rb2);
    } else if (t1 == GGML_TYPE_Q5_K) {
        ggml_cuda_kernel_launch(amp_qkv_f32_kernel<amp_q5_k, P, NP>, lp, a, act, xc, (int) K, n1, rb1, rb2);
    } else {
        GGML_ASSERT(t1 == GGML_TYPE_Q6_K);
        ggml_cuda_kernel_launch(amp_qkv_f32_kernel<amp_q6_k, P, NP>, lp, a, act, xc, (int) K, n1, rb1, rb2);
    }
    CUDA_CHECK(cudaGetLastError());
}
