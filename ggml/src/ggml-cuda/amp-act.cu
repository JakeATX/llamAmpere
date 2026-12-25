// Activation side of amp-mv.cuh: RMS norm of one row and its quantization into the amp-mv layouts, in one launch.
#include "amp-act-kernel.cuh"
#include "amp-mq8.cuh"

template <int fmt>
static void amp_act_launch_quant(const float * x, char * act, int64_t K, int64_t n, cudaStream_t stream) {
    constexpr int NT = 256;
    const ggml_cuda_kernel_launch_params lp(dim3((K/4 + NT - 1)/NT, n, 1), dim3(NT, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_act_kernel<NT, 1, fmt, false>, lp, x, (const float *) nullptr, 0.0f, (float *) nullptr, act, (int) K,
        ggml_cuda_amp_act_bytes((ggml_cuda_amp_fmt) fmt, K));
    CUDA_CHECK(cudaGetLastError());
}

template <int fmt>
static void amp_act_launch_norm(const float * x, const float * mul, float eps, float * dst, char * act, int64_t K, int64_t n,
                                cudaStream_t stream) {
    constexpr int NT = 1024;
    const size_t stride = ggml_cuda_amp_act_bytes((ggml_cuda_amp_fmt) fmt, K);
    const ggml_cuda_kernel_launch_params lp(dim3(1, n, 1), dim3(NT, 1, 1), 0, stream);
    if (K <= 4*NT) {
        ggml_cuda_kernel_launch(amp_act_kernel<NT, 1, fmt, true>, lp, x, mul, eps, dst, act, (int) K, stride);
    } else {
        ggml_cuda_kernel_launch(amp_act_kernel<NT, 2, fmt, true>, lp, x, mul, eps, dst, act, (int) K, stride);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_quantize(const float * x, char * act, ggml_cuda_amp_fmt fmt, int64_t K, int64_t n, cudaStream_t stream) {
    GGML_ASSERT(K % 128 == 0);
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_K64: amp_act_launch_quant<GGML_CUDA_AMP_FMT_K64>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B34: amp_act_launch_quant<GGML_CUDA_AMP_FMT_B34>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32: amp_act_launch_quant<GGML_CUDA_AMP_FMT_IQ32>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_act_launch_quant<GGML_CUDA_AMP_FMT_N18_LH>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_act_launch_quant<GGML_CUDA_AMP_FMT_N18_IL>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K128: amp_act_launch_quant<GGML_CUDA_AMP_FMT_K128>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B32: amp_act_launch_quant<GGML_CUDA_AMP_FMT_B32>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_F16: ggml_cuda_amp_mq8_quantize(x, act, ggml_cuda_amp_act_bytes(fmt, K), K, n, stream); break;
        default: GGML_ABORT("amp-act: no layout");
    }
}

bool ggml_cuda_amp_norm_fits(int64_t K) {
    return K % 128 == 0 && K <= 8*1024;
}

void ggml_cuda_amp_norm_quantize(const float * x, const float * mul, float eps, float * dst, char * act, ggml_cuda_amp_fmt fmt,
                                 int64_t K, int64_t n, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_amp_norm_fits(K));
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_NONE: amp_act_launch_norm<GGML_CUDA_AMP_FMT_NONE>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K64:  amp_act_launch_norm<GGML_CUDA_AMP_FMT_K64 >(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B34:  amp_act_launch_norm<GGML_CUDA_AMP_FMT_B34 >(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32: amp_act_launch_norm<GGML_CUDA_AMP_FMT_IQ32>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_act_launch_norm<GGML_CUDA_AMP_FMT_N18_LH>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_act_launch_norm<GGML_CUDA_AMP_FMT_N18_IL>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K128: amp_act_launch_norm<GGML_CUDA_AMP_FMT_K128>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B32: amp_act_launch_norm<GGML_CUDA_AMP_FMT_B32>(x, mul, eps, dst, act, K, n, stream); break;
        default: GGML_ABORT("amp-act: no layout");
    }
}
