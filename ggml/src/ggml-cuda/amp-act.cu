// Activation side of amp-mv.cuh: RMS norm of one row and its quantization into the amp-mv layouts, in one launch.
#include "amp-act-kernel.cuh"
#include "amp-norm.cuh"
#include "amp-mq8.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static thread_local ggml_cuda_amp_pf t_amp_pf = {};

void ggml_cuda_amp_pf_set(const ggml_cuda_amp_pf & pf) {
    t_amp_pf = pf;
}

ggml_cuda_amp_pf ggml_cuda_amp_pf_take() {
    const ggml_cuda_amp_pf pf = t_amp_pf;
    t_amp_pf = {};
    return pf;
}

size_t ggml_cuda_amp_pf_bytes(const int device) {
    static const long kib = [] {
        const char * e = getenv("GGML_CUDA_AMP_PF");
        return e && e[0] ? std::max(0l, atol(e)) : (ggml_defaults_legacy() ? 0l : 1024l);
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890 ? (size_t) kib*1024 : 0;
}

ggml_cuda_amp_pf ggml_cuda_amp_pf_rows(const int device, const ggml_tensor * w, const ggml_tensor * w2) {
    const size_t bytes = ggml_cuda_amp_pf_bytes(device);
    if (w2) {
        const size_t each = std::min(bytes/2, std::min(ggml_nbytes(w), ggml_nbytes(w2)));
        return { (const char *) w->data, (const char *) w2->data, (uint32_t) (2*(each/128)), 0, 0, 0 };
    }
    return { (const char *) w->data, nullptr, (uint32_t) (std::min(bytes, ggml_nbytes(w))/128), 0, 0, 0 };
}

// blocks of NT threads for the lines, n rows of blocks
static uint32_t amp_pf_blocks(const ggml_cuda_amp_pf & pf, const int NT, const int64_t n) {
    return (uint32_t) ((pf.lines + NT*n - 1)/(NT*n));
}

template <int fmt>
static void amp_act_launch_quant(const float * x, char * act, int64_t K, int64_t n, cudaStream_t stream) {
    constexpr int NT = 256;
    const ggml_cuda_amp_pf pf = ggml_cuda_amp_pf_take();
    const int nb = (int) ((K/4 + NT - 1)/NT);
    const ggml_cuda_kernel_launch_params lp(dim3(nb + amp_pf_blocks(pf, NT, n), n, 1), dim3(NT, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_act_kernel<NT, 1, fmt, false>, lp, x, (const float *) nullptr, 0.0f, (float *) nullptr, act, (int) K,
        ggml_cuda_amp_act_bytes((ggml_cuda_amp_fmt) fmt, K), nb, pf);
    CUDA_CHECK(cudaGetLastError());
}

template <int fmt>
static void amp_act_launch_norm(const float * x, const float * mul, float eps, float * dst, char * act, int64_t K, int64_t n,
                                cudaStream_t stream) {
    constexpr int NT = 1024;
    const size_t stride = ggml_cuda_amp_act_bytes((ggml_cuda_amp_fmt) fmt, K);
    const ggml_cuda_amp_pf pf = ggml_cuda_amp_pf_take();
    const ggml_cuda_kernel_launch_params lp(dim3(1 + amp_pf_blocks(pf, NT, n), n, 1), dim3(NT, 1, 1), 0, stream);
    if (K <= 4*NT) {
        ggml_cuda_kernel_launch(amp_act_kernel<NT, 1, fmt, true>, lp, x, mul, eps, dst, act, (int) K, stride, 1, pf);
    } else {
        ggml_cuda_kernel_launch(amp_act_kernel<NT, 2, fmt, true>, lp, x, mul, eps, dst, act, (int) K, stride, 1, pf);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_quantize(const float * x, char * act, ggml_cuda_amp_fmt fmt, int64_t K, int64_t n, cudaStream_t stream) {
    GGML_ASSERT(K % (fmt == GGML_CUDA_AMP_FMT_NONE || fmt == GGML_CUDA_AMP_FMT_F32 || fmt == GGML_CUDA_AMP_FMT_IQ32 || fmt == GGML_CUDA_AMP_FMT_B32 ? 32 : 128) == 0);
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_K64: amp_act_launch_quant<GGML_CUDA_AMP_FMT_K64>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B34: amp_act_launch_quant<GGML_CUDA_AMP_FMT_B34>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32: amp_act_launch_quant<GGML_CUDA_AMP_FMT_IQ32>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_act_launch_quant<GGML_CUDA_AMP_FMT_N18_LH>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_act_launch_quant<GGML_CUDA_AMP_FMT_N18_IL>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K128: amp_act_launch_quant<GGML_CUDA_AMP_FMT_K128>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B32: amp_act_launch_quant<GGML_CUDA_AMP_FMT_B32>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_F32: amp_act_launch_quant<GGML_CUDA_AMP_FMT_F32>(x, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_F16: ggml_cuda_amp_mq8_quantize(x, act, ggml_cuda_amp_act_bytes(fmt, K), K, n, stream); break;
        default: GGML_ABORT("amp-act: no layout");
    }
}

bool ggml_cuda_amp_norm_fits(int64_t K, ggml_cuda_amp_fmt fmt) {
    return K % (fmt == GGML_CUDA_AMP_FMT_NONE || fmt == GGML_CUDA_AMP_FMT_F32 || fmt == GGML_CUDA_AMP_FMT_IQ32 || fmt == GGML_CUDA_AMP_FMT_B32 ? 32 : 128) == 0 && K <= 8*1024;
}

void ggml_cuda_amp_norm_quantize(const float * x, const float * mul, float eps, float * dst, char * act, ggml_cuda_amp_fmt fmt,
                                 int64_t K, int64_t n, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_amp_norm_fits(K, fmt));
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_NONE: amp_act_launch_norm<GGML_CUDA_AMP_FMT_NONE>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K64:  amp_act_launch_norm<GGML_CUDA_AMP_FMT_K64 >(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B34:  amp_act_launch_norm<GGML_CUDA_AMP_FMT_B34 >(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32: amp_act_launch_norm<GGML_CUDA_AMP_FMT_IQ32>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_act_launch_norm<GGML_CUDA_AMP_FMT_N18_LH>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_act_launch_norm<GGML_CUDA_AMP_FMT_N18_IL>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K128: amp_act_launch_norm<GGML_CUDA_AMP_FMT_K128>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B32: amp_act_launch_norm<GGML_CUDA_AMP_FMT_B32>(x, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_F32: amp_act_launch_norm<GGML_CUDA_AMP_FMT_F32>(x, mul, eps, dst, act, K, n, stream); break;
        default: GGML_ABORT("amp-act: no layout");
    }
}

// amp_act_kernel with the sum in front: the row is complete in registers before the norm writes any of it
template <int NT, int VPT, int fmt>
__launch_bounds__(NT, 1)
static __global__ void amp_sum_norm_kernel(const float * a, const float * b, float * sum, const float * __restrict__ mul, const float eps, float * dst, char * act,
                                           const int K, const size_t act_stride, const ggml_cuda_amp_pf pf) {
    __shared__ float part[NT/32];
    const int tid = threadIdx.x, lane = tid % 32;
    if (blockIdx.x > 0) {
        amp_pf_line(pf, ((blockIdx.x - 1)*gridDim.y + blockIdx.y)*NT + tid);
        return;
    }
    const int    n4 = K/4;
    const size_t at = (size_t) blockIdx.y*K;
    float4 v[VPT], m[VPT];
    float  s2 = 0.0f;
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        const int i = tid + r*NT;
        v[r] = m[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n4) {
            const float4 x = ((const float4 *) (a + at))[i];
            const float4 y = ((const float4 *) (b + at))[i];
            m[r] = ((const float4 *) mul)[i];
            v[r] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
            ((float4 *) (sum + at))[i] = v[r];
        }
    }
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        s2 += v[r].x*v[r].x + v[r].y*v[r].y + v[r].z*v[r].z + v[r].w*v[r].w;
    }
    s2 = warp_reduce_sum<32>(s2);
    if (lane == 0) {
        part[tid/32] = s2;
    }
    __syncthreads();
    s2 = warp_reduce_sum<32>(lane < NT/32 ? part[lane] : 0.0f);
    const float scale = rsqrtf(s2/K + eps);
#pragma unroll
    for (int r = 0; r < VPT; ++r) {
        const int i = tid + r*NT;
        v[r] = make_float4(scale*v[r].x*m[r].x, scale*v[r].y*m[r].y, scale*v[r].z*m[r].z, scale*v[r].w*m[r].w);
        if (i < n4) {
            ((float4 *) (dst + at))[i] = v[r];
        }
        if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
            amp_act_store<fmt>(v[r], i, i < n4, act + blockIdx.y*act_stride, K);
        }
    }
}

template <int fmt>
static void amp_sum_norm_launch(const float * a, const float * b, float * sum, const float * mul, float eps, float * dst, char * act, int64_t K, int64_t n, cudaStream_t stream) {
    constexpr int NT = 1024;
    const size_t stride = ggml_cuda_amp_act_bytes((ggml_cuda_amp_fmt) fmt, K);
    const ggml_cuda_amp_pf pf = ggml_cuda_amp_pf_take();
    const ggml_cuda_kernel_launch_params lp(dim3(1 + amp_pf_blocks(pf, NT, n), n, 1), dim3(NT, 1, 1), 0, stream);
    if (K <= 4*NT) {
        ggml_cuda_kernel_launch(amp_sum_norm_kernel<NT, 1, fmt>, lp, a, b, sum, mul, eps, dst, act, (int) K, stride, pf);
    } else {
        ggml_cuda_kernel_launch(amp_sum_norm_kernel<NT, 2, fmt>, lp, a, b, sum, mul, eps, dst, act, (int) K, stride, pf);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_sum_norm_quantize(const float * a, const float * b, float * sum, const float * mul, float eps, float * dst, char * act, ggml_cuda_amp_fmt fmt,
                                     int64_t K, int64_t n, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_amp_norm_fits(K, fmt));
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_K64:    amp_sum_norm_launch<GGML_CUDA_AMP_FMT_K64   >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B34:    amp_sum_norm_launch<GGML_CUDA_AMP_FMT_B34   >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32:   amp_sum_norm_launch<GGML_CUDA_AMP_FMT_IQ32  >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_sum_norm_launch<GGML_CUDA_AMP_FMT_N18_LH>(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_sum_norm_launch<GGML_CUDA_AMP_FMT_N18_IL>(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_K128:   amp_sum_norm_launch<GGML_CUDA_AMP_FMT_K128  >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_B32:    amp_sum_norm_launch<GGML_CUDA_AMP_FMT_B32   >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_F32:    amp_sum_norm_launch<GGML_CUDA_AMP_FMT_F32   >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        case GGML_CUDA_AMP_FMT_NONE:   amp_sum_norm_launch<GGML_CUDA_AMP_FMT_NONE  >(a, b, sum, mul, eps, dst, act, K, n, stream); break;
        default: GGML_ABORT("amp-act: no layout");
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SUM_NORM] a layer's sum in the launch of the norm behind it (first: %d row(s) of %d); GGML_CUDA_AMP_SUM_NORM=0 turns it off\n", (int) n, (int) K);
    }
}
