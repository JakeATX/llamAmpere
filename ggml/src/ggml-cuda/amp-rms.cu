// see amp-rms.cuh
#include "amp-rms.cuh"
#include "amp-norm-kernel.cuh"
#include "ggml-defaults.h"
#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>

template <int V, bool MUL, bool ADD, bool FACTOR>
__launch_bounds__(AMP_NORM_NT)
static __global__ void amp_rms_kernel(const ggml_cuda_amp_rms_args a) {
    const int    n4  = a.K/4;
    const size_t row = blockIdx.x;
    __shared__ float s[32];
    float4 v[V], m[V], r[V];
    amp_norm_read(v, a.x + row*a.x_stride, n4);
    if constexpr (MUL) {
        amp_norm_read(m, a.mul + row*a.mul_stride, n4);
    }
    if constexpr (ADD) {
        amp_norm_read(r, a.add + row*a.add_stride, n4);
    }
    amp_norm_squares(v, s);
    __syncthreads(); // dst may be x: every value of the row has been read here
    const float f = rsqrtf(warp_reduce_sum<32>(s[threadIdx.x % 32])/a.K + a.eps);
    float4 * dst = (float4 *) (a.dst + row*a.K);
#pragma unroll
    for (int k = 0; k < V; ++k) {
        const int i = threadIdx.x + k*AMP_NORM_NT;
        float4 y = make_float4(f*v[k].x, f*v[k].y, f*v[k].z, f*v[k].w);
        if constexpr (ADD) {
            y = make_float4(y.x*m[k].x + r[k].x, y.y*m[k].y + r[k].y, y.z*m[k].z + r[k].z, y.w*m[k].w + r[k].w);
        } else if constexpr (MUL) {
            y = make_float4(y.x*m[k].x, y.y*m[k].y, y.z*m[k].z, y.w*m[k].w);
        } else if constexpr (FACTOR) {
            y = make_float4(a.factor*y.x, a.factor*y.y, a.factor*y.z, a.factor*y.w);
        }
        if (i < n4) {
            dst[i] = y;
        }
    }
}

bool ggml_cuda_amp_rms_takes(const int64_t K) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(K);
    return false;
#else
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_RMS");
        return e && *e ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    if (!on || K < 1024 || K > 8*1024 || K % 4 != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE;
#endif
}

template <bool MUL, bool ADD, bool FACTOR>
static void amp_rms_launch(const ggml_cuda_amp_rms_args & a, const int64_t rows, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((uint32_t) rows, 1, 1), dim3(AMP_NORM_NT, 1, 1), 0, stream);
    switch ((a.K + 4*AMP_NORM_NT - 1)/(4*AMP_NORM_NT)) {
        case 1:  ggml_cuda_kernel_launch(amp_rms_kernel<1, MUL, ADD, FACTOR>, lp, a); break;
        case 2:  ggml_cuda_kernel_launch(amp_rms_kernel<2, MUL, ADD, FACTOR>, lp, a); break;
        case 3:  ggml_cuda_kernel_launch(amp_rms_kernel<3, MUL, ADD, FACTOR>, lp, a); break;
        case 4:  ggml_cuda_kernel_launch(amp_rms_kernel<4, MUL, ADD, FACTOR>, lp, a); break;
        case 5:
        case 6:  ggml_cuda_kernel_launch(amp_rms_kernel<6, MUL, ADD, FACTOR>, lp, a); break;
        default: ggml_cuda_kernel_launch(amp_rms_kernel<8, MUL, ADD, FACTOR>, lp, a); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_rms(const ggml_cuda_amp_rms_args & a, const int64_t rows, const bool with_factor, cudaStream_t stream) {
    GGML_ASSERT(rows > 0 && a.K >= 1024 && a.K <= 8*1024 && a.K % 4 == 0 && (a.mul || !a.add) && !(a.mul && with_factor));
    if (a.add) {
        amp_rms_launch<true, true, false>(a, rows, stream);
    } else if (a.mul) {
        amp_rms_launch<true, false, false>(a, rows, stream);
    } else if (with_factor) {
        amp_rms_launch<false, false, true>(a, rows, stream);
    } else {
        amp_rms_launch<false, false, false>(a, rows, stream);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_RMS] norms of long rows read four values at a time (first: %lld row(s) of %d); GGML_CUDA_AMP_RMS=0 turns it off\n", (long long) rows, a.K);
    }
}
