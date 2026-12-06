#pragma once

// Order-stable FP32-SIMT exact loop-gate variant for GGML_CUDA_INK_LG_TC_EXACT=1.
// Matches stock k_loop_gate_down/apply (loop-gate.cu) and k_ink_lg_down/apply (inkglue.cu)
// bit-for-bit (CHUNKS=8, stride-32 lane order, FP32 accumulation, 32-lane warp_reduce_sum)
// while keeping compile-time T specialization and coalesced 16-row SMEM-transposed epilogue.

#include "common.cuh"
#include "convert.cuh"
#include "inkglue.cuh"

#include <atomic>
#include <cstdlib>
#include <cuda_bf16.h>

namespace inklg_tc_exact {

constexpr int LGEX_CHUNKS      = 8;
constexpr int LGEX_DOWN_WARPS  = 4;
constexpr int LGEX_APPLY_WARPS = 4;
constexpr int LGEX_MAX_R       = 128;

struct lgtc_exact_args {
    const char * x[INK_MULTI_MAX];
    const char * m[INK_MULTI_MAX];
    int64_t      x_nb1[INK_MULTI_MAX];
    int64_t      m_nb1[INK_MULTI_MAX];
    const void * down[INK_MULTI_MAX];
    const void * gain[INK_MULTI_MAX];
    const void * forget[INK_MULTI_MAX];
    float      * dst[INK_MULTI_MAX];
    float        eps[INK_MULTI_MAX];
};

static bool enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_INK_LG_TC_EXACT");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

template <int RB, int T_VAL>
static __global__ void __launch_bounds__(LGEX_DOWN_WARPS * WARP_SIZE, 4)
k_ink_lg_exact_down(const lgtc_exact_args a, float * __restrict__ part_all, const int n, const int R) {
#ifdef AMPERE_MMA_AVAILABLE
    const int g    = blockIdx.z;
    const int r0   = blockIdx.x * RB;
    const int c    = blockIdx.y * LGEX_DOWN_WARPS + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int half = c / LGEX_CHUNKS;
    const int cl   = (n + LGEX_CHUNKS - 1) / LGEX_CHUNKS;
    const int i0   = (c % LGEX_CHUNKS) * cl;
    const int i1   = min(n, i0 + cl);

    const char *  src = half ? a.m[g] : a.x[g];
    const int64_t nb1 = half ? a.m_nb1[g] : a.x_nb1[g];
    const nv_bfloat16 * w = reinterpret_cast<const nv_bfloat16 *>(a.down[g]) + (int64_t) r0 * 2 * n + half * n;

    float d[RB][T_VAL];
    float ss[T_VAL];
#pragma unroll
    for (int t = 0; t < T_VAL; ++t) {
        ss[t] = 0.0f;
#pragma unroll
        for (int b = 0; b < RB; ++b) {
            d[b][t] = 0.0f;
        }
    }
#pragma unroll 4
    for (int i = i0 + lane; i < i1; i += WARP_SIZE) {
        float wi[RB];
#pragma unroll
        for (int b = 0; b < RB; ++b) {
            wi[b] = r0 + b < R ? ggml_cuda_cast<float>(w[(int64_t) b * 2 * n + i]) : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < T_VAL; ++t) {
            const float v = reinterpret_cast<const float *>(src + (int64_t) t * nb1)[i];
#pragma unroll
            for (int b = 0; b < RB; ++b) {
                d[b][t] += wi[b] * v;
            }
            ss[t] += v * v;
        }
    }
    float * part = part_all + (int64_t) g * T_VAL * 2 * LGEX_CHUNKS * (R + 1);
#pragma unroll
    for (int t = 0; t < T_VAL; ++t) {
        if (r0 == 0) {
            ss[t] = warp_reduce_sum(ss[t]);
        }
        float * p = part + ((int64_t) t * 2 * LGEX_CHUNKS + c) * (R + 1);
#pragma unroll
        for (int b = 0; b < RB; ++b) {
            d[b][t] = warp_reduce_sum(d[b][t]);
            if (lane == 0 && r0 + b < R) {
                p[r0 + b] = d[b][t];
            }
        }
        if (lane == 0 && r0 == 0) {
            p[R] = ss[t];
        }
    }
#else
    GGML_UNUSED_VARS(a, part_all, n, R);
    NO_DEVICE_CODE;
#endif
}

template <int T_VAL>
static __global__ void __launch_bounds__(LGEX_APPLY_WARPS * WARP_SIZE, 4)
k_ink_lg_exact_apply(const lgtc_exact_args a, const float * __restrict__ part_all, const int n, const int R) {
#ifdef AMPERE_MMA_AVAILABLE
    const int g = blockIdx.y;
    const float * __restrict__ part = part_all + (int64_t) g * T_VAL * 2 * LGEX_CHUNKS * (R + 1);
    const float eps = a.eps[g];

    __shared__ float gs[T_VAL * LGEX_MAX_R];
    __shared__ float rs[2 * T_VAL];
    __shared__ float s_ag[LGEX_APPLY_WARPS][T_VAL][17];
    __shared__ float s_af[LGEX_APPLY_WARPS][T_VAL][17];

    for (int j = threadIdx.x; j < 2 * T_VAL; j += blockDim.x) {
        const float * p = part + ((int64_t) (j / 2) * 2 * LGEX_CHUNKS + (j % 2) * LGEX_CHUNKS) * (R + 1);
        float s = 0.0f;
        for (int c = 0; c < LGEX_CHUNKS; ++c) {
            s += p[c * (R + 1) + R];
        }
        rs[j] = rsqrtf(s / n + eps);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < T_VAL * R; j += blockDim.x) {
        const int t = j / R;
        const int r = j % R;
        const float * p = part + (int64_t) t * 2 * LGEX_CHUNKS * (R + 1) + r;
        float gx = 0.0f;
        float gm = 0.0f;
        for (int c = 0; c < LGEX_CHUNKS; ++c) {
            gx += p[c * (R + 1)];
            gm += p[(LGEX_CHUNKS + c) * (R + 1)];
        }
        gs[t * R + r] = rs[2 * t] * gx + rs[2 * t + 1] * gm;
    }
    __syncthreads();

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int i0   = (blockIdx.x * LGEX_APPLY_WARPS + warp) * 16;
    if (i0 >= n) {
        return;
    }
    const nv_bfloat16 * gain   = reinterpret_cast<const nv_bfloat16 *>(a.gain[g]);
    const nv_bfloat16 * forget = reinterpret_cast<const nv_bfloat16 *>(a.forget[g]);

    for (int k = 0; k < 16; ++k) {
        const int i = i0 + k;
        if (i >= n) {
            break;
        }
        float ag[T_VAL];
        float af[T_VAL];
#pragma unroll
        for (int t = 0; t < T_VAL; ++t) {
            ag[t] = 0.0f;
            af[t] = 0.0f;
        }
        const nv_bfloat16 * wg = gain   + (int64_t) i * R;
        const nv_bfloat16 * wf = forget + (int64_t) i * R;
        for (int r = lane; r < R; r += WARP_SIZE) {
            const float av = ggml_cuda_cast<float>(wg[r]);
            const float bv = ggml_cuda_cast<float>(wf[r]);
#pragma unroll
            for (int t = 0; t < T_VAL; ++t) {
                ag[t] += av * gs[t * R + r];
                af[t] += bv * gs[t * R + r];
            }
        }
#pragma unroll
        for (int t = 0; t < T_VAL; ++t) {
            ag[t] = warp_reduce_sum(ag[t]);
            af[t] = warp_reduce_sum(af[t]);
            if (lane == 0) {
                s_ag[warp][t][k] = ag[t];
                s_af[warp][t][k] = af[t];
            }
        }
    }
    __syncwarp();

    const int half_w = lane >> 4;
    const int row_l  = lane & 15;
    const int row    = i0 + row_l;
    if (row < n) {
        const char * x_base = a.x[g];
        const char * m_base = a.m[g];
        const int64_t x_nb1 = a.x_nb1[g];
        const int64_t m_nb1 = a.m_nb1[g];
        float * dst = a.dst[g];
        for (int t = half_w; t < T_VAL; t += 2) {
            const float xi = reinterpret_cast<const float *>(x_base + (int64_t) t * x_nb1)[row];
            const float mi = reinterpret_cast<const float *>(m_base + (int64_t) t * m_nb1)[row];
            const float fv = s_af[warp][t][row_l];
            const float gv = s_ag[warp][t][row_l];
            dst[(int64_t) t * n + row] = (xi - tanhf(fv) * xi) + tanhf(gv) * mi;
        }
    }
#else
    GGML_UNUSED_VARS(a, part_all, n, R);
    NO_DEVICE_CODE;
#endif
}

template <int T_VAL>
static void launch_t(ggml_backend_cuda_context & ctx, const lgtc_exact_args & a, int G, int n, int R) {
    constexpr int RB = 4;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) G * T_VAL * 2 * LGEX_CHUNKS * (R + 1));
    cudaStream_t stream = ctx.stream();
    k_ink_lg_exact_down<RB, T_VAL><<<dim3((R + RB - 1) / RB, 2 * LGEX_CHUNKS / LGEX_DOWN_WARPS, G),
        LGEX_DOWN_WARPS * WARP_SIZE, 0, stream>>>(a, part.get(), n, R);
    k_ink_lg_exact_apply<T_VAL><<<dim3((n + 16 * LGEX_APPLY_WARPS - 1) / (16 * LGEX_APPLY_WARPS), G, 1),
        LGEX_APPLY_WARPS * WARP_SIZE, 0, stream>>>(a, part.get(), n, R);
    CUDA_CHECK(cudaGetLastError());
}

static void launch(ggml_backend_cuda_context & ctx, const lgtc_exact_args & a, int G, int n, int R, int T) {
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_CUDA_INK_LG_TC_EXACT: k_ink_lg_exact first launch T=%d G=%d n=%d R=%d\n",
            T, G, n, R);
    }
    switch (T) {
        case 1: launch_t<1>(ctx, a, G, n, R); break;
        case 2: launch_t<2>(ctx, a, G, n, R); break;
        case 3: launch_t<3>(ctx, a, G, n, R); break;
        case 4: launch_t<4>(ctx, a, G, n, R); break;
        case 5: launch_t<5>(ctx, a, G, n, R); break;
        case 6: launch_t<6>(ctx, a, G, n, R); break;
        case 7: launch_t<7>(ctx, a, G, n, R); break;
        default: launch_t<8>(ctx, a, G, n, R); break;
    }
}

} // namespace inklg_tc_exact
