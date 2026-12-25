#pragma once
// Q8_0 mat-vecs with few rows (planar row layout of q8p-layout.cuh, F32 activations): one row per block of W warps, which share the row's
// steps of 256 values. With one warp per row such a launch lasts as long as one warp needs to walk the whole row (21 us at 5120 values and
// 4 columns), whatever the number of rows. Same per-lane products as k_q8p_mmv.
#include "q8p-kern.cuh"

// one half of the scale plane: value block b0 of step s
static __device__ __forceinline__ float amp_q8s_scale(const uint32_t * d32, const int s, const int b0) {
    const uint32_t u = __ldcg(d32 + (s >> 3)*32 + (((s & 7) << 2) | (b0 >> 1)));
    return (b0 & 1) ? q8p_hi_half_to_float(u) : q8p_lo_half_to_float(u);
}

// row r of nb blocks times T columns of x: thread t < T gets the sum of column t (the others: nothing of use)
template <int T, int W>
static __device__ __forceinline__ float amp_q8s_row(const char * r, const float * x, const int64_t sx, const int nb, float (&part)[W][T]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b0 = lane >> 2, ni = nb >> 3;
    const uint2 *    q8  = (const uint2 *) r + lane;
    const uint32_t * d32 = (const uint32_t *) (r + (size_t) nb*QK8_0);
    x += (int64_t) b0*QK8_0 + (lane & 3)*8;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    constexpr int U = 4; // steps in flight
    for (int s0 = warp; s0 < ni; s0 += U*W) {
        uint2 w[U];
        float d[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = s0 + u*W;
            w[u] = make_uint2(0u, 0u);
            d[u] = 0.0f;
            if (s < ni) {
                w[u] = __ldcg(q8 + s*32);
                d[u] = amp_q8s_scale(d32, s, b0);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = s0 + u*W;
            if (s < ni) {
                uint2 wv[1] = { w[u] };
                float dv[1] = { d[u] };
                float av[1][T];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    av[0][t] = acc[t];
                }
                q8p_step_rows<1, T>(wv, dv, x + (int64_t) s*256, sx, av);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[t] = av[0][t];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        }
        if (lane == 0) {
            part[warp][t] = v;
        }
    }
    __syncthreads();
    float v = 0.0f;
    if (warp == 0 && lane < T) {
#pragma unroll
        for (int i = 0; i < W; ++i) {
            v += part[i][lane];
        }
    }
    return v;
}

template <int T, int W>
__launch_bounds__(32*W) static __global__ void amp_q8s_kernel(const q8a16_args a, const int nb) {
    const uint32_t b = blockIdx.x;
    int k = 0;
    uint32_t first = 0;
    while (k < a.n - 1 && b >= a.blk_end[k]) {
        first = a.blk_end[k];
        ++k;
    }
    const int row = (int) (b - first);
    __shared__ float part[W][T];
    const float v = amp_q8s_row<T, W>(a.vx[k] + (int64_t) row*a.srow[k], a.x[k], a.sx[k], nb, part);
    if (threadIdx.x < T) {
        a.dst[k][row + (int64_t) threadIdx.x*a.sd[k]] = v;
    }
}

// The two gates of a gated delta net, blocks 0 .. rows - 1: gate = softplus(sum + dt)*a, the next rows blocks: beta = sigmoid(sum)
struct amp_q8s_gates_args {
    const char *  w[2];    // alpha, beta: row r at w + r*srow
    int64_t       srow[2];
    const float * x;       // column c at x + c*sx
    int64_t       sx;
    const float * dt;
    const float * a;
    float *       dst[2];  // gate, beta [T][rows]
    int           rows, nb;
};

// keeps -use_fast_math from joining the ops: the same instructions as the separate kernels
static __device__ __forceinline__ float amp_q8s_opaque(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

template <int T, int W>
__launch_bounds__(32*W) static __global__ void amp_q8s_gates_kernel(const amp_q8s_gates_args a) {
    const int m = (int) blockIdx.x >= a.rows, row = (int) blockIdx.x - m*a.rows;
    __shared__ float part[W][T];
    float v = amp_q8s_row<T, W>(a.w[m] + (int64_t) row*a.srow[m], a.x, a.sx, a.nb, part);
    if (threadIdx.x < T) {
        v = amp_q8s_opaque(v);
        if (m) {
            v = 1.0f/(1.0f + expf(-v));
        } else {
            v = amp_q8s_opaque(v + a.dt[row]);
            v = amp_q8s_opaque(v > 20.0f ? v : logf(1.0f + expf(v)))*a.a[row];
        }
        a.dst[m][(int64_t) threadIdx.x*a.rows + row] = v;
    }
}
