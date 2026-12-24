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

template <int T, int W>
__launch_bounds__(32*W) static __global__ void amp_q8s_kernel(const q8a16_args a, const int nb) {
    const uint32_t b = blockIdx.x;
    int k = 0;
    uint32_t first = 0;
    while (k < a.n - 1 && b >= a.blk_end[k]) {
        first = a.blk_end[k];
        ++k;
    }
    const int row = (int) (b - first), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b0 = lane >> 2, ni = nb >> 3;
    const char *     r   = a.vx[k] + (int64_t) row*a.srow[k];
    const uint2 *    q8  = (const uint2 *) r + lane;
    const uint32_t * d32 = (const uint32_t *) (r + (size_t) nb*QK8_0);
    const float *    x   = a.x[k] + (int64_t) b0*QK8_0 + (lane & 3)*8;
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
                q8p_step_rows<1, T>(wv, dv, x + (int64_t) s*256, a.sx[k], av);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[t] = av[0][t];
                }
            }
        }
    }
    __shared__ float part[W][T];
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
    if (warp == 0 && lane < T) {
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < W; ++i) {
            v += part[i][lane];
        }
        a.dst[k][row + (int64_t) lane*a.sd[k]] = v;
    }
}
