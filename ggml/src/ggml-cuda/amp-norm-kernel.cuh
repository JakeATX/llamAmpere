#pragma once
// Kernel of amp-norm.cu (also built by the lane's microbench).
#include "amp-act-kernel.cuh"

static constexpr int AMP_NORM_NT = 256; // threads per block, four values each

struct amp_norm_args {
    // the end of the layer before, POST only: h = (o normed * post_gamma + res) * scale
    const float * o;
    const float * post_gamma;
    float         post_eps;
    const float * res;
    const float * scale;      // one value, or nullptr
    float *       h;
    // dst = x normed * gamma, x = h if POST; act = its activation
    const float * x;
    const float * gamma;
    float         eps;
    float *       dst;
    char *        act;
    size_t        act_stride;
    uint32_t *    meet;       // two counters per row, or nullptr: no output lies on an input
    int           K;
    int           nb;         // blocks per row
    ggml_cuda_amp_pf pf;
};

// Block b of a row writes values 1024*b .. of it. The norm needs the sum over the row: every block reads all of it (V*4 values per thread), which is cheap next to
// scaling, rounding and storing. The sums are those of the kernels before, bit by bit: amp_act_norm with 1024 threads of four values, and rms_norm_f32<1024> with
// one value per thread for the norm of the layer before. If an output lies on an input, all blocks of a row meet before they store.
template <int V, int fmt, bool POST>
__launch_bounds__(AMP_NORM_NT)
static __global__ void amp_norm_kernel(const amp_norm_args a) {
    constexpr int NT = AMP_NORM_NT;
    const int tid = threadIdx.x;
    const int own = blockIdx.x;
    if (own >= a.nb) {
        amp_pf_line(a.pf, ((own - a.nb)*gridDim.y + blockIdx.y)*NT + tid);
        return;
    }
    const int    lane = tid % 32, warp = tid / 32;
    const int    n4   = a.K/4;
    const size_t row  = blockIdx.y;
    const int    i0   = own*NT + tid;
    const bool   ok   = i0 < n4;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __shared__ float s0[32], s1[32];
    float4 v[V];
    const float4 * in = (const float4 *) (POST ? a.o : a.x) + row*n4;
#pragma unroll
    for (int k = 0; k < V; ++k) {
        const int i = tid + k*NT;
        v[k] = i < n4 ? in[i] : zero;
    }
    const float4 m = ok ? ((const float4 *) a.gamma)[i0] : zero;
    if constexpr (POST) {
        float4 g[V], r[V];
        const float4 * res = (const float4 *) a.res + row*n4;
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int i = tid + k*NT;
            g[k] = i < n4 ? ((const float4 *) a.post_gamma)[i] : zero;
            r[k] = i < n4 ? res[i] : zero;
        }
        const float c = a.scale ? *a.scale : 1.0f;
        // thread 4*tid + e of the 1,024 added up values 4*tid + e + 1024*k
        float4 t = zero;
#pragma unroll
        for (int k = 0; k < V; ++k) {
            t.x += v[k].x*v[k].x;
            t.y += v[k].y*v[k].y;
            t.z += v[k].z*v[k].z;
            t.w += v[k].w*v[k].w;
        }
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) { // its lane bits 16, 8 and 4 are bits 4, 2 and 1 of the lane here
            t.x += __shfl_xor_sync(0xffffffffu, t.x, d);
            t.y += __shfl_xor_sync(0xffffffffu, t.y, d);
            t.z += __shfl_xor_sync(0xffffffffu, t.z, d);
            t.w += __shfl_xor_sync(0xffffffffu, t.w, d);
        }
        if (tid % 8 == 0) {
            s0[tid/8] = (t.x + t.z) + (t.y + t.w);
        }
        __syncthreads();
        const float f = rsqrtf(warp_reduce_sum<32>(s0[lane])/a.K + a.post_eps);
#pragma unroll
        for (int k = 0; k < V; ++k) {
            v[k].x = (f*v[k].x*g[k].x + r[k].x)*c;
            v[k].y = (f*v[k].y*g[k].y + r[k].y)*c;
            v[k].z = (f*v[k].z*g[k].z + r[k].z)*c;
            v[k].w = (f*v[k].w*g[k].w + r[k].w)*c;
        }
    }
    // thread tid + 256*j of the 1,024 added up groups of four tid + 256*(j + 4*k)
    float p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int k = 0; k < V; ++k) {
        p[k & 3] += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = j < V ? warp_reduce_sum<32>(p[j]) : 0.0f;
        if (lane == 0) {
            s1[8*j + warp] = t;
        }
    }
    __syncthreads();
    const float f = rsqrtf(warp_reduce_sum<32>(s1[lane])/a.K + a.eps);
    float4 h = v[0];
#pragma unroll
    for (int k = 1; k < V; ++k) {
        if (k == own) {
            h = v[k];
        }
    }
    const float4 y = make_float4(f*h.x*m.x, f*h.y*m.y, f*h.z*m.z, f*h.w*m.w);
    if constexpr (fmt == GGML_CUDA_AMP_FMT_F16) { // as amp_mq8_act_kernel: halves with a power of two per 256 values, here those of two warps
        __shared__ uint32_t top[8];
        uint32_t t = max(max(__float_as_uint(y.x) & 0x7FFFFFFFu, __float_as_uint(y.y) & 0x7FFFFFFFu), max(__float_as_uint(y.z) & 0x7FFFFFFFu, __float_as_uint(y.w) & 0x7FFFFFFFu));
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            t = max(t, __shfl_xor_sync(0xffffffffu, t, d));
        }
        if (lane == 0) {
            top[warp] = t;
        }
        __syncthreads();
        const uint32_t e = max(max(top[warp & ~1], top[warp | 1]) >> 23, 20u);
        const float    c = __uint_as_float((264u - e) << 23);
        const half2    p0 = __float22half2_rn(make_float2(y.x*c, y.y*c)), p1 = __float22half2_rn(make_float2(y.z*c, y.w*c));
        char * o = a.act + row*a.act_stride;
        if (ok) {
            ((uint2 *) o)[i0] = make_uint2(*(const uint32_t *) &p0, *(const uint32_t *) &p1);
            if (tid % 64 == 0) {
                ((float *) (o + (size_t) a.K*sizeof(half)))[i0/64] = __uint_as_float((e - 10u) << 23);
            }
        }
    } else if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
        amp_act_store<fmt>(y, i0, ok, a.act + row*a.act_stride, a.K);
    }
    if (a.meet) {
        // every value this block reads has gone into the sums above
        __syncthreads();
        if (tid == 0) {
            volatile uint32_t * here = a.meet + 2*row;
            atomicAdd(a.meet + 2*row, 1u);
            while (*here < (uint32_t) a.nb) {
            }
        }
        __syncthreads();
    }
    if (ok) {
        if constexpr (POST) {
            ((float4 *) a.h)[row*n4 + i0] = h;
        }
        ((float4 *) a.dst)[row*n4 + i0] = y;
    }
    if (a.meet && tid == 0) {
        // the last one to leave clears the first counter, the second wraps to zero by itself
        if (atomicInc(a.meet + 2*row + 1, (uint32_t) a.nb - 1) == (uint32_t) a.nb - 1) {
            a.meet[2*row] = 0;
        }
    }
}
