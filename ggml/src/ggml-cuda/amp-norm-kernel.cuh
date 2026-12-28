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
    // PRE only: o is not read but made here, o = o2 normed * o2_gamma + o1 normed * o1_gamma (the two halves of a layer with experts beside a dense net)
    const float * o1;
    const float * o1_gamma;
    const float * o2;
    const float * o2_gamma;
    float         o1_eps;
    float         o2_eps;
    float         factor;     // of the last norm, ahead of gamma: 1 if there is none
};

// Sum of the squares of a row of which this thread has the values 4*(tid + 256*k) .., in the order of rms_norm_f32<1024> with one value per thread: its thread
// 4*tid + e added up the values 4*tid + e + 1024*k. to: 32 floats of shared memory; the caller syncs and sums them up over a warp
template <int V>
static __device__ __forceinline__ void amp_norm_squares(const float4 (&v)[V], float * to) {
    const int tid = threadIdx.x;
    float4 t = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        to[tid/8] = (t.x + t.z) + (t.y + t.w);
    }
}

template <int V>
static __device__ __forceinline__ void amp_norm_read(float4 (&v)[V], const float * from, const int n4) {
#pragma unroll
    for (int k = 0; k < V; ++k) {
        const int i = threadIdx.x + k*AMP_NORM_NT;
        v[k] = i < n4 ? ((const float4 *) from)[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// The same sum in the order of amp_act_norm with 1,024 threads of four values: thread tid + 256*j of them added up groups of four tid + 256*(j + 4*k)
template <int V>
static __device__ __forceinline__ void amp_norm_squares_act(const float4 (&v)[V], float * to) {
    float p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int k = 0; k < V; ++k) {
        p[k & 3] += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = j < V ? warp_reduce_sum<32>(p[j]) : 0.0f;
        if (threadIdx.x % 32 == 0) {
            to[8*j + threadIdx.x/32] = t;
        }
    }
}

// The activation of amp-mq8 (amp_mq8_act_kernel): halves with a power of two per 256 values, here those of two warps. i0: this thread's group of four, top: 8 words
static __device__ __forceinline__ void amp_norm_store_f16(const float4 & y, const int i0, const bool ok, char * o, const int K, uint32_t * top) {
    const int tid = threadIdx.x, warp = tid/32;
    uint32_t t = max(max(__float_as_uint(y.x) & 0x7FFFFFFFu, __float_as_uint(y.y) & 0x7FFFFFFFu), max(__float_as_uint(y.z) & 0x7FFFFFFFu, __float_as_uint(y.w) & 0x7FFFFFFFu));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        t = max(t, __shfl_xor_sync(0xffffffffu, t, d));
    }
    if (tid % 32 == 0) {
        top[warp] = t;
    }
    __syncthreads();
    const uint32_t e = max(max(top[warp & ~1], top[warp | 1]) >> 23, 20u);
    const float    c = __uint_as_float((264u - e) << 23);
    const half2    p0 = __float22half2_rn(make_float2(y.x*c, y.y*c)), p1 = __float22half2_rn(make_float2(y.z*c, y.w*c));
    if (ok) {
        ((uint2 *) o)[i0] = make_uint2(*(const uint32_t *) &p0, *(const uint32_t *) &p1);
        if (tid % 64 == 0) {
            ((float *) (o + (size_t) K*sizeof(half)))[i0/64] = __uint_as_float((e - 10u) << 23);
        }
    }
}

// All blocks of a row wait here for each other if an output lies on an input: every value this block reads has gone into its sums. tid 0 of each calls _leave at the end
static __device__ __forceinline__ void amp_norm_meet(uint32_t * meet, const int nb) {
    if (meet) {
        __syncthreads();
        if (threadIdx.x == 0) {
            volatile uint32_t * here = meet;
            atomicAdd(meet, 1u);
            while (*here < (uint32_t) nb) {
            }
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void amp_norm_leave(uint32_t * meet, const int nb) {
    // the last one to leave clears the first counter, the second wraps to zero by itself
    if (meet && threadIdx.x == 0 && atomicInc(meet + 1, (uint32_t) nb - 1) == (uint32_t) nb - 1) {
        meet[0] = 0;
    }
}

// v = h, the end of the layer before, h = (o normed * post_gamma + res) * scale; PRE: o is made of two normed halves. s0, s1: 32 floats each, free again afterwards
template <int V, bool PRE>
static __device__ __forceinline__ void amp_norm_layer_end(const amp_norm_args & a, const size_t row, const int n4, float4 (&v)[V], float * s0, float * s1) {
    const int lane = threadIdx.x % 32;
    if constexpr (PRE) {
        float4 u[V], gu[V], gv[V];
        amp_norm_read(u,  a.o1 + row*a.K, n4);
        amp_norm_read(v,  a.o2 + row*a.K, n4);
        amp_norm_read(gu, a.o1_gamma,     n4);
        amp_norm_read(gv, a.o2_gamma,     n4);
        amp_norm_squares(u, s0);
        amp_norm_squares(v, s1);
        __syncthreads();
        const float fu = rsqrtf(warp_reduce_sum<32>(s0[lane])/a.K + a.o1_eps);
        const float fv = rsqrtf(warp_reduce_sum<32>(s1[lane])/a.K + a.o2_eps);
#pragma unroll
        for (int k = 0; k < V; ++k) {
            v[k].x = fv*v[k].x*gv[k].x + fu*u[k].x*gu[k].x;
            v[k].y = fv*v[k].y*gv[k].y + fu*u[k].y*gu[k].y;
            v[k].z = fv*v[k].z*gv[k].z + fu*u[k].z*gu[k].z;
            v[k].w = fv*v[k].w*gv[k].w + fu*u[k].w*gu[k].w;
        }
        __syncthreads(); // both arrays are used again
    } else {
        amp_norm_read(v, a.o + row*a.K, n4);
    }
    float4 g[V], r[V];
    amp_norm_read(g, a.post_gamma,    n4);
    amp_norm_read(r, a.res + row*a.K, n4);
    const float c = a.scale ? *a.scale : 1.0f;
    amp_norm_squares(v, s0);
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

// Block b of a row writes values 1024*b .. of it. The norm needs the sum over the row: every block reads all of it (V*4 values per thread), which is cheap next to
// scaling, rounding and storing. The sums are those of the kernels before, bit by bit: rms_norm_f32<1024> with one value per thread for the norms of the layer
// before and where no 8-bit activation is written, else amp_act_norm with 1024 threads of four values. If an output lies on an input, all blocks of a row meet before they store.
template <int V, int fmt, bool POST, bool PRE>
__launch_bounds__(AMP_NORM_NT)
static __global__ void amp_norm_kernel(const amp_norm_args a) {
    constexpr int NT = AMP_NORM_NT;
    const int tid = threadIdx.x;
    const int own = blockIdx.x;
    if (own >= a.nb) {
        amp_pf_line(a.pf, ((own - a.nb)*gridDim.y + blockIdx.y)*NT + tid);
        return;
    }
    const int    lane = tid % 32;
    const int    n4   = a.K/4;
    const size_t row  = blockIdx.y;
    const int    i0   = own*NT + tid;
    const bool   ok   = i0 < n4;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __shared__ float s0[32], s1[32];
    float4 v[V];
    const float4 m = ok ? ((const float4 *) a.gamma)[i0] : zero;
    if constexpr (POST) {
        amp_norm_layer_end<V, PRE>(a, row, n4, v, s0, s1);
    } else {
        amp_norm_read(v, a.x + row*a.K, n4);
    }
    if constexpr (fmt == GGML_CUDA_AMP_FMT_NONE || fmt == GGML_CUDA_AMP_FMT_F32 || fmt == GGML_CUDA_AMP_FMT_F16) { // rms_norm_f32<1024> was there before
        amp_norm_squares(v, s1);
    } else {
        amp_norm_squares_act(v, s1);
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
    const float  q = a.factor;
    const float4 y = make_float4(q*(f*h.x)*m.x, q*(f*h.y)*m.y, q*(f*h.z)*m.z, q*(f*h.w)*m.w);
    if constexpr (fmt == GGML_CUDA_AMP_FMT_F16) {
        __shared__ uint32_t top[8];
        amp_norm_store_f16(y, i0, ok, a.act + row*a.act_stride, a.K, top);
    } else if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
        amp_act_store<fmt>(y, i0, ok, a.act + row*a.act_stride, a.K);
    }
    uint32_t * meet = a.meet ? a.meet + 2*row : nullptr;
    amp_norm_meet(meet, a.nb);
    if (ok) {
        if constexpr (POST) {
            ((float4 *) a.h)[row*n4 + i0] = h;
        }
        ((float4 *) a.dst)[row*n4 + i0] = y;
    }
    amp_norm_leave(meet, a.nb);
}

// amp_norm_kernel behind a layer whose output is normed for R readers: every row has its own weights, factor and form of the activation
struct amp_norm_out {
    const float * gamma;
    float *       dst;
    char *        act;
    size_t        act_stride;
    float         eps;
    float         factor;
    int           fmt;
};

struct amp_norm_outs_args {
    amp_norm_args a; // gamma, eps, dst, act and factor are not read
    amp_norm_out  out[3];
};

template <int V, bool PRE, int R>
__launch_bounds__(AMP_NORM_NT)
static __global__ void amp_norm_outs_kernel(const amp_norm_outs_args p) {
    constexpr int NT = AMP_NORM_NT;
    const amp_norm_args & a = p.a;
    const int tid = threadIdx.x;
    const int own = blockIdx.x;
    if (own >= a.nb) {
        amp_pf_line(a.pf, ((own - a.nb)*gridDim.y + blockIdx.y)*NT + tid);
        return;
    }
    const int    lane = tid % 32;
    const int    n4   = a.K/4;
    const size_t row  = blockIdx.y;
    const int    i0   = own*NT + tid;
    const bool   ok   = i0 < n4;
    __shared__ float    s0[32], s1[32];
    __shared__ uint32_t top[8];
    float4 m[R];
#pragma unroll
    for (int j = 0; j < R; ++j) {
        m[j] = ok ? ((const float4 *) p.out[j].gamma)[i0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float4 v[V];
    amp_norm_layer_end<V, PRE>(a, row, n4, v, s0, s1);
    __syncthreads(); // s0 is used again
    amp_norm_squares(v, s0);
    amp_norm_squares_act(v, s1);
    __syncthreads();
    const float sum_rms = warp_reduce_sum<32>(s0[lane]), sum_act = warp_reduce_sum<32>(s1[lane]);
    float4 h = v[0];
#pragma unroll
    for (int k = 1; k < V; ++k) {
        if (k == own) {
            h = v[k];
        }
    }
    float4 y[R];
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int   fmt = p.out[j].fmt;
        const bool  rms = fmt == GGML_CUDA_AMP_FMT_NONE || fmt == GGML_CUDA_AMP_FMT_F32 || fmt == GGML_CUDA_AMP_FMT_F16; // which kernel made this row before
        const float f   = rsqrtf((rms ? sum_rms : sum_act)/a.K + p.out[j].eps);
        const float q   = p.out[j].factor;
        y[j] = make_float4(q*(f*h.x)*m[j].x, q*(f*h.y)*m[j].y, q*(f*h.z)*m[j].z, q*(f*h.w)*m[j].w);
        char * act = p.out[j].act + row*p.out[j].act_stride;
        switch (fmt) {
            case GGML_CUDA_AMP_FMT_K64:    amp_act_store<GGML_CUDA_AMP_FMT_K64   >(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_B34:    amp_act_store<GGML_CUDA_AMP_FMT_B34   >(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_IQ32:   amp_act_store<GGML_CUDA_AMP_FMT_IQ32  >(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_N18_LH: amp_act_store<GGML_CUDA_AMP_FMT_N18_LH>(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_N18_IL: amp_act_store<GGML_CUDA_AMP_FMT_N18_IL>(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_K128:   amp_act_store<GGML_CUDA_AMP_FMT_K128  >(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_B32:    amp_act_store<GGML_CUDA_AMP_FMT_B32   >(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_F32:    amp_act_store<GGML_CUDA_AMP_FMT_F32   >(y[j], i0, ok, act, a.K); break;
            case GGML_CUDA_AMP_FMT_F16:
                __syncthreads(); // top may hold the exponents of the row before
                amp_norm_store_f16(y[j], i0, ok, act, a.K, top);
                __syncthreads();
                break;
            default: break;
        }
    }
    uint32_t * meet = a.meet ? a.meet + 2*row : nullptr;
    amp_norm_meet(meet, a.nb);
    if (ok) {
        ((float4 *) a.h)[row*n4 + i0] = h;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            ((float4 *) p.out[j].dst)[row*n4 + i0] = y[j];
        }
    }
    amp_norm_leave(meet, a.nb);
}
