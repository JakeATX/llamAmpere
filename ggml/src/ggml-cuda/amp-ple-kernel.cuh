#pragma once
// Kernel of amp-ple.cu (also built by the lane's microbench).
#include "common.cuh"
#include "amp-pf.cuh"
#include "unary.cuh"

#include <type_traits>

static constexpr int AMP_PLE_NW = 8;    // warps per block, one weight row each
static constexpr int AMP_PLE_NT = 32*AMP_PLE_NW;

struct amp_ple_args {
    const float * o;         // the row to norm, or (gamma == nullptr) the activation itself
    const float * gamma;
    const float * res;
    float *       h;         // o normed * gamma + res
    const char *  w;         // Q8_0 or F32, nrows rows of K values
    const float * v;         // the layer's part of the per-layer embedding: nrows values per token, sv floats from token to token
    float *       dst;       // gelu(w*h)*v
    float *       raw;       // outputs on their way to the last block if a result lies on an input, else nullptr
    uint32_t *    count;     // finished blocks per token, zero between launches
    int64_t       sv;
    float         eps;
    int           K;
    int           nrows;
    int           nb;        // blocks per token
    ggml_cuda_amp_pf pf;
};

// Block b of token y takes the weight rows 8*b .. 8*b + 7. Every block norms the whole row for itself, as in amp-norm-kernel.cuh, into shared memory; the weights
// are requested first and arrive meanwhile. The sum of the norm is that of rms_norm_f32<1024>, the sums of the product are those of k_q8a16 or mul_mat_vec_f, bit by bit.
// V: float4 of the row per thread. T: block_q8_0 or float
//
// mul_mat_vec_f reads an F32 row of 512*n values with 256 threads: thread t adds up the values 2*t and 2*t + 1 of every 512, the 32 sums of a warp are added in xor steps
// of 16, 8, 4, 2, 1, those of the eight warps in steps of 4, 2, 1. Here one warp has the whole row: lane l has the threads 2*m and 2*m + 1 with m = l + 32*j, j = 0 .. 3
template <int V, bool NORM, typename T>
__launch_bounds__(AMP_PLE_NT)
static __global__ void amp_ple_kernel(const amp_ple_args a) {
    constexpr int NT = AMP_PLE_NT, NS = 4*V;
    const int own = blockIdx.x, tid = threadIdx.x;
    if (own >= a.nb) {
        amp_pf_line(a.pf, ((own - a.nb)*gridDim.y + blockIdx.y)*NT + tid);
        return;
    }
    const int    lane = tid % 32, warp = tid / 32;
    const size_t tok  = blockIdx.y;
    const int    n4   = a.K/4;
    const int    ns   = a.K/256;                       // steps of eight blocks
    const int    row  = own*AMP_PLE_NW + warp;
    constexpr bool F  = std::is_same<T, float>::value;
    const char * w    = a.w + (size_t) min(row, a.nrows - 1)*(F ? a.K*sizeof(float) : (a.K/QK8_0)*sizeof(block_q8_0));

    // F32: 512 values are 128 float4, four of them for every lane
    constexpr int NF = 2*V;
    float4 wf[F ? NF : 1][4];
    if constexpr (F) {
#pragma unroll
        for (int k = 0; k < NF; ++k) {
            if (512*k < a.K) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wf[k][j] = ((const float4 *) w)[128*k + 32*j + lane];
                }
            }
        }
    }

    // Q8_0: eight weights of block lane/4 + 8*k and its scale. They start on any even byte: the two aligned words around them
    uint2    q0[NS], q1[NS];
    uint16_t d[NS];
    const int      at = (lane >> 2)*(int) sizeof(block_q8_0);
    const uint32_t sh = (uint32_t) (((uintptr_t) w + at + 2 + 8*(lane & 3)) & 7); // the same for every step: 8 blocks are 272 bytes
#pragma unroll
    for (int k = 0; k < (F ? 0 : NS); ++k) {
        if (k < ns) {
            const char * b = w + at + (size_t) k*8*sizeof(block_q8_0);
            const char * p = b + 2 + 8*(lane & 3) - sh;
            d[k]  = *(const uint16_t *) b;
            q0[k] = *(const uint2 *) p;
            q1[k] = *(const uint2 *) (p + (sh ? 8 : 0));
        }
    }

    __shared__ float4 ys[NT*V];
    float4 y[V];
    const float4 * in = (const float4 *) a.o + tok*n4;
    if constexpr (NORM) {
        __shared__ float s0[32];
        const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 g[V], r[V];
        const float4 * res = (const float4 *) a.res + tok*n4;
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int  i  = tid + k*NT;
            const bool ok = i < n4;
            y[k] = ok ? in[i] : zero;
            g[k] = ok ? ((const float4 *) a.gamma)[i] : zero;
            r[k] = ok ? res[i] : zero;
        }
        float4 t = zero; // thread 4*tid + e of 1,024 added up values 4*tid + e + 1024*k
#pragma unroll
        for (int k = 0; k < V; ++k) {
            t.x += y[k].x*y[k].x;
            t.y += y[k].y*y[k].y;
            t.z += y[k].z*y[k].z;
            t.w += y[k].w*y[k].w;
        }
#pragma unroll
        for (int l = 4; l > 0; l >>= 1) {
            t.x += __shfl_xor_sync(0xffffffffu, t.x, l);
            t.y += __shfl_xor_sync(0xffffffffu, t.y, l);
            t.z += __shfl_xor_sync(0xffffffffu, t.z, l);
            t.w += __shfl_xor_sync(0xffffffffu, t.w, l);
        }
        if (tid % 8 == 0) {
            s0[tid/8] = (t.x + t.z) + (t.y + t.w);
        }
        __syncthreads();
        const float f = rsqrtf(warp_reduce_sum<32>(s0[lane])/a.K + a.eps);
#pragma unroll
        for (int k = 0; k < V; ++k) {
            y[k].x = f*y[k].x*g[k].x + r[k].x;
            y[k].y = f*y[k].y*g[k].y + r[k].y;
            y[k].z = f*y[k].z*g[k].z + r[k].z;
            y[k].w = f*y[k].w*g[k].w + r[k].w;
            ys[tid + k*NT] = y[k];
        }
    } else {
#pragma unroll
        for (int k = 0; k < V; ++k) {
            if (tid + k*NT < n4) {
                ys[tid + k*NT] = in[tid + k*NT];
            }
        }
    }
    __syncthreads();

    float acc = 0.0f;
    if constexpr (F) {
        float2 c[4]; // of the threads 2*m (x) and 2*m + 1 (y)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[j] = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int k = 0; k < NF; ++k) {
                if (512*k < a.K) {
                    const float4 x = ys[128*k + 32*j + lane];
                    c[j].x = fmaf(wf[k][j].x, x.x, c[j].x);
                    c[j].x = fmaf(wf[k][j].y, x.y, c[j].x);
                    c[j].y = fmaf(wf[k][j].z, x.z, c[j].y);
                    c[j].y = fmaf(wf[k][j].w, x.w, c[j].y);
                }
            }
#pragma unroll
            for (int l = 8; l > 0; l >>= 1) {
                c[j].x += __shfl_xor_sync(0xffffffffu, c[j].x, l);
                c[j].y += __shfl_xor_sync(0xffffffffu, c[j].y, l);
            }
        }
        // lanes 0 .. 15 have the sums of the warps 0, 2, 4, 6, the others those of 1, 3, 5, 7
        acc  = ((c[0].x + c[0].y) + (c[2].x + c[2].y)) + ((c[1].x + c[1].y) + (c[3].x + c[3].y));
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    }
#pragma unroll
    for (int k = 0; k < (F ? 0 : NS); ++k) {
        if (k < ns) {
            const int      j  = 64*k + 8*(lane >> 2) + 2*(lane & 3);
            const float4   x0 = ys[j], x1 = ys[j + 1];
            const uint32_t s  = 8*(sh & 3);
            const uint32_t w0 = sh & 4 ? q0[k].y : q0[k].x, w1 = sh & 4 ? q1[k].x : q0[k].y, w2 = sh & 4 ? q1[k].y : q1[k].x;
            const uint32_t u0 = __funnelshift_r(w0, w1, s) ^ 0x80808080u, u1 = __funnelshift_r(w1, w2, s) ^ 0x80808080u;
            const auto val = [](const uint32_t u, const uint32_t sel) { return __uint_as_float(__byte_perm(u, 0x4B000000u, sel)) - 8388736.0f; };
            float p = val(u0, 0x7540)*x0.x;
            p = fmaf(val(u0, 0x7541), x0.y, p);
            p = fmaf(val(u0, 0x7542), x0.z, p);
            p = fmaf(val(u0, 0x7543), x0.w, p);
            p = fmaf(val(u1, 0x7540), x1.x, p);
            p = fmaf(val(u1, 0x7541), x1.y, p);
            p = fmaf(val(u1, 0x7542), x1.z, p);
            p = fmaf(val(u1, 0x7543), x1.w, p);
            const half h = *(const half *) &d[k];
            acc = fmaf(__half2float(h), p, acc);
        }
    }
    if constexpr (!F) {
        acc = warp_reduce_sum<32>(acc);
    }
    if (lane == 0 && row < a.nrows) {
        (a.raw ? a.raw : a.dst)[tok*a.nrows + row] = ggml_cuda_op_gelu_single(acc)*a.v[tok*a.sv + row];
    }
    if (a.raw == nullptr) {
        if constexpr (NORM) { // block b writes values 1024*b .. of h
            if (own < V && own*NT + tid < n4) {
                ((float4 *) a.h)[tok*n4 + own*NT + tid] = ys[own*NT + tid];
            }
        }
        return;
    }
    // a result lies on an input: the block that finishes last writes them all, nobody reads an input any more
    __shared__ int last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(a.count + tok, 1u) == (uint32_t) a.nb - 1;
        if (last) {
            a.count[tok] = 0;
        }
        __threadfence();
    }
    __syncthreads();
    if (last) {
        for (int i = tid; i < a.nrows; i += NT) {
            a.dst[tok*a.nrows + i] = a.raw[tok*a.nrows + i];
        }
        if constexpr (NORM) {
#pragma unroll
            for (int k = 0; k < V; ++k) {
                if (tid + k*NT < n4) {
                    ((float4 *) a.h)[tok*n4 + tid + k*NT] = y[k];
                }
            }
        }
    }
}
