#pragma once
// Kernel of amp-attn.cu (F16 cache) and amp-attn-q8.cu (Q8_0 cache). What differs is a cache class: how a tile is loaded, and the fragments it gives.
//
// One warp step takes 16 cells of one KV head (mma.sync m16n8k16, fragment layout: PTX ISA 9.7.13.4.8):
//   S = Q K^T   A = the (up to 8) query rows, B = K^T of 8 cells: lane holds cell lane/4 and 8 consecutive head dims per 32
//   O += P V    A = P, which is the C fragment of S as it stands, B = V: lane holds cells 2q, 2q+1, 2q+8, 2q+9 and D/8 consecutive dims
// The order of dims inside a dot product and the column order of O are free, which is what lets every load be 16 bytes wide.
// Each warp keeps its own softmax maximum and rescales its sums when it rises; warps meet in shared memory, blocks in a scratch
// buffer. The block that finishes last for a KV head (one atomic counter per head, back to zero in the same launch) adds them up.
#include "amp-attn.cuh"
#include "amp-act-kernel.cuh"

#include <cstring>

static constexpr int AMP_ATTN_WARPS  = 8;
static constexpr int AMP_ATTN_BLOCKS = 20; // most blocks per KV head of a stream

struct amp_attn_args {
    const char *  q;
    size_t        nbq;                 // bytes from query head to query head
    size_t        nbqs, nbks, nbvs;    // stream
    const char *  k;
    size_t        nbk1, nbk2;          // cell, KV head
    const char *  v;
    size_t        nbv1, nbv2;
    const half *  mask;
    size_t        mask_stride;         // values from stream to stream
    float *       dst;                 // [streams][H][D]
    char *        act;                 // the same D*H values per stream as the activation of the next product (amp-mv.cuh), layout fmt
    size_t        act_stride;
    float *       part;                // [streams*Hkv][blocks][8][D]
    float2 *      part_ms;             // [streams*Hkv][blocks][8]: maximum, sum
    uint32_t *    count;               // [streams*Hkv]
    int           n_kv, hkv, r, blocks;
    float         scale;
    const float * q_sq;                // the queries still miss 1/rms: sums of squares, [H][D/2]; one stream. Or nullptr
    float         q_eps;
    const float * sinks;               // [H]: the logit of a cell whose value is zero, or nullptr
    ggml_cuda_amp_pf pf;               // a line per thread that is done
};

void ggml_cuda_amp_attn_launch_q8(const amp_attn_args & a, int64_t streams, ggml_cuda_amp_fmt fmt, cudaStream_t stream); // amp-attn-q8.cu, heads of 128

static __device__ __forceinline__ uint32_t amp_h2u(const float a, const float b) {
    const half2 h = make_half2(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

// rows 8..15 of A are zero: only the first eight rows of C exist
static __device__ __forceinline__ void amp_attn_mma(float (&c)[2], const uint32_t a0, const uint32_t a2, const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    float c2 = 0.0f;
    float c3 = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c2), "+f"(c3) : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a2, b0, b1);
#endif
}

static __device__ __forceinline__ uint32_t amp_word(const uint4 & u, const int i) {
    return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w;
}

// Partial sums of the warps of a block in shared memory, dims in order: entry [u*(D/32) + i][lane 4g + q] holds dims (2q + u)*D/8 + 4i .. of query g
template <int D>
struct amp_attn_sums {
    float4 x[AMP_ATTN_WARPS][D/16][32];

    // entry j of a lane, added up over the warps
    __device__ __forceinline__ float4 get(const int j, const int lane) const {
        float4 r = x[0][j][lane];
#pragma unroll
        for (int l = 1; l < AMP_ATTN_WARPS; ++l) {
            const float4 y = x[l][j][lane];
            r.x += y.x;
            r.y += y.y;
            r.z += y.z;
            r.w += y.w;
        }
        return r;
    }
};

// the cells of one KV head as F16
template <int D>
struct amp_cache_f16 {
    using sums = amp_attn_sums<D>;
    static constexpr int NQ = D/16; // products of a query fragment with 8 cells
    static constexpr int NO = D/8;  // products of the weights with 8 values of 16 cells
    static constexpr int ROW = 2*D; // bytes of a head of one cell
    struct tile {
        uint4 k[2][D/32]; // cells g and g + 8, dims 32j + 8q .. +7
        uint4 v[4][D/64]; // cells 2q, 2q + 1, 2q + 8, 2q + 9, dims g*D/8 ..
    };
    struct scales {};

    // the values of a query head that go with the k_frag of product s
    static __device__ __forceinline__ float4 query(const float * x, const int s, const int q) {
        return __ldg((const float4 *) (x + 32*(s >> 1) + 8*q + 4*(s & 1)));
    }

    static __device__ __forceinline__ void load(tile & t, const char * k, const char * v, const size_t nbk1, const size_t nbv1, const int g, const int q) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const half * kc = (const half *) (k + (size_t) (g + 8*e)*nbk1) + 8*q;
#pragma unroll
            for (int j = 0; j < D/32; ++j) {
                t.k[e][j] = __ldg((const uint4 *) (kc + 32*j));
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const half * vc = (const half *) (v + (size_t) (2*q + (e & 1) + 8*(e >> 1))*nbv1) + g*(D/8);
#pragma unroll
            for (int j = 0; j < D/64; ++j) {
                t.v[e][j] = __ldg((const uint4 *) vc + j);
            }
        }
    }

    static __device__ __forceinline__ void prepare(scales &, const tile &, int, int) {}

    // the two halves of cells g + 8e in product s
    static __device__ __forceinline__ void k_frag(const tile & t, const scales &, const int e, const int s, int, uint32_t & b0, uint32_t & b1) {
        b0 = amp_word(t.k[e][s >> 1], 2*(s & 1));
        b1 = amp_word(t.k[e][s >> 1], 2*(s & 1) + 1);
    }

    // cells 2q, 2q + 1 and 2q + 8, 2q + 9 in product i
    static __device__ __forceinline__ void v_frag(const tile & t, const scales &, const int i, int, uint32_t & b0, uint32_t & b1) {
        const int      j   = i >> 3;
        const int      w   = (i & 7) >> 1;
        const uint32_t sel = (i & 1) ? 0x7632 : 0x5410;
        b0 = __byte_perm(amp_word(t.v[0][j], w), amp_word(t.v[1][j], w), sel);
        b1 = __byte_perm(amp_word(t.v[2][j], w), amp_word(t.v[3][j], w), sel);
    }

    // the same by way of shared memory: values 4 lane .. of query row go in, product s of row g comes out
    static __device__ __forceinline__ void put_query(void * mem, const int row, const int lane, const float4 x) {
        ((float4 *) mem)[row*(D/4) + lane] = x;
    }
    static __device__ __forceinline__ void get_query(uint32_t (&a)[2], const void * mem, const int g, const int s, const int q) {
        const float4 x = ((const float4 *) mem)[g*(D/4) + 8*(s >> 1) + 2*q + (s & 1)];
        a[0] = amp_h2u(x.x, x.y);
        a[1] = amp_h2u(x.z, x.w);
    }

    static __device__ __forceinline__ void put(sums & to, const int warp, const float (&o)[NO][2], const float f, const int g, const int q) {
        float4 (* const so)[32] = to.x[warp];
        const int lane = 4*g + q;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int i = 0; i < D/32; ++i) {
                so[u*(D/32) + i][lane] = make_float4(o[4*i][u]*f, o[4*i + 1][u]*f, o[4*i + 2][u]*f, o[4*i + 3][u]*f);
            }
        }
    }
};

struct amp_attn_strip { // 16 cells of a KV head
    const char * k;
    const char * v;
    const half * m;
};

// One warp's share of the sums of query g: strips t, t + 8, .. below t1. o: columns 2q and 2q + 1 of product i, mx: the maximum they are scaled to
template <typename C, typename S>
static __device__ __forceinline__ void amp_attn_sum(const amp_attn_args & a, const uint32_t (&qa)[C::NQ][2], int t, const int t1, const S & strip,
        const int g, const int q, float (&o)[C::NO][2], float & mx, float & sum) {
    // the next tile is requested before the current one is computed
    typename C::tile next;
    half2 nm0{}, nm1{}; // its mask
    if (t < t1) {
        const auto at = strip(t);
        C::load(next, at.k, at.v, a.nbk1, a.nbv1, g, q);
        nm0 = ((const half2 *) at.m)[q];
        nm1 = ((const half2 *) at.m)[q + 4];
    }
    for (; t < t1; t += AMP_ATTN_WARPS) {
        const typename C::tile c = next;
        const float2 m0 = __half22float2(nm0);
        const float2 m1 = __half22float2(nm1);
        if (t + AMP_ATTN_WARPS < t1) {
            const auto at = strip(t + AMP_ATTN_WARPS);
            C::load(next, at.k, at.v, a.nbk1, a.nbv1, g, q);
            nm0 = ((const half2 *) at.m)[q];
            nm1 = ((const half2 *) at.m)[q + 4];
        }
        typename C::scales sc;
        C::prepare(sc, c, g, q);
        float s0[2] = {}; // cells 2q, 2q + 1
        float s1[2] = {}; // cells 2q + 8, 2q + 9
#pragma unroll
        for (int s = 0; s < C::NQ; ++s) {
            uint32_t b0, b1;
            C::k_frag(c, sc, 0, s, q, b0, b1);
            amp_attn_mma(s0, qa[s][0], qa[s][1], b0, b1);
            C::k_frag(c, sc, 1, s, q, b0, b1);
            amp_attn_mma(s1, qa[s][0], qa[s][1], b0, b1);
        }
        s0[0] += m0.x;
        s0[1] += m0.y;
        s1[0] += m1.x;
        s1[1] += m1.y;

        float nm = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])), mx);
        nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
        nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
        if (nm > mx) {
            const float f = mx == -INFINITY ? 0.0f : expf(mx - nm);
            sum *= f;
#pragma unroll
            for (int i = 0; i < C::NO; ++i) {
                o[i][0] *= f;
                o[i][1] *= f;
            }
            mx = nm;
        }
        if (nm == -INFINITY) {
            nm = 0.0f; // no visible cell yet: every weight is exp(-inf) = 0
        }
        s0[0] = expf(s0[0] - nm);
        s0[1] = expf(s0[1] - nm);
        s1[0] = expf(s1[0] - nm);
        s1[1] = expf(s1[1] - nm);
        sum += (s0[0] + s0[1]) + (s1[0] + s1[1]);
        const uint32_t p0 = amp_h2u(s0[0], s0[1]);
        const uint32_t p1 = amp_h2u(s1[0], s1[1]);
#pragma unroll
        for (int i = 0; i < C::NO; ++i) {
            uint32_t b0, b1;
            C::v_frag(c, sc, i, g, b0, b1);
            amp_attn_mma(o[i], p0, p1, b0, b1);
        }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
}

// The partial results of the block's warps in so (as cache::put leaves them, all scaled to bm) and ssum are added up and leave for the scratch buffer
template <int D, typename S>
static __device__ __forceinline__ void amp_attn_block_out(const amp_attn_args & a, const int hs, const int b, const float bm, const float (*ssum)[8], const S & so) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    // whole 32-byte sectors go out: two float4 in a row per lane
    float *  po = a.part + (size_t) (hs*a.blocks + b)*8*D;
    float2 * pm = a.part_ms + (size_t) (hs*a.blocks + b)*8;
    for (int j = 2*warp; j < D/16; j += 2*AMP_ATTN_WARPS) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float4 x = so.get(j + e, lane);
            const int u = (j + e)/(D/32);
            const int i = (j + e)%(D/32);
            *(float4 *) (po + g*D + (2*q + u)*(D/8) + 4*i) = x;
        }
    }
    if (warp == 0 && q == 0) {
        float s = 0.0f;
#pragma unroll
        for (int l = 0; l < AMP_ATTN_WARPS; ++l) {
            s += ssum[l][g];
        }
        pm[g] = make_float2(bm, s);
    }
}

// The block that is last for KV head hs adds up the blocks: thread 32*row + d4 of it hands values 4*d4 .. of the result of query row qh to place
template <int D, typename P>
static __device__ __forceinline__ void amp_attn_head_out(const amp_attn_args & a, const int hs, const P & place) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (warp == 0 && lane == 0) {
        last = atomicAdd(a.count + hs, 1u) == (uint32_t) a.blocks - 1;
        if (last) {
            a.count[hs] = 0;
        }
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    __shared__ __align__(16) float fm[8][AMP_ATTN_BLOCKS]; // the weight of every block for every query row
    const float *  ph  = a.part + (size_t) hs*a.blocks*8*D;
    const float2 * pmh = a.part_ms + (size_t) hs*a.blocks*8;
    const int tid = 32*warp + lane;
    static_assert(8*(D/4) <= 32*AMP_ATTN_WARPS && AMP_ATTN_WARPS == 8 && AMP_ATTN_BLOCKS <= 32 && AMP_ATTN_BLOCKS % 4 == 0, "one float4 of the result and one weight per thread");
    const int  qh   = tid/(D/4);
    const int  d4   = tid%(D/4);
    const bool mine = qh < a.r;
    const int  row  = warp; // a query row per warp, a block per lane
    const int  from = lane;
    // every partial in one round of loads
    float2 ms = make_float2(-INFINITY, 0.0f);
    if (row < a.r && from < a.blocks) {
        ms = pmh[from*8 + row];
    }
    float4 v[AMP_ATTN_BLOCKS];
#pragma unroll
    for (int i = 0; i < AMP_ATTN_BLOCKS; ++i) {
        v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (mine && i < a.blocks) {
            v[i] = *(const float4 *) (ph + (size_t) (i*8 + qh)*D + 4*d4);
        }
    }
    {
        const float sink = a.sinks && row < a.r ? __ldg(a.sinks + (hs%a.hkv)*a.r + row) : -INFINITY;
        float m = fmaxf(ms.x, sink);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        const float f = ms.x == -INFINITY ? 0.0f : expf(ms.x - m);
        float z = f*ms.y;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            z += __shfl_xor_sync(0xffffffffu, z, o);
        }
        if (sink != -INFINITY) {
            z += expf(sink - m);
        }
        if (from < AMP_ATTN_BLOCKS) {
            fm[row][from] = z > 0.0f ? f/z : 0.0f; // no visible cell: zeros
        }
    }
    __syncthreads();
    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < AMP_ATTN_BLOCKS; i += 4) {
        const float4 f = *(const float4 *) &fm[qh][i];
        x.x += f.x*v[i].x + f.y*v[i + 1].x + f.z*v[i + 2].x + f.w*v[i + 3].x;
        x.y += f.x*v[i].y + f.y*v[i + 1].y + f.z*v[i + 2].y + f.w*v[i + 3].y;
        x.z += f.x*v[i].z + f.y*v[i + 1].z + f.z*v[i + 2].z + f.w*v[i + 3].z;
        x.w += f.x*v[i].w + f.y*v[i + 1].w + f.z*v[i + 2].w + f.w*v[i + 3].w;
    }
    place(x, qh, d4, mine);
}

template <template <int> class cache, int D, int fmt>
static __device__ __forceinline__ void amp_attn_body(const amp_attn_args & a) {
    using C = cache<D>;
    constexpr int W = AMP_ATTN_WARPS;
    const int hk   = blockIdx.y;
    const int st   = blockIdx.z;
    const int hs   = st*a.hkv + hk; // KV heads of all streams
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2; // query head of the group
    const int q    = lane & 3;
    const int nt   = a.n_kv/16;
    const int t0   = nt*b/a.blocks;
    const int t1   = nt*(b + 1)/a.blocks;

    // query fragments: F16 of q*scale, as the generic tensor-core kernel
    uint32_t qa[C::NQ][2];
    float    scale = a.scale;
    float4   sq[D/32];
    if (a.q_sq) {
#pragma unroll
        for (int i = 0; i < D/32; ++i) {
            sq[i] = g < a.r ? __ldg((const float4 *) (a.q_sq + (size_t) (hk*a.r + g)*(D/2)) + q*(D/32) + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    float4 qx[C::NQ];
#pragma unroll
    for (int s = 0; s < C::NQ; ++s) {
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g < a.r) {
            x = C::query((const float *) (a.q + st*a.nbqs + (size_t) (hk*a.r + g)*a.nbq), s, q);
        }
        qx[s] = x;
    }
    if (a.q_sq) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < D/32; ++i) {
            ss += (sq[i].x + sq[i].y) + (sq[i].z + sq[i].w);
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        scale *= rsqrtf(ss/D + a.q_eps);
    }
#pragma unroll
    for (int s = 0; s < C::NQ; ++s) {
        qa[s][0] = amp_h2u(qx[s].x*scale, qx[s].y*scale);
        qa[s][1] = amp_h2u(qx[s].z*scale, qx[s].w*scale);
    }

    const char * kh = a.k + st*a.nbks + (size_t) hk*a.nbk2;
    const char * vh = a.v + st*a.nbvs + (size_t) hk*a.nbv2;
    const half * mh = a.mask + st*a.mask_stride;
    float o[C::NO][2] = {}; // query g, columns 2q and 2q + 1 of product i
    float mx  = -INFINITY;
    float sum = 0.0f;

    amp_attn_sum<C>(a, qa, t0 + warp, t1, [&](const int t) {
        return amp_attn_strip{ kh + (size_t) t*16*a.nbk1, vh + (size_t) t*16*a.nbv1, mh + (size_t) t*16 };
    }, g, q, o, mx, sum);

    // ---- warps of the block
    __shared__ float smax[W][8];
    __shared__ float ssum[W][8];
    __shared__ __align__(16) char mem[sizeof(typename C::sums)];
    typename C::sums & so = *(typename C::sums *) mem;
    if (q == 0) {
        smax[warp][g] = mx;
    }
    __syncthreads();
    float bm = -INFINITY;
#pragma unroll
    for (int i = 0; i < W; ++i) {
        bm = fmaxf(bm, smax[i][g]);
    }
    {
        const float f = mx == -INFINITY ? 0.0f : expf(mx - bm);
        C::put(so, warp, o, f, g, q);
        if (q == 0) {
            ssum[warp][g] = sum*f;
        }
    }
    __syncthreads();

    amp_attn_block_out<D>(a, hs, b, bm, ssum, so);
    amp_attn_head_out<D>(a, hs, [&](const float4 x, const int qh, const int d4, const bool mine) {
        if (mine) {
            ((float4 *) (a.dst + (size_t) (hs*a.r + qh)*D))[d4] = x;
        }
        if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
            amp_act_store<fmt>(x, (hk*a.r + qh)*(D/4) + d4, mine, a.act + st*a.act_stride, a.hkv*a.r*D);
        }
    });
}

template <template <int> class cache, int D, int fmt>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_attn_kernel(const amp_attn_args a) {
    amp_attn_body<cache, D, fmt>(a);
    amp_pf_line(a.pf, ((blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*AMP_ATTN_WARPS) + threadIdx.y*32 + threadIdx.x);
}

template <template <int> class cache, int D>
static void amp_attn_launch(const amp_attn_args & a, const int64_t streams, const ggml_cuda_amp_fmt fmt, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, streams), dim3(32, AMP_ATTN_WARPS, 1), 0, stream);
    if (fmt == GGML_CUDA_AMP_FMT_K64) {
        ggml_cuda_kernel_launch(amp_attn_kernel<cache, D, GGML_CUDA_AMP_FMT_K64>,  lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_attn_kernel<cache, D, GGML_CUDA_AMP_FMT_NONE>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}
