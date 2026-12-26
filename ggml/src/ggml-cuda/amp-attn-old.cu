// The decode launches of amp-attn.cu, amp-attn-q8.cu and amp-sj.cu as they were before their partial sums went through shared memory and their scales and masks were
// requested one strip early. GGML_CUDA_AMP_DEC=0 runs these. The kernels are unchanged; amp-attn-kernel.cuh and amp-sj-kernel.cuh explain them.
#include "amp-sj-kernel.cuh"
#include "amp-rot.cuh"

#include <cstdlib>

namespace amp_old {

static constexpr int AMP_SJ_STRIP = 2048; // bytes of the K or V of a pair head

// the cells of one KV head as F16
template <int D>
struct amp_cache_f16 {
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

    // the same for a query head in shared memory
    static __device__ __forceinline__ float4 query_shared(const float * x, const int s, const int q) {
        return *(const float4 *) (x + 32*(s >> 1) + 8*q + 4*(s & 1));
    }

    // the sums of a warp as float4 [D/16][32]: entry [u*(D/32) + i][lane] holds dims (2q + u)*D/8 + 4i ..
    static __device__ __forceinline__ void put(float4 (*so)[32], const float (&o)[NO][2], const float f, const int g, const int q) {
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
    if (t < t1) {
        const auto at = strip(t);
        C::load(next, at.k, at.v, a.nbk1, a.nbv1, g, q);
    }
    for (; t < t1; t += AMP_ATTN_WARPS) {
        const typename C::tile c = next;
        if (t + AMP_ATTN_WARPS < t1) {
            const auto at = strip(t + AMP_ATTN_WARPS);
            C::load(next, at.k, at.v, a.nbk1, a.nbv1, g, q);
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
        const half2 * mp = (const half2 *) strip(t).m;
        const float2 m0 = __half22float2(mp[q]);
        const float2 m1 = __half22float2(mp[q + 4]);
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

// The partial results of the block's warps in so (as cache::put leaves them, all scaled to bm) and ssum are added up and leave for the scratch buffer.
// The block that is last for KV head hs adds up the blocks: thread 32*row + d4 of it hands values 4*d4 .. of the result of query row qh to place
template <int D, typename P>
static __device__ __forceinline__ void amp_attn_finish(const amp_attn_args & a, const int hs, const int b, const float bm, const float (*ssum)[8],
        const float4 (*so)[D/16][32], const P & place) {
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
            float4 x = so[0][j + e][lane];
#pragma unroll
            for (int l = 1; l < AMP_ATTN_WARPS; ++l) {
                const float4 y = so[l][j + e][lane];
                x.x += y.x;
                x.y += y.y;
                x.z += y.z;
                x.w += y.w;
            }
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

    // ---- blocks of the KV head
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
    __shared__ float2 fm[8][AMP_ATTN_BLOCKS];
    const float *  ph  = a.part + (size_t) hs*a.blocks*8*D;
    const float2 * pmh = a.part_ms + (size_t) hs*a.blocks*8;
    const int tid = 32*warp + lane;
    static_assert(8*(D/4) <= 32*AMP_ATTN_WARPS, "one float4 of the result per thread");
    const int  qh   = tid/(D/4);
    const int  d4   = tid%(D/4);
    const bool mine = qh < a.r;
    // every partial in one round of loads
    float4 v[AMP_ATTN_BLOCKS];
#pragma unroll
    for (int i = 0; i < AMP_ATTN_BLOCKS; ++i) {
        if (mine && i < a.blocks) {
            v[i] = *(const float4 *) (ph + (size_t) (i*8 + qh)*D + 4*d4);
        }
    }
    if (tid < 8*a.blocks) {
        fm[tid & 7][tid >> 3] = pmh[tid];
    }
    __syncthreads();
    if (tid < 8) {
        const float sink = a.sinks && tid < a.r ? __ldg(a.sinks + (hs%a.hkv)*a.r + tid) : -INFINITY;
        float m = sink;
        for (int i = 0; i < a.blocks; ++i) {
            m = fmaxf(m, fm[tid][i].x);
        }
        float z = sink == -INFINITY ? 0.0f : expf(sink - m);
        for (int i = 0; i < a.blocks; ++i) {
            const float f = fm[tid][i].x == -INFINITY ? 0.0f : expf(fm[tid][i].x - m);
            z += f*fm[tid][i].y;
            fm[tid][i].x = f;
        }
        z = z > 0.0f ? 1.0f/z : 0.0f; // no visible cell: zeros
        for (int i = 0; i < a.blocks; ++i) {
            fm[tid][i].x *= z;
        }
    }
    __syncthreads();
    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mine) {
#pragma unroll
        for (int i = 0; i < AMP_ATTN_BLOCKS; ++i) {
            if (i < a.blocks) {
                const float f = fm[qh][i].x;
                x.x += f*v[i].x;
                x.y += f*v[i].y;
                x.z += f*v[i].z;
                x.w += f*v[i].w;
            }
        }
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

    amp_old::amp_attn_sum<C>(a, qa, t0 + warp, t1, [&](const int t) {
        return amp_attn_strip{ kh + (size_t) t*16*a.nbk1, vh + (size_t) t*16*a.nbv1, mh + (size_t) t*16 };
    }, g, q, o, mx, sum);

    // ---- warps of the block
    __shared__ float smax[W][8];
    __shared__ float ssum[W][8];
    __shared__ __align__(16) float4 so[W][D/16][32];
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
        C::put(so[warp], o, f, g, q);
        if (q == 0) {
            ssum[warp][g] = sum*f;
        }
    }
    __syncthreads();

    amp_old::amp_attn_finish<D>(a, hs, b, bm, ssum, so, [&](const float4 x, const int qh, const int d4, const bool mine) {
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
    amp_old::amp_attn_body<cache, D, fmt>(a);
    amp_pf_line(a.pf, ((blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*AMP_ATTN_WARPS) + threadIdx.y*32 + threadIdx.x);
}

template <template <int> class cache, int D>
static void amp_attn_launch(const amp_attn_args & a, const int64_t streams, const ggml_cuda_amp_fmt fmt, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, streams), dim3(32, AMP_ATTN_WARPS, 1), 0, stream);
    if (fmt == GGML_CUDA_AMP_FMT_K64) {
        ggml_cuda_kernel_launch(amp_old::amp_attn_kernel<cache, D, GGML_CUDA_AMP_FMT_K64>,  lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_old::amp_attn_kernel<cache, D, GGML_CUDA_AMP_FMT_NONE>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
struct amp_cache_q8 {
    static_assert(D == 128, "17 words per head");
    static constexpr int NQ = 10; // positions 0..159, the last 24 are empty
    static constexpr int NO = 17;
    static constexpr int ROW = 136; // bytes of a head of one cell
    struct tile {
        uint2 k[2][5]; // cells g and g + 8, words 4j + q; word 16 only for q = 0
        uint2 v[4][3]; // cells 2q, 2q + 1, 2q + 8, 2q + 9, words 8j + g; word 16
    };
    struct scales {
        uint32_t k[2][4]; // d of the four blocks of cells g and g + 8, twice each
        uint32_t v[2][4]; // d of the four blocks of cells 2q, 2q + 1 and 2q + 8, 2q + 9
    };

    // position p of the 136 bytes: dim, or -1
    static __device__ __forceinline__ int dim(const int p) {
        const int b = p/34;
        const int r = p - 34*b;
        return p < 136 && r >= 2 ? 32*b + r - 2 : -1;
    }

    static __device__ __forceinline__ float4 query(const float * x, const int s, const int q) {
        const int p  = 32*(s >> 1) + 8*q + 4*(s & 1);
        const int d0 = dim(p);
        const int d1 = dim(p + 2);
        const float2 a = d0 >= 0 ? __ldg((const float2 *) (x + d0)) : make_float2(0.0f, 0.0f);
        const float2 b = d1 >= 0 ? __ldg((const float2 *) (x + d1)) : make_float2(0.0f, 0.0f);
        return make_float4(a.x, a.y, b.x, b.y);
    }

    static __device__ __forceinline__ float4 query_shared(const float * x, const int s, const int q) {
        const int p  = 32*(s >> 1) + 8*q + 4*(s & 1);
        const int d0 = dim(p);
        const int d1 = dim(p + 2);
        return make_float4(d0 >= 0 ? x[d0] : 0.0f, d0 >= 0 ? x[d0 + 1] : 0.0f, d1 >= 0 ? x[d1] : 0.0f, d1 >= 0 ? x[d1 + 1] : 0.0f);
    }

    static __device__ __forceinline__ void load(tile & t, const char * k, const char * v, const size_t nbk1, const size_t nbv1, const int g, const int q) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2 * kc = (const uint2 *) (k + (size_t) (g + 8*e)*nbk1) + q;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                t.k[e][j] = __ldg(kc + 4*j);
            }
            t.k[e][4] = q == 0 ? __ldg(kc + 16) : make_uint2(0, 0);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint2 * vc = (const uint2 *) (v + (size_t) (2*q + (e & 1) + 8*(e >> 1))*nbv1);
            t.v[e][0] = __ldg(vc + g);
            t.v[e][1] = __ldg(vc + g + 8);
            t.v[e][2] = __ldg(vc + 16);
        }
    }

    static __device__ __forceinline__ void prepare(scales & sc, const tile & t, const int g, const int q) {
        GGML_UNUSED(g);
        constexpr uint32_t all = 0xffffffffu;
#pragma unroll
        for (int e = 0; e < 2; ++e) { // lane q = 0 of the cell has the words 4b
            const uint32_t d01 = __shfl_sync(all, __byte_perm(t.k[e][0].x, t.k[e][1].x, 0x7610), 0, 4);
            const uint32_t d23 = __shfl_sync(all, __byte_perm(t.k[e][2].y, t.k[e][3].y, 0x7610), 0, 4);
            sc.k[e][0] = __byte_perm(d01, 0, 0x1010);
            sc.k[e][1] = __byte_perm(d01, 0, 0x3232);
            sc.k[e][2] = __byte_perm(d23, 0, 0x1010);
            sc.k[e][3] = __byte_perm(d23, 0, 0x3232);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) { // group 0 has words 0 and 8, group 4 words 4 and 12, for the same cells
            const uint2 * a = t.v[2*e];
            const uint2 * b = t.v[2*e + 1];
            sc.v[e][0] = __shfl_sync(all, __byte_perm(a[0].x, b[0].x, 0x5410), q);
            sc.v[e][1] = __shfl_sync(all, __byte_perm(a[0].x, b[0].x, 0x7632), 16 + q);
            sc.v[e][2] = __shfl_sync(all, __byte_perm(a[1].y, b[1].y, 0x5410), q);
            sc.v[e][3] = __shfl_sync(all, __byte_perm(a[1].y, b[1].y, 0x7632), 16 + q);
        }
    }

    static __device__ __forceinline__ void k_frag(const tile & t, const scales & sc, const int e, const int s, const int q, uint32_t & b0, uint32_t & b1) {
        const int      j = s >> 1; // word 4j + q: block j, below byte 2j of word 4j block j - 1
        const uint32_t x = ((s & 1) ? t.k[e][j].y : t.k[e][j].x) ^ 0x80808080u;
        const int      m = 2*(s & 1);
        const uint32_t d = sc.k[e][j < 4 ? j : 3];
        const uint32_t l = sc.k[e][j > 0 ? j - 1 : 0];
        b0 = amp_q8_f16(x, false, m     < j && q == 0 ? l : d);
        b1 = amp_q8_f16(x, true,  m + 1 < j && q == 0 ? l : d);
    }

    static __device__ __forceinline__ void v_frag(const tile & t, const scales & sc, const int i, const int g, uint32_t & b0, uint32_t & b1) {
        uint32_t * out[2] = { &b0, &b1 };
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2 * a = t.v[2*e];
            const uint2 * b = t.v[2*e + 1];
            const uint32_t * d = sc.v[e];
            if (i == 16) { // byte g of word 16
                const uint32_t x = g < 4 ? a[2].x : a[2].y;
                const uint32_t y = g < 4 ? b[2].x : b[2].y;
                *out[e] = amp_q8_f16(__byte_perm(x, y, (g & 3) | ((4 + (g & 3)) << 4)) ^ 0x80808080u, false, d[3]);
                continue;
            }
            const int j = i >> 3; // word 8j + g, byte i & 7
            const int m = (i & 7) >> 1;
            const uint32_t x = (i & 4) ? a[j].y : a[j].x;
            const uint32_t y = (i & 4) ? b[j].y : b[j].x;
            const uint32_t p = __byte_perm(x, y, (i & 2) ? 0x7362 : 0x5140) ^ 0x80808080u;
            // block of the pair m: words 0..3 (g < 4) and 4..7, 8..11 and 12..15; the first word of each starts with the end of the block before
            uint32_t s;
            if (j == 0) {
                s = m == 0 ? (g <= 4 ? d[0] : d[1]) : (g < 4 ? d[0] : d[1]);
            } else {
                s = m <= 1 ? (g == 0 ? d[1] : g <= 4 ? d[2] : d[3]) : m == 2 ? (g <= 4 ? d[2] : d[3]) : (g < 4 ? d[2] : d[3]);
            }
            *out[e] = amp_q8_f16(p, (i & 1) != 0, s);
        }
    }

    static __device__ __forceinline__ void put(float4 (*so)[32], const float (&o)[NO][2], const float f, const int g, const int q) {
#pragma unroll
        for (int i = 0; i < NO; ++i) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int n = 2*q + u; // column of the product
                const int c = dim(i == 16 ? 128 + n : 8*(8*(i >> 3) + n) + (i & 7));
                if (c >= 0) { // entry [u*(D/32) + i][lane] of so holds dims (2q + u)*D/8 + 4i ..
                    const int w = c/(D/8);
                    ((float *) &so[(w & 1)*(D/32) + (c % (D/8))/4][4*g + (w >> 1)])[c & 3] = o[i][u]*f;
                }
            }
        }
    }
};

struct amp_sj_layout { // byte offsets in a record of 256 channels and G cells
    int v, k_scale, k_zero, k_tok, v_ch, v_scale, v_zero;
    __device__ __forceinline__ explicit amp_sj_layout(const int G) {
        v       = 128*G;
        k_scale = 256*G;
        k_zero  = k_scale + 512;
        k_tok   = k_zero  + 512;
        v_ch    = k_tok   + 2*G;
        v_scale = v_ch    + 512;
        v_zero  = v_scale + 2*G;
    }
};

struct amp_sj_tile {
    uint32_t k[AMP_SJ_TILES];
    uint32_t v[AMP_SJ_TILES];
    uint16_t tok[2], vs[2], vz[2]; // of cells r and r + 8
};

// (the arguments lie in constant memory, which a thread cannot index)
template <bool MS>
static __device__ __forceinline__ amp_sj_user amp_sj_pick(const amp_sj_args & a, const int st) {
    amp_sj_user u = a.user[0];
    if constexpr (MS) {
#pragma unroll
        for (int i = 1; i < GGML_CUDA_AMP_SJ_USERS; ++i) {
            if (st == i) {
                u = a.user[i];
            }
        }
    }
    return u;
}

// One warp's share of the sealed cells: strips [s, s_end). Columns 2q and 2q + 1 of the products are query rows. acc[c]: channels 16c + r and 16c + r + 8.
// MT: more than one token, the two rows of a lane may look through different masks
template <bool MT>
static __device__ __forceinline__ void amp_sj_records(const amp_sj_args & a, const half * mask, const float (*sq)[AMP_SJ_D], const char * recs, const int32_t * table,
        const size_t rec_stride, const int S, const int G, const int side, int s, const int s_end, ggml_cuda_mma::tile<16, 8, float> (&acc)[AMP_SJ_TILES],
        float (&mx)[2], float (&sum)[2]) {
    using namespace ggml_cuda_mma;
    const int lane = threadIdx.x;
    const int r    = lane >> 2; // cell or channel; query row of the query fragments
    const int q    = lane & 3;
    const int G16  = G/16;
    const amp_sj_layout at(G);
    const half * m0 = mask + (size_t) (MT ? min(2*q/a.gqa, a.tokens - 1) : 0)*a.mask_stride + S;
    const half * m1 = MT ? mask + (size_t) min((2*q + 1)/a.gqa, a.tokens - 1)*a.mask_stride + S : m0;

    const auto record = [&](const int g) { return recs + (size_t) (table ? table[g] : g)*rec_stride; };
    const auto load = [&](amp_sj_tile & t, const char * rec, const int l) {
        const uint32_t * k = (const uint32_t *) (rec + l*AMP_SJ_STRIP + side*(AMP_SJ_STRIP/2)) + lane;
        const uint32_t * v = (const uint32_t *) ((const char *) k + at.v);
#pragma unroll
        for (int c = 0; c < AMP_SJ_TILES; ++c) {
            t.k[c] = __ldg(k + 32*c);
        }
#pragma unroll
        for (int c = 0; c < AMP_SJ_TILES; ++c) {
            t.v[c] = __ldg(v + 32*c);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            t.tok[e] = __ldg((const uint16_t *) (rec + at.k_tok)   + 16*l + r + 8*e);
            t.vs[e]  = __ldg((const uint16_t *) (rec + at.v_scale) + 16*l + r + 8*e);
            t.vz[e]  = __ldg((const uint16_t *) (rec + at.v_zero)  + 16*l + r + 8*e);
        }
    };

    tile<8, 8, half2> qp[AMP_SJ_TILES];
    float c_r[2] = {};                  // what the sums with raw K lack: 16 x the zero points, less 1024 per value
    float ps[2] = {}, pz[2] = {};       // sums over this lane's cells of weight*scale and weight*zero of V since the record began
    uint32_t vch[AMP_SJ_TILES];         // channel scales of V of the current record

    amp_sj_tile next;
    int g = s/G16;  // record and strip of `next`
    int l = s - g*G16;
    const char * rec_next = nullptr;
    if (s < s_end) {
        rec_next = record(g);
        load(next, rec_next, l);
    }
    bool fresh = true; // `next` starts a record
    bool first = true;
    for (; s < s_end; ++s) {
        const amp_sj_tile c = next;
        const char *      rec = rec_next;
        const bool        change = fresh;
        const half *      mp0 = m0 + 16*s;
        const half *      mp1 = m1 + 16*s;
        if (s + 1 < s_end) {
            fresh = ++l == G16;
            if (fresh) {
                l = 0;
                rec_next = record(++g);
            }
            load(next, rec_next, l);
        }

        if (change) {
            const uint4 * vn = (const uint4 *) (rec + at.v_ch + 64*r + 32*side);
            uint4 n4[2] = { __ldg(vn), __ldg(vn + 1) };
            if (!first) {
                float z0 = pz[0], z1 = pz[1], p0 = ps[0], p1 = ps[1];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    z0 += __shfl_xor_sync(0xffffffffu, z0, o);
                    z1 += __shfl_xor_sync(0xffffffffu, z1, o);
                    p0 += __shfl_xor_sync(0xffffffffu, p0, o);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, o);
                }
                const float c0 = 16.0f*z0 - 1024.0f*p0;
                const float c1 = 16.0f*z1 - 1024.0f*p1;
#pragma unroll
                for (int i = 0; i < AMP_SJ_TILES; ++i) { // the sums stay in units of the channel scales of the record at hand
                    const float2 o = __half22float2(amp_sj_h2(vch[i]));
                    const float2 n = __half22float2(amp_sj_h2(amp_word(n4[i >> 2], i & 3)));
                    const float  fl = __fdividef(o.x, n.x);
                    const float  fh = __fdividef(o.y, n.y);
                    acc[i].x[0] = (acc[i].x[0] + c0)*fl;
                    acc[i].x[1] = (acc[i].x[1] + c1)*fl;
                    acc[i].x[2] = (acc[i].x[2] + c0)*fh;
                    acc[i].x[3] = (acc[i].x[3] + c1)*fh;
                }
                ps[0] = ps[1] = pz[0] = pz[1] = 0.0f;
            }
            first = false;
#pragma unroll
            for (int i = 0; i < AMP_SJ_TILES; ++i) {
                vch[i] = amp_word(n4[i >> 2], i & 3);
            }
            const uint4 * ksp = (const uint4 *) (rec + at.k_scale + 128*q + 64*side);
            const uint4 * kzp = (const uint4 *) (rec + at.k_zero  + 128*q + 64*side);
            uint4 ks4[4], kz4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ks4[i] = __ldg(ksp + i);
                kz4[i] = __ldg(kzp + i);
            }
            float cr = 0.0f, qs = 0.0f;
#pragma unroll
            for (int i = 0; i < AMP_SJ_TILES; ++i) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float2 x  = *(const float2 *) (sq[r] + 16*i + 2*q + 8*e);
                    const float2 k  = __half22float2(amp_sj_h2(amp_word(ks4[i >> 1], 2*(i & 1) + e)));
                    const half2  p  = __floats2half2_rn(x.x*k.x, x.y*k.y);
                    const float2 z  = __half22float2(amp_sj_h2(amp_word(kz4[i >> 1], 2*(i & 1) + e)));
                    const float2 pf = __half22float2(p);
                    qp[i].x[e] = p;
                    cr += x.x*z.x + x.y*z.y;
                    qs += pf.x + pf.y;
                }
            }
            cr += __shfl_xor_sync(0xffffffffu, cr, 1);
            cr += __shfl_xor_sync(0xffffffffu, cr, 2);
            qs += __shfl_xor_sync(0xffffffffu, qs, 1);
            qs += __shfl_xor_sync(0xffffffffu, qs, 2);
            const float c1 = 16.0f*cr - 1024.0f*qs;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                c_r[e] = __shfl_sync(0xffffffffu, c1, 8*q + 4*e);
            }
        }

        tile<16, 8, float> kq;
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            tile<16, 8, half2> f;
            amp_sj_raw(c.k[i], 0x64006400u, f.x);
            mma(kq, f, qp[i]);
        }
        const float t0 = 0.0625f*amp_sj_f(c.tok[0]);
        const float t1 = 0.0625f*amp_sj_f(c.tok[1]);
        const float ma = __half2float(mp0[r]);
        const float mb = __half2float(mp0[r + 8]);
        kq.x[0] = t0*(kq.x[0] + c_r[0]) + ma;
        kq.x[1] = t0*(kq.x[1] + c_r[1]) + (MT ? __half2float(mp1[r]) : ma);
        kq.x[2] = t1*(kq.x[2] + c_r[0]) + mb;
        kq.x[3] = t1*(kq.x[3] + c_r[1]) + (MT ? __half2float(mp1[r + 8]) : mb);

        float n0 = fmaxf(fmaxf(kq.x[0], kq.x[2]), mx[0]);
        float n1 = fmaxf(fmaxf(kq.x[1], kq.x[3]), mx[1]);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, o));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, o));
        }
        if (__any_sync(0xffffffffu, n0 != mx[0] || n1 != mx[1])) {
            const float f0 = __expf(mx[0] - n0);
            const float f1 = __expf(mx[1] - n1);
            mx[0]  = n0;
            mx[1]  = n1;
            sum[0] *= f0;
            sum[1] *= f1;
            ps[0]  *= f0;
            ps[1]  *= f1;
            pz[0]  *= f0;
            pz[1]  *= f1;
#pragma unroll
            for (int i = 0; i < AMP_SJ_TILES; ++i) {
                acc[i].x[0] *= f0;
                acc[i].x[1] *= f1;
                acc[i].x[2] *= f0;
                acc[i].x[3] *= f1;
            }
        }
        kq.x[0] = __expf(kq.x[0] - n0);
        kq.x[1] = __expf(kq.x[1] - n1);
        kq.x[2] = __expf(kq.x[2] - n0);
        kq.x[3] = __expf(kq.x[3] - n1);
        sum[0] += kq.x[0] + kq.x[2];
        sum[1] += kq.x[1] + kq.x[3];

        const float z0 = amp_sj_f(c.vz[0]);
        const float z1 = amp_sj_f(c.vz[1]);
        pz[0] += kq.x[0]*z0 + kq.x[2]*z1;
        pz[1] += kq.x[1]*z0 + kq.x[3]*z1;
        // weight times the cell's scale of V, then turned into the second factor of V P
        const float s0 = amp_sj_f(c.vs[0]);
        const float s1 = amp_sj_f(c.vs[1]);
        const half2 w0 = __floats2half2_rn(kq.x[0]*s0, kq.x[1]*s0);
        const half2 w1 = __floats2half2_rn(kq.x[2]*s1, kq.x[3]*s1);
        const float2 e0 = __half22float2(w0);
        const float2 e1 = __half22float2(w1);
        ps[0] += e0.x + e1.x;
        ps[1] += e0.y + e1.y;
        tile<8, 8, half2> P;
        P.x[0] = ggml_cuda_movmatrix(w0);
        P.x[1] = ggml_cuda_movmatrix(w1);
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            tile<16, 8, half2> f;
            amp_sj_raw(c.v[i], 0x64006400u, f.x);
            mma(acc[i], f, P);
        }
    }
    if (!first) {
        float z0 = pz[0], z1 = pz[1], p0 = ps[0], p1 = ps[1];
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            z0 += __shfl_xor_sync(0xffffffffu, z0, o);
            z1 += __shfl_xor_sync(0xffffffffu, z1, o);
            p0 += __shfl_xor_sync(0xffffffffu, p0, o);
            p1 += __shfl_xor_sync(0xffffffffu, p1, o);
            sum[0] += __shfl_xor_sync(0xffffffffu, sum[0], o);
            sum[1] += __shfl_xor_sync(0xffffffffu, sum[1], o);
        }
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            const float2 o = __half22float2(amp_sj_h2(vch[i]));
            acc[i].x[0] = (acc[i].x[0] + (16.0f*z0 - 1024.0f*p0))*(0.0625f*o.x);
            acc[i].x[1] = (acc[i].x[1] + (16.0f*z1 - 1024.0f*p1))*(0.0625f*o.x);
            acc[i].x[2] = (acc[i].x[2] + (16.0f*z0 - 1024.0f*p0))*(0.0625f*o.y);
            acc[i].x[3] = (acc[i].x[3] + (16.0f*z1 - 1024.0f*p1))*(0.0625f*o.y);
        }
    }
}

template <template <int> class ring, int fmt, bool MT, bool MS>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_kernel(const amp_sj_args a) {
    using R = ring<AMP_SJ_D>;
    constexpr int D = AMP_SJ_D;
    constexpr int W = AMP_ATTN_WARPS;
    const int hk   = blockIdx.y;
    const int st   = MS ? (int) blockIdx.z : 0;
    const int side = hk & 1;
    const int b    = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    __shared__ float smax[W][8];
    __shared__ float ssum[W][8];
    __shared__ __align__(16) float4 so[W][D/16][32];
    const amp_sj_user u = amp_old::amp_sj_pick<MS>(a, st);
    float (* const sq)[D] = (float (*)[D]) &so[0][0][0]; // the queries in the basis of the cache, times scale: read until the first barrier behind the sums

    {
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (warp < a.r) {
            x = __ldg((const float4 *) (a.q + (size_t) (st*a.tokens + warp/a.gqa)*a.nbqt + (size_t) (hk*a.gqa + warp%a.gqa)*a.nbq) + lane);
        }
        x = amp_rotate<0>(x, lane);
        *((float4 *) sq[warp] + lane) = make_float4(x.x*a.scale, x.y*a.scale, x.z*a.scale, x.w*a.scale);
    }
    const int S    = __ldg(u.desc + GGML_SJKVARN_DESC_S);
    const int cap  = __ldg(u.desc + GGML_SJKVARN_DESC_CAP);
    const int B    = __ldg(u.desc + GGML_SJKVARN_DESC_B);
    const int G    = __ldg(u.desc + GGML_SJKVARN_DESC_G);
    const int size = __ldg(u.desc + GGML_SJKVARN_DESC_RECBYTES);
    const int far  = __ldg(u.desc + GGML_INKSJ_DESC_FLAGS) >> GGML_INKSJ_FAR_END_SHIFT;
    const int32_t * table = __ldg(u.desc + GGML_SJKVARN_DESC_TABLE) ? u.desc + GGML_SJKVARN_DESC_N_ENTRIES : nullptr;

    // the first blocks of a KV head take the sealed cells, the others those in front of them (sink) and behind them (ring)
    const int end   = far > 0 ? min(u.n_kv, max(B, 16*((far + 15)/16))) : u.n_kv;
    const int body  = (B - S)/16;
    const int sink  = S/16;
    const int rows  = sink + (end - B)/16;
    int       nr    = a.blocks;
    if (body > 0) {
        const int all = rows*a.ring_cost + 2*body;
        nr = rows == 0 ? 0 : min(max((rows*a.ring_cost*a.blocks + all/2)/all, 1), a.blocks - 1);
    }
    const int nb = a.blocks - nr;

    float bm = -INFINITY;
    __syncthreads();
    if (b < nb) {
        ggml_cuda_mma::tile<16, 8, float> acc[AMP_SJ_TILES];
        float mx[2]  = { -FLT_MAX/2, -FLT_MAX/2 };
        float sum[2] = {};
        const int s0 = (int) ((int64_t) body*(W*b + warp    )/(W*nb));
        const int s1 = (int) ((int64_t) body*(W*b + warp + 1)/(W*nb));
        const char * recs = a.body + (size_t) (hk >> 1)*size;
        amp_old::amp_sj_records<MT>(a, u.mask, sq, recs, table, (size_t) (a.hkv/2)*size, S, G, side, s0, s1, acc, mx, sum);
        if (lane < 4) {
            smax[warp][2*q]     = mx[0];
            smax[warp][2*q + 1] = mx[1];
        }
        __syncthreads();
        float m2[2] = { -INFINITY, -INFINITY };
#pragma unroll
        for (int i = 0; i < W; ++i) {
            bm    = fmaxf(bm,    smax[i][g]);
            m2[0] = fmaxf(m2[0], smax[i][2*q]);
            m2[1] = fmaxf(m2[1], smax[i][2*q + 1]);
        }
        const float f[2] = { __expf(mx[0] - m2[0]), __expf(mx[1] - m2[1]) };
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { // channel w*16 + n of query row j: the place amp_cache_f16::put gives it
                const int j = 2*q + (e & 1);
                const int n = g + 8*(e >> 1);
                ((float *) &so[warp][(i & 1)*(D/32) + (n >> 2)][4*j + (i >> 1)])[n & 3] = acc[i].x[e]*f[e & 1];
            }
        }
        if (lane < 4) {
            ssum[warp][2*q]     = sum[0]*f[0];
            ssum[warp][2*q + 1] = sum[1]*f[1];
        }
    } else {
        const size_t half_k = side*R::ROW;
        const char * kh = u.k + (size_t) (hk >> 1)*a.nbk2 + half_k;
        const char * vh = u.v + (size_t) (hk >> 1)*a.nbv2 + half_k;
        const half * mh = u.mask + (size_t) (g < a.r ? g/a.gqa : 0)*a.mask_stride;
        uint32_t qa[R::NQ][2];
#pragma unroll
        for (int s = 0; s < R::NQ; ++s) {
            const float4 x = R::query_shared(sq[g], s, q);
            qa[s][0] = amp_h2u(x.x, x.y);
            qa[s][1] = amp_h2u(x.z, x.w);
        }
        float o[R::NO][2] = {};
        float mx  = -INFINITY;
        float sum = 0.0f;
        const int t0 = rows*(b - nb)/nr;
        const int t1 = rows*(b - nb + 1)/nr;
        amp_old::amp_attn_sum<R>(a, qa, t0 + warp, t1, [&](const int t) {
            const int p   = t < sink ? 16*t : B + 16*(t - sink);
            const int row = p < S ? p : S + (p - S)%cap;
            return amp_attn_strip{ kh + (size_t) row*a.nbk1, vh + (size_t) row*a.nbv1, mh + p };
        }, g, q, o, mx, sum);
        if (q == 0) {
            smax[warp][g] = mx;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < W; ++i) {
            bm = fmaxf(bm, smax[i][g]);
        }
        const float f = mx == -INFINITY ? 0.0f : expf(mx - bm);
        R::put(so[warp], o, f, g, q);
        if (q == 0) {
            ssum[warp][g] = sum*f;
        }
    }
    __syncthreads();

    amp_old::amp_attn_finish<D>(a, st*a.hkv + hk, b, bm, ssum, so, [&](float4 x, const int qh, const int d4, const bool mine) { // one warp per query row
        x = amp_rotate<1>(x, d4);
        const int t = qh/a.gqa;
        const int h = hk*a.gqa + qh - t*a.gqa;
        if (mine) {
            *((float4 *) (a.dst + (size_t) ((st*a.tokens + t)*a.heads + h)*D) + d4) = x;
        }
        if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
            amp_act_store<fmt>(x, h*(D/4) + d4, mine, a.act + (st*a.tokens + (mine ? t : 0))*a.act_stride, a.heads*D);
        }
    });
    amp_pf_line(a.pf, ((st*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*W) + warp*32 + lane);
}

template <template <int> class ring, bool MT, bool MS>
static void amp_sj_launch_fmt(const amp_sj_args & a, const ggml_cuda_kernel_launch_params & lp) {
    if (a.act) {
        ggml_cuda_kernel_launch(amp_old::amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_K64,  MT, MS>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_old::amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_NONE, MT, MS>, lp, a);
    }
}

template <template <int> class ring>
static void amp_sj_launch(const amp_sj_args & a, const bool mt, const bool ms, const ggml_cuda_kernel_launch_params & lp) {
    if (mt) {
        ms ? amp_old::amp_sj_launch_fmt<ring, true,  true>(a, lp) : amp_old::amp_sj_launch_fmt<ring, true,  false>(a, lp);
    } else {
        ms ? amp_old::amp_sj_launch_fmt<ring, false, true>(a, lp) : amp_old::amp_sj_launch_fmt<ring, false, false>(a, lp);
    }
}

} // namespace amp_old

bool ggml_cuda_amp_dec_old() {
    static const bool old = [] {
        const char * e = getenv("GGML_CUDA_AMP_DEC");
        const bool   r = e && *e && atoi(e) == 0;
        if (r) {
            GGML_LOG_WARN("[AMP_DEC] GGML_CUDA_AMP_DEC=0: earlier kernels of the one-launch decode attention\n");
        }
        return r;
    }();
    return old;
}

void ggml_cuda_amp_attn_launch_old(const amp_attn_args & a, const bool q8, const int D, const int64_t streams, const ggml_cuda_amp_fmt fmt, cudaStream_t stream) {
    if (q8) {
        amp_old::amp_attn_launch<amp_old::amp_cache_q8, 128>(a, streams, fmt, stream);
    } else if (D == 64) {
        amp_old::amp_attn_launch<amp_old::amp_cache_f16, 64>(a, streams, fmt, stream);
    } else {
        amp_old::amp_attn_launch<amp_old::amp_cache_f16, 128>(a, streams, fmt, stream);
    }
}

void ggml_cuda_amp_sj_launch_old(const amp_sj_args & a, const bool q8, const bool mt, const bool ms, const ggml_cuda_kernel_launch_params & lp) {
    if (q8) {
        amp_old::amp_sj_launch<amp_old::amp_cache_q8>(a, mt, ms, lp);
    } else {
        amp_old::amp_sj_launch<amp_old::amp_cache_f16>(a, mt, ms, lp);
    }
}
