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
    int           kv_shift;            // amp-attn.cu: 1 = two of the hkv heads after each other read the same K and V
    float         scale;
    const float * q_sq;                // the queries still miss 1/rms: sums of squares, [H][D/2]; one stream. Or nullptr
    float         q_eps;
    int           window;              // the mask of a sliding window's ring: look for the strips with a visible cell first, see amp_attn_seen
    const float * sinks;               // [H]: the logit of a cell whose value is zero, or nullptr
    ggml_cuda_amp_pf pf;               // a line per thread that is done
};

void ggml_cuda_amp_attn_launch_q8(const amp_attn_args & a, int64_t streams, ggml_cuda_amp_fmt fmt, cudaStream_t stream); // amp-attn-q8.cu, heads of 128
// amp-attn-old.cu: GGML_CUDA_AMP_DEC=0 asks for the kernels from before the partial sums of a block went through shared memory
bool ggml_cuda_amp_dec_old();
void ggml_cuda_amp_attn_launch_old(const amp_attn_args & a, bool q8, int D, int64_t streams, ggml_cuda_amp_fmt fmt, cudaStream_t stream);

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

    // entry j of a lane, added up over the warps; SIDES > 1: over those that hold part `side` of the channels
    template <int SIDES = 1>
    __device__ __forceinline__ float4 get(const int j, const int lane, const int side = 0) const {
        float4 r = x[side][j][lane];
#pragma unroll
        for (int l = SIDES; l < AMP_ATTN_WARPS; l += SIDES) {
            const float4 y = x[l + side][j][lane];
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

// Heads of more than 128 values: the warps of a block go in teams of SIDES. A team takes the same cells, each of its warps 128 of the channels. A score is a sum
// over all channels, so the team adds up its parts in shared memory in front of the softmax; the maximum, the weights and their sum are then the same in each
// warp of the team. Two slots in turns: a warp writes one again only behind the next barrier, which nobody passes before he has read it
template <int SIDES>
struct amp_attn_team {
    static constexpr int WARPS = SIDES;
    using slots = float4[2][AMP_ATTN_WARPS][32];
    slots & slot;
    int     turn = 0;

    __device__ __forceinline__ explicit amp_attn_team(slots & s) : slot(s) {}
    __device__ __forceinline__ void operator()(float & a, float & b, float & c, float & d) {
        const int team = threadIdx.y/SIDES;
        float4 (* const x)[32] = slot[turn] + team*SIDES;
        turn ^= 1;
        x[threadIdx.y % SIDES][threadIdx.x] = make_float4(a, b, c, d);
        asm volatile("bar.sync %0, %1;" :: "r"(1 + team), "r"(32*SIDES) : "memory"); // barrier 0 is that of the block
        float4 y = x[0][threadIdx.x];
#pragma unroll
        for (int i = 1; i < SIDES; ++i) {
            const float4 z = x[i][threadIdx.x];
            y.x += z.x;
            y.y += z.y;
            y.z += z.z;
            y.w += z.w;
        }
        a = y.x;
        b = y.y;
        c = y.z;
        d = y.w;
    }
};
template <>
struct amp_attn_team<1> { // the warp has all channels
    static constexpr int WARPS = 1;
    __device__ __forceinline__ void operator()(float &, float &, float &, float &) {}
};

// One team's share of the sums of query g: strips t, t + 8/SIDES, .. below t1. o: columns 2q and 2q + 1 of product i, mx: the maximum they are scaled to
template <typename C, typename S, typename J>
static __device__ __forceinline__ void amp_attn_sum(const amp_attn_args & a, const uint32_t (&qa)[C::NQ][2], int t, const int t1, const S & strip, J & team,
        const int g, const int q, float (&o)[C::NO][2], float & mx, float & sum) {
    constexpr int STEP = AMP_ATTN_WARPS/J::WARPS;
    // the next tile is requested before the current one is computed
    typename C::tile next;
    half2 nm0{}, nm1{}; // its mask
    if (t < t1) {
        const auto at = strip(t);
        C::load(next, at.k, at.v, a.nbk1, a.nbv1, g, q);
        nm0 = ((const half2 *) at.m)[q];
        nm1 = ((const half2 *) at.m)[q + 4];
    }
    for (; t < t1; t += STEP) {
        const typename C::tile c = next;
        const float2 m0 = __half22float2(nm0);
        const float2 m1 = __half22float2(nm1);
        if (t + STEP < t1) {
            const auto at = strip(t + STEP);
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
        team(s0[0], s0[1], s1[0], s1[1]);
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
// SIDES > 1: ssum has a row per team
template <int D, int SIDES = 1, typename S>
static __device__ __forceinline__ void amp_attn_block_out(const amp_attn_args & a, const int hs, const int b, const float bm, const float (*ssum)[8], const S & so) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    constexpr int N = D/SIDES; // channels of a warp
    const int side = warp % SIDES;
    // whole 32-byte sectors go out: two float4 in a row per lane
    float *  po = a.part + (size_t) (hs*a.blocks + b)*8*D;
    float2 * pm = a.part_ms + (size_t) (hs*a.blocks + b)*8;
    for (int j = 2*(warp/SIDES); j < N/16; j += 2*(AMP_ATTN_WARPS/SIDES)) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float4 x = so.template get<SIDES>(j + e, lane, side);
            const int u = (j + e)/(N/32);
            const int i = (j + e)%(N/32);
            *(float4 *) (po + g*D + side*N + (2*q + u)*(N/8) + 4*i) = x;
        }
    }
    if (warp == 0 && q == 0) {
        float s = 0.0f;
#pragma unroll
        for (int l = 0; l < AMP_ATTN_WARPS/SIDES; ++l) {
            s += ssum[l][g];
        }
        pm[g] = make_float2(bm, s);
    }
}

// The block that is last for KV head hs adds up the blocks: a thread of it hands values 4*d4 .. of the result of query row qh to place, in heads of more
// than 128 also values 128*e + 4*d4 ..  BLOCKS: the most blocks a KV head may have, read in rounds of ROUND, as many as the registers hold
template <int D, int BLOCKS = AMP_ATTN_BLOCKS, int ROUND = (BLOCKS > AMP_ATTN_BLOCKS ? AMP_ATTN_BLOCKS : BLOCKS), typename P>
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
    __shared__ __align__(16) float fm[8][BLOCKS]; // the weight of every block for every query row
    const float *  ph  = a.part + (size_t) hs*a.blocks*8*D;
    const float2 * pmh = a.part_ms + (size_t) hs*a.blocks*8;
    const int tid = 32*warp + lane;
    constexpr int E = D > 128 ? D/128 : 1; // float4 of the result per thread
    constexpr int N = D/E/4;
    static_assert(8*N <= 32*AMP_ATTN_WARPS && AMP_ATTN_WARPS == 8, "the threads hold the result");
    constexpr int PER = (BLOCKS + 31)/32; // blocks whose weight a lane computes
    static_assert(ROUND % 4 == 0 && BLOCKS % ROUND == 0, "a weight is read as one of four");
    const int  qh   = tid/N;
    const int  d4   = tid%N;
    const bool mine = qh < a.r;
    const int  row  = warp; // a query row per warp, PER blocks per lane
    // the partials of the first round in one go with the maxima
    float2 ms[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int from = lane + 32*p;
        ms[p] = make_float2(-INFINITY, 0.0f);
        if (row < a.r && from < a.blocks) {
            ms[p] = pmh[from*8 + row];
        }
    }
    float4 v[E][ROUND];
    const auto load = [&](const int i0) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
#pragma unroll
            for (int i = 0; i < ROUND; ++i) {
                v[e][i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (mine && i0 + i < a.blocks) {
                    v[e][i] = *(const float4 *) (ph + (size_t) ((i0 + i)*8 + qh)*D + 128*e + 4*d4);
                }
            }
        }
    };
    load(0);
    {
        const float sink = a.sinks && row < a.r ? __ldg(a.sinks + (hs%a.hkv)*a.r + row) : -INFINITY;
        float m = sink;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            m = fmaxf(ms[p].x, m);
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        float f[PER];
        float z = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            f[p] = ms[p].x == -INFINITY ? 0.0f : expf(ms[p].x - m);
            z = p == 0 ? f[p]*ms[p].y : z + f[p]*ms[p].y;
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            z += __shfl_xor_sync(0xffffffffu, z, o);
        }
        if (sink != -INFINITY) {
            z += expf(sink - m);
        }
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            if (lane + 32*p < BLOCKS) {
                fm[row][lane + 32*p] = z > 0.0f ? f[p]/z : 0.0f; // no visible cell: zeros
            }
        }
    }
    __syncthreads();
    float4 x[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        x[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (int i0 = 0; i0 < BLOCKS; i0 += ROUND) {
        if (i0 > 0) {
            if (i0 >= a.blocks) {
                break;
            }
            load(i0);
        }
#pragma unroll
        for (int e = 0; e < E; ++e) {
#pragma unroll
            for (int i = 0; i < ROUND; i += 4) {
                const float4 f = *(const float4 *) &fm[qh][i0 + i];
                x[e].x += f.x*v[e][i].x + f.y*v[e][i + 1].x + f.z*v[e][i + 2].x + f.w*v[e][i + 3].x;
                x[e].y += f.x*v[e][i].y + f.y*v[e][i + 1].y + f.z*v[e][i + 2].y + f.w*v[e][i + 3].y;
                x[e].z += f.x*v[e][i].z + f.y*v[e][i + 1].z + f.z*v[e][i + 2].z + f.w*v[e][i + 3].z;
                x[e].w += f.x*v[e][i].w + f.y*v[e][i + 1].w + f.z*v[e][i + 2].w + f.w*v[e][i + 3].w;
            }
        }
    }
    place(x, qh, d4, mine);
}

// After a long prompt the ring of a sliding window holds n_ubatch cells that no query sees next to those of the window. The strips of 16 cells with a visible one,
// in ascending order: at[0 .. returned number). mask: aligned to 16 bytes
static constexpr int AMP_ATTN_STRIPS = 1024;
struct amp_attn_seen {
    uint32_t bits[AMP_ATTN_STRIPS/32];
    uint16_t at[AMP_ATTN_STRIPS];
};
static __device__ __forceinline__ int amp_attn_look(amp_attn_seen & s, const half * mask, const int strips) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    for (int w = warp; 32*w < strips; w += AMP_ATTN_WARPS) {
        const int t = 32*w + lane;
        bool live = false;
        if (t < strips) { // -infinity is 0xfc00
            const uint4 x = __ldg((const uint4 *) (mask + (size_t) t*16));
            const uint4 y = __ldg((const uint4 *) (mask + (size_t) t*16) + 1);
            live = ((x.x ^ 0xfc00fc00u) | (x.y ^ 0xfc00fc00u) | (x.z ^ 0xfc00fc00u) | (x.w ^ 0xfc00fc00u) |
                    (y.x ^ 0xfc00fc00u) | (y.y ^ 0xfc00fc00u) | (y.z ^ 0xfc00fc00u) | (y.w ^ 0xfc00fc00u)) != 0;
        }
        const uint32_t b = __ballot_sync(0xffffffffu, live);
        if (lane == 0) {
            s.bits[w] = b;
        }
    }
    __syncthreads();
    int n = 0;
    for (int w = 0; 32*w < strips; ++w) {
        const uint32_t b = s.bits[w];
        if (w % AMP_ATTN_WARPS == warp && (b >> lane & 1)) {
            s.at[n + __popc(b & ((1u << lane) - 1))] = (uint16_t) (32*w + lane);
        }
        n += __popc(b);
    }
    __syncthreads();
    return n;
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
    const half * mh = a.mask + st*a.mask_stride;
    __shared__ amp_attn_seen seen;
    const int nt   = a.window ? amp_attn_look(seen, mh, a.n_kv/16) : a.n_kv/16;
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

    const char * kh = a.k + st*a.nbks + (size_t) (hk >> a.kv_shift)*a.nbk2;
    const char * vh = a.v + st*a.nbvs + (size_t) (hk >> a.kv_shift)*a.nbv2;
    float o[C::NO][2] = {}; // query g, columns 2q and 2q + 1 of product i
    float mx  = -INFINITY;
    float sum = 0.0f;

    amp_attn_team<1> team;
    amp_attn_sum<C>(a, qa, t0 + warp, t1, [&](const int i) {
        const int t = a.window ? (int) seen.at[i] : i;
        return amp_attn_strip{ kh + (size_t) t*16*a.nbk1, vh + (size_t) t*16*a.nbv1, mh + (size_t) t*16 };
    }, team, g, q, o, mx, sum);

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
    amp_attn_head_out<D>(a, hs, [&](const float4 (&x)[1], const int qh, const int d4, const bool mine) {
        if (mine) {
            ((float4 *) (a.dst + (size_t) (hs*a.r + qh)*D))[d4] = x[0];
        }
        if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
            amp_act_store<fmt>(x[0], (hk*a.r + qh)*(D/4) + d4, mine, a.act + st*a.act_stride, a.hkv*a.r*D);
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
