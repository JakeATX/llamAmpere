#pragma once
// Prompt attention for F16 K and V on Ampere (compute capability 8.6): softmax(scale Q K^T + mask) V for 128 queries of one head per block.
//
// Two groups of 4 warps take turns on the tensor cores, each scheduler holds one warp of each group. A token goes round: Q K^T of group 0, Q K^T
// of group 1, P V of group 0, P V of group 1. While one group has it the other one does its softmax. The last products of a turn are issued after
// the token has gone (their fragments are loaded before), so the tensor cores stay busy while the next group starts.
// Both groups read the same key tiles, group 1 is the last reader and copies a new tile over each one it has read: K and V tiles lie in the order of
// use, K V K V .., in SLOTS places of shared memory. With three places a copy has the time of a whole turn before its tile is needed.
//
// Numbers: Q K^T and P V are F16 products with F32 sums (mma.sync m16n8k16). log2(e) and the softmax scale are part of the F16 query, so the
// exponent is one ex2 per value. P is stored times 2^15: that uses the range of F16 (largest 65504), values down to 2^-29 of the row maximum
// stay normal numbers. GA10x cards as sold add in F32 at half the rate of F16: for them SUMS picks F16 sums over short ranges, see below.

#include "amp-sjp-row.cuh"
#include "amp-fa-rec.cuh"
#include "pf-q8-emit.cuh"

#include <cstdint>
#include <type_traits>

struct amp_fa_args {
    const char    * Q;       // F32 [D, n_q, heads]
    const char    * K;       // F16 rows of D values
    const char    * V;
    const uint16_t * mask;   // F16 [n_kv, n_q], values added to the scaled product; not read where the flags say 1
    bool            bits;    // the mask is one bit per cell instead, 32-bit words, set = visible
    const uint8_t * flags;   // [n_ktiles, n_qtiles]: 0 = no visible cell, 1 = all visible (mask 0), 2 = read the mask
    float         * dst;     // [D, heads, n_q]
    int64_t         q_nb1, q_nb2, k_nb1, k_nb2, v_nb1, v_nb2;
    int64_t         mask_stride; // values (bits: words) per row
    int64_t         dst_q, dst_h; // floats between queries, between heads
    int             n_q, n_kv, gqa, n_ktiles;
    float           scale;
    int             segs;    // the key tiles of a row are split into this many blocks (blockIdx.z); above 1 the blocks write partial sums
    float         * part;    // [D, heads, n_q, segs]: sums of P V, not divided
    float2        * part_ml; // [heads, n_q, segs]: exponent of the row maximum, sum of P
    const float   * sinks;   // [heads]: the logit of a cell whose value is zero, or nullptr
    float           p_exp;   // P is stored times 2^p_exp (amp_fa::p_exp)
    const float   * q_scale; // amp-fa8-kernel.cuh, Q and K are rows of D 8-bit values: [n_q, heads], with scale log2(e)
    const float   * k_scale; // [n_kv, heads of K]
    const float   * k_bias;  // [n_kv, heads], added to the product
    amp_fa_act      act;     // y set: the result as 8-bit rows of the mat-mul that reads it, dst is not written
    // K and V in the basis of an SJ-KVaRN 4/4 cache of paired heads (D = 128): the result is rotated back; in.x set: the queries come from there, not from Q
    bool            sj;
    amp_sjp_row     in;
    // FEW: the rows of the heads that read the same K and V follow each other, few_rows (a multiple of 8) for each head, in few_tiles tiles of 128
    int             few_rows, few_tiles, few_heads;
    // REC: the sealed cells of that cache are read from its records (amp-fa-rec.cuh), K and V hold the others. raw: K and V are the q8_0 rows of the cache itself
    const char    * body;
    const int32_t * desc;
    bool            raw;
};

namespace amp_fa {

constexpr int ROWS = 128, NW = 8, NT = NW*32, GT = NT/2;
// values of the mask for keys k (even) and k + 1 of query q
static __device__ __forceinline__ half2 mask2(const amp_fa_args & a, const int64_t q, const int k) {
    if (a.bits) {
        const uint32_t w = ~(((const uint32_t *) a.mask)[q*a.mask_stride + (k >> 5)] >> (k & 31));
        const uint32_t x = (w & 1u)*0xFC00u + ((w >> 1) & 1u)*0xFC000000u;
        return *(const half2 *) &x;
    }
    const uint32_t w = *(const uint32_t *) (a.mask + q*a.mask_stride + k);
    return *(const half2 *) &w;
}

// P is stored times 2^15 where P V is summed in F32. F16 sums take it as it is: those of a tile stay finite for |V| up to 65504/KEYS
__host__ __device__ constexpr float p_exp(const int sums) { return sums ? 0.0f : 15.0f; }

template <int D> constexpr int KEYS  = 8192/D;           // per tile: 128 x 64, 64 x 128, 32 x 256
template <int D> constexpr int SLOTS = D == 256 ? 2 : 3; // key tiles (K or V) in shared memory; three of 256 do not fit next to F16 queries

// shared memory: rows padded so that the rows of one ldmatrix fall into different banks
template <int D> struct smem {
    static constexpr int q_row = 2*D + 16, k_row = 2*D + 16;
    static constexpr int k = ROWS*q_row, slot = KEYS<D>*k_row, bytes = k + SLOTS<D>*slot;
};

static __device__ __forceinline__ uint32_t sp(const void * p) { return (uint32_t) __cvta_generic_to_shared(p); }
template <int OFF> static __device__ __forceinline__ void cp16(const uint32_t s, const uint64_t g) {
    asm volatile("cp.async.cg.shared.global [%0 + %2], [%1], 16;" :: "r"(s), "l"(g), "n"(OFF));
}
static __device__ __forceinline__ uint64_t mad(const uint32_t a, const uint32_t b, const uint64_t c) {
    uint64_t r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return r;
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
static __device__ __forceinline__ void bar_sync(const int id, const int n)   { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
static __device__ __forceinline__ void bar_arrive(const int id, const int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
static __device__ __forceinline__ void ldm(uint32_t (&r)[4], const uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void ldm_t(uint32_t (&r)[4], const uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void mma(uint32_t (&c)[2], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) { // F16 sums: (0, 1), (2, 3) of the above
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ float2 unpack(const uint32_t x) { return __half22float2(*(const half2 *) &x); }
template <bool HALF> struct acc { float x[4]; };
template <> struct acc<true> { uint32_t x[2]; };
static __device__ __forceinline__ float ex2(const float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// what the sink of head h adds to the sum of P of a row whose largest exponent is m
static __device__ __forceinline__ float sink_p(const amp_fa_args & a, const int h, const float m) {
    return a.sinks ? ex2(a.p_exp + __ldg(a.sinks + h)*1.4426950408889634f - m) : 0.0f;
}
static __device__ __forceinline__ uint32_t pack(const float a, const float b) { const half2 h = __floats2half2_rn(a, b); return *(const uint32_t *) &h; }

enum { TOK = 1 /* + group */, READ = 3 /* the 4 warps of group 1 have read a tile */ };
constexpr int E2 = 6; // pairs of products issued after the token has gone

// SUMS: 0 = F32 sums, 1 = P V in F16 within a key tile (F32 over the tiles), 2, 3, 4 = Q K^T in F16 too, in 1, 2 or 4 chains that are added in F32. On cards with the F32 sums at half rate the
// F16 sums run at the full rate. SJ, FEW: see amp_fa_args
struct amp_fa_place { int h, hkv, q0, n_q; }; // FEW, of 8 rows of a warp: the head, the token row 0 of the tile would be, tokens of that head
static __device__ __forceinline__ amp_fa_place place(const amp_fa_args & a, const int row) {
    const int hkv = blockIdx.y/a.few_tiles, at = (blockIdx.y - hkv*a.few_tiles)*ROWS + row, e = at/a.few_rows;
    return { hkv*a.gqa + e, hkv, at - e*a.few_rows - row, e < a.gqa ? a.n_q : 0 };
}
// FEW: 0 = a tile begins with a head, 1 = a warp has rows of one head, 2 = 8 rows of each of two places
// REC: 1 = K and V are F16 rows of the cells that are not sealed, 2 = the q8_0 rows of the cache, a pair of heads each
template <int D, int SUMS, bool SJ = false, int FEW = 0, int REC = 0>
__launch_bounds__(NT, 1) static __global__ void amp_fa_prompt(const amp_fa_args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using M = smem<D>;
    constexpr int BN = KEYS<D>, S = SLOTS<D>;
    constexpr float L2E = 1.4426950408889634f;
    constexpr float PS  = p_exp(SUMS);
    extern __shared__ __align__(16) char mem[];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid/32, grp = warp/(NW/2), gtid = tid % GT;
    const int g = lane/4, t = lane%4, r8 = lane%8, m4 = lane/8;
    [[maybe_unused]] amp_fa_place pl, pl8; // pl8: rows 8 to 15 of the warp
    if constexpr (FEW != 0) {
        pl = place(a, warp*16);
    }
    if constexpr (FEW == 2) {
        pl8 = place(a, warp*16 + 8);
    }
    const int qt = blockIdx.x, h = FEW ? pl.h : (int) blockIdx.y, hkv = FEW ? pl.hkv : h/a.gqa, q0 = FEW ? pl.q0 : qt*ROWS;
    const int & n_q = FEW ? pl.n_q : a.n_q;
    const auto token = [&](const int u) { return (FEW == 2 && u ? pl8.q0 : q0) + warp*16 + 8*u + g; }; // of rows g and g + 8 of the warp
    const uint8_t * fl = a.flags + (size_t) qt*a.n_ktiles;
    const auto flag_of = [&](const int j) { // FEW: a tile has rows of all tokens
        int f = fl[j];
        for (int i = 1; FEW && i*ROWS < a.n_q; ++i) {
            f = fl[(size_t) i*a.n_ktiles + j] == f ? f : 2;
        }
        return f;
    };

    // K and V tiles in the order of use, K V K V ..: tile n of this list goes to slot n % S as soon as group 1 has read tile n - S.
    // One group copies one tile: thread and copy i take row r0 + i*(128/per_row), 16 bytes at piece
    constexpr int per_row = D/8, rstep = GT/per_row;
    const uint32_t piece = 16*(gtid % per_row), r0 = gtid/per_row;
    const uint64_t kv[2] = { (uint64_t) a.K + hkv*a.k_nb2 + piece, (uint64_t) a.V + hkv*a.v_nb2 + piece };
    const uint32_t nb[2] = { (uint32_t) a.k_nb1, (uint32_t) a.v_nb1 };
    const uint32_t s0 = sp(mem + M::k);
    auto load = [&](const uint32_t slot, const int v, const int j) {
        const uint32_t to = s0 + slot + r0*M::k_row + piece;
        const uint64_t p  = mad(j*BN + r0, nb[v], kv[v]);
        cp16<0*rstep*M::k_row>(to, p);
        cp16<1*rstep*M::k_row>(to, mad(1*rstep, nb[v], p));
        cp16<2*rstep*M::k_row>(to, mad(2*rstep, nb[v], p));
        cp16<3*rstep*M::k_row>(to, mad(3*rstep, nb[v], p));
        cp16<4*rstep*M::k_row>(to, mad(4*rstep, nb[v], p));
        cp16<5*rstep*M::k_row>(to, mad(5*rstep, nb[v], p));
        cp16<6*rstep*M::k_row>(to, mad(6*rstep, nb[v], p));
        cp16<7*rstep*M::k_row>(to, mad(7*rstep, nb[v], p));
    };
    static_assert(!REC || (D == 128 && S == 3));
    [[maybe_unused]] rec_tile rk, rv; // the share of this thread in the tiles of K and V it writes next
    [[maybe_unused]] rec_cache kc = REC ? rec_cache(a.body, a.desc, hkv) : rec_cache();
    const auto fetch = [&](rec_tile & x, const int v, const int j) {
        if constexpr (REC) {
            if (j >= 0 && kc.has(j)) {
                x.load(kc, v, j, warp, lane);
            } else if (REC == 2 && j >= 0) {
                const size_t nb1 = v ? a.v_nb1 : a.k_nb1;
                x.load_rows((v ? a.V : a.K) + (size_t) (hkv >> 1)*(v ? a.v_nb2 : a.k_nb2) + kc.row(j)*nb1, nb1, kc.side, warp, lane);
            }
        }
    };
    const auto put = [&](const rec_tile & x, const uint32_t slot, const int v, const int j, const bool copy) { // x: fetched for this v and j; copy: this group copies F16 tiles
        if constexpr (REC) {
            if (j >= 0 && kc.has(j)) {
                x.put(v, mem + M::k + slot, M::k_row, warp, lane);
            } else if (REC == 2) {
                if (j >= 0) {
                    x.put_rows(mem + M::k + slot, M::k_row, kc.end - j*BN, warp, lane);
                }
            } else if (j >= 0 && copy) {
                load(slot, v, kc.rest(j));
            }
        }
    };
    auto after = [&](const uint32_t slot, const int n) { // slot of the tile n places later
        uint32_t x = slot + (n % S)*M::slot;
        return x >= (uint32_t) S*M::slot ? x - S*M::slot : x;
    };
    const int k_end = (int) ((int64_t) (blockIdx.z + 1)*a.n_ktiles/a.segs);
    auto next = [&](int j, int & f) { // the next tile with a visible cell, -1 at the end
        if (j < 0) {
            return -1;
        }
        for (++j; j < k_end; ++j) {
            f = flag_of(j);
            if (f) {
                return j;
            }
        }
        return -1;
    };

    int f0 = 0, f1 = 0, f2 = 0, j = -1, j1 = -1, j2 = -1; // this tile and the next two
    for (int i = (int) ((int64_t) blockIdx.z*a.n_ktiles/a.segs); i < k_end; ++i) {
        f0 = flag_of(i);
        if (f0) {
            j = i;
            break;
        }
    }
    j1 = next(j, f1);
    j2 = next(j1, f2);
    if constexpr (REC) {
        fetch(rk, 0, j);
        fetch(rv, 1, j);
        put(rk, 0,       0, j, grp == 0);
        put(rv, M::slot, 1, j, grp == 1);
        if (grp == 1) { // group 0 has its part of the second K behind its first P V
            fetch(rk, 0, j1);
            put(rk, 2*M::slot, 0, j1, true);
        }
    }
    for (int n = 0; n < (REC ? 0 : S); ++n) {
        const int jj = n < 2 ? j : j1;
        if (n % 2 == grp && jj >= 0) {
            load(n*M::slot, n % 2, jj);
        }
    }
    cp_commit();
    { // queries to F16, times scale log2(e)
        const float s = a.scale*L2E;
        if constexpr (SJ) {
            if (a.in.x) {
                const amp_sjp_lane l(a.in, lane);
                for (int r = 0; r < 16; ++r) {
                    const bool up = FEW == 2 && r >= 8;
                    const int row = warp*16 + r, q = (up ? pl8.q0 : q0) + row;
                    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (q < (up ? pl8.n_q : n_q)) {
                        x = amp_sjp_head(a.in, l, amp_sjp_angles(a.in, l, q, lane), a.in.x + (size_t) q*a.in.H*128, up ? pl8.h : h, lane);
                    }
                    uint32_t * to = (uint32_t *) (mem + row*M::q_row);
                    to[l.apart ? lane : 2*lane]          = pack(x.x*s, x.y*s);
                    to[l.apart ? 32 + lane : 2*lane + 1] = pack(x.z*s, x.w*s);
                }
            }
        }
        for (int r = 0; r < (SJ && a.in.x ? 0 : 16); ++r) {
            const bool up = FEW == 2 && r >= 8;
            const int row = warp*16 + r, q = (up ? pl8.q0 : q0) + row;
            const float * qr = (const float *) (a.Q + q*a.q_nb1 + (up ? pl8.h : h)*a.q_nb2);
            if constexpr (D == 64) {
                float2 x = make_float2(0.0f, 0.0f);
                if (q < (up ? pl8.n_q : n_q)) {
                    x = ((const float2 *) qr)[lane];
                }
                ((uint32_t *) (mem + row*M::q_row))[lane] = pack(x.x*s, x.y*s);
            } else {
#pragma unroll
                for (int i = 0; i < D/128; ++i) {
                    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (q < (up ? pl8.n_q : n_q)) {
                        x = ((const float4 *) qr)[i*32 + lane];
                    }
                    ((uint2 *) (mem + row*M::q_row))[i*32 + lane] = make_uint2(pack(x.x*s, x.y*s), pack(x.z*s, x.w*s));
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    const uint32_t qa = sp(mem + (warp*16 + r8 + (m4 & 1)*8)*M::q_row + (m4 >> 1)*16); // rows by matrix: 0-7, 8-15, values 0-7 / 8-15
    const uint32_t kl = s0 + (r8 + (m4 >> 1)*8)*M::k_row + (m4 & 1)*16;               // keys 0-7 (values 0-7, 8-15), keys 8-15
    const uint32_t vl = s0 + (r8 + (m4 & 1)*8)*M::k_row + (m4 >> 1)*16;               // keys 0-7, 8-15 of values 0-7, then of 8-15

    float O[D/8][4];
#pragma unroll
    for (int i = 0; i < D/8; ++i) {
        O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f; // rows g and g + 8: running maximum, this lane's part of the sum
    uint32_t slot = 0; // of this K tile
    // The branches around the products are always taken: they keep the assembler from moving products over the token
    auto take = [&]() { bar_sync(TOK + grp, NT); };
    auto pass = [&]() { bar_arrive(TOK + 1 - grp, NT); };
    if (grp == 1) {
        bar_arrive(TOK, NT);
    }

    while (j >= 0) {
        const uint32_t vslot = after(slot, 1), ka = kl + slot, va = vl + vslot;

        float C[BN/8][4];
        constexpr bool H16 = SUMS >= 2;
        constexpr int NC = !H16 ? 1 : SUMS == 4 ? 4 : SUMS == 3 ? 2 : 1, NS = D/16, CL = NS/NC; // chains, steps along D, products per chain
        acc<H16> Q[NC][BN/8];
#pragma unroll
        for (int i = 0; i < NC*BN/8; ++i) {
#pragma unroll
            for (int x = 0; x < (H16 ? 2 : 4); ++x) {
                Q[i/(BN/8)][i%(BN/8)].x[x] = 0;
            }
        }
        if (grp == 1) {
            cp_wait<REC ? 0 : S - 2>(); // V of this step, for group 0
        }
        take();
        uint32_t EA[E2][4], EB[E2][4];
        if (a.n_q > 0) {
            uint32_t A[4], B[4]; // the last pairs of products are issued after the token, their fragments are loaded before it
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                ldm(A, qa + s*32);
#pragma unroll
                for (int n = 0; n < BN/16; ++n) {
                    const int e = s*(BN/16) + n - (NS*(BN/16) - E2);
                    if (e >= 0) {
                        ldm(EB[e], ka + n*16*M::k_row + s*32);
#pragma unroll
                        for (int x = 0; x < 4; ++x) {
                            EA[e][x] = A[x];
                        }
                        continue;
                    }
                    ldm(B, ka + n*16*M::k_row + s*32);
                    mma(Q[s/CL][2*n + 0].x, A, B[0], B[1]);
                    mma(Q[s/CL][2*n + 1].x, A, B[2], B[3]);
                }
            }
        }
        if (a.n_kv > 0) {
            pass();
        }
        if (a.gqa > 0) {
#pragma unroll
            for (int e = 0; e < E2; ++e) {
                const int p = NS*(BN/16) - E2 + e, n = p % (BN/16), c = p/(BN/16)/CL;
                mma(Q[c][2*n + 0].x, EA[e], EB[e][0], EB[e][1]);
                mma(Q[c][2*n + 1].x, EA[e], EB[e][2], EB[e][3]);
            }
        }
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            if constexpr (H16) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float2 u = unpack(Q[c][i].x[0]), w = unpack(Q[c][i].x[1]);
                    C[i][0] = c ? C[i][0] + u.x : u.x;
                    C[i][1] = c ? C[i][1] + u.y : u.y;
                    C[i][2] = c ? C[i][2] + w.x : w.x;
                    C[i][3] = c ? C[i][3] + w.y : w.y;
                }
            } else {
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    C[i][x] = Q[0][i].x[x];
                }
            }
        }
        if constexpr (REC) {
            fetch(rv, 1, j1);
            fetch(rk, 0, grp == 0 ? j1 : j2);
        } else if (grp == 1) {
            const int jl = j1; // the tile S places after this K: K or V of the next step
            if (jl >= 0) {
                bar_sync(READ, GT);
                load(slot, S & 1, jl);
            }
            cp_commit();
        }
        const int flag = f0;

        if (flag == 2) {
#pragma unroll
            for (int i = 0; i < BN/8; ++i) {
                const int k = j*BN + i*8 + 2*t;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float2 x = make_float2(0.0f, 0.0f);
                    if (token(u) < (FEW == 2 && u ? pl8.n_q : n_q)) {
                        x = __half22float2(mask2(a, token(u), k));
                    }
                    C[i][2*u + 0] += x.x*L2E;
                    C[i][2*u + 1] += x.y*L2E;
                }
            }
        }
        float n0 = m0, n1 = m1;
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            n0 = fmaxf(n0, fmaxf(C[i][0], C[i][1]));
            n1 = fmaxf(n1, fmaxf(C[i][2], C[i][3]));
        }
        n0 = fmaxf(n0, __shfl_xor_sync(0xFFFFFFFFu, n0, 1));
        n0 = fmaxf(n0, __shfl_xor_sync(0xFFFFFFFFu, n0, 2));
        n1 = fmaxf(n1, __shfl_xor_sync(0xFFFFFFFFu, n1, 1));
        n1 = fmaxf(n1, __shfl_xor_sync(0xFFFFFFFFu, n1, 2));
        if (__any_sync(0xFFFFFFFFu, n0 > m0 || n1 > m1)) { // a new row maximum rescales the sums so far
            const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - n0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - n1);
            m0 = n0;
            m1 = n1;
            l0 *= f0;
            l1 *= f1;
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                O[i][0] *= f0;
                O[i][1] *= f0;
                O[i][2] *= f1;
                O[i][3] *= f1;
            }
        }
        const float s0 = m0 == -INFINITY ? 0.0f : PS - m0, s1 = m1 == -INFINITY ? 0.0f : PS - m1;
        uint32_t P[BN/16][4];
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            const float p0 = ex2(C[i][0] + s0), p1 = ex2(C[i][1] + s0), p2 = ex2(C[i][2] + s1), p3 = ex2(C[i][3] + s1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            P[i/2][(i%2)*2 + 0] = pack(p0, p1);
            P[i/2][(i%2)*2 + 1] = pack(p2, p3);
        }

        if (grp == 1) {
            cp_wait<S - 2>(); // K of the next step, for group 0
        }
        take();
        acc<true> T[SUMS ? D/8 : 1];
#pragma unroll
        for (int i = 0; i < (SUMS ? D/8 : 1); ++i) {
            T[i].x[0] = T[i].x[1] = 0;
        }
        auto pv = [&](const int d, const uint32_t (&p)[4], const uint32_t (&b)[4]) {
            if constexpr (SUMS) {
                mma(T[2*d + 0].x, p, b[0], b[1]);
                mma(T[2*d + 1].x, p, b[2], b[3]);
            } else {
                mma(O[2*d + 0], p, b[0], b[1]);
                mma(O[2*d + 1], p, b[2], b[3]);
            }
        };
        if (a.n_q > 0) {
            uint32_t B[4];
#pragma unroll
            for (int n = 0; n < BN/16; ++n) {
#pragma unroll
                for (int d = 0; d < D/16; ++d) {
                    const int e = n*(D/16) + d - (D/16*(BN/16) - E2);
                    if (e >= 0) {
                        ldm_t(EB[e], va + n*16*M::k_row + d*32);
                        continue;
                    }
                    ldm_t(B, va + n*16*M::k_row + d*32);
                    pv(d, P[n], B);
                }
            }
        }
        if (a.n_kv > 0) {
            pass();
        }
        if (a.gqa > 0) {
#pragma unroll
            for (int e = 0; e < E2; ++e) {
                const int p = D/16*(BN/16) - E2 + e;
                pv(p % (D/16), P[p/(D/16)], EB[e]);
            }
        }
        if constexpr (SUMS != 0) {
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                const float2 u = unpack(T[i].x[0]), w = unpack(T[i].x[1]);
                O[i][0] += u.x;
                O[i][1] += u.y;
                O[i][2] += w.x;
                O[i][3] += w.y;
            }
        }
        if constexpr (REC) {
            // The places of this K and, for group 1, of this V are free. The V goes over the K for both groups, the K of the next step over the V before this one (group 0) or
            // that of the step after it over this V (group 1): each group has read what it writes over, or got the token from the other one after that had
            if (grp == 1) {
                bar_sync(READ, GT);
            }
            put(rv, slot, 1, j1, grp == 1);
            put(rk, grp == 0 ? after(slot, 2) : vslot, 0, grp == 0 ? j1 : j2, grp == 1);
            cp_commit();
        } else if (grp == 1) {
            const int jl = S == 2 ? j1 : j2; // S places after this V: V of the next step or K of the one after
            if (jl >= 0) {
                bar_sync(READ, GT);
                load(vslot, !(S & 1), jl);
            }
            cp_commit();
        }
        slot = after(slot, 2);
        j  = j1;
        f0 = f1;
        j1 = j2;
        f1 = f2;
        j2 = next(j2, f2);
    }
    cp_wait<0>();
    if (grp == 0) {
        take(); // the last token of group 1
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const bool whole = a.segs == 1;
    const float i0 = !whole ? 1.0f : l0 > 0.0f ? 1.0f/(l0 + sink_p(a, h, m0)) : 0.0f, i1 = !whole ? 1.0f : l1 > 0.0f ? 1.0f/(l1 + sink_p(a, FEW == 2 ? pl8.h : h, m1)) : 0.0f;
    const int heads = FEW ? a.few_heads : (int) gridDim.y;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const bool up = FEW == 2 && u;
        const int  at = token(u), hd = up ? pl8.h : h;
        if (at < (up ? pl8.n_q : n_q)) {
            const int64_t pr = ((int64_t) blockIdx.z*a.n_q + at)*heads + hd; // row of the partial sums
            float * o = (whole ? a.dst + at*a.dst_q + hd*a.dst_h : a.part + pr*D) + 2*t;
            const float f = u ? i1 : i0;
            if (!whole && t == 0) {
                a.part_ml[pr] = make_float2(u ? m1 : m0, u ? l1 : l0);
            }
            if constexpr (D % 128 == 0) {
                if (whole && (SJ || a.act.y)) {
                    float v[D/8][2];
#pragma unroll
                    for (int i = 0; i < D/8; ++i) {
                        v[i][0] = O[i][2*u + 0]*f;
                        v[i][1] = O[i][2*u + 1]*f;
                    }
                    if constexpr (SJ) {
                        amp_rotate_back4(v, t);
                        if (a.act.y == nullptr) {
#pragma unroll
                            for (int i = 0; i < D/8; ++i) {
                                *(float2 *) (o + i*8) = make_float2(v[i][0], v[i][1]);
                            }
                            continue;
                        }
                    }
                    const int c = hd*(D/128);
                    a.act.layout == PF_Q8_D2S6 ? amp_fa_emit4<D, PF_Q8_D2S6>(a.act, at, c, v, t) :
                    a.act.layout == PF_Q8_DS4  ? amp_fa_emit4<D, PF_Q8_DS4> (a.act, at, c, v, t) :
                                                 amp_fa_emit4<D, PF_Q8_D4>  (a.act, at, c, v, t);
                    continue;
                }
            }
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                *(float2 *) (o + i*8) = make_float2(O[i][2*u + 0]*f, O[i][2*u + 1]*f);
            }
        }
    }
#endif
}

// rows of partial sums to one result: every part times 2^(its maximum - the largest one), then divided by the sum of P. One warp per (query, head).
template <int D>
static __global__ void amp_fa_merge(const amp_fa_args a, const int heads) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (row >= (int64_t) a.n_q*heads) {
        return;
    }
    float m = -INFINITY, l = 0.0f, o[D/32];
#pragma unroll
    for (int i = 0; i < D/32; ++i) {
        o[i] = 0.0f;
    }
    for (int s = 0; s < a.segs; ++s) {
        m = fmaxf(m, a.part_ml[s*((int64_t) a.n_q*heads) + row].x);
    }
    for (int s = 0; s < a.segs && m > -INFINITY; ++s) {
        const int64_t pr = s*((int64_t) a.n_q*heads) + row;
        const float2 ml = a.part_ml[pr];
        if (ml.x == -INFINITY) {
            continue;
        }
        const float f = exp2f(ml.x - m);
        l += f*ml.y;
#pragma unroll
        for (int i = 0; i < D/32; ++i) {
            o[i] += f*a.part[pr*D + i*32 + threadIdx.x];
        }
    }
    const float f = l > 0.0f ? 1.0f/(l + amp_fa::sink_p(a, (int) (row % heads), m)) : 0.0f;
    if constexpr (D % 128 == 0) {
        if (a.act.y || a.sj) { // from value 32 i + lane to four neighbours per lane
            const int lane = threadIdx.x;
#pragma unroll
            for (int b = 0; b < D/128; ++b) {
                float v[4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float x = __shfl_sync(0xFFFFFFFFu, o[4*b + i], (4*lane + n) & 31);
                        v[n] = i == 0 || lane/8 == i ? x : v[n];
                    }
                    v[n] *= f;
                }
                if (a.sj) {
                    const float4 r = amp_rotate<1>(make_float4(v[0], v[1], v[2], v[3]), lane);
                    if (a.act.y == nullptr) {
                        *(float4 *) (a.dst + (row / heads)*a.dst_q + (row % heads)*a.dst_h + b*128 + 4*lane) = r;
                        continue;
                    }
                    v[0] = r.x;
                    v[1] = r.y;
                    v[2] = r.z;
                    v[3] = r.w;
                }
                amp_fa_emit(a.act, row / heads, (int) (row % heads)*(D/128) + b, v, lane);
            }
            return;
        }
    }
    float * d = a.dst + (row / heads)*a.dst_q + (row % heads)*a.dst_h + threadIdx.x;
#pragma unroll
    for (int i = 0; i < D/32; ++i) {
        d[i*32] = f*o[i];
    }
}

// one byte per (query tile, key tile) of the mask: 0 = every value -inf, 1 = every value 0, 2 = anything else
template <int BN>
static __global__ void amp_fa_flags(const uint16_t * mask, const int64_t stride, uint8_t * flags, const int n_q, const int n_kv, const int n_ktiles) {
    // block: one query tile (x) and 256 cells (y), a warp takes 16 rows, lane l the 8 cells at 8 l
    const int q0 = blockIdx.x*ROWS, k0 = blockIdx.y*256;
    extern __shared__ uint32_t acc[]; // per key tile: bit 0 = a hidden cell, bit 1 = a visible one, bit 2 = another value
    constexpr int nt = 256/BN;
    if (threadIdx.x < nt && threadIdx.y == 0) {
        acc[threadIdx.x] = 0;
    }
    __syncthreads();
    uint32_t f = 0;
    const int k = k0 + threadIdx.x*8;
    if (k < n_kv) {
        for (int r = 0; r < 16; ++r) {
            const int q = q0 + threadIdx.y*16 + r;
            if (q < n_q) {
                const uint4 x = *(const uint4 *) (mask + (int64_t) q*stride + k);
                const uint32_t a = x.x & x.y & x.z & x.w, o = x.x | x.y | x.z | x.w;
                f |= o == 0 ? 2u : (a == 0xFC00FC00u && o == 0xFC00FC00u) ? 1u : 7u;
            }
        }
    }
    atomicOr(&acc[threadIdx.x*8/BN], f);
    __syncthreads();
    if (threadIdx.x < nt && threadIdx.y == 0) {
        const uint32_t v = acc[threadIdx.x];
        const int kt = k0/BN + threadIdx.x;
        if (kt < n_ktiles) {
            flags[(size_t) blockIdx.x*n_ktiles + kt] = v <= 1u ? 0 : v == 2u ? 1 : 2;
        }
    }
}

// the same from one bit per cell; a block takes 1024 cells, lane l the word of the cells at 32 l
template <int BN>
static __global__ void amp_fa_flags_bits(const uint32_t * mask, const int64_t stride, uint8_t * flags, const int n_q, const int n_kv, const int n_ktiles) {
    static_assert(BN >= 32);
    const int q0 = blockIdx.x*ROWS, k0 = blockIdx.y*1024;
    extern __shared__ uint32_t acc[]; // per key tile: bit 0 = a hidden cell, bit 1 = a visible one
    constexpr int nt = 1024/BN;
    if (threadIdx.x < nt && threadIdx.y == 0) {
        acc[threadIdx.x] = 0;
    }
    __syncthreads();
    uint32_t f = 0;
    const int k = k0 + threadIdx.x*32;
    if (k < n_kv) {
        for (int r = 0; r < 16; ++r) {
            const int q = q0 + threadIdx.y*16 + r;
            if (q < n_q) {
                const uint32_t w = mask[(int64_t) q*stride + k/32];
                f |= w == 0 ? 1u : w == ~0u ? 2u : 3u;
            }
        }
    }
    atomicOr(&acc[threadIdx.x*32/BN], f);
    __syncthreads();
    if (threadIdx.x < nt && threadIdx.y == 0) {
        const uint32_t v = acc[threadIdx.x];
        const int kt = k0/BN + threadIdx.x;
        if (kt < n_ktiles) {
            flags[(size_t) blockIdx.x*n_ktiles + kt] = v <= 1u ? 0 : v == 2u ? 1 : 2;
        }
    }
}

// rate of the tensor core products with F16 (HALF) or F32 sums: nothing but products
template <bool HALF>
__launch_bounds__(NT, 1) static __global__ void amp_fa_rate(uint32_t * out, const int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    acc<HALF> C[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int x = 0; x < (HALF ? 2 : 4); ++x) {
            C[i].x[x] = 0;
        }
    }
    const uint32_t A[4] = { (uint32_t) n >> 20, (uint32_t) n >> 21, (uint32_t) n >> 22, (uint32_t) n >> 23 }; // zeros the compiler does not know
    for (int r = 0; r < n; ++r) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            mma(C[i].x, A, A[0], A[1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (C[i].x[0] != 0) {
            *out = 1;
        }
    }
#endif
}

} // namespace amp_fa
