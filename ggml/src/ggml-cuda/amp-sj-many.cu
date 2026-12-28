// See amp-sj.cuh: several tokens at once, heads of 256 or 512 (9 to 64 query rows per KV head) or of 128 (9 to 128)
#include "amp-sj-many.cuh"
#include "amp-attn.cuh"
#include "amp-rot.cuh"
#include "q8p.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

// The launch of amp-sj-wide.cu reads the cache once per token. This one reads it once for all: a warp takes 128 of the channels of 16 cells and up to 32 query
// rows, as groups of 8 (a product of 16 x 16 with 16 x 8). K and V are the left factor of both products, so their values are unpacked once, in registers right in
// front of the products, and the tensor cores never wait for it. The queries lie in shared memory. SIDES warps with all channels of the same cells form a team and
// add up their scores there. Up to 32 rows: every team has cells of its own; more: two or four teams share the cells and have 32 rows each.
// Heads of 128 lie in the cache as pairs of 256 channels: a block takes one of them, a team is one warp and has no scores to add up.
// The scores are in units of log2, relative to st.mx, which may lag behind the maximum by a factor of AMP_SJM_LAG: so the sums are rarely scaled again. The masks are
// looked through once and then loaded only for the strips in which one of them is not zero.
// A run of cells has sealed ones (records) or the others (rows of q8_0). A second launch adds up the blocks and rotates the results back.

static constexpr float AMP_SJM_LAG  = 6.0f;        // log2
static constexpr float AMP_SJM_LOG2 = 1.44269504f; // of e

template <int SIDES_, int RT_, int NJ_>
struct amp_sjm {
    static constexpr int SIDES = SIDES_;              // warps of a team
    static constexpr bool PAIR = SIDES == 1;
    static constexpr int RT    = RT_;                 // teams that share the cells
    static constexpr int NJ    = NJ_;                 // groups of 8 query rows of a warp
    static constexpr int W     = AMP_ATTN_WARPS;
    static constexpr int D     = 128*SIDES;
    static constexpr int RD    = PAIR ? 2*D : D;      // channels of a record
    static constexpr int CT    = W/(SIDES*RT);        // runs of cells in a block
    static constexpr int ROWS  = 8*NJ*RT;
    static constexpr int QROW  = 2*D;                 // bytes of a query
    static constexpr int TURNS = SIDES*NJ*RT > 24 ? 1 : 2;
    static constexpr int SLOT  = ROWS*QROW;           // [TURNS][W][NJ][32] float4: scores on their way through the team
    static constexpr int AREAS = SLOT + (PAIR ? 0 : TURNS*W*NJ*512); // [CT] what a run keeps of its cells:
    static constexpr int SCALE_BYTES = 9*256;         // records, per warp: scales and zero points of K, twice the scales of V, for 128 channels
    static constexpr int CROW  = 34*(D/32);           // rows, no two warps with the same channels: K and V of 16 cells as they are, bytes of a head of one cell
    static constexpr int RAW_HALVES = SIDES == 4 ? 2 : 1;
    static constexpr int RAW_PART   = 4096/RAW_HALVES; // rows, RT > 1: K or V of 16 cells and 128/RAW_HALVES channels as F16, two parts per 128 channels
    static constexpr int OF_RECORDS = SIDES*RT*SCALE_BYTES;
    static constexpr int OF_ROWS    = RT == 1 ? 32*CROW : SIDES*2*RAW_PART;
    static constexpr int AREA  = OF_RECORDS > OF_ROWS ? OF_RECORDS : OF_ROWS;
    static constexpr int END   = AREAS + CT*AREA;
    static constexpr int SUMS  = W*8*128*4;           // at the end the memory serves for the sums of 8 rows per warp
    static constexpr int MAX   = END > SUMS ? END : SUMS; // [W/SIDES][32] maximum, [W/SIDES][32] sum
    static constexpr int SMEM  = MAX + 2*(W/SIDES)*32*4;
    static_assert(SMEM <= 101376, "shared memory of a block"); // 100 KB less the 1 KB an SM keeps per block
};

static __device__ __forceinline__ void amp_sjm_ldm_x4(half2 & a, half2 & b, half2 & c, half2 & d, const uint32_t at) {
#ifdef AMPERE_MMA_AVAILABLE
    uint32_t r[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
    a = amp_sj_h2(r[0]);
    b = amp_sj_h2(r[1]);
    c = amp_sj_h2(r[2]);
    d = amp_sj_h2(r[3]);
#else
    GGML_UNUSED_VARS(a, b, c, d, at);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void amp_sjm_ldm_x4_trans(half2 & a, half2 & b, half2 & c, half2 & d, const uint32_t at) {
#ifdef AMPERE_MMA_AVAILABLE
    uint32_t r[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
    a = amp_sj_h2(r[0]);
    b = amp_sj_h2(r[1]);
    c = amp_sj_h2(r[2]);
    d = amp_sj_h2(r[3]);
#else
    GGML_UNUSED_VARS(a, b, c, d, at);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void amp_sjm_bar(const int id, const int threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

static __device__ __forceinline__ void amp_sjm_wait(const bool all) {
#ifdef CP_ASYNC_AVAILABLE
    if (all) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    }
#else
    GGML_UNUSED(all);
    NO_DEVICE_CODE;
#endif
}

// What a warp keeps from strip to strip
template <typename L>
struct amp_sjm_state {
    ggml_cuda_mma::tile<16, 8, float> acc[AMP_SJ_TILES][L::NJ]; // channels 16i + r and + 8 for the query rows 8j + 2q and + 1
    float mx [L::NJ][2]; // the weights are relative to this
    uint32_t open;       // bit 2j + i: row i of group j has seen no visible cell, mx means nothing yet
    float sum[L::NJ][2];
    float pz [L::NJ][2]; // weights times the zero points of V, over the cells of this lane
};

struct amp_sjm_warp { // where a warp stands
    int lane, r, q, warp, pair;
    int side; // which 128 channels of a record
    int part; // which 128 channels of the head
    uint32_t sq;  // where the queries of product 0 for this lane lie in shared memory, see amp_sjm_queries
    uint32_t one; // 16.0 as F16, twice
};

// The queries of product i as its right factors, from shared memory
template <typename L>
static __device__ __forceinline__ void amp_sjm_queries(const amp_sjm_warp & w, const int i, ggml_cuda_mma::tile<8, 8, half2> (&x)[L::NJ]) {
#pragma unroll
    for (int j = 0; j < L::NJ; j += 2) {
        // lanes 0-7, 8-15: channels 16i .. and 16i + 8 .. of the rows 8j ..; 16-23, 24-31: of the rows behind them. Eight values lie at (unit ^ row & 7),
        // so the address of product i is that of product 0 ^ 32i
        const uint32_t sq = j + 1 < L::NJ ? w.sq : w.sq - (w.lane >> 4)*8*L::QROW;
        half2 b0, b1;
        amp_sjm_ldm_x4(x[j].x[0], x[j].x[1], b0, b1, (sq ^ (uint32_t) (32*i)) + (uint32_t) (8*j*L::QROW));
        if (j + 1 < L::NJ) {
            x[j + 1].x[0] = b0;
            x[j + 1].x[1] = b1;
        }
    }
}

// product i of the scores: the left factor K[cells][16 channels]. next (paired heads): its right factors, which make place for those of product i + 1, because
// a product right behind the load of its factor waits for it. The other shapes have no registers left for that
template <typename L>
static __device__ __forceinline__ void amp_sjm_scores(const amp_sjm_warp & w, const int i, const ggml_cuda_mma::tile<16, 8, half2> & f, ggml_cuda_mma::tile<8, 8, half2> (&next)[L::NJ],
        ggml_cuda_mma::tile<16, 8, float> (&kq)[L::NJ]) {
    ggml_cuda_mma::tile<8, 8, half2> x[L::NJ];
    if constexpr (L::PAIR) {
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            x[j] = next[j];
        }
        if (i + 1 < AMP_SJ_TILES) {
            amp_sjm_queries<L>(w, i + 1, next);
        }
    } else {
        amp_sjm_queries<L>(w, i, x);
    }
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
        ggml_cuda_mma::mma(kq[j], f, x[j]);
    }
}

static __device__ __forceinline__ uint32_t amp_sjm_bits(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

// four pairs of 4-bit values of a word as F16, 16 + x each
static __device__ __forceinline__ void amp_sjm_raw(const uint32_t w, const uint32_t magic, half2 (&r)[4]) {
    constexpr uint32_t nibble = 0x03C003C0u;
    r[0] = amp_sj_h2(((w << 6) & nibble) | magic);
    r[1] = amp_sj_h2(((w << 2) & nibble) | magic);
    r[2] = amp_sj_h2(((w >> 2) & nibble) | magic);
    r[3] = amp_sj_h2(((w >> 6) & nibble) | magic);
}

// Scores of the team > weights. m: the masks of cells r and r + 8 for the two rows of a lane, if masked. Returns the weights in s
template <typename L>
static __device__ __forceinline__ void amp_sjm_weights(const amp_sjm_warp & w, float4 * slots, int & turn, ggml_cuda_mma::tile<16, 8, float> (&s)[L::NJ],
        const float t0, const float t1, const bool masked, const half2 (&m)[L::NJ][2], amp_sjm_state<L> & st) {
    float4 * const mine = slots + (turn*L::W + w.pair*L::SIDES)*L::NJ*32;
    if constexpr (!L::PAIR) {
        if (L::TURNS == 1) {
            amp_sjm_bar(1 + w.pair, 32*L::SIDES); // everyone has read the slot
        } else {
            turn ^= 1;
        }
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            mine[(w.part*L::NJ + j)*32 + w.lane] = make_float4(s[j].x[0], s[j].x[1], s[j].x[2], s[j].x[3]);
        }
        amp_sjm_bar(1 + w.pair, 32*L::SIDES);
    }
    float top = -INFINITY;
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
        float4 y;
        if constexpr (L::PAIR) {
            y = make_float4(s[j].x[0], s[j].x[1], s[j].x[2], s[j].x[3]);
        } else {
            y = mine[j*32 + w.lane];
#pragma unroll
            for (int i = 1; i < L::SIDES; ++i) {
                const float4 z = mine[(i*L::NJ + j)*32 + w.lane];
                y.x += z.x;
                y.y += z.y;
                y.z += z.z;
                y.w += z.w;
            }
        }
        s[j].x[0] = t0*y.x - st.mx[j][0];
        s[j].x[1] = t0*y.y - st.mx[j][1];
        s[j].x[2] = t1*y.z - st.mx[j][0];
        s[j].x[3] = t1*y.w - st.mx[j][1];
        if (masked) {
            const float2 ma = __half22float2(m[j][0]);
            const float2 mb = __half22float2(m[j][1]);
            s[j].x[0] += AMP_SJM_LOG2*ma.x;
            s[j].x[1] += AMP_SJM_LOG2*ma.y;
            s[j].x[2] += AMP_SJM_LOG2*mb.x;
            s[j].x[3] += AMP_SJM_LOG2*mb.y;
        }
        top = fmaxf(top, fmaxf(fmaxf(s[j].x[0], s[j].x[1]), fmaxf(s[j].x[2], s[j].x[3])));
    }
    if (__any_sync(0xffffffffu, top > AMP_SJM_LAG || st.open != 0)) {
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            float d[2] = { fmaxf(s[j].x[0], s[j].x[2]), fmaxf(s[j].x[1], s[j].x[3]) };
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                d[0] = fmaxf(d[0], __shfl_xor_sync(0xffffffffu, d[0], o));
                d[1] = fmaxf(d[1], __shfl_xor_sync(0xffffffffu, d[1], o));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t bit = 1u << (2*j + i);
                if (st.open & bit) {
                    if (d[i] > -FLT_MAX) {
                        st.open &= ~bit;
                    } else {
                        d[i] = 0.0f;
                    }
                } else if (!(d[i] > AMP_SJM_LAG)) {
                    d[i] = 0.0f;
                }
            }
            if (__any_sync(0xffffffffu, d[0] != 0.0f || d[1] != 0.0f)) {
                const float f0 = exp2f(fminf(-d[0], 0.0f)); // the first maximum of a row may lie far below zero, its sums are zero then
                const float f1 = exp2f(fminf(-d[1], 0.0f));
                st.mx[j][0]  += d[0];
                st.mx[j][1]  += d[1];
                st.sum[j][0] *= f0;
                st.sum[j][1] *= f1;
                st.pz[j][0]  *= f0;
                st.pz[j][1]  *= f1;
#pragma unroll
                for (int i = 0; i < AMP_SJ_TILES; ++i) {
                    st.acc[i][j].x[0] *= f0;
                    st.acc[i][j].x[1] *= f1;
                    st.acc[i][j].x[2] *= f0;
                    st.acc[i][j].x[3] *= f1;
                }
                s[j].x[0] -= d[0];
                s[j].x[1] -= d[1];
                s[j].x[2] -= d[0];
                s[j].x[3] -= d[1];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            s[j].x[e] = exp2f(s[j].x[e]);
        }
        st.sum[j][0] += s[j].x[0] + s[j].x[2];
        st.sum[j][1] += s[j].x[1] + s[j].x[3];
    }
}

// weights of cells r and r + 8, times s0 and s1, as the right factor of V P
static __device__ __forceinline__ ggml_cuda_mma::tile<8, 8, half2> amp_sjm_factor(const ggml_cuda_mma::tile<16, 8, float> & p, const float s0, const float s1) {
    ggml_cuda_mma::tile<8, 8, half2> P;
    P.x[0] = ggml_cuda_movmatrix(__floats2half2_rn(p.x[0]*s0, p.x[1]*s0));
    P.x[1] = ggml_cuda_movmatrix(__floats2half2_rn(p.x[2]*s1, p.x[3]*s1));
    return P;
}

// The masks of cells p + r and p + r + 8 for the query rows of a lane
template <typename L>
static __device__ __forceinline__ void amp_sjm_masks(const amp_sj_args & a, const half * mask, const int row0, const amp_sjm_warp & w, half2 (&m)[L::NJ][2]) {
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
        const int    row = row0 + 8*j + 2*w.q;
        const half * m0  = mask + (size_t) min(row/a.gqa,       a.tokens - 1)*a.mask_stride + w.r;
        const half * m1  = mask + (size_t) min((row + 1)/a.gqa, a.tokens - 1)*a.mask_stride + w.r;
        m[j][0] = __halves2half2(m0[0], m1[0]);
        m[j][1] = __halves2half2(m0[8], m1[8]);
    }
}

// The strips i of [0, n) in which a mask of this warp's rows is not zero lie in [lo, hi). cells(i): the masks of the strip's 16 cells for the first token
template <typename L, typename F>
static __device__ __forceinline__ void amp_sjm_masked(const amp_sj_args & a, const int row0, const int n, const amp_sjm_warp & w, F cells, int & lo, int & hi) {
    const int first = min(row0/a.gqa, a.tokens - 1), last = min((row0 + 8*L::NJ - 1)/a.gqa, a.tokens - 1);
    lo = n;
    hi = 0;
    if (n <= 0) {
        return;
    }
    if (((uintptr_t) cells(0) | (a.mask_stride*sizeof(half))) % 16 != 0) {
        lo = 0;
        hi = n;
        return;
    }
    for (int i = w.lane; i < 2*n; i += 32) {
        const half * at = cells(i/2) + 8*(i & 1);
        uint32_t any = 0;
        for (int tok = first; tok <= last; tok += 4) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (tok + k <= last) {
                    const uint4 v = __ldg((const uint4 *) (at + (size_t) (tok + k)*a.mask_stride));
                    any |= v.x | v.y | v.z | v.w;
                }
            }
        }
        if (any != 0) {
            lo = min(lo, i/2);
            hi = max(hi, i/2 + 1);
        }
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
}

// Sealed cells, strips [s, s_end)
template <typename L, bool MAP>
static __device__ __forceinline__ void amp_sjm_records(const amp_sj_args & a, const half * mask, const int row0, const char * recs, const amp_sj_cut & c, const size_t rec_stride,
        int s, const int s_end, const amp_sjm_warp & w, char * mem, amp_sjm_state<L> & st, const amp_sj_home<L::RD> * home) {
    using namespace ggml_cuda_mma;
    constexpr int STRIP = 8*L::RD; // bytes of the K or V of 16 cells
    const amp_sj_layout<L::RD> at(c.G);
    const int G16 = c.G/16;
    float4 * const slots = (float4 *) (mem + L::SLOT);
    char *   const own   = mem + L::AREAS + w.pair/L::RT*L::AREA + w.warp%(L::SIDES*L::RT)*L::SCALE_BYTES;
    uint2 *  const ks    = (uint2 *) own;         // by pairs of channels: scales, zero points - 16 scales (the products get 16 + x)
    uint2 *  const vc    = (uint2 *) (own + 512); // by channel, twice each: scale, - 16 scales
    uint2 *  const cs    = (uint2 *) (own + 1536); // by cell of the record, of which there are 128: [32] scales of K, [32] scales of V, [32] zero points of V, four halves each

    int id = 0; // MAP: the record of the strip that comes next
    typename amp_sj_home<L::RD>::strip at_strip{};
    const auto record = [&](const int g) {
        if constexpr (MAP) { // where its channel scales lie
            id = c.table ? c.table[g] : g;
            return home->meta + (size_t) id*home->meta_stride;
        } else {
            return recs + (size_t) (c.table ? c.table[g] : g)*rec_stride;
        }
    };
    uint2    nks{}, nkz{}, nvc{}, ncs[3] = {}; // four channels or cells per lane, of the record that comes next
    uint32_t k[AMP_SJ_TILES], v[AMP_SJ_TILES];
    const int s0 = s;
    int      lo, hi;
    const auto masked = [&](const int strip) { return strip - s0 >= lo && strip - s0 < hi; };
    const auto load_scales = [&](const char * rec) {
        // a record keeps them in the order of the fragments: of K by q, then products and halves; of V by r, then products with both halves in a word
        const size_t kq = (L::RD/2)*w.q + 64*w.side + 8*w.r, vr = (L::RD/4)*(w.lane & 7) + 32*w.side + 8*(w.lane >> 3);
        nks = __ldg((const uint2 *) (rec + (MAP ? 0          : at.k_scale) + kq));
        nkz = __ldg((const uint2 *) (rec + (MAP ? 2*L::RD    : at.k_zero)  + kq));
        nvc = __ldg((const uint2 *) (rec + (MAP ? 4*L::RD    : at.v_ch)    + vr));
        if constexpr (MAP) { // of 128 cells, four per lane, each strip's with the strip
            const auto p = home->find(at, id, w.lane >> 2, G16, false);
            const uint2 * cells = (const uint2 *) p.tok + (w.lane & 3);
            ncs[0] = __ldg(cells);
            ncs[1] = __ldg((const uint2 *) ((const char *) cells + p.dvs));
            ncs[2] = __ldg((const uint2 *) ((const char *) cells + p.dvs + p.dvz));
        } else {
            ncs[0] = __ldg((const uint2 *) (rec + at.k_tok)   + w.lane);
            ncs[1] = __ldg((const uint2 *) (rec + at.v_scale) + w.lane);
            ncs[2] = __ldg((const uint2 *) (rec + at.v_zero)  + w.lane);
        }
    };
    const auto of_cell = [&](const int what, const int l, const int i) { return amp_sj_f(((const uint16_t *) (cs + 32*what))[16*l + w.r + 8*i]); };
    const auto load_k = [&](const char * rec, const int l) {
        if constexpr (MAP) {
            at_strip = home->find(at, id, l, G16, w.lane == 0);
        }
        const uint32_t * p = (const uint32_t *) ((MAP ? at_strip.k : rec + l*STRIP) + 1024*w.side) + w.lane;
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            k[i] = __ldg(p + 32*i);
        }
    };
    const auto load_v = [&](const char * rec, const int l) {
        const uint32_t * p = (const uint32_t *) ((MAP ? at_strip.v : rec + at.v + l*STRIP) + 1024*w.side) + w.lane;
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            v[i] = __ldg(p + 32*i);
        }
    };
    const auto zeros = [&] { // the zero points of V, which the products leave out
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            float z0 = st.pz[j][0], z1 = st.pz[j][1];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                z0 += __shfl_xor_sync(0xffffffffu, z0, o);
                z1 += __shfl_xor_sync(0xffffffffu, z1, o);
            }
#pragma unroll
            for (int i = 0; i < AMP_SJ_TILES; ++i) {
                const float lo = __half22float2(amp_sj_h2(vc[16*i + w.r].x)).x;
                const float hi = __half22float2(amp_sj_h2(vc[16*i + w.r + 8].x)).x;
                st.acc[i][j].x[0] += lo*z0;
                st.acc[i][j].x[1] += lo*z1;
                st.acc[i][j].x[2] += hi*z0;
                st.acc[i][j].x[3] += hi*z1;
            }
            st.pz[j][0] = st.pz[j][1] = 0.0f;
        }
    };

    const half2 minus = __floats2half2_rn(-16.0f, -16.0f);
    int  turn  = 0;
    int  g     = s/G16;
    int  l     = s - g*G16;
    bool fresh = true;
    bool any   = false;
    const char * rec = nullptr;
    if (s < s_end) {
        rec = record(g);
        load_scales(rec);
        load_k(rec, l);
        load_v(rec, l);
        amp_sjm_masked<L>(a, row0, s_end - s, w, [&](const int i) { return mask + c.S + 16*(s0 + i); }, lo, hi);
    }
    for (; s < s_end; ++s) {
        if (fresh) {
            if (any) {
                zeros();
                __syncwarp();
            }
            any = true;
            const int kn = 8*w.r + w.q, vn = 32*(w.lane >> 3) + (w.lane & 7);
            const auto k_pair = [](const uint32_t scale, const uint32_t zero) {
                const float2 x = __half22float2(amp_sj_h2(scale)), z = __half22float2(amp_sj_h2(zero));
                return make_uint2(scale, amp_h2u(z.x - 16.0f*x.x, z.y - 16.0f*x.y));
            };
            const auto v_pair = [&](const uint32_t u, const uint32_t pick) {
                const uint32_t x = __byte_perm(u, 0, pick);
                return make_uint2(x, amp_sjm_bits(__hmul2(amp_sj_h2(x), minus)));
            };
            ks[kn]     = k_pair(nks.x, nkz.x);
            ks[kn + 4] = k_pair(nks.y, nkz.y);
            vc[vn]      = v_pair(nvc.x, 0x1010);
            vc[vn + 8]  = v_pair(nvc.x, 0x3232);
            vc[vn + 16] = v_pair(nvc.y, 0x1010);
            vc[vn + 24] = v_pair(nvc.y, 0x3232);
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                cs[32*i + w.lane] = ncs[i];
            }
            __syncwarp();
        }
        const bool more = s + 1 < s_end;
        const int  here = l;
        fresh = ++l == G16;
        if (fresh) {
            l = 0;
            if (more) {
                rec = record(++g);
            }
        }

        tile<16, 8, float> p[L::NJ];
        tile<8, 8, half2> qn[L::NJ];
        if (L::PAIR) {
            amp_sjm_queries<L>(w, 0, qn);
        }
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            half2 x[4];
            amp_sjm_raw(k[i], w.one, x);
            tile<16, 8, half2> f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint2 n = ks[8*i + w.q + 4*e];
                f.x[2*e]     = __hfma2(x[2*e],     amp_sj_h2(n.x), amp_sj_h2(n.y));
                f.x[2*e + 1] = __hfma2(x[2*e + 1], amp_sj_h2(n.x), amp_sj_h2(n.y));
            }
            amp_sjm_scores<L>(w, i, f, qn, p);
        }
        {
            half2 m[L::NJ][2];
            if (masked(s)) {
                amp_sjm_masks<L>(a, mask + c.S + 16*s, row0, w, m);
            }
            amp_sjm_weights<L>(w, slots, turn, p, of_cell(0, here, 0), of_cell(0, here, 1), masked(s), m, st);
        }
        if (more) {
            load_k(rec, l); // K of the next strip arrives while the values are added up, its V while its scores are computed
        }

        const float s0 = of_cell(1, here, 0), s1 = of_cell(1, here, 1);
        const float z0 = of_cell(2, here, 0), z1 = of_cell(2, here, 1);
        tile<8, 8, half2> P[L::NJ];
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            st.pz[j][0] += p[j].x[0]*z0 + p[j].x[2]*z1;
            st.pz[j][1] += p[j].x[1]*z0 + p[j].x[3]*z1;
            P[j] = amp_sjm_factor(p[j], s0, s1);
        }
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            half2 x[4];
            amp_sjm_raw(v[i], w.one, x);
            tile<16, 8, half2> f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint2 n = vc[16*i + w.r + 8*e];
                f.x[e]     = __hfma2(x[e],     amp_sj_h2(n.x), amp_sj_h2(n.y));
                f.x[e + 2] = __hfma2(x[e + 2], amp_sj_h2(n.x), amp_sj_h2(n.y));
            }
#pragma unroll
            for (int j = 0; j < L::NJ; ++j) {
                mma(st.acc[i][j], f, P[j]);
            }
        }
        if (more) {
            if (fresh) {
                load_scales(rec);
            }
            load_v(rec, l);
        }
    }
    if (any) {
        zeros();
    }
}

// The cells that are not sealed, rows of q8_0: strips t, t + 1, .. below t1. For the shapes in which no two warps need the same 128 channels of a cell
template <typename L>
static __device__ __forceinline__ void amp_sjm_rows_own(const amp_sj_args & a, const amp_sj_user & u, const int hk, const int row0, const amp_sj_cut & c, int t, const int t1,
        const amp_sjm_warp & w, char * mem, amp_sjm_state<L> & st) {
    using namespace ggml_cuda_mma;
    constexpr int GW    = L::SIDES*L::RT;       // warps that share the cells
    constexpr int UNIT  = L::PAIR ? 8 : 16;     // bytes of a copy: the second head of a pair lies 8 bytes off
    constexpr int UNITS = 16*(L::CROW/UNIT);
    const int ct    = w.pair/L::RT;
    const int bar   = 5 + ct;
    const int unit0 = (w.warp - ct*GW)*32 + w.lane;
    float4 * const slots = (float4 *) (mem + L::SLOT);
    char *   const kr    = mem + L::AREAS + ct*L::AREA;
    char *   const vr    = kr + 16*L::CROW;
    const auto stage = [&](char * to, const char * from, const size_t nb1) {
        const uint32_t to_s = (uint32_t) __cvta_generic_to_shared(to);
#pragma unroll
        for (int i = 0; i < (UNITS + 32*GW - 1)/(32*GW); ++i) {
            const int n = unit0 + 32*GW*i;
            if (n < UNITS) {
                const int    cell = n/(L::CROW/UNIT);
                const char * at   = from + (size_t) cell*nb1 + UNIT*(n - cell*(L::CROW/UNIT));
#ifdef CP_ASYNC_AVAILABLE
                if constexpr (L::PAIR) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(to_s + UNIT*n), "l"(at) : "memory");
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to_s + UNIT*n), "l"(at) : "memory");
                }
#else
                GGML_UNUSED_VARS(to_s, at);
#endif
            }
        }
#ifdef CP_ASYNC_AVAILABLE
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    const size_t half_row = L::PAIR ? (hk & 1)*L::CROW : 0;
    const char * kh = u.k + (size_t) (L::PAIR ? hk >> 1 : hk)*a.nbk2 + half_row;
    const char * vh = u.v + (size_t) (L::PAIR ? hk >> 1 : hk)*a.nbv2 + half_row;
    half2 m[L::NJ][2];
    const int from = t;
    int lo, hi;
    const auto masked = [&](const int strip) { return strip - from >= lo && strip - from < hi; };
    if (t < t1) {
        const int p = c.cell(t);
        stage(kr, kh + (size_t) c.row(p)*a.nbk1, a.nbk1);
        stage(vr, vh + (size_t) c.row(p)*a.nbv1, a.nbv1);
        amp_sjm_masked<L>(a, row0, t1 - t, w, [&](const int i) { return u.mask + c.cell(from + i); }, lo, hi);
        if (masked(t)) {
            amp_sjm_masks<L>(a, u.mask + p, row0, w, m);
        }
    }
    int turn = 0;
    for (; t < t1; ++t) {
        amp_sjm_wait(false); // K, two copies are on their way
        amp_sjm_bar(bar, 32*GW);
        const char * at = kr + w.r*L::CROW + 34*4*w.part; // cell r, this side
        tile<16, 8, float> p[L::NJ];
        tile<8, 8, half2> qn[L::NJ];
        if (L::PAIR) {
            amp_sjm_queries<L>(w, 0, qn);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const char *   x0 = at + 34*b;
            const char *   x1 = x0 + 8*L::CROW;
            const uint32_t d0 = *(const uint16_t *) x0*0x10001u;
            const uint32_t d1 = *(const uint16_t *) x1*0x10001u;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int n = 2 + 16*i + 2*w.q;
                tile<16, 8, half2> f;
                f.x[0] = amp_u2h(amp_q8_f16(*(const uint16_t *) (x0 + n)     ^ 0x8080u, false, d0));
                f.x[1] = amp_u2h(amp_q8_f16(*(const uint16_t *) (x1 + n)     ^ 0x8080u, false, d1));
                f.x[2] = amp_u2h(amp_q8_f16(*(const uint16_t *) (x0 + n + 8) ^ 0x8080u, false, d0));
                f.x[3] = amp_u2h(amp_q8_f16(*(const uint16_t *) (x1 + n + 8) ^ 0x8080u, false, d1));
                amp_sjm_scores<L>(w, 2*b + i, f, qn, p);
            }
        }
        amp_sjm_weights<L>(w, slots, turn, p, 1.0f, 1.0f, masked(t), m, st);
        if (L::RT > 1) {
            amp_sjm_bar(bar, 32*GW); // the other team has read K as well
        }
        const bool more = t + 1 < t1;
        if (more) {
            const int n = c.cell(t + 1);
            stage(kr, kh + (size_t) c.row(n)*a.nbk1, a.nbk1);
            if (masked(t + 1)) {
                amp_sjm_masks<L>(a, u.mask + n, row0, w, m);
            }
        }
        amp_sjm_wait(!more); // V
        amp_sjm_bar(bar, 32*GW);
        tile<8, 8, half2> P[L::NJ];
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            P[j] = amp_sjm_factor(p[j], 1.0f, 1.0f);
        }
        const char * vt = vr + 2*w.q*L::CROW + 34*4*w.part; // cell 2q
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const char * y[4] = { vt + 34*b, vt + 34*b + L::CROW, vt + 34*b + 8*L::CROW, vt + 34*b + 9*L::CROW };
            const uint32_t d0 = *(const uint16_t *) y[0] | ((uint32_t) *(const uint16_t *) y[1] << 16);
            const uint32_t d1 = *(const uint16_t *) y[2] | ((uint32_t) *(const uint16_t *) y[3] << 16);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                tile<16, 8, half2> f;
#pragma unroll
                for (int e = 0; e < 4; ++e) { // channel r + 8 (e & 1), cells 2q, 2q + 1 and + 8
                    const int      n = 2 + 16*i + w.r + 8*(e & 1);
                    const uint32_t z = (uint32_t) *(const uint8_t *) (y[2*(e >> 1)] + n) | ((uint32_t) *(const uint8_t *) (y[2*(e >> 1) + 1] + n) << 8);
                    f.x[e] = amp_u2h(amp_q8_f16(z ^ 0x8080u, false, e >> 1 ? d1 : d0));
                }
#pragma unroll
                for (int j = 0; j < L::NJ; ++j) {
                    mma(st.acc[2*b + i][j], f, P[j]);
                }
            }
        }
        amp_sjm_bar(bar, 32*GW);
        if (more) {
            const int n = c.cell(t + 1);
            stage(vr, vh + (size_t) c.row(n)*a.nbv1, a.nbv1);
        }
    }
}

// The cells that are not sealed, rows of q8_0: strips t, t + 1, .. below t1. The RT warps that share 128 channels of a run unpack them once for all of them, into shared
// memory as F16, and load the factors of both products from there. That goes by parts, K or V of 16 cells and 128/HALVES channels: while part c is used, the raw bytes of
// part c + 2 or a later one are on their way, one block of 32 values per lane
template <typename L>
static __device__ __forceinline__ void amp_sjm_rows_shared(const amp_sj_args & a, const amp_sj_user & u, const int hk, const int row0, const amp_sj_cut & c, const int t0, const int t1,
        const amp_sjm_warp & w, char * mem, amp_sjm_state<L> & st) {
    using namespace ggml_cuda_mma;
    constexpr int HALVES = L::RAW_HALVES;
    constexpr int PARTS  = 2*HALVES;       // of a strip
    constexpr int UNITS  = 16/HALVES;      // of 8 values, of a cell
    constexpr int BLOCKS = 4/HALVES;       // of 32 values, of a cell
    constexpr int WARPS  = 2/HALVES;       // that unpack a part
    constexpr int SHIFTS = L::RT/WARPS;    // they take turns
    static_assert(L::RT > 1, "more than one warp per 128 channels");
    const int ct    = w.pair/L::RT;
    const int me    = w.pair % L::RT;
    const int bar   = 5 + ct*L::SIDES + w.part;
    char * const buf = mem + L::AREAS + ct*L::AREA + w.part*2*L::RAW_PART;
    const uint32_t buf_s = (uint32_t) __cvta_generic_to_shared(buf);
    const int idx   = (me % WARPS)*32 + w.lane;
    const int cell  = idx/BLOCKS;
    const size_t side = (L::PAIR ? hk & 1 : w.part)*136;
    const char * kh = u.k + (size_t) (L::PAIR ? hk >> 1 : hk)*a.nbk2 + side;
    const char * vh = u.v + (size_t) (L::PAIR ? hk >> 1 : hk)*a.nbv2 + side;
    const int parts = (t1 - t0)*PARTS;

    const auto mine  = [&](const int n) { return n < parts && me/WARPS == n % SHIFTS; };
    const auto block = [&](const int n) { return idx % BLOCKS + (n % HALVES)*BLOCKS; };
    uint4 raw[3] = {};
    const auto request = [&](const int n) {
        if (!mine(n)) {
            return;
        }
        const bool   of_v = n % PARTS >= HALVES;
        const size_t row  = c.row(c.cell(t0 + n/PARTS) + cell);
        const uint4 * at  = (const uint4 *) (((uintptr_t) ((of_v ? vh + row*a.nbv1 : kh + row*a.nbk1) + 34*block(n))) & ~(uintptr_t) 15);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            raw[i] = __ldg(at + i);
        }
    };
    const auto unpack = [&](const int n) {
        if (!mine(n)) {
            return;
        }
        uint32_t x[12] = { raw[0].x, raw[0].y, raw[0].z, raw[0].w, raw[1].x, raw[1].y, raw[1].z, raw[1].w, raw[2].x, raw[2].y, raw[2].z, raw[2].w };
        const int b = block(n);
        if (w.side & 1) { // 136 = 8 mod 16
#pragma unroll
            for (int i = 0; i < 10; ++i) {
                x[i] = x[i + 2];
            }
        }
        // the block begins at byte 2b with its scale
        const uint32_t d = __byte_perm(b & 2 ? x[1] : x[0], 0, b & 1 ? 0x3232 : 0x1010);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            x[i] = b > 0 ? x[i + 1] : x[i];
        }
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            x[i] = b == 3 && i < 8 ? x[i + 1] : x[i];
        }
        char * const to = buf + (n & 1)*L::RAW_PART + cell*16*UNITS;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t y0 = __byte_perm(x[2*i],     x[2*i + 1], b & 1 ? 0x3210 : 0x5432) ^ 0x80808080u;
            const uint32_t y1 = __byte_perm(x[2*i + 1], x[2*i + 2], b & 1 ? 0x3210 : 0x5432) ^ 0x80808080u;
            ((uint4 *) to)[(4*(b % BLOCKS) + i) ^ (cell & 7)] = make_uint4(amp_q8_f16(y0, false, d), amp_q8_f16(y0, true, d), amp_q8_f16(y1, false, d), amp_q8_f16(y1, true, d));
        }
    };
    // channel tile i of a part as a left factor: cells x channels, or channels x cells
    const auto factor = [&](const int n, const int i, tile<16, 8, half2> & f) {
        const int g = w.lane & 7, hi = (w.lane >> 3) & 1, up = w.lane >> 4;
        const uint32_t from = buf_s + (n & 1)*L::RAW_PART;
        if (n % PARTS < HALVES) {
            amp_sjm_ldm_x4(f.x[0], f.x[1], f.x[2], f.x[3], from + (uint32_t) ((g + 8*hi)*16*UNITS + 16*((2*i + up) ^ g)));
        } else {
            amp_sjm_ldm_x4_trans(f.x[0], f.x[1], f.x[2], f.x[3], from + (uint32_t) ((g + 8*up)*16*UNITS + 16*((2*i + hi) ^ g)));
        }
    };

    if (parts <= 0) {
        return;
    }
    half2 m[L::NJ][2];
    int lo, hi;
    amp_sjm_masked<L>(a, row0, t1 - t0, w, [&](const int i) { return u.mask + c.cell(t0 + i); }, lo, hi);
    request(0);
    unpack(0);
    request(1);
    unpack(1);
    amp_sjm_bar(bar, 32*L::RT);
    for (int i = 2; i < 2 + SHIFTS; ++i) {
        request(i);
    }
    int turn = 0;
    int n    = 0;
    const auto done = [&] { // with part n
        amp_sjm_bar(bar, 32*L::RT); // everyone is done with it, and part n + 1 is there
        if (mine(n + 2)) {
            unpack(n + 2);
            request(n + 2 + SHIFTS);
        }
        ++n;
    };
    for (int t = t0; t < t1; ++t) {
        const bool masked = t - t0 >= lo && t - t0 < hi;
        if (masked) {
            amp_sjm_masks<L>(a, u.mask + c.cell(t), row0, w, m);
        }
        tile<16, 8, float> p[L::NJ];
        tile<8, 8, half2> qn[L::NJ];
        if (L::PAIR) {
            amp_sjm_queries<L>(w, 0, qn);
        }
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            tile<16, 8, half2> f;
            factor(n, i % (AMP_SJ_TILES/HALVES), f);
            amp_sjm_scores<L>(w, i, f, qn, p);
            if (i == AMP_SJ_TILES/HALVES - 1 && HALVES > 1) {
                done();
            }
        }
        amp_sjm_weights<L>(w, (float4 *) (mem + L::SLOT), turn, p, 1.0f, 1.0f, masked, m, st);
        done();
        tile<8, 8, half2> P[L::NJ];
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            P[j] = amp_sjm_factor(p[j], 1.0f, 1.0f);
        }
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            tile<16, 8, half2> f;
            factor(n, i % (AMP_SJ_TILES/HALVES), f);
#pragma unroll
            for (int j = 0; j < L::NJ; ++j) {
                mma(st.acc[i][j], f, P[j]);
            }
            if (i == AMP_SJ_TILES/HALVES - 1 && HALVES > 1) {
                done();
            }
        }
        done();
    }
}

// The arguments of one user stay in constant memory
template <bool MS>
static __device__ __forceinline__ decltype(auto) amp_sjm_user(const amp_sj_args & a, const int st) {
    if constexpr (MS) {
        return amp_sj_pick<true>(a, st);
    } else {
        return (a.user[0]);
    }
}

// MS: several users, each with a cache, records and a descriptor of his own: blockIdx.z
template <typename L, bool MAP, bool MS>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_many_kernel(const amp_sj_args a) {
    extern __shared__ __align__(256) char mem[];
    const int usr = MS ? (int) blockIdx.z : 0;
    const int hk = blockIdx.y;
    const int b  = blockIdx.x;
    const auto & u = amp_sjm_user<MS>(a, usr);
    const amp_sj_cut c(a, u, L::CT*a.blocks);
    const int rows = a.r; // query heads per KV head x tokens
    amp_sjm_warp w;
    w.warp = threadIdx.y;
    w.lane = threadIdx.x;
    w.r    = w.lane >> 2;
    w.q    = w.lane & 3;
    w.part = w.warp % L::SIDES;
    w.side = L::PAIR ? hk & 1 : w.part;
    w.pair = w.warp/L::SIDES;
    const int ct   = w.pair/L::RT;
    const int row0 = 8*L::NJ*(w.pair % L::RT);
    w.sq = (uint32_t) __cvta_generic_to_shared(mem) + (uint32_t) ((row0 + 8*(w.lane >> 4) + (w.lane & 7))*L::QROW + 256*w.part + 16*(((w.lane >> 3) & 1) ^ (w.lane & 7)));
    w.one = amp_sj_magic(a, 0x4C004C00u);

    // the queries in the basis of the cache, times scale
    const float scale = a.scale*AMP_SJM_LOG2;
    constexpr int OWN  = L::ROWS/L::W;
    constexpr int STEP = OWN % 4 == 0 ? 4 : OWN % 3 == 0 ? 3 : OWN; // so many rows are on their way at once
    static_assert(OWN % STEP == 0, "a step stays within the rows of the block");
    for (int i0 = 0; i0 < OWN; i0 += STEP) {
        float4 x[STEP][L::SIDES] = {};
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int row = (i0 + i)*L::W + w.warp;
            if (row < rows) {
                const float4 * at = (const float4 *) (a.q + (size_t) (usr*a.tokens + row/a.gqa)*a.nbqt + (size_t) (hk*a.gqa + row%a.gqa)*a.nbq) + w.lane;
#pragma unroll
                for (int e = 0; e < L::SIDES; ++e) {
                    x[i][e] = __ldg(at + 32*e);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int row = (i0 + i)*L::W + w.warp;
            if constexpr (L::PAIR) {
                x[i][0] = amp_rotate<0>(x[i][0], w.lane);
            } else {
                amp_rotate_sides(x[i], w.lane);
            }
#pragma unroll
            for (int e = 0; e < L::SIDES; ++e) {
                uint2 * to = (uint2 *) (mem + row*L::QROW + 256*e + 16*((w.lane >> 1) ^ (row & 7)));
                to[w.lane & 1] = make_uint2(amp_h2u(x[i][e].x*scale, x[i][e].y*scale), amp_h2u(x[i][e].z*scale, x[i][e].w*scale));
            }
        }
    }

    amp_sjm_state<L> st;
    st.open = (1u << 2*L::NJ) - 1;
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
        st.mx [j][0] = st.mx [j][1] = 0.0f;
        st.sum[j][0] = st.sum[j][1] = 0.0f;
        st.pz [j][0] = st.pz [j][1] = 0.0f;
    }
    __syncthreads();
    const int run = L::CT*b + ct;
    if (run < c.nb) {
        const int    rh     = L::PAIR ? hk >> 1 : hk; // head of the records
        const size_t stride = (size_t) (L::PAIR ? a.hkv/2 : a.hkv)*c.size;
        if constexpr (MAP) {
            const amp_sj_home<L::RD> home(a.tier, rh, c.size, stride, hk == 0 && w.part == 0 && row0 == 0);
            amp_sjm_records<L, true>(a, u.mask, row0, nullptr, c, 0, c.body*run/c.nb, c.body*(run + 1)/c.nb, w, mem, st, &home);
        } else {
            amp_sjm_records<L, false>(a, u.mask, row0, a.body + rh*c.size, c, stride, c.body*run/c.nb, c.body*(run + 1)/c.nb, w, mem, st, nullptr);
        }
    } else if constexpr (L::RT == 1) {
        amp_sjm_rows_own<L>   (a, u, hk, row0, c, c.rows*(run - c.nb)/c.nr, c.rows*(run - c.nb + 1)/c.nr, w, mem, st);
    } else {
        amp_sjm_rows_shared<L>(a, u, hk, row0, c, c.rows*(run - c.nb)/c.nr, c.rows*(run - c.nb + 1)/c.nr, w, mem, st);
    }

    // the teams of a block add up, 8 rows per warp at a time
#pragma unroll
    for (int j = 0; j < 2*L::NJ; ++j) {
        if (st.open >> j & 1) {
            st.mx[j/2][j%2] = -FLT_MAX/2;
        }
    }
    __syncthreads();
    float (* const smax)[32] = (float (*)[32]) (mem + L::MAX);
    float (* const ssum)[32] = smax + L::W/L::SIDES;
    if (w.part == 0 && w.r == 0) {
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
            smax[w.pair][8*j + 2*w.q]     = st.mx[j][0];
            smax[w.pair][8*j + 2*w.q + 1] = st.mx[j][1];
        }
    }
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) { // here every lane has its own cells
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            st.sum[j][0] += __shfl_xor_sync(0xffffffffu, st.sum[j][0], o);
            st.sum[j][1] += __shfl_xor_sync(0xffffffffu, st.sum[j][1], o);
        }
    }
    __syncthreads();
    const size_t base = (size_t) ((usr*a.hkv + hk)*a.blocks + b)*L::ROWS;
    const int    rt   = w.pair % L::RT;
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
        float f[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float m = -FLT_MAX/2;
#pragma unroll
            for (int i = 0; i < L::CT; ++i) {
                m = fmaxf(m, smax[i*L::RT + rt][8*j + 2*w.q + e]);
            }
            f[e] = exp2f(st.mx[j][e] - m);
        }
        if (w.part == 0 && w.r == 0) {
            ssum[w.pair][8*j + 2*w.q]     = st.sum[j][0]*f[0];
            ssum[w.pair][8*j + 2*w.q + 1] = st.sum[j][1]*f[1];
        }
        float (* const so)[8][128] = (float (*)[8][128]) mem; // [warp][row][channel]
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                so[w.warp][2*w.q + (e & 1)][16*i + w.r + 8*(e >> 1)] = st.acc[i][j].x[e]*f[e & 1];
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = ct; n < 8; n += L::CT) {
            const int row = row0 + 8*j + n;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < L::CT; ++i) {
                const float4 y = ((const float4 *) so[(i*L::RT + rt)*L::SIDES + w.part][n])[w.lane];
                x.x += y.x;
                x.y += y.y;
                x.z += y.z;
                x.w += y.w;
            }
            if (row < rows) {
                ((float4 *) (a.part + (base + row)*L::D + 128*w.part))[w.lane] = x;
            }
        }
        __syncthreads();
    }
    if (w.part == 0 && ct == 0) {
        const int row = row0 + w.lane;
        if (w.lane < 8*L::NJ && row < rows) {
            float m = -FLT_MAX/2, z = 0.0f;
#pragma unroll
            for (int i = 0; i < L::CT; ++i) {
                m  = fmaxf(m, smax[i*L::RT + rt][w.lane]);
                z += ssum[i*L::RT + rt][w.lane];
            }
            a.part_ms[base + row] = make_float2(m, z);
        }
    }
}

static constexpr int AMP_SJM_BLOCKS = 64; // per KV head at most

// One block per query row: the blocks of its KV head added up, up to 32*HALVES of them, the rotation back, and the 8-bit activation if the next product wants it
template <typename L, int fmt, int HALVES>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_many_sum(const amp_sj_args a) {
    constexpr int W = AMP_ATTN_WARPS;
    __shared__ __align__(16) float4 part[W][L::SIDES][32];
    const int row  = blockIdx.x;
    const int hk   = blockIdx.y;
    const int st   = blockIdx.z;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const size_t at = (size_t) (st*a.hkv + hk)*a.blocks*L::ROWS + row;
    float2 ms[HALVES];
    float  m = -FLT_MAX/2;
#pragma unroll
    for (int k = 0; k < HALVES; ++k) {
        const int n = 32*k + lane;
        ms[k] = n < a.blocks ? a.part_ms[at + (size_t) n*L::ROWS] : make_float2(-FLT_MAX/2, 0.0f);
        m     = fmaxf(m, ms[k].x);
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    float f[HALVES], z = 0.0f;
#pragma unroll
    for (int k = 0; k < HALVES; ++k) {
        f[k] = exp2f(ms[k].x - m);
        z   += f[k]*ms[k].y;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        z += __shfl_xor_sync(0xffffffffu, z, o);
    }
    float4 x[L::SIDES] = {};
#pragma unroll
    for (int i = 0; i < 32*HALVES/W; ++i) {
        const int n = i*W + warp;
        if (n < a.blocks) {
            const float g = __shfl_sync(0xffffffffu, f[n/32], n % 32);
#pragma unroll
            for (int e = 0; e < L::SIDES; ++e) {
                const float4 y = ((const float4 *) (a.part + (at + (size_t) n*L::ROWS)*L::D + 128*e))[lane];
                x[e].x += g*y.x;
                x[e].y += g*y.y;
                x[e].z += g*y.z;
                x[e].w += g*y.w;
            }
        }
    }
#pragma unroll
    for (int e = 0; e < L::SIDES; ++e) {
        part[warp][e][lane] = x[e];
    }
    __syncthreads();
    if (warp == 0) {
        const float inv = z > 0.0f ? 1.0f/z : 0.0f; // no visible cell: zeros
#pragma unroll
        for (int e = 0; e < L::SIDES; ++e) {
            float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < W; ++i) {
                const float4 v = part[i][e][lane];
                y.x += v.x;
                y.y += v.y;
                y.z += v.z;
                y.w += v.w;
            }
            x[e] = make_float4(y.x*inv, y.y*inv, y.z*inv, y.w*inv);
        }
        if constexpr (L::PAIR) {
            x[0] = amp_rotate<1>(x[0], lane);
        } else {
            amp_rotate_sides(x, lane);
        }
        const int tok = st*a.tokens + row/a.gqa;
        const int h   = hk*a.gqa + row%a.gqa;
#pragma unroll
        for (int e = 0; e < L::SIDES; ++e) {
            *((float4 *) (a.dst + (size_t) (tok*a.heads + h)*L::D) + 32*e + lane) = x[e];
            if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
                amp_act_store<fmt>(x[e], h*(L::D/4) + 32*e + lane, true, a.act + tok*a.act_stride, a.heads*L::D);
            }
        }
    }
    amp_pf_line(a.pf, ((st*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x)*(32*W) + warp*32 + lane);
}

template <typename L, int HALVES>
static void amp_sjm_launch_sum(ggml_backend_cuda_context & ctx, const amp_sj_args & a, const int users) {
    const ggml_cuda_kernel_launch_params lp(dim3(a.r, a.hkv, users), dim3(32, AMP_ATTN_WARPS, 1), 0, ctx.stream());
    if (a.act) {
        ggml_cuda_kernel_launch(amp_sj_many_sum<L, GGML_CUDA_AMP_FMT_K64, HALVES>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sj_many_sum<L, GGML_CUDA_AMP_FMT_NONE, HALVES>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename L, bool MAP, bool MS>
static void amp_sjm_launch_parts(ggml_backend_cuda_context & ctx, const amp_sj_args & a, const int users) {
    static std::atomic_flag sized[GGML_CUDA_MAX_DEVICES] = {};
    if (!sized[ctx.device].test_and_set()) { // more than 48 KB have to be asked for
        CUDA_CHECK(cudaFuncSetAttribute(amp_sj_many_kernel<L, MAP, MS>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM));
    }
    ggml_cuda_kernel_launch(amp_sj_many_kernel<L, MAP, MS>, ggml_cuda_kernel_launch_params(dim3(a.blocks, a.hkv, users), dim3(32, AMP_ATTN_WARPS, 1), L::SMEM, ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
}

template <typename L, bool MS>
static void amp_sjm_launch(ggml_backend_cuda_context & ctx, amp_sj_args a, const int users) {
    const size_t rows = (size_t) users*a.hkv*a.blocks*L::ROWS;
    ggml_cuda_pool_alloc<char> part(ctx.pool(), rows*(L::D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + rows*L::D*sizeof(float));
    if (a.tier.map) {
        if constexpr (L::SIDES <= 2) { // the strips on the card are those of records of 256 channels
            amp_sjm_launch_parts<L, true, MS>(ctx, a, users);
        }
    } else {
        amp_sjm_launch_parts<L, false, MS>(ctx, a, users);
    }
    a.blocks > 32 ? amp_sjm_launch_sum<L, 2>(ctx, a, users) : amp_sjm_launch_sum<L, 1>(ctx, a, users);
}

template <int SIDES, bool MS = false>
static void amp_sjm_launch_rows(ggml_backend_cuda_context & ctx, const amp_sj_args & a, const int users = 1) {
    if constexpr (SIDES == 1) {
        if (a.r > 64) {
            a.r > 96 ? amp_sjm_launch<amp_sjm<1, 4, 4>, MS>(ctx, a, users) : amp_sjm_launch<amp_sjm<1, 4, 3>, MS>(ctx, a, users);
            return;
        }
    }
    switch ((a.r + 7)/8) {
        case 1: case 2: amp_sjm_launch<amp_sjm<SIDES, 1, 2>, MS>(ctx, a, users); break;
        case 3:         amp_sjm_launch<amp_sjm<SIDES, 1, 3>, MS>(ctx, a, users); break;
        case 4:         amp_sjm_launch<amp_sjm<SIDES, 1, 4>, MS>(ctx, a, users); break;
        case 5: case 6: amp_sjm_launch<amp_sjm<SIDES, 2, 3>, MS>(ctx, a, users); break;
        default:        amp_sjm_launch<amp_sjm<SIDES, 2, 4>, MS>(ctx, a, users); break;
    }
}

bool ggml_cuda_amp_sj_many_pairs() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJ_WIDE");
        return e && *e ? (atoi(e) & 32) != 0 : !ggml_defaults_legacy();
    }();
    return on;
}

int ggml_cuda_amp_sj_many_users_rows() {
    static const int rows = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJ_MANY_USERS");
        return e && *e && atoi(e) != 0 ? 128 : 8;
    }();
    return rows;
}

void ggml_cuda_amp_sj_many(ggml_backend_cuda_context & ctx, amp_sj_args a, const int D, const int users) {
    static const int per_card = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_MANY_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 80; }();
    static const int cost     = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_MANY_RING");   return e && *e ? std::max(atoi(e), 1) : 0;  }();
    const int heads = a.hkv*users;
    a.blocks    = std::min(std::max((per_card + heads/2)/heads, 2), AMP_SJM_BLOCKS);
    a.ring_cost = cost ? cost : a.r <= 32 ? 3 : 2; // with more query rows the products take most of the time, and they cost the same in both runs
    if (users > 1) {
        GGML_ASSERT(D == 128 ? a.r <= 128 : a.r > 8 && a.r <= 16);
        switch (D) {
            case 512: amp_sjm_launch<amp_sjm<4, 1, 2>, true>(ctx, a, users); break;
            case 256: amp_sjm_launch<amp_sjm<2, 1, 2>, true>(ctx, a, users); break;
            default:  amp_sjm_launch_rows<1, true>(ctx, a, users); break;
        }
        static std::atomic_flag logged[3][GGML_CUDA_AMP_SJ_USERS + 1] = {}; // a line for every number of users
        if (!logged[D/256][users].test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_WARN("[AMP_SJ_MANY_USERS] decode attention of several users on SJ-KVaRN 4/4 caches of %s in one launch, one read for the query heads of a KV head "
                    "(%d user(s), %d KV heads x %d, %d token(s) each, %d cells); %s turns it off\n", D == 512 ? "512-wide heads" : D == 256 ? "256-wide heads" : "128-wide head pairs",
                    users, a.hkv, a.gqa, a.tokens, a.user[0].n_kv, D == 128 ? "GGML_CUDA_AMP_SJ_MANY_USERS=0" : "GGML_CUDA_AMP_SJ_WIDE_JOIN=0");
        }
        return;
    }
    switch (D) {
        case 512: amp_sjm_launch_rows<4>(ctx, a); break;
        case 256: amp_sjm_launch_rows<2>(ctx, a); break;
        default:  amp_sjm_launch_rows<1>(ctx, a); break;
    }
    static std::atomic_flag logged[3] = {};
    if (!logged[D/256].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ_MANY] decode attention of 9 or more query rows per KV head on an SJ-KVaRN 4/4 cache of %d-wide heads, one read for all (%d KV heads x %d, %d token(s), %d cells); "
                "GGML_CUDA_AMP_SJ_WIDE without %d turns it off\n", D, a.hkv, a.gqa, a.tokens, a.user[0].n_kv, D == 512 ? 8 : D == 256 ? 16 : 32);
    }
}
