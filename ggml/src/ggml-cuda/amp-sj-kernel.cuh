#pragma once
// Parts of the decode launches on an SJ-KVaRN 4/4 cache: amp-sj.cu (pairs of 128-wide heads in a record) and amp-sj-wide.cu (heads of 256 and 512)
#include "amp-sj.cuh"
#include "amp-attn-q8-kernel.cuh"
#include "ggml-inksj.h"
#include "ggml-sjkvarn.h"
#include "kv-tier-buf.cuh"
#include "mma.cuh"

#include <cfloat>
#include <climits>
#include <cstring>

// Records hold 256 channels, 16 channel tiles of 16: a pair of KV heads of 128, or one of 256 of which a warp takes 8 tiles; or 512 channels of one head. A strip is 16 cells; its K and its V are 8 lines of 128
// bytes per 128 channels, line c the fragments of channel tile c, one word per lane (m16n8k16, A = cells x channels for K, channels x cells for V).
static constexpr int AMP_SJ_D     = 128;
static constexpr int AMP_SJ_TILES = 8;
static constexpr int AMP_SJ_MAX_HKV = 256; // counters per stream, see ggml_cuda_amp_attn_counters

struct amp_sj_user {
    const char *    k;          // the rows not sealed
    const char *    v;
    const half *    mask;
    const int32_t * desc;
    int             n_kv;
};

struct amp_sj_args : amp_attn_args { // nbk2, nbv2: pair head; mask_stride: from token to token; r = gqa*tokens; k, v, mask, n_kv: see user
    amp_sj_user     user[GGML_CUDA_AMP_SJ_USERS];
    const char *    body;
    size_t          nbqt;       // bytes from token to token
    int             gqa;
    int             tokens;     // of a user
    int             heads;      // query heads of a token
    int             ring_cost;  // of a strip of cells that are not sealed, in half strips of a record
    ggml_cuda_kv_tier_strips tier; // set: the records lie as kv-tier-buf.cu keeps them, see amp_sj_home
};

void ggml_cuda_amp_sj_launch_old(const amp_sj_args & a, bool q8, bool mt, bool ms, const ggml_cuda_kernel_launch_params & lp); // as ggml_cuda_amp_attn_launch_old

static __device__ __forceinline__ half2 amp_sj_h2(const uint32_t u) {
    return amp_u2h(u);
}

// four pairs of 4-bit values of a word as F16, 1024 + 16*x each. The 1024 are taken out of the F32 sums later: 16*x keeps them small against the rest.
// magic: amp_sj_magic(0x64006400), 1024 twice
static __device__ __forceinline__ void amp_sj_raw(const uint32_t w, const uint32_t magic, half2 (&r)[4]) {
    constexpr uint32_t nibble = 0x00F000F0u;
    r[0] = amp_sj_h2(((w << 4) & nibble) | magic);
    r[1] = amp_sj_h2(( w       & nibble) | magic);
    r[2] = amp_sj_h2(((w >> 4) & nibble) | magic);
    r[3] = amp_sj_h2(((w >> 8) & nibble) | magic);
}

// The constant in a register: an instruction takes one constant, with two the masking and the or are two instructions
static __device__ __forceinline__ uint32_t amp_sj_magic(const amp_sj_args & a, const uint32_t magic) {
    return magic | (uint32_t) min(a.tokens, 0); // tokens > 0, which the compiler does not know
}

template <int RD>
struct amp_sj_layout { // byte offsets in a record of RD channels and G cells
    int v, k_scale, k_zero, k_tok, v_ch, v_scale, v_zero;
    __device__ __forceinline__ explicit amp_sj_layout(const int G) {
        v       = RD/2*G;
        k_scale = RD*G;
        k_zero  = k_scale + 2*RD;
        k_tok   = k_zero  + 2*RD;
        v_ch    = k_tok   + 2*G;
        v_scale = v_ch    + 2*RD;
        v_zero  = v_scale + 2*G;
    }
};

// Records that do not all lie on the card. It holds the channel scales of every record and, in slots, copies of single strips: K, V, then the scales of K, scales
// and zero points of V of the 16 cells. Host memory, which the card reads over the bus, holds every record. A strip without a slot is read there, and each strip that
// is read leaves a note in want: ggml_cuda_kv_tier_graph_begin gives slots to those without one before the next graph.
template <int RD>
struct amp_sj_home {
    static constexpr int SLOT = 16*RD + 96, META = 6*RD; // bytes per head
    const char *    card;
    const char *    host;
    const char *    meta;
    const int32_t * table; // by strip: its slot, < 0: none
    uint8_t *       want;
    int32_t *       flag;
    size_t          slot_stride, host_stride, meta_stride;

    struct strip {
        const char * k;
        const char * v;
        const char * tok; // then vs - tok, vz - vs
        int          dvs, dvz;
    };
    // head: of the records. note: this warp speaks for the strip
    __device__ __forceinline__ amp_sj_home(const ggml_cuda_kv_tier_strips & t, const int head, const size_t head_bytes, const size_t rec_stride, const bool note) {
        const ggml_cuda_qsa_clock_map & m = t.map->base;
        card        = m.card + (size_t) head*SLOT;
        host        = m.host + (size_t) head*head_bytes;
        meta        = m.meta + (size_t) head*META;
        table       = m.table;
        want        = note ? t.want : nullptr;
        flag        = t.flag;
        slot_stride = (size_t) m.heads*SLOT;
        meta_stride = (size_t) m.heads*META;
        host_stride = rec_stride;
    }
    // strip l of record r, which has n of them; lane: one lane leaves the note
    __device__ __forceinline__ strip find(const amp_sj_layout<RD> & at, const int r, const int l, const int n, const bool lane) const {
        const int u    = r*n + l;
        const int slot = __ldg(table + u);
        if (want != nullptr && lane) {
            want[u] = 1;
            if (slot < 0) {
                *flag = 1;
            }
        }
        if (slot >= 0) {
            const char * p = card + (size_t) slot*slot_stride;
            return { p, p + 8*RD, p + 16*RD, 32, 32 };
        }
        const char * p = host + (size_t) r*host_stride;
        return { p + l*8*RD, p + at.v + l*8*RD, p + at.k_tok + 32*l, at.v_scale - at.k_tok, at.v_zero - at.v_scale };
    }
};

struct amp_sj_tile {
    uint32_t k[AMP_SJ_TILES];
    uint32_t v[AMP_SJ_TILES];
    uint16_t tok[2], vs[2], vz[2]; // of cells r and r + 8
    half     m[2][2];              // their mask values, for the two query rows of a lane
};

static __device__ __forceinline__ float amp_sj_f(const uint16_t u) {
    half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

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

// Which cells a block takes: the first nb blocks of a KV head the sealed ones, `body` strips of 16 in records, the other nr those in front of them (sink) and
// behind them (ring), `rows` strips
struct amp_sj_cut {
    int             S, cap, B, G, size;
    const int32_t * table;
    int             body, sink, rows, nr, nb;
    int             first, wrap; // of the rows

    // n: the runs that share the cells, nr of them take rows, nb records
    __device__ __forceinline__ amp_sj_cut(const amp_sj_args & a, const amp_sj_user & u, const int n) {
        S     = __ldg(u.desc + GGML_SJKVARN_DESC_S);
        cap   = __ldg(u.desc + GGML_SJKVARN_DESC_CAP);
        B     = __ldg(u.desc + GGML_SJKVARN_DESC_B);
        G     = __ldg(u.desc + GGML_SJKVARN_DESC_G);
        size  = __ldg(u.desc + GGML_SJKVARN_DESC_RECBYTES);
        table = __ldg(u.desc + GGML_SJKVARN_DESC_TABLE) ? u.desc + GGML_SJKVARN_DESC_N_ENTRIES : nullptr;
        const int flags = __ldg(u.desc + GGML_INKSJ_DESC_FLAGS);
        const int far   = flags >> GGML_INKSJ_FAR_END_SHIFT;
        const int end = far > 0 ? min(u.n_kv, max(B, 16*((far + 15)/16))) : u.n_kv;
        body = (B - S)/16;
        sink = S/16;
        rows = sink + (end - B)/16;
        first = 0;
        wrap  = INT_MAX;
        if (flags & GGML_INKSJ_DESC_FLAG_ARC) { // the ring of a sliding window: only the strips with visible cells
            const uint32_t arc = (uint32_t) __ldg(u.desc + GGML_SJKVARN_DESC_B_OLD);
            first = arc & 0xffff;
            wrap  = min((__ldg(u.desc + GGML_SJKVARN_DESC_N) + 15)/16, rows);
            rows  = arc >> 16;
        }
        nr   = n;
        if (body > 0) { // the slowest run counts: of the two whole numbers around the even share the one whose slowest run has less to do
            const int all = rows*a.ring_cost + 2*body;
            const int lo  = min(max(rows*a.ring_cost*n/all, 1), n - 1);
            const int hi  = min(lo + 1, n - 1);
            nr = rows == 0 ? 0 : rows*a.ring_cost*(n - hi) > 2*body*lo ? hi : lo;
        }
        nb = n - nr;
    }
    // strip t of `rows`: its first cell, and the row that holds it
    __device__ __forceinline__ int cell(const int t) const {
        const int i = first + t < wrap ? first + t : first + t - wrap;
        return i < sink ? 16*i : B + 16*(i - sink);
    }
    __device__ __forceinline__ int row(const int p) const {
        return p < S ? p : S + (p - S)%cap;
    }
};

// One team's share of the sealed cells: strips [s, s_end). Columns 2q and 2q + 1 of the products are query rows. acc[c]: channels 16c + r and 16c + r + 8.
// MT: more than one token, the two rows of a lane may look through different masks. RD: channels of a record. sq: the queries, rows of DQ values. side: which
// 128 channels of the record. MAP: the strips lie where home says, else in the records at recs
template <bool MT, int RD = 2*AMP_SJ_D, bool MAP = false, int DQ, typename J>
static __device__ __forceinline__ void amp_sj_records(const amp_sj_args & a, const half * mask, const float (*sq)[DQ], const char * recs, const int32_t * table,
        const size_t rec_stride, const int S, const int G, const int side, int s, const int s_end, J & team, ggml_cuda_mma::tile<16, 8, float> (&acc)[AMP_SJ_TILES],
        float (&mx)[2], float (&sum)[2], const amp_sj_home<RD> * home = nullptr) {
    using namespace ggml_cuda_mma;
    const int lane = threadIdx.x;
    const int r    = lane >> 2; // cell or channel; query row of the query fragments
    const int q    = lane & 3;
    const int G16  = G/16;
    constexpr int STRIP = 8*RD; // bytes of the K or V of 16 cells
    const amp_sj_layout<RD> at(G);
    const half * m0 = mask + (size_t) (MT ? min(2*q/a.gqa, a.tokens - 1) : 0)*a.mask_stride + S;
    const half * m1 = MT ? mask + (size_t) min((2*q + 1)/a.gqa, a.tokens - 1)*a.mask_stride + S : m0;
    const uint32_t magic = amp_sj_magic(a, 0x64006400u);

    int id = 0; // MAP: the record of the strip that comes next
    const auto record = [&](const int g) {
        if constexpr (MAP) { // where its channel scales lie
            id = table ? table[g] : g;
            return home->meta + (size_t) id*home->meta_stride;
        } else {
            return recs + (size_t) (table ? table[g] : g)*rec_stride;
        }
    };
    const auto load = [&](amp_sj_tile & t, const char * rec, const int l, const int s) { // strip s, number l of its record
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            t.m[0][e] = m0[16*s + r + 8*e];
            t.m[1][e] = MT ? m1[16*s + r + 8*e] : t.m[0][e];
        }
        const uint32_t * k;
        const uint32_t * v;
        const char *     tok;
        int dvs = at.v_scale - at.k_tok, dvz = at.v_zero - at.v_scale;
        if constexpr (MAP) {
            const typename amp_sj_home<RD>::strip p = home->find(at, id, l, G16, lane == 0);
            k   = (const uint32_t *) (p.k + side*(8*AMP_SJ_D)) + lane;
            v   = (const uint32_t *) (p.v + side*(8*AMP_SJ_D)) + lane;
            tok = p.tok;
            dvs = p.dvs;
            dvz = p.dvz;
        } else {
            k   = (const uint32_t *) (rec + l*STRIP + side*(8*AMP_SJ_D)) + lane;
            v   = (const uint32_t *) ((const char *) k + at.v);
            tok = rec + at.k_tok + 32*l;
        }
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
            t.tok[e] = __ldg((const uint16_t *) tok + r + 8*e);
            t.vs[e]  = __ldg((const uint16_t *) (tok + dvs) + r + 8*e);
            t.vz[e]  = __ldg((const uint16_t *) (tok + dvs + dvz) + r + 8*e);
        }
    };

    tile<8, 8, half2> qp[AMP_SJ_TILES];
    float c_r[2] = {};                  // what the sums with raw K lack: 16 x the zero points, less 1024 per value
    float ps[2] = {}, pz[2] = {};       // sums over this lane's cells of weight*scale and weight*zero of V since the record began
    uint32_t vch[AMP_SJ_TILES];         // channel scales of V of the current record

    uint4 n4[2] = {}, ks4[4] = {}, kz4[4] = {}; // channel scales of V, scales and zero points of K, of the record that begins with `next`
    const auto scales = [&](const char * rec) {
        const uint4 * vn  = (const uint4 *) (rec + (MAP ? 4*RD : at.v_ch)    + (RD/4)*r + 32*side);
        const uint4 * ksp = (const uint4 *) (rec + (MAP ? 0    : at.k_scale) + (RD/2)*q + 64*side);
        const uint4 * kzp = (const uint4 *) (rec + (MAP ? 2*RD : at.k_zero)  + (RD/2)*q + 64*side);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ks4[i] = __ldg(ksp + i);
            kz4[i] = __ldg(kzp + i);
        }
        n4[0] = __ldg(vn);
        n4[1] = __ldg(vn + 1);
    };
    amp_sj_tile next;
    int g = s/G16;  // record and strip of `next`
    int l = s - g*G16;
    const char * rec_next = nullptr;
    if (s < s_end) {
        rec_next = record(g);
        scales(rec_next);
        load(next, rec_next, l, s);
    }
    bool fresh = true; // `next` starts a record
    bool first = true;
    for (; s < s_end; ++s) {
        const amp_sj_tile c = next;
        const bool        change = fresh;
        if (s + 1 < s_end) {
            fresh = ++l == G16;
            if (fresh) {
                l = 0;
                rec_next = record(++g);
            }
            load(next, rec_next, l, s + 1);
        }
        const bool ahead = fresh && s + 1 < s_end;

        if (change) {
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

        if (ahead) { // a record's scales are requested one strip early, as its first strip
            scales(rec_next);
        }
        tile<16, 8, float> kq;
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            tile<16, 8, half2> f;
            amp_sj_raw(c.k[i], magic, f.x);
            mma(kq, f, qp[i]);
        }
        const float t0 = 0.0625f*amp_sj_f(c.tok[0]);
        const float t1 = 0.0625f*amp_sj_f(c.tok[1]);
        const float ma = __half2float(c.m[0][0]);
        const float mb = __half2float(c.m[0][1]);
        kq.x[0] += c_r[0];
        kq.x[1] += c_r[1];
        kq.x[2] += c_r[0];
        kq.x[3] += c_r[1];
        team(kq.x[0], kq.x[1], kq.x[2], kq.x[3]);
        kq.x[0] = t0*kq.x[0] + ma;
        kq.x[1] = t0*kq.x[1] + (MT ? __half2float(c.m[1][0]) : ma);
        kq.x[2] = t1*kq.x[2] + mb;
        kq.x[3] = t1*kq.x[3] + (MT ? __half2float(c.m[1][1]) : mb);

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
            amp_sj_raw(c.v[i], magic, f.x);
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

// The sums of a warp over the records go to their place in shared memory (as amp_cache_f16::put leaves them), scaled to the maxima m2 of the block
template <int D>
static __device__ __forceinline__ void amp_sj_put(amp_attn_sums<D> & so, const ggml_cuda_mma::tile<16, 8, float> (&acc)[AMP_SJ_TILES], const float (&f)[2]) {
    const int g = threadIdx.x >> 2;
    const int q = threadIdx.x & 3;
#pragma unroll
    for (int i = 0; i < AMP_SJ_TILES; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { // channel w*16 + n of query row j
            const int j = 2*q + (e & 1);
            const int n = g + 8*(e >> 1);
            ((float *) &so.x[threadIdx.y][(i & 1)*(D/32) + (n >> 2)][4*j + (i >> 1)])[n & 3] = acc[i].x[e]*f[e & 1];
        }
    }
}
