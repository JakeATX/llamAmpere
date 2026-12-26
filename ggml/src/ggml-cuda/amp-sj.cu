// See amp-sj.cuh
#include "amp-sj.cuh"
#include "amp-attn-q8-kernel.cuh"
#include "amp-rot.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"
#include "ggml-sjkvarn.h"
#include "mma.cuh"
#include "q8p.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdlib>
#include <cstring>

// Records of a pair head hold 256 channels: 16 channel tiles of 16, a KV head has 8 of them. A strip is 16 cells; its K and its V are 8 lines of 128
// bytes per KV head, line c the fragments of channel tile c, one word per lane (m16n8k16, A = cells x channels for K, channels x cells for V).
static constexpr int AMP_SJ_D     = 128;
static constexpr int AMP_SJ_TILES = 8;
static constexpr int AMP_SJ_STRIP = 2048; // bytes of the K or V of a pair head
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
};

static __device__ __forceinline__ half2 amp_sj_h2(const uint32_t u) {
    return amp_u2h(u);
}

// four pairs of 4-bit values of a word as F16, 1024 + 16*x each. The 1024 are taken out of the F32 sums later: 16*x keeps them small against the rest
static __device__ __forceinline__ void amp_sj_raw(const uint32_t w, half2 (&r)[4]) {
    constexpr uint32_t magic = 0x64006400u, nibble = 0x00F000F0u;
    r[0] = amp_sj_h2(((w << 4) & nibble) | magic);
    r[1] = amp_sj_h2(( w       & nibble) | magic);
    r[2] = amp_sj_h2(((w >> 4) & nibble) | magic);
    r[3] = amp_sj_h2(((w >> 8) & nibble) | magic);
}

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
    const auto load = [&](amp_sj_tile & t, const char * rec, const int l, const int s) { // strip s, number l of its record
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            t.m[0][e] = m0[16*s + r + 8*e];
            t.m[1][e] = MT ? m1[16*s + r + 8*e] : t.m[0][e];
        }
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

    uint4 n4[2] = {}, ks4[4] = {}, kz4[4] = {}; // channel scales of V, scales and zero points of K, of the record that begins with `next`
    const auto scales = [&](const char * rec) {
        const uint4 * vn  = (const uint4 *) (rec + at.v_ch    + 64*r  + 32*side);
        const uint4 * ksp = (const uint4 *) (rec + at.k_scale + 128*q + 64*side);
        const uint4 * kzp = (const uint4 *) (rec + at.k_zero  + 128*q + 64*side);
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
            amp_sj_raw(c.k[i], f.x);
            mma(kq, f, qp[i]);
        }
        const float t0 = 0.0625f*amp_sj_f(c.tok[0]);
        const float t1 = 0.0625f*amp_sj_f(c.tok[1]);
        const float ma = __half2float(c.m[0][0]);
        const float mb = __half2float(c.m[0][1]);
        kq.x[0] = t0*(kq.x[0] + c_r[0]) + ma;
        kq.x[1] = t0*(kq.x[1] + c_r[1]) + (MT ? __half2float(c.m[1][0]) : ma);
        kq.x[2] = t1*(kq.x[2] + c_r[0]) + mb;
        kq.x[3] = t1*(kq.x[3] + c_r[1]) + (MT ? __half2float(c.m[1][1]) : mb);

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
            amp_sj_raw(c.v[i], f.x);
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
    using S_rec  = amp_attn_sums<D>;
    using S_ring = typename R::sums;
    __shared__ __align__(16) char mem[sizeof(S_rec) > sizeof(S_ring) ? sizeof(S_rec) : sizeof(S_ring)]; // first the queries, then the sums of the warps
    const amp_sj_user u = amp_sj_pick<MS>(a, st);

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

    { // the queries in the basis of the cache, times scale, as the block wants them
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (warp < a.r) {
            x = __ldg((const float4 *) (a.q + (size_t) (st*a.tokens + warp/a.gqa)*a.nbqt + (size_t) (hk*a.gqa + warp%a.gqa)*a.nbq) + lane);
        }
        x = amp_rotate<0>(x, lane);
        x = make_float4(x.x*a.scale, x.y*a.scale, x.z*a.scale, x.w*a.scale);
        if (b < nb) {
            ((float4 *) mem)[warp*(D/4) + lane] = x;
        } else {
            R::put_query(mem, warp, lane, x);
        }
    }

    float bm = -INFINITY;
    __syncthreads();
    if (b < nb) {
        ggml_cuda_mma::tile<16, 8, float> acc[AMP_SJ_TILES];
        float mx[2]  = { -FLT_MAX/2, -FLT_MAX/2 };
        float sum[2] = {};
        S_rec & so = *(S_rec *) mem;
        const float (* sq)[D] = (const float (*)[D]) mem;
        const int s0 = body*(W*b + warp    )/(W*nb);
        const int s1 = body*(W*b + warp + 1)/(W*nb);
        const char * recs = a.body + (size_t) (hk >> 1)*size;
        amp_sj_records<MT>(a, u.mask, sq, recs, table, (size_t) (a.hkv/2)*size, S, G, side, s0, s1, acc, mx, sum);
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
                ((float *) &so.x[warp][(i & 1)*(D/32) + (n >> 2)][4*j + (i >> 1)])[n & 3] = acc[i].x[e]*f[e & 1];
            }
        }
        if (lane < 4) {
            ssum[warp][2*q]     = sum[0]*f[0];
            ssum[warp][2*q + 1] = sum[1]*f[1];
        }
        __syncthreads();
        amp_attn_block_out<D>(a, st*a.hkv + hk, b, bm, ssum, so);
    } else {
        const size_t half_k = side*R::ROW;
        const char * kh = u.k + (size_t) (hk >> 1)*a.nbk2 + half_k;
        const char * vh = u.v + (size_t) (hk >> 1)*a.nbv2 + half_k;
        const half * mh = u.mask + (size_t) (g < a.r ? g/a.gqa : 0)*a.mask_stride;
        uint32_t qa[R::NQ][2];
#pragma unroll
        for (int s = 0; s < R::NQ; ++s) {
            R::get_query(qa[s], mem, g, s, q);
        }
        float o[R::NO][2] = {};
        float mx  = -INFINITY;
        float sum = 0.0f;
        const int t0 = rows*(b - nb)/nr;
        const int t1 = rows*(b - nb + 1)/nr;
        amp_attn_sum<R>(a, qa, t0 + warp, t1, [&](const int t) {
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
        S_ring & so = *(S_ring *) mem;
        R::put(so, warp, o, f, g, q);
        if (q == 0) {
            ssum[warp][g] = sum*f;
        }
        __syncthreads();
        amp_attn_block_out<D>(a, st*a.hkv + hk, b, bm, ssum, so);
    }

    amp_attn_head_out<D>(a, st*a.hkv + hk, [&](float4 x, const int qh, const int d4, const bool mine) { // one warp per query row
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

bool ggml_cuda_amp_sj_on(const int device) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJ");
        return !e || !*e ? !ggml_defaults_legacy() : atoi(e) != 0;
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return on && ampere_mma_available(cc) && cc >= 800 && cc < 890;
}

// one user's part of the run
static bool amp_sj_user_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run, const ggml_tensor * fa) {
    const ggml_tensor * q    = run.q;
    const ggml_tensor * k    = fa->src[1];
    const ggml_tensor * v    = fa->src[2];
    const ggml_tensor * m    = fa->src[3];
    const ggml_tensor * body = fa->src[5];
    const ggml_tensor * desc = fa->src[6];
    if (m == nullptr || body == nullptr || desc == nullptr || fa->src[4] != nullptr) {
        return false;
    }
    for (int i = 7; i < GGML_MAX_SRC; ++i) {
        if (fa->src[i] != nullptr) {
            return false; // picked rows, LSA, log-sum-exp
        }
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) fa->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) fa->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) fa->op_params + 2, sizeof(float));
    const int32_t n_kv = ggml_get_op_params_i32(fa, 6);
    if (max_bias != 0.0f || softcap != 0.0f || ggml_get_op_params_i32(fa, 5) != ((4 << 8) | 4) || n_kv <= 0 || n_kv % 16 != 0 || n_kv > (1 << 24) ||
            ggml_get_op_params_i32(fa, 7) != 0) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) {
        int32_t p = ggml_get_op_params_i32(fa, i);
        if (i == GGML_INK_SJ_D128_PARAM && ggml_flash_attn_ext_is_ink_sj_d128(fa)) { // says what this launch is about: pairs of 128 in the basis of the cache
            if (!ggml_flash_attn_ext_is_ink_sj_d128_basis128(fa) || ggml_flash_attn_ext_is_ink_sj_d128_kplain(fa)) {
                return false;
            }
            p &= ~(GGML_INK_SJ_D128_MASK | GGML_INK_SJ_D128_BASIS128_BIT);
        }
        if (p == 0 || i == 5 || i == 6 || i == GGML_INKSJ_PARAM || i == 12 /* users of the rows, a hint */) {
            continue;
        }
        if (i != GGML_FA_MASK_ARBITRARY_PARAM || p != GGML_FA_MASK_ARBITRARY_BIT) {
            return false;
        }
    }
    const int64_t H = run.H, T = run.T, P = k->ne[2], Hkv = 2*P;
    const bool    q8 = k->type == GGML_TYPE_Q8_0;
    if ((!q8 && k->type != GGML_TYPE_F16) || v->type != k->type || k->ne[0] != 2*AMP_SJ_D || v->ne[0] != 2*AMP_SJ_D || k->ne[3] != 1 || v->ne[3] != 1 ||
            v->ne[2] != P || v->ne[1] != k->ne[1] || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != k->nb[0] || H % Hkv != 0 || H/Hkv*T > 8 ||
            run.users*Hkv > AMP_SJ_MAX_HKV || m->type != GGML_TYPE_F16 || m->ne[0] < n_kv || m->ne[1] < T || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(half) ||
            q->type != GGML_TYPE_F32 || q->nb[0] != sizeof(float) || run.dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(run.dst) ||
            body->type != GGML_TYPE_I8 || !ggml_is_contiguous(body) || desc->type != GGML_TYPE_I32 || desc->ne[1] != 1) {
        return false;
    }
    const uintptr_t al    = (uintptr_t) q->data | q->nb[2] | (q->ne[3] > 1 ? q->nb[3] : 0) | (uintptr_t) run.dst->data | (uintptr_t) body->data;
    const uintptr_t al_kv = (uintptr_t) k->data | k->nb[1] | k->nb[2] | (uintptr_t) v->data | v->nb[1] | v->nb[2];
    if (al % 16 != 0 || al_kv % (q8 ? 8 : 16) != 0 || (uintptr_t) m->data % 4 != 0) {
        return false; // the low bits of body mark records that live elsewhere
    }
    for (const ggml_tensor * t : { q, k, v, m, body, desc, (const ggml_tensor *) run.dst }) {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        if (ggml_cuda_q8p_buffer_device(base->buffer) != ctx.device) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_amp_sj_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run) {
    if (!ggml_cuda_amp_sj_on(ctx.device)) {
        return false;
    }
    const ggml_tensor * f0 = run.fa[0];
    for (int s = 0; s < run.users; ++s) {
        const ggml_tensor * fa = run.fa[s];
        if (!amp_sj_user_fits(ctx, run, fa)) {
            return false;
        }
        // one cache and one set of records, the users' rows and descriptors apart
        if (memcmp(fa->op_params, f0->op_params, sizeof(float)) != 0 || fa->src[5] != f0->src[5] || fa->src[1]->type != f0->src[1]->type ||
                !ggml_are_same_shape(fa->src[1], f0->src[1]) || fa->src[1]->nb[1] != f0->src[1]->nb[1] || fa->src[1]->nb[2] != f0->src[1]->nb[2] ||
                fa->src[2]->nb[1] != f0->src[2]->nb[1] || fa->src[2]->nb[2] != f0->src[2]->nb[2] || (run.T > 1 && fa->src[3]->nb[1] != f0->src[3]->nb[1])) {
            return false;
        }
    }
    return true;
}

template <template <int> class ring, bool MT, bool MS>
static void amp_sj_launch_fmt(const amp_sj_args & a, const ggml_cuda_kernel_launch_params & lp) {
    if (a.act) {
        ggml_cuda_kernel_launch(amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_K64,  MT, MS>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sj_kernel<ring, GGML_CUDA_AMP_FMT_NONE, MT, MS>, lp, a);
    }
}

template <template <int> class ring>
static void amp_sj_launch(const amp_sj_args & a, const bool mt, const bool ms, const ggml_cuda_kernel_launch_params & lp) {
    if (mt) {
        ms ? amp_sj_launch_fmt<ring, true,  true>(a, lp) : amp_sj_launch_fmt<ring, true,  false>(a, lp);
    } else {
        ms ? amp_sj_launch_fmt<ring, false, true>(a, lp) : amp_sj_launch_fmt<ring, false, false>(a, lp);
    }
}

void ggml_cuda_amp_sj(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run, char * act, const size_t act_stride, const ggml_cuda_amp_pf & pf) {
    const ggml_tensor * fa = run.fa[0];
    const ggml_tensor * k  = fa->src[1];
    const ggml_tensor * v  = fa->src[2];
    const bool q8 = k->type == GGML_TYPE_Q8_0;
    amp_sj_args a{};
    a.q    = (const char *) run.q->data;
    a.nbq  = run.q->nb[2];
    a.nbqt = run.q->nb[3];
    a.nbk1 = k->nb[1];
    a.nbk2 = k->nb[2];
    a.nbv1 = v->nb[1];
    a.nbv2 = v->nb[2];
    a.mask_stride = fa->src[3]->nb[1]/sizeof(half);
    a.dst  = (float *) run.dst->data;
    a.body = (const char *) fa->src[5]->data;
    for (int s = 0; s < run.users; ++s) {
        const ggml_tensor * f = run.fa[s];
        a.user[s] = { (const char *) f->src[1]->data, (const char *) f->src[2]->data, (const half *) f->src[3]->data, (const int32_t *) f->src[6]->data,
                ggml_get_op_params_i32(f, 6) };
    }
    a.hkv  = (int) (2*k->ne[2]);
    a.gqa  = (int) (run.H/a.hkv);
    a.tokens = (int) run.T;
    a.r    = (int) (a.gqa*run.T);
    a.heads = (int) run.H;
    memcpy(&a.scale, fa->op_params, sizeof(float));
    static const int per_card = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 64; }();
    static const int ring     = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_RING");   return e && *e ? std::max(atoi(e), 1) : 0;  }();
    const int heads = a.hkv*(int) run.users;
    a.blocks    = std::min(std::max((per_card + heads/2)/heads, 2), AMP_ATTN_BLOCKS);
    a.ring_cost = ring ? ring : (q8 ? 5 : 8);
    a.act        = act;
    a.act_stride = act_stride;
    a.pf         = pf;
    a.count      = ggml_cuda_amp_attn_counters(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) heads*a.blocks*8*(AMP_SJ_D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) heads*a.blocks*8*AMP_SJ_D*sizeof(float));
    const ggml_cuda_kernel_launch_params lp(dim3(a.blocks, a.hkv, run.users), dim3(32, AMP_ATTN_WARPS, 1), 0, ctx.stream());
    if (q8) {
        amp_sj_launch<amp_cache_q8>(a, run.T > 1, run.users > 1, lp);
    } else {
        amp_sj_launch<amp_cache_f16>(a, run.T > 1, run.users > 1, lp);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ] one-launch decode attention on an SJ-KVaRN 4/4 cache of 128-wide head pairs (%d KV heads x %d, %d user(s), %d token(s), %d cells, %s in "
                "front of the records); GGML_CUDA_AMP_SJ=0 turns it off\n", a.hkv, a.gqa, (int) run.users, (int) run.T, a.user[0].n_kv, ggml_type_name(k->type));
    }
}
