// See amp-sj.cuh: several tokens at once, heads of 256 or 512 (9 to 64 query rows per KV head) or of 128 (9 to 128)
#include "amp-sj-many.cuh"
#include "amp-attn.cuh"
#include "amp-rot.cuh"
#include "q8p.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

// The launch of amp-sj-wide.cu reads the cache once per token. This one reads it once for all: a warp takes 128 of the channels of 16 cells and up to 32 query
// rows, as groups of 8 (a product of 16 x 16 with 16 x 8). K and V are the left factor of both products, so their values are unpacked once, in registers right in
// front of the products, and the tensor cores never wait for it. The queries lie in shared memory. SIDES warps with all channels of the same cells form a team and
// add up their scores there. Up to 32 rows: every team has cells of its own; more: two or four teams share the cells and have 32 rows each.
// Heads of 128 lie in the cache as pairs of 256 channels: a block takes one of them, a team is one warp and has no scores to add up.
// A block has sealed cells (records) or the others (rows of q8_0), as in amp-sj.cu. A second launch adds up the blocks and rotates the results back.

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
    static constexpr int SCALE = SLOT + (PAIR ? 0 : TURNS*W*NJ*512); // records: [W] scales and zero points of K, twice the scales of V, for 128 channels
    static constexpr int SCALE_BYTES = 4*256;
    static constexpr int CROW  = 34*(D/32);           // bytes of a head of one q8_0 cell
    static constexpr int RAW   = SCALE;               // rows: [CT] K and V of 16 cells
    static constexpr int END   = SCALE + (W*SCALE_BYTES > CT*32*CROW ? W*SCALE_BYTES : CT*32*CROW);
    static constexpr int SUMS  = W*8*128*4;           // at the end the memory serves for the sums of 8 rows per warp
    static constexpr int MAX   = END > SUMS ? END : SUMS; // [W/SIDES][32] maximum, [W/SIDES][32] sum
    static constexpr int SMEM  = MAX + 2*(W/SIDES)*32*4;
    static_assert(SMEM <= 102400, "shared memory of a block");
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
    float mx [L::NJ][2];
    float sum[L::NJ][2];
    float pz [L::NJ][2]; // weights times the zero points of V, over the cells of this lane
};

struct amp_sjm_warp { // where a warp stands
    int lane, r, q, warp, pair;
    int side; // which 128 channels of a record
    int part; // which 128 channels of the head
    uint32_t sq; // the queries in shared memory, those channels
};

// product i of the scores: the left factor K[cells][16 channels], the right one from shared memory
template <typename L>
static __device__ __forceinline__ void amp_sjm_scores(const amp_sjm_warp & w, const int i, const ggml_cuda_mma::tile<16, 8, half2> & f, ggml_cuda_mma::tile<16, 8, float> (&kq)[L::NJ]) {
    using namespace ggml_cuda_mma;
#pragma unroll
    for (int j = 0; j < L::NJ; j += 2) {
        // lanes 0-7, 8-15: channels 16i .. and 16i + 8 .. of the rows 8j ..; 16-23, 24-31: of the rows behind them. Eight values lie at (unit ^ row & 7)
        const int row = 8*(j + (j + 1 < L::NJ ? w.lane >> 4 : 0)) + (w.lane & 7);
        const int u   = (2*i + ((w.lane >> 3) & 1)) ^ (w.lane & 7);
        tile<8, 8, half2> a, b;
        amp_sjm_ldm_x4(a.x[0], a.x[1], b.x[0], b.x[1], w.sq + (uint32_t) (row*L::QROW + 16*u));
        mma(kq[j], f, a);
        if (j + 1 < L::NJ) {
            mma(kq[j + 1], f, b);
        }
    }
}

// Scores of the team > weights. m: the masks of cells r and r + 8 for the two rows of a lane. Returns the weights in s
template <typename L>
static __device__ __forceinline__ void amp_sjm_weights(const amp_sjm_warp & w, float4 * slots, int & turn, ggml_cuda_mma::tile<16, 8, float> (&s)[L::NJ],
        const float t0, const float t1, const half2 (&m)[L::NJ][2], amp_sjm_state<L> & st) {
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
        const float2 ma = __half22float2(m[j][0]);
        const float2 mb = __half22float2(m[j][1]);
        s[j].x[0] = t0*y.x + ma.x;
        s[j].x[1] = t0*y.y + ma.y;
        s[j].x[2] = t1*y.z + mb.x;
        s[j].x[3] = t1*y.w + mb.y;
        float n0 = fmaxf(fmaxf(s[j].x[0], s[j].x[2]), st.mx[j][0]);
        float n1 = fmaxf(fmaxf(s[j].x[1], s[j].x[3]), st.mx[j][1]);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, o));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, o));
        }
        if (__any_sync(0xffffffffu, n0 != st.mx[j][0] || n1 != st.mx[j][1])) {
            const float f0 = __expf(st.mx[j][0] - n0);
            const float f1 = __expf(st.mx[j][1] - n1);
            st.mx[j][0]   = n0;
            st.mx[j][1]   = n1;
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
        }
        s[j].x[0] = __expf(s[j].x[0] - n0);
        s[j].x[1] = __expf(s[j].x[1] - n1);
        s[j].x[2] = __expf(s[j].x[2] - n0);
        s[j].x[3] = __expf(s[j].x[3] - n1);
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

// Sealed cells, strips [s, s_end)
template <typename L>
static __device__ __forceinline__ void amp_sjm_records(const amp_sj_args & a, const half * mask, const int row0, const char * recs, const amp_sj_cut & c, const size_t rec_stride,
        int s, const int s_end, const amp_sjm_warp & w, char * mem, amp_sjm_state<L> & st) {
    using namespace ggml_cuda_mma;
    constexpr int STRIP = 8*L::RD; // bytes of the K or V of 16 cells
    const amp_sj_layout<L::RD> at(c.G);
    const int G16 = c.G/16;
    float4 * const slots = (float4 *) (mem + L::SLOT);
    char *   const own   = mem + L::SCALE + w.warp*L::SCALE_BYTES;
    half2 *  const ks    = (half2 *) own;         // by pairs of channels
    half2 *  const kz    = (half2 *) (own + 256);
    half2 *  const vc    = (half2 *) (own + 512); // by channel, twice each

    const auto record = [&](const int g) { return recs + (size_t) (c.table ? c.table[g] : g)*rec_stride; };
    uint2    nks{}, nkz{}, nvc{}; // four channels per lane, of the record that comes next
    uint32_t k[AMP_SJ_TILES], v[AMP_SJ_TILES], tok = 0, vs = 0, vz = 0;
    half2    m[L::NJ][2];
    const auto load_scales = [&](const char * rec) {
        // a record keeps them in the order of the fragments: of K by q, then products and halves; of V by r, then products with both halves in a word
        const size_t kq = (L::RD/2)*w.q + 64*w.side + 8*w.r, vr = (L::RD/4)*(w.lane & 7) + 32*w.side + 8*(w.lane >> 3);
        nks = __ldg((const uint2 *) (rec + at.k_scale + kq));
        nkz = __ldg((const uint2 *) (rec + at.k_zero  + kq));
        nvc = __ldg((const uint2 *) (rec + at.v_ch    + vr));
    };
    const auto pair_of = [&](const char * rec, const int from, const int l) { // the values of cells r and r + 8
        const uint16_t * p = (const uint16_t *) (rec + from) + 16*l + w.r;
        return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 8) << 16);
    };
    const auto load_k = [&](const char * rec, const int l, const int strip) {
        const uint32_t * p = (const uint32_t *) (rec + l*STRIP + 1024*w.side) + w.lane;
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            k[i] = __ldg(p + 32*i);
        }
        tok = pair_of(rec, at.k_tok, l);
        amp_sjm_masks<L>(a, mask + c.S + 16*strip, row0, w, m);
    };
    const auto load_v = [&](const char * rec, const int l) {
        const uint32_t * p = (const uint32_t *) (rec + at.v + l*STRIP + 1024*w.side) + w.lane;
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            v[i] = __ldg(p + 32*i);
        }
        vs = pair_of(rec, at.v_scale, l);
        vz = pair_of(rec, at.v_zero,  l);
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
            z0 *= 16.0f;
            z1 *= 16.0f;
#pragma unroll
            for (int i = 0; i < AMP_SJ_TILES; ++i) {
                const float lo = __half22float2(vc[16*i + w.r]).x;
                const float hi = __half22float2(vc[16*i + w.r + 8]).x;
                st.acc[i][j].x[0] += lo*z0;
                st.acc[i][j].x[1] += lo*z1;
                st.acc[i][j].x[2] += hi*z0;
                st.acc[i][j].x[3] += hi*z1;
            }
            st.pz[j][0] = st.pz[j][1] = 0.0f;
        }
    };

    const half2 minus = __floats2half2_rn(-1024.0f, -1024.0f);
    int  turn  = 0;
    int  g     = s/G16;
    int  l     = s - g*G16;
    bool fresh = true;
    bool any   = false;
    const char * rec = nullptr;
    if (s < s_end) {
        rec = record(g);
        load_scales(rec);
        load_k(rec, l, s);
        load_v(rec, l);
    }
    for (; s < s_end; ++s) {
        if (fresh) {
            if (any) {
                zeros();
                __syncwarp();
            }
            any = true;
            const int kn = 8*w.r + w.q, vn = 32*(w.lane >> 3) + (w.lane & 7);
            ks[kn]     = amp_sj_h2(nks.x);
            ks[kn + 4] = amp_sj_h2(nks.y);
            // 16 times the zero point, as the values are 16 x
            const half2 sixteen = __floats2half2_rn(16.0f, 16.0f);
            kz[kn]     = __hmul2(amp_sj_h2(nkz.x), sixteen);
            kz[kn + 4] = __hmul2(amp_sj_h2(nkz.y), sixteen);
            vc[vn]      = amp_sj_h2(__byte_perm(nvc.x, 0, 0x1010));
            vc[vn + 8]  = amp_sj_h2(__byte_perm(nvc.x, 0, 0x3232));
            vc[vn + 16] = amp_sj_h2(__byte_perm(nvc.y, 0, 0x1010));
            vc[vn + 24] = amp_sj_h2(__byte_perm(nvc.y, 0, 0x3232));
            __syncwarp();
        }
        const bool more = s + 1 < s_end;
        fresh = ++l == G16;
        if (fresh) {
            l = 0;
            if (more) {
                rec = record(++g);
                load_scales(rec);
            }
        }

        tile<16, 8, float> p[L::NJ];
#pragma unroll
        for (int i = 0; i < AMP_SJ_TILES; ++i) {
            half2 x[4];
            amp_sj_raw(k[i], x);
            tile<16, 8, half2> f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = 8*i + w.q + 4*(e >> 1);
                f.x[e] = __hfma2(__hadd2(x[e], minus), ks[n], kz[n]);
            }
            amp_sjm_scores<L>(w, i, f, p);
        }
        const float t0 = 0.0625f*amp_sj_f((uint16_t) tok);
        const float t1 = 0.0625f*amp_sj_f((uint16_t) (tok >> 16));
        amp_sjm_weights<L>(w, slots, turn, p, t0, t1, m, st);
        if (more) {
            load_k(rec, l, s + 1); // K of the next strip arrives while the values are added up, its V while its scores are computed
        }

        const float s0 = amp_sj_f((uint16_t) vs), s1 = amp_sj_f((uint16_t) (vs >> 16));
        const float z0 = amp_sj_f((uint16_t) vz), z1 = amp_sj_f((uint16_t) (vz >> 16));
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
            amp_sj_raw(v[i], x);
            tile<16, 8, half2> f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                f.x[e] = __hmul2(__hadd2(x[e], minus), vc[16*i + w.r + 8*(e & 1)]);
            }
#pragma unroll
            for (int j = 0; j < L::NJ; ++j) {
                mma(st.acc[i][j], f, P[j]);
            }
        }
        if (more) {
            load_v(rec, l);
        }
    }
    if (any) {
        zeros();
    }
#pragma unroll
    for (int i = 0; i < AMP_SJ_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < L::NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                st.acc[i][j].x[e] *= 0.0625f;
            }
        }
    }
}

// The cells that are not sealed, rows of q8_0: strips t, t + 1, .. below t1
template <typename L>
static __device__ __forceinline__ void amp_sjm_rows(const amp_sj_args & a, const amp_sj_user & u, const int hk, const int row0, const amp_sj_cut & c, int t, const int t1,
        const amp_sjm_warp & w, char * mem, amp_sjm_state<L> & st) {
    using namespace ggml_cuda_mma;
    constexpr int GW    = L::SIDES*L::RT;       // warps that share the cells
    constexpr int UNIT  = L::PAIR ? 8 : 16;     // bytes of a copy: the second head of a pair lies 8 bytes off
    constexpr int UNITS = 16*(L::CROW/UNIT);
    const int ct    = w.pair/L::RT;
    const int bar   = 5 + ct;
    const int unit0 = (w.warp - ct*GW)*32 + w.lane;
    float4 * const slots = (float4 *) (mem + L::SLOT);
    char *   const kr    = mem + L::RAW + ct*32*L::CROW;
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
    if (t < t1) {
        const int p = c.cell(t);
        stage(kr, kh + (size_t) c.row(p)*a.nbk1, a.nbk1);
        stage(vr, vh + (size_t) c.row(p)*a.nbv1, a.nbv1);
        amp_sjm_masks<L>(a, u.mask + p, row0, w, m);
    }
    int turn = 0;
    for (; t < t1; ++t) {
        amp_sjm_wait(false); // K, two copies are on their way
        amp_sjm_bar(bar, 32*GW);
        const char * at = kr + w.r*L::CROW + 34*4*w.part; // cell r, this side
        tile<16, 8, float> p[L::NJ];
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
                amp_sjm_scores<L>(w, 2*b + i, f, p);
            }
        }
        amp_sjm_weights<L>(w, slots, turn, p, 1.0f, 1.0f, m, st);
        if (L::RT > 1) {
            amp_sjm_bar(bar, 32*GW); // the other team has read K as well
        }
        const bool more = t + 1 < t1;
        if (more) {
            const int n = c.cell(t + 1);
            stage(kr, kh + (size_t) c.row(n)*a.nbk1, a.nbk1);
            amp_sjm_masks<L>(a, u.mask + n, row0, w, m);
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

template <typename L>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_many_kernel(const amp_sj_args a) {
    extern __shared__ __align__(16) char mem[];
    const int hk = blockIdx.y;
    const int b  = blockIdx.x;
    const amp_sj_user & u = a.user[0];
    const amp_sj_cut c(a, u);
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
    w.sq = (uint32_t) __cvta_generic_to_shared(mem) + (uint32_t) (row0*L::QROW + 256*w.part);

    // the queries in the basis of the cache, times scale
#pragma unroll
    for (int i = 0; i < L::ROWS/L::W; ++i) {
        const int row = i*L::W + w.warp;
        float4 x[L::SIDES] = {};
        if (row < rows) {
            const float4 * at = (const float4 *) (a.q + (size_t) (row/a.gqa)*a.nbqt + (size_t) (hk*a.gqa + row%a.gqa)*a.nbq) + w.lane;
#pragma unroll
            for (int e = 0; e < L::SIDES; ++e) {
                x[e] = __ldg(at + 32*e);
            }
        }
        if constexpr (L::PAIR) {
            x[0] = amp_rotate<0>(x[0], w.lane);
        } else {
            amp_rotate_sides(x, w.lane);
        }
#pragma unroll
        for (int e = 0; e < L::SIDES; ++e) {
            uint2 * to = (uint2 *) (mem + row*L::QROW + 256*e + 16*((w.lane >> 1) ^ (row & 7)));
            to[w.lane & 1] = make_uint2(amp_h2u(x[e].x*a.scale, x[e].y*a.scale), amp_h2u(x[e].z*a.scale, x[e].w*a.scale));
        }
    }

    amp_sjm_state<L> st;
#pragma unroll
    for (int j = 0; j < L::NJ; ++j) {
        st.mx [j][0] = st.mx [j][1] = -FLT_MAX/2;
        st.sum[j][0] = st.sum[j][1] = 0.0f;
        st.pz [j][0] = st.pz [j][1] = 0.0f;
    }
    __syncthreads();
    if (b < c.nb) {
        const int n = L::CT*c.nb, i = L::CT*b + ct;
        amp_sjm_records<L>(a, u.mask, row0, a.body + (size_t) (L::PAIR ? hk >> 1 : hk)*c.size, c, (size_t) (L::PAIR ? a.hkv/2 : a.hkv)*c.size, c.body*i/n, c.body*(i + 1)/n, w, mem, st);
    } else {
        const int n = L::CT*c.nr, i = L::CT*(b - c.nb) + ct;
        amp_sjm_rows<L>(a, u, hk, row0, c, c.rows*i/n, c.rows*(i + 1)/n, w, mem, st);
    }

    // the teams of a block add up, 8 rows per warp at a time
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
    const size_t base = (size_t) (hk*a.blocks + b)*L::ROWS;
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
            f[e] = __expf(st.mx[j][e] - m);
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

// One block per query row: the blocks of its KV head added up, the rotation back, and the 8-bit activation if the next product wants it
template <typename L, int fmt>
__launch_bounds__(32*AMP_ATTN_WARPS, 1)
static __global__ void amp_sj_many_sum(const amp_sj_args a) {
    constexpr int W = AMP_ATTN_WARPS;
    __shared__ __align__(16) float4 part[W][L::SIDES][32];
    const int row  = blockIdx.x;
    const int hk   = blockIdx.y;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const size_t at = (size_t) hk*a.blocks*L::ROWS + row;
    float2 ms = lane < a.blocks ? a.part_ms[at + (size_t) lane*L::ROWS] : make_float2(-FLT_MAX/2, 0.0f);
    float  m  = ms.x;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    const float f = __expf(ms.x - m);
    float       z = f*ms.y;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        z += __shfl_xor_sync(0xffffffffu, z, o);
    }
    float4 x[L::SIDES] = {};
#pragma unroll
    for (int i = 0; i < 32/W; ++i) {
        const int   n = i*W + warp;
        const float g = __shfl_sync(0xffffffffu, f, n);
        if (n < a.blocks) {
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
        const int tok = row/a.gqa;
        const int h   = hk*a.gqa + row%a.gqa;
#pragma unroll
        for (int e = 0; e < L::SIDES; ++e) {
            *((float4 *) (a.dst + (size_t) (tok*a.heads + h)*L::D) + 32*e + lane) = x[e];
            if constexpr (fmt != GGML_CUDA_AMP_FMT_NONE) {
                amp_act_store<fmt>(x[e], h*(L::D/4) + 32*e + lane, true, a.act + tok*a.act_stride, a.heads*L::D);
            }
        }
    }
    amp_pf_line(a.pf, (blockIdx.y*gridDim.x + blockIdx.x)*(32*W) + warp*32 + lane);
}

template <typename L>
static void amp_sjm_launch(ggml_backend_cuda_context & ctx, amp_sj_args a) {
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) a.hkv*a.blocks*L::ROWS*(L::D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) a.hkv*a.blocks*L::ROWS*L::D*sizeof(float));
    static std::atomic_flag sized[GGML_CUDA_MAX_DEVICES] = {};
    if (!sized[ctx.device].test_and_set()) { // more than 48 KB have to be asked for
        CUDA_CHECK(cudaFuncSetAttribute(amp_sj_many_kernel<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM));
    }
    ggml_cuda_kernel_launch(amp_sj_many_kernel<L>, ggml_cuda_kernel_launch_params(dim3(a.blocks, a.hkv, 1), dim3(32, AMP_ATTN_WARPS, 1), L::SMEM, ctx.stream()), a);
    CUDA_CHECK(cudaGetLastError());
    const ggml_cuda_kernel_launch_params lp(dim3(a.r, a.hkv, 1), dim3(32, AMP_ATTN_WARPS, 1), 0, ctx.stream());
    if (a.act) {
        ggml_cuda_kernel_launch(amp_sj_many_sum<L, GGML_CUDA_AMP_FMT_K64>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sj_many_sum<L, GGML_CUDA_AMP_FMT_NONE>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int SIDES>
static void amp_sjm_launch_rows(ggml_backend_cuda_context & ctx, const amp_sj_args & a) {
    if constexpr (SIDES == 1) {
        if (a.r > 64) {
            a.r > 96 ? amp_sjm_launch<amp_sjm<1, 4, 4>>(ctx, a) : amp_sjm_launch<amp_sjm<1, 4, 3>>(ctx, a);
            return;
        }
    }
    switch ((a.r + 7)/8) {
        case 1: case 2: amp_sjm_launch<amp_sjm<SIDES, 1, 2>>(ctx, a); break;
        case 3:         amp_sjm_launch<amp_sjm<SIDES, 1, 3>>(ctx, a); break;
        case 4:         amp_sjm_launch<amp_sjm<SIDES, 1, 4>>(ctx, a); break;
        case 5: case 6: amp_sjm_launch<amp_sjm<SIDES, 2, 3>>(ctx, a); break;
        default:        amp_sjm_launch<amp_sjm<SIDES, 2, 4>>(ctx, a); break;
    }
}

bool ggml_cuda_amp_sj_many_pairs() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJ_WIDE");
        return e && *e && (atoi(e) & 32) != 0;
    }();
    return on;
}

void ggml_cuda_amp_sj_many(ggml_backend_cuda_context & ctx, amp_sj_args a, const int D) {
    static const int per_card = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_MANY_BLOCKS"); return e && *e ? std::max(atoi(e), 1) : 80; }();
    static const int cost     = [] { const char * e = getenv("GGML_CUDA_AMP_SJ_MANY_RING");   return e && *e ? std::max(atoi(e), 1) : 2;  }();
    a.blocks    = std::min(std::max((per_card + a.hkv/2)/a.hkv, 2), 32); // the second launch has a lane per block
    a.ring_cost = cost;
    switch (D) {
        case 512: amp_sjm_launch_rows<4>(ctx, a); break;
        case 256: amp_sjm_launch_rows<2>(ctx, a); break;
        default:  amp_sjm_launch_rows<1>(ctx, a); break;
    }
    static std::atomic_flag logged[3] = {};
    if (!logged[D/256].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ_MANY] decode attention for several tokens on an SJ-KVaRN 4/4 cache of %d-wide heads, one read for all (%d KV heads x %d, %d tokens, %d cells); "
                "GGML_CUDA_AMP_SJ_WIDE without %d turns it off\n", D, a.hkv, a.gqa, a.tokens, a.user[0].n_kv, D == 512 ? 8 : D == 256 ? 16 : 32);
    }
}
