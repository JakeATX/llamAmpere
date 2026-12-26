#pragma once
// Prompt mat-mul of Q4_K and Q5_K weights on the int8 tensor cores of Ampere, for products with enough rows and columns to fill the card with larger
// blocks (amp-mm2.cu decides): one block per SM computes 128 rows x 128 columns with 8 warps in two groups of 4, 32 rows x 64 columns per warp.
// Same products, scales and sums as amp-mm-kernel.cuh, which it uses; per product it copies the weights half as often. E: amp_mm_all or amp_mm_experts.
//
// The groups take turns on the tensor cores: one issues 16 products (256 clocks) while the other scales the 64 sums per thread of its last 16.
// The turn is a token (named barriers): it goes out before the last products of a group, so the products of the next one queue behind them.
// Every K step of 128 values has four turns per group. The token also orders all other work, there is no block-wide barrier inside the loop:
//   group 1, turn 0: copies the activation of the next step (both groups have left the step before), turn 2: unpacks its scales
//   group 0, turn 1: copies the weights of the next step, turn 3: unpacks their scales
//   both, after turn 3: load the first fragments of the next step (turns 2 and 3 have made them visible), so the token is not held for loads (Q4_K)
// A group's time per step is what limits the kernel (a scheduler has two warps), so every instruction outside the products and sums counts:
// tiles are always full (the last ones move up and compute some rows or columns twice), the copies need no conditions and few additions.
#include "amp-mm-kernel.cuh"

namespace amp_mm2 {

constexpr int ROWS = 128, COLS = 128, NW = 8, NT = NW*32, ST = 2;

constexpr int EARLY = 3; // column blocks (of 8) computed after the token is passed on

constexpr int XP = 80; // bytes from row to row: an odd number of 16-byte words, so the 8 rows of an ldmatrix lie in 8 different bank groups
template <typename T, bool CONV = T::conv> struct smem {
    char     x[ST][ROWS][XP];
    char     y[ST][COLS][AMP_MM_YCHUNK];
    float    dx[ST][ROWS][4];
    float    dy[ST][2][COLS/2][4]; // [32-value groups 0, 1 / 2, 3][column pair]: groups of the even column, of the odd one
    char     h[2][ROWS][T::hdr];
    uint32_t mn[2][ROWS][8]; // -dmin*m of 512 values, F16
    uint32_t sm[2][COLS][8]; // d*sum of 512 values, F16
};
// Weights that become 8-bit values with one scale per 32 values on the way (T::conv): the raw bytes of one step and both steps in the form of the activation
constexpr int RAW = 176; // 10 words of 16 bytes, padded to an odd number
template <typename T> struct smem<T, true> {
    char  x[ST][ROWS][AMP_MM_YCHUNK]; // 4 x F32 scale, 128 values
    char  y[ST][COLS][AMP_MM_YCHUNK];
    float dy[ST][2][COLS/2][4];
    char  raw[ROWS][RAW];
};
template <typename T> struct smem_ids : smem<T> { // the columns of an expert
    uint32_t ro[COLS]; // bytes from the start of a K step of the activation to the row of a column
    int      co[COLS]; // row of the result
};
template <typename T, typename E> constexpr int smem_bytes = E::ids ? (int) sizeof(smem_ids<T>) : (int) sizeof(smem<T>);

AMP_MM_FN void bar_sync(const int id, const int n)   { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
AMP_MM_FN void bar_arrive(const int id, const int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#if __CUDA_ARCH__ >= 800
AMP_MM_FN void cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
#else
AMP_MM_FN void cp_wait0() {}
#endif
AMP_MM_FN uint64_t mad(const uint32_t a, const uint32_t b, const uint64_t c) {
    uint64_t r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return r;
}

enum { TOK = 1 /* + group */ };

#if __CUDA_ARCH__ >= 800
AMP_MM_FN void mma_s8(int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const int (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
#else
AMP_MM_FN void mma_s8(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t, const int (&)[4]) {}
#endif

// 4 bytes from an even address: the blocks of Q6_K (210 bytes) and Q8_0 (34) begin anywhere
AMP_MM_FN uint32_t word_at(const char * p) {
    const uint32_t   a = (uint32_t) (uint64_t) p & 3;
    const uint32_t * q = (const uint32_t *) (p - a);
    return __funnelshift_r(q[0], q[1], 8*a);
}

// T::conv types: a step of 128 values of a row is copied as ten aligned 16-byte words, `m` is the place of its first byte in the first word (the same for rows
// that lie 16 apart). convert() turns one row into the form of the activation, lanes 4n .. 4n+3 share it.
// Q8_0: the values and scales as they are
struct q8_0 {
    static constexpr bool conv  = true;
    static constexpr int  block = 8*34; // 256 values
    static constexpr int  hdr   = 0;
    struct state {};
    AMP_MM_FN uint32_t start(const int kc) { return 136*(uint32_t) kc; }
    AMP_MM_FN void copy(const uint32_t raw, const char * wx, const int m0, const uint32_t nbx, const int kc, const int gt) {
        const uint64_t b = (uint64_t) wx + start(kc);
        const int      r = gt >> 3, q = gt & 7;
        const uint64_t p = (mad(m0 + r, nbx, b) & ~(uint64_t) 15) + 16*q;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            amp_mm_copy16(raw + (r + 16*i)*RAW + 16*q, (const char *) mad(16*i, nbx, p));
        }
        const int      r2 = gt >> 1, q2 = gt & 1;
        const uint64_t s  = mad(m0 + r2, nbx, b);
        if (q2 == 0 || (s & 15) > 8) { // else the last word is not needed and may lie behind the weights
            const uint64_t p2 = (s & ~(uint64_t) 15) + 128 + 16*q2;
            amp_mm_copy16(raw + r2*RAW + 128 + 16*q2, (const char *) p2);
            amp_mm_copy16(raw + (r2 + 64)*RAW + 128 + 16*q2, (const char *) mad(64, nbx, p2));
        }
    }
    AMP_MM_FN void convert(char * x, const char * raw, const uint32_t m, const int, const int lane) {
        const int    c = lane & 3; // one block of 32 values per lane
        const char * p = raw + m + 34*c;
        ((float *) x)[c] = amp_mm_half0(*(const uint16_t *) p);
        const uint32_t   a = ((uint32_t) (uint64_t) p + 2) & 3;
        const uint32_t * q = (const uint32_t *) (p + 2 - a);
        uint32_t v[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            v[i] = q[i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __funnelshift_r(v[i], v[i + 1], 8*a);
        }
        *(uint4 *) (x + 16 + 32*c)      = make_uint4(v[0], v[1], v[2], v[3]);
        *(uint4 *) (x + 16 + 32*c + 16) = make_uint4(v[4], v[5], v[6], v[7]);
    }
};

// Q6_K: 6-bit values with a scale per 16. The two scales s of 32 values become one: 4*v*s/smax, rounded to 8 bits, times d*smax/4; smax: the larger one. Its 16
// values stay exact, the others are off by at most smax/8, less than their own step for s > smax/8
struct q6_k {
    static constexpr bool conv  = true;
    static constexpr int  block = 210;
    static constexpr int  hdr   = 0;
    struct state {};
    AMP_MM_FN uint32_t start(const int kc) { return 210*(uint32_t) (kc >> 1); } // the parts begin at multiples of 16 from here
    AMP_MM_FN void copy(const uint32_t raw, const char * wx, const int m0, const uint32_t nbx, const int kc, const int gt) {
        const int      half = kc & 1;
        const uint64_t b = (uint64_t) wx + start(kc);
        const int      r = gt >> 2, q = gt & 3;
        const uint64_t p = mad(m0 + r, nbx, b) & ~(uint64_t) 15;
        const uint64_t p0 = p + (uint32_t) (64*half + 16*q);                                 // low bits: words 0 .. 3 of 5
        const uint64_t p1 = p + (uint32_t) (q == 0 ? 64*half + 64 : 128 + 32*half + 16*q - 16); // the fifth, and the three with the high bits
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t d = raw + (r + 32*i)*RAW + 16*q;
            amp_mm_copy16_at<0>(d,       (const char *) mad(32*i, nbx, p0));
            amp_mm_copy16_at<0>(d + 64,  (const char *) mad(32*i, nbx, p1));
        }
        const int      r2 = gt >> 1, q2 = gt & 1; // scales and d
        const uint64_t p2 = (mad(m0 + r2, nbx, b) & ~(uint64_t) 15) + 192 + 16*q2;
        amp_mm_copy16(raw + r2*RAW + 128 + 16*q2, (const char *) p2);
        amp_mm_copy16(raw + (r2 + 64)*RAW + 128 + 16*q2, (const char *) mad(64, nbx, p2));
    }
    AMP_MM_FN void convert(char * x, const char * raw, const uint32_t m, const int kc, const int lane) {
        const int c = lane & 3, half = kc & 1;
        // the scales of 32 values per lane, passed on as two 16-bit factors (1024: exact)
        const char * ps = raw + 128 + m;
        const int    s2 = *(const uint16_t *) (ps + 8*half + 2*c);
        const int    s0 = (int) (signed char) s2, s1 = s2 << 16 >> 24;
        const float  sm = (float) (abs(s0) >= abs(s1) ? s0 : s1);
        ((float *) x)[c] = amp_mm_half0(*(const uint16_t *) (ps + 16))*sm*0.25f;
        const float  rc = sm != 0.0f ? 1024.0f/sm : 0.0f;
        const int    r0 = max((int) rintf(s0*rc), -1019), r1 = max((int) rintf(s1*rc), -1019);
        const uint32_t mine = ((uint32_t) r0 & 0xffff) | (uint32_t) r1 << 16;
        uint32_t f[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            f[a] = __shfl_sync(0xffffffffu, mine, (lane & ~3) | a);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) { // values 4c + 16j .. + 3 of every 32
            const int      o = 4*c + 16*j;
            const uint32_t l[2] = { word_at(raw + m + o), word_at(raw + m + 32 + o) };
            const uint32_t h = word_at(raw + 80 + m + o);
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const uint32_t lo = a < 2 ? l[a & 1] : l[a & 1] >> 4;
                const uint32_t hi = a == 0 ? h << 4 : a == 1 ? h << 2 : a == 2 ? h : h >> 2;
                const uint32_t v  = (lo & 0x0f0f0f0fu) | (hi & 0x30303030u);
                const uint32_t k  = (uint32_t) (j ? (int) f[a] >> 16 : (int) (short) f[a]);
                // two values per product, 16 bits each: (v - 32)*k + 128.5*256 stays within 0 .. 65535
                const uint32_t b  = 0x80808080u - k*0x00200020u;
                const uint32_t e0 = (v & 0x00ff00ffu)*k + b;
                const uint32_t e1 = ((v >> 8) & 0x00ff00ffu)*k + b;
                *(uint32_t *) (x + 16 + 32*a + o) = __byte_perm(e0, e1, 0x7351) ^ 0x80808080u;
            }
        }
    }
};

template <typename T, typename E>
__launch_bounds__(NT, 1)
static __global__ void kernel(const amp_mm_args a, const E e) { // a.m >= ROWS, a.n >= COLS or E::ids
    extern __shared__ __align__(16) char mem[];
    smem<T> & S = *reinterpret_cast<smem<T> *>(mem);
    smem_ids<T> & I = *reinterpret_cast<smem_ids<T> *>(mem); // E::ids only
    const int nk   = a.K/128;
    const int mt   = (a.m + ROWS - 1)/ROWS;
    int m0, n0 = 0;
    int nc = COLS;           // E::ids: columns of the tile, the others repeat the last one
    const char * wx = a.x;
    if constexpr (E::ids) {
        const int ti = blockIdx.x/mt;
        if (ti >= *e.n_tiles) {
            return;
        }
        const int ex = e.tiles[2*ti];
        const int o  = e.off[ex] + e.tiles[2*ti + 1];
        m0  = min((int) (blockIdx.x % mt)*ROWS, a.m - ROWS);
        nc  = min(e.off[ex + 1] - o, COLS);
        wx += (size_t) e.exps[ex]*e.nb2;
        if (threadIdx.x < COLS) {
            const int i = o + min((int) threadIdx.x, nc - 1);
            I.ro[threadIdx.x] = (uint32_t) e.rows[i]*AMP_MM_YCHUNK;
            I.co[threadIdx.x] = e.cols[i];
        }
        __syncthreads();
    } else {
        const int nt  = (a.n + COLS - 1)/COLS;
        const int bid = blockIdx.x;
        const int pan = bid/(mt*a.panel);
        const int pw  = min(a.panel, nt - pan*a.panel);
        const int in  = bid - pan*mt*a.panel;
        m0 = min((in/pw)*ROWS, a.m - ROWS);
        n0 = min((pan*a.panel + in%pw)*COLS, a.n - COLS);
    }
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int grp  = tid >> 7, w = (tid >> 5) & 3, gt = tid & 127;
    const int g    = lane >> 2, q = lane & 3; // fragment layout of m16n8k*: rows g and g + 8, columns 2q and 2q + 1
    const uint32_t nbx = (uint32_t) a.nbx;

    // neighbouring threads copy neighbouring bytes
    const int r0 = gt >> 2, piece = 16*(gt & 3);
    auto copy_w = [&](const int kc) { // rows r0 + 32 i, group 0
        if constexpr (T::conv) {
            T::copy((uint32_t) __cvta_generic_to_shared(S.raw[0]), wx, m0, nbx, kc, gt);
            amp_mm_commit();
        } else {
        const int      half = kc & 1, sp = (kc >> 1) & 1;
        const uint64_t b    = mad(kc >> 1, T::block, (uint64_t) wx);
        const uint64_t p    = mad(m0 + r0, nbx, b);
        if (!half) {
            const uint32_t h = (uint32_t) __cvta_generic_to_shared(S.h[sp][0]);
            if constexpr (T::hdr == 16) { // one row per thread
                amp_mm_copy16(h + 16*gt, (const char *) mad(m0 + gt, nbx, b));
            } else {
                if ((gt & 3) < T::hdr/16) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        amp_mm_copy16(h + (r0 + 32*i)*T::hdr + piece, (const char *) mad(32*i, nbx, p + piece));
                    }
                }
            }
        }
        const uint32_t x = (uint32_t) __cvta_generic_to_shared(S.x[kc % ST][0]) + r0*XP + piece;
        const uint64_t s = p + (uint32_t) (piece + 64*half);
        amp_mm_copy16_at<T::hdr>(x - T::hdr, (const char *) s);
        amp_mm_copy16_at<T::hdr>(x - T::hdr + 32*XP, (const char *) mad(32, nbx, s));
        amp_mm_copy16_at<T::hdr>(x - T::hdr + 64*XP, (const char *) mad(64, nbx, s));
        amp_mm_copy16_at<T::hdr>(x - T::hdr + 96*XP, (const char *) mad(96, nbx, s));
        amp_mm_commit();
        }
    };
    auto convert = [&](const int kc) { // both groups
        if constexpr (T::conv) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = (tid >> 2) + 64*i;
                T::convert(S.x[kc % ST][r], S.raw[r], ((uint32_t) (uint64_t) wx + (uint32_t) (m0 + r)*nbx + T::start(kc)) & 15, kc, lane);
            }
        }
    };
    auto copy_y = [&](const int kc) { // group 1
        if constexpr (E::ids) { // 128 bytes of columns (gt >> 3) + 16*i, the last 16 of column gt
            const uint64_t p = mad((uint32_t) (kc*a.n), AMP_MM_YCHUNK, (uint64_t) a.y);
            const uint32_t y = (uint32_t) __cvta_generic_to_shared(S.y[kc % ST][0]);
            const int      b = 16*(gt & 7);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                amp_mm_copy16(y + ((gt >> 3) + 16*i)*AMP_MM_YCHUNK + b, (const char *) (p + b + I.ro[(gt >> 3) + 16*i]));
            }
            amp_mm_copy16(y + gt*AMP_MM_YCHUNK + 128, (const char *) (p + 128 + I.ro[gt]));
        } else {
            const char *   p = (const char *) mad((uint32_t) (kc*a.n + n0)*(AMP_MM_YCHUNK/16) + gt, 16, (uint64_t) a.y);
            const uint32_t y = (uint32_t) __cvta_generic_to_shared(S.y[kc % ST][0]) + 16*gt;
            amp_mm_copy16_at<0*2048>(y, p);
            amp_mm_copy16_at<1*2048>(y, p);
            amp_mm_copy16_at<2*2048>(y, p);
            amp_mm_copy16_at<3*2048>(y, p);
            amp_mm_copy16_at<4*2048>(y, p);
            amp_mm_copy16_at<5*2048>(y, p);
            amp_mm_copy16_at<6*2048>(y, p);
            amp_mm_copy16_at<7*2048>(y, p);
            amp_mm_copy16_at<8*2048>(y, p);
        }
        amp_mm_commit();
    };
    auto scales_w = [&](const int kc) {
        if constexpr (!T::conv) {
        const int half = kc & 1, sp = (kc >> 1) & 1;
        const uint4 h = *(const uint4 *) S.h[sp][gt];
        const uint32_t s = amp_mm_scales(h, half);
        const float d  = amp_mm_half0(h.x);
        const float dh = d*T::hi_scale;
        *(float4 *) S.dx[kc % ST][gt] = make_float4(d*amp_mm_u8(s & 0xff), dh*amp_mm_u8((s >> 8) & 0xff), d*amp_mm_u8((s >> 16) & 0xff), dh*amp_mm_u8(s >> 24));
        if (half) {
            const float dm = -amp_mm_half1(h.x);
            uint32_t f[4];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t v = amp_mm_mins(h, u);
                f[2*u]     = amp_mm_h2u(dm*amp_mm_u8(v & 0xff),         dm*amp_mm_u8((v >> 8) & 0xff));
                f[2*u + 1] = amp_mm_h2u(dm*amp_mm_u8((v >> 16) & 0xff), dm*amp_mm_u8(v >> 24));
            }
            *(uint4 *) (S.mn[(kc >> 2) & 1][gt] + 4*sp) = make_uint4(f[0], f[1], f[2], f[3]);
        }
        }
    };
    auto scales_y = [&](const int kc) {
        const uint4 u = *(const uint4 *) S.y[kc % ST][gt];
        if constexpr (T::conv) { // F32 scales, no sums
            float * const d = S.dy[kc % ST][0][gt >> 1] + 2*(gt & 1);
            *(uint2 *) d            = make_uint2(u.x, u.y);
            *(uint2 *) (d + 2*COLS) = make_uint2(u.z, u.w);
        } else {
        float * const d = S.dy[kc % ST][0][gt >> 1] + 2*(gt & 1);
        *(float2 *) d              = make_float2(amp_mm_half0(u.x), amp_mm_half0(u.y));
        *(float2 *) (d + 2*COLS)   = make_float2(amp_mm_half0(u.z), amp_mm_half0(u.w));
        *(uint2 *) (S.sm[(kc >> 2) & 1][gt] + 2*(kc & 3)) = make_uint2(__byte_perm(u.x, u.y, 0x7632), __byte_perm(u.z, u.w, 0x7632));
        }
    };

    float sum[2][8][4]; // rows 16t + g + 8(l >> 1) of the warp, columns 8j + 2q + (l & 1)
    int   c[2][8][4];
    int bias[4];
    asm volatile("mov.b32 %0, 0x4B400000; mov.b32 %1, 0x4B400000; mov.b32 %2, 0x4B400000; mov.b32 %3, 0x4B400000;"
        : "=r"(bias[0]), "=r"(bias[1]), "=r"(bias[2]), "=r"(bias[3]));
    // The condition of the products is always true: a branch keeps the assembler from moving them over the barrier before them. The token leaves
    // with a value that depends on one of the products (the sign of 1.5*2^23 + sum, zero), so it cannot leave before that one is done
    auto take = [&]() { if (a.K > 0) { bar_sync(TOK + grp, NT); } };
    auto pass = [&](const uint32_t dep) { bar_arrive(TOK + 1 - grp + (dep >> 31), NT); };
    [[maybe_unused]] typename T::state hs[2];
    uint32_t fa[2][2][4]; // [low / high 32 values][t]
    uint32_t fb[8][4];    // both 32-value groups of a pair of phases
    auto load = [&](const int kc, const int jj) {
        const char * const xs = S.x[kc % ST][w*32];
        const char * const ys = S.y[kc % ST][64*grp];
        if constexpr (T::conv) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    amp_mm_ldmatrix(fa[p][t], xs + (16*t + (lane & 15))*AMP_MM_YCHUNK + 16 + 64*jj + 32*p + (lane & 16));
                }
            }
        } else {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (jj == 0) {
                T::begin(hs[t], S.h[(kc >> 1) & 1][w*32 + 16*t], lane, kc & 1);
            }
            uint32_t r[4];
            amp_mm_ldmatrix(r, xs + (16*t + (lane & 15))*XP + 32*jj + (lane & 16));
            T::frag(fa[0][t], fa[1][t], r, hs[t], jj);
        }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amp_mm_ldmatrix(fb[j], ys + (8*j + (lane & 7))*AMP_MM_YCHUNK + 16 + 64*jj + 16*(lane >> 3));
        }
    };
    constexpr bool ahead = T::conv || T::hdr == 16; // Q5_K has a third load per fragment, there the registers are worth more

    for (int turn = 0; turn < (E::glu ? 2 : 1); ++turn) { // the gate weights, then the up weights
        if constexpr (E::glu != 0) {
            if (turn == 1) {
                wx += e.x2 - a.x;
                __syncthreads();
            }
        }
        if (grp == 0) {
            copy_w(0);
        } else {
            copy_y(0);
        }
        cp_wait0();
        __syncthreads();
        convert(0);
        if (grp == 0) {
            scales_w(0);
        } else {
            scales_y(0);
        }
        __syncthreads();
        if (T::conv && grp == 0 && nk > 1) {
            copy_w(1);
        }

#pragma unroll
        for (int i = 0; i < 64; ++i) {
            sum[i & 1][i >> 3][(i >> 1) & 3] = 0.0f;
            c[i & 1][i >> 3][(i >> 1) & 3] = 0;
        }
        if (grp == 1) {
            bar_arrive(TOK, NT); // group 0 starts
        }
        if (ahead) {
            load(0, 0);
        }
        for (int kc = 0; kc < nk; ++kc) {
            const int st = kc % ST, mb = (kc >> 2) & 1;
            const bool more = kc + 1 < nk;
            float4   dy[8];
            float2   dw[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int jj = i >> 1, p = i & 1;
                if (i == 2) {
                    load(kc, 1);
                }
                if (i == 2 && grp == 1 && more) {
                    cp_wait0();
                }
                if (i == (T::conv ? 1 : 3) && grp == 0 && more) {
                    cp_wait0();
                }
                take();
                if (i == 0 && !ahead) {
                    load(kc, 0);
                }
                if (a.n > 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            if constexpr (T::conv) {
                                mma_s8(c[t][j], fa[p][t], fb[j][2*p], fb[j][2*p + 1], bias);
                            } else {
                                amp_mm_mma_i8(c[t][j], fa[p][t], fb[j][2*p], fb[j][2*p + 1], bias);
                            }
                        }
                        if (j == 7 - EARLY) {
                            pass(c[1][2][0]);
                        }
                    }
                }
                if (more) {
                    if (i == 0 && grp == 1) {
                        copy_y(kc + 1);
                    }
                    if (!T::conv && i == 1 && grp == 0) {
                        copy_w(kc + 1);
                    }
                    if (T::conv && i == 3 && grp == 0 && kc + 2 < nk) {
                        copy_w(kc + 2);
                    }
                    if (i == 2 && grp == 1) {
                        scales_y(kc + 1);
                    }
                    if (!T::conv && i == 3 && grp == 0) {
                        scales_w(kc + 1);
                    }
                }
                if (p == 0) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if constexpr (T::conv) {
                            dw[r] = *(const float2 *) (S.x[st][w*32 + g + 8*r] + 8*jj);
                        } else {
                            dw[r] = *(const float2 *) (S.dx[st][w*32 + g + 8*r] + 2*jj);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dy[j] = *(const float4 *) S.dy[st][jj][32*grp + 4*j + q];
                    }
                }
                float dx[4], cx[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    dx[r] = p ? dw[r].y : dw[r].x;
                    cx[r] = -AMP_MM_BIAS*dx[r];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float y0 = p ? dy[j].y : dy[j].x;
                    const float y1 = p ? dy[j].w : dy[j].z;
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        float * s = sum[t][j];
                        s[0] = fmaf(fmaf(__int_as_float(c[t][j][0]), dx[2*t],     cx[2*t]),     y0, s[0]);
                        s[1] = fmaf(fmaf(__int_as_float(c[t][j][1]), dx[2*t],     cx[2*t]),     y1, s[1]);
                        s[2] = fmaf(fmaf(__int_as_float(c[t][j][2]), dx[2*t + 1], cx[2*t + 1]), y0, s[2]);
                        s[3] = fmaf(fmaf(__int_as_float(c[t][j][3]), dx[2*t + 1], cx[2*t + 1]), y1, s[3]);
                    }
                }
                if (i == 1 && more) {
                    convert(kc + 1);
                }
            }
            if constexpr (!T::conv) {
            if ((kc & 3) == 3 || kc == nk - 1) { // sum over the 32-value groups of (-dmin*m) * (d*sum): an F16 product
                const bool two = (kc & 3) == 3;
                uint32_t ma[2][4], b[8][2];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t * r = S.mn[mb][w*32 + 16*t + g + 8*i];
                        ma[t][i]     = r[q];
                        ma[t][2 + i] = two ? r[4 + q] : 0;
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t * r = S.sm[mb][64*grp + 8*j + g];
                    b[j][0] = r[q];
                    b[j][1] = two ? r[4 + q] : 0;
                }
                take();
                if (a.n > 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            amp_mm_mma_f16(sum[t][j], ma[t], b[j][0], b[j][1]);
                        }
                    }
                }
                if (a.nbx > 0) {
                    pass(0);
                }
            }
            }
            if (more && ahead) {
                load(kc + 1, 0);
            }
        }
        if (grp == 0) {
            take(); // the last token of group 1
        }

        if constexpr (E::glu != 0) {
            if (turn == 1) {
                __syncthreads();
                amp_mx_glu(sum, a, e, I.co, nc, 64*grp, m0, w, S.y[0][0]);
                if constexpr (E::glu == AMP_MX_CHUNKS) {
                    __syncthreads();
                    amp_mx_chunks<NT>(e, I.co, nc, m0, S.y[0][0]);
                }
                return;
            }
        }
        const auto put = [&](const int t) { // twice by hand: as a loop the compiler moves the sums to local memory
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int r = w*32 + 16*t + g + 8*(l >> 1);
                    const int cc = 64*grp + 8*j + 2*q + (l & 1);
                    if (!E::ids || cc < nc) {
                        a.dst[(size_t) (E::ids ? I.co[cc] : n0 + cc)*a.ld + m0 + r] = sum[t][j][l];
                    }
                }
            }
        };
        put(0);
        put(1);
    }
}

} // namespace amp_mm2
