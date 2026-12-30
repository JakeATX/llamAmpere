#pragma once
// Mat-mul of plain weights with 2 to 8 F32 rows (parallel users, draft checks) on the int8 tensor cores of Ampere, see amp-mt.cuh.
//
// The weights are the traffic here: one pass over them serves up to 8 columns, so 8 columns should cost what one costs. A block computes
// 16*RP rows, its P warps take the steps of 256 values in turn and meet in shared memory. Weights go from memory straight into the A
// fragments of m16n8k32 (PTX ISA 9.7.13.4.8, 9.7.13.4.10): thread (g, q) = (lane/4, lane%4) needs 8 of 32 values of rows g and g + 8, and
// because the order of values inside a dot product is free it takes bytes 8q .. 8q+7 with one load. The activation layout of
// the one-column path (FMT_K64) gives column g of the B fragment in the same order.
#include "amp-mv-types.cuh"
#include "unary.cuh"
#include <type_traits>

static constexpr int AMP_MT_COLS = 8;

static __device__ __forceinline__ void amp_mt_mma(int (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
                                                  const uint32_t b0, const uint32_t b1, const int bias) {
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(bias));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1, bias);
#endif
}

// byte i of v as a float: the byte goes into the mantissa of 2^23
template <int i>
static __device__ __forceinline__ float amp_mt_u8(const uint32_t v) {
    return __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7650 + i)) - 8388608.0f;
}

// Q4_K and Q5_K. row: what a thread holds of one row and superblock
template <typename C>
struct amp_mt_k {
    static constexpr bool q5  = C::type == GGML_TYPE_Q5_K;
    static constexpr int  bs  = C::bs;
    static constexpr bool halves = false;
    static constexpr bool iq32   = false;
    struct row { uint4 s; uint2 h; uint2 l[4]; };

    static __device__ __forceinline__ void load(row & r, const char * b, const int q) {
        r.s = __ldg((const uint4 *) b);
        if constexpr (q5) {
            r.h = __ldg((const uint2 *) (b + 16) + q);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.l[j] = __ldg((const uint2 *) (b + (q5 ? 48 : 16) + 32*j) + q);
        }
    }
    // the 32 low (p = 0) or high (p = 1) nibble values of group j
    static __device__ __forceinline__ uint2 frag(const row & r, const int j, const int p) {
        uint2 v = r.l[j];
        if (p) {
            v.x >>= 4;
            v.y >>= 4;
        }
        v.x &= 0x0F0F0F0Fu;
        v.y &= 0x0F0F0F0Fu;
        if constexpr (q5) {
            const int bit = 2*j + p; // of qh, goes to bit 4
            v.x |= (bit <= 4 ? r.h.x << (4 - bit) : r.h.x >> (bit - 4)) & 0x10101010u;
            v.y |= (bit <= 4 ? r.h.y << (4 - bit) : r.h.y >> (bit - 4)) & 0x10101010u;
        }
        return v;
    }
    static __device__ __forceinline__ void scales(const row & r, float (&ls)[8], float (&ms)[8]) {
        const uint32_t s0 = r.s.y & 0x3f3f3f3fu, s1 = ( r.s.w       & 0x0f0f0f0fu) | ((r.s.y >> 2) & 0x30303030u);
        const uint32_t m0 = r.s.z & 0x3f3f3f3fu, m1 = ((r.s.w >> 4) & 0x0f0f0f0fu) | ((r.s.z >> 2) & 0x30303030u);
        ls[0] = amp_mt_u8<0>(s0); ls[1] = amp_mt_u8<1>(s0); ls[2] = amp_mt_u8<2>(s0); ls[3] = amp_mt_u8<3>(s0);
        ls[4] = amp_mt_u8<0>(s1); ls[5] = amp_mt_u8<1>(s1); ls[6] = amp_mt_u8<2>(s1); ls[7] = amp_mt_u8<3>(s1);
        ms[0] = amp_mt_u8<0>(m0); ms[1] = amp_mt_u8<1>(m0); ms[2] = amp_mt_u8<2>(m0); ms[3] = amp_mt_u8<3>(m0);
        ms[4] = amp_mt_u8<0>(m1); ms[5] = amp_mt_u8<1>(m1); ms[6] = amp_mt_u8<2>(m1); ms[7] = amp_mt_u8<3>(m1);
    }
    static __device__ __forceinline__ void dot(float (*acc)[2], const row * w, const char *, const char *, const uint4 (&u)[4], const float4 (&f)[2][4],
                                               const int, const int bias) {
        float ls[2][8], ms[2][8], v[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } }, z[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
        scales(w[0], ls[0], ms[0]);
        scales(w[1], ls[1], ms[1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint2 a0 = frag(w[0], j, e);
                const uint2 a1 = frag(w[1], j, e);
                int s[4];
                amp_mt_mma(s, a0.x, a1.x, a0.y, a1.y, e ? u[j].z : u[j].x, e ? u[j].w : u[j].y, bias);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float l = ls[r][2*j + e];
                    const float o = -12582912.0f*l; // exact: 2 + 6 bits
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        v[r][c] = fmaf(fmaf(__int_as_float(s[2*r + c]), l, o), e ? f[c][j].y : f[c][j].x, v[r][c]);
                        z[r][c] = fmaf(ms[r][2*j + e], e ? f[c][j].w : f[c][j].z, z[r][c]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float d  = amp_lo(w[r].s.x);
            const float dm = -2.0f*amp_hi(w[r].s.x);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc[r][c] = fmaf(d, v[r][c], fmaf(dm, z[r][c], acc[r][c]));
            }
        }
    }
};

// Q6_K: a superblock lies on 2 bytes only, but its 210 bytes touch at most 27 aligned 8-byte words. The four threads of a row take a word each,
// seven times, and get what they need of the word behind their own from their neighbour. One int8 scale per 16 values, so the two halves of 32
// values need sums of their own. halves (up to 4 columns): columns 0 to 3 and 4 to 7 of the B fragment are the first and the second half of the
// same 4 columns, one product. Else threads q = 0, 1 hold the first half and 2, 3 the second: two products, the other half masked out.
template <bool half_cols>
struct amp_mt_q6_k {
    static constexpr int  bs     = sizeof(block_q6_K);
    static constexpr bool halves = half_cols;
    static constexpr bool iq32   = false;
    struct row { uint2 w[7]; };

    static __device__ __forceinline__ void load(row & r, const char * b, const int q) {
        const uint2 * p = (const uint2 *) ((uintptr_t) b & ~(uintptr_t) 7) + q;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            r.w[i] = __ldg(p + 4*i);
        }
        r.w[6] = __ldg(p + 24 - (q >> 1 & q)); // the last word with a byte of the superblock is number 26
    }
    template <int i>
    static __device__ __forceinline__ float s8(const uint32_t v) { // v = bytes ^ 0x80
        return __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7650 + i)) - 8388736.0f;
    }
    static __device__ __forceinline__ uint2 cut(const uint2 w, const uint2 n, const bool hi, const int sh) {
        const uint32_t a = hi ? w.y : w.x, b = hi ? n.x : w.y, c = hi ? n.y : n.x;
        return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
    }
    static __device__ __forceinline__ void dot(float (*acc)[2], const row * w, const char * b0, const char * b1, const uint4 (&u)[4],
                                               const float4 (&f)[2][4], const int q, const int bias) {
        const int lane = threadIdx.x, base = lane & ~3, from = base | ((q + 1) & 3);
        uint2 v[2][6];
        float ls[2][16], d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int  m  = (int) (uintptr_t) (r ? b1 : b0) & 6, sh = 8*(m & 2);
            const bool hi = (m & 4) != 0;
            uint2 e;
#pragma unroll
            for (int i = 0; i < 7; ++i) {
                uint2 t = q == 0 && i < 6 ? w[r].w[i < 6 ? i + 1 : i] : w[r].w[i];
                t.x = __shfl_sync(0xFFFFFFFFu, t.x, from);
                t.y = __shfl_sync(0xFFFFFFFFu, t.y, from);
                e = cut(w[r].w[i], t, hi, sh);
                if (i < 6) {
                    v[r][i] = e;
                }
            }
            uint32_t s[4];
            s[0] = __shfl_sync(0xFFFFFFFFu, e.x, base)     ^ 0x80808080u;
            s[1] = __shfl_sync(0xFFFFFFFFu, e.y, base)     ^ 0x80808080u;
            s[2] = __shfl_sync(0xFFFFFFFFu, e.x, base + 1) ^ 0x80808080u;
            s[3] = __shfl_sync(0xFFFFFFFFu, e.y, base + 1) ^ 0x80808080u;
            d[r] = 0.25f*amp_lo(__shfl_sync(0xFFFFFFFFu, e.x, base + 2));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (halves) {
                    const uint32_t t = s[i] >> ((q >> 1)*8);
                    ls[r][2*i]     = s8<0>(t);
                    ls[r][2*i + 1] = s8<2>(t);
                } else {
                    ls[r][4*i]     = s8<0>(s[i]);
                    ls[r][4*i + 1] = s8<1>(s[i]);
                    ls[r][4*i + 2] = s8<2>(s[i]);
                    ls[r][4*i + 3] = s8<3>(s[i]);
                }
            }
        }
        const uint32_t m0 = q < 2 ? 0xFFFFFFFFu : 0u, m1 = ~m0;
        float a[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
#pragma unroll
                for (int p = 0; p < 2; ++p) { // values 64*(2*hf + p) + 32*e ..
                    const int s = 6 - 4*p - 2*e;
                    uint2 fr[2];              // 4*(value - 32) as int8
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint2 l = v[r][2*hf + e], h = v[r][4 + hf];
                        fr[r].x = (((p ? l.x >> 2 : l.x << 2) & 0x3C3C3C3Cu) | ((h.x << s) & 0xC0C0C0C0u)) ^ 0x80808080u;
                        fr[r].y = (((p ? l.y >> 2 : l.y << 2) & 0x3C3C3C3Cu) | ((h.y << s) & 0xC0C0C0C0u)) ^ 0x80808080u;
                    }
                    const uint4 & y = u[2*hf + p];
                    const uint32_t y0 = e ? y.z : y.x, y1 = e ? y.w : y.y;
                    int c0[4], c1[4];
                    if constexpr (halves) {
                        amp_mt_mma(c0, fr[0].x, fr[1].x, fr[0].y, fr[1].y, y0, y1, bias);
                    } else {
                        amp_mt_mma(c0, fr[0].x & m0, fr[1].x & m0, fr[0].y & m0, fr[1].y & m0, y0, y1, bias);
                        amp_mt_mma(c1, fr[0].x & m1, fr[1].x & m1, fr[0].y & m1, fr[1].y & m1, y0, y1, bias);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const float4 & g = f[c][2*hf + p];
                            const float    k = e ? g.y : g.x;
                            if constexpr (halves) {
                                const float x = ls[r][4*hf + 2*p + e];
                                a[r][c] = fmaf(fmaf(__int_as_float(c0[2*r + c]), x, -12582912.0f*x), k, a[r][c]); // exact: 2 + 8 bits
                            } else {
                                const float x = ls[r][8*hf + 4*p + 2*e], z = ls[r][8*hf + 4*p + 2*e + 1];
                                a[r][c] = fmaf(fmaf(__int_as_float(c0[2*r + c]), x, -12582912.0f*x), k, a[r][c]);
                                a[r][c] = fmaf(fmaf(__int_as_float(c1[2*r + c]), z, -12582912.0f*z), k, a[r][c]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc[r][c] = fmaf(d[r], a[r][c], acc[r][c]);
            }
        }
    }
};

// IQ4_XS: byte i of a group of 32 values holds values i and i + 16. Thread q takes bytes 4q .. 4q + 3, eight values that amp_iq4_xs::lut() turns into int8
// in nibble order, and the activation layout FMT_IQ32 has its bytes in that order
struct amp_mt_iq4_xs {
    static constexpr int  bs     = sizeof(block_iq4_xs);
    static constexpr bool halves = false;
    static constexpr bool iq32   = true;
    struct row { uint2 h; uint32_t l[8]; };

    static __device__ __forceinline__ void load(row & r, const char * b, const int q) {
        r.h = __ldg((const uint2 *) b);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r.l[j] = __ldg((const uint32_t *) (b + 8) + 4*j + q);
        }
    }
    static __device__ __forceinline__ void dot(float (*acc)[2], const row * w, const char *, const char *, const uint4 (&u)[4], const float4 (&f)[2][4],
                                               const int, const int bias) {
        float v[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int2 a0 = amp_iq4_xs::lut(w[0].l[j]);
            const int2 a1 = amp_iq4_xs::lut(w[1].l[j]);
            const uint4 & y = u[j/2];
            int s[4];
            amp_mt_mma(s, a0.x, a1.x, a0.y, a1.y, j & 1 ? y.z : y.x, j & 1 ? y.w : y.y, bias);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float l = amp_i2f((int) (((w[r].h.y >> (4*j)) & 15) | (((w[r].h.x >> (16 + 2*j)) & 3) << 4)) - 32 + AMP_I2F_BIAS);
                const float o = -12582912.0f*l; // exact: 2 + 6 bits
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    v[r][c] = fmaf(fmaf(__int_as_float(s[2*r + c]), l, o), j & 1 ? f[c][j/2].y : f[c][j/2].x, v[r][c]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float d = amp_lo(w[r].h.x);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc[r][c] = fmaf(d, v[r][c], acc[r][c]);
            }
        }
    }
};

struct amp_mt_args {
    const char *  x;       // weights, and the gate weights of the GLU form
    const char *  gate;
    size_t        nbx, nbg;
    const char *  act;     // FMT_K64, for IQ4_XS FMT_IQ32; column c at c*act_stride
    size_t        act_stride;
    const float * bias;    // of x, or null
    const float * gate_bias;
    float *       dst;     // [n][ld]
    int64_t       ld;
    int           m, n, K;
    ggml_glu_op   glu_op;
};
struct amp_mt_out {
    const float * bias;
    float *       dst;
    int64_t       ld;
};

// The activation as a thread needs it: 8 bytes of column g for the B fragment, the scales of columns 2q and 2q + 1 for the results.
// halves: columns 4 to 7 are 0 to 3 again, and a column has only the bytes of its half (threads q = 0, 1 or 2, 3). iq32: FMT_IQ32
template <bool halves, bool iq32>
struct amp_mt_act {
    const char * b;
    const char * f[2];
    bool         hb;
    bool         hf[2];

    __device__ __forceinline__ amp_mt_act(const amp_mt_args & a, const int g, const int q) {
        const int cb = halves ? g & 3 : g;
        const int c0 = halves ? 2*(q & 1) : 2*q;
        hb    = cb < a.n && (!halves || (g >> 2) == (q >> 1));
        hf[0] = c0     < a.n;
        hf[1] = c0 + 1 < a.n;
        b     = a.act + (size_t) cb*a.act_stride;
        f[0]  = a.act + (size_t) c0*a.act_stride + a.K;
        f[1]  = a.act + (size_t) (c0 + 1)*a.act_stride + a.K;
    }
    // group j of 64 values: { values 8q .., values 32 + 8q .. }, and { d0, d1, d0*sum0/2, d1*sum1/2 }. FMT_IQ32: { values 4q .. and 16 + 4q .. of the first 32,
    // of the second 32 }, and { d0, d1, 0, 0 }
    __device__ __forceinline__ uint4 load(const int j, const int q) const {
        if constexpr (iq32) {
            if (!hb) {
                return make_uint4(0, 0, 0, 0);
            }
            const uint2 a = __ldg((const uint2 *) b + j*8 + q), c = __ldg((const uint2 *) b + j*8 + 4 + q);
            return make_uint4(a.x, a.y, c.x, c.y);
        }
        return hb ? __ldg((const uint4 *) b + j*4 + q) : make_uint4(0, 0, 0, 0);
    }
    __device__ __forceinline__ float4 scale(const int c, const int j) const {
        if constexpr (iq32) {
            const float2 d = hf[c] ? __ldg((const float2 *) f[c] + j) : make_float2(0.0f, 0.0f);
            return make_float4(d.x, d.y, 0.0f, 0.0f);
        }
        return hf[c] ? __ldg((const float4 *) f[c] + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
};

static __device__ __forceinline__ int amp_mt_bias() {
    int b;
    asm volatile("mov.b32 %0, 0x4B400000;" : "=r"(b));
    return b;
}

// Sums of 16*RP rows x 8 columns of one matrix over the superblocks warp, warp + P, ..: thread (g, q) adds up rows g + 8r, columns 2q + c.
template <typename T, int P, int RP>
static __device__ __forceinline__ void amp_mt_sum(float (&acc)[2*RP][2], const amp_mt_args & a, const char * x, const size_t nbx, const int row0,
                                                  const int warp, const int g, const int q) {
    const char * p[2*RP];
#pragma unroll
    for (int r = 0; r < 2*RP; ++r) {
        p[r] = x + (size_t) min(row0 + g + 8*r, a.m - 1)*nbx;
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }
    const amp_mt_act<T::halves, T::iq32> y(a, g, q);
    const int bias = amp_mt_bias();
    const int nb   = a.K/256;
    for (int k = warp; k < nb; k += P) {
        typename T::row w[2*RP];
        uint4  u[4];
        float4 f[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u[j]    = y.load(4*k + j, q);
            f[0][j] = y.scale(0, 4*k + j);
            f[1][j] = y.scale(1, 4*k + j);
        }
#pragma unroll
        for (int r = 0; r < 2*RP; ++r) {
            T::load(w[r], p[r] + (size_t) k*T::bs, q);
        }
#pragma unroll
        for (int t = 0; t < RP; ++t) { // rows g + 16t and g + 16t + 8
            T::dot(&acc[2*t], &w[2*t], p[2*t] + (size_t) k*T::bs, p[2*t + 1] + (size_t) k*T::bs, u, f, q, bias);
        }
    }
}

// Rows row0 .. row0 + 16*RP - 1 of the product, by one block. out(): the bias, the result and its row length, asked for when the sums are done (the loop has
// no registers left for them)
template <typename T, int P, bool glu, int RP, typename O>
static __device__ __forceinline__ void amp_mt_block(const amp_mt_args & a, const int row0, const O & out) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    constexpr int NM = glu ? 2 : 1;
    float acc[NM][2*RP][2];
    constexpr int NV = NM*4*RP;
    amp_mt_sum<T, P, RP>(acc[0], a, a.x, a.nbx, row0, warp, g, q);
    if constexpr (glu) {
        amp_mt_sum<T, P, RP>(acc[1], a, a.gate, a.nbg, row0, warp, g, q);
    }
    if constexpr (P > 1) {
        __shared__ float sm[P - 1][NV][32];
        if (warp > 0) {
#pragma unroll
            for (int i = 0; i < NV; ++i) {
                sm[warp - 1][i][lane] = acc[i/(4*RP)][(i >> 1) % (2*RP)][i & 1];
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
#pragma unroll
            for (int i = 0; i < NV; ++i) {
                acc[i/(4*RP)][(i >> 1) % (2*RP)][i & 1] += sm[l][i][lane];
            }
        }
    }
    if constexpr (T::halves) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            float & v = acc[i/(4*RP)][(i >> 1) % (2*RP)][i & 1];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        }
        if (q >= 2) {
            return;
        }
    }
    const amp_mt_out o = out();
#pragma unroll
    for (int r = 0; r < 2*RP; ++r) {
        const int row = row0 + g + 8*r;
        if (row >= a.m) {
            continue;
        }
        const float b0 = o.bias ? o.bias[row] : 0.0f;
        const float b1 = glu && a.gate_bias ? a.gate_bias[row] : 0.0f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 2*q + c;
            if (col < a.n) {
                float y = acc[0][r][c] + b0;
                if constexpr (glu) {
                    const float v = acc[1][r][c] + b1;
                    switch (a.glu_op) {
                        case GGML_GLU_OP_SWIGLU: y *= ggml_cuda_op_silu_single(v); break;
                        case GGML_GLU_OP_GEGLU:  y *= ggml_cuda_op_gelu_single(v); break;
                        default: break;
                    }
                }
                o.dst[(size_t) col*o.ld + row] = y;
            }
        }
    }
}

template <typename T, int P, bool glu, int RP = 2, int MB = 1>
__launch_bounds__(32*P, MB)
static __global__ void amp_mt_kernel(const amp_mt_args a) {
    amp_mt_block<T, P, glu, RP>(a, blockIdx.x*16*RP, [&] { return amp_mt_out{ a.bias, a.dst, a.ld }; });
}

// Several matrices times the same rows in one launch (Q, K and V of a layer): the blocks of matrix i are [it[i - 1].end, it[i].end)
struct amp_mt_item {
    const char *  x;
    size_t        nbx;
    const float * bias;   // or null
    float *       dst;
    int           m, end;
    bool          second; // weights of type T2
};
static constexpr int AMP_MT_ITEMS = 4;
struct amp_mt_group_args {
    amp_mt_args a; // what the matrices share
    amp_mt_item it[AMP_MT_ITEMS];
};

// (the arguments lie in constant memory, which a thread cannot index)
static __device__ __forceinline__ amp_mt_item amp_mt_pick(const amp_mt_group_args & s, int & first) {
    amp_mt_item it = s.it[0];
    first = 0;
#pragma unroll
    for (int i = 1; i < AMP_MT_ITEMS; ++i) {
        if ((int) blockIdx.x >= s.it[i - 1].end) {
            it    = s.it[i];
            first = s.it[i - 1].end;
        }
    }
    return it;
}

template <typename T, typename T2, int P, int MB>
__launch_bounds__(32*P, MB)
static __global__ void amp_mt_group_kernel(const amp_mt_group_args s) {
    int first;
    const amp_mt_item it = amp_mt_pick(s, first);
    amp_mt_args a = s.a;
    a.x   = it.x;
    a.nbx = it.nbx;
    a.m   = it.m;
    const int  row0 = (blockIdx.x - first)*16;
    const auto out  = [&] {
        int i;
        const amp_mt_item o = amp_mt_pick(s, i);
        return amp_mt_out{ o.bias, o.dst, (int64_t) o.m };
    };
    if constexpr (std::is_same_v<T, T2>) {
        amp_mt_block<T, P, false, 1>(a, row0, out);
    } else if (it.second) {
        amp_mt_block<T2, P, false, 1>(a, row0, out);
    } else {
        amp_mt_block<T, P, false, 1>(a, row0, out);
    }
}
