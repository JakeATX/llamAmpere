#pragma once
// Mat-mul of plain weights with 2 to 8 F32 rows (parallel users, draft checks) on the int8 tensor cores of Ampere, see amp-mt.cuh.
//
// The weights are the traffic here: one pass over them serves up to 8 columns, so 8 columns should cost what one costs. A block computes
// 32 rows, its P warps take the steps of 256 values in turn and meet in shared memory. Weights go from memory straight into the A
// fragments of m16n8k32 (PTX ISA 9.7.13.4.8, 9.7.13.4.10): thread (g, q) = (lane/4, lane%4) needs 8 of 32 values of rows g and g + 8, and
// because the order of values inside a dot product is free it takes bytes 8q .. 8q+7 with one load. The activation layout of
// the one-column path (FMT_K64) gives column g of the B fragment in the same order.
#include "amp-mv-types.cuh"
#include "unary.cuh"

static constexpr int AMP_MT_ROWS = 32;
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

// Q6_K: 210-byte superblocks on 2 bytes, so three aligned words cover 8 bytes; one int8 scale per 16 values. Threads q = 0, 1 hold the first 16
// of 32 values and 2, 3 the others: two products with the other half masked out keep the two sums apart.
struct amp_mt_q6_k {
    static constexpr int bs = sizeof(block_q6_K);
    struct row { uint32_t l[4][3]; uint32_t h[2][3]; uint32_t s[5]; half d; };

    static __device__ __forceinline__ void words(uint32_t * v, const char * p, const int n) {
        const uint32_t * w = (const uint32_t *) ((uintptr_t) p & ~(uintptr_t) 3);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            v[i] = __ldg(w + i);
        }
    }
    static __device__ __forceinline__ void load(row & r, const char * b, const int q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { // bytes 0..31 of half h: values 0..31 | 64..95, 32..63: values 32..63 | 96..127
            words(r.l[i], b + 32*i + 8*q, 3);
        }
        words(r.h[0], b + 128 + 8*q, 3);
        words(r.h[1], b + 160 + 8*q, 3);
        words(r.s, b + 192, 5);
        r.d = *(const half *) (b + 208);
    }
    template <int i>
    static __device__ __forceinline__ float s8(const uint32_t v) { // v = bytes ^ 0x80
        return __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7650 + i)) - 8388736.0f;
    }
    static __device__ __forceinline__ void dot(float (*acc)[2], const row * w, const char * b0, const char * b1, const uint4 (&u)[4],
                                               const float4 (&f)[2][4], const int q, const int bias) {
        const int sh[2] = { 8*(int) ((uintptr_t) b0 & 2), 8*(int) ((uintptr_t) b1 & 2) };
        const uint32_t m0 = q < 2 ? 0xFFFFFFFFu : 0u;
        const uint32_t m1 = ~m0;
        float ls[2][16];
        uint32_t l[2][4][2], h[2][2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t s = __funnelshift_r(w[r].s[i], w[r].s[i + 1], sh[r]) ^ 0x80808080u;
                ls[r][4*i]     = s8<0>(s);
                ls[r][4*i + 1] = s8<1>(s);
                ls[r][4*i + 2] = s8<2>(s);
                ls[r][4*i + 3] = s8<3>(s);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    l[r][i][e] = __funnelshift_r(w[r].l[i][e], w[r].l[i][e + 1], sh[r]);
                    if (i < 2) {
                        h[r][i][e] = __funnelshift_r(w[r].h[i][e], w[r].h[i][e + 1], sh[r]);
                    }
                }
            }
        }
        float v[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {     // low or high nibbles = 64-value group 2*hf + p
#pragma unroll
                for (int e = 0; e < 2; ++e) { // its first or second 32 values
                    uint32_t fr[2][2][2]; // [half][row][word]: 4*(value - 32) as int8
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const uint32_t n = p ? l[r][2*hf + e][i] >> 2 : l[r][2*hf + e][i] << 2;
                            const int      s = 6 - 4*p - 2*e; // the two upper bits go to bits 6 and 7
                            const uint32_t t = (n & 0x3C3C3C3Cu) | ((h[r][hf][i] << s) & 0xC0C0C0C0u);
                            fr[0][r][i] = (t ^ 0x80808080u) & m0;
                            fr[1][r][i] = (t ^ 0x80808080u) & m1;
                        }
                    }
                    const uint4 & y = u[2*hf + p];
                    int s0[4], s1[4];
                    amp_mt_mma(s0, fr[0][0][0], fr[0][1][0], fr[0][0][1], fr[0][1][1], e ? y.z : y.x, e ? y.w : y.y, bias);
                    amp_mt_mma(s1, fr[1][0][0], fr[1][1][0], fr[1][0][1], fr[1][1][1], e ? y.z : y.x, e ? y.w : y.y, bias);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float x0 = ls[r][8*hf + 4*p + 2*e];
                        const float x1 = ls[r][8*hf + 4*p + 2*e + 1];
                        const float o0 = -12582912.0f*x0; // exact: 2 + 8 bits
                        const float o1 = -12582912.0f*x1;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const float4 & g = f[c][2*hf + p];
                            const float    d = e ? g.y : g.x;
                            v[r][c] = fmaf(fmaf(__int_as_float(s0[2*r + c]), x0, o0), d, v[r][c]);
                            v[r][c] = fmaf(fmaf(__int_as_float(s1[2*r + c]), x1, o1), d, v[r][c]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float d = 0.25f*__half2float(w[r].d);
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
    const char *  act;     // FMT_K64, column c at c*act_stride
    size_t        act_stride;
    const float * bias;    // of x, or null
    const float * gate_bias;
    float *       dst;     // [n][ld]
    int64_t       ld;
    int           m, n, K;
    ggml_glu_op   glu_op;
};

// The activation as a thread needs it: 8 bytes of column g for the B fragment, the scales of columns 2q and 2q + 1 for the results
struct amp_mt_act {
    const char * b;
    const char * f[2];
    bool         hb;
    bool         hf[2];

    __device__ __forceinline__ amp_mt_act(const amp_mt_args & a, const int g, const int q) {
        hb    = g < a.n;
        hf[0] = 2*q     < a.n;
        hf[1] = 2*q + 1 < a.n;
        b     = a.act + (size_t) g*a.act_stride;
        f[0]  = a.act + (size_t) (2*q)*a.act_stride + a.K;
        f[1]  = a.act + (size_t) (2*q + 1)*a.act_stride + a.K;
    }
    // group j of 64 values: { values 8q .., values 32 + 8q .. }, and { d0, d1, d0*sum0/2, d1*sum1/2 }
    __device__ __forceinline__ uint4 load(const int j, const int q) const {
        return hb ? __ldg((const uint4 *) b + j*4 + q) : make_uint4(0, 0, 0, 0);
    }
    __device__ __forceinline__ float4 scale(const int c, const int j) const {
        return hf[c] ? __ldg((const float4 *) f[c] + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
};

static __device__ __forceinline__ int amp_mt_bias() {
    int b;
    asm volatile("mov.b32 %0, 0x4B400000;" : "=r"(b));
    return b;
}

// Sums of 32 rows x 8 columns of one matrix over the superblocks warp, warp + P, ..: thread (g, q) adds up rows g + 8r, columns 2q + c.
template <typename T, int P>
static __device__ __forceinline__ void amp_mt_sum(float (&acc)[4][2], const amp_mt_args & a, const char * x, const size_t nbx, const int row0,
                                                  const int warp, const int g, const int q) {
    const char * p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        p[r] = x + (size_t) min(row0 + g + 8*r, a.m - 1)*nbx;
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }
    const amp_mt_act y(a, g, q);
    const int bias = amp_mt_bias();
    const int nb   = a.K/256;
    for (int k = warp; k < nb; k += P) {
        typename T::row w[4];
        uint4  u[4];
        float4 f[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u[j]    = y.load(4*k + j, q);
            f[0][j] = y.scale(0, 4*k + j);
            f[1][j] = y.scale(1, 4*k + j);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            T::load(w[r], p[r] + (size_t) k*T::bs, q);
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) { // rows g + 16t and g + 16t + 8
            T::dot(&acc[2*t], &w[2*t], p[2*t] + (size_t) k*T::bs, p[2*t + 1] + (size_t) k*T::bs, u, f, q, bias);
        }
    }
}

template <typename T, int P, bool glu>
__launch_bounds__(32*P, 1)
static __global__ void amp_mt_kernel(const amp_mt_args a) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    const int row0 = blockIdx.x*AMP_MT_ROWS;
    constexpr int NM = glu ? 2 : 1;
    float acc[NM][4][2];
    amp_mt_sum<T, P>(acc[0], a, a.x, a.nbx, row0, warp, g, q);
    if constexpr (glu) {
        amp_mt_sum<T, P>(acc[1], a, a.gate, a.nbg, row0, warp, g, q);
    }
    if constexpr (P > 1) {
        __shared__ float sm[P - 1][NM*8][32];
        if (warp > 0) {
#pragma unroll
            for (int i = 0; i < NM*8; ++i) {
                sm[warp - 1][i][lane] = acc[i >> 3][(i >> 1) & 3][i & 1];
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
#pragma unroll
            for (int i = 0; i < NM*8; ++i) {
                acc[i >> 3][(i >> 1) & 3][i & 1] += sm[l][i][lane];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + g + 8*r;
        if (row >= a.m) {
            continue;
        }
        const float b0 = a.bias ? a.bias[row] : 0.0f;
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
                a.dst[(size_t) col*a.ld + row] = y;
            }
        }
    }
}
