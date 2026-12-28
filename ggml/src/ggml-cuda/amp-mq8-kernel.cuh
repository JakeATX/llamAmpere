#pragma once
// Mat-mul of plain Q8_0 weights with 2 to 8 F32 rows on the tensor cores of Ampere. The generic path reads the activation as F32: 4 columns of a long row do
// not fit L1, and one warp per 3 rows has too few reads in flight. Here the products are F16 with F32 sums (mma.sync m16n8k16): the weight bytes are F16
// exactly, the activation is F16 with a power of two per 256 values, so its error is at most 2^-11 of each value (about 1/100 of what int8 rows give).
//
// 34-byte blocks: four of them are 17 aligned 8-byte words. The four threads of a row take a word each and get what they need of the word behind from their
// neighbour; the 32 bytes of every fourth block are aligned words themselves (threads 1, 2, 3, 0 hold its values 0-7, 8-15, 16-23, 24-31: the order of
// values inside a product is free, the activation is read in the same order).
#include "amp-mt-kernel.cuh"

static __device__ __forceinline__ uint32_t amp_mq8_bits(const half2 h) { return *(const uint32_t *) &h; }

// x -> [n]{ half[K], float[K/256] }: a warp takes 256 values
__launch_bounds__(256) static __global__ void amp_mq8_act_kernel(const float * __restrict__ x, char * __restrict__ act, const int K, const int n, const size_t stride) {
    const int lane = threadIdx.x & 31, i = blockIdx.x*8 + (threadIdx.x >> 5), nb = K/256;
    if (i >= nb*n) {
        return;
    }
    const int col = i/nb, k = i - col*nb;
    const float4 * p = (const float4 *) (x + (size_t) col*K + (size_t) k*256) + 2*lane;
    const float4 a = p[0], b = p[1];
    uint32_t m = max(max(max(__float_as_uint(a.x) & 0x7FFFFFFFu, __float_as_uint(a.y) & 0x7FFFFFFFu), max(__float_as_uint(a.z) & 0x7FFFFFFFu, __float_as_uint(a.w) & 0x7FFFFFFFu)),
                     max(max(__float_as_uint(b.x) & 0x7FFFFFFFu, __float_as_uint(b.y) & 0x7FFFFFFFu), max(__float_as_uint(b.z) & 0x7FFFFFFFu, __float_as_uint(b.w) & 0x7FFFFFFFu)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    }
    const uint32_t e = max(m >> 23, 20u); // biased exponent of the largest value: it goes to 2^10 .. 2^11
    const float s = __uint_as_float((264u - e) << 23);
    char * o = act + (size_t) col*stride;
    uint4 h;
    h.x = amp_mq8_bits(__float22half2_rn(make_float2(a.x*s, a.y*s)));
    h.y = amp_mq8_bits(__float22half2_rn(make_float2(a.z*s, a.w*s)));
    h.z = amp_mq8_bits(__float22half2_rn(make_float2(b.x*s, b.y*s)));
    h.w = amp_mq8_bits(__float22half2_rn(make_float2(b.z*s, b.w*s)));
    ((uint4 *) o)[(size_t) k*32 + lane] = h;
    if (lane == 0) {
        ((float *) (o + (size_t) K*sizeof(half)))[k] = __uint_as_float((e - 10u) << 23);
    }
}

static __device__ __forceinline__ void amp_mq8_mma(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
#endif
}

// bytes 2i, 2i + 1 of v (int8 ^ 0x80) as two halves: the byte goes into the mantissa of 2^10
template <int i>
static __device__ __forceinline__ uint32_t amp_mq8_h2(const uint32_t v) {
    const uint32_t b = __byte_perm(v, 0x64646464u, i ? 0x4342 : 0x4140), c = 0xE480E480u; // - 1152
    return amp_mq8_bits(__hadd2(*(const half2 *) &b, *(const half2 *) &c));
}

struct amp_mq8_row { uint2 w[2][5]; };

static __device__ __forceinline__ void amp_mq8_load(amp_mq8_row & r, const char * b, const int q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint2 * p = (const uint2 *) b + 17*h + q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.w[h][i] = __ldg(p + 4*i);
        }
        r.w[h][4] = q == 0 ? __ldg(p + 16) : make_uint2(0, 0);
    }
}

// the 8 values of this thread in the blocks 0 .. 3 of a half, and the four scales
static __device__ __forceinline__ void amp_mq8_cut(uint2 (&v)[4], float (&d)[4], const uint2 (&w)[5], const int q) {
    const int lane = threadIdx.x, base = lane & ~3, from = base | ((q + 1) & 3);
    const uint32_t n0 = __shfl_sync(0xFFFFFFFFu, q == 0 ? w[1].x : w[0].x, from);
    const uint32_t n1 = __shfl_sync(0xFFFFFFFFu, q == 0 ? w[2].x : w[1].x, from);
    const uint32_t n2 = __shfl_sync(0xFFFFFFFFu, q == 0 ? w[3].x : w[2].x, from);
    const uint32_t n3 = __shfl_sync(0xFFFFFFFFu, q == 0 ? w[3].y : w[2].y, from);
    v[0] = make_uint2(__funnelshift_r(w[0].x, w[0].y, 16), __funnelshift_r(w[0].y, n0, 16));
    v[1] = make_uint2(w[1].y, n1);
    v[2] = make_uint2(__funnelshift_r(w[2].y, n2, 16), __funnelshift_r(n2, n3, 16));
    v[3] = q == 0 ? w[4] : w[3];
    const uint32_t d01 = __shfl_sync(0xFFFFFFFFu, (w[0].x & 0xFFFFu) | (w[1].x & 0xFFFF0000u), base);
    const uint32_t d23 = __shfl_sync(0xFFFFFFFFu, (w[2].y & 0xFFFFu) | (w[3].y & 0xFFFF0000u), base);
    d[0] = amp_lo(d01);
    d[1] = amp_hi(d01);
    d[2] = amp_lo(d23);
    d[3] = amp_hi(d23);
}

// Sums of 16*RP rows x 8 columns: thread (g, q) adds up rows g + 8r, columns 2q + c
template <int P, int RP>
static __device__ __forceinline__ void amp_mq8_sum(float (&acc)[2*RP][2], const amp_mt_args & a, const char * x, const size_t nbx, const int row0, const int warp, const int g, const int q) {
    const char * p[2*RP];
#pragma unroll
    for (int r = 0; r < 2*RP; ++r) {
        p[r] = x + (size_t) min(row0 + g + 8*r, a.m - 1)*nbx;
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }
    const bool    hb = g < a.n;
    const uint4 * b  = (const uint4 *) (a.act + (size_t) (hb ? g : 0)*a.act_stride);
    const float * f0 = (const float *) (a.act + (size_t) (2*q     < a.n ? 2*q     : 0)*a.act_stride + (size_t) a.K*sizeof(half));
    const float * f1 = (const float *) (a.act + (size_t) (2*q + 1 < a.n ? 2*q + 1 : 0)*a.act_stride + (size_t) a.K*sizeof(half));
    const int nb = a.K/256;
    for (int k = warp; k < nb; k += P) {
        uint4 u[2][4];
        amp_mq8_row w[2*RP];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u[h][j] = hb ? __ldg(b + 32*k + 16*h + 4*j + (j == 3 ? (q + 3) & 3 : q)) : make_uint4(0, 0, 0, 0);
            }
        }
        const float f[2] = { __ldg(f0 + k), __ldg(f1 + k) };
#pragma unroll
        for (int r = 0; r < 2*RP; ++r) {
            amp_mq8_load(w[r], p[r] + (size_t) k*272, q);
        }
#pragma unroll
        for (int t = 0; t < RP; ++t) { // rows g + 16t and g + 16t + 8
            float s[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint2 v[2][4];
                float d[2][4];
                amp_mq8_cut(v[0], d[0], w[2*t].w[h],     q);
                amp_mq8_cut(v[1], d[1], w[2*t + 1].w[h], q);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t x0 = v[0][j].x ^ 0x80808080u, y0 = v[0][j].y ^ 0x80808080u, x1 = v[1][j].x ^ 0x80808080u, y1 = v[1][j].y ^ 0x80808080u;
                    float c[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    amp_mq8_mma(c, amp_mq8_h2<0>(x0), amp_mq8_h2<0>(x1), amp_mq8_h2<1>(x0), amp_mq8_h2<1>(x1), u[h][j].x, u[h][j].y);
                    amp_mq8_mma(c, amp_mq8_h2<0>(y0), amp_mq8_h2<0>(y1), amp_mq8_h2<1>(y0), amp_mq8_h2<1>(y1), u[h][j].z, u[h][j].w);
                    s[0][0] = fmaf(c[0], d[0][j], s[0][0]);
                    s[0][1] = fmaf(c[1], d[0][j], s[0][1]);
                    s[1][0] = fmaf(c[2], d[1][j], s[1][0]);
                    s[1][1] = fmaf(c[3], d[1][j], s[1][1]);
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    acc[2*t + r][c] = fmaf(s[r][c], f[c], acc[2*t + r][c]);
                }
            }
        }
    }
}

// rows row0 .. row0 + 16*RP - 1 of the matrix in a
template <int P, bool glu, int RP>
static __device__ __forceinline__ void amp_mq8_block(const amp_mt_args & a, const int row0) {
    const int lane = threadIdx.x, warp = threadIdx.y, g = lane >> 2, q = lane & 3;
    constexpr int NM = glu ? 2 : 1, NV = NM*4*RP;
    float acc[NM][2*RP][2];
    amp_mq8_sum<P, RP>(acc[0], a, a.x, a.nbx, row0, warp, g, q);
    if constexpr (glu) {
        amp_mq8_sum<P, RP>(acc[1], a, a.gate, a.nbg, row0, warp, g, q);
    }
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
#pragma unroll
    for (int r = 0; r < 2*RP; ++r) {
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

template <int P, bool glu, int RP = 1, int MB = 2>
__launch_bounds__(32*P, MB)
static __global__ void amp_mq8_kernel(const amp_mt_args a) {
    amp_mq8_block<P, glu, RP>(a, blockIdx.x*16*RP);
}

// several matrices on the same rows; end of an item: blocks of 16*RP rows up to and with it
template <int P, int RP, int MB>
__launch_bounds__(32*P, MB)
static __global__ void amp_mq8_group_kernel(const amp_mt_group_args s) {
    int first;
    const amp_mt_item it = amp_mt_pick(s, first);
    amp_mt_args a = s.a;
    a.x    = it.x;
    a.nbx  = it.nbx;
    a.m    = it.m;
    a.bias = it.bias;
    a.dst  = it.dst;
    a.ld   = it.m;
    amp_mq8_block<P, false, RP>(a, (blockIdx.x - first)*16*RP);
}
