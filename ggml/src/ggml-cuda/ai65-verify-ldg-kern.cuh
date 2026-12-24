#pragma once

// Kernel template for the AI6.5NL (GGML_TYPE_AI65NL) LDG-streaming verify GEMM, 2..8 columns.
// Header-only and free of ggml includes so the standalone microbenchmark can include it unchanged.
//
// Unit = 16 rows x 128 K, 1696 B: 1664 B of 26-bit quad codes + 32 B fp16 row scales (even units: codes at 0,
// scales at 1664; odd units: scales at 0, codes at 32). Codes of half h (K 64h..64h+63), row m: 13 words at
// u32 index h*208 + i*16 + m (i = 0..12), quad q (4 weights) = stream bits [26q, 26q + 26).
//
// The IMMA kernel in ai65-verify-fast.cu stages each unit in SMEM because the m16n8k32 A fragment of lane (g, t)
// wants quads t, t+4, t+8, t+12, which are scattered over the 13-word stream. Here the K order inside each
// half is permuted instead: lane (g, t) owns the CONTIGUOUS quads 4t..4t+3 of rows g and g+8, i.e. words
// 3t..3t+3 of the stream (one funnel shift by 8t aligns quad 0 of the window to bit 0, the rest sit at the
// constant offsets 26, 52, 78). The B fragment takes the activation quads in the same permuted order: the
// int8 activations are the shared S128 prep (k_act_s128_rot*), which stores linear quad q of a unit at word
// ((q & 3) << 3) | (q >> 2), so quad 16h + 4t + j is word 8j + 4h + t. Every integer product is the same
// as in the IMMA kernel; only the order of the int32 sums inside one unit changes (exact), and the
// cross-warp float order of the unit sums (rounding level).
//
// Weight words go straight from global memory to registers (ld.global.nc.L1::no_allocate + L2 evict_first);
// SMEM holds only the 4 KB pair LUT and one cross-warp reduction. CTA = NMT consecutive slabs, NW warps
// split the units (u = warp + NW*j), UNR units are loaded before any math. No split-K launch.

#include <cuda_fp16.h>
#include <cstdint>

#include "../ggml-ai65nl-lut.inc"

static __device__ __align__(16) const uint16_t d_ai65v_pair_lut[2048] = AI65NL_PAIR_LUT_U16_INIT;

static constexpr int AI65V_UNIT_BYTES = 1696;

static __device__ __forceinline__ uint64_t ai65v_l2_evict_first() {
    uint64_t p = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}

static __device__ __forceinline__ uint32_t ai65v_ld_w32(const void * p, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
#else
    (void) pol;
    v = *(const uint32_t *) p;
#endif
    return v;
}

static __device__ __forceinline__ uint32_t ai65v_ld_w16(const void * p, uint64_t pol) {
    unsigned short v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
#else
    (void) pol;
    v = *(const unsigned short *) p;
#endif
    return (uint32_t) v;
}

// 4 weights from one 26-bit code: two 11-bit pair indices (bits 0..10, 13..23) and 4 sign bits (11, 12, 24, 25).
static __device__ __forceinline__ uint32_t ai65v_decode_quad(uint32_t bits26, const uint16_t * __restrict__ s_lut) {
    const uint32_t p01   = (uint32_t) s_lut[bits26 & 0x7FFu];
    const uint32_t p23   = (uint32_t) s_lut[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123 = __byte_perm(p01, p23, 0x5410u);
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    return (p0123 ^ (add4 * 255u)) + add4;
}

// quads 4t..4t+3 of one row-half from its words 3t..3t+3 (sh = 8t)
static __device__ __forceinline__ void ai65v_decode_window(
        uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int sh, const uint16_t * __restrict__ s_lut, uint32_t (&q)[4]) {
    const uint32_t v0 = __funnelshift_r(w0, w1, sh);
    const uint32_t v1 = __funnelshift_r(w1, w2, sh);
    const uint32_t v2 = __funnelshift_r(w2, w3, sh);
    const uint32_t v3 = w3 >> sh;
    q[0] = ai65v_decode_quad(v0, s_lut);
    q[1] = ai65v_decode_quad(__funnelshift_r(v0, v1, 26), s_lut);
    q[2] = ai65v_decode_quad(__funnelshift_r(v1, v2, 20), s_lut);
    q[3] = ai65v_decode_quad(__funnelshift_r(v2, v3, 14), s_lut);
}

static __device__ __forceinline__ void ai65v_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// Xq: [N][K] int8 in the S128 prep layout; Xs: [N][nk_s] fp32 (nk_s = K/256 when S256, else K/128).
template <int NW, int NMT, int UNR, bool S256>
__global__ void __launch_bounds__(NW * 32)
k_ai65nl_vldg(
        const uint8_t * __restrict__ W,
        const int8_t *  __restrict__ Xq,
        const float *   __restrict__ Xs,
        float *         __restrict__ Y,
        int M, int K, int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t s_lut[2048];
    for (int i = threadIdx.x; i < 256; i += NW * 32) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65v_pair_lut)[i];
    }
    __syncthreads();

    const int nk      = K >> 7;
    const int nk_s    = S256 ? (K >> 8) : nk;
    const int n_slabs = M >> 4;
    const int slab0   = blockIdx.x * NMT;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int sh      = 8 * t;

    const uint64_t pol        = ai65v_l2_evict_first();
    const size_t   slab_bytes = (size_t) nk * AI65V_UNIT_BYTES;

    const uint8_t * wslab[NMT];
#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        wslab[m] = W + (size_t) min(slab0 + m, n_slabs - 1) * slab_bytes;
    }

    const bool      bval = g < N;
    const uint32_t * xrow = reinterpret_cast<const uint32_t *>(Xq + (size_t) (bval ? g : 0) * K) + t;
    const bool      cv0  = (2 * t + 0) < N;
    const bool      cv1  = (2 * t + 1) < N;
    const float *   xs0  = Xs + (size_t) (cv0 ? 2 * t + 0 : 0) * nk_s;
    const float *   xs1  = Xs + (size_t) (cv1 ? 2 * t + 1 : 0) * nk_s;

    float acc[NMT][4];
#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
    }

    for (int ub = warp; ub < nk; ub += NW * UNR) {
        uint32_t wq[UNR][NMT][2][2][4]; // [unit][slab][half][row g / g+8][word]
        uint32_t dw[UNR][NMT][2];
        uint32_t bx[UNR][2][4];         // [unit][half][quad j]
        float    sx[UNR][2];

#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            const int u   = min(ub + NW * k, nk - 1);
            const int odd = u & 1;
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const uint8_t * up = wslab[m] + (size_t) u * AI65V_UNIT_BYTES;
                const uint8_t * wp = up + (odd ? 32 : 0);
                const uint8_t * dp = up + (odd ? 0 : 1664);
                dw[k][m][0] = ai65v_ld_w16(dp + 2 * g, pol);
                dw[k][m][1] = ai65v_ld_w16(dp + 2 * (g + 8), pol);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            wq[k][m][h][r][i] = ai65v_ld_w32(wp + 4 * (h * 208 + (3 * t + i) * 16 + g + 8 * r), pol);
                        }
                    }
                }
            }
            const uint32_t * xu = xrow + (size_t) u * 32;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bx[k][h][j] = bval ? __ldg(xu + 8 * j + 4 * h) : 0u;
                }
            }
            const int us = S256 ? (u >> 1) : u;
            sx[k][0] = cv0 ? __ldg(xs0 + us) : 0.0f;
            sx[k][1] = cv1 ? __ldg(xs1 + us) : 0.0f;
        }

#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            if (ub + NW * k >= nk) {
                break;
            }
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                int c[4] = {0, 0, 0, 0};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t ag[4], a8[4];
                    ai65v_decode_window(wq[k][m][h][0][0], wq[k][m][h][0][1], wq[k][m][h][0][2], wq[k][m][h][0][3], sh, s_lut, ag);
                    ai65v_decode_window(wq[k][m][h][1][0], wq[k][m][h][1][1], wq[k][m][h][1][2], wq[k][m][h][1][3], sh, s_lut, a8);
                    ai65v_mma(c, ag[0], a8[0], ag[1], a8[1], bx[k][h][0], bx[k][h][1]);
                    ai65v_mma(c, ag[2], a8[2], ag[3], a8[3], bx[k][h][2], bx[k][h][3]);
                }
                const float d0 = __half2float(__ushort_as_half((unsigned short) dw[k][m][0]));
                const float d1 = __half2float(__ushort_as_half((unsigned short) dw[k][m][1]));
                acc[m][0] = __fmaf_rn(__int2float_rn(c[0]), d0 * sx[k][0], acc[m][0]);
                acc[m][1] = __fmaf_rn(__int2float_rn(c[1]), d0 * sx[k][1], acc[m][1]);
                acc[m][2] = __fmaf_rn(__int2float_rn(c[2]), d1 * sx[k][0], acc[m][2]);
                acc[m][3] = __fmaf_rn(__int2float_rn(c[3]), d1 * sx[k][1], acc[m][3]);
            }
        }
    }

    if constexpr (NW > 1) {
        __shared__ float s_red[NW - 1][NMT * 4][32];
        if (warp > 0) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    s_red[warp - 1][m * 4 + l][lane] = acc[m][l];
                }
            }
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
#pragma unroll
        for (int ww = 0; ww < NW - 1; ++ww) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    acc[m][l] += s_red[ww][m * 4 + l][lane];
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        if (slab0 + m >= n_slabs) {
            break;
        }
        const int r0 = (slab0 + m) * 16 + g;
        const int r1 = r0 + 8;
        if (cv0) {
            Y[(size_t) (2 * t) * M + r0] = acc[m][0];
            Y[(size_t) (2 * t) * M + r1] = acc[m][2];
        }
        if (cv1) {
            Y[(size_t) (2 * t + 1) * M + r0] = acc[m][1];
            Y[(size_t) (2 * t + 1) * M + r1] = acc[m][3];
        }
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) M; (void) K; (void) N;
#endif
}

// cfg = nw*100 + nmt*10 + unr (0 = auto). Returns false when the shape is not covered.
template <bool S256>
static inline bool ai65nl_vldg_launch_cfg(
        int nw, int nmt, int unr,
        const void * w, const int8_t * x_q, const float * xs, float * y, int M, int K, int N, cudaStream_t stream) {
    const int n_slabs = M >> 4;
#define AI65V_CASE(NW_, NMT_, UNR_)                                                                     \
    if (nw == NW_ && nmt == NMT_ && unr == UNR_) {                                                      \
        k_ai65nl_vldg<NW_, NMT_, UNR_, S256><<<(n_slabs + NMT_ - 1) / NMT_, NW_ * 32, 0, stream>>>(     \
            (const uint8_t *) w, x_q, xs, y, M, K, N);                                                  \
        return true;                                                                                    \
    }
    // NMT=2 with UNR=2 spills (255 regs): not instantiated
    AI65V_CASE(4, 1, 1)
    AI65V_CASE(4, 1, 2)
    AI65V_CASE(4, 1, 4)
    AI65V_CASE(8, 1, 1)
    AI65V_CASE(8, 1, 2)
    AI65V_CASE(8, 2, 1)
    AI65V_CASE(16, 1, 1)
#undef AI65V_CASE
    return false;
}

// first guess, retuned from the microbench (see ai65-verify-ldg.cu)
static inline void ai65nl_vldg_auto_cfg(int M, int K, int nsm, int & nw, int & nmt, int & unr) {
    const int n_slabs = M >> 4;
    const int nk      = K >> 7;
    (void) nsm;
    if (nk >= 96) {             // long K (ffn_down): wide warp split
        nw = 8; nmt = 1; unr = 2;
    } else if (n_slabs <= 320) { // attn_q 4096 x 6656
        nw = 8; nmt = 1; unr = 1;
    } else {                    // attn_output 6656 x 4096
        nw = 4; nmt = 1; unr = 2;
    }
}

static inline bool ai65nl_vldg_launch(
        int cfg, int nsm, bool s256,
        const void * w, const int8_t * x_q, const float * xs, float * y, int M, int K, int N, cudaStream_t stream) {
    if (N < 2 || N > 8 || M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0 || (s256 && (K & 255) != 0)) {
        return false;
    }
    int nw, nmt, unr;
    if (cfg > 0) {
        nw = cfg / 100; nmt = (cfg / 10) % 10; unr = cfg % 10;
    } else {
        ai65nl_vldg_auto_cfg(M, K, nsm, nw, nmt, unr);
    }
    return s256 ? ai65nl_vldg_launch_cfg<true >(nw, nmt, unr, w, x_q, xs, y, M, K, N, stream)
                : ai65nl_vldg_launch_cfg<false>(nw, nmt, unr, w, x_q, xs, y, M, K, N, stream);
}
