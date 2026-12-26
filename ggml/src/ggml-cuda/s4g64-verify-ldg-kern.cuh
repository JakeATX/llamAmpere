#pragma once

// Kernel template for the S4G64 W4A8 LDG-streaming verify GEMM (1..16 columns).
// Header-only and free of ggml includes so the standalone microbenchmark can include it unchanged.
//
// Layout per 16-row slab: n_units = K/64 units of 544 B = [d[16] fp16 | q[4][32] u32 IMMA A-fragment words].
// Work split: CTA = NMT consecutive slabs x all N columns; its NW warps take units u = warp + NW*j and the
// partial sums are reduced through SMEM once at the end (no split-K kernel, no barrier inside the K loop).
// Each warp issues UNR units x NMT slabs of weight loads before it computes, to keep enough bytes in flight.
// Per-unit integer dot products are identical to k_s4g64_w4a8_decode (same unpack, same m16n8k32.s8 order).

#include "s4g64-common.cuh"

template <bool L2_EF>
static __device__ __forceinline__ uint32_t s4g64_vldg_ld_w32(const void * p, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (L2_EF) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    }
#else
    (void) pol;
    v = *(const uint32_t *) p;
#endif
    return v;
}

template <bool L2_EF>
static __device__ __forceinline__ uint32_t s4g64_vldg_ld_w16(const void * p, uint64_t pol) {
    unsigned short v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (L2_EF) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.b16 %0, [%1];" : "=h"(v) : "l"(p));
    }
#else
    (void) pol;
    v = *(const unsigned short *) p;
#endif
    return (uint32_t) v;
}

// K loop + cross-warp reduction shared by k_s4g64_vldg and k_s4g64_vldg_glu. wslab[m] = 16-row slab m of this CTA.
// Returns true in the warp that holds the reduced sums (warp 0); the per-unit order depends only on NW.
template <int NW, int NMT, int NT, int UNR, bool L2_EF>
static __device__ __forceinline__ bool s4g64_vldg_body(
        const uint8_t * const (&wslab)[NMT],
        const int8_t *  __restrict__ x_q,
        const float *   __restrict__ xs,
        int K, int N, int xs_stride,
        float (&acc)[NMT][NT][4]) {
    const int nu      = K >> 6;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const uint64_t pol        = L2_EF ? s4g64_l2_evict_first() : 0ull;

    // B-fragment source row (token nt*8+g) and C columns (nt*8+2t, +1) per 8-column tile.
    const int8_t * xrow[NT];
    bool           bval[NT];
    bool           cval0[NT], cval1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok = nt * 8 + g;
        bval[nt]  = tok < N;
        xrow[nt]  = x_q + (size_t) (bval[nt] ? tok : 0) * K + 4 * t;
        cval0[nt] = (nt * 8 + 2 * t + 0) < N;
        cval1[nt] = (nt * 8 + 2 * t + 1) < N;
    }

#pragma unroll
    for (int m = 0; m < NMT; ++m) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
        }
    }

    for (int ub = warp; ub < nu; ub += NW * UNR) {
        uint32_t qw[UNR][NMT][4];
        uint32_t dw[UNR][NMT][2];
        uint32_t bx[UNR][NT][4];
        float    sx[UNR][NT][2];

        // ---- load phase: everything for UNR units is in flight before any math ----
#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            const int u = min(ub + NW * k, nu - 1);
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const uint8_t * up = wslab[m] + (size_t) u * S4G64_UNIT_BYTES;
                dw[k][m][0] = s4g64_vldg_ld_w16<L2_EF>(up + 2 * g, pol);
                dw[k][m][1] = s4g64_vldg_ld_w16<L2_EF>(up + 2 * (g + 8), pol);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qw[k][m][p] = s4g64_vldg_ld_w32<L2_EF>(up + S4G64_SCALE_BYTES + p * 128 + lane * 4, pol);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int8_t * xp = xrow[nt] + (size_t) u * 64;
                bx[k][nt][0] = bval[nt] ? __ldg((const uint32_t *) (xp +  0)) : 0u;
                bx[k][nt][1] = bval[nt] ? __ldg((const uint32_t *) (xp + 16)) : 0u;
                bx[k][nt][2] = bval[nt] ? __ldg((const uint32_t *) (xp + 32)) : 0u;
                bx[k][nt][3] = bval[nt] ? __ldg((const uint32_t *) (xp + 48)) : 0u;
                const float * xsp = xs + (size_t) u * xs_stride + nt * 8 + 2 * t;
                sx[k][nt][0] = cval0[nt] ? __ldg(xsp + 0) : 0.0f;
                sx[k][nt][1] = cval1[nt] ? __ldg(xsp + 1) : 0.0f;
            }
        }

        // ---- math phase ----
#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            if (ub + NW * k >= nu) {
                break;
            }
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const float s0 = __half2float(__ushort_as_half((unsigned short) dw[k][m][0]));
                const float s1 = __half2float(__ushort_as_half((unsigned short) dw[k][m][1]));
                uint32_t a0[4], a1[4];
                s4g64_unpack_s4_to_s8(qw[k][m][0], a0[0], a0[2]);
                s4g64_unpack_s4_to_s8(qw[k][m][1], a0[1], a0[3]);
                s4g64_unpack_s4_to_s8(qw[k][m][2], a1[0], a1[2]);
                s4g64_unpack_s4_to_s8(qw[k][m][3], a1[1], a1[3]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int c[4] = {0, 0, 0, 0};
                    const uint32_t b0[2] = {bx[k][nt][0], bx[k][nt][1]};
                    const uint32_t b1[2] = {bx[k][nt][2], bx[k][nt][3]};
                    s4g64_mma_m16n8k32_s8(c, a0, b0, c);
                    s4g64_mma_m16n8k32_s8(c, a1, b1, c);
                    s4g64_epilogue_i2fp_mma(c, s0, s1, sx[k][nt][0], sx[k][nt][1], acc[m][nt]);
                }
            }
        }
    }

    // ---- one cross-warp reduction ----
    constexpr int NV = NMT * NT * 4;
    if constexpr (NW > 1) {
        __shared__ float s_red[NW - 1][NV][32];
        if (warp > 0) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        s_red[warp - 1][(m * NT + nt) * 4 + l][lane] = acc[m][nt][l];
                    }
                }
            }
        }
        __syncthreads();
        if (warp != 0) {
            return false;
        }
#pragma unroll
        for (int ww = 0; ww < NW - 1; ++ww) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[m][nt][l] += s_red[ww][(m * NT + nt) * 4 + l][lane];
                    }
                }
            }
        }
    }

    return true;
}

template <int NW, int NMT, int NT, int UNR, bool L2_EF>
__global__ void __launch_bounds__(NW * 32)
k_s4g64_vldg(
        const uint8_t * __restrict__ w,
        const int8_t *  __restrict__ x_q,
        const float *   __restrict__ xs,
        float *         __restrict__ y,
        int M, int K, int N, int xs_stride) {
    const int nu      = K >> 6;
    const int n_slabs = M >> 4;
    const int slab0   = blockIdx.x * NMT;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const size_t slab_bytes = (size_t) nu * S4G64_UNIT_BYTES;

    const uint8_t * wslab[NMT];
#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        const int s = min(slab0 + m, n_slabs - 1);
        wslab[m] = w + (size_t) s * slab_bytes;
    }

    float acc[NMT][NT][4];
    if (!s4g64_vldg_body<NW, NMT, NT, UNR, L2_EF>(wslab, x_q, xs, K, N, xs_stride, acc)) {
        return;
    }

    bool cval0[NT], cval1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        cval0[nt] = (nt * 8 + 2 * t + 0) < N;
        cval1[nt] = (nt * 8 + 2 * t + 1) < N;
    }

#pragma unroll
    for (int m = 0; m < NMT; ++m) {
        if (slab0 + m >= n_slabs) {
            break;
        }
        const int r0 = (slab0 + m) * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            if (cval0[nt]) {
                y[(size_t) c0 * M + r0] = acc[m][nt][0];
                y[(size_t) c0 * M + r1] = acc[m][nt][2];
            }
            if (cval1[nt]) {
                y[(size_t) (c0 + 1) * M + r0] = acc[m][nt][1];
                y[(size_t) (c0 + 1) * M + r1] = acc[m][nt][3];
            }
        }
    }
}

// Launch-shape choice. cfg = nw*100 + nmt*10 + unr (0 = auto). Returns false when the shape is not covered.
template <int NT, bool L2_EF>
static inline bool s4g64_vldg_launch_nt(
        int nw, int nmt, int unr,
        const void * w, const int8_t * x_q, const float * xs, float * y,
        int M, int K, int N, int xs_stride, cudaStream_t stream) {
    const int n_slabs = M >> 4;
#define S4G64_VLDG_CASE(NW_, NMT_, UNR_)                                                                      \
    if (nw == NW_ && nmt == NMT_ && unr == UNR_) {                                                            \
        k_s4g64_vldg<NW_, NMT_, NT, UNR_, L2_EF><<<(n_slabs + NMT_ - 1) / NMT_, NW_ * 32, 0, stream>>>(       \
            (const uint8_t *) w, x_q, xs, y, M, K, N, xs_stride);                                             \
        return true;                                                                                          \
    }
    S4G64_VLDG_CASE(2, 2, 4)
    S4G64_VLDG_CASE(4, 1, 4)
    S4G64_VLDG_CASE(4, 2, 4)
    S4G64_VLDG_CASE(4, 2, 2)
    S4G64_VLDG_CASE(8, 1, 4)
    S4G64_VLDG_CASE(8, 1, 2)
    S4G64_VLDG_CASE(4, 1, 8)
    S4G64_VLDG_CASE(2, 4, 2)
#undef S4G64_VLDG_CASE
    return false;
}

// Picked from the 3090 Ti microbench (old IMMA decode + split-K vs each cfg, cold weights).
static inline void s4g64_vldg_auto_cfg(int M, int N, int nsm, int & nw, int & nmt, int & unr) {
    const int n_slabs = M >> 4;
    if (N > 8) {                      // two n8 tiles: fewer units in flight per warp
        nw = 4; nmt = 2; unr = 2;
    } else if (n_slabs >= 1024) {     // 6656 -> 16K+ (ffn gate/up): many slabs, short K
        nw = 2; nmt = 2; unr = 4;
    } else if (n_slabs <= 4 * nsm) {  // <= ~5K rows (attn gate): split K wider
        nw = 8; nmt = 1; unr = 2;
    } else {                          // 6656 rows with long K (ffn_down)
        nw = 4; nmt = 2; unr = 4;
    }
}

template <bool L2_EF>
static inline bool s4g64_vldg_launch(
        int cfg, int nsm,
        const void * w, const int8_t * x_q, const float * xs, float * y,
        int M, int K, int N, int xs_stride, cudaStream_t stream) {
    if (N < 1 || N > 16 || (M & 15) != 0 || (K & 63) != 0 || M <= 0 || K <= 0) {
        return false;
    }
    int nw, nmt, unr;
    if (cfg > 0) {
        nw = cfg / 100; nmt = (cfg / 10) % 10; unr = cfg % 10;
    } else {
        s4g64_vldg_auto_cfg(M, N, nsm, nw, nmt, unr);
    }
    const int nt = (N + 7) / 8;
    // NT >= 3 needs 148..255 registers (one shape spills): wider products stay on the IMMA decode kernel.
    return nt == 1 ? s4g64_vldg_launch_nt<1, L2_EF>(nw, nmt, unr, w, x_q, xs, y, M, K, N, xs_stride, stream)
                   : s4g64_vldg_launch_nt<2, L2_EF>(nw, nmt, unr, w, x_q, xs, y, M, K, N, xs_stride, stream);
}

// [W3-S4GLU] gate + up + SWIGLU in one launch: CTA = one 16-row slab of gate (m = 0) and of up (m = 1), all N columns.
// The per-unit order and the cross-warp reduction match k_s4g64_vldg with the same NW, so gate/up sums are bit-identical
// to the unfused pair; the epilogue is ggml's swiglu (silu(gate) * up, unary.cuh ggml_cuda_op_silu_single).
static __device__ __forceinline__ float s4g64_vldg_silu(float x) {
    return x / (1.0f + expf(-x));
}

template <int NW, int NT, int UNR, bool L2_EF>
__global__ void __launch_bounds__(NW * 32)
k_s4g64_vldg_glu(
        const uint8_t * __restrict__ w_gate,
        const uint8_t * __restrict__ w_up,
        const int8_t *  __restrict__ x_q,
        const float *   __restrict__ xs,
        float *         __restrict__ y,
        int M, int K, int N, int xs_stride, int64_t y_stride) {
    const int nu   = K >> 6;
    const int slab = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const size_t slab_off = (size_t) slab * ((size_t) nu * S4G64_UNIT_BYTES);
    const uint8_t * wslab[2] = { w_gate + slab_off, w_up + slab_off };

    float acc[2][NT][4];
    if (!s4g64_vldg_body<NW, 2, NT, UNR, L2_EF>(wslab, x_q, xs, K, N, xs_stride, acc)) {
        return;
    }
    (void) M;

    const int r0 = slab * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c0 = nt * 8 + 2 * t;
        if (c0 < N) {
            y[(size_t) c0 * y_stride + r0] = s4g64_vldg_silu(acc[0][nt][0]) * acc[1][nt][0];
            y[(size_t) c0 * y_stride + r1] = s4g64_vldg_silu(acc[0][nt][2]) * acc[1][nt][2];
        }
        if (c0 + 1 < N) {
            y[(size_t) (c0 + 1) * y_stride + r0] = s4g64_vldg_silu(acc[0][nt][1]) * acc[1][nt][1];
            y[(size_t) (c0 + 1) * y_stride + r1] = s4g64_vldg_silu(acc[0][nt][3]) * acc[1][nt][3];
        }
    }
}

// NW/UNR of the unfused products (auto or cfg); true when the fused kernel has that shape instantiated
static inline bool s4g64_vldg_glu_pick(int cfg, int nsm, int M, int N, int & nw, int & unr) {
    int nmt;
    if (cfg > 0) {
        nw = cfg / 100; nmt = (cfg / 10) % 10; unr = cfg % 10;
    } else {
        s4g64_vldg_auto_cfg(M, N, nsm, nw, nmt, unr);
    }
    const int nt = (N + 7) / 8;
    return (nw == 2 && unr == 4 && nt == 1) || (nw == 4 && unr == 4 && nt == 1) || (nw == 4 && unr == 2);
}

// Fused gate/up launch: same NW (and UNR) as s4g64_vldg_auto_cfg / cfg picks for the unfused products; false = not covered.
template <bool L2_EF>
static inline bool s4g64_vldg_glu_launch(
        int cfg, int nsm,
        const void * w_gate, const void * w_up, const int8_t * x_q, const float * xs, float * y, int64_t y_stride,
        int M, int K, int N, int xs_stride, cudaStream_t stream) {
    if (N < 1 || N > 16 || (M & 15) != 0 || (K & 63) != 0 || M <= 0 || K <= 0) {
        return false;
    }
    int nw, unr;
    if (!s4g64_vldg_glu_pick(cfg, nsm, M, N, nw, unr)) {
        return false;
    }
    const int grid = M >> 4;
#define S4G64_VLDG_GLU_CASE(NW_, NT_, UNR_)                                                                     \
    if (nw == NW_ && unr == UNR_ && (N + 7) / 8 == NT_) {                                                       \
        k_s4g64_vldg_glu<NW_, NT_, UNR_, L2_EF><<<grid, NW_ * 32, 0, stream>>>(                                 \
            (const uint8_t *) w_gate, (const uint8_t *) w_up, x_q, xs, y, M, K, N, xs_stride, y_stride);       \
        return true;                                                                                            \
    }
    S4G64_VLDG_GLU_CASE(2, 1, 4)
    S4G64_VLDG_GLU_CASE(4, 1, 4)
    S4G64_VLDG_GLU_CASE(4, 2, 2)
    S4G64_VLDG_GLU_CASE(4, 1, 2)
#undef S4G64_VLDG_GLU_CASE
    return false;
}
