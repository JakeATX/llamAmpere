// AI8H dense prefill IGEMM (fork G15PF). Y[n*M + m] = sum_k W[m][k] x[n][k] for GGML_TYPE_AI8H weights and the 128-span
// rot-quant activations (Xq[n*K + k], Xs[u*xs_stride + n]), bit-identical to k_ai8h_coop<..., ACT_SPAN 128> without
// split-K: every k32 group's int32 sum gets the same acc = fma(sum, (d_top*m_j)*dx, acc) in ascending (unit, j) order.
//
// CTA 128 rows x 128 tokens, 16 warps as 4 (M) x 4 (N), warp tile 32 x 32 (8 IMMAs per k32 group), 3-stage cp.async ring
// of raw 2112-B weight units + XOR-swizzled activations + the unit's 128 activation scales. A and B fragments come
// from ldmatrix (the unit's q[k16][row] layout is already conflict-free). Token tiles are the fast grid index.
// Header only: no ggml dependencies (the standalone bench includes it).

#pragma once

#include "ai4-kern.cuh"

namespace ai8ig {

constexpr int BM       = 128;
constexpr int BN       = 128;
constexpr int SLABS    = BM/16;
#ifndef AI8IG_MT
#define AI8IG_MT 2
#endif
constexpr int MT       = AI8IG_MT;
constexpr int WN       = BN/32;
constexpr int THREADS  = (SLABS/MT)*WN*32;
constexpr int UNIT     = 2112;   // 64 B ds[16] + 2048 B q[8][16] (16 B = 16 K of one row)
constexpr int W_BYTES  = SLABS*UNIT;
constexpr int X_BYTES  = BN*128;
constexpr int XS_BYTES = BN*4;
constexpr int SB       = W_BYTES + X_BYTES + XS_BYTES;
constexpr int STAGES   = 3;
#ifndef AI8IG_JUNROLL
#define AI8IG_JUNROLL 2
#endif
constexpr int JU       = AI8IG_JUNROLL;
constexpr int SMEM     = STAGES*SB;
static_assert(SMEM <= 101376, "SM 8.6 shared memory");

static __device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
#else
    __trap(); (void) r; (void) s;
#endif
}

// D = A*B + magic in every lane: the accumulator seed is one register, not four MOVs per IMMA
static __device__ __forceinline__ void mma_magic(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
#else
    __trap(); (void) d; (void) a; (void) b0; (void) b1; (void) magic;
#endif
}

// (v & 15) + 1 as an exact float without I2F
static __device__ __forceinline__ float u4_p1(uint32_t v) {
    return __uint_as_float(0x4B000001u + (v & 0xFu)) - 8388608.0f;
}

// grid = (token tiles, M tiles)
static __global__ void __launch_bounds__(THREADS, 1) k_gemm(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N, int K, int xs_stride) {
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int n0 = blockIdx.x*BN;
    const int slab0 = blockIdx.y*SLABS;
    const int nslab = M/16;
    const int nu = K/128;
    const int64_t sbytes = (int64_t) nu*UNIT;

    // per-thread copy sources (row 0 stands in for rows past M / N: zero-size copies read nothing)
    constexpr int W_CH = W_BYTES/16;                      // 1056
    constexpr int WR   = (W_CH + THREADS - 1)/THREADS;    // 5
    constexpr int XR   = X_BYTES/16/THREADS;              // 4
    const uint8_t * w_src[WR];
    int             w_dst[WR];
    bool            w_ok[WR];
#pragma unroll
    for (int r = 0; r < WR; ++r) {
        const int i = r*THREADS + tid;
        const int s = i/(UNIT/16), c = i - s*(UNIT/16);
        w_ok[r]  = i < W_CH && slab0 + s < nslab;
        w_src[r] = W + (w_ok[r] ? (int64_t) (slab0 + s)*sbytes + c*16 : 0);
        w_dst[r] = i < W_CH ? s*UNIT + c*16 : 0;
    }
    const int8_t * x_src[XR];
    bool           x_ok[XR];
#pragma unroll
    for (int r = 0; r < XR; ++r) {
        const int c = (tid + r*THREADS) >> 3;
        x_ok[r]  = n0 + c < N;
        x_src[r] = Xq + (x_ok[r] ? (int64_t) (n0 + c)*K : 0) + (tid & 7)*16;
    }
    const int x_dst = W_BYTES + (tid >> 3)*128 + (((tid & 7) ^ ((tid >> 3) & 7))*16);   // + r*THREADS*16 (c & 7 unchanged)
    const bool xs_ok = tid < BN/4 && n0 + tid*4 < xs_stride;
    const float * xs_src = Xs + (xs_ok ? n0 + tid*4 : 0);

    auto load_stage = [&](int u) {
        uint8_t * st = smem + (u % STAGES)*SB;
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            if (r*THREADS + THREADS <= W_CH || r*THREADS + tid < W_CH) {
                ai4k::cp_async16(st + w_dst[r], w_src[r] + (int64_t) u*UNIT, w_ok[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            ai4k::cp_async16(st + x_dst + r*THREADS*16, x_src[r] + u*128, x_ok[r]);
        }
        if (tid < BN/4) {
            ai4k::cp_async16(st + W_BYTES + X_BYTES + tid*16, xs_src + (int64_t) u*xs_stride, xs_ok);
        }
    };

    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nu) {
            load_stage(s);
        }
        ai4k::cp_async_commit();
    }

    // ldmatrix lane addresses: A = q[2j + (lane >> 4)][lane & 15] of the warp's slab, B = token row n_row, k16 2j + bit 3
    const uint32_t s_base = (uint32_t) __cvta_generic_to_shared(smem);
    const uint32_t a_lane = (uint32_t) ((wm*MT)*UNIT + 64 + ((lane >> 4)*16 + (lane & 15))*16);
    uint32_t b_row[2];
    int      b_sw[2];
#pragma unroll
    for (int np = 0; np < 2; ++np) {
        const int n_row = wn*32 + np*16 + (lane >> 4)*8 + (lane & 7);
        b_row[np] = (uint32_t) (W_BYTES + n_row*128);
        b_sw[np]  = n_row & 7;
    }
    const int b_hi = (lane >> 3) & 1;

    for (int u = 0; u < nu; ++u) {
        ai4k::cp_async_wait<STAGES - 2>();
        __syncthreads();

        const int st_off = (u % STAGES)*SB;
        const uint8_t * st = smem + st_off;
        const uint32_t s_st = s_base + st_off;

        uint32_t ds0[MT], ds1[MT];
        float dw0[MT], dw1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t * ds = (const uint32_t *) (st + (wm*MT + mt)*UNIT);
            ds0[mt] = ds[g];
            ds1[mt] = ds[g + 8];
            dw0[mt] = __half2float(__ushort_as_half((uint16_t) (ds0[mt] & 0xFFFFu)));
            dw1[mt] = __half2float(__ushort_as_half((uint16_t) (ds1[mt] & 0xFFFFu)));
        }
        const float * sxs = (const float *) (st + W_BYTES + X_BYTES);
        float dx[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dx[nt][0] = sxs[wn*32 + nt*8 + 2*t];
            dx[nt][1] = sxs[wn*32 + nt*8 + 2*t + 1];
        }

#pragma unroll JU
        for (int j = 0; j < 4; ++j) {
            const int sh = 16 + 4*j;
            uint32_t b[4][2];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t r[4];
                ldsm_x4(r, s_st + b_row[np] + (uint32_t) ((((2*j + b_hi) ^ b_sw[np]))*16));
                b[2*np][0] = r[0]; b[2*np][1] = r[1]; b[2*np + 1][0] = r[2]; b[2*np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                ldsm_x4(a, s_st + a_lane + (uint32_t) (mt*UNIT + j*512));
                int p[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_magic(p[nt], a, b[nt][0], b[nt][1], 0x4B400000);   // exact 1-FADD i2f: |sum32| < 2^22
                }
                if (j == 0 && mt == 0) {
                    if (u + STAGES - 1 < nu) {
                        load_stage(u + STAGES - 1);
                    }
                    ai4k::cp_async_commit();
                }
                const float s0 = dw0[mt]*u4_p1(ds0[mt] >> sh);
                const float s1 = dw1[mt]*u4_p1(ds1[mt] >> sh);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[mt][nt][0] = __fmaf_rn(__int_as_float(p[nt][0]) - 12582912.0f, s0*dx[nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn(__int_as_float(p[nt][1]) - 12582912.0f, s0*dx[nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn(__int_as_float(p[nt][2]) - 12582912.0f, s1*dx[nt][0], acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn(__int_as_float(p[nt][3]) - 12582912.0f, s1*dx[nt][1], acc[mt][nt][3]);
                }
            }
        }
    }
    ai4k::cp_async_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int slab = slab0 + wm*MT + mt;
        if (slab >= nslab) {
            continue;
        }
        const int r = slab*16 + g;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = n0 + wn*32 + nt*8 + 2*t;
            if (c < N) {
                Y[(int64_t) c*M + r]     = acc[mt][nt][0];
                Y[(int64_t) c*M + r + 8] = acc[mt][nt][2];
            }
            if (c + 1 < N) {
                Y[(int64_t) (c + 1)*M + r]     = acc[mt][nt][1];
                Y[(int64_t) (c + 1)*M + r + 8] = acc[mt][nt][3];
            }
        }
    }
}

static void launch_gemm(const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y, int M, int N, int K, int xs_stride,
                        cudaStream_t stream) {
    static bool attr[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(k_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(k_gemm, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        attr[dev & 63] = true;
    }
    const dim3 grid((N + BN - 1)/BN, (M/16 + SLABS - 1)/SLABS);
    k_gemm<<<grid, THREADS, SMEM, stream>>>(W, Xq, Xs, Y, M, N, K, xs_stride);
}

} // namespace ai8ig
