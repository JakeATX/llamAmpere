// AI+ trellis prefill IGEMM (fork G15PF). Wide-token dense GEMM for the rate-4 unit layouts (AIT4_U, AIT4_U2,
// AIT4_U2_512) and AIT5_U: Y[n*ldy + m] = sum_k W[m][k] x[n][k], bit-identical to ai4k::gemm<128> (same per-128-K int32
// sums, same epilogue acc += magic_i2f(p) * (d*dx) in ascending chunk order).
//
// Two kernels per M strip:
//   decode: trellis tiles -> s8 m16n8k32 A fragments, fragment-major [slab][chunk][j][lane] uint4 (2 KB per slab chunk),
//           the exact registers ai4k::a_regs_lay produces, so the IMMA inputs do not change.
//   gemm:   CTA 128 rows x 128 tokens, 8 warps as 2 (M) x 4 (N), warp tile 64 x 32 (16 IMMAs per k32 step), 3-stage
//           cp.async ring of A fragments + scale headers + XOR-swizzled activations + activation scales. Token tiles are
//           the fast grid index so the 16 CTAs that share a weight tile run together and read it once from DRAM.
// Integer sums are exact, so the k order inside a chunk does not matter; the float epilogue order is the reference's.
// Header only: no ggml dependencies (the standalone bench includes it).

#pragma once

#include "ai4-kern.cuh"

namespace ai4ig {

constexpr int BM       = 128;
constexpr int SLABS    = BM/16;
constexpr int A_BYTES  = SLABS*2048;
constexpr int SC_BYTES = SLABS*32;
// BN = tokens per CTA (warps = 2 x BN/32, warp tile 64 x 32); BN 128 runs 1 CTA per SM with 3 stages, BN 64 2 CTAs with 2
template <int BN, int MT> constexpr __host__ __device__ int threads() { return (SLABS/MT)*(BN/32)*32; }
template <int BN> constexpr __host__ __device__ int stage_bytes() { return A_BYTES + SC_BYTES + BN*128 + BN*4; }
template <int BN> constexpr __host__ __device__ int stages() { return BN >= 128 ? 3 : 2; }
template <int BN> constexpr __host__ __device__ int smem_bytes() { return stages<BN>()*stage_bytes<BN>(); }
static_assert(smem_bytes<128>() <= 101376 && 2*smem_bytes<64>() <= 102400 - 2*1024, "SM 8.6 shared memory");

// Weight formats the GEMM reads row scales from (fp16 d[16] per slab, 16-B aligned): the AI+ unit layouts (LAY = ai4k::LAY_*)
// and AI6.5NL units (LAY_AI65NL: 1696 B per 16 x 128, scales at 1664 in even units, at 0 in odd units).
constexpr int LAY_AI65NL = 1000;
constexpr int AI65_UNIT  = 1696;
template <int LAY> static __device__ __forceinline__ int64_t slab_stride(int K) {
    if constexpr (LAY == LAY_AI65NL) { return (int64_t) (K/128)*AI65_UNIT; }
    else { return ai4k::slab_bytes_l<LAY>(K); }
}
template <int LAY> static __device__ __forceinline__ int64_t scale_off(int kc) {
    if constexpr (LAY == LAY_AI65NL) { return (int64_t) kc*AI65_UNIT + ((kc & 1) ? 0 : 1664); }
    else { return ai4k::sc_off<LAY>(kc); }
}

// IMMA without volatile, so the scheduler may interleave it with the fragment loads and the epilogue
static __device__ __forceinline__ void mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap(); (void) d; (void) a; (void) b0; (void) b1;
#endif
}

// one warp per (slab, chunk): 8 per block
template <int LAY>
static __global__ void __launch_bounds__(256) k_decode(const uint8_t * __restrict__ W, uint4 * __restrict__ D, int nslab, int K) {
    constexpr int CHB   = ai4k::ch_bytes<LAY>();
    constexpr int CH_U4 = CHB/16;
    __shared__ __align__(16) uint4 s_chunk[8][CH_U4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nk = K/128;
    const int64_t chunk = (int64_t) blockIdx.x*8 + warp;
    if (chunk >= (int64_t) nslab*nk) {
        return;
    }
    const int slab = (int) (chunk/nk), kc = (int) (chunk % nk);
    const uint4 * src = (const uint4 *) (W + (int64_t) slab*ai4k::slab_bytes_l<LAY>(K) + ai4k::chunk_off<LAY>(kc));
#pragma unroll
    for (int i = 0; i < (CH_U4 + 31)/32; ++i) {
        const int idx = lane + i*32;
        if (CH_U4 % 32 == 0 || idx < CH_U4) {
            s_chunk[warp][idx] = __ldg(src + idx);
        }
    }
    __syncwarp();
    const int g = lane >> 2, t = lane & 3;
    const ai4k::k5win wa = ai4k::lay_win<LAY>(g, t & 1), wb = ai4k::lay_win<LAY>(g + 8, t & 1);
    (void) wa; (void) wb;
    const uint32_t * tw = (const uint32_t *) s_chunk[warp];
    uint4 * out = D + chunk*128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a[4];
        ai4k::a_regs_lay<LAY>(tw, j, g, t, wa, wb, a);
        out[j*32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    }
}

// grid = (token tiles, M tiles). D = fragments of this M strip (slab 0 = strip row 0), W = the strip's first slab.
template <int LAY, int XSH, int BN, int MT>
static __global__ void __launch_bounds__(threads<BN, MT>(), BN >= 128 ? 1 : 2) k_gemm(
        const uint8_t * __restrict__ W, const uint4 * __restrict__ D, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xs, float * __restrict__ Y, int64_t ldy, int M, int N, int K) {
    constexpr int THREADS = threads<BN, MT>();
    constexpr int STAGES  = stages<BN>();
    constexpr int SB      = stage_bytes<BN>();
    constexpr int X_BYTES = BN*128;
    constexpr int WN      = BN/32;
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int n0 = blockIdx.x*BN;
    const int slab0 = blockIdx.y*SLABS;
    const int nslab = M/16;
    const int nk = K/128;
    const int XSN = K >> (7 + XSH);
    const int64_t sbytes = slab_stride<LAY>(K);

    // per-thread copy sources (row 0 stands in for rows past M / N: zero-size copies read nothing)
    constexpr int AR = A_BYTES/16/THREADS, XR = X_BYTES/16/THREADS;
    static_assert(AR*THREADS*16 == A_BYTES && XR*THREADS*16 == X_BYTES && THREADS % 128 == 0 || THREADS == 128, "copy split");
    const uint4  * a_src[AR];
    bool           a_ok[AR];
#pragma unroll
    for (int r = 0; r < AR; ++r) {
        const int s = (tid + r*THREADS) >> 7;
        a_ok[r]  = slab0 + s < nslab;
        a_src[r] = D + (a_ok[r] ? (int64_t) (slab0 + s)*nk*128 : 0) + (tid & 127);
    }
    const int8_t * x_src[XR];
    bool           x_ok[XR];
#pragma unroll
    for (int r = 0; r < XR; ++r) {
        const int c = (tid + r*THREADS) >> 3;
        x_ok[r]  = n0 + c < N;
        x_src[r] = Xq + (x_ok[r] ? (int64_t) (n0 + c)*K : 0) + (tid & 7)*16;
    }
    const int a_dst = (tid >> 7)*2048 + (tid & 127)*16;   // + r*THREADS*16
    const int x_dst = A_BYTES + SC_BYTES + (tid >> 3)*128 + (((tid & 7) ^ ((tid >> 3) & 7))*16);   // + r*THREADS*16 (c & 7 unchanged)
    const bool sc_ok = tid < SLABS*2 && slab0 + (tid >> 1) < nslab;
    const uint8_t * sc_src = W + (sc_ok ? (int64_t) (slab0 + (tid >> 1))*sbytes : 0) + (tid & 1)*16;
    const bool xd_ok = tid < BN && n0 + tid < N;
    const float * xd_src = Xs + (xd_ok ? (int64_t) (n0 + tid)*XSN : 0);

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES)*SB;
#pragma unroll
        for (int r = 0; r < AR; ++r) {
            ai4k::cp_async16(st + a_dst + r*THREADS*16, a_src[r] + kc*128, a_ok[r]);
        }
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            ai4k::cp_async16(st + x_dst + r*THREADS*16, x_src[r] + kc*128, x_ok[r]);
        }
        if (tid < SLABS*2) {
            ai4k::cp_async16(st + A_BYTES + tid*16, sc_src + scale_off<LAY>(kc), sc_ok);
        }
        if (tid < BN) {
            ai4k::cp_async4(st + A_BYTES + SC_BYTES + X_BYTES + tid*4, xd_src + (kc >> XSH), xd_ok);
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
        if (s < nk) {
            load_stage(s);
        }
        ai4k::cp_async_commit();
    }

    for (int kc = 0; kc < nk; ++kc) {
        ai4k::cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * st  = smem + (kc % STAGES)*SB;
        const uint4   * sa  = (const uint4 *) st + wm*MT*128;
        const half    * sd  = (const half *) (st + A_BYTES) + wm*MT*16;
        const uint8_t * sx  = st + A_BYTES + SC_BYTES;
        const float   * sxd = (const float *) (sx + X_BYTES);

        uint4 xb[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = wn*32 + nt*8 + g;   // c & 7 == g
            xb[nt][0] = *(const uint4 *) (sx + c*128 + (((2*t)     ^ g)*16));
            xb[nt][1] = *(const uint4 *) (sx + c*128 + (((2*t + 1) ^ g)*16));
        }
        float dx[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dx[nt][0] = sxd[wn*32 + nt*8 + 2*t];
            dx[nt][1] = sxd[wn*32 + nt*8 + 2*t + 1];
        }
        // m-tile outer: the epilogue of m-tile mt has no dependence on the IMMAs of mt + 1, so the scheduler overlaps them
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int p[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) p[nt][i] = 0x4B400000;   // magic_i2f's bias rides in the IMMA accumulator
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 v = sa[mt*128 + j*32 + lane];
                const uint32_t a[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint4 & xv = xb[nt][j >> 1];
                    mma(p[nt], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                }
            }
            if (mt == 0) {
                // next stage's copies go out behind the first m-tile's IMMAs (the slot was freed by this chunk's barrier)
                if (kc + STAGES - 1 < nk) {
                    load_stage(kc + STAGES - 1);
                }
                ai4k::cp_async_commit();
            }
            const float d0 = __half2float(sd[mt*16 + g]);
            const float d1 = __half2float(sd[mt*16 + g + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                // == magic_i2f(sum): the int32 sum plus the bias is the same word either way; acc += f*s as one FFMA
                acc[mt][nt][0] = __fmaf_rn(__int_as_float(p[nt][0]) - 12582912.0f, d0*dx[nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = __fmaf_rn(__int_as_float(p[nt][1]) - 12582912.0f, d0*dx[nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = __fmaf_rn(__int_as_float(p[nt][2]) - 12582912.0f, d1*dx[nt][0], acc[mt][nt][2]);
                acc[mt][nt][3] = __fmaf_rn(__int_as_float(p[nt][3]) - 12582912.0f, d1*dx[nt][1], acc[mt][nt][3]);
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
                Y[(int64_t) c*ldy + r]     = acc[mt][nt][0];
                Y[(int64_t) c*ldy + r + 8] = acc[mt][nt][2];
            }
            if (c + 1 < N) {
                Y[(int64_t) (c + 1)*ldy + r]     = acc[mt][nt][1];
                Y[(int64_t) (c + 1)*ldy + r + 8] = acc[mt][nt][3];
            }
        }
    }
}

// one strip: decode then GEMM. D must hold (M_strip/16)*(K/128)*2048 bytes.
template <int LAY, int XSH, int BN, int MT>
static void launch_gemm(const uint8_t * W, const uint4 * D, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                        int M, int N, int K, cudaStream_t stream) {
    static bool attr[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(k_gemm<LAY, XSH, BN, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<BN>()));
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(k_gemm<LAY, XSH, BN, MT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        attr[dev & 63] = true;
    }
    const dim3 grid((N + BN - 1)/BN, (M/16 + SLABS - 1)/SLABS);
    k_gemm<LAY, XSH, BN, MT><<<grid, threads<BN, MT>(), smem_bytes<BN>(), stream>>>(W, D, Xq, Xs, Y, ldy, M, N, K);
}

template <int LAY>
static void launch_decode(const uint8_t * W, uint4 * D, int M, int K, cudaStream_t stream) {
    const int64_t chunks = (int64_t) (M/16)*(K/128);
    k_decode<LAY><<<(unsigned) ((chunks + 7)/8), 256, 0, stream>>>(W, D, M/16, K);
}

template <int LAY, int XSH, int BN = 128, int MT = 4>
static void launch_strip(const uint8_t * W, uint4 * D, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                         int M, int N, int K, cudaStream_t stream) {
    launch_decode<LAY>(W, D, M, K, stream);
    launch_gemm<LAY, XSH, BN, MT>(W, D, Xq, Xs, Y, ldy, M, N, K, stream);
}

} // namespace ai4ig
