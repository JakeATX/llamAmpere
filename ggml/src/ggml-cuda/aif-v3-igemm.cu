// Predecoded-fragment 128x128 8-warp 3-stage cp.async IGEMM prefill for AIF25_V3 and AIF35_V3
// (both SPAN=256 and SPAN=128) on Ampere SM 8.0 / 8.6.
//
// Two kernels per balanced M-strip (capped at 48 MiB pool scratch):
//   1. k_aif_v3_decode: 1 warp per (slab, 128-K chunk), decodes IH3-4b (AIF25_V3, [0..45]) or
//      IH4-4b (AIF35_V3, [0..60]) once into fragment-major [slab][ch][kg][lane] uint4 (2 KB/chunk).
//   2. k_aif_v3_igemm: CTA 128 rows x 128 tokens, 8 warps (2 M x 4 N), warp tile 64 x 32
//      (16 m16n8k32.s8 IMMAs per kg step, 64 IMMAs per chunk), 3-stage cp.async ring of predecoded
//      A fragments + FP16 scales + XOR-swizzled transposed Q8_1 activations (99,072 B <= 101,376 B).
//      L1-cached __ldg reads of float2 X_ds with exact per-chunk epilogue:
//        acc += wsc * fmaf(ds.y, NEG_BIAS, float(p) * ds.x)
//      Bit-identical to k_aif25v3_prefill_imma / k_aif35v3_prefill_imma.
//
// Default ON on >= 20 GiB cards; kill switch GGML_CUDA_AIF_V3_IGEMM=0, =1 forces on smaller cards.

#include "aif-v3-igemm.cuh"
#include "ai4-igemm-glue.cuh" // ggml_cuda_igemm_vram_ok
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace aif_v3_ig {

constexpr int BM       = 128;
constexpr int BN       = 128;
constexpr int SLABS    = BM / 16;   // 8
constexpr int MT       = 4;         // 64 rows / warp
constexpr int WN       = BN / 32;   // 4 warps along N
constexpr int THREADS  = (SLABS / MT) * WN * 32; // 256
constexpr int STAGES   = 3;
constexpr int A_BYTES  = SLABS * 2048; // 16,384 B
constexpr int SC_BYTES = SLABS * 32;   //    256 B
constexpr int X_BYTES  = BN * 128;     // 16,384 B
constexpr int SB       = A_BYTES + SC_BYTES + X_BYTES; // 33,024 B
constexpr int SMEM_B   = STAGES * SB;  // 99,072 B <= 101,376 B on SM 8.6!
static_assert(SMEM_B <= 101376, "AIF-V3 IGEMM exceeds SM 8.6 dynamic SMEM");

constexpr uint32_t AIF25_MUL   = 0x87D8D12Du;
constexpr float    AIF25_BIAS  = -22.5f;
constexpr uint32_t AIF35_MUL_A = 0xAA73876Bu;
constexpr uint32_t AIF35_MUL_B = 0xC3CCD12Du;
constexpr float    AIF35_BIAS  = -30.0f;

static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ uint32_t decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF25_MUL;
    const uint32_t p1 = s1 * AIF25_MUL;
    const uint32_t X  = prmt(p0, p1, 0x6723u);
    const uint32_t B1 = prmt(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = lop3_or_and(g0, B1 >> 4, 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static __device__ __forceinline__ void decode_window_2q_ih3(uint32_t f, uint32_t & q01, uint32_t & q23) {
    q01 = decode_quad_ih3(f & 0xFFFFu,         (f >>  5) & 0xFFFFu);
    q23 = decode_quad_ih3((f >> 10) & 0xFFFFu, (f >> 15) & 0xFFFFu);
}

static __device__ __forceinline__ uint32_t decode_quad_ih4(uint32_t s0, uint32_t s1) {
    const uint32_t a0  = s0 * AIF35_MUL_A;
    const uint32_t b0  = s0 * AIF35_MUL_B;
    const uint32_t a1  = s1 * AIF35_MUL_A;
    const uint32_t b1  = s1 * AIF35_MUL_B;
    const uint32_t ab0 = prmt(a0, b0, 0x7632u);
    const uint32_t ab1 = prmt(a1, b1, 0x7632u);
    const uint32_t n0  = (ab0 & 0x0F0F0F0Fu) + ((ab0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t n1  = (ab1 & 0x0F0F0F0Fu) + ((ab1 >> 4) & 0x0F0F0F0Fu);
    return prmt(n0, n1, 0x6420u) + prmt(n0, n1, 0x7531u);
}

static __device__ __forceinline__ uint32_t decode_window_1q_ih4(uint32_t f) {
    return decode_quad_ih4(f & 0xFFFFu, (f >> 7) & 0xFFFFu);
}

static __device__ __forceinline__ void cp_async16(void * dst, const void * src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
    (void) dst; (void) src; (void) ok;
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
    NO_DEVICE_CODE;
#endif
}

// One warp per (slab, 128-K chunk), 8 warps per block
template <int SPAN, bool IS_35>
static __global__ void __launch_bounds__(256)
k_aif_v3_decode(const uint8_t * __restrict__ W, uint4 * __restrict__ D, int nslab, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SC_N     = SPAN / 128;
    constexpr int CH_BYTES = IS_35 ? 896 : 640;
    constexpr int CH_U4    = CH_BYTES / 16; // 56 or 40
    constexpr int ROW_W    = IS_35 ? 14 : 10;
    constexpr int BLK_B    = 32 + SC_N * CH_BYTES;

    __shared__ __align__(16) uint4 s_pay[8][CH_U4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nk   = K >> 7;
    const int64_t chunk = (int64_t) blockIdx.x * 8 + warp;
    if (chunk >= (int64_t) nslab * nk) {
        return;
    }
    const int slab = (int) (chunk / nk);
    const int kc   = (int) (chunk - (int64_t) slab * nk);
    const int64_t slab_stride = (int64_t) (nk / SC_N) * BLK_B;
    const uint4 * src = (const uint4 *) (W + (int64_t) slab * slab_stride +
                                         (int64_t) (kc / SC_N) * BLK_B + 32 + (kc % SC_N) * CH_BYTES);
    s_pay[warp][lane] = __ldg(src + lane);
    if (lane + 32 < CH_U4) {
        s_pay[warp][lane + 32] = __ldg(src + lane + 32);
    }
    __syncwarp();

    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t sh0 = (uint32_t) (t & 1) << 4;
    const uint32_t * wp = reinterpret_cast<const uint32_t *>(s_pay[warp]);
    uint4 * out = D + chunk * 128;

    if constexpr (!IS_35) {
        const int wb = (t * 5) >> 1;
        const int w3 = (wb + 3 == 10) ? 0 : (wb + 3);
        const uint32_t * r0 = wp + g * ROW_W;
        const uint32_t * r1 = wp + (g + 8) * ROW_W;
        const uint32_t u0_0 = __funnelshift_r(r0[wb], r0[wb + 1], sh0);
        const uint32_t u1_0 = __funnelshift_r(r0[wb + 1], r0[wb + 2], sh0);
        const uint32_t u2_0 = __funnelshift_r(r0[wb + 2], r0[w3], sh0);
        const uint32_t u0_1 = __funnelshift_r(r1[wb], r1[wb + 1], sh0);
        const uint32_t u1_1 = __funnelshift_r(r1[wb + 1], r1[wb + 2], sh0);
        const uint32_t u2_1 = __funnelshift_r(r1[wb + 2], r1[w3], sh0);
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t f0, f1;
            if      (kg == 0) { f0 = u0_0;                             f1 = u0_1; }
            else if (kg == 1) { f0 = __funnelshift_r(u0_0, u1_0, 20u); f1 = __funnelshift_r(u0_1, u1_1, 20u); }
            else if (kg == 2) { f0 = __funnelshift_r(u1_0, u2_0,  8u); f1 = __funnelshift_r(u1_1, u2_1,  8u); }
            else              { f0 = __funnelshift_r(u1_0, u2_0, 28u); f1 = __funnelshift_r(u1_1, u2_1, 28u); }
            uint32_t fa0, fa1, fa2, fa3;
            decode_window_2q_ih3(f0, fa0, fa2);
            decode_window_2q_ih3(f1, fa1, fa3);
            out[kg * 32 + lane] = make_uint4(fa0, fa1, fa2, fa3);
        }
    } else {
        const int wb = (t * 7) >> 1;
        const int w4 = (wb + 4 >= 14) ? (wb + 4 - 14) : (wb + 4);
        const uint32_t * r0 = wp + g * ROW_W;
        const uint32_t * r1 = wp + (g + 8) * ROW_W;
        const uint32_t u0_0 = __funnelshift_r(r0[wb],     r0[wb + 1], sh0);
        const uint32_t u1_0 = __funnelshift_r(r0[wb + 1], r0[wb + 2], sh0);
        const uint32_t u2_0 = __funnelshift_r(r0[wb + 2], r0[wb + 3], sh0);
        const uint32_t u3_0 = __funnelshift_r(r0[wb + 3], r0[w4],     sh0);
        const uint32_t u0_1 = __funnelshift_r(r1[wb],     r1[wb + 1], sh0);
        const uint32_t u1_1 = __funnelshift_r(r1[wb + 1], r1[wb + 2], sh0);
        const uint32_t u2_1 = __funnelshift_r(r1[wb + 2], r1[wb + 3], sh0);
        const uint32_t u3_1 = __funnelshift_r(r1[wb + 3], r1[w4],     sh0);
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t f0a, f0b, f1a, f1b;
            if (kg == 0) {
                f0a = u0_0;                             f0b = __funnelshift_r(u0_0, u1_0, 14u);
                f1a = u0_1;                             f1b = __funnelshift_r(u0_1, u1_1, 14u);
            } else if (kg == 1) {
                f0a = __funnelshift_r(u0_0, u1_0, 28u); f0b = __funnelshift_r(u1_0, u2_0, 10u);
                f1a = __funnelshift_r(u0_1, u1_1, 28u); f1b = __funnelshift_r(u1_1, u2_1, 10u);
            } else if (kg == 2) {
                f0a = __funnelshift_r(u1_0, u2_0, 24u); f0b = __funnelshift_r(u2_0, u3_0,  6u);
                f1a = __funnelshift_r(u1_1, u2_1, 24u); f1b = __funnelshift_r(u2_1, u3_1,  6u);
            } else {
                f0a = __funnelshift_r(u2_0, u3_0, 20u); f0b = u3_0 >> 2u;
                f1a = __funnelshift_r(u2_1, u3_1, 20u); f1b = u3_1 >> 2u;
            }
            const uint32_t fa0 = decode_window_1q_ih4(f0a);
            const uint32_t fa2 = decode_window_1q_ih4(f0b);
            const uint32_t fa1 = decode_window_1q_ih4(f1a);
            const uint32_t fa3 = decode_window_1q_ih4(f1b);
            out[kg * 32 + lane] = make_uint4(fa0, fa1, fa2, fa3);
        }
    }
#else
    (void) W; (void) D; (void) nslab; (void) K;
    NO_DEVICE_CODE;
#endif
}

template <int SPAN, bool IS_35>
static __global__ void __launch_bounds__(THREADS, 1)
k_aif_v3_igemm(
        const uint8_t * __restrict__ W,
        const uint4   * __restrict__ D,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y,
        int64_t ldy, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SC_N     = SPAN / 128;
    constexpr int CH_BYTES = IS_35 ? 896 : 640;
    constexpr int BLK_B    = 32 + SC_N * CH_BYTES;
    constexpr float NEG_B  = IS_35 ? AIF35_BIAS : AIF25_BIAS;

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int wm    = warp / WN;
    const int wn    = warp % WN;
    const int n0    = blockIdx.x * BN;
    const int slab0 = blockIdx.y * SLABS;
    const int nslab = M >> 4;
    const int nk    = K >> 7;
    const int64_t slab_stride = (int64_t) (nk / SC_N) * BLK_B;

    constexpr int AR = A_BYTES / 16 / THREADS; // 4
    constexpr int XR = X_BYTES / 16 / THREADS; // 4
    const uint4 * a_src[AR];
    bool          a_ok[AR];
#pragma unroll
    for (int r = 0; r < AR; ++r) {
        const int s = (tid + r * THREADS) >> 7;
        a_ok[r]  = (slab0 + s) < nslab;
        a_src[r] = D + (a_ok[r] ? (int64_t) (slab0 + s) * nk * 128 : 0) + (tid & 127);
    }
    const int8_t * x_src[XR];
    bool           x_ok[XR];
#pragma unroll
    for (int r = 0; r < XR; ++r) {
        const int c = (tid + r * THREADS) >> 3;
        x_ok[r]  = (n0 + c) < N;
        x_src[r] = X_q8 + (x_ok[r] ? (int64_t) (n0 + c) * K : 0) + (tid & 7) * 16;
    }
    const int a_dst = (tid >> 7) * 2048 + (tid & 127) * 16;
    const int x_dst = A_BYTES + SC_BYTES + (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) * 16);
    const bool sc_ok = tid < SLABS * 2 && (slab0 + (tid >> 1)) < nslab;
    const uint8_t * sc_src = W + (sc_ok ? (int64_t) (slab0 + (tid >> 1)) * slab_stride : 0) + (tid & 1) * 16;

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES) * SB;
#pragma unroll
        for (int r = 0; r < AR; ++r) {
            cp_async16(st + a_dst + r * THREADS * 16, a_src[r] + kc * 128, a_ok[r]);
        }
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            cp_async16(st + x_dst + r * THREADS * 16, x_src[r] + kc * 128, x_ok[r]);
        }
        if (tid < SLABS * 2) {
            cp_async16(st + A_BYTES + tid * 16, sc_src + (int64_t) (kc / SC_N) * BLK_B, sc_ok);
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
        cp_async_commit();
    }

    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * st = smem + (kc % STAGES) * SB;
        const uint4   * sa = (const uint4 *) st + wm * MT * 128;
        const half    * sd = (const half *) (st + A_BYTES) + wm * MT * 16;
        const uint8_t * sx = st + A_BYTES + SC_BYTES;

        uint4 xb[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = wn * 32 + nt * 8 + g;
            xb[nt][0] = *(const uint4 *) (sx + c * 128 + (((2 * t)     ^ g) * 16));
            xb[nt][1] = *(const uint4 *) (sx + c * 128 + (((2 * t + 1) ^ g) * 16));
        }
        float2 ds[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = n0 + wn * 32 + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            ds[nt][0] = col0 < N ? __ldg(&X_ds[(int64_t) col0 * nk + kc]) : make_float2(0.0f, 0.0f);
            ds[nt][1] = col1 < N ? __ldg(&X_ds[(int64_t) col1 * nk + kc]) : make_float2(0.0f, 0.0f);
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int p[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                p[nt][0] = p[nt][1] = p[nt][2] = p[nt][3] = 0;
#pragma unroll
            for (int kg = 0; kg < 4; ++kg) {
                const uint4 v = sa[mt * 128 + kg * 32 + lane];
                const uint32_t a[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint4 & xv = xb[nt][kg >> 1];
                    mma_s8(p[nt], a, (kg & 1) ? xv.z : xv.x, (kg & 1) ? xv.w : xv.y);
                }
            }
            if (mt == 0) {
                if (kc + STAGES - 1 < nk) {
                    load_stage(kc + STAGES - 1);
                }
                cp_async_commit();
            }
            const float wsc0 = __half2float(sd[mt * 16 + g]);
            const float wsc1 = __half2float(sd[mt * 16 + g + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] += wsc0 * __fmaf_rn(ds[nt][0].y, NEG_B, (float) p[nt][0] * ds[nt][0].x);
                acc[mt][nt][1] += wsc0 * __fmaf_rn(ds[nt][1].y, NEG_B, (float) p[nt][1] * ds[nt][1].x);
                acc[mt][nt][2] += wsc1 * __fmaf_rn(ds[nt][0].y, NEG_B, (float) p[nt][2] * ds[nt][0].x);
                acc[mt][nt][3] += wsc1 * __fmaf_rn(ds[nt][1].y, NEG_B, (float) p[nt][3] * ds[nt][1].x);
            }
        }
    }
    cp_async_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int slab = slab0 + wm * MT + mt;
        if (slab >= nslab) {
            continue;
        }
        const int r = slab * 16 + g;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = n0 + wn * 32 + nt * 8 + 2 * t;
            if (c < N) {
                Y[(int64_t) c * ldy + r]     = acc[mt][nt][0];
                Y[(int64_t) c * ldy + r + 8] = acc[mt][nt][2];
            }
            if (c + 1 < N) {
                Y[(int64_t) (c + 1) * ldy + r]     = acc[mt][nt][1];
                Y[(int64_t) (c + 1) * ldy + r + 8] = acc[mt][nt][3];
            }
        }
    }
#else
    (void) W; (void) D; (void) X_q8; (void) X_ds; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
    NO_DEVICE_CODE;
#endif
}

template <int SPAN, bool IS_35>
static void launch_strip(
        int dev,
        const uint8_t * W, uint4 * D, const int8_t * X_q8, const float2 * X_ds,
        float * Y, int64_t ldy, int M_cur, int N, int K, cudaStream_t stream) {
    static std::atomic<uint64_t> attr_mask{ 0 };
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit == 0ull || (attr_mask.load(std::memory_order_acquire) & bit) == 0ull) {
        CUDA_CHECK(cudaFuncSetAttribute(k_aif_v3_igemm<SPAN, IS_35>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B));
        CUDA_CHECK(cudaFuncSetAttribute(k_aif_v3_igemm<SPAN, IS_35>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        if (bit != 0ull) {
            attr_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    const int64_t chunks = (int64_t) (M_cur >> 4) * (K >> 7);
    k_aif_v3_decode<SPAN, IS_35><<<(unsigned) ((chunks + 7) / 8), 256, 0, stream>>>(W, D, M_cur >> 4, K);
    const dim3 grid((N + BN - 1) / BN, ((M_cur >> 4) + SLABS - 1) / SLABS);
    k_aif_v3_igemm<SPAN, IS_35><<<grid, THREADS, SMEM_B, stream>>>(W, D, X_q8, X_ds, Y, ldy, M_cur, N, K);
}

static std::atomic<uint64_t> g_fires{ 0 };
static std::atomic<uint64_t> g_strips{ 0 };

static void log_stats() {
    fprintf(stderr, "[aif-v3-igemm] GGML_CUDA_AIF_V3_IGEMM fires=%llu strips=%llu\n",
            (unsigned long long) g_fires.load(std::memory_order_relaxed),
            (unsigned long long) g_strips.load(std::memory_order_relaxed));
}

static int env_mode() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AIF_V3_IGEMM");
        const int on = (e == nullptr || e[0] == '\0') ? (ggml_defaults_legacy() ? 0 : 2) : (std::atoi(e) != 0 ? 1 : 0);
        if (on) {
            std::atexit(log_stats);
        }
        return on;
    }();
    return v;
}

} // namespace aif_v3_ig

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_aif_v3_igemm_try(
        ggml_backend_cuda_context & ctx,
        bool is_35,
        int span,
        const uint8_t * W,
        const int8_t * X_q8,
        const float2 * X_ds,
        float * Y,
        int M,
        int N,
        int K,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int mode = aif_v3_ig::env_mode();
    if (mode == 0) {
        return false;
    }
    if ((span != 256 && span != 128) || N < 512 || M <= 0 || (M % 16) != 0 || K <= 0 || (K % span) != 0) {
        return false;
    }
    if (W == nullptr || X_q8 == nullptr || X_ds == nullptr || Y == nullptr ||
            ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(X_q8)) & 15u) != 0u) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != 800 && cc != 860) {
        return false;
    }
    if (mode == 2 && !ggml_cuda_igemm_vram_ok(ctx.device)) {
        return false;
    }
    static const size_t cap = []() {
        const char * e = std::getenv("GGML_CUDA_AIF_V3_IGEMM_STRIP_MB");
        const int64_t mb = e ? std::strtoll(e, nullptr, 10) : 48;
        return (size_t) std::min<int64_t>(std::max<int64_t>(8, mb), 16384) << 20;
    }();
    const size_t uK = (size_t) K;
    const int tiles       = (M + 127) / 128;
    const int max_tiles   = (int) std::max<size_t>(1, cap / (128 * uK));
    const int n_strips    = (tiles + max_tiles - 1) / max_tiles;
    const int strip_tiles = (tiles + n_strips - 1) / n_strips;
    const int m_strip     = std::min(M, strip_tiles * 128);

    ggml_cuda_pool_alloc<int8_t> dec(ctx.pool(), (size_t) m_strip * uK);
    if (dec.get() == nullptr || (reinterpret_cast<uintptr_t>(dec.get()) & 15u) != 0u) {
        return false;
    }

    const int sc_n     = span / 128;
    const int ch_bytes = is_35 ? 896 : 640;
    const int blk_b    = 32 + sc_n * ch_bytes;
    const int64_t sbytes = (int64_t) ((K >> 7) / sc_n) * blk_b;

    int strips = 0;
    for (int m0 = 0; m0 < M; m0 += m_strip, ++strips) {
        const int m_cur = std::min(m_strip, M - m0);
        const uint8_t * Ws = W + (int64_t) (m0 >> 4) * sbytes;
        if (!is_35) {
            if (span == 256) aif_v3_ig::launch_strip<256, false>(ctx.device, Ws, (uint4 *) dec.get(), X_q8, X_ds, Y + m0, M, m_cur, N, K, stream);
            else             aif_v3_ig::launch_strip<128, false>(ctx.device, Ws, (uint4 *) dec.get(), X_q8, X_ds, Y + m0, M, m_cur, N, K, stream);
        } else {
            if (span == 256) aif_v3_ig::launch_strip<256, true >(ctx.device, Ws, (uint4 *) dec.get(), X_q8, X_ds, Y + m0, M, m_cur, N, K, stream);
            else             aif_v3_ig::launch_strip<128, true >(ctx.device, Ws, (uint4 *) dec.get(), X_q8, X_ds, Y + m0, M, m_cur, N, K, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    aif_v3_ig::g_fires.fetch_add(1, std::memory_order_relaxed);
    aif_v3_ig::g_strips.fetch_add(strips, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, is_35, span, W, X_q8, X_ds, Y, M, N, K, stream);
    return false;
#endif
}
