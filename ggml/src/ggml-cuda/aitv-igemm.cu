// Predecoded-fragment 128x128 8-warp 3-stage cp.async IGEMM prefill for AIT4V_U2_512 (F_BITS=2) and
// AIT5V_U2_512 (F_BITS=3) on Ampere SM 8.0 / 8.6.
//
// Two kernels per balanced M-strip (capped at 48 MiB pool scratch):
//   1. k_aitv_decode: 1 warp per (slab, 128-K chunk), decodes the coarse+fine vernier weights once into
//      fragment-major [slab][ch][kg][lane] uint4 (2 KB/chunk) in the m16n8k32 A-fragment layout of
//      k_aitv_verify_imma (a0 = row g lo, a1 = row g+8 lo, a2 = row g hi, a3 = row g+8 hi).
//   2. k_aitv_igemm: CTA 128 rows x 128 tokens, 8 warps (2 M x 4 N), warp tile 64 x 32
//      (16 m16n8k32.u8.s8 IMMAs per kg step, 64 IMMAs per chunk), 3-stage cp.async ring of predecoded
//      A fragments + XOR-swizzled transposed natural-order Xq, plus a 2-stage buffer of FP16 scales
//      and per-H256 Xd / Xs (100,864 B <= 101,376 B), B fragments via ldmatrix.x4.
//      Per-H256 (256-K) FP32 epilogue: 256 elems, q <= 236 (AIT4V <= 228), |Xq| <= 127
//      => |p| <= 7,672,832 < 2^23 < 2^24 (no int32 overflow; (float) p is bit-exact in FP32).
//        acc = fmaf(wsc, fmaf((float) p, xd, xs * -centre), acc)
//
// Default ON on >= 20 GiB cards; kill switch GGML_CUDA_AITV_IGEMM=0, =1 forces on smaller cards.
// GGML_CUDA_AITV_IGEMM_MIN_N overrides the default N cutoff (default 257, measured RTX 3090 crossover).

#include "aitv-igemm.cuh"
#include "ggml-ait5v.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace aitv_ig {

constexpr int BM       = 128;
constexpr int BN       = 128;
constexpr int SLABS    = BM / 16;   // 8
constexpr int MT       = 4;         // 64 rows / warp
constexpr int WN       = BN / 32;   // 4 warps along N
constexpr int THREADS  = (SLABS / MT) * WN * 32; // 256
constexpr int STAGES   = 3;
constexpr int A_BYTES  = SLABS * 2048; // 16,384 B
constexpr int X_BYTES  = BN * 128;     // 16,384 B
constexpr int SB       = A_BYTES + X_BYTES; // 32,768 B
constexpr int SC_D     = SLABS * 32;        //    256 B (FP16 row scales)
constexpr int SC_BYTES = SC_D + 2 * BN * 4; //  1,280 B (scales + H256 Xd, Xs)
constexpr int SMEM_B   = STAGES * SB + 2 * SC_BYTES; // 100,864 B <= 101,376 B on SM 8.6
static_assert(SMEM_B <= 101376, "AITV IGEMM exceeds SM 8.6 dynamic SMEM");

constexpr int CW_OFF = AIT5V_SCALE_BYTES;                      // 32
constexpr int FW_OFF = AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES; // 2080
static_assert(AIT4V_SCALE_BYTES == AIT5V_SCALE_BYTES && AIT4V_COARSE_BYTES == AIT5V_COARSE_BYTES,
        "AIT4V and AIT5V must share the scale header and coarse ring layout");
static_assert(CW_OFF % 16 == 0 && FW_OFF % 16 == 0, "coarse / fine planes must be 16 B aligned");
static_assert(AIT4V_BLOCK_BYTES % 16 == 0 && AIT5V_BLOCK_BYTES % 16 == 0, "blocks must be 16 B aligned");

template <int F_BITS> static constexpr __host__ __device__ int blk_bytes() { return F_BITS == 2 ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES; } // 4128 / 5152
template <int F_BITS> static constexpr __host__ __device__ int fw_row() { return F_BITS == 2 ? AIT4V_FINE_ROW_WORDS : AIT5V_FINE_ROW_WORDS; } // 32 / 48
template <int F_BITS> static constexpr __host__ __device__ int fw_grp() { return F_BITS == 2 ? 2 : 3; }
template <int F_BITS> static constexpr __host__ __device__ float neg_centre() { return F_BITS == 2 ? -AIT4V_CENTRE : -AIT5V_CENTRE; } // -114 / -118

__constant__ static const uint32_t c_k0[4] = { AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3 };
__constant__ static const uint32_t c_k1[4] = { AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3 };

static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// 4 unsigned u8 weights q = 3 * c + fine (fine already shifted by the per-type delta)
static __device__ __forceinline__ uint32_t decode_q4(
        uint32_t w_prev, uint32_t w_cur, uint32_t perm, uint32_t k0, uint32_t k1, uint32_t fine) {
    const uint32_t st = prmt(w_prev, w_cur, perm);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return (qa + qb) * 3u + fine;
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

static __device__ __forceinline__ void cp_async4(void * dst, const void * src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 4 : 0) : "memory");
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

// Lane l addresses row (l & 7) of 8x16 B matrix (l >> 3); lane (g, t) receives u32 word t of row g of each matrix.
static __device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa) : "memory");
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
    NO_DEVICE_CODE;
#endif
}

// One warp per (slab, 128-K chunk), 8 warps per block. Chunk kc covers groups grp_base..grp_base+3 of 512-K block kc >> 2.
// Lane (g, t) decodes rows g and g + 8, steps t (k = 4t) and t + 4 (k = 16 + 4t) of each 32-weight group.
template <int F_BITS>
static __global__ void __launch_bounds__(256)
k_aitv_decode(const uint8_t * __restrict__ W, uint4 * __restrict__ D, int nslab, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BLK_B  = blk_bytes<F_BITS>();
    constexpr int FW_ROW = fw_row<F_BITS>();
    constexpr int FW_GRP = fw_grp<F_BITS>();
    constexpr int FW_U4  = FW_GRP;           // 4 groups x FW_GRP words = FW_GRP uint4 per row per chunk

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nk   = K >> 7;
    const int64_t chunk = (int64_t) blockIdx.x * 8 + warp;
    if (chunk >= (int64_t) nslab * nk) {
        return;
    }
    const int slab     = (int) (chunk / nk);
    const int kc       = (int) (chunk - (int64_t) slab * nk);
    const int ch4      = kc & 3;
    const int grp_base = ch4 * 4;
    const int64_t slab_stride = (int64_t) (K >> 9) * BLK_B;
    const uint8_t * bp = W + (int64_t) slab * slab_stride + (int64_t) (kc >> 2) * BLK_B;

    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t k0_t   = c_k0[t];
    const uint32_t k1_t   = c_k1[t];
    const uint32_t perm_t = 0x1234u + 0x1111u * (uint32_t) t;

    const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(bp + CW_OFF) + g * 32;
    const uint32_t * cw1 = cw0 + 8 * 32;
    const uint4    * cv0 = reinterpret_cast<const uint4 *>(cw0 + grp_base * 2);
    const uint4    * cv1 = reinterpret_cast<const uint4 *>(cw1 + grp_base * 2);
    const uint4    * fv0 = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(bp + FW_OFF) + g * FW_ROW + grp_base * FW_GRP);
    const uint4    * fv1 = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(bp + FW_OFF) + (g + 8) * FW_ROW + grp_base * FW_GRP);

    uint32_t wp0 = __ldg(cw0 + ((grp_base * 2 - 1) & 31));
    uint32_t wp1 = __ldg(cw1 + ((grp_base * 2 - 1) & 31));

    uint32_t c0[8], c1[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 u0 = __ldg(cv0 + i);
        const uint4 u1 = __ldg(cv1 + i);
        c0[4 * i + 0] = u0.x; c0[4 * i + 1] = u0.y; c0[4 * i + 2] = u0.z; c0[4 * i + 3] = u0.w;
        c1[4 * i + 0] = u1.x; c1[4 * i + 1] = u1.y; c1[4 * i + 2] = u1.z; c1[4 * i + 3] = u1.w;
    }
    uint32_t f0[4 * FW_U4], f1[4 * FW_U4];
#pragma unroll
    for (int i = 0; i < FW_U4; ++i) {
        const uint4 u0 = __ldg(fv0 + i);
        const uint4 u1 = __ldg(fv1 + i);
        f0[4 * i + 0] = u0.x; f0[4 * i + 1] = u0.y; f0[4 * i + 2] = u0.z; f0[4 * i + 3] = u0.w;
        f1[4 * i + 0] = u1.x; f1[4 * i + 1] = u1.y; f1[4 * i + 2] = u1.z; f1[4 * i + 3] = u1.w;
    }

    const int sh2 = t << 1;
    uint4 * out = D + chunk * 128;
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const uint32_t w0a = c0[2 * kg], w0b = c0[2 * kg + 1];
        const uint32_t w1a = c1[2 * kg], w1b = c1[2 * kg + 1];
        uint32_t f0l, f0h, f1l, f1h;
        if constexpr (F_BITS == 2) {
            f0l = ((f0[2 * kg + 0] >> sh2) & 0x03030303u) << 4;
            f0h = ((f0[2 * kg + 1] >> sh2) & 0x03030303u) << 4;
            f1l = ((f1[2 * kg + 0] >> sh2) & 0x03030303u) << 4;
            f1h = ((f1[2 * kg + 1] >> sh2) & 0x03030303u) << 4;
        } else {
            const uint32_t p00 = f0[3 * kg + 0], p01 = f0[3 * kg + 1], p02 = f0[3 * kg + 2];
            const uint32_t p10 = f1[3 * kg + 0], p11 = f1[3 * kg + 1], p12 = f1[3 * kg + 2];
            f0l = (((p00 >> sh2) & 0x03030303u) << 3) | (((p02 >> t)       & 0x01010101u) << 5);
            f0h = (((p01 >> sh2) & 0x03030303u) << 3) | (((p02 >> (t + 4)) & 0x01010101u) << 5);
            f1l = (((p10 >> sh2) & 0x03030303u) << 3) | (((p12 >> t)       & 0x01010101u) << 5);
            f1h = (((p11 >> sh2) & 0x03030303u) << 3) | (((p12 >> (t + 4)) & 0x01010101u) << 5);
        }
        const uint32_t a0 = decode_q4(wp0, w0a, perm_t, k0_t, k1_t, f0l);
        const uint32_t a1 = decode_q4(wp1, w1a, perm_t, k0_t, k1_t, f1l);
        const uint32_t a2 = decode_q4(w0a, w0b, perm_t, k0_t, k1_t, f0h);
        const uint32_t a3 = decode_q4(w1a, w1b, perm_t, k0_t, k1_t, f1h);
        wp0 = w0b;
        wp1 = w1b;
        out[kg * 32 + lane] = make_uint4(a0, a1, a2, a3);
    }
#else
    (void) W; (void) D; (void) nslab; (void) K;
    NO_DEVICE_CODE;
#endif
}

template <int F_BITS>
static __global__ void __launch_bounds__(THREADS, 1)
k_aitv_igemm(
        const uint8_t * __restrict__ W,
        const uint4   * __restrict__ D,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int   BLK_B  = blk_bytes<F_BITS>();
    constexpr float NEG_C  = neg_centre<F_BITS>();

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int wm     = warp / WN;
    const int wn     = warp % WN;
    const int n0     = blockIdx.x * BN;
    const int slab0  = blockIdx.y * SLABS;
    const int nslab  = M >> 4;
    const int nk     = K >> 7;
    const int n_h256 = K >> 8;
    const int64_t slab_stride = (int64_t) (K >> 9) * BLK_B;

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
        x_src[r] = Xq + (x_ok[r] ? (int64_t) (n0 + c) * K : 0) + (tid & 7) * 16;
    }
    const int a_dst = (tid >> 7) * 2048 + (tid & 127) * 16;
    const int x_dst = A_BYTES + (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) * 16);
    const bool sc_ok = tid < SLABS * 2 && (slab0 + (tid >> 1)) < nslab;
    const uint8_t * sc_src = W + (sc_ok ? (int64_t) (slab0 + (tid >> 1)) * slab_stride : 0) + (tid & 1) * 16;
    const int xds_c = tid & (BN - 1);
    const bool xds_ok = (n0 + xds_c) < N;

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
        if ((kc & 1) == 0) {
            const int h = kc >> 1;
            uint8_t * sc = smem + STAGES * SB + (h & 1) * SC_BYTES;
            if (tid < SLABS * 2) {
                cp_async16(sc + tid * 16, sc_src + (int64_t) (kc >> 2) * BLK_B, sc_ok);
            }
            if (tid < BN) {
                cp_async4(sc + SC_D + xds_c * 4, xds_ok ? Xd + (int64_t) (n0 + xds_c) * n_h256 + h : Xd, xds_ok);
            } else {
                cp_async4(sc + SC_D + BN * 4 + xds_c * 4, xds_ok ? Xs + (int64_t) (n0 + xds_c) * n_h256 + h : Xs, xds_ok);
            }
        }
    };

    int   p[MT][4][4];
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[mt][nt][i]   = 0;
                acc[mt][nt][i] = 0.0f;
            }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s);
        }
        cp_async_commit();
    }

    // ldmatrix row address: column wn*32 + nt*8 + (lane & 7), 16 B chunk (lane >> 3) (+4 for the second x4)
    const int lm_row = lane & 7;
    const int lm_mat = lane >> 3;

    // K % 512 == 0 => nk % 4 == 0 (always even), so every H256 half spans (kc even, kc odd).
    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * st = smem + (kc % STAGES) * SB;
        const uint4   * sa = (const uint4 *) st + wm * MT * 128;
        const uint8_t * sx = st + A_BYTES;

        // xb[nt][j] = u32 word t of 16 B chunk j (k = 16 j + 4 t) for token column g of n-tile nt
        uint32_t xb[4][8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint8_t * col = sx + (wn * 32 + nt * 8 + lm_row) * 128;
            ldmatrix_x4(xb[nt][0], xb[nt][1], xb[nt][2], xb[nt][3], col + (((lm_mat)     ^ lm_row) * 16));
            ldmatrix_x4(xb[nt][4], xb[nt][5], xb[nt][6], xb[nt][7], col + (((lm_mat + 4) ^ lm_row) * 16));
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int kg = 0; kg < 4; ++kg) {
                const uint4 v = sa[mt * 128 + kg * 32 + lane];
                const uint32_t a[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_u8s8(p[mt][nt], a, xb[nt][2 * kg], xb[nt][2 * kg + 1]);
                }
            }
            if (mt == 0) {
                if (kc + STAGES - 1 < nk) {
                    load_stage(kc + STAGES - 1);
                }
                cp_async_commit();
            }
        }

        if (kc & 1) {
            // End of H256 (kc >> 1): 256 elems, q <= 236, |Xq| <= 127 => |p| <= 7,672,832 < 2^23 < 2^24.
            // Plain (float) p is bit-exact in FP32 and zero int32 overflow is possible.
            const uint8_t * sc  = smem + STAGES * SB + ((kc >> 1) & 1) * SC_BYTES;
            const half    * sd  = (const half *) sc + wm * MT * 16;
            const float   * sxd = (const float *) (sc + SC_D);
            const float   * sxs = sxd + BN;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = wn * 32 + nt * 8 + 2 * t;
                const float xd0 = sxd[c];
                const float xd1 = sxd[c + 1];
                const float xs0 = sxs[c] * NEG_C;
                const float xs1 = sxs[c + 1] * NEG_C;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float wsc0 = __half2float(sd[mt * 16 + g]);
                    const float wsc1 = __half2float(sd[mt * 16 + g + 8]);
                    acc[mt][nt][0] = fmaf(wsc0, fmaf((float) p[mt][nt][0], xd0, xs0), acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(wsc0, fmaf((float) p[mt][nt][1], xd1, xs1), acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(wsc1, fmaf((float) p[mt][nt][2], xd0, xs0), acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(wsc1, fmaf((float) p[mt][nt][3], xd1, xs1), acc[mt][nt][3]);
                    p[mt][nt][0] = 0;
                    p[mt][nt][1] = 0;
                    p[mt][nt][2] = 0;
                    p[mt][nt][3] = 0;
                }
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
    (void) W; (void) D; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
    NO_DEVICE_CODE;
#endif
}

template <int F_BITS>
static void launch_strip(
        int dev,
        const uint8_t * W, uint4 * D, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int M_cur, int N, int K, cudaStream_t stream) {
    static std::atomic<uint64_t> attr_mask{ 0 };
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit == 0ull || (attr_mask.load(std::memory_order_acquire) & bit) == 0ull) {
        CUDA_CHECK(cudaFuncSetAttribute(k_aitv_igemm<F_BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B));
        CUDA_CHECK(cudaFuncSetAttribute(k_aitv_igemm<F_BITS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        if (bit != 0ull) {
            attr_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    const int64_t chunks = (int64_t) (M_cur >> 4) * (K >> 7);
    k_aitv_decode<F_BITS><<<(unsigned) ((chunks + 7) / 8), 256, 0, stream>>>(W, D, M_cur >> 4, K);
    const dim3 grid((N + BN - 1) / BN, ((M_cur >> 4) + SLABS - 1) / SLABS);
    k_aitv_igemm<F_BITS><<<grid, THREADS, SMEM_B, stream>>>(W, D, Xq, Xd, Xs, Y, ldy, M_cur, N, K);
}

static bool shape_ok(ggml_type w_type, const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
                     const float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy) {
    if (w_type != GGML_TYPE_AIT4V_U2_512 && w_type != GGML_TYPE_AIT5V_U2_512) {
        return false;
    }
    if (M <= 0 || N <= 0 || K <= 0 || (M % 16) != 0 || (K % 512) != 0 || ldy < M ||
            M > INT_MAX || N > INT_MAX || K > INT_MAX) {
        return false;
    }
    if (W == nullptr || Xq == nullptr || Xd == nullptr || Xs == nullptr || Y == nullptr ||
            ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(Xq)) & 15u) != 0u) {
        return false;
    }
    return true;
}

// Balanced strips of whole 128-row tiles; scratch holds m_strip * K bytes of predecoded fragments.
static int run_strips(
        int dev, ggml_type w_type,
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int M, int N, int K, int64_t ldy, uint4 * dec, int m_strip, cudaStream_t stream) {
    const bool is_4v = w_type == GGML_TYPE_AIT4V_U2_512;
    const int64_t sbytes = (int64_t) (K >> 9) * (is_4v ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES);
    int strips = 0;
    for (int m0 = 0; m0 < M; m0 += m_strip, ++strips) {
        const int m_cur = std::min(m_strip, M - m0);
        const uint8_t * Ws = W + (int64_t) (m0 >> 4) * sbytes;
        if (is_4v) {
            launch_strip<2>(dev, Ws, dec, Xq, Xd, Xs, Y + m0, ldy, m_cur, N, K, stream);
        } else {
            launch_strip<3>(dev, Ws, dec, Xq, Xd, Xs, Y + m0, ldy, m_cur, N, K, stream);
        }
    }
    return strips;
}

static int strip_rows(int M, int K, size_t cap) {
    const size_t uK        = (size_t) K;
    const int tiles        = (M + 127) / 128;
    const int max_tiles    = (int) std::max<size_t>(1, cap / (128 * uK));
    const int n_strips     = (tiles + max_tiles - 1) / max_tiles;
    const int strip_tiles  = (tiles + n_strips - 1) / n_strips;
    return std::min(M, strip_tiles * 128);
}

static std::atomic<uint64_t> g_fires{ 0 };
static std::atomic<uint64_t> g_strips{ 0 };

static void log_stats() {
    const unsigned long long f = (unsigned long long) g_fires.load(std::memory_order_relaxed);
    if (f > 0) {
        fprintf(stderr, "[aitv-igemm] GGML_CUDA_AITV_IGEMM fires=%llu strips=%llu\n",
                f, (unsigned long long) g_strips.load(std::memory_order_relaxed));
    }
}

static int env_mode() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITV_IGEMM");
        int on = ggml_defaults_legacy() ? 0 : 2;
        if (e != nullptr && e[0] != '\0') {
            const int x = std::atoi(e);
            on = x == 0 ? 0 : (x == 1 ? 1 : 2);
        }
        const char * lg = std::getenv("GGML_CUDA_AITV_IGEMM_LOG");
        if (on && lg != nullptr && lg[0] != '\0' && std::atoi(lg) != 0) {
            std::atexit(log_stats);
        }
        return on;
    }();
    return v;
}

static int env_min_n() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITV_IGEMM_MIN_N");
        if (e != nullptr && e[0] != '\0') {
            return (int) std::max<long long>(1LL, std::min<long long>(65536LL, std::strtoll(e, nullptr, 10)));
        }
        return 257;
    }();
    return v;
}

static bool vram_ok(int device) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    int v = cache[device].load(std::memory_order_relaxed); // 0 = unknown, 1 = no, 2 = yes
    if (v == 0) {
        cudaDeviceProp prop;
        v = (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.totalGlobalMem >= (size_t(20) << 30)) ? 2 : 1;
        cache[device].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

} // namespace aitv_ig

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_aitv_igemm_try(
        ggml_backend_cuda_context & ctx,
        ggml_type w_type,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xd,
        const float * Xs,
        float * Y,
        int64_t M,
        int64_t N,
        int64_t K,
        int64_t ldy,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int mode = aitv_ig::env_mode();
    if (mode == 0 || N < aitv_ig::env_min_n()) {
        return false;
    }
    if (!aitv_ig::shape_ok(w_type, W, Xq, Xd, Xs, Y, M, N, K, ldy)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (mode == 2 && (cc >= GGML_CUDA_CC_ADA_LOVELACE || !aitv_ig::vram_ok(ctx.device))) {
        return false;
    }
    static const size_t cap = []() {
        const char * e = std::getenv("GGML_CUDA_AITV_IGEMM_STRIP_MB");
        const long long mb = (e && e[0]) ? std::strtoll(e, nullptr, 10) : 48LL;
        return (size_t) std::max<long long>(8LL, std::min<long long>(16384LL, mb)) << 20;
    }();
    const int m_strip = aitv_ig::strip_rows((int) M, (int) K, cap);

    ggml_cuda_pool_alloc<int8_t> dec(ctx.pool(), (size_t) m_strip * (size_t) K);
    if (dec.get() == nullptr || (reinterpret_cast<uintptr_t>(dec.get()) & 15u) != 0u) {
        return false;
    }
    const int strips = aitv_ig::run_strips(ctx.device, w_type, W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy,
                                           reinterpret_cast<uint4 *>(dec.get()), m_strip, stream);
    CUDA_CHECK(cudaGetLastError());
    aitv_ig::g_fires.fetch_add(1, std::memory_order_relaxed);
    aitv_ig::g_strips.fetch_add(strips, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_type, W, Xq, Xd, Xs, Y, M, N, K, ldy, stream);
    return false;
#endif
}

bool ggml_cuda_aitv_igemm_raw(
        ggml_type w_type,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xd,
        const float * Xs,
        float * Y,
        int64_t M,
        int64_t N,
        int64_t K,
        int64_t ldy,
        void * scratch,
        size_t scratch_bytes,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!aitv_ig::shape_ok(w_type, W, Xq, Xd, Xs, Y, M, N, K, ldy)) {
        return false;
    }
    if (scratch == nullptr || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u || scratch_bytes < (size_t) 128 * (size_t) K) {
        return false;
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int m_strip = aitv_ig::strip_rows((int) M, (int) K, scratch_bytes);
    aitv_ig::run_strips(dev, w_type, W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy,
                        reinterpret_cast<uint4 *>(scratch), m_strip, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(w_type, W, Xq, Xd, Xs, Y, M, N, K, ldy, scratch, scratch_bytes, stream);
    return false;
#endif
}
