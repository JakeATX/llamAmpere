// Predecoded-fragment 128x128 8-warp 3-stage cp.async IGEMM prefill for all 5 Vernier low-bit formats:
//   AIT175V (138), AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137) on Ampere SM 8.0 / 8.6.
//
// Three kernels per call (balanced M-strips capped at 48 MiB decode scratch):
//   1. k_aitvl_prep_x: H256-rotate and INT8-quantize X [N, K] -> natural-order Xq [N, K], Xd/Xs [N, n_h256].
//   2. k_aitvl_decode: 1 warp per (slab, 128-K chunk), decodes Vernier weights into fragment-major
//      [slab][ch][kg][lane] uint4 (2 KB/chunk) matching mma.sync.aligned.m16n8k32.u8.s8 A-fragment layout.
//   3. k_aitvl_igemm: CTA 128 rows x 128 tokens, 8 warps (2 M x 4 N), 3-stage cp.async ring of predecoded
//      A fragments + XOR-swizzled transposed natural-order Xq, B fragments via ldmatrix.x4.
//      Exact FP32 epilogue per H256 (max q <= 77, |Xq| <= 127, 256 elems => |p| <= 2,503,424 < 2^22):
//        - AIT175V, AIT2V, AIT3V, AIT35V: accumulate unscaled sum across K, apply row scale ONCE at store.
//        - AIT25V: apply per-2048-col segment FP16 scale at every H256 boundary (2048 = 8 * H256).
//
// Zero competitor names.

#include "aitvl-igemm.cuh"
#include "ggml-defaults.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace aitvl_ig {

constexpr int BM      = 128;
constexpr int BN      = 128;
constexpr int SLABS   = BM / 16;   // 8
constexpr int MT      = 4;         // 64 rows / warp
constexpr int WN      = BN / 32;   // 4 warps along N
constexpr int THREADS = (SLABS / MT) * WN * 32; // 256
constexpr int STAGES  = 3;
constexpr int A_BYTES = SLABS * 2048; // 16,384 B
constexpr int X_BYTES = BN * 128;     // 16,384 B
constexpr int SB      = A_BYTES + X_BYTES; // 32,768 B
constexpr int SC_X    = 2 * BN * 4;        //  1,024 B (H256 Xd, Xs)
constexpr int SC_D    = SLABS * 16 * 2;    //    256 B (cached AIT25V segment FP16 scales)
constexpr int SMEM_B  = STAGES * SB + 2 * SC_X + SC_D; // 100,608 B <= 101,376 B on SM 8.6
static_assert(SMEM_B <= 101376, "AITVL IGEMM exceeds SM 8.6 dynamic SMEM");

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__constant__ static const uint32_t c_ait3_k0[4]  = { AIT3V_K0_0,  AIT3V_K0_1,  AIT3V_K0_2,  AIT3V_K0_3  };
__constant__ static const uint32_t c_ait3_k1[4]  = { AIT3V_K1_0,  AIT3V_K1_1,  AIT3V_K1_2,  AIT3V_K1_3  };
__constant__ static const uint32_t c_ait35_ka[4] = { AIT35V_KA_0, AIT35V_KA_1, AIT35V_KA_2, AIT35V_KA_3 };
__constant__ static const uint32_t c_ait35_kb[4] = { AIT35V_KB_0, AIT35V_KB_1, AIT35V_KB_2, AIT35V_KB_3 };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
}

static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ void cp_async16(void * dst, const void * src, bool ok) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async4(void * dst, const void * src, bool ok) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 4 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa) : "memory");
}

static __device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// H256-rotate and quantize X [N, K] -> Xq [N, K] natural order, Xd [N, n_h256], Xs [N, n_h256].
static __global__ void __launch_bounds__(128) k_aitvl_prep_x(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xd,
        float       * __restrict__ Xs,
        int K) {
    __shared__ __align__(16) float sx[4][288];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_h256 = K >> 8;
    const int hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int tok = blockIdx.y;
    const int64_t row = (int64_t) tok * K + (hb << 8);
    const int64_t job = (int64_t) tok * n_h256 + hb;

    float * s = sx[warp];
    const int s_st = (lane << 2) + ((lane >> 3) << 2);
    const int s_ld = (lane << 3) + ((lane >> 2) << 2);
    const float4 * xp = reinterpret_cast<const float4 *>(X + row);
    *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
    *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
    __syncwarp();
    const float4 f0 = *reinterpret_cast<const float4 *>(s + s_ld);
    const float4 f1 = *reinterpret_cast<const float4 *>(s + s_ld + 4);
    const uint32_t sw = c_sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm),
        f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm),
        f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm),
        f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm),
        f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm),
        f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm),
        f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm),
        f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm)
    };
    float t0, t1;
    t0=v[0]+v[1];t1=v[0]-v[1];v[0]=t0;v[1]=t1; t0=v[2]+v[3];t1=v[2]-v[3];v[2]=t0;v[3]=t1;
    t0=v[4]+v[5];t1=v[4]-v[5];v[4]=t0;v[5]=t1; t0=v[6]+v[7];t1=v[6]-v[7];v[6]=t0;v[7]=t1;
    t0=v[0]+v[2];t1=v[0]-v[2];v[0]=t0;v[2]=t1; t0=v[1]+v[3];t1=v[1]-v[3];v[1]=t0;v[3]=t1;
    t0=v[4]+v[6];t1=v[4]-v[6];v[4]=t0;v[6]=t1; t0=v[5]+v[7];t1=v[5]-v[7];v[5]=t0;v[7]=t1;
    t0=v[0]+v[4];t1=v[0]-v[4];v[0]=t0;v[4]=t1; t0=v[1]+v[5];t1=v[1]-v[5];v[1]=t0;v[5]=t1;
    t0=v[2]+v[6];t1=v[2]-v[6];v[2]=t0;v[6]=t1; t0=v[3]+v[7];t1=v[3]-v[7];v[3]=t0;v[7]=t1;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float d_x   = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int sum_q = 0;
    uint32_t qv[2] = { 0u, 0u };
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += qi;
        qv[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) qi) << ((k & 3) << 3);
    }
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    *reinterpret_cast<uint2 *>(Xq + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    if (lane == 0) {
        Xd[job] = d_x;
        Xs[job] = (float) sum_q * d_x;
    }
}

// Per-format 4-weight u8 decoders into m16n8k32 A-fragment order.
enum fmt_id : int { FMT_175 = 0, FMT_2 = 1, FMT_25 = 2, FMT_3 = 3, FMT_35 = 4 };

template <int FMT> static constexpr __host__ __device__ float neg_centre() {
    return FMT == FMT_175 ? -AIT175V_CENTRE :
           FMT == FMT_3   ? -AIT3V_CENTRE   : -30.0f;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t dec_ait175_q4_gmem(
        const uint32_t * cw_base, const uint32_t * fw_base, int r, uint32_t cw_nxt0, int s) {
    const int bit = s * 3, wi = bit >> 5, sh = bit & 31;
    const uint32_t lo = __ldg(cw_base + wi * 16 + r);
    const uint32_t hi = (wi + 1 < 6) ? __ldg(cw_base + (wi + 1) * 16 + r) : cw_nxt0;
    const uint32_t st = ((sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh)) & AIT175V_MASK;
    const uint32_t a  = st * AIT175V_K0;
    const uint32_t c  = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a, AIT175V_K1) & 0x0F0F0F0Fu);
    const uint32_t fb = (__ldg(fw_base + (s >> 3) * 16 + r) >> (s & 7)) & 0x01010101u;
    return c + fb * AIT175V_DELTA;
}

static __device__ __forceinline__ uint32_t dec_ait2_q4(const uint8_t * wr, uint32_t tail, int n_steps, int s) {
    const uint32_t b0 = wr[s];
    const uint32_t b1 = (s + 1 < n_steps) ? (uint32_t) wr[s + 1] : ((tail >> ((s + 1 - n_steps) * 8)) & 0xFFu);
    const uint32_t b2 = (s + 2 < n_steps) ? (uint32_t) wr[s + 2] : ((tail >> ((s + 2 - n_steps) * 8)) & 0xFFu);
    const uint32_t b3 = (s + 3 < n_steps) ? (uint32_t) wr[s + 3] : ((tail >> ((s + 3 - n_steps) * 8)) & 0xFFu);
    const uint32_t st = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t a  = st * AIT2V_K0;
    const uint32_t r  = __funnelshift_r(a, a, 16);
    const uint32_t b  = r * AIT2V_K1;
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
}

template <int R>
static __device__ __forceinline__ uint32_t dec_ait25_q4(const uint32_t * wb, int r, int st_idx) {
    constexpr int WORDS = (R == 512) ? 40 : 20;
    constexpr int NBITS = (R == 512) ? 1280 : 640;
    auto dec_one = [&](int step) -> uint32_t {
        const int start = (step * 5 - (AIT25V_L_BITS - 5) + NBITS) % NBITS;
        const int wi = start >> 5, sh = start & 31;
        const uint32_t lo = __ldg(wb + wi * 16 + r);
        const uint32_t hi = __ldg(wb + ((wi + 1 == WORDS) ? 0 : (wi + 1)) * 16 + r);
        const uint32_t st = ((sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh)) & AIT25V_MASK;
        const uint32_t p  = st * AIT25V_K_MULT;
        return p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
    };
    const uint32_t s0 = dec_one(st_idx);
    const uint32_t s1 = dec_one(st_idx + 1);
    return prmt(s0, s1, 0x6420u) + prmt(s0, s1, 0x7531u);
}

template <int R>
static __device__ __forceinline__ uint32_t dec_ait3_q4(const uint8_t * sb, const uint32_t * fw, int s) {
    constexpr int MASK_S = (R / 4) - 1;
    const uint32_t st = ((uint32_t) sb[(s - 3) & MASK_S] << 24)
                      | ((uint32_t) sb[(s - 2) & MASK_S] << 16)
                      | ((uint32_t) sb[(s - 1) & MASK_S] << 8)
                      |  (uint32_t) sb[s];
    const int ph = s & 3;
    const uint32_t a = st * c_ait3_k0[ph];
    const uint32_t b = st * c_ait3_k1[ph];
    const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
    const uint32_t fb = (fw[s >> 3] >> (s & 7)) & 0x01010101u;
    return c + fb * (uint32_t) AIT3V_DELTA;
}

template <int R>
static __device__ __forceinline__ uint32_t dec_ait35_q4(const uint32_t * rw, int p0) {
    constexpr int WORDS   = (R == 512) ? 56 : 28;
    constexpr int N_PAIRS = R / 2;
    auto dec_pair = [&](int p) -> uint32_t {
        const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = __ldg(rw + wi);
        const uint32_t hi = __ldg(rw + ((wi + 1 == WORDS) ? 0 : (wi + 1)));
        const uint32_t s  = ((sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh)) & AIT35V_MASK;
        const int ph = ((N_PAIRS - 1) - p) & 3;
        const uint32_t a = s * c_ait35_ka[ph];
        const uint32_t b = s * c_ait35_kb[ph];
        const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
        return (q >> 16) & 0xFFFFu;
    };
    return dec_pair(p0) | (dec_pair(p0 + 1) << 16);
}
#endif

// One warp per (slab, 128-K chunk), 8 warps per CTA. Writes fragment-major [slab][ch][kg][lane] uint4.
template <int FMT, int R>
static __global__ void __launch_bounds__(256) k_aitvl_decode(
        const uint8_t * __restrict__ W,
        uint4         * __restrict__ D,
        int nslab, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nk   = K >> 7;
    const int64_t chunk = (int64_t) blockIdx.x * 8 + warp;
    if (chunk >= (int64_t) nslab * nk) return;
    const int slab = (int) (chunk / nk);
    const int kc   = (int) (chunk - (int64_t) slab * nk);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int r0   = g;
    const int r1   = g + 8;
    uint4 * out = D + chunk * 128;

    if constexpr (FMT == FMT_175) {
        const int n_blk = K >> 8;
        const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
        const size_t slab_b = pay_b + 96u;
        const uint8_t * sp = W + (size_t) slab * slab_b;
        const int blk = kc >> 1;
        const int ls_base = (kc & 1) * 32;
        const uint8_t * bp = sp + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw_base = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t * fw_base = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);
        const uint32_t * tails   = reinterpret_cast<const uint32_t *>(sp + pay_b);
        const uint32_t nxt0 = (blk + 1 < n_blk) ? __ldg(reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES) + r0) : __ldg(tails + r0);
        const uint32_t nxt1 = (blk + 1 < n_blk) ? __ldg(reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES) + r1) : __ldg(tails + r1);
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int s_lo = ls_base + kg * 8 + t;
            const int s_hi = s_lo + 4;
            out[kg * 32 + lane] = make_uint4(
                dec_ait175_q4_gmem(cw_base, fw_base, r0, nxt0, s_lo),
                dec_ait175_q4_gmem(cw_base, fw_base, r1, nxt1, s_lo),
                dec_ait175_q4_gmem(cw_base, fw_base, r0, nxt0, s_hi),
                dec_ait175_q4_gmem(cw_base, fw_base, r1, nxt1, s_hi));
        }
    } else if constexpr (FMT == FMT_2) {
        const int n_steps = K >> 2;
        const size_t pay_b  = (size_t) 16 * n_steps;
        const size_t slab_b = pay_b + 96u;
        const uint8_t * sp  = W + (size_t) slab * slab_b;
        const uint8_t * wr0 = sp + (size_t) r0 * n_steps;
        const uint8_t * wr1 = sp + (size_t) r1 * n_steps;
        const uint32_t * tails = reinterpret_cast<const uint32_t *>(sp + pay_b);
        const uint32_t tl0 = __ldg(tails + r0);
        const uint32_t tl1 = __ldg(tails + r1);
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int s_lo = kc * 32 + kg * 8 + t;
            const int s_hi = s_lo + 4;
            out[kg * 32 + lane] = make_uint4(
                dec_ait2_q4(wr0, tl0, n_steps, s_lo),
                dec_ait2_q4(wr1, tl1, n_steps, s_lo),
                dec_ait2_q4(wr0, tl0, n_steps, s_hi),
                dec_ait2_q4(wr1, tl1, n_steps, s_hi));
        }
    } else if constexpr (FMT == FMT_25) {
        constexpr int WORDS = (R == 512) ? 40 : 20;
        const int n_blk = K / R;
        const int n_seg = (K + AIT25V_K_SEG - 1) / AIT25V_K_SEG;
        const size_t pay_b  = (size_t) n_blk * WORDS * 64u;
        const size_t slab_b = pay_b + (size_t) 32u * n_seg;
        const int blk = (kc * 128) / R;
        const int st_base = ((kc * 128) % R) >> 1;
        const uint32_t * wb = reinterpret_cast<const uint32_t *>(W + (size_t) slab * slab_b) + (size_t) blk * WORDS * 16u;
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int p_lo = st_base + kg * 16 + 2 * t;
            const int p_hi = p_lo + 8;
            out[kg * 32 + lane] = make_uint4(
                dec_ait25_q4<R>(wb, r0, p_lo),
                dec_ait25_q4<R>(wb, r1, p_lo),
                dec_ait25_q4<R>(wb, r0, p_hi),
                dec_ait25_q4<R>(wb, r1, p_hi));
        }
    } else if constexpr (FMT == FMT_3) {
        constexpr int CW_WORDS = R / 16;
        constexpr int FW_WORDS = R / 32;
        constexpr int CW_BYTES = 16 * CW_WORDS * 4;
        constexpr int BLK_B    = (R / 256) * 1536;
        const int n_blk = K / R;
        const size_t pay_b  = (size_t) n_blk * BLK_B;
        const size_t slab_b = pay_b + 32u;
        const int blk = (kc * 128) / R;
        const int s_base = ((kc * 128) % R) >> 2;
        const uint8_t  * bp  = W + (size_t) slab * slab_b + (size_t) blk * BLK_B;
        const uint8_t  * sb0 = bp + (size_t) r0 * CW_WORDS * 4u;
        const uint8_t  * sb1 = bp + (size_t) r1 * CW_WORDS * 4u;
        const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(bp + CW_BYTES) + (size_t) r0 * FW_WORDS;
        const uint32_t * fw1 = reinterpret_cast<const uint32_t *>(bp + CW_BYTES) + (size_t) r1 * FW_WORDS;
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int s_lo = s_base + kg * 8 + t;
            const int s_hi = s_lo + 4;
            out[kg * 32 + lane] = make_uint4(
                dec_ait3_q4<R>(sb0, fw0, s_lo),
                dec_ait3_q4<R>(sb1, fw1, s_lo),
                dec_ait3_q4<R>(sb0, fw0, s_hi),
                dec_ait3_q4<R>(sb1, fw1, s_hi));
        }
    } else if constexpr (FMT == FMT_35) {
        constexpr int ROW_WORDS = (R == 512) ? 56 : 28;
        constexpr int ROW_BYTES = ROW_WORDS * 4;
        constexpr int BLK_B     = 16 * ROW_BYTES;
        const int n_blk = K / R;
        const size_t pay_b  = (size_t) n_blk * BLK_B;
        const size_t slab_b = pay_b + 64u;
        const int blk = (kc * 128) / R;
        const int p_base = ((kc * 128) % R) >> 1;
        const uint8_t  * bp  = W + (size_t) slab * slab_b + (size_t) blk * BLK_B;
        const uint32_t * rw0 = reinterpret_cast<const uint32_t *>(bp + (size_t) r0 * ROW_BYTES);
        const uint32_t * rw1 = reinterpret_cast<const uint32_t *>(bp + (size_t) r1 * ROW_BYTES);
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int p_lo = p_base + kg * 16 + 2 * t;
            const int p_hi = p_lo + 8;
            out[kg * 32 + lane] = make_uint4(
                dec_ait35_q4<R>(rw0, p_lo),
                dec_ait35_q4<R>(rw1, p_lo),
                dec_ait35_q4<R>(rw0, p_hi),
                dec_ait35_q4<R>(rw1, p_hi));
        }
    }
#else
    (void) W; (void) D; (void) nslab; (void) K;
#endif
}

template <int FMT>
static __device__ __forceinline__ float load_row_scale(const uint8_t * W, int slab, int r_in, int K, int seg) {
    if constexpr (FMT == FMT_175) {
        const size_t pay_b = (size_t) (K >> 8) * AIT175V_BLOCK_BYTES;
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 96u) + pay_b + 64u);
        return __half2float(__ldg(d + r_in));
    } else if constexpr (FMT == FMT_2) {
        const size_t pay_b = (size_t) 16 * (K >> 2);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 96u) + pay_b + 64u);
        return __half2float(__ldg(d + r_in));
    } else if constexpr (FMT == FMT_25) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const int n_blk = K / R;
        const int n_seg = (K + AIT25V_K_SEG - 1) / AIT25V_K_SEG;
        const size_t pay_b = (size_t) n_blk * (size_t) ((R / 256) * 1280u);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + (size_t) 32u * n_seg) + pay_b);
        return __half2float(__ldg(d + r_in * n_seg + seg));
    } else if constexpr (FMT == FMT_3) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1536u);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 32u) + pay_b);
        return __half2float(__ldg(d + r_in));
    } else {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1792u);
        const float * d = reinterpret_cast<const float *>(W + (size_t) slab * (pay_b + 64u) + pay_b);
        return __ldg(d + r_in);
    }
}

template <int FMT>
static __global__ void __launch_bounds__(THREADS, 1) k_aitvl_igemm(
        const uint8_t * __restrict__ W,
        const uint4   * __restrict__ D,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr float NEG_C = neg_centre<FMT>();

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
    const int xds_c = tid & (BN - 1);
    const bool xds_ok = (n0 + xds_c) < N;

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES) * SB;
#pragma unroll
        for (int r = 0; r < AR; ++r) cp_async16(st + a_dst + r * THREADS * 16, a_src[r] + kc * 128, a_ok[r]);
#pragma unroll
        for (int r = 0; r < XR; ++r) cp_async16(st + x_dst + r * THREADS * 16, x_src[r] + kc * 128, x_ok[r]);
        if ((kc & 1) == 0) {
            const int h = kc >> 1;
            uint8_t * sc = smem + STAGES * SB + (h & 1) * SC_X;
            if (tid < BN) {
                cp_async4(sc + xds_c * 4, xds_ok ? Xd + (int64_t) (n0 + xds_c) * n_h256 + h : Xd, xds_ok);
            } else {
                cp_async4(sc + BN * 4 + xds_c * 4, xds_ok ? Xs + (int64_t) (n0 + xds_c) * n_h256 + h : Xs, xds_ok);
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
            for (int i = 0; i < 4; ++i) { p[mt][nt][i] = 0; acc[mt][nt][i] = 0.0f; }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) load_stage(s);
        cp_async_commit();
    }

    const int lm_row = lane & 7;
    const int lm_mat = lane >> 3;

    int cached_seg = -1;
    half * s_wsc = reinterpret_cast<half *>(smem + STAGES * SB + 2 * SC_X);

    // K % 256 == 0 => nk % 2 == 0, every H256 half spans (kc even, kc odd).
    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        if constexpr (FMT == FMT_25) {
            const int seg_now = kc >> 4;
            if (seg_now != cached_seg) {
                cached_seg = seg_now;
                const int n_seg = (K + AIT25V_K_SEG - 1) / AIT25V_K_SEG;
                const int n_blk = K / ((K % 512 == 0) ? 512 : 256);
                const int ring_k = (K % 512 == 0) ? 512 : 256;
                const size_t pay_b = (size_t) n_blk * (size_t) ((ring_k / 256) * 1280u);
                const size_t slab_b = pay_b + (size_t) 32u * n_seg;
                if (tid < SLABS * 16) {
                    const int sl = tid >> 4, ri = tid & 15;
                    const int slab = slab0 + sl;
                    half h = __float2half(0.0f);
                    if (slab < nslab) {
                        h = __ldg(reinterpret_cast<const half *>(W + (size_t) slab * slab_b + pay_b) + ri * n_seg + seg_now);
                    }
                    s_wsc[tid] = h;
                }
                __syncthreads();
            }
        }

        const uint8_t * st = smem + (kc % STAGES) * SB;
        const uint4   * sa = (const uint4 *) st + wm * MT * 128;
        const uint8_t * sx = st + A_BYTES;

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
                if (kc + STAGES - 1 < nk) load_stage(kc + STAGES - 1);
                cp_async_commit();
            }
        }

        if (kc & 1) {
            const uint8_t * sc  = smem + STAGES * SB + ((kc >> 1) & 1) * SC_X;
            const float   * sxd = (const float *) sc;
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
                    if constexpr (FMT == FMT_25) {
                        const int sl = wm * MT + mt;
                        const float wsc0 = __half2float(s_wsc[sl * 16 + g]);
                        const float wsc1 = __half2float(s_wsc[sl * 16 + g + 8]);
                        acc[mt][nt][0] = fmaf(wsc0, fmaf((float) p[mt][nt][0], xd0, xs0), acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(wsc0, fmaf((float) p[mt][nt][1], xd1, xs1), acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(wsc1, fmaf((float) p[mt][nt][2], xd0, xs0), acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(wsc1, fmaf((float) p[mt][nt][3], xd1, xs1), acc[mt][nt][3]);
                    } else {
                        acc[mt][nt][0] += fmaf((float) p[mt][nt][0], xd0, xs0);
                        acc[mt][nt][1] += fmaf((float) p[mt][nt][1], xd1, xs1);
                        acc[mt][nt][2] += fmaf((float) p[mt][nt][2], xd0, xs0);
                        acc[mt][nt][3] += fmaf((float) p[mt][nt][3], xd1, xs1);
                    }
                    p[mt][nt][0] = p[mt][nt][1] = p[mt][nt][2] = p[mt][nt][3] = 0;
                }
            }
        }
    }
    cp_async_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int slab = slab0 + wm * MT + mt;
        if (slab >= nslab) continue;
        const int r = slab * 16 + g;
        float wsc0 = 1.0f, wsc1 = 1.0f;
        if constexpr (FMT != FMT_25) {
            wsc0 = load_row_scale<FMT>(W, slab, g,     K, 0);
            wsc1 = load_row_scale<FMT>(W, slab, g + 8, K, 0);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = n0 + wn * 32 + nt * 8 + 2 * t;
            if (c < N) {
                Y[(int64_t) c * ldy + r]     = acc[mt][nt][0] * wsc0;
                Y[(int64_t) c * ldy + r + 8] = acc[mt][nt][2] * wsc1;
            }
            if (c + 1 < N) {
                Y[(int64_t) (c + 1) * ldy + r]     = acc[mt][nt][1] * wsc0;
                Y[(int64_t) (c + 1) * ldy + r + 8] = acc[mt][nt][3] * wsc1;
            }
        }
    }
#else
    (void) W; (void) D; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

static size_t prep_bytes(int64_t N, int64_t K) {
    const int64_t n_h256 = K >> 8;
    const size_t xq_b = ((size_t) N * (size_t) K + 255u) & ~255u;
    const size_t xd_b = ((size_t) N * (size_t) n_h256 * sizeof(float) + 255u) & ~255u;
    return xq_b + 2u * xd_b;
}

static int strip_rows(int M, int K, size_t cap) {
    const size_t uK = (size_t) K;
    const int tiles = (M + 127) / 128;
    const int max_tiles = (int) std::max<size_t>(1, cap / (128 * uK));
    const int n_strips = (tiles + max_tiles - 1) / max_tiles;
    const int strip_tiles = (tiles + n_strips - 1) / n_strips;
    return std::min(M, strip_tiles * 128);
}

template <int FMT, int R>
static void launch_strip(
        int dev, const uint8_t * W, uint4 * D, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int M_cur, int N, int K, cudaStream_t stream) {
    static std::atomic<uint64_t> attr_mask{ 0 };
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit == 0ull || (attr_mask.load(std::memory_order_acquire) & bit) == 0ull) {
        (void) cudaFuncSetAttribute(k_aitvl_igemm<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B);
        (void) cudaFuncSetAttribute(k_aitvl_igemm<FMT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (bit != 0ull) attr_mask.fetch_or(bit, std::memory_order_release);
    }
    const int64_t chunks = (int64_t) (M_cur >> 4) * (K >> 7);
    k_aitvl_decode<FMT, R><<<(unsigned) ((chunks + 7) / 8), 256, 0, stream>>>(W, D, M_cur >> 4, K);
    const dim3 grid((N + BN - 1) / BN, ((M_cur >> 4) + SLABS - 1) / SLABS);
    k_aitvl_igemm<FMT><<<grid, THREADS, SMEM_B, stream>>>(W, D, Xq, Xd, Xs, Y, ldy, M_cur, N, K);
}

static size_t slab_bytes_for(enum ggml_type w_type, int64_t K) {
    return ggml_aitvl_slab_nbytes(w_type, K);
}

} // namespace aitvl_ig

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_aitvl_igemm_enabled() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_IGEMM");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0 ? 1 : 0;
        return ggml_defaults_legacy() ? 0 : 1;
    }();
    return v != 0;
}

int ggml_cuda_aitvl_igemm_min_n() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_IGEMM_MIN_N");
        if (e != nullptr && e[0] != '\0') {
            return (int) std::max<long long>(1LL, std::min<long long>(65536LL, std::strtoll(e, nullptr, 10)));
        }
        return 97; // Measured RTX 3090 crossover: N=64 stays on lean decode/verify, N>=97 uses IGEMM (1.2x-13.5x faster).
    }();
    return v;
}

size_t ggml_cuda_aitvl_igemm_scratch_bytes(int64_t M, int64_t N, int64_t K) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const size_t pb = aitvl_ig::prep_bytes(N, K);
    static const size_t cap = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_IGEMM_STRIP_MB");
        const long long mb = (e && e[0]) ? std::strtoll(e, nullptr, 10) : 48LL;
        return (size_t) std::max<long long>(8LL, std::min<long long>(16384LL, mb)) << 20;
    }();
    const size_t full = (size_t) ((M + 127) & ~127) * (size_t) K;
    const size_t min_one = (size_t) 128 * (size_t) K;
    return pb + std::min(full, std::max(min_one, cap));
#else
    (void) M; (void) N; (void) K;
    return 0;
#endif
}

bool ggml_cuda_aitvl_igemm_mul_mat_f32(
        enum ggml_type w_type,
        const uint8_t * W,
        const float   * X,
        float         * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        bool respect_env,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (respect_env && (!ggml_cuda_aitvl_igemm_enabled() || N < ggml_cuda_aitvl_igemm_min_n())) {
        return false;
    }
    if (!ggml_is_aitvl(w_type) || !W || !X || !Y || !scratch) return false;
    if (M <= 0 || N <= 0 || K <= 0 || (M % 16) != 0 || (K % 256) != 0 || ldy < M ||
            M > INT_MAX || N > INT_MAX || K > INT_MAX) return false;
    if (((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(scratch)) & 15u) != 0u) return false;

    const size_t pb = aitvl_ig::prep_bytes(N, K);
    const size_t min_dec = (size_t) 128 * (size_t) K;
    if (scratch_bytes < pb + min_dec) return false;

    uint8_t * base = static_cast<uint8_t *>(scratch);
    const size_t xq_b = ((size_t) N * (size_t) K + 255u) & ~255u;
    const size_t xd_b = ((size_t) N * (size_t) (K >> 8) * sizeof(float) + 255u) & ~255u;
    int8_t * Xq = reinterpret_cast<int8_t *>(base);
    float  * Xd = reinterpret_cast<float  *>(base + xq_b);
    float  * Xs = reinterpret_cast<float  *>(base + xq_b + xd_b);
    uint4  * D  = reinterpret_cast<uint4  *>(base + pb);
    const size_t dec_cap = scratch_bytes - pb;

    const int n_h256 = (int) (K >> 8);
    const dim3 pgrid((unsigned) ((n_h256 + 3) / 4), (unsigned) N);
    aitvl_ig::k_aitvl_prep_x<<<pgrid, 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);

    int dev = 0;
    (void) cudaGetDevice(&dev);
    const int m_strip = aitvl_ig::strip_rows((int) M, (int) K, dec_cap);
    const size_t sbytes = aitvl_ig::slab_bytes_for(w_type, K);
    const bool r512 = (K % 512) == 0;

    for (int m0 = 0; m0 < (int) M; m0 += m_strip) {
        const int m_cur = std::min(m_strip, (int) M - m0);
        const uint8_t * Ws = W + (int64_t) (m0 >> 4) * (int64_t) sbytes;
        switch (w_type) {
            case GGML_TYPE_AIT175V: aitvl_ig::launch_strip<aitvl_ig::FMT_175, 256>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream); break;
            case GGML_TYPE_AIT2V:   aitvl_ig::launch_strip<aitvl_ig::FMT_2,   256>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream); break;
            case GGML_TYPE_AIT25V:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_25, 512>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_25, 256>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT3V:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_3, 512>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_3, 256>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT35V:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_35, 512>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_35, 256>(dev, Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            default: return false;
        }
    }
    return true;
#else
    (void) w_type; (void) W; (void) X; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
    (void) scratch; (void) scratch_bytes; (void) respect_env; (void) stream;
    return false;
#endif
}
