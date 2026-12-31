// On-the-fly 128x128 8-warp cp.async IGEMM prefill for all 5 Vernier low-bit formats:
//   AIT175V (138), AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137) on Ampere SM 8.0 / 8.6.
//
// Default auto path (GGML_CUDA_AITVL_IGEMM_ONTHEFLY unset):
//   - N <= 256, or N <= 512 with K >= 16384: 2-kernel on-the-fly path, zero 48 MiB DRAM decode strip (1.11x-3.20x faster; +4.4% to +16.0% at N=512).
//   - Otherwise:                              3-kernel pre-decode strip path (avoids redundant tile decode where strip wins).
//   - Override: GGML_CUDA_AITVL_IGEMM_ONTHEFLY=1 forces OTF for all N; =0 forces strip for all N (LLAMA_DEFAULTS=legacy also forces 0).
//   1. k_aitvl_prep_x: H256-rotate and INT8-quantize X [N, K] -> natural-order Xq [N, K], Xd/Xs [N, n_h256].
//      Uses ld.global.cs streaming loads when N * K * sizeof(float) >= 12 MiB so large X does not thrash L2.
//   2. k_aitvl_igemm_otf: CTA 128 rows x 128 tokens, 8 warps (2 M x 4 N).
//      3-stage cp.async ring of XOR-swizzled Xq + 2-stage compressed-weight SMEM ring with Ampere
//      L2::evict_normal cache hint (avoids -7% evict_first penalty from cross-chunk line sharing on
//      AIT175V/AIT2V measured on RTX 3090) + 2-stage decoded A-fragment SMEM ring with decode interleaved
//      per mt step against the 64 Tensor Core MMAs.
//      All 5 formats fit <= 100,608 B dynamic SMEM (<= 101,376 B on SM 8.6) with 0 register spills.
//
// Legacy fallback (GGML_CUDA_AITVL_IGEMM_ONTHEFLY=0): 3-kernel predecoded-fragment path with 48 MiB DRAM strip.
//
// Exact FP32 epilogue per H256 (max q <= 77, |Xq| <= 127, 256 elems => |p| <= 2,503,424 < 2^22):
//   - AIT175V, AIT2V, AIT3V, AIT35V: accumulate unscaled sum across K, apply row scale ONCE at store.
//   - AIT25V: apply per-2048-col segment FP16 scale at every H256 boundary (2048 = 8 * H256).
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

static __device__ __forceinline__ uint64_t l2_pol_evict_normal() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void cp_async16(void * dst, const void * src, bool ok) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

// 16-byte async global->shared bypassing L1 (.cg == L1::no_allocate) with Ampere L2 eviction policy hint.
static __device__ __forceinline__ void cp_async16_pol(void * dst, const void * src, bool ok, uint64_t pol) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 16 : 0), "l"(pol) : "memory");
#endif
}

// 4B/8B async global->shared (.ca) with L2 cache hint. Note: .ca remains eligible for L1 caching on SM 8.x;
// the L2::cache_hint policy governs L2 eviction priority only.
static __device__ __forceinline__ void cp_async8_pol(void * dst, const void * src, bool ok, uint64_t pol) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 8 : 0) : "memory");
#else
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 8 : 0), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async4_pol(void * dst, const void * src, bool ok, uint64_t pol) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 4 : 0) : "memory");
#else
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 4 : 0), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async4(void * dst, const void * src, bool ok) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 4 : 0) : "memory");
}

static __device__ __forceinline__ float4 ld_global_cs_f4(const float4 * p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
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
// When EVICT_X is true (X >= 12 MiB), stream X with ld.global.cs so input reads do not thrash L2.
template <bool EVICT_X>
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EVICT_X) {
        *reinterpret_cast<float4 *>(s + s_st) = ld_global_cs_f4(xp + lane);
        *reinterpret_cast<float4 *>(s + 144 + s_st) = ld_global_cs_f4(xp + 32 + lane);
    } else {
        *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
        *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
    }
#else
    *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
    *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
#endif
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
enum fmt_id : int { FMT_175 = 0, FMT_2 = 1, FMT_25 = 2, FMT_3 = 3, FMT_35 = 4, FMT_3V2 = 5, FMT_35V2 = 6, FMT_25V2 = 7 };

template <int FMT> static constexpr __host__ __device__ float neg_centre() {
    return FMT == FMT_175  ? -AIT175V_CENTRE :
           FMT == FMT_3    ? -AIT3V_CENTRE   :
           FMT == FMT_3V2  ? -AIT3V2_CENTRE  :
           FMT == FMT_35V2 ? -AIT35V2_CENTRE : -30.0f;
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

static __device__ __forceinline__ uint32_t ih4_alt_25v2_q4(uint32_t st0, uint32_t st1) {
    const uint32_t p0 = (st0 & AIT25V2_MASK) * AIT25V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = (st1 & AIT25V2_MASK) * AIT25V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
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

static __device__ __forceinline__ uint32_t ih4_alt_3v2_q4(uint32_t st0, uint32_t st1) {
    const uint32_t p0 = (st0 & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = (st1 & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}

static __device__ __forceinline__ uint32_t ih4_alt_35v2_q4(uint32_t st0, uint32_t st1) {
    const uint32_t p0 = (st0 & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = (st1 & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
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
    } else if constexpr (FMT == FMT_3V2) {
        constexpr int RW = (R == 512) ? 48 : 24;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 32u;
        const int blk = (kc * 128) / R;
        const int p_base = ((kc * 128) % R) >> 1;
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(W + (size_t) slab * slab_b + (size_t) blk * BLKB);
        auto dec = [&](int row, int p0) -> uint32_t {
            const int bit = p0 * 6, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = __ldg(bw + wi * 16 + row);
            const uint32_t hi = __ldg(bw + ((wi + 1 == RW) ? 0 : (wi + 1)) * 16 + row);
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_3v2_q4(u, u >> 6);
        };
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int p_lo = p_base + kg * 16 + 2 * t;
            const int p_hi = p_lo + 8;
            out[kg * 32 + lane] = make_uint4(dec(r0, p_lo), dec(r1, p_lo), dec(r0, p_hi), dec(r1, p_hi));
        }
    } else if constexpr (FMT == FMT_35V2) {
        constexpr int RW = (R == 512) ? 56 : 28;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 64u;
        const int blk = (kc * 128) / R;
        const int p_base = ((kc * 128) % R) >> 1;
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(W + (size_t) slab * slab_b + (size_t) blk * BLKB);
        auto dec = [&](int row, int p0) -> uint32_t {
            const int bit = p0 * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = __ldg(bw + wi * 16 + row);
            const uint32_t hi = __ldg(bw + ((wi + 1 == RW) ? 0 : (wi + 1)) * 16 + row);
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_35v2_q4(u, u >> 7);
        };
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int p_lo = p_base + kg * 16 + 2 * t;
            const int p_hi = p_lo + 8;
            out[kg * 32 + lane] = make_uint4(dec(r0, p_lo), dec(r1, p_lo), dec(r0, p_hi), dec(r1, p_hi));
        }
    } else if constexpr (FMT == FMT_25V2) {
        constexpr int RW = (R == 512) ? 40 : 20;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 64u;
        const int blk = (kc * 128) / R;
        const int p_base = ((kc * 128) % R) >> 1;
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(W + (size_t) slab * slab_b + (size_t) blk * BLKB);
        auto dec = [&](int row, int p0) -> uint32_t {
            const int bit = p0 * 5, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = __ldg(bw + wi * 16 + row);
            const uint32_t hi = __ldg(bw + ((wi + 1 == RW) ? 0 : (wi + 1)) * 16 + row);
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_25v2_q4(u, u >> 5);
        };
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const int p_lo = p_base + kg * 16 + 2 * t;
            const int p_hi = p_lo + 8;
            out[kg * 32 + lane] = make_uint4(dec(r0, p_lo), dec(r1, p_lo), dec(r0, p_hi), dec(r1, p_hi));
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
        const int n_seg = (int) (((int64_t) K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
        const size_t pay_b = (size_t) n_blk * (size_t) ((R / 256) * 1280u);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + (size_t) 32u * n_seg) + pay_b);
        return __half2float(__ldg(d + (int64_t) r_in * n_seg + seg));
    } else if constexpr (FMT == FMT_3 || FMT == FMT_3V2) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1536u);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 32u) + pay_b);
        return __half2float(__ldg(d + r_in));
    } else if constexpr (FMT == FMT_25V2) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1280u);
        const float * d = reinterpret_cast<const float *>(W + (size_t) slab * (pay_b + 64u) + pay_b);
        return __ldg(d + r_in);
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
                const int n_seg = (int) (((int64_t) K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
                const int n_blk = K / ((K % 512 == 0) ? 512 : 256);
                const int ring_k = (K % 512 == 0) ? 512 : 256;
                const size_t pay_b = (size_t) n_blk * (size_t) ((ring_k / 256) * 1280u);
                const size_t slab_b = pay_b + (size_t) 32u * n_seg;
                if (tid < SLABS * 16) {
                    const int sl = tid >> 4, ri = tid & 15;
                    const int slab = slab0 + sl;
                    half h = __float2half(0.0f);
                    if (slab < nslab) {
                        h = __ldg(reinterpret_cast<const half *>(W + (size_t) slab * slab_b + pay_b) + (int64_t) ri * n_seg + seg_now);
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

template <int FMT>
static constexpr __host__ __device__ int otf_w_slab_bytes() {
    return FMT == FMT_175 ?  512 : // cw[4][16] (256 B) + fw[4][16] (256 B)
           FMT == FMT_2   ?  576 : // pay[16][8] (512 B) + halo[16] (64 B)
           FMT == FMT_25  ?  704 : // sw[11][16] (704 B)
           FMT == FMT_25V2 ? 704 : // sw[11][16] (704 B)
           FMT == FMT_3   ?  832 : // cw_main[16][8] (512 B) + cw_halo[16] (64 B) + fw[16][4] (256 B)
                            1024;  // rw[16][16] (1024 B: 14 words + 1 wrap halo + 1 pad for 8B alignment)
}

template <int FMT>
static constexpr __host__ __device__ int otf_smem_bytes() {
    constexpr int W_SLAB = otf_w_slab_bytes<FMT>();
    constexpr int W_RING = 2 * SLABS * W_SLAB;
    return STAGES * X_BYTES + 2 * A_BYTES + W_RING + 2 * SC_X + SC_D;
}

static_assert(otf_smem_bytes<FMT_175>() <= 101376, "AIT175V OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_2>()   <= 101376, "AIT2V   OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_25>()  <= 101376, "AIT25V  OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_3>()   <= 101376, "AIT3V   OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_35>()   <= 101376, "AIT35V  OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_3V2>()  <= 101376, "AIT3V2  OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_35V2>() <= 101376, "AIT35V2 OTF SMEM exceeds SM 8.6");
static_assert(otf_smem_bytes<FMT_25V2>() <= 101376, "AIT25V2 OTF SMEM exceeds SM 8.6");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Cooperatively loads one 16-row slab x 128-K chunk of compressed weights into SMEM (1 warp per slab).
// All 16B loads use cp.async.cg.L2::cache_hint (hardware L1 bypass + L2 eviction policy).
// Smaller 4B/8B halo/ring loads use cp.async.ca.L2::cache_hint (L1-eligible on SM 8.x, L2 policy applied).
template <int FMT, int R>
static __device__ __forceinline__ void otf_load_w_slab(
        uint8_t       * w_smem,
        const uint8_t * W,
        int slab, bool ok, int kc, int nk, int K, int lane, uint64_t l2_pol) {
    if constexpr (FMT == FMT_175) {
        const int n_blk  = K >> 8;
        const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
        const size_t slab_b = pay_b + 96u;
        const int blk  = kc >> 1;
        const int half = kc & 1;
        const uint8_t * sp = ok ? (W + (size_t) slab * slab_b) : W;
        const uint8_t * bp = ok ? (sp + (size_t) blk * AIT175V_BLOCK_BYTES) : W;
        if (lane < 16) {
            const uint8_t * src = W;
            if (ok) {
                if (half == 0) {
                    src = bp + lane * 16;
                } else if (lane < 12) {
                    src = bp + 192u + lane * 16;
                } else {
                    const uint8_t * nxt = (blk + 1 < n_blk) ? (bp + AIT175V_BLOCK_BYTES) : (sp + pay_b);
                    src = nxt + (lane - 12) * 16;
                }
            }
            cp_async16_pol(w_smem + lane * 16, src, ok, l2_pol);
        } else {
            const int idx = lane - 16;
            const uint8_t * src = ok ? (bp + AIT175V_COARSE_BYTES + (size_t) half * 256u + idx * 16) : W;
            cp_async16_pol(w_smem + 256 + idx * 16, src, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_2) {
        const int n_steps = K >> 2;
        const size_t pay_b  = (size_t) 16 * n_steps;
        const size_t slab_b = pay_b + 96u;
        const uint8_t * sp = ok ? (W + (size_t) slab * slab_b) : W;
        const int r   = lane >> 1;
        const int c16 = lane & 1;
        const uint8_t * psrc = ok ? (sp + (size_t) r * n_steps + (size_t) kc * 32u + c16 * 16) : W;
        cp_async16_pol(w_smem + lane * 16, psrc, ok, l2_pol);
        if (lane < 16) {
            const uint8_t * hsrc = ok
                ? ((kc + 1 < nk) ? (sp + (size_t) lane * n_steps + (size_t) kc * 32u + 32u)
                                 : (sp + pay_b + (size_t) lane * 4u))
                : W;
            cp_async4_pol(w_smem + 512 + lane * 4, hsrc, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_25) {
        constexpr int WORDS = (R == 512) ? 40 : 20;
        const int n_blk = K / R;
        const int n_seg = (int) (((int64_t) K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
        const size_t pay_b  = (size_t) n_blk * WORDS * 64u;
        const size_t slab_b = pay_b + (size_t) 32u * n_seg;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = (sub_kc == 0) ? (WORDS - 1) : (sub_kc * 10 - 1);
        const uint8_t * wb = ok ? (W + (size_t) slab * slab_b + (size_t) blk * WORDS * 64u) : W;
        {
            const int j = lane >> 2;
            const int q = lane & 3;
            const int wi = (wi_base + j >= WORDS) ? (wi_base + j - WORDS) : (wi_base + j);
            cp_async16_pol(w_smem + lane * 16, ok ? (wb + (size_t) wi * 64u + q * 16) : W, ok, l2_pol);
        }
        if (lane < 12) {
            const int j = 8 + (lane >> 2);
            const int q = lane & 3;
            const int wi = (wi_base + j >= WORDS) ? (wi_base + j - WORDS) : (wi_base + j);
            cp_async16_pol(w_smem + (32 + lane) * 16, ok ? (wb + (size_t) wi * 64u + q * 16) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_3) {
        constexpr int CW_WORDS = R / 16;
        constexpr int FW_WORDS = R / 32;
        constexpr int CW_ROW_B = CW_WORDS * 4;
        constexpr int CW_BYTES = 16 * CW_ROW_B;
        constexpr int BLK_B    = (R / 256) * 1536;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLK_B;
        const size_t slab_b = pay_b + 32u;
        const int blk    = (kc * 128) / R;
        const int s_base = ((kc * 128) % R) >> 2;
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLK_B) : W;
        const int r   = lane >> 1;
        const int c16 = lane & 1;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) r * CW_ROW_B + s_base + c16 * 16) : W, ok, l2_pol);
        if (lane < 16) {
            const int halo_byte = (s_base - 4) & (CW_ROW_B - 1);
            cp_async4_pol(w_smem + 512 + lane * 4, ok ? (bp + (size_t) lane * CW_ROW_B + halo_byte) : W, ok, l2_pol);
        } else {
            const int idx = lane - 16;
            cp_async16_pol(w_smem + 576 + idx * 16,
                           ok ? (bp + CW_BYTES + (size_t) idx * (FW_WORDS * 4) + (s_base >> 3) * 4) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_25V2) {
        constexpr int RW = (R == 512) ? 40 : 20;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 64u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 10;
        const int halo_wi = (wi_base + 10 == RW) ? 0 : (wi_base + 10);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLKB) : W;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) wi_base * 64u + lane * 16) : W, ok, l2_pol);
        if (lane < 8) {
            cp_async16_pol(w_smem + 512 + lane * 16, ok ? (bp + (size_t) (wi_base + 8) * 64u + lane * 16) : W, ok, l2_pol);
        } else if (lane < 12) {
            cp_async16_pol(w_smem + 640 + (lane - 8) * 16, ok ? (bp + (size_t) halo_wi * 64u + (lane - 8) * 16) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_35) {
        constexpr int ROW_WORDS = (R == 512) ? 56 : 28;
        constexpr int ROW_BYTES = ROW_WORDS * 4;
        constexpr int BLK_B     = 16 * ROW_BYTES;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLK_B;
        const size_t slab_b = pay_b + 64u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 14;
        const int halo_wi = (wi_base + 14 == ROW_WORDS) ? 0 : (wi_base + 14);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLK_B) : W;
        const int r  = lane & 15;
        const int hi = lane >> 4;
        const int sw = r & 7; // 8B-aligned bijection eliminating 4-way bank conflicts on rw[16][16]
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int w2 = hi + 2 * s;
            cp_async8_pol(w_smem + r * 64 + (w2 ^ sw) * 8,
                          ok ? (bp + (size_t) r * ROW_BYTES + (size_t) (wi_base + 2 * w2) * 4u) : W, ok, l2_pol);
        }
        if (hi == 0) {
            cp_async8_pol(w_smem + r * 64 + (6 ^ sw) * 8,
                          ok ? (bp + (size_t) r * ROW_BYTES + (size_t) (wi_base + 12) * 4u) : W, ok, l2_pol);
        } else {
            cp_async4_pol(w_smem + r * 64 + (7 ^ sw) * 8,
                          ok ? (bp + (size_t) r * ROW_BYTES + (size_t) halo_wi * 4u) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_3V2) {
        constexpr int RW = (R == 512) ? 48 : 24;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 32u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 12;
        const int halo_wi = (wi_base + 12 == RW) ? 0 : (wi_base + 12);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLKB) : W;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) wi_base * 64u + lane * 16) : W, ok, l2_pol);
        if (lane < 16) {
            cp_async16_pol(w_smem + 512 + lane * 16, ok ? (bp + (size_t) (wi_base + 8) * 64u + lane * 16) : W, ok, l2_pol);
        } else if (lane < 20) {
            cp_async16_pol(w_smem + 768 + (lane - 16) * 16, ok ? (bp + (size_t) halo_wi * 64u + (lane - 16) * 16) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_35V2) {
        constexpr int RW = (R == 512) ? 56 : 28;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 64u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 14;
        const int halo_wi = (wi_base + 14 == RW) ? 0 : (wi_base + 14);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLKB) : W;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) wi_base * 64u + lane * 16) : W, ok, l2_pol);
        if (lane < 24) {
            cp_async16_pol(w_smem + 512 + lane * 16, ok ? (bp + (size_t) (wi_base + 8) * 64u + lane * 16) : W, ok, l2_pol);
        } else if (lane < 28) {
            cp_async16_pol(w_smem + 896 + (lane - 24) * 16, ok ? (bp + (size_t) halo_wi * 64u + (lane - 24) * 16) : W, ok, l2_pol);
        }
    }
}

template <int FMT, int R>
static __device__ __forceinline__ void otf_decode_w_kg(
        const uint8_t * w_smem, uint4 * a_out, int kc, int kg, int lane) {
    const int g  = lane >> 2;
    const int t  = lane & 3;
    const int r0 = g;
    const int r1 = g + 8;

    if constexpr (FMT == FMT_175) {
        const uint32_t * scw = reinterpret_cast<const uint32_t *>(w_smem);
        const uint32_t * sfw = scw + 64;
        const int half   = kc & 1;
        const int ls_off = half * 32;
        const int fw_i   = kg; // (ls_off + kg*8) >> 3 - half*4 == kg
        // Each kg covers 8 steps in one fine word and 24 coarse bits (+19 state bits) inside 2 coarse words.
        auto dec_pair_r = [&](int r, uint32_t & q_lo, uint32_t & q_hi) {
            const int s_lo = ls_off + kg * 8 + t;
            const int s_hi = s_lo + 4;
            const int bit0 = s_lo * 3;
            const int wi0  = (bit0 >> 5) - half * 3;
            const int sh0  = bit0 & 31;
            const int bit1 = s_hi * 3;
            const int wi1  = (bit1 >> 5) - half * 3;
            const int sh1  = bit1 & 31;
            const uint32_t w0 = scw[wi0 * 16 + r];
            const uint32_t w1 = scw[(wi0 + 1) * 16 + r];
            const uint32_t w2 = (wi1 == wi0) ? w1 : scw[(wi1 + 1) * 16 + r];
            const uint32_t st0 = ((sh0 == 0) ? w0 : shfr(w0, w1, (uint32_t) sh0)) & AIT175V_MASK;
            const uint32_t st1 = ((sh1 == 0) ? ((wi1 == wi0) ? w0 : w1) : shfr((wi1 == wi0) ? w0 : w1, w2, (uint32_t) sh1)) & AIT175V_MASK;
            const uint32_t fw_word = sfw[fw_i * 16 + r] >> t;
            const uint32_t a0 = st0 * AIT175V_K0;
            const uint32_t c0 = (a0 - 15u * ((a0 >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a0, AIT175V_K1) & 0x0F0F0F0Fu);
            const uint32_t a1 = st1 * AIT175V_K0;
            const uint32_t c1 = (a1 - 15u * ((a1 >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a1, AIT175V_K1) & 0x0F0F0F0Fu);
            q_lo = c0 + (fw_word & 0x01010101u) * AIT175V_DELTA;
            q_hi = c1 + ((fw_word >> 4) & 0x01010101u) * AIT175V_DELTA;
        };
        uint32_t q0l, q0h, q1l, q1h;
        dec_pair_r(r0, q0l, q0h);
        dec_pair_r(r1, q1l, q1h);
        a_out[kg * 32 + lane] = make_uint4(q0l, q1l, q0h, q1h);
    } else if constexpr (FMT == FMT_2) {
        const uint32_t * spay  = reinterpret_cast<const uint32_t *>(w_smem);
        const uint32_t * shalo = spay + 128;
        auto dec = [&](int r, int ls) -> uint32_t {
            const int wi = ls >> 2;
            const int sh = (ls & 3) * 8;
            const uint32_t lo = spay[r * 8 + wi];
            const uint32_t hi = (wi + 1 < 8) ? spay[r * 8 + wi + 1] : shalo[r];
            const uint32_t st = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t a  = st * AIT2V_K0;
            const uint32_t rr = __funnelshift_r(a, a, 16);
            const uint32_t b  = rr * AIT2V_K1;
            return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
        };
        const int s_lo = kg * 8 + t;
        const int s_hi = s_lo + 4;
        a_out[kg * 32 + lane] = make_uint4(dec(r0, s_lo), dec(r1, s_lo), dec(r0, s_hi), dec(r1, s_hi));
    } else if constexpr (FMT == FMT_25) {
        const uint32_t * sw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int rel_p0) -> uint32_t {
            // Two consecutive 5-bit steps span 5 + 16 = 21 <= 32 bits: single shfr extracts both states.
            const int rel_start = 21 + rel_p0 * 5;
            const int j  = rel_start >> 5;
            const int sh = rel_start & 31;
            const uint32_t lo = sw[j * 16 + r];
            const uint32_t hi = (j < 10) ? sw[(j + 1) * 16 + r] : 0u;
            const uint32_t u  = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t p0 = (u & AIT25V_MASK) * AIT25V_K_MULT;
            const uint32_t s0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t p1 = ((u >> 5) & AIT25V_MASK) * AIT25V_K_MULT;
            const uint32_t s1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
            return prmt(s0, s1, 0x6420u) + prmt(s0, s1, 0x7531u);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_3) {
        const uint32_t * cw_main = reinterpret_cast<const uint32_t *>(w_smem);
        const uint32_t * cw_halo = cw_main + 128;
        const uint32_t * sfw     = cw_halo + 16;
        auto dec = [&](int r, int ls) -> uint32_t {
            const int wi_lo = (ls + 1) >> 2;
            const int sh    = ((ls + 1) & 3) * 8;
            const uint32_t lo  = (wi_lo == 0) ? cw_halo[r] : cw_main[r * 8 + wi_lo - 1];
            const uint32_t hi  = (sh == 0) ? 0u : cw_main[r * 8 + wi_lo];
            const uint32_t raw = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t st  = prmt(raw, raw, 0x0123u);
            const int ph = ls & 3;
            const uint32_t a = st * c_ait3_k0[ph];
            const uint32_t b = st * c_ait3_k1[ph];
            const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
            const uint32_t fb = (sfw[r * 4 + (ls >> 3)] >> (ls & 7)) & 0x01010101u;
            return c + fb * (uint32_t) AIT3V_DELTA;
        };
        const int s_lo = kg * 8 + t;
        const int s_hi = s_lo + 4;
        a_out[kg * 32 + lane] = make_uint4(dec(r0, s_lo), dec(r1, s_lo), dec(r0, s_hi), dec(r1, s_hi));
    } else if constexpr (FMT == FMT_35) {
        const uint32_t * rw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_quad = [&](int r, int p0) -> uint32_t {
            // Two consecutive 7-bit pairs span 7 + 18 = 25 <= 32 bits: single shfr extracts both states.
            const int sw  = (r & 7) << 1;
            const int bit = p0 * 7;
            const int wi  = bit >> 5;
            const int sh  = bit & 31;
            const uint32_t lo = rw[r * 16 + (wi ^ sw)];
            const uint32_t hi = (sh == 0) ? 0u : rw[r * 16 + ((wi + 1) ^ sw)];
            const uint32_t u  = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t s0 = u & AIT35V_MASK;
            const uint32_t s1 = (u >> 7) & AIT35V_MASK;
            // p0 = kg*16 + 2*t is always even => phase depends only on t & 1 (zero indexed cmem loads).
            const bool odd_t = (t & 1) != 0;
            const uint32_t ka0 = odd_t ? AIT35V_KA_1 : AIT35V_KA_3;
            const uint32_t kb0 = odd_t ? AIT35V_KB_1 : AIT35V_KB_3;
            const uint32_t ka1 = odd_t ? AIT35V_KA_0 : AIT35V_KA_2;
            const uint32_t kb1 = odd_t ? AIT35V_KB_0 : AIT35V_KB_2;
            const uint32_t a0 = s0 * ka0;
            const uint32_t b0 = s0 * kb0;
            const uint32_t q0 = (a0 - 15u * ((a0 >> 4) & 0x0F0F0F0Fu)) + (b0 - 15u * ((b0 >> 4) & 0x0F0F0F0Fu));
            const uint32_t a1 = s1 * ka1;
            const uint32_t b1 = s1 * kb1;
            const uint32_t q1 = (a1 - 15u * ((a1 >> 4) & 0x0F0F0F0Fu)) + (b1 - 15u * ((b1 >> 4) & 0x0F0F0F0Fu));
            return ((q0 >> 16) & 0xFFFFu) | (q1 & 0xFFFF0000u);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_quad(r0, p_lo), dec_quad(r1, p_lo), dec_quad(r0, p_hi), dec_quad(r1, p_hi));
    } else if constexpr (FMT == FMT_25V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 5, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_25v2_q4(u, u >> 5);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_3V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 6, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_3v2_q4(u, u >> 6);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_35V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_35v2_q4(u, u >> 7);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_25V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 5, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_25v2_q4(u, u >> 5);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    }
}

template <int FMT, int R>
static __device__ __forceinline__ void otf_decode_w_slab(
        const uint8_t * w_smem, uint4 * a_out, int kc, int lane) {
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        otf_decode_w_kg<FMT, R>(w_smem, a_out, kc, kg, lane);
    }
}
#endif

// Zero-strip on-the-fly 128x128 IGEMM with Ampere L2::evict_normal cache hint on compressed weights.
// RTX 3090 ablation showed L2::evict_first regresses AIT175V/AIT2V by 7% even at N=128 due to cross-chunk
// cache-line sharing (256-K blocks and chunk halos), so evict_normal is used uniformly.
template <int FMT, int R>
static __global__ void __launch_bounds__(THREADS, 1) k_aitvl_igemm_otf(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr float NEG_C    = neg_centre<FMT>();
    constexpr int   W_SLAB_B = otf_w_slab_bytes<FMT>();
    constexpr int   W_STAGE_B = SLABS * W_SLAB_B;
    constexpr int   OFF_X    = 0;
    constexpr int   OFF_A    = OFF_X + STAGES * X_BYTES;
    constexpr int   OFF_W    = OFF_A + 2 * A_BYTES;
    constexpr int   OFF_SCX  = OFF_W + 2 * W_STAGE_B;
    constexpr int   OFF_SCD  = OFF_SCX + 2 * SC_X;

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

    const int slab_w = slab0 + warp;
    const bool w_ok  = slab_w < nslab;
    const uint64_t l2_pol = l2_pol_evict_normal();

    constexpr int XR = X_BYTES / 16 / THREADS; // 4
    const int8_t * x_src[XR];
    bool           x_ok[XR];
#pragma unroll
    for (int r = 0; r < XR; ++r) {
        const int c = (tid + r * THREADS) >> 3;
        x_ok[r]  = (n0 + c) < N;
        x_src[r] = Xq + (x_ok[r] ? (int64_t) (n0 + c) * K : 0) + (tid & 7) * 16;
    }
    const int x_dst = (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) * 16);
    const int xds_c = tid & (BN - 1);
    const bool xds_ok = (n0 + xds_c) < N;

    auto load_x_sc = [&](int kc) {
        uint8_t * sx = smem + OFF_X + (kc % STAGES) * X_BYTES;
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            cp_async16(sx + x_dst + r * THREADS * 16, x_src[r] + (int64_t) kc * 128, x_ok[r]);
        }
        if ((kc & 1) == 0) {
            const int h = kc >> 1;
            uint8_t * sc = smem + OFF_SCX + (h & 1) * SC_X;
            if (tid < BN) {
                cp_async4(sc + xds_c * 4, xds_ok ? Xd + (int64_t) (n0 + xds_c) * n_h256 + h : Xd, xds_ok);
            } else {
                cp_async4(sc + BN * 4 + xds_c * 4, xds_ok ? Xs + (int64_t) (n0 + xds_c) * n_h256 + h : Xs, xds_ok);
            }
        }
    };

    auto load_w = [&](int kc) {
        uint8_t * sw = smem + OFF_W + (kc & 1) * W_STAGE_B + warp * W_SLAB_B;
        otf_load_w_slab<FMT, R>(sw, W, slab_w, w_ok, kc, nk, K, lane, l2_pol);
    };

    int   p[MT][4][4];
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { p[mt][nt][i] = 0; acc[mt][nt][i] = 0.0f; }

    // Prologue: nk >= 2 always (K % 256 == 0).
    load_x_sc(0); load_w(0); cp_async_commit();
    load_x_sc(1); load_w(1); cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    if (w_ok) {
        otf_decode_w_slab<FMT, R>(
            smem + OFF_W + 0 * W_STAGE_B + warp * W_SLAB_B,
            reinterpret_cast<uint4 *>(smem + OFF_A + 0 * A_BYTES) + warp * 128,
            0, lane);
    }
    __syncthreads();

    const int lm_row = lane & 7;
    const int lm_mat = lane >> 3;

    int cached_seg = -1;
    half * s_wsc = reinterpret_cast<half *>(smem + OFF_SCD);

    for (int kc = 0; kc < nk; ++kc) {
        if (kc + 2 < nk) {
            load_x_sc(kc + 2);
            load_w(kc + 2);
        }
        cp_async_commit();

        if constexpr (FMT == FMT_25) {
            const int seg_now = kc >> 4;
            if (seg_now != cached_seg) {
                cached_seg = seg_now;
                const int n_seg = (int) (((int64_t) K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
                const int n_blk = K / R;
                const size_t pay_b = (size_t) n_blk * (size_t) ((R / 256) * 1280u);
                const size_t slab_b = pay_b + (size_t) 32u * n_seg;
                if (tid < SLABS * 16) {
                    const int sl = tid >> 4, ri = tid & 15;
                    const int slab = slab0 + sl;
                    half h = __float2half(0.0f);
                    if (slab < nslab) {
                        h = __ldg(reinterpret_cast<const half *>(W + (size_t) slab * slab_b + pay_b) + (int64_t) ri * n_seg + seg_now);
                    }
                    s_wsc[tid] = h;
                }
                __syncthreads();
            }
        }

        const uint4   * sa = reinterpret_cast<const uint4 *>(smem + OFF_A + (kc & 1) * A_BYTES) + wm * MT * 128;
        const uint8_t * sx = smem + OFF_X + (kc % STAGES) * X_BYTES;

        uint32_t xb[4][8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint8_t * col = sx + (wn * 32 + nt * 8 + lm_row) * 128;
            ldmatrix_x4(xb[nt][0], xb[nt][1], xb[nt][2], xb[nt][3], col + (((lm_mat)     ^ lm_row) * 16));
            ldmatrix_x4(xb[nt][4], xb[nt][5], xb[nt][6], xb[nt][7], col + (((lm_mat + 4) ^ lm_row) * 16));
        }

        // Wait for group kc+1 (issued in kc-1; group kc+2 stays in flight), then interleave
        // decoding W[kc+1] (1 kg per mt step) directly with the 64 Tensor Core MMAs.
        cp_async_wait<1>();
        if (kc + 1 < nk) {
            __syncwarp();
        }
        const int nxt = kc + 1;
        const uint8_t * w_nxt = smem + OFF_W + (nxt & 1) * W_STAGE_B + warp * W_SLAB_B;
        uint4         * a_nxt = reinterpret_cast<uint4 *>(smem + OFF_A + (nxt & 1) * A_BYTES) + warp * 128;

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (slab0 + wm * MT + mt < nslab) {
#pragma unroll
                for (int kg = 0; kg < 4; ++kg) {
                    const uint4 v = sa[mt * 128 + kg * 32 + lane];
                    const uint32_t a[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_u8s8(p[mt][nt], a, xb[nt][2 * kg], xb[nt][2 * kg + 1]);
                    }
                }
            }
            if (mt < 4 && nxt < nk && w_ok) {
                otf_decode_w_kg<FMT, R>(w_nxt, a_nxt, nxt, mt, lane);
            }
        }
        // End-of-kc CTA barrier orders all reads of W[kc+1] before kc+2's load_w(kc+3) can reuse that slot.

        if (kc & 1) {
            const uint8_t * sc  = smem + OFF_SCX + ((kc >> 1) & 1) * SC_X;
            const float   * sxd = reinterpret_cast<const float *>(sc);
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
        if (kc + 1 < nk) __syncthreads();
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
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

template <int FMT, int R>
static bool ensure_otf_attr(int dev) {
    constexpr int SMEM_OTF = otf_smem_bytes<FMT>();
    static std::atomic<uint64_t> attr_mask{ 0 };
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit != 0ull && (attr_mask.load(std::memory_order_acquire) & bit) != 0ull) {
        return true;
    }
    const cudaError_t err = cudaFuncSetAttribute(
        k_aitvl_igemm_otf<FMT, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_OTF);
    if (err != cudaSuccess) {
        return false;
    }
    (void) cudaFuncSetAttribute(
        k_aitvl_igemm_otf<FMT, R>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (bit != 0ull) attr_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

template <int FMT, int R>
static void launch_otf(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int M, int N, int K, size_t slab_b, cudaStream_t stream) {
    constexpr int SMEM_OTF = otf_smem_bytes<FMT>();
    constexpr int MAX_M_CHUNK = 65535 * BM;
    const unsigned grid_x = (unsigned) (((int64_t) N + BN - 1) / BN);
    for (int m0 = 0; m0 < M; ) {
        const int m_cur = std::min(MAX_M_CHUNK, M - m0);
        const dim3 grid(grid_x, (unsigned) (((int64_t) (m_cur >> 4) + SLABS - 1) / SLABS));
        const uint8_t * Wm = W + (size_t) (m0 >> 4) * slab_b;
        k_aitvl_igemm_otf<FMT, R><<<grid, THREADS, SMEM_OTF, stream>>>(
            Wm, Xq, Xd, Xs, Y + m0, ldy, m_cur, N, K);
        if (M - m0 <= MAX_M_CHUNK) break;
        m0 += MAX_M_CHUNK;
    }
}

static bool checked_align256(size_t v, size_t & out) {
    constexpr size_t ALIGN_M1 = size_t(255);
    if (v > SIZE_MAX - ALIGN_M1) return false;
    out = (v + ALIGN_M1) & ~ALIGN_M1;
    return true;
}

static bool checked_prep_layout(int64_t N, int64_t K, size_t & xq_b, size_t & xd_b, size_t & pb) {
    if (N <= 0 || K <= 0 || (K % 256) != 0) return false;
    const size_t uN = (size_t) N;
    const size_t uK = (size_t) K;
    const size_t uH = (size_t) (K >> 8);
    if (uN > SIZE_MAX / uK) return false;
    if (!checked_align256(uN * uK, xq_b)) return false;
    if (uN > SIZE_MAX / (uH * sizeof(float))) return false;
    if (!checked_align256(uN * (uH * sizeof(float)), xd_b)) return false;
    if (xd_b > SIZE_MAX / 2u || xq_b > SIZE_MAX - 2u * xd_b) return false;
    pb = xq_b + 2u * xd_b;
    return true;
}

static size_t prep_bytes(int64_t N, int64_t K) {
    size_t xq_b = 0, xd_b = 0, pb = 0;
    return checked_prep_layout(N, K, xq_b, xd_b, pb) ? pb : 0;
}

static int strip_rows(int M, int K, size_t cap) {
    const size_t uK = (size_t) K;
    const int tiles = (M + 127) / 128;
    const int max_tiles = (int) std::max<size_t>(1, cap / (128 * uK));
    const int n_strips = (tiles + max_tiles - 1) / max_tiles;
    const int strip_tiles = (tiles + n_strips - 1) / n_strips;
    return std::min(M, strip_tiles * 128);
}

template <int FMT>
static bool ensure_strip_attr(int dev) {
    static std::atomic<uint64_t> attr_mask{ 0 };
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit != 0ull && (attr_mask.load(std::memory_order_acquire) & bit) != 0ull) {
        return true;
    }
    if (cudaFuncSetAttribute(k_aitvl_igemm<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B) != cudaSuccess) {
        return false;
    }
    (void) cudaFuncSetAttribute(k_aitvl_igemm<FMT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (bit != 0ull) attr_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

template <int FMT, int R>
static void launch_strip(
        const uint8_t * W, uint4 * D, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int M_cur, int N, int K, cudaStream_t stream) {
    const int64_t chunks = (int64_t) (M_cur >> 4) * (K >> 7);
    k_aitvl_decode<FMT, R><<<(unsigned) ((chunks + 7) / 8), 256, 0, stream>>>(W, D, M_cur >> 4, K);
    const dim3 grid((unsigned) (((int64_t) N + BN - 1) / BN), (unsigned) (((int64_t) (M_cur >> 4) + SLABS - 1) / SLABS));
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

static int aitvl_igemm_otf_mode() {
    // 0 = forced strip, 1 = forced on-the-fly (all N), 2 = auto (on-the-fly for N <= 256 or (N <= 512 && K >= 16384)).
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_IGEMM_ONTHEFLY");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0 ? 1 : 0;
        return ggml_defaults_legacy() ? 0 : 2;
    }();
    return v;
}

bool ggml_cuda_aitvl_igemm_onthefly_enabled() {
    return aitvl_igemm_otf_mode() != 0;
}

bool ggml_cuda_aitvl_igemm_onthefly_for(int64_t N, int64_t K) {
    const int m = aitvl_igemm_otf_mode();
    if (m == 1) return true;
    if (m == 2) return N <= 256 || (N <= 512 && K >= 16384);
    return false;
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
    if (ggml_cuda_aitvl_igemm_onthefly_for(N, K)) {
        return pb;
    }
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
    if (((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(scratch)) & 15u) != 0u) {
        return false;
    }

    const bool onthefly = ggml_cuda_aitvl_igemm_onthefly_for(N, K);
    size_t xq_b = 0, xd_b = 0, pb = 0;
    if (!aitvl_ig::checked_prep_layout(N, K, xq_b, xd_b, pb)) return false;
    const size_t min_dec = (size_t) 128 * (size_t) K;
    if (onthefly) {
        if (scratch_bytes < pb) return false;
    } else {
        if (pb > SIZE_MAX - min_dec || scratch_bytes < pb + min_dec) return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const bool r512 = (K % 512) == 0;

    // Configure and verify mandatory dynamic SMEM opt-in BEFORE launching prep_x.
    bool attr_ok = false;
    if (onthefly) {
        auto chk = [&](auto fmt_tag, auto r_tag) {
            constexpr int F = decltype(fmt_tag)::value;
            constexpr int R = decltype(r_tag)::value;
            return aitvl_ig::ensure_otf_attr<F, R>(dev);
        };
        using std::integral_constant;
        switch (w_type) {
            case GGML_TYPE_AIT175V: attr_ok = chk(integral_constant<int, aitvl_ig::FMT_175>{}, integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT2V:   attr_ok = chk(integral_constant<int, aitvl_ig::FMT_2>{},   integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT25V:  attr_ok = r512 ? chk(integral_constant<int, aitvl_ig::FMT_25>{}, integral_constant<int, 512>{})
                                                   : chk(integral_constant<int, aitvl_ig::FMT_25>{}, integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT3V:   attr_ok = r512 ? chk(integral_constant<int, aitvl_ig::FMT_3>{},  integral_constant<int, 512>{})
                                                   : chk(integral_constant<int, aitvl_ig::FMT_3>{},  integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT35V:  attr_ok = r512 ? chk(integral_constant<int, aitvl_ig::FMT_35>{}, integral_constant<int, 512>{})
                                                   : chk(integral_constant<int, aitvl_ig::FMT_35>{}, integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT3V2:  attr_ok = r512 ? chk(integral_constant<int, aitvl_ig::FMT_3V2>{}, integral_constant<int, 512>{})
                                                   : chk(integral_constant<int, aitvl_ig::FMT_3V2>{}, integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT35V2: attr_ok = r512 ? chk(integral_constant<int, aitvl_ig::FMT_35V2>{}, integral_constant<int, 512>{})
                                                   : chk(integral_constant<int, aitvl_ig::FMT_35V2>{}, integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT25V2: attr_ok = r512 ? chk(integral_constant<int, aitvl_ig::FMT_25V2>{}, integral_constant<int, 512>{})
                                                   : chk(integral_constant<int, aitvl_ig::FMT_25V2>{}, integral_constant<int, 256>{}); break;
            default: return false;
        }
    } else {
        switch (w_type) {
            case GGML_TYPE_AIT175V: attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_175>(dev); break;
            case GGML_TYPE_AIT2V:   attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_2>(dev);   break;
            case GGML_TYPE_AIT25V:  attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_25>(dev);  break;
            case GGML_TYPE_AIT3V:   attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_3>(dev);   break;
            case GGML_TYPE_AIT35V:  attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_35>(dev);  break;
            case GGML_TYPE_AIT3V2:  attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_3V2>(dev); break;
            case GGML_TYPE_AIT35V2: attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_35V2>(dev); break;
            case GGML_TYPE_AIT25V2: attr_ok = aitvl_ig::ensure_strip_attr<aitvl_ig::FMT_25V2>(dev); break;
            default: return false;
        }
    }
    if (!attr_ok) return false;

    uint8_t * base = static_cast<uint8_t *>(scratch);
    int8_t * Xq = reinterpret_cast<int8_t *>(base);
    float  * Xd = reinterpret_cast<float  *>(base + xq_b);
    float  * Xs = reinterpret_cast<float  *>(base + xq_b + xd_b);

    const int n_h256 = (int) (K >> 8);
    const unsigned pgrid_x = (unsigned) (((int64_t) n_h256 + 3) / 4);
    const bool evict_x = ((size_t) N * (size_t) K * sizeof(float)) >= (12u << 20);
    constexpr int MAX_N_PREP = 65535;
    for (int64_t n_off = 0; n_off < N; n_off += MAX_N_PREP) {
        const unsigned n_cur = (unsigned) std::min<int64_t>(MAX_N_PREP, N - n_off);
        const dim3 pgrid(pgrid_x, n_cur);
        const float * X_cur  = X  + n_off * K;
        int8_t      * Xq_cur = Xq + n_off * K;
        float       * Xd_cur = Xd + n_off * n_h256;
        float       * Xs_cur = Xs + n_off * n_h256;
        if (evict_x) {
            aitvl_ig::k_aitvl_prep_x<true><<<pgrid, 128, 0, stream>>>(X_cur, Xq_cur, Xd_cur, Xs_cur, (int) K);
        } else {
            aitvl_ig::k_aitvl_prep_x<false><<<pgrid, 128, 0, stream>>>(X_cur, Xq_cur, Xd_cur, Xs_cur, (int) K);
        }
    }

    const size_t sbytes = aitvl_ig::slab_bytes_for(w_type, K);
    if (onthefly) {
        auto go = [&](auto fmt_tag, auto r_tag) {
            constexpr int F = decltype(fmt_tag)::value;
            constexpr int R = decltype(r_tag)::value;
            aitvl_ig::launch_otf<F, R>(W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K, sbytes, stream);
        };
        using std::integral_constant;
        switch (w_type) {
            case GGML_TYPE_AIT175V: go(integral_constant<int, aitvl_ig::FMT_175>{}, integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT2V:   go(integral_constant<int, aitvl_ig::FMT_2>{},   integral_constant<int, 256>{}); break;
            case GGML_TYPE_AIT25V:
                if (r512) go(integral_constant<int, aitvl_ig::FMT_25>{}, integral_constant<int, 512>{});
                else      go(integral_constant<int, aitvl_ig::FMT_25>{}, integral_constant<int, 256>{});
                break;
            case GGML_TYPE_AIT3V:
                if (r512) go(integral_constant<int, aitvl_ig::FMT_3>{}, integral_constant<int, 512>{});
                else      go(integral_constant<int, aitvl_ig::FMT_3>{}, integral_constant<int, 256>{});
                break;
            case GGML_TYPE_AIT35V:
                if (r512) go(integral_constant<int, aitvl_ig::FMT_35>{}, integral_constant<int, 512>{});
                else      go(integral_constant<int, aitvl_ig::FMT_35>{}, integral_constant<int, 256>{});
                break;
            case GGML_TYPE_AIT3V2:
                if (r512) go(integral_constant<int, aitvl_ig::FMT_3V2>{}, integral_constant<int, 512>{});
                else      go(integral_constant<int, aitvl_ig::FMT_3V2>{}, integral_constant<int, 256>{});
                break;
            case GGML_TYPE_AIT35V2:
                if (r512) go(integral_constant<int, aitvl_ig::FMT_35V2>{}, integral_constant<int, 512>{});
                else      go(integral_constant<int, aitvl_ig::FMT_35V2>{}, integral_constant<int, 256>{});
                break;
            case GGML_TYPE_AIT25V2:
                if (r512) go(integral_constant<int, aitvl_ig::FMT_25V2>{}, integral_constant<int, 512>{});
                else      go(integral_constant<int, aitvl_ig::FMT_25V2>{}, integral_constant<int, 256>{});
                break;
            default: return false;
        }
        return true;
    }

    uint4  * D  = reinterpret_cast<uint4  *>(base + pb);
    const size_t dec_cap = scratch_bytes - pb;
    const int m_strip = aitvl_ig::strip_rows((int) M, (int) K, dec_cap);

    for (int m0 = 0; m0 < (int) M; m0 += m_strip) {
        const int m_cur = std::min(m_strip, (int) M - m0);
        const uint8_t * Ws = W + (int64_t) (m0 >> 4) * (int64_t) sbytes;
        switch (w_type) {
            case GGML_TYPE_AIT175V: aitvl_ig::launch_strip<aitvl_ig::FMT_175, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream); break;
            case GGML_TYPE_AIT2V:   aitvl_ig::launch_strip<aitvl_ig::FMT_2,   256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream); break;
            case GGML_TYPE_AIT25V:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_25, 512>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_25, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT3V:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_3, 512>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_3, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT35V:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_35, 512>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_35, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT3V2:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_3V2, 512>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_3V2, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT35V2:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_35V2, 512>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_35V2, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                break;
            case GGML_TYPE_AIT25V2:
                if (r512) aitvl_ig::launch_strip<aitvl_ig::FMT_25V2, 512>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
                else      aitvl_ig::launch_strip<aitvl_ig::FMT_25V2, 256>(Ws, D, Xq, Xd, Xs, Y + m0, ldy, m_cur, (int) N, (int) K, stream);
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
