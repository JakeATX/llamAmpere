#include "ai65-qwen4-moeglu.cuh"
#include "ai4.cuh"
#include "../ggml-ai65nl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static int ai65_mg_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

bool ggml_cuda_ai65_qwen4_moeglu_enabled() {
    static const bool on = [] {
        const bool master = ai65_mg_env_int("GGML_CUDA_AI65NL", 1) != 0;
        const bool glu    = ai65_mg_env_int("GGML_CUDA_AI65NL_MOE_GLU", 1) != 0;
        return master && glu;
    }();
    return on;
}

static std::atomic<int64_t> g_ai65_qwen4_moeglu_launches{0};

int64_t ggml_cuda_ai65_qwen4_moeglu_count() {
    return g_ai65_qwen4_moeglu_launches.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace ai65_qwen4_mg {

static bool mg_l2_ef() {
    static const bool on = ai65_mg_env_int("GGML_CUDA_AI65NL_MOE_GLU_L2", 1) != 0;
    return on;
}

// 0 = auto (K <= 1024 -> 1 (__ldg), K > 1024 -> 2 (SMEM)), 1 = __ldg, 2 = SMEM, 3 = 64B register fold
static int mg_lut_mode() {
    static const int v = std::max(0, std::min(3, ai65_mg_env_int("GGML_CUDA_AI65NL_MOE_GLU_LUT", 0)));
    return v;
}

// 0 = auto (2 warps/CTA when gx4 * n_pairs < 328, else 4), 1/2/4 = force NW
static int mg_nw_override() {
    static const int v = ai65_mg_env_int("GGML_CUDA_AI65NL_MOE_GLU_NW", 0);
    return (v == 1 || v == 2 || v == 4) ? v : 0;
}

constexpr int MG_UNIT_BYTES = AI65NL_UNIT_BYTES; // 1696 B
constexpr int MG_D          = 3;                 // 3-stage private per-warp cp.async ring
constexpr int MG_MAGIC_I2F  = 0x4B400000;
constexpr float MG_MAGIC_SUB = 12582912.0f;

static __device__ __align__(16) const uint16_t d_mg_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

static __device__ __align__(16) const uint16_t d_mg_rmag_s8[32] = {
    (uint16_t)(  1u | ( 70u << 8)), (uint16_t)(  3u | ( 73u << 8)),
    (uint16_t)(  5u | ( 76u << 8)), (uint16_t)(  7u | ( 79u << 8)),
    (uint16_t)(  8u | ( 82u << 8)), (uint16_t)( 10u | ( 86u << 8)),
    (uint16_t)( 12u | ( 90u << 8)), (uint16_t)( 14u | ( 94u << 8)),
    (uint16_t)( 16u | ( 98u << 8)), (uint16_t)( 18u | (103u << 8)),
    (uint16_t)( 20u | (108u << 8)), (uint16_t)( 22u | (114u << 8)),
    (uint16_t)( 24u | (121u << 8)), (uint16_t)( 26u | (  4u << 8)),
    (uint16_t)( 28u | ( 11u << 8)), (uint16_t)( 30u | ( 19u << 8)),
    (uint16_t)( 32u | ( 27u << 8)), (uint16_t)( 34u | ( 35u << 8)),
    (uint16_t)( 36u | ( 43u << 8)), (uint16_t)( 38u | ( 55u << 8)),
    (uint16_t)( 40u | ( 62u << 8)), (uint16_t)( 42u | ( 75u << 8)),
    (uint16_t)( 44u | ( 88u << 8)), (uint16_t)( 47u | (105u << 8)),
    (uint16_t)( 49u | (127u << 8)), (uint16_t)( 51u | (127u << 8)),
    (uint16_t)( 54u | (127u << 8)), (uint16_t)( 56u | (127u << 8)),
    (uint16_t)( 59u | (127u << 8)), (uint16_t)( 61u | (127u << 8)),
    (uint16_t)( 64u | (127u << 8)), (uint16_t)( 67u | (127u << 8)),
};

template <int LUT_MODE, int NW>
constexpr size_t mg_smem_bytes() {
    constexpr size_t lut_b   = (LUT_MODE == 2) ? 4096u : 0u;
    constexpr size_t slots_b = (LUT_MODE == 2) ? 32u : (size_t(NW) * 32u);
    return ((lut_b + size_t(NW) * MG_D * MG_UNIT_BYTES + slots_b + 127u) & ~size_t(127));
}

static_assert(mg_smem_bytes<1, 1>() * 16 <= 101376, "mg LUT=1 NW=1 must fit 16 CTAs/SM");
static_assert(mg_smem_bytes<2, 1>() * 11 <= 101376, "mg LUT=2 NW=1 must fit 11 CTAs/SM");
static_assert(mg_smem_bytes<1, 2>() * 8  <= 101376, "mg LUT=1 NW=2 must fit 8 CTAs/SM");
static_assert(mg_smem_bytes<2, 2>() * 7  <= 101376, "mg LUT=2 NW=2 must fit 7 CTAs/SM");
static_assert(mg_smem_bytes<1, 4>() * 4  <= 101376, "mg LUT=1 NW=4 must fit 4 CTAs/SM");
static_assert(mg_smem_bytes<2, 4>() * 4  <= 101376, "mg LUT=2 NW=4 must fit 4 CTAs/SM");

static __device__ __forceinline__ uint64_t mg_l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ void mg_cp16(const uint32_t dst_s, const void * src, const uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (L2_EF) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(dst_s), "l"(src) : "memory");
#else
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
            :: "r"(dst_s), "l"(src), "l"(policy) : "memory");
#endif
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(dst_s), "l"(src) : "memory");
    }
#else
    GGML_UNUSED_VARS(dst_s, src, policy);
    __trap();
#endif
}

static __device__ __forceinline__ void mg_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void mg_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
    __syncwarp();
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ void mg_issue_unit_warp(
        const uint32_t dst_s, const uint8_t * src, const int lane, const uint64_t policy) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = i * 32 + lane;
        mg_cp16<L2_EF>(dst_s + (uint32_t) (idx * 16), src + idx * 16, policy);
    }
    if (lane < 10) {
        const int idx = 96 + lane;
        mg_cp16<L2_EF>(dst_s + (uint32_t) (idx * 16), src + idx * 16, policy);
    }
    mg_commit();
}

static __device__ __forceinline__ uint32_t mg_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask4 = add4 * 255u;
    return (p0123 ^ mask4) + add4;
}

template <int LUT_MODE>
static __device__ __forceinline__ uint32_t mg_decode_2pairs(
        const uint32_t * __restrict__ sw,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        int idx0,
        int idx1,
        int bo) {
    const uint32_t w0 = sw[idx0];
    const uint32_t w1 = sw[idx1];
    const uint32_t bits26 = __funnelshift_r(w0, w1, bo);
    const uint32_t u0 = bits26 & 0x7FFu;
    const uint32_t u1 = (bits26 >> 13) & 0x7FFu;
    uint32_t p0123;
    if constexpr (LUT_MODE == 3) {
        const uint32_t q0 = (u0 * 1457u) >> 16;
        const uint32_t r0 = u0 - q0 * 45u;
        const uint32_t q1 = (u1 * 1457u) >> 16;
        const uint32_t r1 = u1 - q1 * 45u;
        uint32_t i0 = r0, i1 = q0, i2 = r1, i3 = q1;
        if (__any_sync(0xffffffffu, (q0 == 45u) | (q1 == 45u))) {
            if (q0 == 45u) {
                i0 = ((r0 < 11u) | (r0 == 22u)) ? 56u : (34u + r0);
                i1 = (r0 < 11u) ? (45u + r0) : 56u;
            }
            if (q1 == 45u) {
                i2 = ((r1 < 11u) | (r1 == 22u)) ? 56u : (34u + r1);
                i3 = (r1 < 11u) ? (45u + r1) : 56u;
            }
        }
        const uint32_t m0 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i0)) >> ((i0 >> 2) & 8u);
        const uint32_t m1 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i1)) >> ((i1 >> 2) & 8u);
        const uint32_t m2 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i2)) >> ((i2 >> 2) & 8u);
        const uint32_t m3 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i3)) >> ((i3 >> 2) & 8u);
        const uint32_t p01 = __byte_perm(m0, m1, 0x0040u);
        const uint32_t p23 = __byte_perm(m2, m3, 0x0040u);
        p0123 = __byte_perm(p01, p23, 0x5410u);
    } else if constexpr (LUT_MODE == 2) {
        const uint32_t p01 = static_cast<uint32_t>(s_lut[u0]);
        const uint32_t p23 = static_cast<uint32_t>(s_lut[u1]);
        p0123 = __byte_perm(p01, p23, 0x5410u);
    } else {
        const uint32_t p01 = static_cast<uint32_t>(__ldg(d_mg_pair_lut_u16 + u0));
        const uint32_t p23 = static_cast<uint32_t>(__ldg(d_mg_pair_lut_u16 + u1));
        p0123 = __byte_perm(p01, p23, 0x5410u);
    }
    return mg_apply_sign_4x_s8(p0123, bits26);
}

struct mg_j_offs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ mg_j_offs mg_make_j_offs(int jh, int g, int t) {
    const int p0   = jh * 16 + 2 * t;
    const int p2   = p0 + 8;
    const int bit0 = p0 * 13;
    const int wi0  = bit0 >> 5;
    const int bo0  = bit0 & 31;
    const int wi1  = (wi0 < 12) ? (wi0 + 1) : 12;
    const int bit2 = p2 * 13;
    const int wi2  = bit2 >> 5;
    const int bo2  = bit2 & 31;
    const int wi3  = (wi2 < 12) ? (wi2 + 1) : 12;
    return { wi0 * 16 + g, wi1 * 16 + g, bo0, wi2 * 16 + g, wi3 * 16 + g, bo2 };
}

template <int LUT_MODE>
static __device__ __forceinline__ void mg_decode_a_frag(
        const uint32_t * __restrict__ sw_half,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        const mg_j_offs & jo,
        uint32_t (&a)[4]) {
    a[0] = mg_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = mg_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = mg_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = mg_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

static __device__ __forceinline__ void mg_mma_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int magic = MG_MAGIC_I2F;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
#else
    GGML_UNUSED_VARS(a, b0, b1);
    d[0] = d[1] = d[2] = d[3] = 0;
    __trap();
#endif
}

static __device__ __forceinline__ void mg_mma_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    __trap();
#endif
}

template <int LUT_MODE>
static __device__ __forceinline__ void mg_unit_mma(
        const uint8_t  * __restrict__ unit_s,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        const mg_j_offs & jo0,
        const mg_j_offs & jo1,
        int u_odd,
        int g,
        uint4 x0,
        uint4 x1,
        float dx0,
        float dx1,
        float (&acc)[4]) {
    const half     * sd    = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
    const uint32_t * sw_h0 = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
    const uint32_t * sw_h1 = sw_h0 + 13 * 16;

    const float d0 = __half2float(sd[g]);
    const float d1 = __half2float(sd[g + 8]);

    uint32_t a[4];
    int p[4];

    mg_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a);
    mg_mma_magic(p, a, x0.x, x0.y);

    mg_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a);
    mg_mma_acc(p, a, x0.z, x0.w);

    mg_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a);
    mg_mma_acc(p, a, x1.x, x1.y);

    mg_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a);
    mg_mma_acc(p, a, x1.z, x1.w);

    acc[0] = __fmaf_rn(__int_as_float(p[0]) - MG_MAGIC_SUB, d0 * dx0, acc[0]);
    acc[1] = __fmaf_rn(__int_as_float(p[1]) - MG_MAGIC_SUB, d0 * dx1, acc[1]);
    acc[2] = __fmaf_rn(__int_as_float(p[2]) - MG_MAGIC_SUB, d1 * dx0, acc[2]);
    acc[3] = __fmaf_rn(__int_as_float(p[3]) - MG_MAGIC_SUB, d1 * dx1, acc[3]);
}

static __device__ __forceinline__ uint32_t mg_pack4_s8(const float * v, float inv_s) {
    uint32_t w = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        int qi = __float2int_rn(v[b] * inv_s);
        qi = max(-127, min(127, qi));
        w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
    }
    return w;
}

static __device__ __forceinline__ float4 mg_load_f4(const float * p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_mg_act_rot256(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xs,
        int K,
        int n_rows) {
    const int nblocks = K >> 8;
    const int g_warp  = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    if (g_warp >= n_rows * nblocks) {
        return;
    }
    const int lane = (int) threadIdx.x & 31;
    const int row  = g_warp / nblocks;
    const int blk  = g_warp - row * nblocks;
    const int64_t x_base = (int64_t) row * K + (int64_t) blk * 256 + lane * 8;

    const float4 f0 = mg_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = mg_load_f4(X + x_base + 4, ALIGNED16);

    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;

    float v[8];
    v[0] = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sbase + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sbase + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sbase + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sbase + 7)) & 1u) ? -nrm : nrm);

    ai4_dev_fwht256(v);

    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    if (hl == 0) {
        Xs[(int64_t) row * (K >> 7) + u] = amax * (1.0f / 127.0f);
    }

    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = mg_pack4_s8(v + 0, inv_s);
    const uint32_t w1 = mg_pack4_s8(v + 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) row * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_mg_act_rot128(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xs,
        int K,
        int n_rows) {
    const int nblocks = K >> 7;
    const int hw   = (int) threadIdx.x >> 4;
    const int hl   = (int) threadIdx.x & 15;
    const int g_hw = (int) blockIdx.x * ((int) blockDim.x >> 4) + hw;
    if (g_hw >= n_rows * nblocks) {
        return;
    }
    const int row = g_hw / nblocks;
    const int blk = g_hw - row * nblocks;
    const int64_t x_base = (int64_t) row * K + (int64_t) blk * 128 + hl * 8;

    const float4 f0 = mg_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = mg_load_f4(X + x_base + 4, ALIGNED16);

    const uint32_t sw = ai4_dev_sign_bits[hl >> 2];
    const int sbase = (hl & 3) << 3;
    constexpr float nrm = 0.08838834764831845f;

    float v[8];
    v[0] = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sbase + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sbase + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sbase + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sbase + 7)) & 1u) ? -nrm : nrm);

#pragma unroll
    for (int bh = 1; bh < 8; bh <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if ((q & bh) == 0) {
                const float a = v[q], b = v[q + bh];
                v[q] = a + b;
                v[q + bh] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (hl & m) ? (o - v[q]) : (v[q] + o);
        }
    }

    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    if (hl == 0) {
        Xs[(int64_t) row * nblocks + blk] = amax * (1.0f / 127.0f);
    }

    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = mg_pack4_s8(v + 0, inv_s);
    const uint32_t w1 = mg_pack4_s8(v + 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) row * K + blk * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

static void launch_mg_act_s128(const float * X, int8_t * Xq, float * Xs, int K, int n_rows, cudaStream_t stream) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    if ((K & 255) == 0) {
        const int tot_warps = n_rows * (K >> 8);
        const int nthr   = (tot_warps <= 82) ? 32 : 256;
        const int blocks = (tot_warps + (nthr >> 5) - 1) / (nthr >> 5);
        if (aligned16) k_mg_act_rot256<true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
        else           k_mg_act_rot256<false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
    } else {
        const int tot_hw = n_rows * (K >> 7);
        const int nthr   = (tot_hw <= 164) ? 32 : 256;
        const int blocks = (tot_hw + (nthr >> 4) - 1) / (nthr >> 4);
        if (aligned16) k_mg_act_rot128<true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
        else           k_mg_act_rot128<false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
    }
}

static __device__ __forceinline__ int mg_read_id(
        const char * __restrict__ ids, int64_t nb0, int64_t nb1, int n_used, int s) {
    const int tok = s / n_used;
    const int u   = s - tok * n_used;
    return *reinterpret_cast<const int32_t *>(ids + (int64_t) u * nb0 + (int64_t) tok * nb1);
}

static __device__ __forceinline__ void mg_scatter_slots(
        int * s_slots, uint32_t f0, uint32_t f1, int n0, int lane) {
    const uint32_t lower = (1u << lane) - 1u;
    if (f0 & (1u << lane)) {
        const int idx = __popc(f0 & lower);
        if (idx < 8) {
            s_slots[idx] = lane;
        }
    }
    if (f1 & (1u << lane)) {
        const int idx = n0 + __popc(f1 & lower);
        if (idx < 8) {
            s_slots[idx] = 32 + lane;
        }
    }
}

static __device__ __forceinline__ float mg_silu(float x) {
    return x / (1.0f + expf(-x));
}

struct mg_args {
    const uint8_t * w_gate;
    const uint8_t * w_up;
    int64_t         g_nb2;
    int64_t         u_nb2;
    const char    * ids;
    int64_t         ids_nb0;
    int64_t         ids_nb1;
    const int8_t  * Xq;
    const float   * Xs;
    float         * Y;
    int64_t         ldy;
    int             n_slabs;
    int             K;
    int             n_used;
    int             n_pairs;
    int             ne11;
    int             n_expert;
};

// Grid: (ceil(n_slabs / NW), n_pairs).
// Each warp streams 1 gate slab + 1 up slab interleaved through a 3-stage private cp.async ring,
// loading Xq/Xs ONCE per K-unit in registers for both gate and up, and writes silu(gate)*up directly.
// For LUT_MODE != 2, zero CTA-wide __syncthreads() (per-warp s_slots + __syncwarp()).
template <bool L2_EF, int LUT_MODE, int NW>
static __global__ void __launch_bounds__(
        NW * 32,
        (NW == 4) ? 4 : ((NW == 2) ? ((LUT_MODE == 2) ? 6 : 8) : ((LUT_MODE == 2) ? 8 : 16)))
k_ai65_qwen4_moeglu_tc(const mg_args A) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int own = (int) blockIdx.y;
    const int e   = mg_read_id(A.ids, A.ids_nb0, A.ids_nb1, A.n_used, own);

    const int slab_cta = (int) blockIdx.x * NW;
    if (e < 0 || e >= A.n_expert) {
        const int row0    = slab_cta * 16;
        const int row_end = min(A.n_slabs * 16, row0 + NW * 16);
        float * y_col = A.Y + (int64_t) own * A.ldy;
        for (int r = row0 + tid; r < row_end; r += NW * 32) {
            y_col[r] = 0.0f;
        }
        return; // CTA-uniform, before any barrier
    }

    const int id0 = (lane < A.n_pairs)      ? mg_read_id(A.ids, A.ids_nb0, A.ids_nb1, A.n_used, lane)      : -1;
    const int id1 = (lane + 32 < A.n_pairs) ? mg_read_id(A.ids, A.ids_nb0, A.ids_nb1, A.n_used, lane + 32) : -1;

    const uint32_t m0 = __ballot_sync(0xffffffffu, (lane < A.n_pairs) && (id0 == e));
    const uint32_t m1 = (A.n_pairs > 32) ? __ballot_sync(0xffffffffu, (lane + 32 < A.n_pairs) && (id1 == e)) : 0u;

    const uint32_t prior0 = (own < 32) ? (m0 & ((1u << own) - 1u)) : m0;
    const uint32_t prior1 = (own < 32) ? 0u : (m1 & ((1u << (own - 32)) - 1u));
    const int before = __popc(prior0) + __popc(prior1);
    if ((before & 7) != 0) {
        return; // CTA-uniform, handled by chunk leader
    }

    const uint32_t f0 = m0 & ~prior0;
    const uint32_t f1 = m1 & ~prior1;
    const int n0 = __popc(f0);
    const int N  = min(8, n0 + __popc(f1));

    extern __shared__ __align__(16) uint8_t smem[];
    constexpr size_t LUT_BYTES = (LUT_MODE == 2) ? 4096u : 0u;
    uint16_t * const s_lut   = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring    = smem + LUT_BYTES;
    int      * const s_slots_base = reinterpret_cast<int *>(ring + NW * MG_D * MG_UNIT_BYTES);
    int      * const s_slots = (LUT_MODE == 2) ? s_slots_base : (s_slots_base + warp * 8);

    const int nk = A.K >> 7;
    const int slab = slab_cta + warp;
    const bool valid_slab = slab < A.n_slabs;

    uint8_t * const warp_ring   = ring + warp * (MG_D * MG_UNIT_BYTES);
    const uint32_t  warp_ring_s = (uint32_t) __cvta_generic_to_shared(warp_ring);
    const uint64_t  policy      = L2_EF ? mg_l2_evict_first() : 0ull;

    const uint8_t * const wg = A.w_gate + (int64_t) e * A.g_nb2 + (int64_t) slab * nk * MG_UNIT_BYTES;
    const uint8_t * const wu = A.w_up   + (int64_t) e * A.u_nb2 + (int64_t) slab * nk * MG_UNIT_BYTES;

    if (valid_slab) {
        mg_issue_unit_warp<L2_EF>(warp_ring_s + 0 * MG_UNIT_BYTES, wg, lane, policy);
        mg_issue_unit_warp<L2_EF>(warp_ring_s + 1 * MG_UNIT_BYTES, wu, lane, policy);
    }

    if constexpr (LUT_MODE == 2) {
        if (warp == 0) {
            mg_scatter_slots(s_slots, f0, f1, n0, lane);
        }
        for (int i = tid; i < 256; i += NW * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_mg_pair_lut_u16)[i];
        }
        __syncthreads();
    } else {
        mg_scatter_slots(s_slots, f0, f1, n0, lane);
        __syncwarp();
    }

    if (!valid_slab) {
        return;
    }

    const uint32_t r_mag = (LUT_MODE == 3) ? static_cast<uint32_t>(d_mg_rmag_s8[lane]) : 0u;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int slot_g  = (g < N)         ? s_slots[g]         : -1;
    const int slot_c0 = (2 * t < N)     ? s_slots[2 * t]     : -1;
    const int slot_c1 = (2 * t + 1 < N) ? s_slots[2 * t + 1] : -1;

    const int xrow_g  = (slot_g  >= 0) ? ((A.ne11 == 1) ? (slot_g  / A.n_used) : slot_g)  : -1;
    const int xrow_c0 = (slot_c0 >= 0) ? ((A.ne11 == 1) ? (slot_c0 / A.n_used) : slot_c0) : -1;
    const int xrow_c1 = (slot_c1 >= 0) ? ((A.ne11 == 1) ? (slot_c1 / A.n_used) : slot_c1) : -1;

    const int8_t * const xq_g  = (xrow_g  >= 0) ? (A.Xq + (int64_t) xrow_g  * A.K + t * 32) : nullptr;
    const float  * const xs_c0 = (xrow_c0 >= 0) ? (A.Xs + (int64_t) xrow_c0 * nk)           : nullptr;
    const float  * const xs_c1 = (xrow_c1 >= 0) ? (A.Xs + (int64_t) xrow_c1 * nk)           : nullptr;

    const mg_j_offs jo0 = mg_make_j_offs(0, g, t);
    const mg_j_offs jo1 = mg_make_j_offs(1, g, t);

    float g_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    int buf_g = 0;
    int buf_u = 1;
    int buf_n = 2;

#pragma unroll 1
    for (int u = 0; u < nk; ++u) {
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (xq_g) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xq_g + (int64_t) u * 128);
            x0 = __ldg(xp);
            x1 = __ldg(xp + 1);
        }
        const float dx0 = xs_c0 ? __ldg(xs_c0 + u) : 0.0f;
        const float dx1 = xs_c1 ? __ldg(xs_c1 + u) : 0.0f;
        const int u_odd = u & 1;

        if (u + 1 < nk) {
            mg_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_n * MG_UNIT_BYTES),
                                      wg + (int64_t) (u + 1) * MG_UNIT_BYTES, lane, policy);
            mg_wait<2>();
        } else {
            mg_wait<1>();
        }
        mg_unit_mma<LUT_MODE>(warp_ring + buf_g * MG_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u_odd, g, x0, x1, dx0, dx1, g_acc);

        if (u + 1 < nk) {
            mg_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_g * MG_UNIT_BYTES),
                                      wu + (int64_t) (u + 1) * MG_UNIT_BYTES, lane, policy);
            mg_wait<2>();
        } else {
            mg_wait<0>();
        }
        mg_unit_mma<LUT_MODE>(warp_ring + buf_u * MG_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u_odd, g, x0, x1, dx0, dx1, u_acc);

        const int prev_u = buf_u;
        buf_u = buf_g;
        buf_g = buf_n;
        buf_n = prev_u;
    }

    const int r0 = slab * 16 + g;
    const int r1 = r0 + 8;
    if (slot_c0 >= 0) {
        A.Y[(int64_t) slot_c0 * A.ldy + r0] = mg_silu(g_acc[0]) * u_acc[0];
        A.Y[(int64_t) slot_c0 * A.ldy + r1] = mg_silu(g_acc[2]) * u_acc[2];
    }
    if (slot_c1 >= 0) {
        A.Y[(int64_t) slot_c1 * A.ldy + r0] = mg_silu(g_acc[1]) * u_acc[1];
        A.Y[(int64_t) slot_c1 * A.ldy + r1] = mg_silu(g_acc[3]) * u_acc[3];
    }
}

static void mg_set_smem_once(
        std::atomic<uint32_t> & dev_mask, int dev, const void * fn, int smem_bytes) {
    const uint32_t bit = 1u << (static_cast<unsigned>(dev) & 31u);
    if ((dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
        if (smem_bytes > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        }
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

template <bool L2_EF, int LUT_MODE, int NW>
static void launch_mg_impl(const mg_args & A, int dev, cudaStream_t stream) {
    static std::atomic<uint32_t> init_m{0};
    constexpr size_t smem = mg_smem_bytes<LUT_MODE, NW>();
    mg_set_smem_once(init_m, dev, reinterpret_cast<const void *>(k_ai65_qwen4_moeglu_tc<L2_EF, LUT_MODE, NW>), (int) smem);
    const int grid_x = (A.n_slabs + NW - 1) / NW;
    k_ai65_qwen4_moeglu_tc<L2_EF, LUT_MODE, NW><<<dim3((unsigned) grid_x, (unsigned) A.n_pairs), NW * 32, smem, stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
}

template <bool L2_EF, int LUT_MODE>
static void dispatch_mg_nw(const mg_args & A, int nw, int dev, cudaStream_t stream) {
    if (nw == 1)      launch_mg_impl<L2_EF, LUT_MODE, 1>(A, dev, stream);
    else if (nw == 2) launch_mg_impl<L2_EF, LUT_MODE, 2>(A, dev, stream);
    else              launch_mg_impl<L2_EF, LUT_MODE, 4>(A, dev, stream);
}

template <bool L2_EF>
static void dispatch_mg_lut(const mg_args & A, int lut, int nw, int dev, cudaStream_t stream) {
    if (lut == 3)      dispatch_mg_nw<L2_EF, 3>(A, nw, dev, stream);
    else if (lut == 2) dispatch_mg_nw<L2_EF, 2>(A, nw, dev, stream);
    else               dispatch_mg_nw<L2_EF, 1>(A, nw, dev, stream);
}

} // namespace ai65_qwen4_mg

int ggml_cuda_try_fuse_ai65_qwen4_moeglu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph * cgraph,
        int i,
        ai65_qwen4_moeglu_is_local_fn is_local) {
    if (!ggml_cuda_ai65_qwen4_moeglu_enabled() || cgraph == nullptr || i < 0 || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * n0  = cgraph->nodes[i];
    ggml_tensor * n1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[0] == nullptr || glu->src[1] == nullptr) {
        return 0;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return 0;
    }
    ggml_tensor * gate_n = glu->src[0];
    ggml_tensor * up_n   = glu->src[1];
    if (!((gate_n == n0 && up_n == n1) || (gate_n == n1 && up_n == n0))) {
        return 0;
    }
    const ggml_tensor * w_gate = gate_n->src[0];
    const ggml_tensor * w_up   = up_n->src[0];
    const ggml_tensor * x      = gate_n->src[1];
    const ggml_tensor * ids    = gate_n->src[2];
    if (!w_gate || !w_up || !x || !ids || up_n->src[1] != x || up_n->src[2] != ids) {
        return 0;
    }
    if (w_gate->type != GGML_TYPE_AI65NL || w_up->type != GGML_TYPE_AI65NL) {
        return 0;
    }
    const int64_t K        = w_gate->ne[0];
    const int64_t M        = w_gate->ne[1];
    const int64_t n_expert = w_gate->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t ne11     = x->ne[1];
    const size_t  row_b    = ggml_row_size(GGML_TYPE_AI65NL, K);
    auto w_dense_ok = [&](const ggml_tensor * w) -> bool {
        return w->ne[0] == K && w->ne[1] == M && w->ne[2] == n_expert && w->ne[3] == 1 &&
               w->nb[0] == ggml_type_size(GGML_TYPE_AI65NL) && w->nb[1] == row_b &&
               w->nb[2] >= row_b * (size_t) M && (w->nb[2] % 16) == 0;
    };
    if (K <= 0 || (K & 127) != 0 || M <= 0 || (M & 15) != 0 || n_expert <= 0 ||
            !w_dense_ok(w_gate) || !w_dense_ok(w_up) ||
            n_tok < 1 || n_tok > 8 || n_used < 1 || n_used * n_tok > 64 ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[0] != K || x->ne[2] != n_tok || x->ne[3] != 1 || (ne11 != 1 && ne11 != n_used) ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] != M || glu->ne[1] != n_used || glu->ne[2] != n_tok || glu->ne[3] != 1) {
        return 0;
    }
    if ((n0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (n1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] == gate_n || nd->src[s] == up_n) {
                return 0;
            }
        }
    }
    if (ctx == nullptr) {
        return 2;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_HOPPER ||
            !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (is_local && (!is_local(*ctx, w_gate) || !is_local(*ctx, w_up) ||
                     !is_local(*ctx, x) || !is_local(*ctx, ids) || !is_local(*ctx, glu))) {
        return 0;
    }
    if (((uintptr_t) w_gate->data % 16) != 0 || ((uintptr_t) w_up->data % 16) != 0) {
        return 0;
    }
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
        const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    if (overlaps(glu, x) || overlaps(glu, ids)) {
        return 0;
    }

    cudaStream_t stream = ctx->stream();
    const int n_rows = (int) (ne11 * n_tok);
    ggml_cuda_pool_alloc<int8_t> q_buf(ctx->pool(), (size_t) n_rows * (size_t) K);
    ggml_cuda_pool_alloc<float>  s_buf(ctx->pool(), (size_t) n_rows * (size_t) (K >> 7));
    ai65_qwen4_mg::launch_mg_act_s128(reinterpret_cast<const float *>(x->data), q_buf.get(), s_buf.get(), (int) K, n_rows, stream);

    ai65_qwen4_mg::mg_args A{};
    A.w_gate   = reinterpret_cast<const uint8_t *>(w_gate->data);
    A.w_up     = reinterpret_cast<const uint8_t *>(w_up->data);
    A.g_nb2    = (int64_t) w_gate->nb[2];
    A.u_nb2    = (int64_t) w_up->nb[2];
    A.ids      = reinterpret_cast<const char *>(ids->data);
    A.ids_nb0  = (int64_t) ids->nb[0];
    A.ids_nb1  = (int64_t) ids->nb[1];
    A.Xq       = q_buf.get();
    A.Xs       = s_buf.get();
    A.Y        = reinterpret_cast<float *>(glu->data);
    A.ldy      = M;
    A.n_slabs  = (int) (M / 16);
    A.K        = (int) K;
    A.n_used   = (int) n_used;
    A.n_pairs  = (int) (n_used * n_tok);
    A.ne11     = (int) ne11;
    A.n_expert = (int) n_expert;

    const bool l2_ef   = ai65_qwen4_mg::mg_l2_ef();
    const int  lut_env = ai65_qwen4_mg::mg_lut_mode();
    const int  lut     = (lut_env != 0) ? lut_env : ((K <= 1024) ? 1 : 2);
    const int  nw_env  = ai65_qwen4_mg::mg_nw_override();
    const int  gx4     = (A.n_slabs + 3) / 4;
    const int  nw      = (nw_env != 0) ? nw_env : ((gx4 * A.n_pairs < 328) ? 2 : 4);

    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set()) {
        GGML_LOG_WARN("[AI65NL-MOE-GLU] active (fused gate+up+SwiGLU D=3, K=%lld M=%lld n_used=%lld lut=%d nw=%d l2=%d)\n",
            (long long) K, (long long) M, (long long) n_used, lut, nw, l2_ef ? 1 : 0);
    }

    if (l2_ef) ai65_qwen4_mg::dispatch_mg_lut<true >(A, lut, nw, ctx->device, stream);
    else       ai65_qwen4_mg::dispatch_mg_lut<false>(A, lut, nw, ctx->device, stream);

    g_ai65_qwen4_moeglu_launches.fetch_add(1, std::memory_order_relaxed);
    return 2;
}

#else

int ggml_cuda_try_fuse_ai65_qwen4_moeglu(
        ggml_backend_cuda_context *,
        const ggml_cgraph *,
        int,
        ai65_qwen4_moeglu_is_local_fn) {
    return 0;
}

#endif
