// NEONKERN-AI65: sm_80/sm_86 int8 tensor-core AI65NL (6.625 bpw, type 131) MoE decode/verify kernels.
//
// Design:
// - Weights stay in native GGML_TYPE_AI65NL mirrored 64B-aligned unit layout (1,696 B per 16-row x 128-K unit).
// - Each 128-element unit executes 4x full-rate mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with single INT32
//   accumulation (MAGIC_I2F 0x4B400000 exact conversion; only 4 FP32 FMAs per 128 weights vs 16 for Q8_0).
// - Fused Inkling MoE (T = 1..8, K = 2304, F = 1152, n_used = 8):
//   * k_nk_ai65_xq: WHT256 + per-128 INT8 quantize P.x -> P.xq in IMMA B-fragment order (zero extra VRAM).
//   * k_nk_ai65_gu: grid (9 = F/128, T*8), 8 warps/CTA (256 thr, 2 CTAs/SM = 16 warps/SM). Each warp owns 1 gate slab
//     + 1 up slab (interleaved u=0..17, loading Xq/Xs ONCE for both gate & up!), streaming 36 continuous units through
//     a private 3-stage cp.async.cg + L2::evict_first ring (wait_group 2 -> 2 full stages in flight per warp, ZERO
//     split-K barriers). Reuses ring SMEM for act_s[8][128], computes optional s_gu + SITU in registers, then runs
//     in-CTA FWHT128 + per-128 INT8 quantize directly into P.act in IMMA B-fragment order.
//   * k_nk_ai65_dn: grid (18 or 36, T*8), 4 warps/CTA (128 thr, 4 CTAs/SM = 16 warps/SM). Each warp streams 1 or 2
//     full 16-row slabs (9 or 18 continuous units) through a private 3-stage cp.async.cg + L2::evict_first ring with
//     ZERO loop/epilogue barriers, fusing optional s_dn -> P.e_out.
// - Generalized standalone MUL_MAT_ID (n_used * n_tok <= 64):
//   * In-CTA warp-ballot routing (zero ids_helper, zero zero_skipped launch), handles arbitrary K % 128 == 0,
//     M % 16 == 0, ne11 in {1, n_used}, arbitrary ids strides, duplicate experts, and negative/OOB skipped ids.

#include "nk-ai65-moe-tc.cuh"
#include "ai4.cuh"
#include "../ggml-ai65nl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static int nk_ai65_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

bool ggml_cuda_nk_ai65_tc_enabled() {
    static const bool on = [] {
        const bool master = nk_ai65_env_int("GGML_CUDA_AI65NL", 1) != 0;
        const bool moe_tc = nk_ai65_env_int("GGML_CUDA_AI65NL_MOE_TC", 1) != 0;
        return master && moe_tc;
    }();
    return on;
}

static bool nk_ai65_tc_l2_ef() {
    static const bool on = nk_ai65_env_int("GGML_CUDA_AI65NL_MOE_TC_L2", 1) != 0;
    return on;
}

// 0 = auto (LUT=1 __ldg when K <= 1024, LUT=2 SMEM when K > 1024),
// 1 = force __ldg (0 SMEM LUT, 0 CTA barrier in id_tc),
// 2 = force 4 KB SMEM LUT,
// 3 = force 64 B register fold (SHFL.IDX, 0 SMEM LUT, 0 L1 LUT).
static int nk_ai65_tc_lut_mode() {
    static const int v = std::max(0, std::min(3, nk_ai65_env_int("GGML_CUDA_AI65NL_MOE_TC_LUT", 0)));
    return v;
}

// Warps/CTA override for standalone k_nk_ai65_id_tc (0 = auto: 2 when gx4 * n_pairs < 328, else 4; 1/2/4 = force).
static int nk_ai65_tc_nw() {
    static const int v = nk_ai65_env_int("GGML_CUDA_AI65NL_MOE_TC_NW", 0);
    return (v == 1 || v == 2 || v == 4) ? v : 0;
}

// Slabs per warp in k_nk_ai65_dn & standalone k_ai65nl_moe_id_tc (1 or 2; default 1 = grid_x=36, eliminates dn wave cliff)
static int nk_ai65_tc_spw() {
    static const int v = (nk_ai65_env_int("GGML_CUDA_AI65NL_MOE_TC_SPW", 1) == 2) ? 2 : 1;
    return v;
}

// Gate/Up kernel variant: 0 = auto (T=1 -> 3-kernel D=3, T>=2 -> SK3 D=3 grid_x=36 + L2 FWHT128),
// 1 = force 3-kernel D=3 (grid_x=9), 2 = force SK3 D=3 (grid_x=36 + L2 FWHT128)
static int nk_ai65_tc_gu_mode() {
    static const int v = std::max(0, std::min(2, nk_ai65_env_int("GGML_CUDA_AI65NL_MOE_TC_GU", 0)));
    return v;
}

static bool nk_ai65_tc_trace() {
    static const bool on = nk_ai65_env_int("GGML_CUDA_NK_TRACE", 0) != 0;
    return on;
}

static std::atomic<int64_t> g_nk_ai65_tc_launches{0};
static std::atomic<int64_t> g_nk_ai65_id_tc_launches{0};

int64_t ggml_cuda_nk_ai65_tc_count() {
    return g_nk_ai65_tc_launches.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_nk_ai65_id_tc_count() {
    return g_nk_ai65_id_tc_launches.load(std::memory_order_relaxed);
}

bool ggml_cuda_nk_ai65_tc_supported(int cc, int64_t K, int64_t F, int64_t n_used) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(cc); GGML_UNUSED(K); GGML_UNUSED(F); GGML_UNUSED(n_used);
    return false;
#else
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER &&
           K > 0 && (K % 256) == 0 && F > 0 && (F % 128) == 0 && n_used > 0 && n_used <= 8;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace nk_ai65_tc {

constexpr int NK_K          = 2304;
constexpr int NK_F          = 1152;
constexpr int NK_NUSED      = 8;
constexpr int NK_NU_K       = NK_K / 128;          // 18 units
constexpr int NK_NU_F       = NK_F / 128;          // 9 units
constexpr int NK_UNIT_BYTES = AI65NL_UNIT_BYTES;   // 1696 B

constexpr int NK_NW_GU      = 8; // 8 warps = 128 features = 1 WHT128 block; D=3 -> 2 CTAs/SM (16 warps/SM, T=1 3-kernel)
constexpr int NK_NW_GU_SK3  = 6; // 6 warps = 2 slab-pairs x 3 K-splits (grid_x=36); D=3 -> 3 CTAs/SM (18 warps/SM, LUT=1)
constexpr int NK_NW_DN      = 4; // 4 warps = 64 (SPW=1) or 128 (SPW=2) rows; D=3 -> 4 CTAs/SM (16 warps/SM)
constexpr int NK_D          = 3; // 3-stage private per-warp cp.async ring (wait_group 2 -> 2 units in flight/warp)

// Exact signed-int-to-float via 1.5 * 2^23 binade bias (max |dot128| = 128*127*127 = 2,064,512 < 2^22).
constexpr int   NK_MAGIC_I2F = 0x4B400000;
constexpr float NK_MAGIC_SUB = 12582912.0f;

// Byte offset per token inside P.act for L2-resident FP16 SITU scratch (non-overlapping with act_qs/act_d and P.xq).
constexpr int NK_SITU_OFF_PER_T = 13056; // >= 10368 (act_q8) + 2592 (x_q8) = 12960, 256B-aligned

// Verify P.act and P.xq regions allocated by ggml_cuda_nvfp4moe_xq_slot fit AI65NL split-SOA + FP16 SITU with headroom.
static_assert(NK_NUSED * NK_F + NK_NUSED * NK_NU_F * (int) sizeof(float) <= NK_NUSED * (NK_F / 32) * (int) sizeof(block_q8_1),
              "NK_AI65_TC act split-SOA must fit inside act q8_1 slot");
static_assert(NK_K + NK_NU_K * (int) sizeof(float) <= (NK_K / 32) * (int) sizeof(block_q8_1),
              "NK_AI65_TC xq split-SOA must fit inside x q8_1 slot");
static_assert((NK_NUSED * NK_F) % 16 == 0 && (NK_K) % 16 == 0, "NK_AI65_TC split-SOA 16B alignment");
static_assert(NK_SITU_OFF_PER_T >= NK_NUSED * (NK_F / 32) * (int) sizeof(block_q8_1) + (NK_K / 32) * (int) sizeof(block_q8_1),
              "NK_AI65_TC FP16 SITU scratch must start after P.xq");
static_assert(NK_SITU_OFF_PER_T + NK_NUSED * NK_F * (int) sizeof(half) <= NK_NUSED * NK_F * (int) sizeof(float),
              "NK_AI65_TC FP16 SITU scratch must fit inside P.act");

// Dynamic shared memory sizes (multiples of 128 B):
template <int LUT_MODE>
constexpr size_t nk_smem_gu() {
    return ((((LUT_MODE == 2) ? 4096u : 0u) + NK_NW_GU * NK_D * NK_UNIT_BYTES + 32u + 127u) & ~size_t(127));
}

template <int LUT_MODE>
constexpr size_t nk_smem_gu_sk3() {
    return ((((LUT_MODE == 2) ? 4096u : 0u) + NK_NW_GU_SK3 * NK_D * NK_UNIT_BYTES + 32u + 127u) & ~size_t(127));
}

template <int LUT_MODE>
constexpr size_t nk_smem_dn() {
    return ((((LUT_MODE == 2) ? 4096u : 0u) + NK_NW_DN * NK_D * NK_UNIT_BYTES + 32u + 127u) & ~size_t(127));
}

template <int LUT_MODE, int NW>
constexpr size_t nk_smem_id() {
    constexpr size_t lut_b   = (LUT_MODE == 2) ? 4096u : 0u;
    constexpr size_t slots_b = (LUT_MODE == 2) ? 32u : (size_t(NW) * 32u);
    return ((lut_b + size_t(NW) * NK_D * NK_UNIT_BYTES + slots_b + 127u) & ~size_t(127));
}

static_assert(nk_smem_gu<2>() * 2 <= 101376, "NK_AI65_TC gu D=3 must fit 2 CTAs/SM on sm_86");
static_assert(nk_smem_gu_sk3<1>() * 3 <= 101376, "NK_AI65_TC gu_sk3 D=3 LUT=1 must fit 3 CTAs/SM on sm_86");
static_assert(nk_smem_gu_sk3<2>() * 2 <= 101376, "NK_AI65_TC gu_sk3 D=3 LUT=2 must fit 2 CTAs/SM on sm_86");
static_assert(nk_smem_dn<2>() * 4 <= 101376, "NK_AI65_TC dn D=3 must fit 4 CTAs/SM on sm_86");
static_assert(nk_smem_id<1, 1>() * 16 <= 101376, "NK_AI65_TC id LUT=1 NW=1 must fit 16 CTAs/SM on sm_86");
static_assert(nk_smem_id<2, 1>() * 11 <= 101376, "NK_AI65_TC id LUT=2 NW=1 must fit 11 CTAs/SM on sm_86");
static_assert(nk_smem_id<1, 2>() * 8  <= 101376, "NK_AI65_TC id LUT=1 NW=2 must fit 8 CTAs/SM on sm_86");
static_assert(nk_smem_id<2, 2>() * 7  <= 101376, "NK_AI65_TC id LUT=2 NW=2 must fit 7 CTAs/SM on sm_86");
static_assert(nk_smem_id<1, 4>() * 4  <= 101376, "NK_AI65_TC id LUT=1 NW=4 must fit 4 CTAs/SM on sm_86");
static_assert(nk_smem_id<2, 4>() * 4  <= 101376, "NK_AI65_TC id LUT=2 NW=4 must fit 4 CTAs/SM on sm_86");
static_assert(NK_NW_GU * NK_D * NK_UNIT_BYTES >= 8 * 128 * sizeof(float), "gu D=3 ring must cover act_s[8][128]");
static_assert(NK_NW_GU_SK3 * NK_D * NK_UNIT_BYTES >= 2 * 3 * 2 * 128 * sizeof(float), "gu_sk3 D=3 ring must cover red[2][3][2][128]");

static __device__ __align__(16) const uint16_t d_nk_ai65_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

static __device__ __align__(16) const uint16_t d_nk_ai65_rmag_s8[32] = {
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

static inline size_t nk_situ_off_bytes(int T, int n_used, int K, int F) {
    const size_t act_q8 = (size_t) T * (size_t) n_used * (size_t) (F / QK8_1) * sizeof(block_q8_1);
    const size_t x_q8   = (size_t) T * (size_t) (K / QK8_1) * sizeof(block_q8_1);
    return (act_q8 + x_q8 + 255u) & ~size_t(255u);
}

static __device__ __forceinline__ float nk_situ(const float gv, const float uv, const ink_situ_params & p) {
    const float a1 = p.ga_s * gv + p.ga_b;
    const float a2 = tanhf(a1);
    const float a3 = p.gb_s * a2 + p.gb_b;
    const float sg = 1.0f / (1.0f + expf(-gv));
    const float a4 = p.sig_first ? sg * a3 : a3 * sg;
    const float u1 = p.ua_s * uv + p.ua_b;
    const float u2 = tanhf(u1);
    const float u3 = p.ub_s * u2 + p.ub_b;
    return p.act_first ? a4 * u3 : u3 * a4;
}

static __device__ __forceinline__ uint64_t nk_l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ void nk_cp16(const uint32_t dst_s, const void * src, const uint64_t policy) {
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

static __device__ __forceinline__ void nk_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void nk_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
    __syncwarp();
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ void nk_issue_unit_warp(
        const uint32_t dst_s, const uint8_t * src, const int lane, const uint64_t policy) {
    // 1696 B = 106 x 16 B -> 3 full warp iterations (96) + 10 lanes on iteration 3
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = i * 32 + lane;
        nk_cp16<L2_EF>(dst_s + (uint32_t) (idx * 16), src + idx * 16, policy);
    }
    if (lane < 10) {
        const int idx = 96 + lane;
        nk_cp16<L2_EF>(dst_s + (uint32_t) (idx * 16), src + idx * 16, policy);
    }
    nk_commit();
}

static __device__ __forceinline__ uint32_t nk_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask4 = add4 * 255u;
    return (p0123 ^ mask4) + add4;
}

template <int LUT_MODE>
static __device__ __forceinline__ uint32_t nk_decode_2pairs(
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
        const uint32_t p01 = static_cast<uint32_t>(__ldg(d_nk_ai65_pair_lut_u16 + u0));
        const uint32_t p23 = static_cast<uint32_t>(__ldg(d_nk_ai65_pair_lut_u16 + u1));
        p0123 = __byte_perm(p01, p23, 0x5410u);
    }
    return nk_apply_sign_4x_s8(p0123, bits26);
}

struct nk_j_offs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ nk_j_offs nk_make_j_offs(int jh, int g, int t) {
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
static __device__ __forceinline__ void nk_decode_a_frag(
        const uint32_t * __restrict__ sw_half,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        const nk_j_offs & jo,
        uint32_t (&a)[4]) {
    a[0] = nk_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = nk_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = nk_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = nk_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

static __device__ __forceinline__ void nk_mma_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int magic = NK_MAGIC_I2F;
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

static __device__ __forceinline__ void nk_mma_acc(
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
static __device__ __forceinline__ void nk_unit_mma(
        const uint8_t  * __restrict__ unit_s,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        const nk_j_offs & jo0,
        const nk_j_offs & jo1,
        const int u_odd,
        const int g,
        const uint4 x0,
        const uint4 x1,
        const float dx0,
        const float dx1,
        float (&acc)[4]) {
    const half     * sd    = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
    const uint32_t * sw_h0 = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
    const uint32_t * sw_h1 = sw_h0 + 13 * 16;

    const float d0 = __half2float(sd[g]);
    const float d1 = __half2float(sd[g + 8]);

    uint32_t a[4];
    int p[4];

    nk_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a);
    nk_mma_magic(p, a, x0.x, x0.y);

    nk_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a);
    nk_mma_acc(p, a, x0.z, x0.w);

    nk_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a);
    nk_mma_acc(p, a, x1.x, x1.y);

    nk_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a);
    nk_mma_acc(p, a, x1.z, x1.w);

    acc[0] = __fmaf_rn(__int_as_float(p[0]) - NK_MAGIC_SUB, d0 * dx0, acc[0]);
    acc[1] = __fmaf_rn(__int_as_float(p[1]) - NK_MAGIC_SUB, d0 * dx1, acc[1]);
    acc[2] = __fmaf_rn(__int_as_float(p[2]) - NK_MAGIC_SUB, d1 * dx0, acc[2]);
    acc[3] = __fmaf_rn(__int_as_float(p[3]) - NK_MAGIC_SUB, d1 * dx1, acc[3]);
}

static __device__ __forceinline__ uint32_t nk_pack4_s8(const float * v, const float inv_s) {
    uint32_t w = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        int qi = __float2int_rn(v[b] * inv_s);
        qi = max(-127, min(127, qi));
        w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
    }
    return w;
}

static __device__ __forceinline__ float4 nk_load_f4(const float * p, const bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

// Quantize P.x [T][P.K] (stride P.x_s2) via WHT256 + per-128 INT8 -> split-SOA P.xq (xq_qs + xq_d) in IMMA order.
// Grid: T * (P.K >> 8) blocks (1 warp/CTA).
static __global__ void __launch_bounds__(32) k_nk_ai65_xq(const nvfp4moe_params P) {
    const int g_warp  = (int) blockIdx.x;
    const int nblocks = P.K >> 8;
    const int nu_k    = P.K >> 7;
    if (g_warp >= P.T * nblocks) {
        return;
    }
    const int lane = (int) threadIdx.x;
    const int tok  = g_warp / nblocks;
    const int blk  = g_warp - tok * nblocks;

    const float * row_x = P.x + (int64_t) tok * P.x_s2 + (int64_t) blk * 256;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_x) & 15u) == 0u);
    const float4 f0 = nk_load_f4(row_x + lane * 8,     aligned16);
    const float4 f1 = nk_load_f4(row_x + lane * 8 + 4, aligned16);

    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase = (lane & 3) << 3;
    constexpr float nrm = 0.0625f; // 1 / sqrt(256)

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

    // Independent 16-lane half-warp amax reduction -> units 2*blk and 2*blk + 1.
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    int8_t * xq_qs = reinterpret_cast<int8_t *>(P.xq);
    float  * xq_d  = reinterpret_cast<float *>(xq_qs + (int64_t) P.T * P.K);

    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    if (hl == 0) {
        xq_d[(int64_t) tok * nu_k + u] = amax * (1.0f / 127.0f);
    }

    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = nk_pack4_s8(v + 0, inv_s);
    const uint32_t w1 = nk_pack4_s8(v + 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(xq_qs + (int64_t) tok * P.K + u * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

// Warp-level routing ballot over up to 64 slots (T * n_used <= 64, n_used in 1..8).
static __device__ __forceinline__ int nk_route_ballot(
        const nvfp4moe_params & P, const int lane, int & e_out, uint32_t & f0_out, uint32_t & f1_out, int & n0_out) {
    const int ns     = P.T * P.n_used;
    const int own    = (int) blockIdx.y;
    const int own_t  = (P.n_used == 8) ? (own >> 3) : (own / P.n_used);
    const int own_u  = (P.n_used == 8) ? (own & 7)  : (own - own_t * P.n_used);
    const int e      = P.ids[own_t * P.ids_s1 + own_u];
    e_out = e;
    if (e < 0) {
        return 0;
    }
    const int l0_t = (P.n_used == 8) ? (lane >> 3) : (lane / P.n_used);
    const int l0_u = (P.n_used == 8) ? (lane & 7)  : (lane - l0_t * P.n_used);
    const int l1   = lane + 32;
    const int l1_t = (P.n_used == 8) ? (l1 >> 3) : (l1 / P.n_used);
    const int l1_u = (P.n_used == 8) ? (l1 & 7)  : (l1 - l1_t * P.n_used);
    const int id0 = (lane < ns) ? P.ids[l0_t * P.ids_s1 + l0_u] : -1;
    const int id1 = (l1 < ns)   ? P.ids[l1_t * P.ids_s1 + l1_u] : -1;

    const uint32_t m0 = __ballot_sync(0xffffffffu, (lane < ns) && (id0 == e));
    const uint32_t m1 = (ns > 32) ? __ballot_sync(0xffffffffu, (lane + 32 < ns) && (id1 == e)) : 0u;

    const uint32_t prior0 = (own < 32) ? (m0 & ((1u << own) - 1u)) : m0;
    const uint32_t prior1 = (own < 32) ? 0u : (m1 & ((1u << (own - 32)) - 1u));
    const int before = __popc(prior0) + __popc(prior1);
    if ((before & 7) != 0) {
        return 0;
    }
    const uint32_t f0 = m0 & ~prior0;
    const uint32_t f1 = m1 & ~prior1;
    const int n0 = __popc(f0);
    f0_out = f0;
    f1_out = f1;
    n0_out = n0;
    return min(8, n0 + __popc(f1));
}

static __device__ __forceinline__ void nk_scatter_slots(
        int * s_slots, const uint32_t f0, const uint32_t f1, const int n0, const int lane) {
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

// Fused gate_up + optional s_gu + SITU + FWHT128 + per-128 INT8 act quant -> split-SOA P.act.
// Grid: (9 = F/128, T*8), 256 threads (8 warps), 2 CTAs/SM = 16 warps/SM on sm_86.
template <bool L2_EF, int LUT_MODE>
static __global__ void __launch_bounds__(NK_NW_GU * 32, 2) k_nk_ai65_gu(const nvfp4moe_params P) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int e, n0;
    uint32_t f0_m, f1_m;
    const int N = nk_route_ballot(P, lane, e, f0_m, f1_m, n0);
    if (N == 0) {
        return; // CTA-uniform, before any barrier
    }

    extern __shared__ __align__(16) uint8_t smem[];
    constexpr size_t LUT_BYTES = (LUT_MODE == 2) ? 4096u : 0u;
    uint16_t * const s_lut   = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring    = smem + LUT_BYTES;
    int      * const s_slots = reinterpret_cast<int *>(ring + NK_NW_GU * NK_D * NK_UNIT_BYTES);

    uint8_t  * const warp_ring   = ring + warp * (NK_D * NK_UNIT_BYTES);
    const uint32_t   warp_ring_s = (uint32_t) __cvta_generic_to_shared(warp_ring);
    const uint64_t   policy      = L2_EF ? nk_l2_evict_first() : 0ull;

    const int nu_k    = P.K >> 7;
    const int nu_f    = P.F >> 7;
    const int slab_gu = nu_k * NK_UNIT_BYTES;
    const int slab_g  = (int) blockIdx.x * NK_NW_GU + warp;
    const uint8_t * const wg = reinterpret_cast<const uint8_t *>(P.w_gu) +
                               (int64_t) e * P.gu_nb2 + (int64_t) slab_g * slab_gu;
    const uint8_t * const wu = wg + (int64_t) (P.F / 16) * slab_gu;

    // Prologue: immediately stream gate[0] and up[0] while scattering s_slots and loading s_lut!
    nk_issue_unit_warp<L2_EF>(warp_ring_s + 0 * NK_UNIT_BYTES, wg, lane, policy);
    nk_issue_unit_warp<L2_EF>(warp_ring_s + 1 * NK_UNIT_BYTES, wu, lane, policy);

    if (warp == 0) {
        nk_scatter_slots(s_slots, f0_m, f1_m, n0, lane);
    }
    if constexpr (LUT_MODE == 2) {
        reinterpret_cast<uint4 *>(s_lut)[tid] = reinterpret_cast<const uint4 *>(d_nk_ai65_pair_lut_u16)[tid];
    }
    const float scale = P.s_gu ? P.s_gu[e] : 1.0f;
    __syncthreads();

    const uint32_t r_mag = (LUT_MODE == 3) ? static_cast<uint32_t>(d_nk_ai65_rmag_s8[lane]) : 0u;

    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int tok_g  = (g < N)         ? (s_slots[g]         / P.n_used) : -1;
    const int tok_c0 = (2 * t < N)     ? (s_slots[2 * t]     / P.n_used) : -1;
    const int tok_c1 = (2 * t + 1 < N) ? (s_slots[2 * t + 1] / P.n_used) : -1;

    const int8_t * const xq_qs = reinterpret_cast<const int8_t *>(P.xq);
    const float  * const xq_d  = reinterpret_cast<const float *>(xq_qs + (int64_t) P.T * P.K);

    const int8_t * const xq_qs_g = (tok_g  >= 0) ? (xq_qs + (int64_t) tok_g  * P.K  + t * 32) : nullptr;
    const float  * const xq_d_c0 = (tok_c0 >= 0) ? (xq_d  + (int64_t) tok_c0 * nu_k)         : nullptr;
    const float  * const xq_d_c1 = (tok_c1 >= 0) ? (xq_d  + (int64_t) tok_c1 * nu_k)         : nullptr;

    const nk_j_offs jo0 = nk_make_j_offs(0, g, t);
    const nk_j_offs jo1 = nk_make_j_offs(1, g, t);

    float g_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    int buf_g = 0;
    int buf_u = 1;
    int buf_n = 2;

#pragma unroll 1
    for (int u = 0; u < nu_k; ++u) {
        // Load Xq/Xs ONCE for unit u and reuse in registers for BOTH gate[u] and up[u]!
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (xq_qs_g) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xq_qs_g + u * 128);
            x0 = __ldg(xp);
            x1 = __ldg(xp + 1);
        }
        const float dx0 = xq_d_c0 ? __ldg(xq_d_c0 + u) : 0.0f;
        const float dx1 = xq_d_c1 ? __ldg(xq_d_c1 + u) : 0.0f;
        const int u_odd = u & 1;

        // Gate step (st = 2*u)
        if (u + 1 < nu_k) {
            nk_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_n * NK_UNIT_BYTES),
                                      wg + (u + 1) * NK_UNIT_BYTES, lane, policy);
            nk_wait<2>();
        } else {
            nk_wait<1>();
        }
        nk_unit_mma<LUT_MODE>(warp_ring + buf_g * NK_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u_odd, g, x0, x1, dx0, dx1, g_acc);

        // Up step (st = 2*u + 1)
        if (u + 1 < nu_k) {
            nk_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_g * NK_UNIT_BYTES),
                                      wu + (u + 1) * NK_UNIT_BYTES, lane, policy);
            nk_wait<2>();
        } else {
            nk_wait<0>();
        }
        nk_unit_mma<LUT_MODE>(warp_ring + buf_u * NK_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u_odd, g, x0, x1, dx0, dx1, u_acc);

        // Rotate 3-stage buffer indices: next gate is in buf_n, next up is in buf_g, free slot is buf_u
        const int prev_u = buf_u;
        buf_u = buf_g;
        buf_g = buf_n;
        buf_n = prev_u;
    }

    // All warps completed wait_group<0>(); sync before reusing ring as act_s[8][128].
    __syncthreads();
    float * const act_s = reinterpret_cast<float *>(ring);

    if (P.s_gu) {
        g_acc[0] *= scale; g_acc[1] *= scale; g_acc[2] *= scale; g_acc[3] *= scale;
        u_acc[0] *= scale; u_acc[1] *= scale; u_acc[2] *= scale; u_acc[3] *= scale;
    }
    const int fbase = warp * 16;
    if (2 * t < N) {
        act_s[(2 * t) * 128 + fbase + g]     = nk_situ(g_acc[0], u_acc[0], P.situ);
        act_s[(2 * t) * 128 + fbase + g + 8] = nk_situ(g_acc[2], u_acc[2], P.situ);
    }
    if (2 * t + 1 < N) {
        act_s[(2 * t + 1) * 128 + fbase + g]     = nk_situ(g_acc[1], u_acc[1], P.situ);
        act_s[(2 * t + 1) * 128 + fbase + g + 8] = nk_situ(g_acc[3], u_acc[3], P.situ);
    }
    __syncthreads();

    // Warp-uniform in-register FWHT128 + per-128 INT8 quantize directly into split-SOA P.act!
    if (warp < ((N + 1) >> 1)) {
        const int hw = tid >> 4; // 0..7
        const int hl = tid & 15; // 0..15
        const int c  = (hw < N) ? hw : 0;

        const float4 f0 = *reinterpret_cast<const float4 *>(act_s + c * 128 + hl * 8);
        const float4 f1 = *reinterpret_cast<const float4 *>(act_s + c * 128 + hl * 8 + 4);

        const uint32_t sw = ai4_dev_sign_bits[hl >> 2];
        const int sbase = (hl & 3) << 3;
        constexpr float nrm = 0.08838834764831845f; // 1 / sqrt(128)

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

        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t w0 = nk_pack4_s8(v + 0, inv_s);
        const uint32_t w1 = nk_pack4_s8(v + 4, inv_s);

        if (hw < N) {
            const int slot = s_slots[hw];
            int8_t * act_qs = reinterpret_cast<int8_t *>(P.act);
            float  * act_d  = reinterpret_cast<float *>(act_qs + (int64_t) P.T * P.n_used * P.F);
            if (hl == 0) {
                act_d[(int64_t) slot * nu_f + (int) blockIdx.x] = amax * (1.0f / 127.0f);
            }
            const int j  = hl >> 2;
            const int h  = (hl >> 1) & 1;
            const int t0 = (hl & 1) * 2;
            const int t1 = t0 + 1;
            uint32_t * out_u32 = reinterpret_cast<uint32_t *>(act_qs + (int64_t) slot * P.F + (int) blockIdx.x * 128);
            out_u32[t0 * 8 + j * 2 + h] = w0;
            out_u32[t1 * 8 + j * 2 + h] = w1;
        }
    }
}

// Fused down + optional s_dn -> P.e_out.
// Grid: (144 / (4 * SPW), T*8), 128 threads (4 warps), 4 CTAs/SM = 16 warps/SM on sm_86.
// Zero loop/epilogue barriers!
template <bool L2_EF, int LUT_MODE, int SPW>
static __global__ void __launch_bounds__(NK_NW_DN * 32, 4) k_nk_ai65_dn(const nvfp4moe_params P) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int e, n0;
    uint32_t f0_m, f1_m;
    const int N = nk_route_ballot(P, lane, e, f0_m, f1_m, n0);
    if (N == 0) {
        return; // CTA-uniform, before any barrier
    }

    extern __shared__ __align__(16) uint8_t smem[];
    constexpr size_t LUT_BYTES = (LUT_MODE == 2) ? 4096u : 0u;
    uint16_t * const s_lut   = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring    = smem + LUT_BYTES;
    int      * const s_slots = reinterpret_cast<int *>(ring + NK_NW_DN * NK_D * NK_UNIT_BYTES);

    uint8_t  * const warp_ring   = ring + warp * (NK_D * NK_UNIT_BYTES);
    const uint32_t   warp_ring_s = (uint32_t) __cvta_generic_to_shared(warp_ring);
    const uint64_t   policy      = L2_EF ? nk_l2_evict_first() : 0ull;

    const int nu_f    = P.F >> 7;
    const int slab_dn = nu_f * NK_UNIT_BYTES;
    const int total_steps = SPW * nu_f;
    const int slab0 = ((int) blockIdx.x * NK_NW_DN + warp) * SPW;
    const uint8_t * const wd = reinterpret_cast<const uint8_t *>(P.w_dn) +
                               (int64_t) e * P.dn_nb2 + (int64_t) slab0 * slab_dn;

    // Prologue: stream first 2 units immediately while scattering s_slots and loading s_lut!
    nk_issue_unit_warp<L2_EF>(warp_ring_s + 0 * NK_UNIT_BYTES, wd + 0 * NK_UNIT_BYTES, lane, policy);
    if (total_steps > 1) {
        nk_issue_unit_warp<L2_EF>(warp_ring_s + 1 * NK_UNIT_BYTES, wd + 1 * NK_UNIT_BYTES, lane, policy);
    }

    if (warp == 0) {
        nk_scatter_slots(s_slots, f0_m, f1_m, n0, lane);
    }
    if constexpr (LUT_MODE == 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * (NK_NW_DN * 32) + tid;
            reinterpret_cast<uint4 *>(s_lut)[idx] = reinterpret_cast<const uint4 *>(d_nk_ai65_pair_lut_u16)[idx];
        }
    }
    const float scale = P.s_dn ? P.s_dn[e] : 1.0f;
    __syncthreads();

    const uint32_t r_mag = (LUT_MODE == 3) ? static_cast<uint32_t>(d_nk_ai65_rmag_s8[lane]) : 0u;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int slot_g  = (g < N)         ? s_slots[g]         : -1;
    const int slot_c0 = (2 * t < N)     ? s_slots[2 * t]     : -1;
    const int slot_c1 = (2 * t + 1 < N) ? s_slots[2 * t + 1] : -1;

    const int8_t * const act_qs = reinterpret_cast<const int8_t *>(P.act);
    const float  * const act_d  = reinterpret_cast<const float *>(act_qs + (int64_t) P.T * P.n_used * P.F);

    const int8_t * const act_qs_g = (slot_g  >= 0) ? (act_qs + (int64_t) slot_g  * P.F  + t * 32) : nullptr;
    const float  * const act_d_c0 = (slot_c0 >= 0) ? (act_d  + (int64_t) slot_c0 * nu_f)         : nullptr;
    const float  * const act_d_c1 = (slot_c1 >= 0) ? (act_d  + (int64_t) slot_c1 * nu_f)         : nullptr;

    const nk_j_offs jo0 = nk_make_j_offs(0, g, t);
    const nk_j_offs jo1 = nk_make_j_offs(1, g, t);

    int buf_cur = 0;
    int buf_nxt = 1;
    int buf_fre = 2;

#pragma unroll
    for (int sl = 0; sl < SPW; ++sl) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
        for (int u = 0; u < nu_f; ++u) {
            const int st = sl * nu_f + u;
            if (st + 2 < total_steps) {
                nk_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_fre * NK_UNIT_BYTES),
                                          wd + (st + 2) * NK_UNIT_BYTES, lane, policy);
                nk_wait<2>();
            } else if (st + 1 < total_steps) {
                nk_wait<1>();
            } else {
                nk_wait<0>();
            }

            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
            if (act_qs_g) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(act_qs_g + u * 128);
                x0 = __ldg(xp);
                x1 = __ldg(xp + 1);
            }
            const float dx0 = act_d_c0 ? __ldg(act_d_c0 + u) : 0.0f;
            const float dx1 = act_d_c1 ? __ldg(act_d_c1 + u) : 0.0f;

            nk_unit_mma<LUT_MODE>(warp_ring + buf_cur * NK_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u & 1, g, x0, x1, dx0, dx1, acc);

            const int prev_cur = buf_cur;
            buf_cur = buf_nxt;
            buf_nxt = buf_fre;
            buf_fre = prev_cur;
        }

        if (P.s_dn) {
            acc[0] *= scale; acc[1] *= scale; acc[2] *= scale; acc[3] *= scale;
        }
        const int r0 = (slab0 + sl) * 16 + g;
        const int r1 = r0 + 8;
        if (slot_c0 >= 0) {
            P.e_out[(int64_t) slot_c0 * P.K + r0] = acc[0];
            P.e_out[(int64_t) slot_c0 * P.K + r1] = acc[2];
        }
        if (slot_c1 >= 0) {
            P.e_out[(int64_t) slot_c1 * P.K + r0] = acc[1];
            P.e_out[(int64_t) slot_c1 * P.K + r1] = acc[3];
        }
    }
}

// =============================================================================
// V3 Fine-Grained D=3 Gate/Up (grid_x=36, 3-stage cp.async, 2 units in flight!)
// =============================================================================

// Fine-grained grid_x=36 gate_up + SITU -> L2 FP16 scratch inside P.act.
// 6 warps/CTA = 2 slab-pairs x 3 split-K warps (6 units/warp), D=3 ring (wait_group 2 -> 2 units in flight/warp).
// LUT=1 (__ldg): 30.5 KB SMEM -> 3 CTAs/SM = 18 warps/SM = 246 CTA slots/wave, <=104 regs, 0 spills!
// LUT=2 (SMEM):  34.6 KB SMEM -> 2 CTAs/SM = 12 warps/SM = 164 CTA slots/wave, 0 spills!
template <bool L2_EF, int LUT_MODE>
static __global__ void __launch_bounds__(NK_NW_GU_SK3 * 32, (LUT_MODE != 2) ? 3 : 2) k_nk_ai65_gu_sk3(const nvfp4moe_params P, const size_t situ_off) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int e, n0;
    uint32_t f0_m, f1_m;
    const int N = nk_route_ballot(P, lane, e, f0_m, f1_m, n0);
    if (N == 0) {
        return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    constexpr size_t LUT_BYTES = (LUT_MODE == 2) ? 4096u : 0u;
    uint16_t * const s_lut   = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring    = smem + LUT_BYTES;
    int      * const s_slots = reinterpret_cast<int *>(ring + NK_NW_GU_SK3 * NK_D * NK_UNIT_BYTES);

    uint8_t  * const warp_ring   = ring + warp * (NK_D * NK_UNIT_BYTES);
    const uint32_t   warp_ring_s = (uint32_t) __cvta_generic_to_shared(warp_ring);

    const int nu_k    = P.K >> 7;
    const int k_per   = nu_k / 3;
    const int slab_gu = nu_k * NK_UNIT_BYTES;
    const int sp = (warp >= 3) ? 1 : 0;   // 0..1 (2 slab-pairs = 32 rows per CTA)
    const int ks = warp - sp * 3;         // 0..2 (3 K-splits)
    const int u0 = ks * k_per;
    const int u1 = u0 + k_per;
    const int slab_g = (int) blockIdx.x * 2 + sp;
    const uint8_t * const wg = reinterpret_cast<const uint8_t *>(P.w_gu) +
                               (int64_t) e * P.gu_nb2 + (int64_t) slab_g * slab_gu;
    const uint8_t * const wu = wg + (int64_t) (P.F / 16) * slab_gu;

    {
        const uint64_t pol = L2_EF ? nk_l2_evict_first() : 0ull;
        nk_issue_unit_warp<L2_EF>(warp_ring_s + 0 * NK_UNIT_BYTES, wg + u0 * NK_UNIT_BYTES, lane, pol);
        nk_issue_unit_warp<L2_EF>(warp_ring_s + 1 * NK_UNIT_BYTES, wu + u0 * NK_UNIT_BYTES, lane, pol);
    }

    if (warp == 0) {
        nk_scatter_slots(s_slots, f0_m, f1_m, n0, lane);
    }
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 256; i += NK_NW_GU_SK3 * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_nk_ai65_pair_lut_u16)[i];
        }
    }
    __syncthreads();

    const uint32_t r_mag = (LUT_MODE == 3) ? static_cast<uint32_t>(d_nk_ai65_rmag_s8[lane]) : 0u;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int tok_g  = (g < N)         ? (s_slots[g]         / P.n_used) : -1;
    const int tok_c0 = (2 * t < N)     ? (s_slots[2 * t]     / P.n_used) : -1;
    const int tok_c1 = (2 * t + 1 < N) ? (s_slots[2 * t + 1] / P.n_used) : -1;

    const int8_t * const xq_qs = reinterpret_cast<const int8_t *>(P.xq);
    const float  * const xq_d  = reinterpret_cast<const float *>(xq_qs + (int64_t) P.T * P.K);

    const int8_t * const xq_qs_g = (tok_g  >= 0) ? (xq_qs + (int64_t) tok_g  * P.K  + t * 32) : nullptr;
    const float  * const xq_d_c0 = (tok_c0 >= 0) ? (xq_d  + (int64_t) tok_c0 * nu_k)         : nullptr;
    const float  * const xq_d_c1 = (tok_c1 >= 0) ? (xq_d  + (int64_t) tok_c1 * nu_k)         : nullptr;

    const nk_j_offs jo0 = nk_make_j_offs(0, g, t);
    const nk_j_offs jo1 = nk_make_j_offs(1, g, t);

    float g_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    int buf_g = 0;
    int buf_u = 1;
    int buf_n = 2;

#pragma unroll 1
    for (int u = u0; u < u1; ++u) {
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (xq_qs_g) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xq_qs_g + u * 128);
            x0 = __ldg(xp);
            x1 = __ldg(xp + 1);
        }
        const float dx0 = xq_d_c0 ? __ldg(xq_d_c0 + u) : 0.0f;
        const float dx1 = xq_d_c1 ? __ldg(xq_d_c1 + u) : 0.0f;
        const int u_odd = u & 1;

        // Gate step: issue next gate into buf_n so 2 units stay in flight!
        if (u + 1 < u1) {
            const uint64_t pol = L2_EF ? nk_l2_evict_first() : 0ull;
            nk_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_n * NK_UNIT_BYTES),
                                      wg + (u + 1) * NK_UNIT_BYTES, lane, pol);
            nk_wait<2>();
        } else {
            nk_wait<1>();
        }
        nk_unit_mma<LUT_MODE>(warp_ring + buf_g * NK_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u_odd, g, x0, x1, dx0, dx1, g_acc);

        // Up step: issue next up into buf_g (now consumed) so 2 units stay in flight!
        if (u + 1 < u1) {
            const uint64_t pol = L2_EF ? nk_l2_evict_first() : 0ull;
            nk_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_g * NK_UNIT_BYTES),
                                      wu + (u + 1) * NK_UNIT_BYTES, lane, pol);
            nk_wait<2>();
        } else {
            nk_wait<0>();
        }
        nk_unit_mma<LUT_MODE>(warp_ring + buf_u * NK_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u_odd, g, x0, x1, dx0, dx1, u_acc);

        const int prev_u = buf_u;
        buf_u = buf_g;
        buf_g = buf_n;
        buf_n = prev_u;
    }

    __syncthreads();
    // Reuse ring SMEM (30,528 B) as red[2 sp][3 ks][2 gu][8 col][16 row] = 6,144 B.
    float * const red = reinterpret_cast<float *>(ring);
    float * const r_g = red + ((sp * 3 + ks) * 2 + 0) * 128;
    float * const r_u = red + ((sp * 3 + ks) * 2 + 1) * 128;

    if (2 * t < N) {
        r_g[(2 * t) * 16 + g]     = g_acc[0];
        r_g[(2 * t) * 16 + g + 8] = g_acc[2];
        r_u[(2 * t) * 16 + g]     = u_acc[0];
        r_u[(2 * t) * 16 + g + 8] = u_acc[2];
    }
    if (2 * t + 1 < N) {
        r_g[(2 * t + 1) * 16 + g]     = g_acc[1];
        r_g[(2 * t + 1) * 16 + g + 8] = g_acc[3];
        r_u[(2 * t + 1) * 16 + g]     = u_acc[1];
        r_u[(2 * t + 1) * 16 + g + 8] = u_acc[3];
    }
    __syncthreads();

    const float scale = P.s_gu ? P.s_gu[e] : 1.0f;
    __half * const situ_h = reinterpret_cast<__half *>(
        reinterpret_cast<uint8_t *>(P.act) + situ_off);
    const int n_out = N * 32;
    for (int idx = tid; idx < n_out; idx += NK_NW_GU_SK3 * 32) {
        const int c    = idx >> 5;
        const int rf   = idx & 31;
        const int r_sp = rf >> 4;
        const int r_lo = rf & 15;
        float gv = 0.0f;
        float uv = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            gv += red[((r_sp * 3 + k) * 2 + 0) * 128 + c * 16 + r_lo];
            uv += red[((r_sp * 3 + k) * 2 + 1) * 128 + c * 16 + r_lo];
        }
        if (P.s_gu) {
            gv *= scale;
            uv *= scale;
        }
        const int slot = s_slots[c];
        situ_h[(int64_t) slot * P.F + (int) blockIdx.x * 32 + rf] = __float2half(nk_situ(gv, uv, P.situ));
    }
}

// L2-resident FWHT128 + per-128 INT8 quantize from FP16 SITU scratch -> split-SOA P.act.
// Grid: (P.F / 128, T * P.n_used), 32 threads (1 warp/CTA), 16 regs, 0 SMEM, 0 barriers!
static __global__ void __launch_bounds__(32) k_nk_ai65_fwht128_q8(const nvfp4moe_params P, const size_t situ_off) {
    const int chunk = (int) blockIdx.x;
    const int slot  = (int) blockIdx.y;
    const int tok   = (P.n_used == 8) ? (slot >> 3) : (slot / P.n_used);
    const int uidx  = (P.n_used == 8) ? (slot & 7)  : (slot - tok * P.n_used);
    if (P.ids[tok * P.ids_s1 + uidx] < 0) {
        return;
    }
    const int lane = (int) threadIdx.x;
    const __half * const situ_h = reinterpret_cast<const __half *>(
        reinterpret_cast<const uint8_t *>(P.act) + situ_off);

    const uint2 raw = *reinterpret_cast<const uint2 *>(situ_h + (int64_t) slot * P.F + chunk * 128 + lane * 4);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));

    const uint32_t sw = ai4_dev_sign_bits[lane >> 3];
    const int sbase = (lane & 7) << 2;
    constexpr float nrm = 0.08838834764831845f; // 1 / sqrt(128)

    float v[4];
    v[0] = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    v[2] = f1.x * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    v[3] = f1.y * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);

    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;

#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (lane & m) ? (o - v[q]) : (v[q] + o);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w = nk_pack4_s8(v, inv_s);

    const int nu_f = P.F >> 7;
    int8_t * act_qs = reinterpret_cast<int8_t *>(P.act);
    float  * act_d  = reinterpret_cast<float *>(act_qs + (int64_t) P.T * P.n_used * P.F);
    if (lane == 0) {
        act_d[(int64_t) slot * nu_f + chunk] = amax * (1.0f / 127.0f);
    }
    const int j = lane >> 3;
    const int h = (lane >> 2) & 1;
    const int t = lane & 3;
    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(act_qs + (int64_t) slot * P.F + chunk * 128);
    out_u32[t * 8 + j * 2 + h] = w;
}

static void nk_set_smem_once(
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

template <bool L2_EF, int LUT_MODE>
static void launch_gu_impl(const nvfp4moe_params & P, bool use_sk3, size_t situ_off, int dev, cudaStream_t stream) {
    k_nk_ai65_xq<<<P.T * (P.K >> 8), 32, 0, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());

    if (use_sk3) {
        static std::atomic<uint32_t> init_gu_sk3{0};
        constexpr size_t smem_gu = nk_smem_gu_sk3<LUT_MODE>();
        nk_set_smem_once(init_gu_sk3, dev, reinterpret_cast<const void *>(k_nk_ai65_gu_sk3<L2_EF, LUT_MODE>), (int) smem_gu);
        k_nk_ai65_gu_sk3<L2_EF, LUT_MODE><<<dim3(P.F / 32, P.T * P.n_used), NK_NW_GU_SK3 * 32, smem_gu, stream>>>(P, situ_off);
        CUDA_CHECK(cudaGetLastError());
        k_nk_ai65_fwht128_q8<<<dim3(P.F >> 7, P.T * P.n_used), 32, 0, stream>>>(P, situ_off);
        CUDA_CHECK(cudaGetLastError());
    } else {
        static std::atomic<uint32_t> init_gu{0};
        constexpr size_t smem_gu = nk_smem_gu<LUT_MODE>();
        nk_set_smem_once(init_gu, dev, reinterpret_cast<const void *>(k_nk_ai65_gu<L2_EF, LUT_MODE>), (int) smem_gu);
        k_nk_ai65_gu<L2_EF, LUT_MODE><<<dim3(P.F >> 7, P.T * P.n_used), NK_NW_GU * 32, smem_gu, stream>>>(P);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool L2_EF, int LUT_MODE, int SPW>
static void launch_dn_impl(const nvfp4moe_params & P, int dev, cudaStream_t stream) {
    const int dn_grid_x = (P.K / 16) / (NK_NW_DN * SPW);
    static std::atomic<uint32_t> init_dn{0};
    constexpr size_t smem_dn = nk_smem_dn<LUT_MODE>();
    nk_set_smem_once(init_dn, dev, reinterpret_cast<const void *>(k_nk_ai65_dn<L2_EF, LUT_MODE, SPW>), (int) smem_dn);
    k_nk_ai65_dn<L2_EF, LUT_MODE, SPW><<<dim3(dn_grid_x, P.T * P.n_used), NK_NW_DN * 32, smem_dn, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// Generalized Standalone MUL_MAT_ID TC Engine (n_used * n_tok <= 64, any K%128, M%16)
// =============================================================================

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_nk_ai65_act_rot256(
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

    const float4 f0 = nk_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = nk_load_f4(X + x_base + 4, ALIGNED16);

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
    const uint32_t w0 = nk_pack4_s8(v + 0, inv_s);
    const uint32_t w1 = nk_pack4_s8(v + 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) row * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_nk_ai65_act_rot128(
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

    const float4 f0 = nk_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = nk_load_f4(X + x_base + 4, ALIGNED16);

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
    const uint32_t w0 = nk_pack4_s8(v + 0, inv_s);
    const uint32_t w1 = nk_pack4_s8(v + 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) row * K + blk * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

static void launch_act_s128(const float * X, int8_t * Xq, float * Xs, int K, int n_rows, cudaStream_t stream) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    if ((K & 255) == 0) {
        const int tot_warps = n_rows * (K >> 8);
        const int nthr   = (tot_warps <= 82) ? 32 : 256;
        const int blocks = (tot_warps + (nthr >> 5) - 1) / (nthr >> 5);
        if (aligned16) k_nk_ai65_act_rot256<true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
        else           k_nk_ai65_act_rot256<false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
    } else {
        const int tot_hw = n_rows * (K >> 7);
        const int nthr   = (tot_hw <= 164) ? 32 : 256;
        const int blocks = (tot_hw + (nthr >> 4) - 1) / (nthr >> 4);
        if (aligned16) k_nk_ai65_act_rot128<true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
        else           k_nk_ai65_act_rot128<false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, n_rows);
    }
}

static __device__ __forceinline__ int nk_read_id(
        const char * __restrict__ ids, int64_t nb0, int64_t nb1, int n_used, int s) {
    const int tok = s / n_used;
    const int u   = s - tok * n_used;
    return *reinterpret_cast<const int32_t *>(ids + (int64_t) u * nb0 + (int64_t) tok * nb1);
}

struct nk_id_tc_args {
    const uint8_t * W;
    int64_t         nb02;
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
    int             zero_skipped;
};

// Generalized standalone MUL_MAT_ID TC kernel for n_pairs <= 64.
// Grid: (ceil(n_slabs / (NW * SPW)), n_pairs), NW warps/CTA.
// LUT_MODE != 2 skips the 4 KB SMEM LUT copy AND uses per-warp s_slots (zero CTA-wide __syncthreads()).
template <bool L2_EF, int LUT_MODE, int SPW, int NW>
static __global__ void __launch_bounds__(
        NW * 32,
        (NW == 4) ? 4 : ((NW == 2) ? ((LUT_MODE == 2) ? 6 : 8) : ((LUT_MODE == 2) ? 8 : 16)))
k_nk_ai65_id_tc(const nk_id_tc_args A) {
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int own = (int) blockIdx.y;
    const int e   = nk_read_id(A.ids, A.ids_nb0, A.ids_nb1, A.n_used, own);

    const int slab_cta = (int) blockIdx.x * (NW * SPW);
    if (e < 0 || e >= A.n_expert) {
        if (A.zero_skipped) {
            const int row0 = slab_cta * 16;
            const int row_end = min(A.n_slabs * 16, row0 + NW * SPW * 16);
            float * y_col = A.Y + (int64_t) own * A.ldy;
            for (int r = row0 + tid; r < row_end; r += NW * 32) {
                y_col[r] = 0.0f;
            }
        }
        return; // CTA-uniform, before any barrier
    }

    const int id0 = (lane < A.n_pairs)      ? nk_read_id(A.ids, A.ids_nb0, A.ids_nb1, A.n_used, lane)      : -1;
    const int id1 = (lane + 32 < A.n_pairs) ? nk_read_id(A.ids, A.ids_nb0, A.ids_nb1, A.n_used, lane + 32) : -1;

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
    int      * const s_slots_base = reinterpret_cast<int *>(ring + NW * NK_D * NK_UNIT_BYTES);
    int      * const s_slots = (LUT_MODE == 2) ? s_slots_base : (s_slots_base + warp * 8);

    const int nk = A.K >> 7;
    const int slab0 = slab_cta + warp * SPW;
    const int n_slabs_w = max(0, min(SPW, A.n_slabs - slab0));
    const int total_steps = n_slabs_w * nk;

    uint8_t * const warp_ring   = ring + warp * (NK_D * NK_UNIT_BYTES);
    const uint32_t  warp_ring_s = (uint32_t) __cvta_generic_to_shared(warp_ring);
    const uint64_t  policy      = L2_EF ? nk_l2_evict_first() : 0ull;

    const uint8_t * const W_base = A.W + (int64_t) e * A.nb02 + (int64_t) slab0 * nk * NK_UNIT_BYTES;

    if (total_steps > 0) {
        nk_issue_unit_warp<L2_EF>(warp_ring_s + 0 * NK_UNIT_BYTES, W_base + 0 * NK_UNIT_BYTES, lane, policy);
    }
    if (total_steps > 1) {
        nk_issue_unit_warp<L2_EF>(warp_ring_s + 1 * NK_UNIT_BYTES, W_base + 1 * NK_UNIT_BYTES, lane, policy);
    }

    if constexpr (LUT_MODE == 2) {
        if (warp == 0) {
            nk_scatter_slots(s_slots, f0, f1, n0, lane);
        }
        for (int i = tid; i < 256; i += NW * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_nk_ai65_pair_lut_u16)[i];
        }
        __syncthreads();
    } else {
        nk_scatter_slots(s_slots, f0, f1, n0, lane);
        __syncwarp();
    }

    if (n_slabs_w == 0) {
        return;
    }

    const uint32_t r_mag = (LUT_MODE == 3) ? static_cast<uint32_t>(d_nk_ai65_rmag_s8[lane]) : 0u;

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

    const nk_j_offs jo0 = nk_make_j_offs(0, g, t);
    const nk_j_offs jo1 = nk_make_j_offs(1, g, t);

    int buf_cur = 0;
    int buf_nxt = 1;
    int buf_fre = 2;

#pragma unroll 1
    for (int sl = 0; sl < n_slabs_w; ++sl) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 1
        for (int u = 0; u < nk; ++u) {
            const int st = sl * nk + u;
            if (st + 2 < total_steps) {
                nk_issue_unit_warp<L2_EF>(warp_ring_s + (uint32_t) (buf_fre * NK_UNIT_BYTES),
                                          W_base + (int64_t) (st + 2) * NK_UNIT_BYTES, lane, policy);
                nk_wait<2>();
            } else if (st + 1 < total_steps) {
                nk_wait<1>();
            } else {
                nk_wait<0>();
            }

            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
            if (xq_g) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xq_g + (int64_t) u * 128);
                x0 = __ldg(xp);
                x1 = __ldg(xp + 1);
            }
            const float dx0 = xs_c0 ? __ldg(xs_c0 + u) : 0.0f;
            const float dx1 = xs_c1 ? __ldg(xs_c1 + u) : 0.0f;

            nk_unit_mma<LUT_MODE>(warp_ring + buf_cur * NK_UNIT_BYTES, s_lut, r_mag, jo0, jo1, u & 1, g, x0, x1, dx0, dx1, acc);

            const int prev_cur = buf_cur;
            buf_cur = buf_nxt;
            buf_nxt = buf_fre;
            buf_fre = prev_cur;
        }

        const int r0 = (slab0 + sl) * 16 + g;
        const int r1 = r0 + 8;
        if (slot_c0 >= 0) {
            A.Y[(int64_t) slot_c0 * A.ldy + r0] = acc[0];
            A.Y[(int64_t) slot_c0 * A.ldy + r1] = acc[2];
        }
        if (slot_c1 >= 0) {
            A.Y[(int64_t) slot_c1 * A.ldy + r0] = acc[1];
            A.Y[(int64_t) slot_c1 * A.ldy + r1] = acc[3];
        }
    }
}

template <bool L2_EF, int LUT_MODE, int SPW, int NW>
static void launch_id_tc_impl(const nk_id_tc_args & A, int dev, cudaStream_t stream) {
    static std::atomic<uint32_t> init_id{0};
    constexpr size_t smem = nk_smem_id<LUT_MODE, NW>();
    nk_set_smem_once(init_id, dev, reinterpret_cast<const void *>(k_nk_ai65_id_tc<L2_EF, LUT_MODE, SPW, NW>), (int) smem);
    const int grid_x = (A.n_slabs + NW * SPW - 1) / (NW * SPW);
    k_nk_ai65_id_tc<L2_EF, LUT_MODE, SPW, NW><<<dim3((unsigned) grid_x, (unsigned) A.n_pairs), NW * 32, smem, stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
}

template <bool L2_EF, int LUT_MODE>
static void dispatch_id_tc_nw(const nk_id_tc_args & A, int nw, int spw, int dev, cudaStream_t stream) {
    if (nw == 1) {
        launch_id_tc_impl<L2_EF, LUT_MODE, 1, 1>(A, dev, stream);
    } else if (nw == 2) {
        launch_id_tc_impl<L2_EF, LUT_MODE, 1, 2>(A, dev, stream);
    } else if (spw == 2) {
        launch_id_tc_impl<L2_EF, LUT_MODE, 2, 4>(A, dev, stream);
    } else {
        launch_id_tc_impl<L2_EF, LUT_MODE, 1, 4>(A, dev, stream);
    }
}

template <bool L2_EF>
static void dispatch_id_tc_lut(const nk_id_tc_args & A, int lut, int nw, int spw, int dev, cudaStream_t stream) {
    if (lut == 3)      dispatch_id_tc_nw<L2_EF, 3>(A, nw, spw, dev, stream);
    else if (lut == 2) dispatch_id_tc_nw<L2_EF, 2>(A, nw, spw, dev, stream);
    else               dispatch_id_tc_nw<L2_EF, 1>(A, nw, spw, dev, stream);
}

} // namespace nk_ai65_tc

bool ggml_cuda_nk_ai65_tc_accepts(const nvfp4moe_params & P) {
    using namespace nk_ai65_tc;
    if (!ggml_cuda_nk_ai65_tc_enabled()) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    const size_t row_gu = (size_t) (P.K >> 7) * AI65NL_ROW_BYTES;
    const size_t row_dn = (size_t) (P.F >> 7) * AI65NL_ROW_BYTES;
    return ggml_cuda_nk_ai65_tc_supported(cc, P.K, P.F, P.n_used) &&
        (P.T >= 2 || (P.T == 1 && !P.write_sum)) && P.T <= 8 && P.T * P.n_used <= 64 &&
        P.xq != nullptr && !P.f32act &&
        (size_t) P.gu_nb1 == row_gu && (size_t) P.dn_nb1 == row_dn &&
        P.gu_nb2 % 16 == 0 && P.dn_nb2 % 16 == 0 &&
        (uintptr_t) P.w_gu % 16 == 0 && (uintptr_t) P.w_dn % 16 == 0 &&
        (uintptr_t) P.act % 16 == 0 && (uintptr_t) P.xq % 16 == 0;
}

bool ggml_cuda_nk_ai65_tc_launch(const nvfp4moe_params & P, cudaStream_t stream) {
    if (!ggml_cuda_nk_ai65_tc_accepts(P)) {
        return false;
    }
    const bool l2_ef   = nk_ai65_tc_l2_ef();
    const int  lut_env = nk_ai65_tc_lut_mode();
    const int  spw_env = nk_ai65_tc_spw();
    const int  spw     = (spw_env == 2 && ((P.K / 16) % (nk_ai65_tc::NK_NW_DN * 2) == 0)) ? 2 : 1;
    const int  gu_mode = nk_ai65_tc_gu_mode();
    const size_t situ_off  = nk_ai65_tc::nk_situ_off_bytes(P.T, P.n_used, P.K, P.F);
    const size_t act_bytes = (size_t) P.T * (size_t) P.n_used * (size_t) P.F * sizeof(float);
    const bool situ_fits   = (situ_off + (size_t) P.T * (size_t) P.n_used * (size_t) P.F * sizeof(half)) <= act_bytes;
    const bool sk3_ok      = (((P.K >> 7) % 3) == 0) && ((P.K >> 7) >= 3) && situ_fits;
    const bool use_sk3     = sk3_ok && ((gu_mode == 2) || (gu_mode == 0 && P.T >= 2));
    const int  lut_gu      = (lut_env != 0) ? lut_env : ((P.K <= 1024) ? 1 : 2);
    const int  lut_dn      = (lut_env != 0) ? lut_env : ((P.F <= 1024) ? 1 : 2);
    const int  dev         = ggml_cuda_get_device();
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set()) {
        GGML_LOG_WARN("[NK_AI65_TC] active (m16n8k32 s8 TC D=3 fused gu+SITU+FWHT128+dn, K=%d F=%d n_used=%d T=1..8, l2_ef=%d, lut_env=%d, spw=%d, gu=%d)\n",
            P.K, P.F, P.n_used, l2_ef ? 1 : 0, lut_env, spw, gu_mode);
    }
    const int64_t n = g_nk_ai65_tc_launches.fetch_add(1, std::memory_order_relaxed) + 1;
    if (nk_ai65_tc_trace()) {
        GGML_LOG_INFO("[NK_AI65_TC] launch #%lld K=%d F=%d T=%d sk3=%d lut_gu=%d lut_dn=%d write_sum=%d\n",
            (long long) n, P.K, P.F, P.T, use_sk3 ? 1 : 0, lut_gu, lut_dn, P.write_sum);
    }
    if (l2_ef) {
        if (lut_gu == 3)      nk_ai65_tc::launch_gu_impl<true, 3>(P, use_sk3, situ_off, dev, stream);
        else if (lut_gu == 2) nk_ai65_tc::launch_gu_impl<true, 2>(P, use_sk3, situ_off, dev, stream);
        else                  nk_ai65_tc::launch_gu_impl<true, 1>(P, use_sk3, situ_off, dev, stream);
        if (lut_dn == 3) {
            if (spw == 2) nk_ai65_tc::launch_dn_impl<true, 3, 2>(P, dev, stream);
            else          nk_ai65_tc::launch_dn_impl<true, 3, 1>(P, dev, stream);
        } else if (lut_dn == 2) {
            if (spw == 2) nk_ai65_tc::launch_dn_impl<true, 2, 2>(P, dev, stream);
            else          nk_ai65_tc::launch_dn_impl<true, 2, 1>(P, dev, stream);
        } else {
            if (spw == 2) nk_ai65_tc::launch_dn_impl<true, 1, 2>(P, dev, stream);
            else          nk_ai65_tc::launch_dn_impl<true, 1, 1>(P, dev, stream);
        }
    } else {
        if (lut_gu == 3)      nk_ai65_tc::launch_gu_impl<false, 3>(P, use_sk3, situ_off, dev, stream);
        else if (lut_gu == 2) nk_ai65_tc::launch_gu_impl<false, 2>(P, use_sk3, situ_off, dev, stream);
        else                  nk_ai65_tc::launch_gu_impl<false, 1>(P, use_sk3, situ_off, dev, stream);
        if (lut_dn == 3) {
            if (spw == 2) nk_ai65_tc::launch_dn_impl<false, 3, 2>(P, dev, stream);
            else          nk_ai65_tc::launch_dn_impl<false, 3, 1>(P, dev, stream);
        } else if (lut_dn == 2) {
            if (spw == 2) nk_ai65_tc::launch_dn_impl<false, 2, 2>(P, dev, stream);
            else          nk_ai65_tc::launch_dn_impl<false, 2, 1>(P, dev, stream);
        } else {
            if (spw == 2) nk_ai65_tc::launch_dn_impl<false, 1, 2>(P, dev, stream);
            else          nk_ai65_tc::launch_dn_impl<false, 1, 1>(P, dev, stream);
        }
    }
    return true;
}

bool ggml_cuda_nk_ai65_id_tc_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * y_into) {
    if (!ggml_cuda_nk_ai65_tc_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_HOPPER) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_expert = (int) src0->ne[2];
    const int ne11     = (int) src1->ne[1];
    const int n_used   = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int n_pairs  = n_used * n_tok;

    if (n_tok <= 0 || n_used <= 0 || n_pairs > 64 || n_expert <= 0 ||
            M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0 ||
            (ne11 != 1 && ne11 != n_used) ||
            (uintptr_t) src0->data % 16 != 0 || (src0->nb[2] % 16) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int n_rows = ne11 * n_tok;
    ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool(), (size_t) n_rows * K);
    ggml_cuda_pool_alloc<float>  s_buf(ctx.pool(), (size_t) n_rows * (K >> 7));
    nk_ai65_tc::launch_act_s128(reinterpret_cast<const float *>(src1->data), q_buf.get(), s_buf.get(), K, n_rows, stream);

    nk_ai65_tc::nk_id_tc_args A{};
    A.W            = reinterpret_cast<const uint8_t *>(src0->data);
    A.nb02         = src0->nb[2];
    A.ids          = reinterpret_cast<const char *>(ids->data);
    A.ids_nb0      = ids->nb[0];
    A.ids_nb1      = ids->nb[1];
    A.Xq           = q_buf.get();
    A.Xs           = s_buf.get();
    A.Y            = y_into ? y_into : reinterpret_cast<float *>(dst->data);
    A.ldy          = M;
    A.n_slabs      = M / 16;
    A.K            = K;
    A.n_used       = n_used;
    A.n_pairs      = n_pairs;
    A.ne11         = ne11;
    A.n_expert     = n_expert;
    A.zero_skipped = (y_into == nullptr) ? 1 : 0;

    const bool l2_ef   = nk_ai65_tc_l2_ef();
    const int  lut_env = nk_ai65_tc_lut_mode();
    // Auto LUT selection by K: skip 4 KB SMEM LUT copy + CTA barrier on small K <= 1024 (e.g. Qwen 4 down_exps K=512).
    const int  lut     = (lut_env != 0) ? lut_env : ((K <= 1024) ? 1 : 2);
    const int  nw_env  = nk_ai65_tc_nw();
    const int  gx4     = (A.n_slabs + 3) / 4;
    // Avoid wave cliff on small/medium M*n_pairs (e.g. Qwen 4 gate/up M=512 -> gx4=8).
    const int  nw      = (nw_env != 0) ? nw_env : ((gx4 * A.n_pairs < 328) ? 2 : 4);
    const int  spw     = (nw == 4 && A.n_slabs >= 16) ? nk_ai65_tc_spw() : 1;

    if (l2_ef) nk_ai65_tc::dispatch_id_tc_lut<true >(A, lut, nw, spw, ctx.device, stream);
    else       nk_ai65_tc::dispatch_id_tc_lut<false>(A, lut, nw, spw, ctx.device, stream);
    g_nk_ai65_id_tc_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

#else

bool ggml_cuda_nk_ai65_tc_accepts(const nvfp4moe_params &) {
    return false;
}

bool ggml_cuda_nk_ai65_tc_launch(const nvfp4moe_params &, cudaStream_t) {
    return false;
}

bool ggml_cuda_nk_ai65_id_tc_try(ggml_backend_cuda_context &, const ggml_tensor *, float *) {
    return false;
}

#endif
