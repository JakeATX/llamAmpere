#pragma once

// Opt-in Ampere (sm_80 / sm_86) lossless kernel optimizations (all default OFF = 0):
//   - GGML_CUDA_AMP_EVICT_FIRST=1 : L2::evict_first streaming hints on T<=8 weight loads
//                                   (+ .L2::256B prefetch on >=256B contiguous weight passes;
//                                    =2 enables evict_first without .L2::256B for A/B isolation)
//   - GGML_CUDA_AMP_L2_SWIZZLE=1  : 2D L2-aware CTA rasterization calibrated for 6 MB L2 / 82 SMs
//   - GGML_CUDA_AMP_QPTX=1        : bit-exact Ampere activation-quantizer PTX
//                                   (__reduce_max_sync full-warp absmax, cvt.pack.sat.s8.s32.b32,
//                                    branchless FMA FWHT butterfly, dp4a byte-sum)
//
// Pure host+device header with no ggml dependencies so standalone CPU tests can verify
// swizzle bijection, flag parsing, and bit-exact quantizer math directly.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// =================================================================================================
// 1. Runtime Opt-In Flags (all default 0 = completely untouched baseline)
// =================================================================================================

static inline int amp_parse_flag_str(const char * s, int max_val) {
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0) {
        return 0;
    }
    if (s[1] == '\0' && s[0] >= '1' && s[0] <= '9') {
        const int v = s[0] - '0';
        if (v <= max_val) {
            return v;
        }
    }
    return -1; // invalid
}

inline int ggml_cuda_amp_evict_first_mode() {
    static const int mode = []() {
        const char * e = std::getenv("GGML_CUDA_AMP_EVICT_FIRST");
        const int v = amp_parse_flag_str(e, 2);
        if (v < 0) {
            std::fprintf(stderr, "[amp-opt] ignoring invalid GGML_CUDA_AMP_EVICT_FIRST='%s' (expected 0, 1, or 2)\n", e);
            return 0;
        }
        if (v > 0) {
            std::fprintf(stderr, "[amp-opt] GGML_CUDA_AMP_EVICT_FIRST=%d (L2::evict_first on%s)\n",
                         v, v == 1 ? ", .L2::256B on >=256B weight passes" : ", .L2::256B off");
        }
        return v;
    }();
    return mode;
}

static inline bool ggml_cuda_amp_evict_first_on() {
    return ggml_cuda_amp_evict_first_mode() != 0;
}

inline bool ggml_cuda_amp_l2_swizzle_on() {
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_AMP_L2_SWIZZLE");
        const int v = amp_parse_flag_str(e, 1);
        if (v < 0) {
            std::fprintf(stderr, "[amp-opt] ignoring invalid GGML_CUDA_AMP_L2_SWIZZLE='%s' (expected 0 or 1)\n", e);
            return false;
        }
        if (v == 1) {
            std::fprintf(stderr, "[amp-opt] GGML_CUDA_AMP_L2_SWIZZLE=1 (Ampere 6 MB L2 / 82 SM 2D CTA swizzle on)\n");
        }
        return v == 1;
    }();
    return on;
}

inline bool ggml_cuda_amp_qptx_on() {
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_AMP_QPTX");
        const int v = amp_parse_flag_str(e, 1);
        if (v < 0) {
            std::fprintf(stderr, "[amp-opt] ignoring invalid GGML_CUDA_AMP_QPTX='%s' (expected 0 or 1)\n", e);
            return false;
        }
        if (v == 1) {
            std::fprintf(stderr, "[amp-opt] GGML_CUDA_AMP_QPTX=1 (Ampere quantizer PTX on)\n");
        }
        return v == 1;
    }();
    return on;
}

// =================================================================================================
// 2. 2D L2-Aware CTA Rasterization (Ampere 6 MB L2 / 82 SMs)
// =================================================================================================

// Computes strip height group_m (number of M-tiles per N-sweep strip) calibrated to L2 capacity
// and SM count. Returns 0 when swizzling is a no-op (grid_m <= 1, grid_n <= 1, or group_m >= grid_m).
static inline int amp_l2_swizzle_group_m(
        int grid_m,
        int grid_n,
        int64_t w_tile_bytes,
        int64_t x_tile_bytes,
        int nsm = 82,
        int64_t l2_bytes = 6LL * 1024 * 1024) {
    if (grid_m <= 1 || grid_n <= 1) {
        return 0;
    }
    // Keep linear CTA index within 32-bit unsigned range so device swizzle uses fast 32-bit div.
    if ((int64_t) grid_m * (int64_t) grid_n > 0x7FFFFFFFLL) {
        return 0;
    }
    if (nsm <= 0) {
        nsm = 82;
    }
    if (l2_bytes <= 0) {
        l2_bytes = 6LL * 1024 * 1024;
    }
    // Reserve 25%..50% of L2 for concurrent weight tiles in one strip so weight-heavy tiles
    // (e.g. AI65 BM=128) keep working set within 6 MB L2 while sharing weights across grid_n.
    const double ratio = (w_tile_bytes > 0) ? (double) x_tile_bytes / (double) w_tile_bytes : 1.0;
    double w_frac = 0.50 - 0.10 * (ratio < 1.0 ? 0.0 : (ratio > 3.5 ? 2.5 : (ratio - 1.0)));
    if (w_frac < 0.25) w_frac = 0.25;
    if (w_frac > 0.50) w_frac = 0.50;
    const int64_t w_budget = (int64_t) ((double) l2_bytes * w_frac);

    int g_l2 = (w_tile_bytes > 0) ? (int) (w_budget / w_tile_bytes) : 8;
    if (g_l2 < 2) {
        g_l2 = 2;
    }
    // Balance SM wave coverage against lockstep temporal locality across consecutive N-tiles.
    const int g_sm  = (nsm + grid_n - 1) / grid_n;
    const int g_cap = (w_tile_bytes > 0 && w_tile_bytes <= 131072) ? 16 : 8;
    int g = g_l2;
    if (g > g_sm && g_sm >= 4) {
        g = g_sm;
    }
    if (g > g_cap) {
        g = g_cap;
    }
    if (g > grid_m) {
        g = grid_m;
    }
    if (g < 2) {
        g = 2;
    }
    return (g >= grid_m) ? 0 : g;
}

// Bijective 2D CTA swizzle over [0, grid_m) x [0, grid_n) in linear launch order (X fastest).
// When group_m <= 0 or group_m >= grid_m or grid_n <= 1, returns (bx, by) untouched.
#ifdef __CUDACC__
static __host__ __device__ __forceinline__ void amp_l2_swizzle_2d(
#else
static inline void amp_l2_swizzle_2d(
#endif
        int bx, int by, int grid_m, int grid_n, int group_m,
        int & m_tile, int & n_tile) {
    if (group_m > 0 && group_m < grid_m && grid_n > 1) {
        const uint32_t u_gm       = static_cast<uint32_t>(grid_m);
        const uint32_t u_gn       = static_cast<uint32_t>(grid_n);
        const uint32_t u_grp      = static_cast<uint32_t>(group_m);
        const uint32_t lin        = static_cast<uint32_t>(by) * u_gm + static_cast<uint32_t>(bx);
        const uint32_t group_size = u_grp * u_gn;
        const uint32_t group_id   = lin / group_size;
        const uint32_t first_m    = group_id * u_grp;
        const uint32_t rem_m      = u_gm - first_m;
        const uint32_t cur_gm     = (u_grp < rem_m) ? u_grp : rem_m;
        const uint32_t in_group   = lin - group_id * group_size;
        m_tile = static_cast<int>(first_m + (in_group % cur_gm));
        n_tile = static_cast<int>(in_group / cur_gm);
    } else {
        m_tile = bx;
        n_tile = by;
    }
}

// =================================================================================================
// 3. Bit-Exact Quantizer SWAR / FMA / Host-Emulation Primitives
// =================================================================================================

// Clamps any -128 (0x80) byte lane in packed s8x4 to -127 (0x81), leaving [-127, 127] untouched.
// Zero cross-byte carry since max per-byte sum is 0x7F + 0x7F = 0xFE < 0x100.
#ifdef __CUDACC__
static __host__ __device__ __forceinline__ uint32_t amp_clamp_s8x4_neg127(uint32_t p) {
#else
static inline uint32_t amp_clamp_s8x4_neg127(uint32_t p) {
#endif
    const uint32_t lo7     = p & 0x7F7F7F7Fu;
    const uint32_t nz_lo7  = (lo7 + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t is_m128 = p & ~nz_lo7 & 0x80808080u;
    return p | (is_m128 >> 7);
}

// Branchless FWHT butterfly: fmaf(v, sign, other) where sign is -1.0f (hi) or +1.0f (lo).
// Bit-exact to (hi ? (other - v) : (other + v)) for all IEEE-754 floats including signed zeros.
#ifdef __CUDACC__
static __host__ __device__ __forceinline__ float amp_fwht_butterfly_fma(float v, float other, float sign) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(v, sign, other);
#else
    return std::fma(v, sign, other);
#endif
}
#else
static inline float amp_fwht_butterfly_fma(float v, float other, float sign) {
    return std::fma(v, sign, other);
}
#endif

// Host-side exact models of Ampere PTX instructions for CPU verification tests.
static inline uint32_t amp_host_float_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float amp_host_u32_to_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Models the exact sm_80+ device path in amp_warp_reduce_max_nonneg_f32 as written:
// consumes caller-provided fabsf() outputs directly (no implicit fabs), masks NaN lanes
// to 0u before u32 max, and returns NaN only when all 32 lanes are NaN.
static inline float amp_host_redux_max_nonneg_f32(const float x[32]) {
    uint32_t m = 0u;
    bool all_nan = true;
    for (int i = 0; i < 32; ++i) {
        const bool is_nan = std::isnan(x[i]);
        all_nan = all_nan && is_nan;
        const uint32_t u = is_nan ? 0u : amp_host_float_to_u32(x[i]);
        if (u > m) {
            m = u;
        }
    }
    if (all_nan) {
        return x[0];
    }
    return amp_host_u32_to_float(m);
}

// Models PTX `cvt.pack.sat.s8.s32.b32 d, a, b, c`:
//   d[7:0] = sat_s8(b), d[15:8] = sat_s8(a), d[31:16] = c[15:0].
static inline uint32_t amp_host_cvt_pack_sat_s8(int32_t a, int32_t b, uint32_t c) {
    auto sat_s8 = [](int32_t x) -> uint8_t {
        if (x < -128) x = -128;
        if (x >  127) x =  127;
        return static_cast<uint8_t>(static_cast<int8_t>(x));
    };
    return (static_cast<uint32_t>(sat_s8(b)))
         | (static_cast<uint32_t>(sat_s8(a)) << 8)
         | ((c & 0xFFFFu) << 16);
}

static inline uint32_t amp_host_pack_s8x4_clamp127(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    const uint32_t hi  = amp_host_cvt_pack_sat_s8(q3, q2, 0u);
    const uint32_t out = amp_host_cvt_pack_sat_s8(q1, q0, hi);
    return amp_clamp_s8x4_neg127(out);
}

static inline int32_t amp_host_dp4a_sum_s8x4(uint32_t packed) {
    const int32_t b0 = static_cast<int8_t>( packed        & 0xFFu);
    const int32_t b1 = static_cast<int8_t>((packed >>  8) & 0xFFu);
    const int32_t b2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
    const int32_t b3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
    return b0 + b1 + b2 + b3;
}

// =================================================================================================
// 4. Ampere Device PTX Primitives (sm_80+)
// =================================================================================================

#ifdef __CUDACC__

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_AMP_OPT_SM80 1
#endif

static __device__ __forceinline__ uint64_t amp_l2_policy_evict_first() {
#ifdef GGML_CUDA_AMP_OPT_SM80
    uint64_t pol = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// 16-B cp.async.cg with L2::evict_first cache hint (use for <256B tail passes).
static __device__ __forceinline__ void amp_cp_async_cg16_ef_u32(
        uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
#ifdef GGML_CUDA_AMP_OPT_SM80
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sm_addr), "l"(src_gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
#else
    (void) sm_addr; (void) src_gmem; (void) policy;
#if defined(__CUDA_ARCH__)
    __trap(); // no cp.async below sm_80: fail loudly instead of leaving SMEM unwritten
#endif
#endif
}

// 16-B cp.async.cg with BOTH .L2::256B prefetch AND L2::evict_first cache hint.
// Only use on >=256B contiguous streaming weight passes (e.g. 512B/384B/256B warp passes).
static __device__ __forceinline__ void amp_cp_async_cg16_ef256_u32(
        uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
#ifdef GGML_CUDA_AMP_OPT_SM80
#if CUDART_VERSION >= 11040
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sm_addr), "l"(src_gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sm_addr), "l"(src_gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
#endif
#else
    (void) sm_addr; (void) src_gmem; (void) policy;
#if defined(__CUDA_ARCH__)
    __trap(); // no cp.async below sm_80: fail loudly instead of leaving SMEM unwritten
#endif
#endif
}

static __device__ __forceinline__ void amp_cp_async_cg16_ef(
        void * smem, const void * src_gmem, uint64_t policy) {
#ifdef GGML_CUDA_AMP_OPT_SM80
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    amp_cp_async_cg16_ef_u32(dst, src_gmem, policy);
#else
    (void) smem; (void) src_gmem; (void) policy;
#if defined(__CUDA_ARCH__)
    __trap(); // no cp.async below sm_80: fail loudly instead of leaving SMEM unwritten
#endif
#endif
}

static __device__ __forceinline__ void amp_cp_async_cg16_ef256(
        void * smem, const void * src_gmem, uint64_t policy) {
#ifdef GGML_CUDA_AMP_OPT_SM80
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    amp_cp_async_cg16_ef256_u32(dst, src_gmem, policy);
#else
    (void) smem; (void) src_gmem; (void) policy;
#if defined(__CUDA_ARCH__)
    __trap(); // no cp.async below sm_80: fail loudly instead of leaving SMEM unwritten
#endif
#endif
}

// Helper dispatched by compile-time EF_MODE (1 = ef+256B, 2 = ef only) and PASS_GE_256B.
template <int EF_MODE, bool PASS_GE_256B>
static __device__ __forceinline__ void amp_cp_async_cg16_stream_u32(
        uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
    if constexpr (EF_MODE == 1 && PASS_GE_256B) {
        amp_cp_async_cg16_ef256_u32(sm_addr, src_gmem, policy);
    } else {
        amp_cp_async_cg16_ef_u32(sm_addr, src_gmem, policy);
    }
}

template <int EF_MODE, bool PASS_GE_256B>
static __device__ __forceinline__ void amp_cp_async_cg16_stream(
        void * smem, const void * src_gmem, uint64_t policy) {
    if constexpr (EF_MODE == 1 && PASS_GE_256B) {
        amp_cp_async_cg16_ef256(smem, src_gmem, policy);
    } else {
        amp_cp_async_cg16_ef(smem, src_gmem, policy);
    }
}

// Full-warp nonnegative float max (REDUX.SYNC.MAX.U32 on sm_80+), bit-exact to the fmaxf
// shuffle tree it replaces: NaN lanes are ignored (fmaxf drops NaN) unless every lane is NaN.
// Precondition: ALL 32 lanes in warp are active; non-NaN inputs are >= +0.0f (fabsf output;
// -0.0f or negatives would win the unsigned compare).
static __device__ __forceinline__ float amp_warp_reduce_max_nonneg_f32(float x) {
#ifdef GGML_CUDA_AMP_OPT_SM80
    const bool     is_nan = isnan(x);
    const uint32_t m      = __reduce_max_sync(0xFFFFFFFFu, is_nan ? 0u : __float_as_uint(x));
    if (__all_sync(0xFFFFFFFFu, is_nan)) {
        return x;
    }
    return __uint_as_float(m);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, o));
    }
    return x;
#endif
}

// Pack 4 int32 values into little-endian s8x4 [q0, q1, q2, q3] with saturation to [-128, 127].
static __device__ __forceinline__ uint32_t amp_pack_s8x4_sat_i32(int q0, int q1, int q2, int q3) {
#ifdef GGML_CUDA_AMP_OPT_SM80
    uint32_t hi, out;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;"  : "=r"(hi)  : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(q1), "r"(q0), "r"(hi));
    return out;
#else
    const int c0 = max(-128, min(127, q0));
    const int c1 = max(-128, min(127, q1));
    const int c2 = max(-128, min(127, q2));
    const int c3 = max(-128, min(127, q3));
    return  (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c0))))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c1))) <<  8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c3))) << 24);
#endif
}

// Convert 4 scaled floats via round-to-nearest-even and pack into s8x4 clamped to [-127, 127].
// On sm_86 compiles to 2x F2IP.S8.F32.NTZ + 4-op SWAR -128->-127 clamp; 100% bit-exact to
// clamped scalar call sites (max(-127, min(127, __float2int_rn(v * inv_s)))) across all 2^32
// IEEE-754 float values. For unclamped callers (e.g. k_ai4_quantize_m30), bit-exact for all
// normal scales (amax >= ~3.73e-37f) and safely saturates to +-127 on extreme subnormal overflow.
static __device__ __forceinline__ uint32_t amp_q8_pack4_rn_clamp127(
        float v0, float v1, float v2, float v3, float inv_s) {
    const int q0 = __float2int_rn(v0 * inv_s);
    const int q1 = __float2int_rn(v1 * inv_s);
    const int q2 = __float2int_rn(v2 * inv_s);
    const int q3 = __float2int_rn(v3 * inv_s);
    return amp_clamp_s8x4_neg127(amp_pack_s8x4_sat_i32(q0, q1, q2, q3));
}

// Exact signed sum of 4 packed int8 lanes in 1 dp4a instruction.
static __device__ __forceinline__ int32_t amp_dp4a_sum_s8x4(uint32_t packed) {
#ifdef GGML_CUDA_AMP_OPT_SM80
    return __dp4a(static_cast<int>(packed), 0x01010101, 0);
#else
    const int32_t b0 = static_cast<int8_t>( packed        & 0xFFu);
    const int32_t b1 = static_cast<int8_t>((packed >>  8) & 0xFFu);
    const int32_t b2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
    const int32_t b3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
    return b0 + b1 + b2 + b3;
#endif
}

#endif // __CUDACC__
