#include "common.cuh"
#include "ampere-opt.cuh"
#include "ai65-verify-fast.cuh"
#include "ai65-verify-ldg.cuh"
#include "ai4.cuh"
#include "unary.cuh"
#include "../ggml-ai65nl.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

// =================================================================================================
// GGML_TYPE_AI65NL Dense T=2..8 Speculative-Verify Fast Path (Ampere SM >= 8.0)
//   1. ai_prep_cache integration:
//        - Exact AI65 S128 reuse (layout = xsh | (4 << 1))
//        - Zero-prep cross-format AI4_PREP_PLAIN reuse (layout = 1 for H256, 0 for H128)
//   2. Single-launch inline-WHT + dp4a kernel for T=2..8 with zero-memset deterministic SPLIT_K=2
//      on narrow M <= 2048 (saturates all 82 SMs on RTX 3090, 0 separate rot/quant launch)
//   3. Pre-quantized IMMA.16832.S8 kernel (4 KB SMEM LUT, L2::evict_first) with SPLIT_K=2 for
//      narrow M <= 2048 when ai_prep_cache hits or for wider T
//   4. Single-launch grouped IMMA.16832.S8 kernel across up to 6 projections sharing src1
// =================================================================================================

namespace {

static int ai65vf_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

static bool ai65vf_master_on() {
    static const bool on =
        ai65vf_env_int("GGML_CUDA_AI65NL", 1) != 0 &&
        ai65vf_env_int("GGML_CUDA_AI65NL_VERIFY_FAST", 1) != 0;
    return on;
}

static bool ai65vf_prep_cache_on() {
    static const bool on =
        ai65vf_env_int("LLAMA_KAIFUSE", 1) != 0 &&
        ai65vf_env_int("GGML_CUDA_AI_PREP_CACHE", 1) != 0;
    return on;
}

// 0 = auto, 1 = force inline dp4a (on cache miss), 2 = force cached IMMA
static int ai65vf_mode() {
    static const int v = [] {
        const char * e = std::getenv("GGML_CUDA_AI65NL_VERIFY_MODE");
        if (!e || !*e) return 0;
        if (std::strcmp(e, "dp4a") == 0) return 1;
        if (std::strcmp(e, "imma") == 0) return 2;
        return std::atoi(e);
    }();
    return v;
}

// 0 = disable SPLIT_K=2, 1 = auto (M <= nsm*16), 2 = force SPLIT_K=2 for M <= 4096,
// 3 = opt-in Nano wave-fill mode: SPLIT_K=2 + MaxShared for medium M (nslabs*2 <= 5*nsm, nk >= 12)
static int ai65vf_sk_mode() {
    static const int v = ai65vf_env_int("GGML_CUDA_AI65NL_VERIFY_SK", 1);
    return v;
}

static bool ai65vf_group_maxshm_on() {
    static const bool on = ai65vf_env_int("GGML_CUDA_AI65NL_GROUP_MAXSHM", 0) != 0;
    return on;
}

static bool ai65vf_cross_plain_on() {
    static const bool on = ai65vf_env_int("GGML_CUDA_AI65NL_CROSS_PLAIN", 1) != 0;
    return on;
}

static bool ai65vf_t1_prequant_on() {
    static const bool on = ai65vf_env_int("GGML_CUDA_AI65NL_T1_PREQUANT", 1) != 0;
    return on;
}

static int64_t ai65vf_t1_min_mk() {
    static const int64_t v = []() -> int64_t {
        const char * e = std::getenv("GGML_CUDA_AI65NL_T1_MIN_MK");
        if (!e || !*e) return (int64_t) (32LL * 1024 * 1024);
        return std::max<int64_t>(0, (int64_t) std::atoll(e));
    }();
    return v;
}

static bool ai65vf_q4_glu_on() {
    static const bool on = ai65vf_env_int("GGML_CUDA_Q4_AI65_GLU", 0) != 0;
    return on;
}

} // namespace

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace ai65vf {

static constexpr int AI65_UNIT_BYTES = 1696;
static constexpr int AI65_LUT_BYTES  = 4096;
static constexpr int AI65_SK_MAX_SLABS = 256; // covers M <= 4096

// Disjoint from ai4.cu layout tags (variant 0..3 -> layout 0..7):
static constexpr int AI4_LAYOUT_PLAIN_128 = 0; // (0 | (0 << 1))
static constexpr int AI4_LAYOUT_PLAIN_256 = 1; // (1 | (0 << 1))
static constexpr int AI65_LAYOUT_S128_128 = 8; // (0 | (4 << 1))
static constexpr int AI65_LAYOUT_S128_256 = 9; // (1 | (4 << 1))
static constexpr size_t AI65_PREP_CACHE_BYTES = 256u << 10;

static __device__ __align__(16) const uint16_t d_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

struct SkWorkspace {
    int          dev    = -1;
    cudaStream_t stream = nullptr;
    float      * part   = nullptr; // [AI65_SK_MAX_SLABS][2][8][16] = 256 KiB
    int32_t    * cnt    = nullptr; // [AI65_SK_MAX_SLABS] = 1 KiB (zeroed once on ctx stream; reset by last CTA)
};

static std::mutex g_sk_mu;
static std::unordered_map<const ggml_backend_cuda_context *, SkWorkspace> g_sk_ws;

static SkWorkspace get_sk_workspace(const ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    const int device = ctx.device;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || stream == nullptr) {
        return {};
    }
    {
        std::lock_guard<std::mutex> lk(g_sk_mu);
        auto it = g_sk_ws.find(&ctx);
        if (it != g_sk_ws.end()) {
            if (it->second.dev == device && it->second.stream == stream) {
                return it->second;
            }
            return {};
        }
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    if (cap_err != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    if (cap_st != cudaStreamCaptureStatusNone) {
        // Avoid synchronous malloc during CUDA graph capture; fall back cleanly to non-split-K.
        return {};
    }
#endif
    std::lock_guard<std::mutex> lk(g_sk_mu);
    auto it = g_sk_ws.find(&ctx);
    if (it != g_sk_ws.end()) {
        return (it->second.dev == device && it->second.stream == stream) ? it->second : SkWorkspace{};
    }
    const size_t part_bytes = (size_t) AI65_SK_MAX_SLABS * 2u * 128u * sizeof(float);
    const size_t cnt_bytes  = (size_t) AI65_SK_MAX_SLABS * sizeof(int32_t);
    float   * part = nullptr;
    int32_t * cnt  = nullptr;
    if (ggml_cuda_device_malloc((void **) &part, part_bytes, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    if (ggml_cuda_device_malloc((void **) &cnt, cnt_bytes, device) != cudaSuccess) {
        (void) cudaFree(part);
        (void) cudaGetLastError();
        return {};
    }
    // Zero counter on ctx's own stream: stream order guarantees visibility before any split-K launch on this ctx
    // without a device-wide sync (safe even if a peer context is capturing a CUDA graph).
    if (cudaMemsetAsync(cnt, 0, cnt_bytes, stream) != cudaSuccess) {
        (void) cudaFree(cnt);
        (void) cudaFree(part);
        (void) cudaGetLastError();
        return {};
    }
    const SkWorkspace ws{ device, stream, part, cnt };
    g_sk_ws.emplace(&ctx, ws);
    return ws;
}

static void set_carveout_once(std::atomic<uint32_t> & mask, int device, const void * fn, int carveout) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (mask.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    if (bit != 0u) {
        mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

struct GrpDesc {
    int n_grp;
    const uint8_t * W[6];
    float         * Y[6];
    int slab_end[6];
    int M_out[6];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint16_t ld_nc_na_u16(const uint16_t * p) {
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t ld_nc_na_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ float ld_cg_f32(const float * p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void st_cg_f32(float * p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ uint16_t ld_na_ef_u16(const uint16_t * p, uint64_t policy) {
    uint16_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v) : "l"(p), "l"(policy));
    return v;
}

static __device__ __forceinline__ uint32_t ld_na_ef_u32(const uint32_t * p, uint64_t policy) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(policy));
    return v;
}

// Unpack 64 int8 elements (half h in {0,1} -> 16 linear uint32 quads Q=0..15) from IMMA-permuted Xq[u*128].
// k_act_s128_rot256/128 stores linear quad q in [0..31] at out_u32[((q & 3) << 3) | (q >> 2)].
// Thus the 4 uint4 vectors at (Xq_u + h*16 + {0,32,64,96}) contain ALL 16 quads for half h!
static __device__ __forceinline__ void load_xq_perm64(
        const int8_t * __restrict__ Xq_u,
        int h,
        uint32_t (&xq)[16]) {
    const uint4 * const p = reinterpret_cast<const uint4 *>(Xq_u) + h;
    const uint4 v0 = __ldg(p + 0);
    const uint4 v1 = __ldg(p + 2);
    const uint4 v2 = __ldg(p + 4);
    const uint4 v3 = __ldg(p + 6);
    xq[ 0] = v0.x; xq[ 1] = v1.x; xq[ 2] = v2.x; xq[ 3] = v3.x;
    xq[ 4] = v0.y; xq[ 5] = v1.y; xq[ 6] = v2.y; xq[ 7] = v3.y;
    xq[ 8] = v0.z; xq[ 9] = v1.z; xq[10] = v2.z; xq[11] = v3.z;
    xq[12] = v0.w; xq[13] = v1.w; xq[14] = v2.w; xq[15] = v3.w;
}

static __device__ __forceinline__ float apply_glu_single(
        float g, float u, enum ggml_glu_op glu_op, float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return u * ggml_cuda_op_silu_single(g);
        case GGML_GLU_OP_GEGLU:        return u * ggml_cuda_op_gelu_single(g);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(g, u);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(g, u, glu_limit);
        default:                       return u * g;
    }
}

static __device__ __forceinline__ void cp_async16_ef(void * smem, const void * gmem, uint64_t policy) {
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(dst), "l"(gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem), "l"(policy) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ uint32_t q8_pack4(float v0, float v1, float v2, float v3, float inv_s) {
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    return (uint32_t) (uint8_t) (int8_t) q0
        | ((uint32_t) (uint8_t) (int8_t) q1 <<  8)
        | ((uint32_t) (uint8_t) (int8_t) q2 << 16)
        | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
}

static __device__ __forceinline__ float inline_wht128_q8(
        const float * __restrict__ x_blk,
        uint8_t * __restrict__ s_xq_warp,
        int lane) {
    const float4 f = __ldg(reinterpret_cast<const float4 *>(x_blk + lane * 4));
    const uint32_t sw = ai4_dev_sign_bits[lane >> 3];
    const int sbase = (lane & 7) << 2;
    constexpr float nrm = 0.08838834764831845f;

    float v0 = f.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    float v1 = f.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    float v2 = f.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    float v3 = f.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);

    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, m);
        const bool hi = (lane & m) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

    const float dx    = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    reinterpret_cast<uint32_t *>(s_xq_warp)[lane] = q8_pack4(v0, v1, v2, v3, inv_s);
    __syncwarp();
    return dx;
}

template <int Q>
static __device__ __forceinline__ uint32_t extract_reg26(const uint32_t (&w)[13]) {
    constexpr int bit = Q * 26;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    if constexpr (bo == 0) {
        return w[wi];
    } else if constexpr (bo <= 6) {
        return w[wi] >> bo;
    } else {
        return __funnelshift_r(w[wi], w[wi + 1], bo);
    }
}

static __device__ __forceinline__ uint32_t apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4   = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4 = (s4 * 0x00204081u) & 0x01010101u;
    return (p0123 ^ (add4 * 255u)) + add4;
}

template <int Q>
static __device__ __forceinline__ void dp4a_quad_step_1(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        int & acc_i) {
    const uint32_t bits26 = extract_reg26<Q>(w);
    const uint32_t p01    = (uint32_t) s_lut_u16[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut_u16[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    const uint32_t w0123  = apply_sign_4x_s8(p0123, bits26);
    acc_i = __dp4a((int) w0123, (int) xq[Q], acc_i);
}

template <size_t... Qs>
static __device__ __forceinline__ void dp4a_quads_1(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        int & acc_i,
        std::index_sequence<Qs...>) {
    (dp4a_quad_step_1<(int) Qs>(w, s_lut_u16, xq, acc_i), ...);
}

static __device__ __forceinline__ float unit_dot_dp4a_ef(
        const uint8_t  * __restrict__ unit_ptr,
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        float dx,
        int h,
        int m,
        int unit_odd,
        uint64_t pol) {
    const size_t d_off = unit_odd ? 0u  : 1664u;
    const size_t w_off = unit_odd ? 32u : 0u;

    const uint16_t d_bits = ld_na_ef_u16(reinterpret_cast<const uint16_t *>(unit_ptr + d_off) + m, pol);
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + w_off) + h * (13 * 16) + m;

    uint32_t w[13];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = ld_na_ef_u32(words_hm + i * 16, pol);
    }

    int acc_i = 0;
    dp4a_quads_1(w, s_lut_u16, xq, acc_i, std::make_index_sequence<16>{});
    return __int2float_rn(acc_i) * (__half2float(__ushort_as_half(d_bits)) * dx);
}

template <int Q, int T>
static __device__ __forceinline__ void dp4a_quad_step_t(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t * __restrict__ s_xq_u32, // stride 32 uint32s per token (128 B)
        int h_off,                              // h * 16
        int (&acc_i)[T]) {
    const uint32_t bits26 = extract_reg26<Q>(w);
    const uint32_t p01    = (uint32_t) s_lut_u16[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut_u16[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    const uint32_t w0123  = apply_sign_4x_s8(p0123, bits26);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        // All 16 lanes in half h read the exact same s_xq word -> 16-way broadcast (0 bank conflicts!)
        const uint32_t xv = s_xq_u32[t * 32 + h_off + Q];
        acc_i[t] = __dp4a((int) w0123, (int) xv, acc_i[t]);
    }
}

template <int T, size_t... Qs>
static __device__ __forceinline__ void dp4a_quads_t(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t * __restrict__ s_xq_u32,
        int h_off,
        int (&acc_i)[T],
        std::index_sequence<Qs...>) {
    (dp4a_quad_step_t<(int) Qs, T>(w, s_lut_u16, s_xq_u32, h_off, acc_i), ...);
}

template <int PARITY, int T>
static __device__ __forceinline__ void unit_dot_dp4a_t(
        const uint8_t  * __restrict__ unit_ptr,
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t * __restrict__ s_xq_u32,
        const float    * __restrict__ s_dx_t, // [T] floats
        int h,
        int m,
        int unit_odd,
        float (&total)[T]) {
    const size_t d_off = (PARITY == 0) ? 1664u : ((PARITY == 1) ? 0u  : (unit_odd ? 0u  : 1664u));
    const size_t w_off = (PARITY == 0) ? 0u    : ((PARITY == 1) ? 32u : (unit_odd ? 32u : 0u));

    const uint16_t d_bits = ld_nc_na_u16(reinterpret_cast<const uint16_t *>(unit_ptr + d_off) + m);
    const float    d_w    = __half2float(__ushort_as_half(d_bits));
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + w_off) + h * (13 * 16) + m;

    uint32_t w[13];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = ld_nc_na_u32(words_hm + i * 16);
    }

    int acc_i[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc_i[t] = 0;
    }
    dp4a_quads_t<T>(w, s_lut_u16, s_xq_u32, h * 16, acc_i, std::make_index_sequence<16>{});

#pragma unroll
    for (int t = 0; t < T; ++t) {
        total[t] += __int2float_rn(acc_i[t]) * (d_w * s_dx_t[t]);
    }
}

struct JOffs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ JOffs make_j_offs(int jh, int g, int t) {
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

static __device__ __forceinline__ uint32_t decode_2pairs_smem(
        const uint32_t * __restrict__ sw,
        const uint16_t * __restrict__ s_lut,
        int idx0, int idx1, int bo) {
    const uint32_t bits26 = __funnelshift_r(sw[idx0], sw[idx1], bo);
    const uint32_t p01    = (uint32_t) s_lut[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    return apply_sign_4x_s8(p0123, bits26);
}

static __device__ __forceinline__ void decode_a_frag_smem(
        const uint32_t * __restrict__ sw_half,
        const uint16_t * __restrict__ s_lut,
        const JOffs & jo,
        uint32_t (&a)[4]) {
    a[0] = decode_2pairs_smem(sw_half, s_lut, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = decode_2pairs_smem(sw_half, s_lut, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = decode_2pairs_smem(sw_half, s_lut, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = decode_2pairs_smem(sw_half, s_lut, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

static __device__ __forceinline__ void mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
}

static __device__ __forceinline__ void mma_s8_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// KERNEL 1: Single-Launch Inline-WHT + dp4a Dense Verify Kernel (T = 2..8, SPLIT_K in {false, true})
//   Zero separate WHT/quant launch, zero weight SMEM, 4 KB SMEM LUT, zero-memset deterministic SK=2!
// =================================================================================================
template <int KW, int RB, int T, bool SPLIT_K>
static __global__ void __launch_bounds__(KW * 32, (KW == 3) ? 8 : 6)
k_ai65nl_verify_dp4a(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        float         * __restrict__ sk_part,
        int32_t       * __restrict__ sk_cnt,
        int M,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(T >= 2 && T <= 8, "T in 2..8");
    static_assert(RB == 128 || RB == 256, "RB in {128, 256}");

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    // Per-warp s_xq: for RB=256, layout is [2 units][T tokens][128 B] so unit u2 has contiguous [T][32] uint32s!
    // Per-warp s_dx: [2 units][T] floats (for RB=128: [1][T]).
    constexpr int U_PER_B    = (RB == 256) ? 2 : 1;
    constexpr int XQ_W_BYTES = U_PER_B * T * 128;
    constexpr int DX_W_FLOATS = U_PER_B * T;
    uint8_t * const s_xq_base = smem + AI65_LUT_BYTES;
    float   * const s_dx_base = reinterpret_cast<float *>(s_xq_base + KW * XQ_W_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += KW * 32) {
        reinterpret_cast<uint4 *>(s_lut_u16)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int slab  = (int) blockIdx.x;
    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_bytes = (int64_t) nk * AI65_UNIT_BYTES;
    const uint8_t * const W_slab = W + (int64_t) slab * slab_bytes;

    int b_beg = 0;
    int b_end = n_rot;
    if constexpr (SPLIT_K) {
        const int half_b = n_rot >> 1;
        b_beg = (blockIdx.y == 0) ? 0 : half_b;
        b_end = (blockIdx.y == 0) ? half_b : n_rot;
    }

    uint8_t * const s_xq_u0 = s_xq_base + warp * XQ_W_BYTES;
    uint8_t * const s_xq_u1 = s_xq_u0 + ((RB == 256) ? (T * 128) : 0);
    float   * const s_dx_u0 = s_dx_base + warp * DX_W_FLOATS;
    float   * const s_dx_u1 = s_dx_u0 + ((RB == 256) ? T : 0);

    float total[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        total[t] = 0.0f;
    }

    for (int b = b_beg + warp; b < b_end; b += KW) {
        if constexpr (RB == 256) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                // inline_wht256_q8 writes 256 contiguous bytes; split into u0[t] and u1[t] via lane < 16!
                const float * x_blk = X + (int64_t) t * K + (int64_t) b * 256;
                const float4 f0 = __ldg(reinterpret_cast<const float4 *>(x_blk + lane * 8));
                const float4 f1 = __ldg(reinterpret_cast<const float4 *>(x_blk + lane * 8 + 4));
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

                float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

                const float dx    = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const uint32_t q0 = q8_pack4(v[0], v[1], v[2], v[3], inv_s);
                const uint32_t q1 = q8_pack4(v[4], v[5], v[6], v[7], inv_s);

                uint8_t * const dst_u = (lane < 16) ? (s_xq_u0 + t * 128) : (s_xq_u1 + t * 128);
                reinterpret_cast<uint2 *>(dst_u)[lane & 15] = make_uint2(q0, q1);
                if (lane == 0)  s_dx_u0[t] = dx;
                if (lane == 16) s_dx_u1[t] = dx;
            }
            __syncwarp();
            const uint8_t * const W_u0 = W_slab + (int64_t) b * (2 * AI65_UNIT_BYTES);
            unit_dot_dp4a_t<0, T>(W_u0, s_lut_u16, reinterpret_cast<const uint32_t *>(s_xq_u0), s_dx_u0, h, m, 0, total);
            unit_dot_dp4a_t<1, T>(W_u0 + AI65_UNIT_BYTES, s_lut_u16, reinterpret_cast<const uint32_t *>(s_xq_u1), s_dx_u1, h, m, 1, total);
        } else {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float dx = inline_wht128_q8(X + (int64_t) t * K + (int64_t) b * 128, s_xq_u0 + t * 128, lane);
                if (lane == 0) s_dx_u0[t] = dx;
            }
            __syncwarp();
            const uint8_t * const W_u = W_slab + (int64_t) b * AI65_UNIT_BYTES;
            unit_dot_dp4a_t<-1, T>(W_u, s_lut_u16, reinterpret_cast<const uint32_t *>(s_xq_u0), s_dx_u0, h, m, b & 1, total);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        total[t] += __shfl_xor_sync(0xffffffffu, total[t], 16);
    }
    __syncthreads();

    // Reuse s_lut (4096 B) for cross-warp reduction: [KW][T][16] floats <= 4 * 8 * 16 * 4 = 2048 B!
    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            s_red[(warp * T + t) * 16 + m] = total[t];
        }
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        for (int idx = tid; idx < T * 16; idx += KW * 32) {
            const int t_idx = idx >> 4;
            const int row   = idx & 15;
            float sum = s_red[t_idx * 16 + row];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                sum += s_red[(w * T + t_idx) * 16 + row];
            }
            Y[(int64_t) t_idx * M + slab * 16 + row] = sum;
        }
    } else {
        const int sk = (int) blockIdx.y;
        float * const my_part = sk_part + ((int64_t) slab * 2 + sk) * 128;
        for (int idx = tid; idx < T * 16; idx += KW * 32) {
            const int t_idx = idx >> 4;
            const int row   = idx & 15;
            float sum = s_red[t_idx * 16 + row];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                sum += s_red[(w * T + t_idx) * 16 + row];
            }
            st_cg_f32(&my_part[idx], sum);
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_prev;
        if (tid == 0) {
            s_prev = atomicAdd(&sk_cnt[slab], 1);
        }
        __syncthreads();

        if (s_prev == 1) {
            if (tid == 0) {
                sk_cnt[slab] = 0;
            }
            const float * const p0 = sk_part + ((int64_t) slab * 2 + 0) * 128;
            const float * const p1 = sk_part + ((int64_t) slab * 2 + 1) * 128;
            for (int idx = tid; idx < T * 16; idx += KW * 32) {
                const int t_idx = idx >> 4;
                const int row   = idx & 15;
                Y[(int64_t) t_idx * M + slab * 16 + row] = ld_cg_f32(&p0[idx]) + ld_cg_f32(&p1[idx]);
            }
        }
    }
#else
    (void) W; (void) X; (void) Y; (void) sk_part; (void) sk_cnt; (void) M; (void) K;
#endif
}

// =================================================================================================
// KERNEL 2: Pre-Quantized IMMA.16832.S8 Dense Verify Kernel (T = 2..8, 4 KB SMEM LUT, S256, SK=2)
//   Reuses ai_prep_cache (either AI65 S128 or cross-format AI4_PREP_PLAIN!), zero-memset SK=2!
// =================================================================================================
template <int WARPS, bool S256, bool SPLIT_K, bool MAX_SHM = false, int CG = 1>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 4 : 3)
k_ai65nl_verify_imma(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        float         * __restrict__ sk_part,
        int32_t       * __restrict__ sk_cnt,
        int M,
        int N,
        int K,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(CG == 1 || (CG == 2 && !SPLIT_K), "CG=2 requires !SPLIT_K");
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring_base = smem + AI65_LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int slab = (int) blockIdx.x;
    const int nk   = K >> 7;
    const int nk_s = S256 ? (K >> 8) : nk;
    const uint8_t * const W_slab = W + (int64_t) slab * nk * AI65_UNIT_BYTES;

    int u_beg = 0;
    int u_end = nk;
    if constexpr (SPLIT_K) {
        const int half_u = nk >> 1;
        u_beg = (blockIdx.y == 0) ? 0 : half_u;
        u_end = (blockIdx.y == 0) ? half_u : nk;
    }

    bool has_n[CG];
    const int8_t * xr[CG];
    const float  * xs0[CG];
    const float  * xs1[CG];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        const int tok = cg * 8 + g;
        has_n[cg] = (tok < N);
        xr[cg]    = Xq + (has_n[cg] ? (int64_t) tok : 0) * K + t * 32;
        const int c0 = cg * 8 + 2 * t;
        const int c1 = c0 + 1;
        xs0[cg]   = (c0 < N) ? (Xs + (int64_t) c0 * nk_s) : nullptr;
        xs1[cg]   = (c1 < N) ? (Xs + (int64_t) c1 * nk_s) : nullptr;
    }

    const JOffs jo0 = make_j_offs(0, g, t);
    const JOffs jo1 = make_j_offs(1, g, t);

    uint8_t * const warp_ring = ring_base + warp * (2 * AI65_UNIT_BYTES);
    auto load_unit = [&](int u, int stage) {
        const uint64_t pol = l2_evict_first();
        uint8_t       * dst = warp_ring + stage * AI65_UNIT_BYTES;
        const uint8_t * src = W_slab + (int64_t) u * AI65_UNIT_BYTES;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            if (idx < 106) {
                if (i < 3 && ef256) {
                    amp_cp_async_cg16_ef256(dst + idx * 16, src + idx * 16, pol);
                } else {
                    cp_async16_ef(dst + idx * 16, src + idx * 16, pol);
                }
            }
        }
        cp_async_commit();
    };

    float acc[CG][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        acc[cg][0] = 0.0f; acc[cg][1] = 0.0f; acc[cg][2] = 0.0f; acc[cg][3] = 0.0f;
    }
    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    const int u0 = u_beg + warp;
    if (u0 < u_end) {
        load_unit(u0, 0);
    }

    auto ldx_u = [&](int u, uint4 (&v0)[CG], uint4 (&v1)[CG]) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            if (has_n[cg] && u < u_end) {
                const uint4 * src = reinterpret_cast<const uint4 *>(xr[cg] + (int64_t) u * 128);
                v0[cg] = __ldg(src);
                v1[cg] = __ldg(src + 1);
            } else {
                v0[cg] = make_uint4(0u, 0u, 0u, 0u);
                v1[cg] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    uint4 nx0[CG], nx1[CG];
    ldx_u(u0, nx0, nx1);

    int stage = 0;
    for (int u = u0; u < u_end; u += WARPS) {
        const int u_next = u + WARPS;
        if (u_next < u_end) {
            load_unit(u_next, stage ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t  * unit_s = warp_ring + stage * AI65_UNIT_BYTES;
        const int        u_odd  = u & 1;
        const half     * sd     = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
        const uint32_t * sw_h0  = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
        const uint32_t * sw_h1  = sw_h0 + 13 * 16;

        const float d0 = __half2float(sd[g]);
        const float d1 = __half2float(sd[g + 8]);

        uint4 x0[CG], x1[CG];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            x0[cg] = nx0[cg];
            x1[cg] = nx1[cg];
        }
        ldx_u(u_next, nx0, nx1);

        int p[CG][4];
        uint32_t a[4];
        decode_a_frag_smem(sw_h0, s_lut, jo0, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_magic(p[cg], a, x0[cg].x, x0[cg].y, MAGIC_I2F); }
        decode_a_frag_smem(sw_h0, s_lut, jo1, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_acc(p[cg], a, x0[cg].z, x0[cg].w); }
        decode_a_frag_smem(sw_h1, s_lut, jo0, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_acc(p[cg], a, x1[cg].x, x1[cg].y); }
        decode_a_frag_smem(sw_h1, s_lut, jo1, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_acc(p[cg], a, x1[cg].z, x1[cg].w); }

        const int us = S256 ? (u >> 1) : u;
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const float dx0 = xs0[cg] ? __ldg(xs0[cg] + us) : 0.0f;
            const float dx1 = xs1[cg] ? __ldg(xs1[cg] + us) : 0.0f;
            acc[cg][0] = __fmaf_rn(__int_as_float(p[cg][0]) - MAGIC_SUB, d0 * dx0, acc[cg][0]);
            acc[cg][1] = __fmaf_rn(__int_as_float(p[cg][1]) - MAGIC_SUB, d0 * dx1, acc[cg][1]);
            acc[cg][2] = __fmaf_rn(__int_as_float(p[cg][2]) - MAGIC_SUB, d1 * dx0, acc[cg][2]);
            acc[cg][3] = __fmaf_rn(__int_as_float(p[cg][3]) - MAGIC_SUB, d1 * dx1, acc[cg][3]);
        }

        stage ^= 1;
    }

    cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(ring_base);
    if (warp > 0) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[(((warp - 1) * CG + cg) * 4 + k) * 32 + lane] = acc[cg][k];
            }
        }
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc[cg][k] += red[((w * CG + cg) * 4 + k) * 32 + lane];
                    }
                }
            }
            const int r0 = slab * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                const int c0 = cg * 8 + 2 * t;
                const int c1 = c0 + 1;
                if (c0 < N) {
                    Y[(int64_t) c0 * M + r0] = acc[cg][0];
                    Y[(int64_t) c0 * M + r1] = acc[cg][2];
                }
                if (c1 < N) {
                    Y[(int64_t) c1 * M + r0] = acc[cg][1];
                    Y[(int64_t) c1 * M + r1] = acc[cg][3];
                }
            }
        }
    } else {
        const int sk = (int) blockIdx.y;
        float * const my_part = sk_part + ((int64_t) slab * 2 + sk) * 128;
        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[0][k] += red[(w * 4 + k) * 32 + lane];
                }
            }
            const int c0 = 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                st_cg_f32(&my_part[c0 * 16 + g],     acc[0][0]);
                st_cg_f32(&my_part[c0 * 16 + g + 8], acc[0][2]);
            }
            if (c1 < N) {
                st_cg_f32(&my_part[c1 * 16 + g],     acc[0][1]);
                st_cg_f32(&my_part[c1 * 16 + g + 8], acc[0][3]);
            }
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_prev;
        if (tid == 0) {
            s_prev = atomicAdd(&sk_cnt[slab], 1);
        }
        __syncthreads();

        if (s_prev == 1) {
            if (tid == 0) {
                sk_cnt[slab] = 0;
            }
            const float * const p0 = sk_part + ((int64_t) slab * 2 + 0) * 128;
            const float * const p1 = sk_part + ((int64_t) slab * 2 + 1) * 128;
            for (int idx = tid; idx < N * 16; idx += WARPS * 32) {
                const int n_idx = idx >> 4;
                const int row   = idx & 15;
                Y[(int64_t) n_idx * M + slab * 16 + row] = ld_cg_f32(&p0[idx]) + ld_cg_f32(&p1[idx]);
            }
        }
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) sk_part; (void) sk_cnt; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// KERNEL 3: Single-Launch Grouped IMMA.16832.S8 Dense Verify (up to 6 projections sharing src1)
//   Eliminates n-1 launches & SM underfill on Inkling L18..L23 (q + gate + k + v + rel = 536 slabs!)
// =================================================================================================
template <int WARPS, bool S256, int CG = 1>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 4 : 3)
k_ai65nl_verify_imma_group(
        GrpDesc desc,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        int N,
        int K,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring_base = smem + AI65_LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int gslab = (int) blockIdx.x;
    int proj = 0;
    int prev_end = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        if (j < desc.n_grp && gslab >= desc.slab_end[j]) {
            proj     = j + 1;
            prev_end = desc.slab_end[j];
        }
    }
    if (proj >= desc.n_grp) {
        return;
    }
    const int slab  = gslab - prev_end;
    const int M_out = desc.M_out[proj];
    const uint8_t * const W = desc.W[proj];
    float         * const Y = desc.Y[proj];

    const int nk   = K >> 7;
    const int nk_s = S256 ? (K >> 8) : nk;
    const uint8_t * const W_slab = W + (int64_t) slab * nk * AI65_UNIT_BYTES;

    bool has_n[CG];
    const int8_t * xr[CG];
    const float  * xs0[CG];
    const float  * xs1[CG];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        const int tok = cg * 8 + g;
        has_n[cg] = (tok < N);
        xr[cg]    = Xq + (has_n[cg] ? (int64_t) tok : 0) * K + t * 32;
        const int c0 = cg * 8 + 2 * t;
        const int c1 = c0 + 1;
        xs0[cg]   = (c0 < N) ? (Xs + (int64_t) c0 * nk_s) : nullptr;
        xs1[cg]   = (c1 < N) ? (Xs + (int64_t) c1 * nk_s) : nullptr;
    }

    const JOffs jo0 = make_j_offs(0, g, t);
    const JOffs jo1 = make_j_offs(1, g, t);

    uint8_t * const warp_ring = ring_base + warp * (2 * AI65_UNIT_BYTES);
    auto load_unit = [&](int u, int stage) {
        const uint64_t pol = l2_evict_first();
        uint8_t       * dst = warp_ring + stage * AI65_UNIT_BYTES;
        const uint8_t * src = W_slab + (int64_t) u * AI65_UNIT_BYTES;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            if (idx < 106) {
                if (i < 3 && ef256) {
                    amp_cp_async_cg16_ef256(dst + idx * 16, src + idx * 16, pol);
                } else {
                    cp_async16_ef(dst + idx * 16, src + idx * 16, pol);
                }
            }
        }
        cp_async_commit();
    };

    float acc[CG][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        acc[cg][0] = 0.0f; acc[cg][1] = 0.0f; acc[cg][2] = 0.0f; acc[cg][3] = 0.0f;
    }
    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    const int u0 = warp;
    if (u0 < nk) {
        load_unit(u0, 0);
    }

    auto ldx_u = [&](int u, uint4 (&v0)[CG], uint4 (&v1)[CG]) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            if (has_n[cg] && u < nk) {
                const uint4 * src = reinterpret_cast<const uint4 *>(xr[cg] + (int64_t) u * 128);
                v0[cg] = __ldg(src);
                v1[cg] = __ldg(src + 1);
            } else {
                v0[cg] = make_uint4(0u, 0u, 0u, 0u);
                v1[cg] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    uint4 nx0[CG], nx1[CG];
    ldx_u(u0, nx0, nx1);

    int stage = 0;
    for (int u = u0; u < nk; u += WARPS) {
        const int u_next = u + WARPS;
        if (u_next < nk) {
            load_unit(u_next, stage ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t  * unit_s = warp_ring + stage * AI65_UNIT_BYTES;
        const int        u_odd  = u & 1;
        const half     * sd     = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
        const uint32_t * sw_h0  = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
        const uint32_t * sw_h1  = sw_h0 + 13 * 16;

        const float d0 = __half2float(sd[g]);
        const float d1 = __half2float(sd[g + 8]);

        uint4 x0[CG], x1[CG];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            x0[cg] = nx0[cg];
            x1[cg] = nx1[cg];
        }
        ldx_u(u_next, nx0, nx1);

        int p[CG][4];
        uint32_t a[4];
        decode_a_frag_smem(sw_h0, s_lut, jo0, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_magic(p[cg], a, x0[cg].x, x0[cg].y, MAGIC_I2F); }
        decode_a_frag_smem(sw_h0, s_lut, jo1, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_acc(p[cg], a, x0[cg].z, x0[cg].w); }
        decode_a_frag_smem(sw_h1, s_lut, jo0, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_acc(p[cg], a, x1[cg].x, x1[cg].y); }
        decode_a_frag_smem(sw_h1, s_lut, jo1, a);
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) { mma_s8_acc(p[cg], a, x1[cg].z, x1[cg].w); }

        const int us = S256 ? (u >> 1) : u;
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const float dx0 = xs0[cg] ? __ldg(xs0[cg] + us) : 0.0f;
            const float dx1 = xs1[cg] ? __ldg(xs1[cg] + us) : 0.0f;
            acc[cg][0] = __fmaf_rn(__int_as_float(p[cg][0]) - MAGIC_SUB, d0 * dx0, acc[cg][0]);
            acc[cg][1] = __fmaf_rn(__int_as_float(p[cg][1]) - MAGIC_SUB, d0 * dx1, acc[cg][1]);
            acc[cg][2] = __fmaf_rn(__int_as_float(p[cg][2]) - MAGIC_SUB, d1 * dx0, acc[cg][2]);
            acc[cg][3] = __fmaf_rn(__int_as_float(p[cg][3]) - MAGIC_SUB, d1 * dx1, acc[cg][3]);
        }

        stage ^= 1;
    }

    cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(ring_base);
    if (warp > 0) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[(((warp - 1) * CG + cg) * 4 + k) * 32 + lane] = acc[cg][k];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[cg][k] += red[((w * CG + cg) * 4 + k) * 32 + lane];
                }
            }
        }
        const int r0 = slab * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int c0 = cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                Y[(int64_t) c0 * M_out + r0] = acc[cg][0];
                Y[(int64_t) c0 * M_out + r1] = acc[cg][2];
            }
            if (c1 < N) {
                Y[(int64_t) c1 * M_out + r0] = acc[cg][1];
                Y[(int64_t) c1 * M_out + r1] = acc[cg][3];
            }
        }
    }
#else
    (void) desc; (void) Xq; (void) Xs; (void) N; (void) K;
#endif
}

// =================================================================================================
// Local A8_H_s128 Prep Kernel (bit-identical to ai65-coop128.cu, populates ai_prep_cache!)
// =================================================================================================
static __device__ __forceinline__ float4 load_f4(const float * p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const float4 *>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool ALIGNED16, bool QPTX = false>
static __global__ void __launch_bounds__(256) k_act_s128_rot256(
        const float * __restrict__ X, int8_t * __restrict__ Xq, float * __restrict__ Xs, int K, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nblocks = K >> 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g_warp = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    if (g_warp >= T * nblocks) return;
    const int tok = g_warp / nblocks;
    const int blk = g_warp - tok * nblocks;
    const int64_t x_base = (int64_t) tok * K + (int64_t) blk * 256 + lane * 8;
    const float4 f0 = load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = load_f4(X + x_base + 4, ALIGNED16);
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
    for (int q = 0; q < 8; ++q) amax = fmaxf(amax, fabsf(v[q]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    if (hl == 0) Xs[(int64_t) tok * (K >> 7) + u] = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = QPTX ? amp_q8_pack4_rn_clamp127(v[0], v[1], v[2], v[3], inv_s)
                             : q8_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t w1 = QPTX ? amp_q8_pack4_rn_clamp127(v[4], v[5], v[6], v[7], inv_s)
                             : q8_pack4(v[4], v[5], v[6], v[7], inv_s);
    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) tok * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
#else
    (void) X; (void) Xq; (void) Xs; (void) K; (void) T;
#endif
}

template <bool ALIGNED16, bool QPTX = false>
static __global__ void __launch_bounds__(256) k_act_s128_rot128(
        const float * __restrict__ X, int8_t * __restrict__ Xq, float * __restrict__ Xs, int K, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nblocks = K >> 7;
    const int tid = threadIdx.x;
    const int hl = tid & 15;
    const int g_hw = blockIdx.x * (blockDim.x >> 4) + (tid >> 4);
    if (g_hw >= T * nblocks) return;
    const int tok = g_hw / nblocks;
    const int blk = g_hw - tok * nblocks;
    const int64_t x_base = (int64_t) tok * K + (int64_t) blk * 128 + hl * 8;
    const float4 f0 = load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = load_f4(X + x_base + 4, ALIGNED16);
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
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if ((q & h) == 0) {
                const float a = v[q], b = v[q + h];
                v[q] = a + b;
                v[q + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
        const float sign = (hl & m) ? -1.0f : 1.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            if constexpr (QPTX) {
                v[q] = amp_fwht_butterfly_fma(v[q], o, sign);
            } else {
                v[q] = (hl & m) ? (o - v[q]) : (v[q] + o);
            }
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) amax = fmaxf(amax, fabsf(v[q]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    if (hl == 0) Xs[(int64_t) tok * nblocks + blk] = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = QPTX ? amp_q8_pack4_rn_clamp127(v[0], v[1], v[2], v[3], inv_s)
                             : q8_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t w1 = QPTX ? amp_q8_pack4_rn_clamp127(v[4], v[5], v[6], v[7], inv_s)
                             : q8_pack4(v[4], v[5], v[6], v[7], inv_s);
    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) tok * K + blk * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
#else
    (void) X; (void) Xq; (void) Xs; (void) K; (void) T;
#endif
}

static void launch_act_s128(const float * X, int8_t * Xq, float * Xs, int K, int T, cudaStream_t stream) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    const bool qptx      = ggml_cuda_amp_qptx_on();
    if ((K & 255) == 0) {
        const int tot_warps = T * (K >> 8);
        const int nthr   = (tot_warps <= 82) ? 32 : 256;
        const int w_cta  = nthr >> 5;
        const int blocks = (tot_warps + w_cta - 1) / w_cta;
        if (qptx) {
            if (aligned16) k_act_s128_rot256<true,  true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
            else           k_act_s128_rot256<false, true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
        } else {
            if (aligned16) k_act_s128_rot256<true,  false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
            else           k_act_s128_rot256<false, false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
        }
    } else {
        const int tot_hw = T * (K >> 7);
        const int nthr   = (tot_hw <= 164) ? 32 : 256;
        const int hw_cta = nthr >> 4;
        const int blocks = (tot_hw + hw_cta - 1) / hw_cta;
        if (qptx) {
            if (aligned16) k_act_s128_rot128<true,  true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
            else           k_act_s128_rot128<false, true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
        } else {
            if (aligned16) k_act_s128_rot128<true,  false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
            else           k_act_s128_rot128<false, false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
        }
    }
}

// =================================================================================================
// ai_prep_cache Lookup & Cached Prep Helpers
// =================================================================================================
static bool prep_cache_lookup(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * key,
        const void * X,
        int T,
        int K,
        int8_t * & q_out,
        float  * & s_out,
        bool     & is_s256_out) {
    if (key == nullptr || !ai65vf_prep_cache_on() || ctx.scratch_borrowed || ctx.curr_stream_no != 0 ||
            key->data != X || T <= 0 || T > 32) {
        return false;
    }
    const bool is_256 = (K & 255) == 0;
    const int exact_layout = is_256 ? AI65_LAYOUT_S128_256 : AI65_LAYOUT_S128_128;
    const bool alias = (key->op == GGML_OP_RESHAPE || key->op == GGML_OP_VIEW) && key->src[0] != nullptr &&
                       key->src[0]->data == key->data && ggml_is_contiguous(key) && ggml_is_contiguous(key->src[0]);

    auto & pc = ctx.ai_prep_cache;
    // Pass 1: exact S128 match (or AI4_PREP_PLAIN_128 for K % 256 != 0, which is bit-identical!)
    {
        const size_t ns    = (size_t) T * (size_t) (K >> 7);
        const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
        const size_t bytes = q_off + (size_t) T * (size_t) K;
        for (auto & c : pc.entries) {
            const bool key_match = (c.src1 == key) || (alias && c.src1 == key->src[0]);
            const bool lay_match = (c.layout == exact_layout) || (!is_256 && c.layout == AI4_LAYOUT_PLAIN_128);
            if (c.epoch == ctx.graph_epoch && key_match && c.data == key->data &&
                    c.n_rows == T && c.k == K && lay_match && c.dev == ctx.device &&
                    c.ptr != nullptr && c.cap >= bytes) {
                c.last_use = ++pc.tick;
                ctx.fusion_stats.ai_prep_hits++;
                s_out = reinterpret_cast<float *>(c.ptr);
                q_out = reinterpret_cast<int8_t *>(c.ptr + q_off);
                is_s256_out = false;
                return true;
            }
        }
    }
    // Pass 2: cross-format AI4_PREP_PLAIN_256 hit (written by AIT2/3/4_U2 attn_q/attn_k on same src1!)
    if (is_256 && ai65vf_cross_plain_on()) {
        const size_t ns    = (size_t) T * (size_t) (K >> 8);
        const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
        const size_t bytes = q_off + (size_t) T * (size_t) K;
        for (auto & c : pc.entries) {
            const bool key_match = (c.src1 == key) || (alias && c.src1 == key->src[0]);
            if (c.epoch == ctx.graph_epoch && key_match && c.data == key->data &&
                    c.n_rows == T && c.k == K && c.layout == AI4_LAYOUT_PLAIN_256 &&
                    c.dev == ctx.device && c.ptr != nullptr && c.cap >= bytes) {
                c.last_use = ++pc.tick;
                ctx.fusion_stats.ai_prep_hits++;
                s_out = reinterpret_cast<float *>(c.ptr);
                q_out = reinterpret_cast<int8_t *>(c.ptr + q_off);
                is_s256_out = true;
                return true;
            }
        }
    }
    return false;
}

static void prep_or_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * key,
        const float * X,
        int T,
        int K,
        ggml_cuda_pool_alloc<int8_t> & qa,
        ggml_cuda_pool_alloc<float>  & sa,
        int8_t * & q_out,
        float  * & s_out,
        bool     & is_s256_out) {
    if (prep_cache_lookup(ctx, key, (const void *) X, T, K, q_out, s_out, is_s256_out)) {
        return;
    }
    is_s256_out = false;
    cudaStream_t stream = ctx.stream();
    const size_t ns    = (size_t) T * (size_t) (K >> 7);
    const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes = q_off + (size_t) T * (size_t) K;
    const bool cacheable = key != nullptr && ai65vf_prep_cache_on() && !ctx.scratch_borrowed &&
                           ctx.curr_stream_no == 0 && key->data == (const void *) X &&
                           bytes <= AI65_PREP_CACHE_BYTES;
    if (cacheable) {
        auto & pc = ctx.ai_prep_cache;
        ggml_backend_cuda_context::ai_prep_entry * e = &pc.entries[0];
        for (auto & c : pc.entries) {
            if (c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
            if (c.last_use < e->last_use) {
                e = &c;
            }
        }
        if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
            if (e->ptr != nullptr) {
                pc.retired.push_back({ e->ptr, e->cap, e->dev });
            }
            const size_t alloc_sz = std::max(AI65_PREP_CACHE_BYTES, bytes);
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device));
            e->cap = alloc_sz;
            e->dev = ctx.device;
        }
        e->src1     = key;
        e->data     = key->data;
        e->epoch    = ctx.graph_epoch;
        e->n_rows   = T;
        e->k        = K;
        e->layout   = ((K & 255) == 0) ? AI65_LAYOUT_S128_256 : AI65_LAYOUT_S128_128;
        e->last_use = ++pc.tick;
        s_out = reinterpret_cast<float *>(e->ptr);
        q_out = reinterpret_cast<int8_t *>(e->ptr + q_off);
    } else {
        qa.alloc((size_t) T * (size_t) K);
        sa.alloc(ns);
        q_out = qa.get();
        s_out = sa.get();
    }
    launch_act_s128(X, q_out, s_out, K, T, stream);
    ctx.fusion_stats.ai_prep_runs++;
}

// =================================================================================================
// Launch Dispatchers
// =================================================================================================
template <int KW, int RB, int T, bool SPLIT_K>
static void launch_dp4a_impl(
        const uint8_t * W, const float * X, float * Y,
        float * sk_part, int32_t * sk_cnt, int M, int K, int device, cudaStream_t stream) {
    constexpr int U_PER_B    = (RB == 256) ? 2 : 1;
    constexpr int smem_bytes = AI65_LUT_BYTES + KW * (U_PER_B * T * 128 + U_PER_B * T * 4);
    const dim3 grid((unsigned) (M / 16), SPLIT_K ? 2u : 1u);
    static std::atomic<uint32_t> done{0};
    set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_verify_dp4a<KW, RB, T, SPLIT_K>),
                      (int) cudaSharedmemCarveoutMaxShared);
    k_ai65nl_verify_dp4a<KW, RB, T, SPLIT_K><<<grid, KW * 32, smem_bytes, stream>>>(
        W, X, Y, sk_part, sk_cnt, M, K);
}

template <int KW, int RB, bool SPLIT_K>
static void launch_dp4a_t(
        const uint8_t * W, const float * X, float * Y,
        float * sk_part, int32_t * sk_cnt, int M, int T, int K, int device, cudaStream_t stream) {
    switch (T) {
        case 2: launch_dp4a_impl<KW, RB, 2, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        case 3: launch_dp4a_impl<KW, RB, 3, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        case 4: launch_dp4a_impl<KW, RB, 4, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        case 5: launch_dp4a_impl<KW, RB, 5, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        case 6: launch_dp4a_impl<KW, RB, 6, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        case 7: launch_dp4a_impl<KW, RB, 7, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        case 8: launch_dp4a_impl<KW, RB, 8, SPLIT_K>(W, X, Y, sk_part, sk_cnt, M, K, device, stream); break;
        default: GGML_ABORT("invalid T for ai65nl verify dp4a");
    }
}

template <int WARPS, bool S256, bool SPLIT_K, bool MAX_SHM = false, int CG = 1>
static void launch_imma_impl(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        float * sk_part, int32_t * sk_cnt, int M, int N, int K, int device, cudaStream_t stream) {
    constexpr int smem_bytes = AI65_LUT_BYTES + WARPS * 2 * AI65_UNIT_BYTES;
    const dim3 grid((unsigned) (M / 16), SPLIT_K ? 2u : 1u);
    static std::atomic<uint32_t> done{0};
    // 17.7 KB SMEM/CTA:
    //   - MAX_SHM=true (MaxShared = 100 KB on sm_86 -> 5 CTAs/SM = 410 CTAs/wave) fits medium-M
    //     shapes (nslabs in (3*nsm, 5*nsm], e.g. 4096x14336 & 5120x17408) in a single wave!
    //   - MAX_SHM=false (50% = 64 KB SMEM + 64 KB L1) keeps Xq hot in L1 for 8192x8192 / 14k / 17k!
    constexpr int carveout = MAX_SHM ? (int) cudaSharedmemCarveoutMaxShared : 50;
    set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_verify_imma<WARPS, S256, SPLIT_K, MAX_SHM, CG>),
                      carveout);
    const bool ef256 = (ggml_cuda_amp_evict_first_mode() == 1);
    k_ai65nl_verify_imma<WARPS, S256, SPLIT_K, MAX_SHM, CG><<<grid, WARPS * 32, smem_bytes, stream>>>(
        W, Xq, Xs, Y, sk_part, sk_cnt, M, N, K, ef256);
}

template <int WARPS, bool S256, int CG = 1>
static void launch_imma_group_impl(
        const GrpDesc & desc, int total_slabs, const int8_t * Xq, const float * Xs,
        int N, int K, int device, cudaStream_t stream) {
    constexpr int smem_bytes = AI65_LUT_BYTES + WARPS * 2 * AI65_UNIT_BYTES;
    static std::atomic<uint32_t> done{0};
    const int carveout = ai65vf_group_maxshm_on() ? (int) cudaSharedmemCarveoutMaxShared : 50;
    set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_verify_imma_group<WARPS, S256, CG>), carveout);
    const bool ef256 = (ggml_cuda_amp_evict_first_mode() == 1);
    k_ai65nl_verify_imma_group<WARPS, S256, CG><<<total_slabs, WARPS * 32, smem_bytes, stream>>>(
        desc, Xq, Xs, N, K, ef256);
}

// =================================================================================================
// KERNEL 3B: Fused IMMA.16832.S8 Dense Gate + Up + GLU Verify Kernel (T = 2..8, 4 KB SMEM LUT)
//   Double-buffers W_gate(u) and W_up(u) in warp_ring (zero extra SMEM), loads Xq & Xs ONCE per u,
//   applies GLU in registers, eliminating duplicate k_act_s128_rot256 + unary_gated_op_kernel!
// =================================================================================================
template <int WARPS, bool S256>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 4 : 3)
k_ai65nl_verify_imma_glu(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int M,
        int N,
        int K,
        enum ggml_glu_op glu_op,
        float glu_limit,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring_base = smem + AI65_LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int slab     = (int) blockIdx.x;
    const int nk       = K >> 7;
    const int nk_s     = S256 ? (K >> 8) : nk;
    const int64_t soff = (int64_t) slab * nk * AI65_UNIT_BYTES;
    const uint8_t * const Wg_slab = W_gate + soff;
    const uint8_t * const Wu_slab = W_up   + soff;

    const bool has_n  = (g < N);
    const int8_t * xr = Xq + (has_n ? (int64_t) g : 0) * K + t * 32;
    const int c0      = 2 * t;
    const int c1      = c0 + 1;
    const float * xs0 = (c0 < N) ? (Xs + (int64_t) c0 * nk_s) : nullptr;
    const float * xs1 = (c1 < N) ? (Xs + (int64_t) c1 * nk_s) : nullptr;

    const JOffs jo0 = make_j_offs(0, g, t);
    const JOffs jo1 = make_j_offs(1, g, t);

    uint8_t * const warp_ring = ring_base + warp * (2 * AI65_UNIT_BYTES);
    auto load_unit = [&](const uint8_t * W_src, int u, int stage) {
        const uint64_t pol = l2_evict_first();
        uint8_t       * dst = warp_ring + stage * AI65_UNIT_BYTES;
        const uint8_t * src = W_src + (int64_t) u * AI65_UNIT_BYTES;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            if (idx < 106) {
                if (i < 3 && ef256) {
                    amp_cp_async_cg16_ef256(dst + idx * 16, src + idx * 16, pol);
                } else {
                    cp_async16_ef(dst + idx * 16, src + idx * 16, pol);
                }
            }
        }
        cp_async_commit();
    };

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    const int u0 = warp;
    if (u0 < nk) {
        load_unit(Wg_slab, u0, 0);
    }

    auto ldx_u = [&](int u, uint4 & v0, uint4 & v1) {
        if (has_n && u < nk) {
            const uint4 * src = reinterpret_cast<const uint4 *>(xr + (int64_t) u * 128);
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0u, 0u, 0u, 0u);
            v1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    uint4 nx0, nx1;
    ldx_u(u0, nx0, nx1);

    auto eval_unit = [&](int stage, int u_odd, const uint4 & x0, const uint4 & x1,
                         float dx0, float dx1, float (&acc)[4]) {
        const uint8_t  * unit_s = warp_ring + stage * AI65_UNIT_BYTES;
        const half     * sd     = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
        const uint32_t * sw_h0  = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
        const uint32_t * sw_h1  = sw_h0 + 13 * 16;

        const float d0 = __half2float(sd[g]);
        const float d1 = __half2float(sd[g + 8]);

        int p[4];
        uint32_t a[4];
        decode_a_frag_smem(sw_h0, s_lut, jo0, a);
        mma_s8_magic(p, a, x0.x, x0.y, MAGIC_I2F);
        decode_a_frag_smem(sw_h0, s_lut, jo1, a);
        mma_s8_acc(p, a, x0.z, x0.w);
        decode_a_frag_smem(sw_h1, s_lut, jo0, a);
        mma_s8_acc(p, a, x1.x, x1.y);
        decode_a_frag_smem(sw_h1, s_lut, jo1, a);
        mma_s8_acc(p, a, x1.z, x1.w);

        acc[0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, d0 * dx0, acc[0]);
        acc[1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, d0 * dx1, acc[1]);
        acc[2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, d1 * dx0, acc[2]);
        acc[3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, d1 * dx1, acc[3]);
    };

    for (int u = u0; u < nk; u += WARPS) {
        const int u_next = u + WARPS;
        const int u_odd  = u & 1;

        load_unit(Wu_slab, u, 1);
        cp_async_wait<1>();
        __syncwarp();

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        const int us   = S256 ? (u >> 1) : u;
        const float dx0 = xs0 ? __ldg(xs0 + us) : 0.0f;
        const float dx1 = xs1 ? __ldg(xs1 + us) : 0.0f;

        eval_unit(0, u_odd, x0, x1, dx0, dx1, acc_g);
        __syncwarp();

        if (u_next < nk) {
            load_unit(Wg_slab, u_next, 0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        ldx_u(u_next, nx0, nx1);
        eval_unit(1, u_odd, x0, x1, dx0, dx1, acc_u);
        __syncwarp();
    }

    cp_async_wait<0>();
    __syncthreads();

    // Cross-warp reduction in ring_base: (WARPS-1) * 8 * 32 * 4 <= 3072 B << WARPS * 2 * 1696 B.
    float * const red = reinterpret_cast<float *>(ring_base);
    if (warp > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            red[((warp - 1) * 8 + k)     * 32 + lane] = acc_g[k];
            red[((warp - 1) * 8 + 4 + k) * 32 + lane] = acc_u[k];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc_g[k] += red[(w * 8 + k)     * 32 + lane];
                acc_u[k] += red[(w * 8 + 4 + k) * 32 + lane];
            }
        }
        const int r0 = slab * 16 + g;
        const int r1 = r0 + 8;
        if (c0 < N) {
            Y[(int64_t) c0 * M + r0] = apply_glu_single(acc_g[0], acc_u[0], glu_op, glu_limit);
            Y[(int64_t) c0 * M + r1] = apply_glu_single(acc_g[2], acc_u[2], glu_op, glu_limit);
        }
        if (c1 < N) {
            Y[(int64_t) c1 * M + r0] = apply_glu_single(acc_g[1], acc_u[1], glu_op, glu_limit);
            Y[(int64_t) c1 * M + r1] = apply_glu_single(acc_g[3], acc_u[3], glu_op, glu_limit);
        }
    }
#else
    (void) W_up; (void) W_gate; (void) Xq; (void) Xs; (void) Y; (void) M; (void) N; (void) K; (void) glu_op; (void) glu_limit;
#endif
}

template <int WARPS, bool S256>
static void launch_imma_glu_impl(
        const uint8_t * W_up, const uint8_t * W_gate, const int8_t * Xq, const float * Xs,
        float * Y, int M, int N, int K, enum ggml_glu_op glu_op, float glu_limit, int device, cudaStream_t stream) {
    constexpr int smem_bytes = AI65_LUT_BYTES + WARPS * 2 * AI65_UNIT_BYTES;
    static std::atomic<uint32_t> done{0};
    set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_verify_imma_glu<WARPS, S256>), 50);
    const bool ef256 = (ggml_cuda_amp_evict_first_mode() == 1);
    k_ai65nl_verify_imma_glu<WARPS, S256><<<(unsigned) (M / 16), WARPS * 32, smem_bytes, stream>>>(
        W_up, W_gate, Xq, Xs, Y, M, N, K, glu_op, glu_limit, ef256);
}

// =================================================================================================
// KERNEL 4: Pre-Quantized T=1 dp4a + L2::evict_first + ai_prep_cache Dense Kernels (4 KB SMEM LUT)
//   Eliminates per-CTA redundant WHT+Q8 quant on large dense matrices (M*K >= 32M), pins Xq in L2
//   via L2::evict_first weight loads, supports SLABS={1,2,4}, zero-memset SPLIT_K=2, Group, & GLU.
// =================================================================================================
template <int WARPS>
static __host__ __device__ constexpr int t1_prequant_minb() {
    if constexpr (WARPS == 3) return 10;
    if constexpr (WARPS == 4) return 8;
    return 4; // WARPS == 8
}

template <int WARPS, bool S256, bool SPLIT_K, int SLABS>
static __global__ void __launch_bounds__(WARPS * 32, t1_prequant_minb<WARPS>())
k_ai65nl_t1_prequant_dp4a(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        float         * __restrict__ sk_part,
        int32_t       * __restrict__ sk_cnt,
        int nslabs,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(!SPLIT_K || SLABS == 1, "SPLIT_K requires SLABS == 1");
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut_u16)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int slab0 = (int) blockIdx.x * SLABS;
    const int nk    = K >> 7;
    const int sk    = SPLIT_K ? (int) blockIdx.y : 0;
    const int u_mid = nk >> 1;
    const int u_beg = SPLIT_K ? (sk == 0 ? 0 : u_mid) : 0;
    const int u_end = SPLIT_K ? (sk == 0 ? u_mid : nk) : nk;
    const int64_t slab_bytes = (int64_t) nk * AI65_UNIT_BYTES;
    const uint64_t pol = l2_evict_first();

    float total[SLABS];
#pragma unroll
    for (int s = 0; s < SLABS; ++s) {
        total[s] = 0.0f;
    }

    for (int u = u_beg + warp; u < u_end; u += WARPS) {
        uint32_t xq[16];
        load_xq_perm64(Xq + (int64_t) u * 128, h, xq);
        const float dx = __ldg(Xs + (S256 ? (u >> 1) : u));
        const int u_odd = u & 1;
#pragma unroll
        for (int s = 0; s < SLABS; ++s) {
            if (SLABS == 1 || (slab0 + s) < nslabs) {
                const uint8_t * const W_u = W + (int64_t) (slab0 + s) * slab_bytes +
                                            (int64_t) u * AI65_UNIT_BYTES;
                total[s] += unit_dot_dp4a_ef(W_u, s_lut_u16, xq, dx, h, m, u_odd, pol);
            }
        }
    }

#pragma unroll
    for (int s = 0; s < SLABS; ++s) {
        total[s] += __shfl_xor_sync(0xffffffffu, total[s], 16);
    }
    __syncthreads();

    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
#pragma unroll
        for (int s = 0; s < SLABS; ++s) {
            s_red[(warp * SLABS + s) * 16 + m] = total[s];
        }
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        if (warp == 0 && lane < 16) {
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                if (SLABS == 1 || (slab0 + s) < nslabs) {
                    float sum = s_red[s * 16 + lane];
#pragma unroll
                    for (int w = 1; w < WARPS; ++w) {
                        sum += s_red[(w * SLABS + s) * 16 + lane];
                    }
                    Y[(slab0 + s) * 16 + lane] = sum;
                }
            }
        }
    } else {
        if (warp == 0) {
            if (lane < 16) {
                float sum = s_red[lane];
#pragma unroll
                for (int w = 1; w < WARPS; ++w) {
                    sum += s_red[w * 16 + lane];
                }
                float * const my_part = sk_part + ((int64_t) slab0 * 2 + sk) * 16;
                st_cg_f32(&my_part[lane], sum);
            }
            __threadfence();
            __syncwarp();
            int prev = 0;
            if (lane == 0) {
                prev = atomicAdd(&sk_cnt[slab0], 1);
            }
            prev = __shfl_sync(0xffffffffu, prev, 0);
            if (prev == 1) {
                if (lane == 0) {
                    sk_cnt[slab0] = 0;
                }
                if (lane < 16) {
                    const float * const p0 = sk_part + ((int64_t) slab0 * 2 + 0) * 16;
                    const float * const p1 = sk_part + ((int64_t) slab0 * 2 + 1) * 16;
                    Y[slab0 * 16 + lane] = ld_cg_f32(&p0[lane]) + ld_cg_f32(&p1[lane]);
                }
            }
        }
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) sk_part; (void) sk_cnt; (void) nslabs; (void) K;
#endif
}

template <int WARPS, bool S256>
static __global__ void __launch_bounds__(WARPS * 32, t1_prequant_minb<WARPS>())
k_ai65nl_t1_prequant_dp4a_group(
        GrpDesc desc,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut_u16)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int g_slab = (int) blockIdx.x;
    int grp = 0;
    int prev_end = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        if (j < desc.n_grp && g_slab >= desc.slab_end[j]) {
            grp = j + 1;
            prev_end = desc.slab_end[j];
        }
    }
    const int slab = g_slab - prev_end;
    const int nk   = K >> 7;
    const uint8_t * const W_slab = desc.W[grp] + (int64_t) slab * nk * AI65_UNIT_BYTES;
    float         * const Y_out  = desc.Y[grp];
    const uint64_t pol = l2_evict_first();

    float total = 0.0f;
    for (int u = warp; u < nk; u += WARPS) {
        uint32_t xq[16];
        load_xq_perm64(Xq + (int64_t) u * 128, h, xq);
        const float dx = __ldg(Xs + (S256 ? (u >> 1) : u));
        total += unit_dot_dp4a_ef(W_slab + (int64_t) u * AI65_UNIT_BYTES, s_lut_u16, xq, dx, h, m, u & 1, pol);
    }

    total += __shfl_xor_sync(0xffffffffu, total, 16);
    __syncthreads();

    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
        s_red[warp * 16 + m] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = s_red[lane];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            sum += s_red[w * 16 + lane];
        }
        Y_out[slab * 16 + lane] = sum;
    }
#else
    (void) desc; (void) Xq; (void) Xs; (void) K;
#endif
}

template <int WARPS, bool S256>
static __global__ void __launch_bounds__(WARPS * 32, t1_prequant_minb<WARPS>())
k_ai65nl_t1_prequant_dp4a_glu(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int K,
        enum ggml_glu_op glu_op,
        float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut_u16)[i] = reinterpret_cast<const uint4 *>(d_pair_lut_u16)[i];
    }
    __syncthreads();

    const int slab = (int) blockIdx.x;
    const int nk   = K >> 7;
    const int64_t slab_off = (int64_t) slab * nk * AI65_UNIT_BYTES;
    const uint64_t pol = l2_evict_first();

    float tot_g = 0.0f;
    float tot_u = 0.0f;
    for (int u = warp; u < nk; u += WARPS) {
        uint32_t xq[16];
        load_xq_perm64(Xq + (int64_t) u * 128, h, xq);
        const float dx = __ldg(Xs + (S256 ? (u >> 1) : u));
        const int64_t off = slab_off + (int64_t) u * AI65_UNIT_BYTES;
        const int u_odd = u & 1;
#pragma unroll 1
        for (int gu = 0; gu < 2; ++gu) {
            const uint8_t * const W_cur = (gu == 0) ? W_gate : W_up;
            const float v = unit_dot_dp4a_ef(W_cur + off, s_lut_u16, xq, dx, h, m, u_odd, pol);
            if (gu == 0) tot_g += v;
            else         tot_u += v;
        }
    }

    tot_g += __shfl_xor_sync(0xffffffffu, tot_g, 16);
    tot_u += __shfl_xor_sync(0xffffffffu, tot_u, 16);
    __syncthreads();

    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
        s_red[(warp * 2 + 0) * 16 + m] = tot_g;
        s_red[(warp * 2 + 1) * 16 + m] = tot_u;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sg = s_red[lane];
        float su = s_red[16 + lane];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            sg += s_red[(w * 2 + 0) * 16 + lane];
            su += s_red[(w * 2 + 1) * 16 + lane];
        }
        Y[slab * 16 + lane] = apply_glu_single(sg, su, glu_op, glu_limit);
    }
#else
    (void) W_up; (void) W_gate; (void) Xq; (void) Xs; (void) Y; (void) K; (void) glu_op; (void) glu_limit;
#endif
}

template <int WARPS, bool S256, bool SPLIT_K, int SLABS>
static void launch_t1_prequant_impl(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        float * sk_part, int32_t * sk_cnt, int nslabs, int K, int device, cudaStream_t stream) {
    const int blocks = (nslabs + SLABS - 1) / SLABS;
    const dim3 grid((unsigned) blocks, SPLIT_K ? 2u : 1u);
    static std::atomic<uint32_t> done{0};
    // 50% carveout = 64 KB SMEM + 64 KB L1 on sm_86 -> 16 CTAs/SM SMEM capacity (zero SMEM limit;
    // register-limited at 8 CTAs/SM = 32 warps/SM for WARPS=4) while keeping 64 KB L1 hot for Xq!
    // (Note: MaxL1 on sm_86 shrinks SMEM to 8 KB, capping a 4 KB-LUT kernel to 2 CTAs/SM!)
    set_carveout_once(done, device,
                      reinterpret_cast<const void *>(k_ai65nl_t1_prequant_dp4a<WARPS, S256, SPLIT_K, SLABS>),
                      50);
    k_ai65nl_t1_prequant_dp4a<WARPS, S256, SPLIT_K, SLABS><<<grid, WARPS * 32, AI65_LUT_BYTES, stream>>>(
        W, Xq, Xs, Y, sk_part, sk_cnt, nslabs, K);
}

template <bool S256>
static void launch_t1_prequant_dispatch(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        float * sk_part, int32_t * sk_cnt, int nslabs, int K, bool use_sk, int device, cudaStream_t stream) {
    const int nk = K >> 7;
    if (nslabs >= 2048) {
        const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
        if (use3) launch_t1_prequant_impl<3, S256, false, 4>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
        else      launch_t1_prequant_impl<4, S256, false, 4>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
        return;
    }
    if (nslabs >= 1024) {
        const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
        if (use3) launch_t1_prequant_impl<3, S256, false, 2>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
        else      launch_t1_prequant_impl<4, S256, false, 2>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
        return;
    }
    if (use_sk) {
        const int eff_nk = nk >> 1;
        const bool use3 = ((eff_nk % 4) != 0 && (eff_nk % 3) == 0);
        if (use3) launch_t1_prequant_impl<3, S256, true, 1>(W, Xq, Xs, Y, sk_part, sk_cnt, nslabs, K, device, stream);
        else      launch_t1_prequant_impl<4, S256, true, 1>(W, Xq, Xs, Y, sk_part, sk_cnt, nslabs, K, device, stream);
        return;
    }
    if (nslabs < 410 && nk >= 32 && (nk % 8) == 0) {
        launch_t1_prequant_impl<8, S256, false, 1>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
        return;
    }
    const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
    if (use3) launch_t1_prequant_impl<3, S256, false, 1>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
    else      launch_t1_prequant_impl<4, S256, false, 1>(W, Xq, Xs, Y, nullptr, nullptr, nslabs, K, device, stream);
}

template <int WARPS, bool S256>
static void launch_t1_prequant_group_impl(
        const GrpDesc & desc, int total_slabs, const int8_t * Xq, const float * Xs,
        int K, int device, cudaStream_t stream) {
    static std::atomic<uint32_t> done{0};
    set_carveout_once(done, device,
                      reinterpret_cast<const void *>(k_ai65nl_t1_prequant_dp4a_group<WARPS, S256>),
                      50);
    k_ai65nl_t1_prequant_dp4a_group<WARPS, S256><<<total_slabs, WARPS * 32, AI65_LUT_BYTES, stream>>>(
        desc, Xq, Xs, K);
}

template <int WARPS, bool S256>
static void launch_t1_prequant_glu_impl(
        const uint8_t * W_up, const uint8_t * W_gate, const int8_t * Xq, const float * Xs,
        float * Y, int nslabs, int K, enum ggml_glu_op glu_op, float glu_limit, int device, cudaStream_t stream) {
    static std::atomic<uint32_t> done{0};
    set_carveout_once(done, device,
                      reinterpret_cast<const void *>(k_ai65nl_t1_prequant_dp4a_glu<WARPS, S256>),
                      50);
    k_ai65nl_t1_prequant_dp4a_glu<WARPS, S256><<<nslabs, WARPS * 32, AI65_LUT_BYTES, stream>>>(
        W_up, W_gate, Xq, Xs, Y, K, glu_op, glu_limit);
}

} // namespace ai65vf

bool ggml_cuda_ai65nl_verify_prep_s128(
        ggml_backend_cuda_context    & ctx,
        const ggml_tensor            * key,
        const float                  * X,
        int                            T,
        int                            K,
        ggml_cuda_pool_alloc<int8_t> & qa,
        ggml_cuda_pool_alloc<float>  & sa,
        int8_t                     * & q_out,
        float                      * & s_out,
        bool                         & is_s256_out) {
    ai65vf::prep_or_cache(ctx, key, X, T, K, qa, sa, q_out, s_out, is_s256_out);
    return true;
}

void ggml_cuda_ai65_sk_free_ctx(const ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    ai65vf::SkWorkspace ws{};
    {
        std::lock_guard<std::mutex> lk(ai65vf::g_sk_mu);
        auto it = ai65vf::g_sk_ws.find(ctx);
        if (it == ai65vf::g_sk_ws.end()) {
            return;
        }
        ws = it->second;
        ai65vf::g_sk_ws.erase(it);
    }
    if (ws.dev >= 0 && (ws.part != nullptr || ws.cnt != nullptr)) {
        ggml_cuda_set_device(ws.dev);
        if (ws.cnt  != nullptr) { (void) cudaFree(ws.cnt);  }
        if (ws.part != nullptr) { (void) cudaFree(ws.part); }
    }
}

bool ggml_cuda_ai65nl_verify_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ai65vf_master_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (src0 == nullptr || src1 == nullptr || dst == nullptr ||
            src0->type != GGML_TYPE_AI65NL || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    static const bool cg2_on = [] {
        const char * e = std::getenv("GGML_CUDA_AI65NL_VF_CG2");
        return !e || !*e || std::atoi(e) != 0;
    }();
    static const bool v32_on = [] {
        const char * d = std::getenv("LLAMA_DEFAULTS");
        if (d && std::strcmp(d, "legacy") == 0) {
            return false;
        }
        const char * e = std::getenv("GGML_CUDA_AI65NL_V32");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const int64_t t_max = cg2_on ? (v32_on ? 32 : 16) : 8;
    if (T64 < 1 || T64 > t_max) {
        return false;
    }
    const int T = (int) T64;
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    if (M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0) {
        return false;
    }
    if (T == 1 && (!ai65vf_t1_prequant_on() || (int64_t) M * (int64_t) K < ai65vf_t1_min_mk())) {
        return false;
    }

    const int nk       = K >> 7;
    const int nslabs   = M >> 4;
    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;
    const int sk_cfg   = ai65vf_sk_mode();
    // SPLIT_K=2 rules:
    //   - T=1 pre-quantized dp4a: narrow M <= nsm*16 OR long-K wave-tail (M <= 4096 && K >= 8192,
    //     e.g. 4096x14336 -> 512 CTAs fits in 1 wave at 8 CTAs/SM -> +14% over ai65a16).
    //   - T=2..8 IMMA: narrow M <= nsm*16 (e.g. M <= 1312 on RTX 3090); medium-M shapes with
    //     nslabs in (3*nsm, 5*nsm] (e.g. 4096x14336 & 5120x17408) instead use MaxShared (5 CTAs/SM)
    //     to fit in a single wave with zero split-K overhead (+26% faster than SK=2!).
    const int  sk_m_cap  = (sk_cfg >= 2) ? 4096 : (nsm * 16);
    const int  sk_min_nk = (sk_cfg >= 3) ? 12 : 16;
    const bool sk_long_k = (T == 1 && M <= 4096 && K >= 8192);
    const bool can_sk    = (T <= 8) && (sk_cfg > 0) && (M <= sk_m_cap || sk_long_k) &&
                           nslabs <= ai65vf::AI65_SK_MAX_SLABS &&
                           nk >= sk_min_nk && !ctx.scratch_borrowed && ctx.curr_stream_no == 0;
    cudaStream_t stream = ctx.stream();
    const ai65vf::SkWorkspace ws = can_sk ? ai65vf::get_sk_workspace(ctx, stream) : ai65vf::SkWorkspace{};
    const bool use_sk = (ws.part != nullptr && ws.cnt != nullptr);
    const bool use_sk_max_shm = use_sk && (sk_cfg >= 3) && (nslabs * 2 > nsm * 3) && (nslabs * 2 <= nsm * 5);
    const bool use_max_shm = (!use_sk) && (nslabs > nsm * 3 && nslabs <= nsm * 5);

    const int device    = ctx.device;
    const uint8_t * W   = reinterpret_cast<const uint8_t *>(src0->data);
    const float   * X   = reinterpret_cast<const float *>(src1->data);
    float         * Y   = reinterpret_cast<float *>(dst->data);

    // 0. Large dense T=1 pre-quantized dp4a + L2::evict_first + ai_prep_cache path (M*K >= 32M).
    //    Small T=1 shapes (M*K < 32M, e.g. Inkling 2304x2304) return false to stay on ai65a16.
    if (T == 1) {
        ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
        ggml_cuda_pool_alloc<float>  sa(ctx.pool());
        int8_t * q_ptr = nullptr;
        float  * s_ptr = nullptr;
        bool is_s256   = false;
        ai65vf::prep_or_cache(ctx, src1, X, 1, K, qa, sa, q_ptr, s_ptr, is_s256);

        if (is_s256) {
            ai65vf::launch_t1_prequant_dispatch<true >(
                W, q_ptr, s_ptr, Y, use_sk ? ws.part : nullptr, use_sk ? ws.cnt : nullptr,
                nslabs, K, use_sk, device, stream);
        } else {
            ai65vf::launch_t1_prequant_dispatch<false>(
                W, q_ptr, s_ptr, Y, use_sk ? ws.part : nullptr, use_sk ? ws.cnt : nullptr,
                nslabs, K, use_sk, device, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    auto dispatch_imma = [&](const int8_t * qp, const float * sp, bool s256) {
        const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
        if (T > 8) {
            const int64_t xs_stride = s256 ? (K >> 8) : (K >> 7);
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int nt = std::min(16, T - t0);
                const int8_t * qpt = qp + (int64_t) t0 * K;
                const float  * spt = sp + (int64_t) t0 * xs_stride;
                float        * Yt  = Y  + (int64_t) t0 * M;
                if (use_max_shm) {
                    if (s256) {
                        if (use3) ai65vf::launch_imma_impl<3, true,  false, true,  2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                        else      ai65vf::launch_imma_impl<4, true,  false, true,  2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                    } else {
                        if (use3) ai65vf::launch_imma_impl<3, false, false, true,  2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                        else      ai65vf::launch_imma_impl<4, false, false, true,  2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                    }
                } else {
                    if (s256) {
                        if (use3) ai65vf::launch_imma_impl<3, true,  false, false, 2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                        else      ai65vf::launch_imma_impl<4, true,  false, false, 2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                    } else {
                        if (use3) ai65vf::launch_imma_impl<3, false, false, false, 2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                        else      ai65vf::launch_imma_impl<4, false, false, false, 2>(W, qpt, spt, Yt, nullptr, nullptr, M, nt, K, device, stream);
                    }
                }
            }
            return;
        }
        // GGML_CUDA_AI65NL_VLDG=1: LDG-streaming kernel (no SMEM weight ring); narrow split-K shapes keep SK=2
        if (!use_sk && ggml_cuda_ai65nl_vldg_enabled() &&
                ggml_cuda_ai65nl_vldg_try(W, qp, sp, Y, M, K, T, s256, nsm, stream)) {
            return;
        }
        if (use_sk) {
            const int eff_nk = nk >> 1;
            const bool use3_sk = ((eff_nk % 4) != 0 && (eff_nk % 3) == 0);
            if (use_sk_max_shm) {
                if (s256) {
                    if (use3_sk) ai65vf::launch_imma_impl<3, true,  true,  true >(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                    else         ai65vf::launch_imma_impl<4, true,  true,  true >(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                } else {
                    if (use3_sk) ai65vf::launch_imma_impl<3, false, true,  true >(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                    else         ai65vf::launch_imma_impl<4, false, true,  true >(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                }
            } else {
                if (s256) {
                    if (use3) ai65vf::launch_imma_impl<3, true,  true,  false>(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                    else      ai65vf::launch_imma_impl<4, true,  true,  false>(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                } else {
                    if (use3) ai65vf::launch_imma_impl<3, false, true,  false>(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                    else      ai65vf::launch_imma_impl<4, false, true,  false>(W, qp, sp, Y, ws.part, ws.cnt, M, T, K, device, stream);
                }
            }
        } else if (use_max_shm) {
            if (s256) {
                if (use3) ai65vf::launch_imma_impl<3, true,  false, true >(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
                else      ai65vf::launch_imma_impl<4, true,  false, true >(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
            } else {
                if (use3) ai65vf::launch_imma_impl<3, false, false, true >(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
                else      ai65vf::launch_imma_impl<4, false, false, true >(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
            }
        } else {
            if (s256) {
                if (use3) ai65vf::launch_imma_impl<3, true,  false, false>(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
                else      ai65vf::launch_imma_impl<4, true,  false, false>(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
            } else {
                if (use3) ai65vf::launch_imma_impl<3, false, false, false>(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
                else      ai65vf::launch_imma_impl<4, false, false, false>(W, qp, sp, Y, nullptr, nullptr, M, T, K, device, stream);
            }
        }
    };

    const int mode = ai65vf_mode();

    // 1. Check ai_prep_cache first: zero prep launch & zero WHT on hit (incl. cross-format AI4_PREP_PLAIN!)
    int8_t * q_ptr = nullptr;
    float  * s_ptr = nullptr;
    bool is_s256   = false;
    const bool cache_hit = (mode != 1) && ai65vf::prep_cache_lookup(ctx, src1, (const void *) X, T, K, q_ptr, s_ptr, is_s256);

    if (cache_hit) {
        dispatch_imma(q_ptr, s_ptr, is_s256);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // 2. Opt-in single-launch inline-WHT dp4a (MODE=dp4a). In auto mode (mode==0), real-silicon
    // benchmarks showed prep_or_cache + IMMA.16832.S8 beats inline dp4a across T=2..8 AND populates
    // ctx.ai_prep_cache for subsequent projections.
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    const bool is_256    = (K & 255) == 0;
    const int  n_rot     = is_256 ? (K >> 8) : nk;
    const bool dp4a_sk   = use_sk && (n_rot >= 8);
    const bool want_dp4a = (T <= 8) && aligned16 && (mode == 1);

    if (want_dp4a) {
        const int eff_rot = dp4a_sk ? (n_rot >> 1) : n_rot;
        const bool use3   = ((eff_rot % 4) != 0 && (eff_rot % 3) == 0);
        if (is_256) {
            if (dp4a_sk) {
                if (use3) ai65vf::launch_dp4a_t<3, 256, true >(W, X, Y, ws.part, ws.cnt, M, T, K, device, stream);
                else      ai65vf::launch_dp4a_t<4, 256, true >(W, X, Y, ws.part, ws.cnt, M, T, K, device, stream);
            } else {
                if (use3) ai65vf::launch_dp4a_t<3, 256, false>(W, X, Y, nullptr, nullptr, M, T, K, device, stream);
                else      ai65vf::launch_dp4a_t<4, 256, false>(W, X, Y, nullptr, nullptr, M, T, K, device, stream);
            }
        } else {
            if (dp4a_sk) {
                if (use3) ai65vf::launch_dp4a_t<3, 128, true >(W, X, Y, ws.part, ws.cnt, M, T, K, device, stream);
                else      ai65vf::launch_dp4a_t<4, 128, true >(W, X, Y, ws.part, ws.cnt, M, T, K, device, stream);
            } else {
                if (use3) ai65vf::launch_dp4a_t<3, 128, false>(W, X, Y, nullptr, nullptr, M, T, K, device, stream);
                else      ai65vf::launch_dp4a_t<4, 128, false>(W, X, Y, nullptr, nullptr, M, T, K, device, stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // 3. Large M (e.g. lm_head) or mode==imma: cached prep + IMMA.16832.S8 (with SPLIT_K=2 when narrow!)
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    ai65vf::prep_or_cache(ctx, src1, X, T, K, qa, sa, q_ptr, s_ptr, is_s256);

    dispatch_imma(q_ptr, s_ptr, is_s256);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_ai65nl_verify_fast_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n) {
    if (!ai65vf_master_on() || n < 2 || n > 6) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    if (!src1 || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    static const bool cg2_on = [] {
        const char * e = std::getenv("GGML_CUDA_AI65NL_VF_CG2");
        return !e || !*e || std::atoi(e) != 0;
    }();
    static const bool v32_on = [] {
        const char * d = std::getenv("LLAMA_DEFAULTS");
        if (d && std::strcmp(d, "legacy") == 0) {
            return false;
        }
        const char * e = std::getenv("GGML_CUDA_AI65NL_V32");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const int64_t t_max = cg2_on ? (v32_on ? 32 : 16) : 8;
    if (T64 < 1 || T64 > t_max) {
        return false;
    }
    const int T = (int) T64;
    const int K = (int) dsts[0]->src[0]->ne[0];
    if (K <= 0 || (K & 127) != 0) {
        return false;
    }

    ai65vf::GrpDesc desc{};
    desc.n_grp = n;
    int total_slabs = 0;
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * w = dsts[j]->src[0];
        const ggml_tensor * d = dsts[j];
        if (!w || w->type != GGML_TYPE_AI65NL || d->type != GGML_TYPE_F32 ||
                dsts[j]->src[1] != src1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(d) ||
                w->ne[0] != K || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] <= 0 || (w->ne[1] & 15) != 0) {
            return false;
        }
        total_slabs += (int) (w->ne[1] >> 4);
        desc.W[j]        = reinterpret_cast<const uint8_t *>(w->data);
        desc.Y[j]        = reinterpret_cast<float *>(d->data);
        desc.slab_end[j] = total_slabs;
        desc.M_out[j]    = (int) w->ne[1];
    }
    if (total_slabs <= 0) {
        return false;
    }
    if (T == 1) {
        if (!ai65vf_t1_prequant_on() || (int64_t) total_slabs * 16LL * (int64_t) K < ai65vf_t1_min_mk()) {
            return false;
        }
    }

    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * q_ptr = nullptr;
    float  * s_ptr = nullptr;
    bool is_s256   = false;
    ai65vf::prep_or_cache(ctx, src1, reinterpret_cast<const float *>(src1->data), T, K, qa, sa, q_ptr, s_ptr, is_s256);

    cudaStream_t stream = ctx.stream();
    const int device    = ctx.device;
    const int nk        = K >> 7;
    const bool use3     = ((nk % 4) != 0 && (nk % 3) == 0);

    if (T == 1) {
        const bool use8 = (total_slabs < 410 && nk >= 32 && (nk % 8) == 0);
        if (is_s256) {
            if (use8)      ai65vf::launch_t1_prequant_group_impl<8, true >(desc, total_slabs, q_ptr, s_ptr, K, device, stream);
            else if (use3) ai65vf::launch_t1_prequant_group_impl<3, true >(desc, total_slabs, q_ptr, s_ptr, K, device, stream);
            else           ai65vf::launch_t1_prequant_group_impl<4, true >(desc, total_slabs, q_ptr, s_ptr, K, device, stream);
        } else {
            if (use8)      ai65vf::launch_t1_prequant_group_impl<8, false>(desc, total_slabs, q_ptr, s_ptr, K, device, stream);
            else if (use3) ai65vf::launch_t1_prequant_group_impl<3, false>(desc, total_slabs, q_ptr, s_ptr, K, device, stream);
            else           ai65vf::launch_t1_prequant_group_impl<4, false>(desc, total_slabs, q_ptr, s_ptr, K, device, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (T > 8) {
        const int64_t xs_stride = is_s256 ? (K >> 8) : (K >> 7);
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int nt = std::min(16, T - t0);
            ai65vf::GrpDesc desc_t = desc;
            if (t0 > 0) {
                for (int j = 0; j < n; ++j) {
                    desc_t.Y[j] = desc.Y[j] + (int64_t) t0 * desc.M_out[j];
                }
            }
            const int8_t * qpt = q_ptr + (int64_t) t0 * K;
            const float  * spt = s_ptr + (int64_t) t0 * xs_stride;
            if (is_s256) {
                if (use3) ai65vf::launch_imma_group_impl<3, true,  2>(desc_t, total_slabs, qpt, spt, nt, K, device, stream);
                else      ai65vf::launch_imma_group_impl<4, true,  2>(desc_t, total_slabs, qpt, spt, nt, K, device, stream);
            } else {
                if (use3) ai65vf::launch_imma_group_impl<3, false, 2>(desc_t, total_slabs, qpt, spt, nt, K, device, stream);
                else      ai65vf::launch_imma_group_impl<4, false, 2>(desc_t, total_slabs, qpt, spt, nt, K, device, stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (is_s256) {
        if (use3) ai65vf::launch_imma_group_impl<3, true >(desc, total_slabs, q_ptr, s_ptr, T, K, device, stream);
        else      ai65vf::launch_imma_group_impl<4, true >(desc, total_slabs, q_ptr, s_ptr, T, K, device, stream);
    } else {
        if (use3) ai65vf::launch_imma_group_impl<3, false>(desc, total_slabs, q_ptr, s_ptr, T, K, device, stream);
        else      ai65vf::launch_imma_group_impl<4, false>(desc, total_slabs, q_ptr, s_ptr, T, K, device, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_ai65nl_verify_fast_glu_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * gate_w,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        enum ggml_glu_op glu_op,
        float glu_limit) {
    if (!ai65vf_master_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!up_w || !gate_w || !src1 || !dst ||
            up_w->type != GGML_TYPE_AI65NL || gate_w->type != GGML_TYPE_AI65NL ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(up_w) || !ggml_is_contiguous(gate_w) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            up_w->ne[2] != 1 || up_w->ne[3] != 1 || gate_w->ne[2] != 1 || gate_w->ne[3] != 1) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU &&
            glu_op != GGML_GLU_OP_SWIGLU_OAI && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T64 < 1 || T64 > 8) {
        return false;
    }
    const int K = (int) up_w->ne[0];
    const int M = (int) up_w->ne[1];
    if (M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0 ||
            gate_w->ne[0] != K || gate_w->ne[1] != M ||
            src1->ne[0] != K || dst->ne[0] != M ||
            dst->ne[1] * dst->ne[2] * dst->ne[3] != T64) {
        return false;
    }
    if (T64 == 1) {
        if (!ai65vf_t1_prequant_on() || 2LL * (int64_t) M * (int64_t) K < ai65vf_t1_min_mk()) {
            return false;
        }
    } else if (!ai65vf_q4_glu_on()) {
        return false;
    }

    const int T = (int) T64;
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * q_ptr = nullptr;
    float  * s_ptr = nullptr;
    bool is_s256   = false;
    ai65vf::prep_or_cache(ctx, src1, reinterpret_cast<const float *>(src1->data), T, K, qa, sa, q_ptr, s_ptr, is_s256);

    cudaStream_t stream = ctx.stream();
    const int device    = ctx.device;
    const int nslabs    = M >> 4;
    const int nk        = K >> 7;
    const bool use3     = ((nk % 4) != 0 && (nk % 3) == 0);

    const uint8_t * Wu = reinterpret_cast<const uint8_t *>(up_w->data);
    const uint8_t * Wg = reinterpret_cast<const uint8_t *>(gate_w->data);
    float         * Y  = reinterpret_cast<float *>(dst->data);

    if (T == 1) {
        const bool use8 = (nslabs < 410 && nk >= 32 && (nk % 8) == 0);
        if (is_s256) {
            if (use8)      ai65vf::launch_t1_prequant_glu_impl<8, true >(Wu, Wg, q_ptr, s_ptr, Y, nslabs, K, glu_op, glu_limit, device, stream);
            else if (use3) ai65vf::launch_t1_prequant_glu_impl<3, true >(Wu, Wg, q_ptr, s_ptr, Y, nslabs, K, glu_op, glu_limit, device, stream);
            else           ai65vf::launch_t1_prequant_glu_impl<4, true >(Wu, Wg, q_ptr, s_ptr, Y, nslabs, K, glu_op, glu_limit, device, stream);
        } else {
            if (use8)      ai65vf::launch_t1_prequant_glu_impl<8, false>(Wu, Wg, q_ptr, s_ptr, Y, nslabs, K, glu_op, glu_limit, device, stream);
            else if (use3) ai65vf::launch_t1_prequant_glu_impl<3, false>(Wu, Wg, q_ptr, s_ptr, Y, nslabs, K, glu_op, glu_limit, device, stream);
            else           ai65vf::launch_t1_prequant_glu_impl<4, false>(Wu, Wg, q_ptr, s_ptr, Y, nslabs, K, glu_op, glu_limit, device, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (is_s256) {
        if (use3) ai65vf::launch_imma_glu_impl<3, true >(Wu, Wg, q_ptr, s_ptr, Y, M, T, K, glu_op, glu_limit, device, stream);
        else      ai65vf::launch_imma_glu_impl<4, true >(Wu, Wg, q_ptr, s_ptr, Y, M, T, K, glu_op, glu_limit, device, stream);
    } else {
        if (use3) ai65vf::launch_imma_glu_impl<3, false>(Wu, Wg, q_ptr, s_ptr, Y, M, T, K, glu_op, glu_limit, device, stream);
        else      ai65vf::launch_imma_glu_impl<4, false>(Wu, Wg, q_ptr, s_ptr, Y, M, T, K, glu_op, glu_limit, device, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_ai65nl_act_s128_rot256(
        ggml_backend_cuda_context & ctx,
        const float               * X,
        int8_t                    * Xq,
        float                     * Xs,
        int                         K,
        int                         T) {
    if (X == nullptr || Xq == nullptr || Xs == nullptr || K <= 0 || (K & 255) != 0 || T <= 0) {
        return;
    }
    ai65vf::launch_act_s128(X, Xq, Xs, K, T, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}

#else // HIP / MUSA

bool ggml_cuda_ai65nl_verify_fast_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_ai65nl_verify_fast_group_try(ggml_backend_cuda_context &, ggml_tensor * const *, int) {
    return false;
}

bool ggml_cuda_ai65nl_verify_fast_glu_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, enum ggml_glu_op, float) {
    return false;
}

void ggml_cuda_ai65nl_act_s128_rot256(ggml_backend_cuda_context &, const float *, int8_t *, float *, int, int) {}

void ggml_cuda_ai65_sk_free_ctx(const ggml_backend_cuda_context *) {}

bool ggml_cuda_ai65nl_verify_prep_s128(
        ggml_backend_cuda_context &, const ggml_tensor *, const float *, int, int,
        ggml_cuda_pool_alloc<int8_t> &, ggml_cuda_pool_alloc<float> &,
        int8_t * &, float * &, bool &) {
    return false;
}

#endif
