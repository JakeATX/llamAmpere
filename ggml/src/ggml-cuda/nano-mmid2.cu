// =================================================================================================
// LLAMA_NANO_MMID2: sm_86 routed-expert MUL_MAT_ID decode kernels
//   Target types: GGML_TYPE_MXFP4, GGML_TYPE_AIF25_V3 (SPAN=256), GGML_TYPE_AIF25_V3_128 (SPAN=128)
//   MXFP4 uses N = 1..7, AIF25 defaults to small-K N = 1..5 (LLAMA_NANO_MMID2_LARGE=1 and
//   LLAMA_NANO_MMID2_AIF25_MAX_N=8 unlock full coverage). Other shapes/widths use stock dispatch.
//   Default ON on sm_86 (LLAMA_NANO_MMID2=0 or LLAMA_DEFAULTS=legacy disables).
//   CUDA-graph capture safe: zero host sync, zero global scratch allocations, zero mallocs.
// =================================================================================================

#include "nano-mmid2.cuh"
#include "nano-aif25-fast.cuh"
#include "nano-mxfp4-fast.cuh"
#include "nano-mmid2-common.h"
#include "mxfp4-ampere.cuh"
#include "mmid-mxfp4-down.cuh"
#include "ggml-defaults.h"
#include "mmvq.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<uint32_t> g_nano_mmid2_logged_mask{0};
static std::atomic<uint32_t> g_nano_mmid2_bypass_warn_mask{0};

static bool nano_mmid2_env_master() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2"), !ggml_defaults_legacy());
    return on;
}

static bool nano_mmid2_env_mxfp4() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_MXFP4"), true);
    return on;
}

static bool nano_mmid2_env_aif25() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_AIF25"), true);
    return on;
}

static bool nano_mmid2_env_large() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_LARGE"), false);
    return on;
}

static int nano_mmid2_env_aif25_max_n() {
    static const int max_n = [] {
        const char * val = std::getenv("LLAMA_NANO_MMID2_AIF25_MAX_N");
        if (val == nullptr || val[0] == '\0') {
            return NANO_MMID2_AIF25_SMALL_MAX_TOK;
        }
        const int parsed = std::atoi(val);
        if (parsed <= 0) {
            return 0;
        }
        return std::min<int>(parsed, NANO_MMID2_MAX_TOK);
    }();
    return max_n;
}

static bool nano_mmid2_aif25_global_on() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("GGML_CUDA_AIF25_V3"), true);
    return on;
}

static bool nano_mmid2_device_supported(int cc) {
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cc != GGML_CUDA_CC_AMPERE_GA10X || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    // Forced JIT can ignore a compatible cubin and select older PTX with empty kernel bodies.
    static const bool force_jit = nano_mmid2_parse_bool_env(std::getenv("CUDA_FORCE_PTX_JIT"), false) ||
                                  nano_mmid2_parse_bool_env(std::getenv("CUDA_FORCE_JIT"), false);
    return !force_jit || ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_AMPERE - 1) < 0;
#else
    (void) cc;
    return false;
#endif
}

static nano_mmid2_desc nano_mmid2_make_desc(const ggml_tensor * dst) {
    const ggml_tensor * src0 = (dst != nullptr) ? dst->src[0] : nullptr;
    const bool w_is_host = (src0 != nullptr && src0->buffer != nullptr && ggml_backend_buffer_is_host(src0->buffer));
    return nano_mmid2_desc_from_tensor(dst, w_is_host);
}

static nano_mmid2_policy nano_mmid2_current_policy(int cc, int force) {
    const int mxfp4_max_tok = std::min<int>(NANO_MMID2_MAX_TOK, get_mmvq_mmid_max_batch(GGML_TYPE_MXFP4, cc));
    if (force > 0) {
        return { true, true, nano_mmid2_aif25_global_on(), mxfp4_max_tok, force == 2, true, NANO_MMID2_MAX_TOK };
    }
    return {
        nano_mmid2_env_mxfp4(),
        nano_mmid2_env_aif25(),
        nano_mmid2_aif25_global_on(),
        mxfp4_max_tok,
        false,
        nano_mmid2_env_large(),
        nano_mmid2_env_aif25_max_n(),
    };
}

static void nano_mmid2_log_once(int device, const ggml_tensor * src0, int n_ids, int n_tok) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((g_nano_mmid2_logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        fprintf(stderr,
                "[NANO-MMID2] ENGAGED device %d: first routed MUL_MAT_ID type=%s M=%lld K=%lld n_exp=%lld n_ids=%d n_tok=%d\n",
                device, ggml_type_name(src0->type),
                (long long) src0->ne[1], (long long) src0->ne[0], (long long) src0->ne[2],
                n_ids, n_tok);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Capture-safe per-instantiation shared memory carveout initializer.
// Skips cudaFuncSetAttribute while the stream is capturing so graph capture is never disturbed.
[[maybe_unused]]
static void nano_mmid2_set_carveout_once(
        std::atomic<uint32_t> & dev_mask, int device, const void * fn, int carveout, cudaStream_t stream) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((dev_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
#if CUDART_VERSION >= 10000
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return;
    }
#else
    (void) stream;
#endif
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    (void) cudaGetLastError();
    dev_mask.fetch_or(bit, std::memory_order_release);
}

// Shared AIF25_V3 / AIF25_V3_128 sign table (visible to both host stub and device passes)
[[maybe_unused]]
__constant__ static const uint32_t c_nano_aif_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t nano_l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ void nano_cp_async_cg16_ef(uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sm_addr), "l"(src_gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
}

static __device__ __forceinline__ void nano_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void nano_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

[[maybe_unused]]
static __device__ __forceinline__ void nano_warpsync_all() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

// MXFP4 E2M1 decoder (4 PRMT, mxfp4-ampere.cuh) matching swizzled Q8_1 activations:
//   .x = [lut(lo0), lut(hi0), lut(lo1), lut(hi1)]
//   .y = [lut(lo2), lut(hi2), lut(lo3), lut(hi3)]
static __device__ __forceinline__ int2 nano_mxfp4_decode_interleaved(uint32_t q4) {
    return mxfp4_decode_swizzled_pair(q4);
}

// Branchless 4-byte-aligned SMEM extraction for half of a 17-byte block_mxfp4.
// Use the word containing the last byte, since the next word can be outside the initialized strip.
static __device__ __forceinline__ void nano_mxfp4_extract_half(
        const uint32_t * __restrict__ sb_u32, int local_blk, int half_idx,
        uint8_t & e_out, uint32_t & q4_0_out, uint32_t & q4_1_out) {
    const int off_b = local_blk * NANO_MXFP4_BLK_BYTES;
    const int w_e   = off_b >> 2;
    const int r_e   = off_b & 3;
    e_out = (uint8_t) ((sb_u32[w_e] >> (r_e * 8)) & 0xFFu);

    const int off_q = off_b + 1 + 8 * half_idx;
    const int w_q   = off_q >> 2;
    const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
    const uint32_t u0 = sb_u32[w_q + 0];
    const uint32_t u1 = sb_u32[w_q + 1];
    const uint32_t u2 = sb_u32[(off_q + 7) >> 2];
    q4_0_out = __funnelshift_r(u0, u1, sh_q);
    q4_1_out = __funnelshift_r(u1, u2, sh_q);
}

// Inline single-warp Q8_1 quantization into swizzled SMEM layout (bit-exact to quantize_q8_1_elem<false>).
static __device__ __forceinline__ void nano_quantize_q8_1_swizzled_warp(
        const float * __restrict__ x_blk, int8_t * __restrict__ s_qs, half * __restrict__ s_d, int lane) {
    const float xi = __ldg(x_blk + lane);
    float amax = fabsf(xi);
    amax = warp_reduce_max<32>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(xi / d);
    s_qs[2 * (lane & 15) + (lane >> 4)] = q;
    if (lane == 0) {
        *s_d = __float2half_rn(d);
    }
}

static __device__ __forceinline__ int32_t nano_read_exp(
        const int32_t * __restrict__ ids, int route_idx, int n_ids, int ids_stride, bool ids_contig) {
    if (ids_contig) {
        return __ldg(ids + route_idx);
    }
    const int s = route_idx % n_ids;
    const int t = route_idx / n_ids;
    return __ldg(ids + (int64_t) t * ids_stride + s);
}

// Warp-ballot leader check over [0, r0) for n_routes <= 128.
// Returns true iff no earlier route < r0 shares expert `eid`.
static __device__ __forceinline__ bool nano_is_route_leader(
        const int32_t * __restrict__ ids, int r0, int32_t eid,
        int n_ids, int ids_stride, bool ids_contig, int lane) {
    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (nano_read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
        if (__any_sync(0xffffffffu, dup)) {
            return false;
        }
    }
    return true;
}

// Warp-0 parallel ballot collection of all routes in [r0, n_routes) matching `eid` (n_routes <= 128).
static __device__ __forceinline__ int nano_collect_matching_routes(
        const int32_t * __restrict__ ids, int r0, int n_routes, int32_t eid,
        int n_ids, int ids_stride, bool ids_contig, int lane, int * __restrict__ s_routes) {
    int acc = 0;
    for (int base = r0; base < n_routes; base += 32) {
        const int j = base + lane;
        const bool hit = (j < n_routes) && (nano_read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (hit) {
            const int pos = acc + __popc(mask & ((1u << lane) - 1u));
            s_routes[pos] = j;
        }
        acc += __popc(mask);
    }
    return acc;
}

// =================================================================================================
// Shared AIF25_V3 / AIF25_V3_128 Device Primitives (bit-exact to aif25v3.cu)
// =================================================================================================
static constexpr uint32_t NANO_AIF_MUL      = AIF25_V3_IH3_MUL;
static constexpr float    NANO_AIF_NEG_BIAS = -AIF25_V3_IH3_BIAS;
static constexpr int      NANO_AIF_CH_BYTES = AIF25_V3_CHUNK_BYTES;
static constexpr int      NANO_AIF_SC_BYTES = AIF25_V3_SCALE_BYTES;

template <int SPAN> static constexpr __host__ __device__ int nano_aif_chunks_per_span() { return SPAN / 128; }
template <int SPAN> static constexpr __host__ __device__ int nano_aif_span_bytes() {
    return NANO_AIF_SC_BYTES + nano_aif_chunks_per_span<SPAN>() * NANO_AIF_CH_BYTES;
}

static __device__ __forceinline__ uint32_t nano_aif_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ uint32_t nano_aif_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ uint32_t nano_lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ void nano_aif_mma_m16n8k32_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "{\n"
        "  .reg .s32 m;\n"
        "  mov.s32 m, 0x4B400000;\n"
        "  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {m, m, m, m};\n"
        "}\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        : "memory");
}

static __device__ __forceinline__ void nano_aif_mma_m16n8k32_s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        : "memory");
}

static __device__ __forceinline__ uint32_t nano_aif_decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * NANO_AIF_MUL;
    const uint32_t p1 = s1 * NANO_AIF_MUL;
    const uint32_t X  = nano_aif_prmt(p0, p1, 0x6723u);
    const uint32_t B1 = nano_aif_prmt(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = nano_aif_lop3_or_and(g0, B1 >> 4, 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static __device__ __forceinline__ void nano_aif_decode_window_2q(uint32_t f, uint32_t & q01, uint32_t & q23) {
    const uint32_t s0 =  f        & 0xFFFFu;
    const uint32_t s1 = (f >>  5) & 0xFFFFu;
    const uint32_t s2 = (f >> 10) & 0xFFFFu;
    const uint32_t s3 = (f >> 15) & 0xFFFFu;
    q01 = nano_aif_decode_quad_ih3(s0, s1);
    q23 = nano_aif_decode_quad_ih3(s2, s3);
}

static __device__ __forceinline__ int nano_aif_eval_row_dp4a(
        uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, uint32_t sh0, int4 x_lo, int4 x_hi) {
    const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
    const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
    const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
    uint32_t q01, q23;
    int dp = 0;

    nano_aif_decode_window_2q(u0, q01, q23);
    dp = __dp4a((int) q01, x_lo.x, dp);
    dp = __dp4a((int) q23, x_lo.y, dp);

    nano_aif_decode_window_2q(__funnelshift_r(u0, u1, 20u), q01, q23);
    dp = __dp4a((int) q01, x_lo.z, dp);
    dp = __dp4a((int) q23, x_lo.w, dp);

    nano_aif_decode_window_2q(__funnelshift_r(u1, u2, 8u), q01, q23);
    dp = __dp4a((int) q01, x_hi.x, dp);
    dp = __dp4a((int) q23, x_hi.y, dp);

    nano_aif_decode_window_2q(__funnelshift_r(u1, u2, 28u), q01, q23);
    dp = __dp4a((int) q01, x_hi.z, dp);
    dp = __dp4a((int) q23, x_hi.w, dp);

    return dp;
}

static __device__ __forceinline__ int8_t nano_aif_quant_i8_clamp(float v) {
    int q = __float2int_rn(v);
    q = max(-127, min(127, q));
    return (int8_t) q;
}

static __device__ __forceinline__ int32_t nano_aif_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int32_t) (
        ((uint32_t) (uint8_t) a) |
        ((uint32_t) (uint8_t) b << 8) |
        ((uint32_t) (uint8_t) c << 16) |
        ((uint32_t) (uint8_t) d << 24));
}

template <int RB>
static __device__ __forceinline__ void nano_aif_warp_fwht(float * v, int lane) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr int VPT = RB / 32;
#pragma unroll
    for (int i = 0; i < VPT; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i]     = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < VPT; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
    if constexpr (VPT == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = v[i], b = v[i + 4];
            v[i]     = a + b;
            v[i + 4] = a - b;
        }
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < VPT; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = other + (hi ? -v[i] : v[i]);
        }
    }
}

// Inline single-warp H128/H256 WHT + transposed Q8_1 quantization into SMEM (bit-exact to k_aif25v3_prep_q8_1).
template <int SPAN>
static __device__ __forceinline__ void nano_aif_inline_wht_q8(
        const float * __restrict__ xp,
        int8_t      * __restrict__ s_xq_span,
        float2 & ds0_out,
        float2 & ds1_out,
        int lane) {
    const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);
    if constexpr (SPAN == 128) {
        const uint32_t sw = c_nano_aif_sign_bits[lane >> 3] >> ((lane & 7) * 4);
        const float4 f4 = aligned16
            ? __ldg(reinterpret_cast<const float4 *>(xp + 4 * lane))
            : make_float4(__ldg(xp + 4 * lane + 0), __ldg(xp + 4 * lane + 1),
                          __ldg(xp + 4 * lane + 2), __ldg(xp + 4 * lane + 3));
        float v[4];
        v[0] = (sw & 1u) ? -f4.x : f4.x;
        v[1] = (sw & 2u) ? -f4.y : f4.y;
        v[2] = (sw & 4u) ? -f4.z : f4.z;
        v[3] = (sw & 8u) ? -f4.w : f4.w;
        nano_aif_warp_fwht<128>(v, lane);
        constexpr float norm = 0.08838834764831845f;
        v[0] *= norm; v[1] *= norm; v[2] *= norm; v[3] *= norm;

        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        const float dx = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q0 = nano_aif_quant_i8_clamp(v[0] * id);
        const int8_t q1 = nano_aif_quant_i8_clamp(v[1] * id);
        const int8_t q2 = nano_aif_quant_i8_clamp(v[2] * id);
        const int8_t q3 = nano_aif_quant_i8_clamp(v[3] * id);

        int32_t * dst_q = reinterpret_cast<int32_t *>(s_xq_span);
        const int tw = ((lane & 3) << 3) | (lane >> 2);
        dst_q[tw] = nano_aif_pack4_i8(q0, q1, q2, q3);

        int32_t sum_q = (int32_t) q0 + (int32_t) q1 + (int32_t) q2 + (int32_t) q3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        }
        const float sx = (float) sum_q * dx;
        ds0_out = make_float2(__shfl_sync(0xffffffffu, dx, 0), __shfl_sync(0xffffffffu, sx, 0));
        ds1_out = make_float2(0.0f, 0.0f);
        __syncwarp();
    } else {
        const uint32_t sw = c_nano_aif_sign_bits[lane >> 2] >> ((lane & 3) * 8);
        const float4 f4a = aligned16
            ? __ldg(reinterpret_cast<const float4 *>(xp + 8 * lane + 0))
            : make_float4(__ldg(xp + 8 * lane + 0), __ldg(xp + 8 * lane + 1),
                          __ldg(xp + 8 * lane + 2), __ldg(xp + 8 * lane + 3));
        const float4 f4b = aligned16
            ? __ldg(reinterpret_cast<const float4 *>(xp + 8 * lane + 4))
            : make_float4(__ldg(xp + 8 * lane + 4), __ldg(xp + 8 * lane + 5),
                          __ldg(xp + 8 * lane + 6), __ldg(xp + 8 * lane + 7));
        float v[8];
        v[0] = (sw &   1u) ? -f4a.x : f4a.x;
        v[1] = (sw &   2u) ? -f4a.y : f4a.y;
        v[2] = (sw &   4u) ? -f4a.z : f4a.z;
        v[3] = (sw &   8u) ? -f4a.w : f4a.w;
        v[4] = (sw &  16u) ? -f4b.x : f4b.x;
        v[5] = (sw &  32u) ? -f4b.y : f4b.y;
        v[6] = (sw &  64u) ? -f4b.z : f4b.z;
        v[7] = (sw & 128u) ? -f4b.w : f4b.w;
        nano_aif_warp_fwht<256>(v, lane);
        constexpr float norm = 0.0625f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] *= norm;
        }

        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf(v[i]));
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        }
        const float dx = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t q[8];
        int32_t sum_q = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = nano_aif_quant_i8_clamp(v[i] * id);
            sum_q += (int32_t) q[i];
        }

        const int ch = lane >> 4;
        const int kh = (lane & 15) >> 1;
        const int t0 = (lane & 1) << 1;
        int32_t * dst_ch = reinterpret_cast<int32_t *>(s_xq_span + ch * 128);
        dst_ch[(t0 << 3) | kh]       = nano_aif_pack4_i8(q[0], q[1], q[2], q[3]);
        dst_ch[((t0 | 1) << 3) | kh] = nano_aif_pack4_i8(q[4], q[5], q[6], q[7]);

#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o, 16);
        }
        const float sx = (float) sum_q * dx;
        ds0_out = make_float2(__shfl_sync(0xffffffffu, dx,  0), __shfl_sync(0xffffffffu, sx,  0));
        ds1_out = make_float2(__shfl_sync(0xffffffffu, dx, 16), __shfl_sync(0xffffffffu, sx, 16));
        __syncwarp();
    }
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// LEVER 1: MXFP4 Small-K Routed-Expert Kernel (K % 256 == 0, nb < 64, even M)
//   - Specializes NB_CONST == 24 (K=768 UP): 100%-active paired-row warp compute, 32 rows/CTA
//     (4 double-buffered 8-row cp.async.cg.16 strips = 3,264 B/strip)
//   - General NB_CONST == 0 (nb in {8,16,32,40,48,56}): 16 rows/CTA (4 x 4-row strips)
//   - Single launch (inline swizzled Q8_1 quantization), 4-PRMT register-constant E2M1 LUT
//   - Matches mul_mat_vec_q (N=1) and mul_mat_vec_q_moe (N=2..7)
// =================================================================================================
template <int NB_CONST, bool MULTI_TOK>
__global__ void __launch_bounds__(128, MULTI_TOK ? 6 : 8)
k_nano_mxfp4_small(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb_arg, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2,
        int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS     = 4;
    constexpr int FC         = MULTI_TOK ? 4 : 1;
    constexpr int ROWS_BATCH = (NB_CONST == 24) ? 8 : 4;
    constexpr int NBATCHES   = 4;
    constexpr int ROWS_CTA   = ROWS_BATCH * NBATCHES; // 32 for K=768, 16 for general small-K
    constexpr int MAX_NB     = (NB_CONST > 0) ? NB_CONST : 56;
    constexpr int STRIP_MAXB = (NB_CONST == 24) ? (8 * 24 * NANO_MXFP4_BLK_BYTES) : (4 * 56 * NANO_MXFP4_BLK_BYTES);
    constexpr int STRIP_PAD  = STRIP_MAXB + 16;

    const int nb         = (NB_CONST > 0) ? NB_CONST : nb_arg;
    const int row0       = (int) blockIdx.x * ROWS_CTA;
    const int r0         = (int) blockIdx.y;
    const int n_routes   = n_ids * n_tok;
    if (row0 >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool ids_contig = (ids_stride == n_ids);

    const int32_t eid = nano_read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    // Invalid/skipped route check MUST happen before deduplication so every skipped slot zeroes its own dst rows.
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + row0;
        for (int r = tid; r < ROWS_CTA && (row0 + r) < M; r += NWARPS * 32) {
            y_dst[r] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) uint8_t       s_w[2][STRIP_PAD];
    __shared__ __align__(16) int8_t        s_xq[FC][MAX_NB][32];
    __shared__               half          s_xd[FC][MAX_NB];
    __shared__               int           s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               const float * s_xptrs[FC];
    __shared__               int64_t       s_yoff[FC];
    __shared__               int           s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int K         = nb * NANO_MXFP4_QK;
    const int row_bytes = nb * NANO_MXFP4_BLK_BYTES;
    const uint8_t * exp_base = W + (int64_t) eid * w_nb2 + (int64_t) row0 * row_bytes;
    const uint64_t l2_pol    = nano_l2_evict_first();

    const int rows_cta_eff = min(ROWS_CTA, M - row0);
    const int n_batches    = (rows_cta_eff + ROWS_BATCH - 1) / ROWS_BATCH;

    const uint32_t sm_w0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[0][0]));
    const uint32_t sm_w1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[1][0]));

    auto issue_batch = [&](int b_idx, uint32_t sm_base) {
        const int r_off  = b_idx * ROWS_BATCH;
        const int r_cnt  = min(ROWS_BATCH, rows_cta_eff - r_off);
        const int nbytes = r_cnt * row_bytes; // always a multiple of 16 (even r_cnt, row_bytes % 8 == 0)
        const uint8_t * gsrc = exp_base + (int64_t) r_off * row_bytes;
        for (int off = tid * 16; off < nbytes; off += (NWARPS * 32) * 16) {
            nano_cp_async_cg16_ef(sm_base + (uint32_t) off, gsrc + off, l2_pol);
        }
        nano_cp_async_commit();
    };

    for (int done = 0; done < total_m; done += FC) {
        const int nc = min(FC, total_m - done);

        // Publish active route pointers in SMEM (uniform across CTA -> 0 stack, saves 16 regs/thread)
        if (tid < nc) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_yoff[tid]  = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
            s_xptrs[tid] = X + (int64_t) (rs % ne11) * x_s1 + (int64_t) rt_tok * x_s2;
        }
        __syncthreads();

        // Inline swizzled Q8_1 quantization of nc * nb blocks across all 4 warps
        const int total_qblks = nc * nb;
        for (int qb = warp; qb < total_qblks; qb += NWARPS) {
            const int j   = qb / nb;
            const int blk = qb - j * nb;
            nano_quantize_q8_1_swizzled_warp(s_xptrs[j] + (int64_t) blk * 32, s_xq[j][blk], &s_xd[j][blk], lane);
        }

        // Overlap batch 0 weight fetch with quantization sync
        issue_batch(0, sm_w0);

        for (int b = 0; b < n_batches; ++b) {
            const int slot = b & 1;
            const uint32_t nxt_sm = (slot == 0) ? sm_w1 : sm_w0;
            if (b + 1 < n_batches) {
                issue_batch(b + 1, nxt_sm);
                nano_cp_async_wait<1>();
            } else {
                nano_cp_async_wait<0>();
            }
            __syncthreads();

            const int r_off = b * ROWS_BATCH;
            const int r_cnt = min(ROWS_BATCH, rows_cta_eff - r_off);
            const uint8_t * sb = &s_w[slot][0];

            if constexpr (NB_CONST == 24) {
                // 4 warps x 2 rows/warp = 8 rows per batch; 100% active lanes across all 24 blocks!
                const int lrA = warp * 2;
                if (lrA < r_cnt) {
                    const uint32_t * wA = reinterpret_cast<const uint32_t *>(sb + lrA * (24 * NANO_MXFP4_BLK_BYTES));
                    const uint32_t * wB = reinterpret_cast<const uint32_t *>(sb + (lrA + 1) * (24 * NANO_MXFP4_BLK_BYTES));
                    const int b_lo     = lane >> 1; // 0..15
                    const int half_idx = lane & 1;  // 0 or 1

                    float tA0[FC];
                    float tB0[FC];

                    // Stage 0: row A blocks 0..15 (32 active lanes)
                    {
                        uint8_t e; uint32_t q0, q1;
                        nano_mxfp4_extract_half(wA, b_lo, half_idx, e, q0, q1);
                        const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                        const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                        for (int j = 0; j < FC; ++j) {
                            if (j < nc) {
                                const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_lo] + half_idx * 16);
                                int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                                sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                const float d = de * __half2float(s_xd[j][b_lo]);
                                tA0[j] = __fmaf_rn(d, mxfp4_zero_i2f(sumi), 0.0f);
                            }
                        }
                    }

                    // Stage 1: row B blocks 0..15 (32 active lanes)
                    {
                        uint8_t e; uint32_t q0, q1;
                        nano_mxfp4_extract_half(wB, b_lo, half_idx, e, q0, q1);
                        const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                        const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                        for (int j = 0; j < FC; ++j) {
                            if (j < nc) {
                                const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_lo] + half_idx * 16);
                                int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                                sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                const float d = de * __half2float(s_xd[j][b_lo]);
                                tB0[j] = __fmaf_rn(d, mxfp4_zero_i2f(sumi), 0.0f);
                            }
                        }
                    }

                    // Stage 2: lanes 0..15 compute row A blocks 16..23; lanes 16..31 compute row B blocks 16..23.
                    //   N=1 (MULTI_TOK=false): stock mul_mat_vec_q splits across warps 0 & 1 -> FADD(w0, w1).
                    //   N=2..7 (MULTI_TOK=true): stock mul_mat_vec_q_moe loops in 1 warp -> FFMA(d1, s1, t0).
                    {
                        const uint32_t * w_tail = (lane < 16) ? wA : wB;
                        const int b_hi = 16 + ((lane & 15) >> 1);
                        uint8_t e; uint32_t q0, q1;
                        nano_mxfp4_extract_half(w_tail, b_hi, half_idx, e, q0, q1);
                        const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                        const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                        for (int j = 0; j < FC; ++j) {
                            if (j < nc) {
                                const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_hi] + half_idx * 16);
                                int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                                sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                const float d = de * __half2float(s_xd[j][b_hi]);
                                if constexpr (MULTI_TOK) {
                                    const float fsumi = mxfp4_zero_i2f(sumi);
                                    const float dB1   = __shfl_xor_sync(0xffffffffu, d,     16);
                                    const float fB1   = __shfl_xor_sync(0xffffffffu, fsumi, 16);
                                    if (lane < 16) {
                                        tA0[j] = __fmaf_rn(d,   fsumi, tA0[j]);
                                        tB0[j] = __fmaf_rn(dB1, fB1,   tB0[j]);
                                    }
                                } else {
                                    const float prod = __fmaf_rn(d, mxfp4_zero_i2f(sumi), 0.0f);
                                    const float pB1  = __shfl_xor_sync(0xffffffffu, prod, 16);
                                    if (lane < 16) {
                                        tA0[j] = __fadd_rn(tA0[j], prod);
                                        tB0[j] = __fadd_rn(tB0[j], pB1);
                                    }
                                }
                            }
                        }
                    }

                    const int g_rowA = row0 + r_off + lrA;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const float sA = warp_reduce_sum<32>(tA0[j]);
                            const float sB = warp_reduce_sum<32>(tB0[j]);
                            if (lane == 0) {
                                Y[s_yoff[j] + g_rowA]     = sA;
                                Y[s_yoff[j] + g_rowA + 1] = sB;
                            }
                        }
                    }
                }
            } else {
                // General small-K (nb in {8, 16, 32, 40, 48, 56}): 4 warps x 1 row/warp = 4 rows per batch
                const int lr = warp;
                if (lr < r_cnt) {
                    const uint32_t * wR = reinterpret_cast<const uint32_t *>(sb + lr * row_bytes);
                    const int half_idx = lane & 1;
                    float acc[FC];
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        acc[j] = 0.0f;
                    }
                    for (int k0 = 0; k0 < nb; k0 += 16) {
                        const int blk = k0 + (lane >> 1);
                        if (blk < nb) {
                            uint8_t e; uint32_t q0, q1;
                            nano_mxfp4_extract_half(wR, blk, half_idx, e, q0, q1);
                            const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                            const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                            const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                            for (int j = 0; j < FC; ++j) {
                                if (j < nc) {
                                    const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][blk] + half_idx * 16);
                                    int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                                    sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                                    sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                                    sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                                    const float d = de * __half2float(s_xd[j][blk]);
                                    if constexpr (MULTI_TOK) {
                                        acc[j] = __fmaf_rn(d, mxfp4_zero_i2f(sumi), acc[j]);
                                    } else {
                                        acc[j] = __fadd_rn(acc[j], __fmaf_rn(d, mxfp4_zero_i2f(sumi), 0.0f));
                                    }
                                }
                            }
                        }
                    }
                    const int g_row = row0 + r_off + lr;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const float sum = warp_reduce_sum<32>(acc[j]);
                            if (lane == 0) {
                                Y[s_yoff[j] + g_row] = sum;
                            }
                        }
                    }
                }
            }

            // Ensure all warps finish reading s_w[slot] before a later iteration overwrites it
            if (b + 2 < n_batches) {
                __syncthreads();
            }
        }
        if (done + FC < total_m) {
            __syncthreads();
        }
    }
    (void) K;
#else
    (void) W; (void) X; (void) ids; (void) Y;
    (void) M; (void) nb_arg; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) x_s2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

static bool nano_mmid2_launch_mxfp4_small(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int nb       = K / NANO_MXFP4_QK;
    const int n_routes = n_ids * n_tok;

    const int64_t w_nb2   = (int64_t) src0->nb[2];
    const int64_t x_s1    = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2    = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1    = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2    = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride  = (int) (ids->nb[1] / sizeof(int32_t));
    cudaStream_t stream   = ctx.stream();

    if (nb == 24) {
        if (ggml_cuda_nano_mxfp4_up_preq_try(ctx, src0, src1, ids, dst, multi_tok)) {
            return true;
        }
        const dim3 grid((unsigned) ((M + 31) / 32), (unsigned) n_routes);
        if (multi_tok) {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<24, true>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<24, true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        } else {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<24, false>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<24, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        }
    } else {
        const dim3 grid((unsigned) ((M + 15) / 16), (unsigned) n_routes);
        if (multi_tok) {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<0, true>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<0, true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        } else {
            static std::atomic<uint32_t> co{0};
            nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_small<0, false>,
                                         (int) cudaSharedmemCarveoutMaxShared, stream);
            k_nano_mxfp4_small<0, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// =================================================================================================
// LEVER 2: MXFP4 Large-K Routed-Expert Kernels (K >= 2048, K % 512 == 0, nb >= 64, any M)
//   - N = 1 (k_nano_mxfp4_large_t1): 4-warp cooperative-K across 8 rows/CTA, continuous
//     double-buffered 64-block (1,088 B = 68 x 16B) cp.async.cg.16 + L2::evict_first, inline
//     swizzled Q8_1 (128-block K-chunks -> 7.9 KB SMEM -> up to 12 CTAs/SM = 48 warps/SM),
//     0-ULP bit-exact to mul_mat_vec_q<GGML_TYPE_MXFP4, 1, small_k=false>.
//   - N = 2..7 (k_nano_mxfp4_large_tn): 4-warp ballot-dedup (n_routes <= 128), 2 rows/warp (8/CTA),
//     per-warp independent double-buffered 32-block (544 B = 34 x 16B) cp.async.cg.16,
//     decode-once across FC=4 routes/pass, matching mul_mat_vec_q_moe.
// =================================================================================================
__global__ void __launch_bounds__(128, 8)
k_nano_mxfp4_large_t1(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t y_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS   = 4;
    constexpr int R_CTA    = 8;
    constexpr int K_CHUNK  = 128; // 128 blocks = 4096 elements -> 1 single chunk for Nano DOWN
    constexpr int STRIP_B  = 64 * NANO_MXFP4_BLK_BYTES; // 1,088 B = 68 x 16B
    constexpr int STRIP_P  = STRIP_B + 16;              // 1,104 B (+16B SMEM guard)

    const int row0 = (int) blockIdx.x * R_CTA;
    const int r0   = (int) blockIdx.y;
    if (row0 >= M || r0 >= n_ids) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t eid = __ldg(ids + r0);

    // Invalid/skipped route check BEFORE deduplication
    if (eid < 0 || eid >= n_exp) {
        float * y_dst = Y + (int64_t) r0 * y_s1 + row0;
        if (tid < R_CTA && (row0 + tid) < M) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, n_ids, true, lane)) {
        return;
    }

    __shared__ __align__(16) union {
        uint8_t w[2][STRIP_P];
        float   red[NWARPS - 1][R_CTA][32]; // 3,072 B (max of 2,208 B and 3,072 B)
    } u;
    __shared__ __align__(16) int8_t s_xq[K_CHUNK][32]; // 4,096 B
    __shared__               half   s_xd[K_CHUNK];     //   256 B
    __shared__               int    s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               int    s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_ids, eid, n_ids, n_ids, true, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int row_bytes = nb * NANO_MXFP4_BLK_BYTES;
    const int rows_eff  = min(R_CTA, M - row0);
    const uint8_t * exp_base = W + (int64_t) eid * w_nb2 + (int64_t) row0 * row_bytes;
    const uint64_t l2_pol    = nano_l2_evict_first();

    const uint32_t sm_w0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.w[0][0]));
    const uint32_t sm_w1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.w[1][0]));
    const int half_idx   = lane & 1;
    const int w_blk_off  = warp * 16 + (lane >> 1); // 0..63 within each 64-block strip

    for (int m_idx = 0; m_idx < total_m; ++m_idx) {
        const int rt = s_routes[m_idx];
        const float * x_ptr = X + (int64_t) (rt % ne11) * x_s1;
        float * y_dst       = Y + (int64_t) rt * y_s1 + row0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int k_chunk = 0; k_chunk < nb; k_chunk += K_CHUNK) {
            const int cblks     = min(K_CHUNK, nb - k_chunk);
            const int n_kstrips = (cblks + 63) >> 6; // 1 or 2
            const int n_total   = rows_eff * n_kstrips;

            // Inline swizzled Q8_1 quantization of cblks blocks across all 4 warps
            for (int blk = warp; blk < cblks; blk += NWARPS) {
                nano_quantize_q8_1_swizzled_warp(
                    x_ptr + (int64_t) (k_chunk + blk) * 32, s_xq[blk], &s_xd[blk], lane);
            }

            auto issue_strip = [&](int s_idx, uint32_t sm_base) {
                const int r_i   = (n_kstrips == 2) ? (s_idx >> 1) : s_idx;
                const int ks_i  = (n_kstrips == 2) ? (s_idx & 1)  : 0;
                const int k_off = k_chunk + ks_i * 64;
                const int sblks = min(64, nb - k_off);
                const int nbytes = sblks * NANO_MXFP4_BLK_BYTES; // sblks % 16 == 0 -> nbytes % 16 == 0
                const uint8_t * gsrc = exp_base + (int64_t) r_i * row_bytes + (int64_t) k_off * NANO_MXFP4_BLK_BYTES;
                if (tid * 16 < nbytes) {
                    nano_cp_async_cg16_ef(sm_base + (uint32_t) (tid * 16), gsrc + tid * 16, l2_pol);
                }
                nano_cp_async_commit();
            };

            issue_strip(0, sm_w0);

            for (int s = 0; s < n_total; ++s) {
                const int slot = s & 1;
                const uint32_t nxt_sm = (slot == 0) ? sm_w1 : sm_w0;
                if (s + 1 < n_total) {
                    issue_strip(s + 1, nxt_sm);
                    nano_cp_async_wait<1>();
                } else {
                    nano_cp_async_wait<0>();
                }
                __syncthreads();

                const int r_i   = (n_kstrips == 2) ? (s >> 1) : s;
                const int ks_i  = (n_kstrips == 2) ? (s & 1)  : 0;
                const int sblks = min(64, cblks - ks_i * 64);

                if (w_blk_off < sblks) {
                    const uint32_t * sb_u32 = reinterpret_cast<const uint32_t *>(&u.w[slot][0]);
                    uint8_t e; uint32_t q0, q1;
                    nano_mxfp4_extract_half(sb_u32, w_blk_off, half_idx, e, q0, q1);
                    const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                    const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                    const int x_idx = ks_i * 64 + w_blk_off;
                    const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[x_idx] + half_idx * 16);
                    int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                    sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                    sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                    sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                    const float d = (ggml_cuda_e8m0_to_fp32(e) * 0.5f) * __half2float(s_xd[x_idx]);
                    const float fsumi = mxfp4_zero_i2f(sumi);
                    switch (r_i) {
                        case 0: a0 = __fmaf_rn(d, fsumi, a0); break;
                        case 1: a1 = __fmaf_rn(d, fsumi, a1); break;
                        case 2: a2 = __fmaf_rn(d, fsumi, a2); break;
                        case 3: a3 = __fmaf_rn(d, fsumi, a3); break;
                        case 4: a4 = __fmaf_rn(d, fsumi, a4); break;
                        case 5: a5 = __fmaf_rn(d, fsumi, a5); break;
                        case 6: a6 = __fmaf_rn(d, fsumi, a6); break;
                        default: a7 = __fmaf_rn(d, fsumi, a7); break;
                    }
                }

                if (s + 2 < n_total) {
                    __syncthreads();
                }
            }
            if (k_chunk + K_CHUNK < nb) {
                __syncthreads();
            }
        }

        // Exact mul_mat_vec_q per-lane cross-warp reduction: (((w0 + w1) + w2) + w3) -> warp_reduce_sum<32>
        __syncthreads();
        if (warp > 0) {
            const int wi = warp - 1;
            u.red[wi][0][lane] = a0; u.red[wi][1][lane] = a1;
            u.red[wi][2][lane] = a2; u.red[wi][3][lane] = a3;
            u.red[wi][4][lane] = a4; u.red[wi][5][lane] = a5;
            u.red[wi][6][lane] = a6; u.red[wi][7][lane] = a7;
        }
        __syncthreads();

        if (warp == 0) {
            auto finish_row = [&](int r_i, float v) {
                if (r_i < rows_eff) {
                    v += u.red[0][r_i][lane];
                    v += u.red[1][r_i][lane];
                    v += u.red[2][r_i][lane];
                    v = warp_reduce_sum<32>(v);
                    if (lane == 0) {
                        y_dst[r_i] = v;
                    }
                }
            };
            finish_row(0, a0); finish_row(1, a1); finish_row(2, a2); finish_row(3, a3);
            finish_row(4, a4); finish_row(5, a5); finish_row(6, a6); finish_row(7, a7);
        }

        if (m_idx + 1 < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W; (void) X; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) y_s1;
#endif
}

__global__ void __launch_bounds__(128, 6)
k_nano_mxfp4_large_tn(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2,
        int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS  = 4;
    constexpr int R_CTA   = 8;  // 2 rows per warp
    constexpr int FC      = 4;
    constexpr int K_CHUNK = 32; // 32 blocks = 544 B = 34 x 16B per warp
    constexpr int W_PAD   = K_CHUNK * NANO_MXFP4_BLK_BYTES + 16; // 560 B

    const int row0     = (int) blockIdx.x * R_CTA;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (row0 >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool ids_contig = (ids_stride == n_ids);
    const int32_t eid = nano_read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    // Invalid/skipped route check BEFORE deduplication
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + row0;
        if (tid < R_CTA && (row0 + tid) < M) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) uint8_t       s_w[NWARPS][2][W_PAD];      // 4,480 B
    __shared__ __align__(16) int8_t        s_xq[FC][K_CHUNK][32];      // 4,096 B
    __shared__               half          s_xd[FC][K_CHUNK];          //   256 B
    __shared__               int           s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               const float * s_xptrs[FC];
    __shared__               int64_t       s_yoff[FC];
    __shared__               int           s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int row_bytes = nb * NANO_MXFP4_BLK_BYTES;
    const int g_rowA    = row0 + warp * 2;
    const int g_rowB    = g_rowA + 1;
    const bool has_A    = (g_rowA < M);
    const bool has_B    = (g_rowB < M);
    const uint8_t * w_rowA = W + (int64_t) eid * w_nb2 + (int64_t) g_rowA * row_bytes;
    const uint8_t * w_rowB = w_rowA + row_bytes;
    const uint64_t l2_pol  = nano_l2_evict_first();

    const uint32_t sm_w0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[warp][0][0]));
    const uint32_t sm_w1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[warp][1][0]));
    const int b_lo       = lane >> 1; // 0..15
    const int half_idx   = lane & 1;

    auto warp_cp_chunk = [&](uint32_t sm_base, const uint8_t * gsrc, int nbytes) {
        // nbytes is 272 (17x16B) or 544 (34x16B): 1 or 2 warp-coalesced cp.async.cg.16 instructions
        if (lane * 16 < nbytes) {
            nano_cp_async_cg16_ef(sm_base + (uint32_t) (lane * 16), gsrc + lane * 16, l2_pol);
        }
        if ((lane + 32) * 16 < nbytes) {
            nano_cp_async_cg16_ef(sm_base + (uint32_t) ((lane + 32) * 16), gsrc + (lane + 32) * 16, l2_pol);
        }
        nano_cp_async_commit();
    };

    for (int done = 0; done < total_m; done += FC) {
        const int nc = min(FC, total_m - done);

        if (tid < nc) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_yoff[tid]  = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
            s_xptrs[tid] = X + (int64_t) (rs % ne11) * x_s1 + (int64_t) rt_tok * x_s2;
        }
        __syncthreads();

        float accA[FC];
        float accB[FC];
#pragma unroll
        for (int j = 0; j < FC; ++j) {
            accA[j] = 0.0f;
            accB[j] = 0.0f;
        }

        for (int k0 = 0; k0 < nb; k0 += K_CHUNK) {
            const int cblks  = min(K_CHUNK, nb - k0);
            const int cbytes = cblks * NANO_MXFP4_BLK_BYTES; // 272 or 544 bytes

            const int total_qblks = nc * cblks;
            for (int qb = warp; qb < total_qblks; qb += NWARPS) {
                const int j   = qb / cblks;
                const int blk = qb - j * cblks;
                nano_quantize_q8_1_swizzled_warp(
                    s_xptrs[j] + (int64_t) (k0 + blk) * 32, s_xq[j][blk], &s_xd[j][blk], lane);
            }

            // Warp-independent double-buffered cp.async for rowA and rowB (overlap with __syncthreads)
            if (has_A) {
                warp_cp_chunk(sm_w0, w_rowA + (int64_t) k0 * NANO_MXFP4_BLK_BYTES, cbytes);
            }
            if (has_B) {
                warp_cp_chunk(sm_w1, w_rowB + (int64_t) k0 * NANO_MXFP4_BLK_BYTES, cbytes);
            }
            __syncthreads();

            auto eval_row_chunk = [&](const uint32_t * sb_u32, float (&acc)[FC]) {
                // Sub-chunk 0 (blocks 0..15)
                {
                    uint8_t e; uint32_t q0, q1;
                    nano_mxfp4_extract_half(sb_u32, b_lo, half_idx, e, q0, q1);
                    const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                    const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_lo] + half_idx * 16);
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            acc[j] = __fmaf_rn(de * __half2float(s_xd[j][b_lo]), mxfp4_zero_i2f(sumi), acc[j]);
                        }
                    }
                }
                // Sub-chunk 1 (blocks 16..31) when cblks == 32
                if (cblks > 16) {
                    const int b_hi = 16 + b_lo;
                    uint8_t e; uint32_t q0, q1;
                    nano_mxfp4_extract_half(sb_u32, b_hi, half_idx, e, q0, q1);
                    const int2 v0 = nano_mxfp4_decode_interleaved(q0);
                    const int2 v1 = nano_mxfp4_decode_interleaved(q1);
                    const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
                    for (int j = 0; j < FC; ++j) {
                        if (j < nc) {
                            const int4 x4 = *reinterpret_cast<const int4 *>(s_xq[j][b_hi] + half_idx * 16);
                            int sumi = ggml_cuda_dp4a(v0.x, x4.x, MXFP4_ZERO_I2F_BIAS_I32);
                            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
                            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
                            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
                            acc[j] = __fmaf_rn(de * __half2float(s_xd[j][b_hi]), mxfp4_zero_i2f(sumi), acc[j]);
                        }
                    }
                }
            };

            if (has_A) {
                if (has_B) {
                    nano_cp_async_wait<1>();
                } else {
                    nano_cp_async_wait<0>();
                }
                nano_warpsync_all();
                eval_row_chunk(reinterpret_cast<const uint32_t *>(&s_w[warp][0][0]), accA);
            }
            if (has_B) {
                nano_cp_async_wait<0>();
                nano_warpsync_all();
                eval_row_chunk(reinterpret_cast<const uint32_t *>(&s_w[warp][1][0]), accB);
            }

            if (k0 + K_CHUNK < nb) {
                __syncthreads();
            }
        }

        if (has_A) {
#pragma unroll
            for (int j = 0; j < FC; ++j) {
                if (j < nc) {
                    const float sum = warp_reduce_sum<32>(accA[j]);
                    if (lane == 0) {
                        Y[s_yoff[j] + g_rowA] = sum;
                    }
                }
            }
        }
        if (has_B) {
#pragma unroll
            for (int j = 0; j < FC; ++j) {
                if (j < nc) {
                    const float sum = warp_reduce_sum<32>(accB[j]);
                    if (lane == 0) {
                        Y[s_yoff[j] + g_rowB] = sum;
                    }
                }
            }
        }

        if (done + FC < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W; (void) X; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) x_s2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

static bool nano_mmid2_launch_mxfp4_large(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int nb       = K / NANO_MXFP4_QK;
    const int n_routes = n_ids * n_tok;

    const int64_t w_nb2   = (int64_t) src0->nb[2];
    const int64_t x_s1    = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2    = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1    = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2    = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride  = (int) (ids->nb[1] / sizeof(int32_t));
    cudaStream_t stream   = ctx.stream();

    const dim3 grid((unsigned) ((M + 7) / 8), (unsigned) n_routes);
    if (multi_tok) {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_large_tn,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_mxfp4_large_tn<<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
    } else {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_mxfp4_large_t1,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_mxfp4_large_t1<<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, nb, n_exp, n_ids, ne11, w_nb2, x_s1, y_s1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// =================================================================================================
// LEVER 3: AIF25_V3 / AIF25_V3_128 Small-K Routed-Expert Kernels (nch in {4, 6, 8}, e.g. K=768 UP)
//   - Single launch (inline WHT256/128 + transposed Q8_1 loaded ONCE into registers across 4 slabs!)
//   - WARPS = nch (1 warp per 128-col chunk, zero SpanStepper branches, 6 warps/CTA = 48 warps/SM)
//   - SLABS = 4 (64 rows/CTA) continuous cp.async.cg.16 + L2::evict_first double-buffered pipeline
//   - N = 1 (dp4a): 0-ULP bit-exact to k_aif25v3_decode_t1<SPAN, true, 3, false> via exact 3-chain sum
//   - N = 2..8 (IMMA): inline ballot dedup up to n_routes <= 128 (eliminates bucketizer at N=6..8
//     even on 6000-slot cache pools!), 0-ULP bit-exact to aif25v3_moe_eval_imma8<SPAN, 3>
// =================================================================================================
template <int SPAN, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 6) ? 6 : (32 / WARPS))
k_nano_aif25_small_t1(
        const uint8_t * __restrict__ W_slab,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int n_exp, int n_ids, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t y_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SLABS   = 4;
    constexpr int SC_N    = nano_aif_chunks_per_span<SPAN>();
    constexpr int SP_B    = nano_aif_span_bytes<SPAN>();
    constexpr int N_SPANS = WARPS / SC_N;
    static_assert(WARPS % SC_N == 0, "WARPS must be a multiple of chunks_per_span");

    const int ng    = M >> 4;
    const int slab0 = (int) blockIdx.x * SLABS;
    const int r0    = (int) blockIdx.y;
    if (slab0 >= ng || r0 >= n_ids) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int slabs_eff = min(SLABS, ng - slab0);

    const int32_t eid = __ldg(ids + r0);
    if (eid < 0 || eid >= n_exp) {
        float * y_dst = Y + (int64_t) r0 * y_s1 + (int64_t) slab0 * 16;
        if (tid < slabs_eff * 16) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, n_ids, true, lane)) {
        return;
    }

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 5,120 / 7,680 / 10,240 B
        struct {
            float ch[WARPS][SLABS][16][4]; // 4,096 / 6,144 / 8,192 B
            float wsc[N_SPANS][SLABS][16]; // <= 1,024 / 2,048 B (total <= sizeof(pay) = 0 extra SMEM!)
        } r;
    } u;
    __shared__ __align__(16) int8_t s_xq[WARPS * 128]; // 512 / 768 / 1,024 B
    __shared__               float2 s_xds[WARPS];      //  32 /  48 /    64 B
    __shared__               int    s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               int    s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_ids, eid, n_ids, n_ids, true, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const bool bcast_x  = (ne11 == 1);
    const int n_passes  = bcast_x ? 1 : total_m;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const bool is_lane8   = (lane < 8);
    const float bias_t    = (t == 0) ? NANO_AIF_NEG_BIAS : 0.0f;
    const uint64_t l2_pol = nano_l2_evict_first();

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w3_idx]));

    const int sp_idx          = warp / SC_N;
    const int sub_idx         = warp % SC_N;
    const int64_t slab_stride = (int64_t) N_SPANS * SP_B;
    const uint8_t * slab_base = W_slab + (int64_t) eid * w_nb2 + (int64_t) slab0 * slab_stride;
    const int64_t sc_off      = (int64_t) sp_idx * SP_B;
    const int64_t pay_off     = sc_off + NANO_AIF_SC_BYTES + (int64_t) sub_idx * NANO_AIF_CH_BYTES;

    for (int p = 0; p < n_passes; ++p) {
        const int rt0 = s_routes[p];
        const float * x_row = X + (bcast_x ? 0 : (int64_t) (rt0 % ne11) * x_s1);

        // Inline WHT + transposed Q8_1 into SMEM (warps 0..N_SPANS-1 in parallel)
        if (warp < N_SPANS) {
            float2 ds0, ds1;
            nano_aif_inline_wht_q8<SPAN>(x_row + (int64_t) warp * SPAN, s_xq + warp * SPAN, ds0, ds1, lane);
            if (lane == 0) {
                s_xds[warp * SC_N] = ds0;
                if constexpr (SC_N == 2) {
                    s_xds[warp * SC_N + 1] = ds1;
                }
            }
        }
        __syncthreads();

        // Load this warp's chunk activation ONCE into registers across all 4 slabs
        const int4   x_lo = *reinterpret_cast<const int4 *>(s_xq + warp * 128 + t * 32 +  0);
        const int4   x_hi = *reinterpret_cast<const int4 *>(s_xq + warp * 128 + t * 32 + 16);
        const float2 ds   = s_xds[warp];

        // Prologue: issue slab 0 payload via cp.async.cg.16 + L2::evict_first
        {
            const uint8_t * pp = slab_base + pay_off;
            nano_cp_async_cg16_ef(sm_cp0, pp + lane * 16, l2_pol);
            if (is_lane8) {
                nano_cp_async_cg16_ef(sm_cp1, pp + 512 + lane * 16, l2_pol);
            }
            nano_cp_async_commit();
        }

        float a0_0 = 0.0f, a1_0 = 0.0f;
        float a0_1 = 0.0f, a1_1 = 0.0f;
        float a0_2 = 0.0f, a1_2 = 0.0f;
        float a0_3 = 0.0f, a1_3 = 0.0f;

        auto eval_slab = [&](int s_idx, float & out0, float & out1) {
            const uint32_t off = (uint32_t) (s_idx & 1) * SB;
            const uint32_t nxt = (uint32_t) ((s_idx ^ 1) & 1) * SB;

            nano_cp_async_wait<0>();
            nano_warpsync_all();

            if (s_idx + 1 < slabs_eff) {
                const uint8_t * pp_nxt = slab_base + (int64_t) (s_idx + 1) * slab_stride + pay_off;
                nano_cp_async_cg16_ef(sm_cp0 + nxt, pp_nxt + lane * 16, l2_pol);
                if (is_lane8) {
                    nano_cp_async_cg16_ef(sm_cp1 + nxt, pp_nxt + 512 + lane * 16, l2_pol);
                }
                nano_cp_async_commit();
            }

            const int dp0 = nano_aif_eval_row_dp4a(
                nano_lds_u32(sm_wa + off), nano_lds_u32(sm_wa + off + 4u),
                nano_lds_u32(sm_wa + off + 8u), nano_lds_u32(sm_wd + off), sh0, x_lo, x_hi);
            const int dp1 = nano_aif_eval_row_dp4a(
                nano_lds_u32(sm_wa + off + 320u), nano_lds_u32(sm_wa + off + 324u),
                nano_lds_u32(sm_wa + off + 328u), nano_lds_u32(sm_wd + off + 320u), sh0, x_lo, x_hi);

            out0 = __fmaf_rn(ds.y, bias_t, (float) dp0 * ds.x);
            out1 = __fmaf_rn(ds.y, bias_t, (float) dp1 * ds.x);
        };

        eval_slab(0, a0_0, a1_0);
        if (slabs_eff > 1) eval_slab(1, a0_1, a1_1);
        if (slabs_eff > 2) eval_slab(2, a0_2, a1_2);
        if (slabs_eff > 3) eval_slab(3, a0_3, a1_3);

        // Reuse u.pay as u.r (terms + wsc) for exact FFMA 3-chain reduction matching k_aif25v3_decode_t1<SPAN, true, 3, false>
        __syncthreads();
        u.r.ch[warp][0][g][t]     = a0_0; u.r.ch[warp][0][g + 8][t] = a1_0;
        if (slabs_eff > 1) { u.r.ch[warp][1][g][t] = a0_1; u.r.ch[warp][1][g + 8][t] = a1_1; }
        if (slabs_eff > 2) { u.r.ch[warp][2][g][t] = a0_2; u.r.ch[warp][2][g + 8][t] = a1_2; }
        if (slabs_eff > 3) { u.r.ch[warp][3][g][t] = a0_3; u.r.ch[warp][3][g + 8][t] = a1_3; }
        for (int wi = tid; wi < N_SPANS * slabs_eff * 16; wi += WARPS * 32) {
            const int row  = wi & 15;
            const int tmpi = wi >> 4;
            const int s_i  = tmpi % slabs_eff;
            const int sp_i = tmpi / slabs_eff;
            const half * sp = reinterpret_cast<const half *>(slab_base + (int64_t) s_i * slab_stride + (int64_t) sp_i * SP_B);
            u.r.wsc[sp_i][s_i][row] = __half2float(__ldg(&sp[row]));
        }
        __syncthreads();

        if (tid < slabs_eff * 16) {
            const int s_i = tid >> 4;
            const int r_i = tid & 15;
            float sum = 0.0f;
#pragma unroll
            for (int vw = 0; vw < 3; ++vw) {
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll
                for (int ch = vw; ch < WARPS; ch += 3) {
                    const float wsc = u.r.wsc[ch / SC_N][s_i][r_i];
                    q0 = __fmaf_rn(wsc, u.r.ch[ch][s_i][r_i][0], q0);
                    q1 = __fmaf_rn(wsc, u.r.ch[ch][s_i][r_i][1], q1);
                    q2 = __fmaf_rn(wsc, u.r.ch[ch][s_i][r_i][2], q2);
                    q3 = __fmaf_rn(wsc, u.r.ch[ch][s_i][r_i][3], q3);
                }
                sum += ((q0 + q1) + q2) + q3;
            }
            const int out_row = (slab0 + s_i) * 16 + r_i;
            if (bcast_x) {
                for (int mi = 0; mi < total_m; ++mi) {
                    Y[(int64_t) s_routes[mi] * y_s1 + out_row] = sum;
                }
            } else {
                Y[(int64_t) rt0 * y_s1 + out_row] = sum;
            }
        }
        if (p + 1 < n_passes) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X; (void) ids; (void) Y;
    (void) M; (void) n_exp; (void) n_ids; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) y_s1;
#endif
}

template <int SPAN, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 6) ? 6 : (32 / WARPS))
k_nano_aif25_small_tn(
        const uint8_t * __restrict__ W_slab,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2,
        int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SLABS   = 4;
    constexpr int SC_N    = nano_aif_chunks_per_span<SPAN>();
    constexpr int SP_B    = nano_aif_span_bytes<SPAN>();
    constexpr int N_SPANS = WARPS / SC_N;
    static_assert(WARPS % SC_N == 0, "WARPS must be a multiple of chunks_per_span");

    const int ng       = M >> 4;
    const int slab0    = (int) blockIdx.x * SLABS;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (slab0 >= ng || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int slabs_eff   = min(SLABS, ng - slab0);
    const bool ids_contig = (ids_stride == n_ids);

    const int32_t eid = nano_read_exp(ids, r0, n_ids, ids_stride, ids_contig);
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + (int64_t) slab0 * 16;
        if (tid < slabs_eff * 16) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 5,120 / 7,680 / 10,240 B
        struct {
            float out[WARPS][2][8][16]; // 4,096 / 6,144 / 8,192 B (2 slabs per pair)
            float wsc[N_SPANS][2][16];  // <= 1,024 B (total < sizeof(pay) = 0 extra SMEM!)
        } r;
    } u;
    __shared__ __align__(16) int8_t        s_xq[WARPS * 128]; // 512 / 768 / 1,024 B
    __shared__               float2        s_xds[WARPS];
    __shared__               int           s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               const float * s_xptrs[8];
    __shared__               int64_t       s_yoff[8];
    __shared__               int           s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m     = s_total_m;
    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const bool is_lane8   = (lane < 8);
    const uint64_t l2_pol = nano_l2_evict_first();

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w3_idx]));

    const int sp_idx          = warp / SC_N;
    const int sub_idx         = warp % SC_N;
    const int64_t slab_stride = (int64_t) N_SPANS * SP_B;
    const uint8_t * slab_base = W_slab + (int64_t) eid * w_nb2 + (int64_t) slab0 * slab_stride;
    const int64_t sc_off      = (int64_t) sp_idx * SP_B;
    const int64_t pay_off     = sc_off + NANO_AIF_SC_BYTES + (int64_t) sub_idx * NANO_AIF_CH_BYTES;

    for (int done = 0; done < total_m; done += 8) {
        const int cnt = min(8, total_m - done);

        if (tid < cnt) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_yoff[tid]  = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
            s_xptrs[tid] = X + (int64_t) (rs % ne11) * x_s1 + (int64_t) rt_tok * x_s2;
        }
        __syncthreads();

        // Prepare IMMA B-operand registers (xb_lo, xb_hi, ds0, ds1) ONCE across all 4 slabs!
        uint4  xb_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4  xb_hi = make_uint4(0u, 0u, 0u, 0u);
        float2 ds0   = make_float2(0.0f, 0.0f);
        float2 ds1   = make_float2(0.0f, 0.0f);

        for (int r = 0; r < cnt; ++r) {
            if (warp < N_SPANS) {
                float2 r_ds0, r_ds1;
                nano_aif_inline_wht_q8<SPAN>(s_xptrs[r] + (int64_t) warp * SPAN, s_xq + warp * SPAN, r_ds0, r_ds1, lane);
                if (lane == 0) {
                    s_xds[warp * SC_N] = r_ds0;
                    if constexpr (SC_N == 2) {
                        s_xds[warp * SC_N + 1] = r_ds1;
                    }
                }
            }
            __syncthreads();
            if (g == r) {
                xb_lo = *reinterpret_cast<const uint4 *>(s_xq + warp * 128 + t * 32 +  0);
                xb_hi = *reinterpret_cast<const uint4 *>(s_xq + warp * 128 + t * 32 + 16);
            }
            if (t * 2 == r) {
                ds0 = s_xds[warp];
            }
            if (t * 2 + 1 == r) {
                ds1 = s_xds[warp];
            }
            __syncthreads();
        }

        // Process slabs in 2 pairs of 2 slabs -> peak 8 accumulators + 0 extra SMEM!
        for (int s_base = 0; s_base < slabs_eff; s_base += 2) {
            const int sp_cnt = min(2, slabs_eff - s_base);

            // Prologue: issue slab s_base
            {
                const uint8_t * pp = slab_base + (int64_t) s_base * slab_stride + pay_off;
                nano_cp_async_cg16_ef(sm_cp0, pp + lane * 16, l2_pol);
                if (is_lane8) {
                    nano_cp_async_cg16_ef(sm_cp1, pp + 512 + lane * 16, l2_pol);
                }
                nano_cp_async_commit();
            }

            float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            auto eval_imma_slab = [&](int loc, float (&acc)[4]) {
                const int s_idx = s_base + loc;
                const uint32_t off = (uint32_t) (loc & 1) * SB;
                const uint32_t nxt = (uint32_t) ((loc ^ 1) & 1) * SB;

                nano_cp_async_wait<0>();
                nano_warpsync_all();

                if (loc + 1 < sp_cnt) {
                    const uint8_t * pp_nxt = slab_base + (int64_t) (s_idx + 1) * slab_stride + pay_off;
                    nano_cp_async_cg16_ef(sm_cp0 + nxt, pp_nxt + lane * 16, l2_pol);
                    if (is_lane8) {
                        nano_cp_async_cg16_ef(sm_cp1 + nxt, pp_nxt + 512 + lane * 16, l2_pol);
                    }
                    nano_cp_async_commit();
                }

                const uint32_t a0 = nano_lds_u32(sm_wa + off),        b0 = nano_lds_u32(sm_wa + off + 4u);
                const uint32_t c0 = nano_lds_u32(sm_wa + off + 8u),   d0 = nano_lds_u32(sm_wd + off);
                const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
                const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
                const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

                const uint32_t a1 = nano_lds_u32(sm_wa + off + 320u), b1 = nano_lds_u32(sm_wa + off + 324u);
                const uint32_t c1 = nano_lds_u32(sm_wa + off + 328u), d1 = nano_lds_u32(sm_wd + off + 320u);
                const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
                const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
                const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

                // Bounded range: 128 * 45 * 127 = 731,520 << 2^22 -> bit-exact IEEE-754 float-bias I2F.
                int c[4];
                uint32_t fa[4];

                nano_aif_decode_window_2q(u0_0, fa[0], fa[2]);
                nano_aif_decode_window_2q(u0_1, fa[1], fa[3]);
                nano_aif_mma_m16n8k32_s8_magic(c, fa, xb_lo.x, xb_lo.y);

                nano_aif_decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
                nano_aif_decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
                nano_aif_mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

                nano_aif_decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
                nano_aif_decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
                nano_aif_mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

                nano_aif_decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
                nano_aif_decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
                nano_aif_mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

                acc[0] = __fmaf_rn(ds0.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[0]), 12582912.0f) * ds0.x);
                acc[1] = __fmaf_rn(ds1.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[1]), 12582912.0f) * ds1.x);
                acc[2] = __fmaf_rn(ds0.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[2]), 12582912.0f) * ds0.x);
                acc[3] = __fmaf_rn(ds1.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[3]), 12582912.0f) * ds1.x);
            };

            eval_imma_slab(0, acc0);
            if (sp_cnt > 1) {
                eval_imma_slab(1, acc1);
            }

            __syncthreads();
            u.r.out[warp][0][t * 2 + 0][g]     = acc0[0];
            u.r.out[warp][0][t * 2 + 1][g]     = acc0[1];
            u.r.out[warp][0][t * 2 + 0][g + 8] = acc0[2];
            u.r.out[warp][0][t * 2 + 1][g + 8] = acc0[3];
            if (sp_cnt > 1) {
                u.r.out[warp][1][t * 2 + 0][g]     = acc1[0];
                u.r.out[warp][1][t * 2 + 1][g]     = acc1[1];
                u.r.out[warp][1][t * 2 + 0][g + 8] = acc1[2];
                u.r.out[warp][1][t * 2 + 1][g + 8] = acc1[3];
            }
            for (int wi = tid; wi < N_SPANS * sp_cnt * 16; wi += WARPS * 32) {
                const int row  = wi & 15;
                const int tmpi = wi >> 4;
                const int loc  = tmpi % sp_cnt;
                const int sp_i = tmpi / sp_cnt;
                const half * sp = reinterpret_cast<const half *>(slab_base + (int64_t) (s_base + loc) * slab_stride + (int64_t) sp_i * SP_B);
                u.r.wsc[sp_i][loc][row] = __half2float(__ldg(&sp[row]));
            }
            __syncthreads();

            // Exact FFMA 3-chain reduction matching aif25v3_moe_eval_imma8<SPAN, 3>
            const int total_out = sp_cnt * cnt * 16;
            for (int idx = tid; idx < total_out; idx += WARPS * 32) {
                const int row   = idx & 15;
                const int tmp_i = idx >> 4;
                const int n_loc = tmp_i % cnt;
                const int loc   = tmp_i / cnt;
                float tot = 0.0f;
#pragma unroll
                for (int vw = 0; vw < 3; ++vw) {
                    float chain = 0.0f;
#pragma unroll
                    for (int ch = vw; ch < WARPS; ch += 3) {
                        chain = __fmaf_rn(u.r.wsc[ch / SC_N][loc][row], u.r.out[ch][loc][n_loc][row], chain);
                    }
                    tot += chain;
                }
                Y[s_yoff[n_loc] + (int64_t) (slab0 + s_base + loc) * 16 + row] = tot;
            }

            if (s_base + 2 < slabs_eff) {
                __syncthreads();
            }
        }

        if (done + 8 < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X; (void) ids; (void) Y;
    (void) M; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) x_s2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

template <int SPAN, int WARPS>
static void nano_mmid2_launch_aif25_small_inst(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int ng       = M >> 4;
    const int n_routes = n_ids * n_tok;

    const int64_t w_nb2  = (int64_t) src0->nb[2];
    const int64_t x_s1   = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2   = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1   = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2   = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    cudaStream_t stream  = ctx.stream();

    const dim3 grid((unsigned) ((ng + 3) / 4), (unsigned) n_routes);
    if (multi_tok) {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_aif25_small_tn<SPAN, WARPS>,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_aif25_small_tn<SPAN, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
    } else {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_aif25_small_t1<SPAN, WARPS>,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_aif25_small_t1<SPAN, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, n_exp, n_ids, ne11, w_nb2, x_s1, y_s1);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool nano_mmid2_launch_aif25_small(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int span = ggml_aif25_v3_span(src0->type);
    const int nch  = (int) (src0->ne[0] >> 7);
    if (multi_tok && ggml_cuda_nano_aif25_up_preq_try(ctx, src0, src1, ids, dst)) {
        return true;
    }
    if (span == 256) {
        if (nch == 4) { nano_mmid2_launch_aif25_small_inst<256, 4>(ctx, src0, src1, ids, dst, multi_tok); return true; }
        if (nch == 6) { nano_mmid2_launch_aif25_small_inst<256, 6>(ctx, src0, src1, ids, dst, multi_tok); return true; }
        if (nch == 8) { nano_mmid2_launch_aif25_small_inst<256, 8>(ctx, src0, src1, ids, dst, multi_tok); return true; }
    } else if (span == 128) {
        if (nch == 4) { nano_mmid2_launch_aif25_small_inst<128, 4>(ctx, src0, src1, ids, dst, multi_tok); return true; }
        if (nch == 6) { nano_mmid2_launch_aif25_small_inst<128, 6>(ctx, src0, src1, ids, dst, multi_tok); return true; }
        if (nch == 8) { nano_mmid2_launch_aif25_small_inst<128, 8>(ctx, src0, src1, ids, dst, multi_tok); return true; }
    }
    return false;
}

// =================================================================================================
// LEVER 4: AIF25_V3 / AIF25_V3_128 Large-K Routed-Expert Kernels (nch >= 16, e.g. K=4096 DOWN)
//   - Single launch (inline WHT256/128 overlapped behind in-flight cp.async.cg.16 + L2::evict_first!)
//   - WARPS = 8 (256 threads/CTA, 32-48 warps/SM vs 17 warps/SM before = 2-2.7x higher occupancy!)
//   - 2x fewer FP16 weight-scale loads per 256-span, balanced 4 chunks/warp (vs 11/11/10), 0 SpanStepper branches
//   - Super-block exact 3-chain reduction (1 pass for K <= 4096; 24-chunk super-blocks for K > 4096)
//   - N = 1 (dp4a): 0-ULP bit-exact to k_aif25v3_decode_t1<SPAN, true, 3, false>
//   - N = 2..8 (IMMA): inline ballot dedup up to n_routes <= 128 (eliminates bucketizer at N=6..8
//     even on 6000-slot cache pools!), 0-ULP bit-exact to aif25v3_moe_eval_imma8<SPAN, 3>
// =================================================================================================
template <int SPAN>
__global__ void __launch_bounds__(256, 4)
k_nano_aif25_large_t1(
        const uint8_t * __restrict__ W_slab,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int K, int n_exp, int n_ids, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t y_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 8;
    constexpr int SC_N  = nano_aif_chunks_per_span<SPAN>();
    constexpr int SP_B  = nano_aif_span_bytes<SPAN>();

    const int ng   = M >> 4;
    const int slab = (int) blockIdx.x;
    const int r0   = (int) blockIdx.y;
    if (slab >= ng || r0 >= n_ids) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int32_t eid = __ldg(ids + r0);
    if (eid < 0 || eid >= n_exp) {
        if (tid < 16) {
            Y[(int64_t) r0 * y_s1 + (int64_t) slab * 16 + tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, n_ids, true, lane)) {
        return;
    }

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 10,240 B
        struct {
            float ch[32][16][4];        //  8,192 B
            float wsc[32 / SC_N][16];   //  1,024 B (SPAN=256) / 2,048 B (SPAN=128) -> total <= 10,240 B (0 extra SMEM!)
        } r;
    } u;
    __shared__ __align__(16) int8_t s_xq[WARPS][SPAN]; // 2,048 B (SPAN=256) / 1,024 B (SPAN=128)
    __shared__               int    s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               int    s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_ids, eid, n_ids, n_ids, true, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const bool bcast_x  = (ne11 == 1);
    const int n_passes  = bcast_x ? 1 : total_m;
    const int nch       = K >> 7;
    const int n_spans   = nch / SC_N;
    const int sb_step   = (nch <= 32) ? nch : 24; // 24 % 3 == 0 && 24 % SC_N == 0

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const bool is_lane8   = (lane < 8);
    const float bias_t    = (t == 0) ? NANO_AIF_NEG_BIAS : 0.0f;
    const uint64_t l2_pol = nano_l2_evict_first();

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w3_idx]));

    const int64_t slab_stride = (int64_t) n_spans * SP_B;
    const uint8_t * my_slab   = W_slab + (int64_t) eid * w_nb2 + (int64_t) slab * slab_stride;
    int8_t * s_xq_warp        = &s_xq[warp][0];

    auto issue_chunk = [&](uint32_t sm_off, int sp_i, int sub_i) {
        const uint8_t * pp = my_slab + (int64_t) sp_i * SP_B + NANO_AIF_SC_BYTES + (int64_t) sub_i * NANO_AIF_CH_BYTES;
        nano_cp_async_cg16_ef(sm_cp0 + sm_off, pp + lane * 16, l2_pol);
        if (is_lane8) {
            nano_cp_async_cg16_ef(sm_cp1 + sm_off, pp + 512 + lane * 16, l2_pol);
        }
        nano_cp_async_commit();
    };

    for (int p = 0; p < n_passes; ++p) {
        const int rt0 = s_routes[p];
        const float * x_row = X + (bcast_x ? 0 : (int64_t) (rt0 % ne11) * x_s1);

        // Persistent exact 3-chain accumulators held in threads 0..63 (row = tid >> 2, q = tid & 3)
        float r0_acc = 0.0f, r1_acc = 0.0f, r2_acc = 0.0f;

        for (int ch_beg = 0; ch_beg < nch; ch_beg += sb_step) {
            const int sb_nch = min(sb_step, nch - ch_beg);
            const int sp_beg = ch_beg / SC_N;
            const int sp_end = sp_beg + (sb_nch / SC_N);

            // At most 4 chunks per warp per super-block -> 8 scalar regs, 0 stack!
            float v0_0 = 0.0f, v1_0 = 0.0f;
            float v0_1 = 0.0f, v1_1 = 0.0f;
            float v0_2 = 0.0f, v1_2 = 0.0f;
            float v0_3 = 0.0f, v1_3 = 0.0f;

            if constexpr (SPAN == 256) {
                const int sp0 = sp_beg + warp;
                const int sp1 = sp0 + WARPS;
                const bool has0 = (sp0 < sp_end);
                const bool has1 = (sp1 < sp_end);

                if (has0) {
                    // Issue chunk 0 of span sp0 FIRST so inline WHT256 overlaps 100% with HBM latency!
                    issue_chunk(0u, sp0, 0);
                    float2 ds0, ds1;
                    nano_aif_inline_wht_q8<256>(x_row + (int64_t) sp0 * 256, s_xq_warp, ds0, ds1, lane);

                    nano_cp_async_wait<0>();
                    nano_warpsync_all();
                    issue_chunk(SB, sp0, 1);

                    {
                        const int4 x_lo = *reinterpret_cast<const int4 *>(s_xq_warp + t * 32 +  0);
                        const int4 x_hi = *reinterpret_cast<const int4 *>(s_xq_warp + t * 32 + 16);
                        const int dp0 = nano_aif_eval_row_dp4a(
                            nano_lds_u32(sm_wa), nano_lds_u32(sm_wa + 4u),
                            nano_lds_u32(sm_wa + 8u), nano_lds_u32(sm_wd), sh0, x_lo, x_hi);
                        const int dp1 = nano_aif_eval_row_dp4a(
                            nano_lds_u32(sm_wa + 320u), nano_lds_u32(sm_wa + 324u),
                            nano_lds_u32(sm_wa + 328u), nano_lds_u32(sm_wd + 320u), sh0, x_lo, x_hi);
                        v0_0 = __fmaf_rn(ds0.y, bias_t, (float) dp0 * ds0.x);
                        v1_0 = __fmaf_rn(ds0.y, bias_t, (float) dp1 * ds0.x);
                    }

                    nano_cp_async_wait<0>();
                    nano_warpsync_all();
                    if (has1) {
                        issue_chunk(0u, sp1, 0);
                    }

                    {
                        const int4 x_lo = *reinterpret_cast<const int4 *>(s_xq_warp + 128 + t * 32 +  0);
                        const int4 x_hi = *reinterpret_cast<const int4 *>(s_xq_warp + 128 + t * 32 + 16);
                        const int dp0 = nano_aif_eval_row_dp4a(
                            nano_lds_u32(sm_wa + SB), nano_lds_u32(sm_wa + SB + 4u),
                            nano_lds_u32(sm_wa + SB + 8u), nano_lds_u32(sm_wd + SB), sh0, x_lo, x_hi);
                        const int dp1 = nano_aif_eval_row_dp4a(
                            nano_lds_u32(sm_wa + SB + 320u), nano_lds_u32(sm_wa + SB + 324u),
                            nano_lds_u32(sm_wa + SB + 328u), nano_lds_u32(sm_wd + SB + 320u), sh0, x_lo, x_hi);
                        v0_1 = __fmaf_rn(ds1.y, bias_t, (float) dp0 * ds1.x);
                        v1_1 = __fmaf_rn(ds1.y, bias_t, (float) dp1 * ds1.x);
                    }

                    if (has1) {
                        float2 ds2, ds3;
                        __syncwarp(); // finish transposed reads before overwriting s_xq_warp
                        nano_aif_inline_wht_q8<256>(x_row + (int64_t) sp1 * 256, s_xq_warp, ds2, ds3, lane);

                        nano_cp_async_wait<0>();
                        nano_warpsync_all();
                        issue_chunk(SB, sp1, 1);

                        {
                            const int4 x_lo = *reinterpret_cast<const int4 *>(s_xq_warp + t * 32 +  0);
                            const int4 x_hi = *reinterpret_cast<const int4 *>(s_xq_warp + t * 32 + 16);
                            const int dp0 = nano_aif_eval_row_dp4a(
                                nano_lds_u32(sm_wa), nano_lds_u32(sm_wa + 4u),
                                nano_lds_u32(sm_wa + 8u), nano_lds_u32(sm_wd), sh0, x_lo, x_hi);
                            const int dp1 = nano_aif_eval_row_dp4a(
                                nano_lds_u32(sm_wa + 320u), nano_lds_u32(sm_wa + 324u),
                                nano_lds_u32(sm_wa + 328u), nano_lds_u32(sm_wd + 320u), sh0, x_lo, x_hi);
                            v0_2 = __fmaf_rn(ds2.y, bias_t, (float) dp0 * ds2.x);
                            v1_2 = __fmaf_rn(ds2.y, bias_t, (float) dp1 * ds2.x);
                        }

                        nano_cp_async_wait<0>();
                        nano_warpsync_all();

                        {
                            const int4 x_lo = *reinterpret_cast<const int4 *>(s_xq_warp + 128 + t * 32 +  0);
                            const int4 x_hi = *reinterpret_cast<const int4 *>(s_xq_warp + 128 + t * 32 + 16);
                            const int dp0 = nano_aif_eval_row_dp4a(
                                nano_lds_u32(sm_wa + SB), nano_lds_u32(sm_wa + SB + 4u),
                                nano_lds_u32(sm_wa + SB + 8u), nano_lds_u32(sm_wd + SB), sh0, x_lo, x_hi);
                            const int dp1 = nano_aif_eval_row_dp4a(
                                nano_lds_u32(sm_wa + SB + 320u), nano_lds_u32(sm_wa + SB + 324u),
                                nano_lds_u32(sm_wa + SB + 328u), nano_lds_u32(sm_wd + SB + 320u), sh0, x_lo, x_hi);
                            v0_3 = __fmaf_rn(ds3.y, bias_t, (float) dp0 * ds3.x);
                            v1_3 = __fmaf_rn(ds3.y, bias_t, (float) dp1 * ds3.x);
                        }
                    }
                }

                __syncthreads();
                if (has0) {
                    const int lc0 = (sp0 - sp_beg) * 2;
                    u.r.ch[lc0 + 0][g][t] = v0_0; u.r.ch[lc0 + 0][g + 8][t] = v1_0;
                    u.r.ch[lc0 + 1][g][t] = v0_1; u.r.ch[lc0 + 1][g + 8][t] = v1_1;
                }
                if (has1) {
                    const int lc1 = (sp1 - sp_beg) * 2;
                    u.r.ch[lc1 + 0][g][t] = v0_2; u.r.ch[lc1 + 0][g + 8][t] = v1_2;
                    u.r.ch[lc1 + 1][g][t] = v0_3; u.r.ch[lc1 + 1][g + 8][t] = v1_3;
                }
            } else {
                // SPAN == 128: up to 4 chunks per warp (sp_beg + warp + {0, 8, 16, 24})
                const int sp0 = sp_beg + warp;
                if (sp0 < sp_end) {
                    issue_chunk(0u, sp0, 0);
                }
                auto eval_sp128 = [&](int k_idx, float & o0, float & o1) {
                    const int sp_i   = sp0 + k_idx * WARPS;
                    const int sp_nxt = sp_i + WARPS;
                    if (sp_i >= sp_end) {
                        return;
                    }
                    const uint32_t off = (uint32_t) (k_idx & 1) * SB;
                    const uint32_t nxt = (uint32_t) ((k_idx ^ 1) & 1) * SB;
                    float2 ds0, ds_unused;
                    if (k_idx > 0) {
                        __syncwarp();
                    }
                    nano_aif_inline_wht_q8<128>(x_row + (int64_t) sp_i * 128, s_xq_warp, ds0, ds_unused, lane);

                    nano_cp_async_wait<0>();
                    nano_warpsync_all();
                    if (sp_nxt < sp_end) {
                        issue_chunk(nxt, sp_nxt, 0);
                    }

                    const int4 x_lo = *reinterpret_cast<const int4 *>(s_xq_warp + t * 32 +  0);
                    const int4 x_hi = *reinterpret_cast<const int4 *>(s_xq_warp + t * 32 + 16);
                    const int dp0 = nano_aif_eval_row_dp4a(
                        nano_lds_u32(sm_wa + off), nano_lds_u32(sm_wa + off + 4u),
                        nano_lds_u32(sm_wa + off + 8u), nano_lds_u32(sm_wd + off), sh0, x_lo, x_hi);
                    const int dp1 = nano_aif_eval_row_dp4a(
                        nano_lds_u32(sm_wa + off + 320u), nano_lds_u32(sm_wa + off + 324u),
                        nano_lds_u32(sm_wa + off + 328u), nano_lds_u32(sm_wd + off + 320u), sh0, x_lo, x_hi);
                    o0 = __fmaf_rn(ds0.y, bias_t, (float) dp0 * ds0.x);
                    o1 = __fmaf_rn(ds0.y, bias_t, (float) dp1 * ds0.x);
                };
                eval_sp128(0, v0_0, v1_0);
                eval_sp128(1, v0_1, v1_1);
                eval_sp128(2, v0_2, v1_2);
                eval_sp128(3, v0_3, v1_3);

                __syncthreads();
                if (sp0 + 0 * WARPS < sp_end) { u.r.ch[warp +  0][g][t] = v0_0; u.r.ch[warp +  0][g + 8][t] = v1_0; }
                if (sp0 + 1 * WARPS < sp_end) { u.r.ch[warp +  8][g][t] = v0_1; u.r.ch[warp +  8][g + 8][t] = v1_1; }
                if (sp0 + 2 * WARPS < sp_end) { u.r.ch[warp + 16][g][t] = v0_2; u.r.ch[warp + 16][g + 8][t] = v1_2; }
                if (sp0 + 3 * WARPS < sp_end) { u.r.ch[warp + 24][g][t] = v0_3; u.r.ch[warp + 24][g + 8][t] = v1_3; }
            }

            // Coalesced cooperative load of span weight scales (1-2 LDGs/thread, 0 extra SMEM)
            {
                const int n_sp = sb_nch / SC_N;
                for (int si = tid; si < n_sp * 16; si += WARPS * 32) {
                    const int sp_loc = si >> 4;
                    const int row    = si & 15;
                    const half * sp_sc = reinterpret_cast<const half *>(my_slab + (int64_t) (sp_beg + sp_loc) * SP_B);
                    u.r.wsc[sp_loc][row] = __half2float(__ldg(&sp_sc[row]));
                }
            }
            __syncthreads();

            // Accumulate exact FFMA 3 virtual-warp chains into persistent regs of threads 0..63
            if (tid < 64) {
                const int row = tid >> 2;
                const int q   = tid & 3;
                for (int c = 0; c < sb_nch; c += 3) { r0_acc = __fmaf_rn(u.r.wsc[c / SC_N][row], u.r.ch[c][row][q], r0_acc); }
                for (int c = 1; c < sb_nch; c += 3) { r1_acc = __fmaf_rn(u.r.wsc[c / SC_N][row], u.r.ch[c][row][q], r1_acc); }
                for (int c = 2; c < sb_nch; c += 3) { r2_acc = __fmaf_rn(u.r.wsc[c / SC_N][row], u.r.ch[c][row][q], r2_acc); }
            }
            if (ch_beg + sb_step < nch) {
                __syncthreads();
            }
        }

        // Exact left-to-right 4-quarter shuffle sum matching k_aif25v3_decode_t1<SPAN, true, 3, false>
        if (tid < 64) {
            const int row  = tid >> 2;
            const int q    = tid & 3;
            const int base = lane & ~3;
            auto sum4_lr = [&](float v) -> float {
                const float q0 = __shfl_sync(0xffffffffu, v, base + 0);
                const float q1 = __shfl_sync(0xffffffffu, v, base + 1);
                const float q2 = __shfl_sync(0xffffffffu, v, base + 2);
                const float q3 = __shfl_sync(0xffffffffu, v, base + 3);
                return ((q0 + q1) + q2) + q3;
            };
            float tot = 0.0f;
            tot += sum4_lr(r0_acc);
            tot += sum4_lr(r1_acc);
            tot += sum4_lr(r2_acc);
            if (q == 0) {
                const int out_row = slab * 16 + row;
                if (bcast_x) {
                    for (int mi = 0; mi < total_m; ++mi) {
                        Y[(int64_t) s_routes[mi] * y_s1 + out_row] = tot;
                    }
                } else {
                    Y[(int64_t) rt0 * y_s1 + out_row] = tot;
                }
            }
        }
        if (p + 1 < n_passes) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_exp; (void) n_ids; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) y_s1;
#endif
}

template <int SPAN>
__global__ void __launch_bounds__(256, 4)
k_nano_aif25_large_tn(
        const uint8_t * __restrict__ W_slab,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t x_s1, int64_t x_s2,
        int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 8;
    constexpr int FC    = 4; // 32 * 4 * 16 * 4 = 8,192 B <= 10,240 B union (0 extra SMEM!)
    constexpr int SC_N  = nano_aif_chunks_per_span<SPAN>();
    constexpr int SP_B  = nano_aif_span_bytes<SPAN>();

    const int ng       = M >> 4;
    const int slab     = (int) blockIdx.x;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (slab >= ng || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const bool ids_contig = (ids_stride == n_ids);

    const int32_t eid = nano_read_exp(ids, r0, n_ids, ids_stride, ids_contig);
    if (eid < 0 || eid >= n_exp) {
        if (tid < 16) {
            const int s0 = r0 % n_ids;
            const int t0 = r0 / n_ids;
            Y[(int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + (int64_t) slab * 16 + tid] = 0.0f;
        }
        return;
    }

    if (!nano_is_route_leader(ids, r0, eid, n_ids, ids_stride, ids_contig, lane)) {
        return;
    }

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 10,240 B
        struct {
            float ch[32][FC][16];       //  8,192 B
            float wsc[32 / SC_N][16];   //  1,024 B (SPAN=256) / 2,048 B (SPAN=128) -> total <= 10,240 B (0 extra SMEM!)
        } r;
    } u;
    __shared__ __align__(16) int8_t        s_xq[WARPS][SPAN]; // 2,048 B (SPAN=256) / 1,024 B (SPAN=128)
    __shared__               float2        s_ds[WARPS][2][FC]; //  512 B: frees 8 regs in run_span256 -> 0 spills!
    __shared__               float         s_sp0[(SPAN == 256) ? WARPS : 1][2][FC][16]; // 4,096 B (SPAN=256): frees o0/o1 regs across sp1!
    __shared__               int           s_routes[NANO_MMID2_MAX_ROUTES];
    __shared__               const float * s_xptrs[FC];
    __shared__               int64_t       s_yoff[FC];
    __shared__               int           s_total_m;

    if (warp == 0) {
        const int cnt = nano_collect_matching_routes(ids, r0, n_routes, eid, n_ids, ids_stride, ids_contig, lane, s_routes);
        if (lane == 0) {
            s_total_m = cnt;
        }
    }
    __syncthreads();

    const int total_m   = s_total_m;
    const int nch       = K >> 7;
    const int n_spans   = nch / SC_N;
    const int sb_step   = (nch <= 32) ? nch : 24;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const bool is_lane8   = (lane < 8);
    const uint64_t l2_pol = nano_l2_evict_first();

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w3_idx]));

    const int64_t slab_stride = (int64_t) n_spans * SP_B;
    const uint8_t * my_slab   = W_slab + (int64_t) eid * w_nb2 + (int64_t) slab * slab_stride;
    int8_t * s_xq_warp        = &s_xq[warp][0];

    auto issue_chunk = [&](uint32_t sm_off, int sp_i, int sub_i) {
        const uint8_t * pp = my_slab + (int64_t) sp_i * SP_B + NANO_AIF_SC_BYTES + (int64_t) sub_i * NANO_AIF_CH_BYTES;
        nano_cp_async_cg16_ef(sm_cp0 + sm_off, pp + lane * 16, l2_pol);
        if (is_lane8) {
            nano_cp_async_cg16_ef(sm_cp1 + sm_off, pp + 512 + lane * 16, l2_pol);
        }
        nano_cp_async_commit();
    };

    auto eval_imma_chunk = [&](uint32_t off, uint4 xb_lo, uint4 xb_hi, float2 ds0, float2 ds1,
                               float (&o)[4]) {
        const uint32_t a0 = nano_lds_u32(sm_wa + off),        b0 = nano_lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = nano_lds_u32(sm_wa + off + 8u),   d0 = nano_lds_u32(sm_wd + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

        const uint32_t a1 = nano_lds_u32(sm_wa + off + 320u), b1 = nano_lds_u32(sm_wa + off + 324u);
        const uint32_t c1 = nano_lds_u32(sm_wa + off + 328u), d1 = nano_lds_u32(sm_wd + off + 320u);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

        // Bounded range: 128 * 45 * 127 = 731,520 << 2^22 -> bit-exact IEEE-754 float-bias I2F.
        // Keep SPAN==128 on 0-init so k_nano_aif25_large_tn<128> stays at 0 B spills at the 64-reg cap.
        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        nano_aif_decode_window_2q(u0_0, fa[0], fa[2]);
        nano_aif_decode_window_2q(u0_1, fa[1], fa[3]);
        if constexpr (SPAN == 256) {
            nano_aif_mma_m16n8k32_s8_magic(c, fa, xb_lo.x, xb_lo.y);
        } else {
            nano_aif_mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);
        }

        nano_aif_decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
        nano_aif_decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
        nano_aif_mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        nano_aif_decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
        nano_aif_decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
        nano_aif_mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        nano_aif_decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
        nano_aif_decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
        nano_aif_mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        if constexpr (SPAN == 256) {
            o[0] = __fmaf_rn(ds0.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[0]), 12582912.0f) * ds0.x);
            o[1] = __fmaf_rn(ds1.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[1]), 12582912.0f) * ds1.x);
            o[2] = __fmaf_rn(ds0.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[2]), 12582912.0f) * ds0.x);
            o[3] = __fmaf_rn(ds1.y, NANO_AIF_NEG_BIAS, __fsub_rn(__int_as_float(c[3]), 12582912.0f) * ds1.x);
        } else {
            o[0] = __fmaf_rn(ds0.y, NANO_AIF_NEG_BIAS, (float) c[0] * ds0.x);
            o[1] = __fmaf_rn(ds1.y, NANO_AIF_NEG_BIAS, (float) c[1] * ds1.x);
            o[2] = __fmaf_rn(ds0.y, NANO_AIF_NEG_BIAS, (float) c[2] * ds0.x);
            o[3] = __fmaf_rn(ds1.y, NANO_AIF_NEG_BIAS, (float) c[3] * ds1.x);
        }
    };

    for (int done = 0; done < total_m; done += FC) {
        const int cnt = min(FC, total_m - done);

        if (tid < cnt) {
            const int rt     = s_routes[done + tid];
            const int rs     = rt % n_ids;
            const int rt_tok = rt / n_ids;
            s_yoff[tid]  = (int64_t) rs * y_s1 + (int64_t) rt_tok * y_s2;
            s_xptrs[tid] = X + (int64_t) (rs % ne11) * x_s1 + (int64_t) rt_tok * x_s2;
        }
        __syncthreads();

        // Persistent exact 3-chain accumulators held in threads 0 .. cnt*16 - 1 (n_loc = tid >> 4, row = tid & 15)
        float r0_acc = 0.0f, r1_acc = 0.0f, r2_acc = 0.0f;

        for (int ch_beg = 0; ch_beg < nch; ch_beg += sb_step) {
            const int sb_nch = min(sb_step, nch - ch_beg);
            const int sp_beg = ch_beg / SC_N;
            const int sp_end = sp_beg + (sb_nch / SC_N);

            float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            if constexpr (SPAN == 256) {
                const int sp0 = sp_beg + warp;
                const int sp1 = sp0 + WARPS;
                const bool has0 = (sp0 < sp_end);
                const bool has1 = (sp1 < sp_end);

                auto run_span256 = [&](int sp_i, bool prefetch_next, int sp_nxt,
                                       float (&out_c0)[4], float (&out_c1)[4]) {
                    uint4 xb0_lo = make_uint4(0u, 0u, 0u, 0u), xb0_hi = make_uint4(0u, 0u, 0u, 0u);
                    uint4 xb1_lo = make_uint4(0u, 0u, 0u, 0u), xb1_hi = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
                    for (int r = 0; r < cnt; ++r) {
                        float2 r_ds0, r_ds1;
                        nano_aif_inline_wht_q8<256>(s_xptrs[r] + (int64_t) sp_i * 256, s_xq_warp, r_ds0, r_ds1, lane);
                        if (lane == 0) {
                            s_ds[warp][0][r] = r_ds0;
                            s_ds[warp][1][r] = r_ds1;
                        }
                        if (g == r) {
                            xb0_lo = *reinterpret_cast<const uint4 *>(s_xq_warp +   0 + t * 32 +  0);
                            xb0_hi = *reinterpret_cast<const uint4 *>(s_xq_warp +   0 + t * 32 + 16);
                            xb1_lo = *reinterpret_cast<const uint4 *>(s_xq_warp + 128 + t * 32 +  0);
                            xb1_hi = *reinterpret_cast<const uint4 *>(s_xq_warp + 128 + t * 32 + 16);
                        }
                        __syncwarp();
                    }

                    nano_cp_async_wait<0>();
                    nano_warpsync_all();
                    issue_chunk(SB, sp_i, 1);

                    const float2 ds0_0 = (t * 2     < cnt) ? s_ds[warp][0][t * 2]     : make_float2(0.0f, 0.0f);
                    const float2 ds1_0 = (t * 2 + 1 < cnt) ? s_ds[warp][0][t * 2 + 1] : make_float2(0.0f, 0.0f);
                    eval_imma_chunk(0u, xb0_lo, xb0_hi, ds0_0, ds1_0, out_c0);

                    nano_cp_async_wait<0>();
                    nano_warpsync_all();
                    if (prefetch_next) {
                        issue_chunk(0u, sp_nxt, 0);
                    }

                    const float2 ds0_1 = (t * 2     < cnt) ? s_ds[warp][1][t * 2]     : make_float2(0.0f, 0.0f);
                    const float2 ds1_1 = (t * 2 + 1 < cnt) ? s_ds[warp][1][t * 2 + 1] : make_float2(0.0f, 0.0f);
                    eval_imma_chunk(SB, xb1_lo, xb1_hi, ds0_1, ds1_1, out_c1);
                };

                if (has0) {
                    issue_chunk(0u, sp0, 0);
                    run_span256(sp0, has1, sp1, o0, o1);
                    if (t < 2) {
                        const int n0 = t * 2 + 0;
                        const int n1 = t * 2 + 1;
                        s_sp0[warp][0][n0][g] = o0[0]; s_sp0[warp][0][n1][g] = o0[1];
                        s_sp0[warp][0][n0][g + 8] = o0[2]; s_sp0[warp][0][n1][g + 8] = o0[3];
                        s_sp0[warp][1][n0][g] = o1[0]; s_sp0[warp][1][n1][g] = o1[1];
                        s_sp0[warp][1][n0][g + 8] = o1[2]; s_sp0[warp][1][n1][g + 8] = o1[3];
                    }
                    if (has1) {
                        __syncwarp(); // lane 0 will reuse s_ds for the next span
                        run_span256(sp1, false, 0, o2, o3);
                    }
                }

                __syncthreads();
                if (t < 2) {
                    const int n0 = t * 2 + 0;
                    const int n1 = t * 2 + 1;
                    if (has0) {
                        const int lc0 = (sp0 - sp_beg) * 2;
                        u.r.ch[lc0 + 0][n0][g] = s_sp0[warp][0][n0][g];
                        u.r.ch[lc0 + 0][n1][g] = s_sp0[warp][0][n1][g];
                        u.r.ch[lc0 + 0][n0][g + 8] = s_sp0[warp][0][n0][g + 8];
                        u.r.ch[lc0 + 0][n1][g + 8] = s_sp0[warp][0][n1][g + 8];
                        u.r.ch[lc0 + 1][n0][g] = s_sp0[warp][1][n0][g];
                        u.r.ch[lc0 + 1][n1][g] = s_sp0[warp][1][n1][g];
                        u.r.ch[lc0 + 1][n0][g + 8] = s_sp0[warp][1][n0][g + 8];
                        u.r.ch[lc0 + 1][n1][g + 8] = s_sp0[warp][1][n1][g + 8];
                    }
                    if (has1) {
                        const int lc1 = (sp1 - sp_beg) * 2;
                        u.r.ch[lc1 + 0][n0][g] = o2[0]; u.r.ch[lc1 + 0][n1][g] = o2[1];
                        u.r.ch[lc1 + 0][n0][g + 8] = o2[2]; u.r.ch[lc1 + 0][n1][g + 8] = o2[3];
                        u.r.ch[lc1 + 1][n0][g] = o3[0]; u.r.ch[lc1 + 1][n1][g] = o3[1];
                        u.r.ch[lc1 + 1][n0][g + 8] = o3[2]; u.r.ch[lc1 + 1][n1][g + 8] = o3[3];
                    }
                }
            } else {
                // SPAN == 128: up to 4 chunks per warp
                const int sp0 = sp_beg + warp;
                if (sp0 < sp_end) {
                    issue_chunk(0u, sp0, 0);
                }
                auto run_sp128 = [&](int k_idx, float (&out_c)[4]) {
                    const int sp_i   = sp0 + k_idx * WARPS;
                    const int sp_nxt = sp_i + WARPS;
                    if (sp_i >= sp_end) {
                        return;
                    }
                    const uint32_t off = (uint32_t) (k_idx & 1) * SB;
                    const uint32_t nxt = (uint32_t) ((k_idx ^ 1) & 1) * SB;

                    uint4  xb_lo = make_uint4(0u, 0u, 0u, 0u), xb_hi = make_uint4(0u, 0u, 0u, 0u);
                    float2 ds0   = make_float2(0.0f, 0.0f),    ds1   = make_float2(0.0f, 0.0f);
                    for (int r = 0; r < cnt; ++r) {
                        float2 r_ds0, r_unused;
                        nano_aif_inline_wht_q8<128>(s_xptrs[r] + (int64_t) sp_i * 128, s_xq_warp, r_ds0, r_unused, lane);
                        if (g == r) {
                            xb_lo = *reinterpret_cast<const uint4 *>(s_xq_warp + t * 32 +  0);
                            xb_hi = *reinterpret_cast<const uint4 *>(s_xq_warp + t * 32 + 16);
                        }
                        if (t * 2 == r)     { ds0 = r_ds0; }
                        if (t * 2 + 1 == r) { ds1 = r_ds0; }
                        __syncwarp();
                    }

                    nano_cp_async_wait<0>();
                    nano_warpsync_all();
                    if (sp_nxt < sp_end) {
                        issue_chunk(nxt, sp_nxt, 0);
                    }

                    eval_imma_chunk(off, xb_lo, xb_hi, ds0, ds1, out_c);
                };

                run_sp128(0, o0);
                run_sp128(1, o1);
                run_sp128(2, o2);
                run_sp128(3, o3);

                __syncthreads();
                if (t < 2) {
                    const int n0 = t * 2 + 0;
                    const int n1 = t * 2 + 1;
                    if (sp0 + 0 * WARPS < sp_end) {
                        u.r.ch[warp +  0][n0][g] = o0[0]; u.r.ch[warp +  0][n1][g] = o0[1];
                        u.r.ch[warp +  0][n0][g + 8] = o0[2]; u.r.ch[warp +  0][n1][g + 8] = o0[3];
                    }
                    if (sp0 + 1 * WARPS < sp_end) {
                        u.r.ch[warp +  8][n0][g] = o1[0]; u.r.ch[warp +  8][n1][g] = o1[1];
                        u.r.ch[warp +  8][n0][g + 8] = o1[2]; u.r.ch[warp +  8][n1][g + 8] = o1[3];
                    }
                    if (sp0 + 2 * WARPS < sp_end) {
                        u.r.ch[warp + 16][n0][g] = o2[0]; u.r.ch[warp + 16][n1][g] = o2[1];
                        u.r.ch[warp + 16][n0][g + 8] = o2[2]; u.r.ch[warp + 16][n1][g + 8] = o2[3];
                    }
                    if (sp0 + 3 * WARPS < sp_end) {
                        u.r.ch[warp + 24][n0][g] = o3[0]; u.r.ch[warp + 24][n1][g] = o3[1];
                        u.r.ch[warp + 24][n0][g + 8] = o3[2]; u.r.ch[warp + 24][n1][g + 8] = o3[3];
                    }
                }
            }

            {
                const int n_sp = sb_nch / SC_N;
                for (int si = tid; si < n_sp * 16; si += WARPS * 32) {
                    const int sp_loc = si >> 4;
                    const int row    = si & 15;
                    const half * sp_sc = reinterpret_cast<const half *>(my_slab + (int64_t) (sp_beg + sp_loc) * SP_B);
                    u.r.wsc[sp_loc][row] = __half2float(__ldg(&sp_sc[row]));
                }
            }
            __syncthreads();

            if (tid < cnt * 16) {
                const int n_loc = tid >> 4;
                const int row   = tid & 15;
                for (int c = 0; c < sb_nch; c += 3) { r0_acc = __fmaf_rn(u.r.wsc[c / SC_N][row], u.r.ch[c][n_loc][row], r0_acc); }
                for (int c = 1; c < sb_nch; c += 3) { r1_acc = __fmaf_rn(u.r.wsc[c / SC_N][row], u.r.ch[c][n_loc][row], r1_acc); }
                for (int c = 2; c < sb_nch; c += 3) { r2_acc = __fmaf_rn(u.r.wsc[c / SC_N][row], u.r.ch[c][n_loc][row], r2_acc); }
            }
            if (ch_beg + sb_step < nch) {
                __syncthreads();
            }
        }

        if (tid < cnt * 16) {
            const int n_loc = tid >> 4;
            const int row   = tid & 15;
            const float tot = ((0.0f + r0_acc) + r1_acc) + r2_acc;
            Y[s_yoff[n_loc] + (int64_t) slab * 16 + row] = tot;
        }
        if (done + FC < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) x_s1; (void) x_s2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

template <int SPAN>
static void nano_mmid2_launch_aif25_large_inst(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int ng       = M >> 4;
    const int n_routes = n_ids * n_tok;

    const int64_t w_nb2  = (int64_t) src0->nb[2];
    const int64_t x_s1   = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2   = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1   = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2   = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    cudaStream_t stream  = ctx.stream();

    const dim3 grid((unsigned) ng, (unsigned) n_routes);
    if (multi_tok) {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_aif25_large_tn<SPAN>,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_aif25_large_tn<SPAN><<<grid, 256, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, K, n_exp, n_ids, n_tok, ne11, w_nb2, x_s1, x_s2, y_s1, y_s2, ids_stride);
    } else {
        static std::atomic<uint32_t> co{0};
        nano_mmid2_set_carveout_once(co, ctx.device, (const void *) k_nano_aif25_large_t1<SPAN>,
                                     (int) cudaSharedmemCarveoutMaxShared, stream);
        k_nano_aif25_large_t1<SPAN><<<grid, 256, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, M, K, n_exp, n_ids, ne11, w_nb2, x_s1, y_s1);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool nano_mmid2_launch_aif25_large(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool multi_tok) {
    const int span = ggml_aif25_v3_span(src0->type);
    if (span == 256) {
        nano_mmid2_launch_aif25_large_inst<256>(ctx, src0, src1, ids, dst, multi_tok);
        return true;
    }
    if (span == 128) {
        nano_mmid2_launch_aif25_large_inst<128>(ctx, src0, src1, ids, dst, multi_tok);
        return true;
    }
    return false;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_mmid2_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    const int force = ctx.nano_mmid2_force;
    if (force == 0 && ggml_cuda_mmid_mxfp4_down_try(ctx, dst)) {
        return true;
    }
    if (force < 0 || (force == 0 && !nano_mmid2_env_master())) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nano_mmid2_device_supported(cc)) {
        return false;
    }
    const nano_mmid2_desc d = nano_mmid2_make_desc(dst);
    const nano_mmid2_route route = nano_mmid2_classify(d, nano_mmid2_current_policy(cc, force), /*require_nonnull_data=*/true);
    if (route == NANO_MMID2_ROUTE_NONE) {
        return false;
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (!src1->data || !ids->data || !dst->data ||
            ((uintptr_t(src1->data) | uintptr_t(ids->data) | uintptr_t(dst->data)) & 3u) != 0) {
        return false;
    }

    bool launched = false;
    switch (route) {
        case NANO_MMID2_ROUTE_MXFP4_SMALL_T1:
            launched = nano_mmid2_launch_mxfp4_small(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_MXFP4_SMALL_TN:
            launched = nano_mmid2_launch_mxfp4_small(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_MXFP4_LARGE_T1:
            launched = nano_mmid2_launch_mxfp4_large(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_MXFP4_LARGE_TN:
            launched = nano_mmid2_launch_mxfp4_large(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_AIF25_SMALL_T1:
            launched = nano_mmid2_launch_aif25_small(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_AIF25_SMALL_TN:
            launched = nano_mmid2_launch_aif25_small(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_AIF25_LARGE_T1:
            launched = nano_mmid2_launch_aif25_large(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_AIF25_LARGE_TN:
            launched = nano_mmid2_launch_aif25_large(ctx, src0, src1, ids, dst, true);
            break;
        default:
            return false;
    }
    if (launched) {
        const int idx = (int) route - 1;
        static_assert(sizeof(ctx.nano_mmid2_fires) == NANO_MMID2_NUM_FIRES * sizeof(uint64_t));
        ++ctx.nano_mmid2_fires[idx];
        nano_mmid2_log_once(ctx.device, src0, (int) ids->ne[0], (int) ids->ne[1]);
    }
    return launched;
#endif
}

bool ggml_cuda_nano_mmid2_would_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    const int force = ctx.nano_mmid2_force;
    if (force == 0 && ggml_cuda_mmid_mxfp4_down_would_claim(ctx, dst)) {
        return true;
    }
    if (force < 0 || (force == 0 && !nano_mmid2_env_master())) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nano_mmid2_device_supported(cc)) {
        return false;
    }
    const nano_mmid2_desc d = nano_mmid2_make_desc(dst);
    return nano_mmid2_classify(d, nano_mmid2_current_policy(cc, force), /*require_nonnull_data=*/true) != NANO_MMID2_ROUTE_NONE;
#endif
}

void ggml_cuda_nano_mmid2_warn_device_cache_bypass(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
#else
    if (ctx.device < 0 || ctx.device >= 32 || dst == nullptr) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) ctx.device;
    if ((g_nano_mmid2_bypass_warn_mask.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
    const int force = ctx.nano_mmid2_force;
    if (force < 0 || (force == 0 && !nano_mmid2_env_master())) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nano_mmid2_device_supported(cc)) {
        return;
    }
    // Check whether the op's type/shape would have matched nano-mmid2 had the weights been device-resident.
    const nano_mmid2_desc d = nano_mmid2_desc_from_tensor(dst, /*w_is_host=*/false);
    const nano_mmid2_route route = nano_mmid2_classify(d, nano_mmid2_current_policy(cc, force), /*require_nonnull_data=*/false);
    if (route == NANO_MMID2_ROUTE_NONE) {
        return;
    }
    if ((g_nano_mmid2_bypass_warn_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * ids  = dst->src[2];
        fprintf(stderr,
                "[NANO-MMID2] WARN: bypassed by GGML_MOE_CACHE_DEVICE=1 on device %d "
                "(type=%s M=%lld K=%lld n_exp=%lld n_ids=%lld n_tok=%lld; "
                "set GGML_MOE_CACHE_DEVICE=0 to use nano-mmid2 or LLAMA_NANO_MMID2=0 to silence)\n",
                ctx.device, ggml_type_name(src0->type),
                (long long) src0->ne[1], (long long) src0->ne[0], (long long) src0->ne[2],
                (long long) ids->ne[0], (long long) ids->ne[1]);
    }
#endif
}

extern "C" {

bool ggml_cuda_nano_mmid2_capable(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    const auto * ctx = static_cast<const ggml_backend_cuda_context *>(backend->context);
    return nano_mmid2_device_supported(ggml_cuda_info().devices[ctx->device].cc);
}

uint64_t ggml_cuda_nano_mmid2_fire_count(ggml_backend_t backend, int which) {
    GGML_ASSERT(backend && ggml_backend_is_cuda(backend));
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (which == -1) {
        uint64_t sum = 0;
        for (int i = 0; i < NANO_MMID2_NUM_FIRES; ++i) {
            sum += ctx->nano_mmid2_fires[i];
        }
        return sum;
    }
    if (which < 0 || which >= NANO_MMID2_NUM_FIRES) {
        return 0;
    }
    return ctx->nano_mmid2_fires[which];
}

void ggml_cuda_nano_mmid2_reset_fire_count(ggml_backend_t backend) {
    GGML_ASSERT(backend && ggml_backend_is_cuda(backend));
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    for (int i = 0; i < NANO_MMID2_NUM_FIRES; ++i) {
        ctx->nano_mmid2_fires[i] = 0;
    }
}

void ggml_cuda_nano_mmid2_set_force(ggml_backend_t backend, int mode) {
    GGML_ASSERT(backend && ggml_backend_is_cuda(backend));
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ctx->nano_mmid2_force = mode;
}

} // extern "C"
