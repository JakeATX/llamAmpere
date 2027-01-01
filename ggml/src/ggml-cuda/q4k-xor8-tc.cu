#include "q4k-xor8-tc.cuh"
#ifndef Q4K_XOR8_STANDALONE
#include "ctx-slots.cuh"
#include "ggml-backend-impl.h"
#include "ggml-defaults.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static constexpr int    Q4K_X8_GROUP         = 256;
static constexpr int    Q4K_X8_TILE_ROWS     = 16;
static constexpr int    Q4K_X8_BLK_BYTES     = 144; // sizeof(block_q4_K)
static constexpr int    Q4K_X8_MAX_SMEM      = 101376; // sm_86/sm_89 max opt-in dynamic SMEM
static constexpr int    Q4K_X8_MAX_KSPLIT    = 16;
static constexpr int    Q4K_X8_MAX_TAIL      = 512; // max rem * k_q workspace slots
static constexpr int    Q4K_X8_N_SLOTS       = 8;   // per-device concurrent context/stream slots
static constexpr size_t Q4K_X8_MIN_FREE_VRAM = (size_t) 512u << 20; // keep 512 MiB headroom

static_assert(sizeof(block_q4_K) == Q4K_X8_BLK_BYTES, "unexpected block_q4_K size");

// ============================================================================
// Runtime configuration helpers
// ============================================================================

#ifndef Q4K_XOR8_STANDALONE
static int env_parse_int(const char * name, int defval) {
    const char * e = std::getenv(name);
    return (e && e[0] != '\0') ? std::atoi(e) : defval;
}

static bool env_parse_bool_default_off(const char * name) {
    const char * e = std::getenv(name);
    if (e && e[0] != '\0') {
        return std::atoi(e) != 0;
    }
    return false;
}

static int parse_act_grp_env(const char * name, int defval) {
    const int v = env_parse_int(name, defval);
    if (v == 0 || v == 32 || v == 64) {
        return v;
    }
    return defval;
}

static bool q4k_xor8_draft_enabled() {
    static const bool on = env_parse_bool_default_off("GGML_CUDA_Q4K_XOR8_TC");
    return on;
}

static bool q4k_xor8_target_enabled() {
    static const bool on = env_parse_bool_default_off("GGML_CUDA_Q4K_XOR8_TARGET");
    return on;
}

static int q4k_xor8_draft_grp() {
    static const int g = parse_act_grp_env("GGML_CUDA_Q4K_XOR8_TC_GRP", 0);
    return g;
}

static int q4k_xor8_target_grp() {
    static const int g = parse_act_grp_env("GGML_CUDA_Q4K_XOR8_TARGET_GRP", 32);
    return g;
}

static int q4k_xor8_max_m() {
    static const int m = std::max(2, std::min(128, env_parse_int("GGML_CUDA_Q4K_XOR8_MAX_M", 64)));
    return m;
}
#endif // !Q4K_XOR8_STANDALONE

static inline int align_up_8(int m) {
    return ((m + 7) / 8) * 8;
}

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static inline int x8_get_device() {
#ifndef Q4K_XOR8_STANDALONE
    return ggml_cuda_get_device();
#else
    int dev = 0;
    (void) cudaGetDevice(&dev);
    return dev;
#endif
}

static inline bool x8_set_device(int device) {
#ifndef Q4K_XOR8_STANDALONE
    ggml_cuda_set_device(device);
    return true;
#else
    return (cudaSetDevice(device) == cudaSuccess);
#endif
}

// ============================================================================
// Device PTX helpers (sm_80..sm_89 bodies gated behind __CUDA_ARCH__ >= 800)
// ============================================================================

static __device__ __forceinline__ uint32_t x8_smem_addr(const void * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
    return 0u;
#endif
}

static __device__ __forceinline__ uint4 x8_ldg_stream_u4(const uint4 * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ uint4 x8_ldcg_u4(const uint4 * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void x8_cp16_pred(uint32_t saddr, const void * gptr, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gptr), "r"(src_bytes) : "memory");
#else
    GGML_UNUSED(saddr); GGML_UNUSED(gptr); GGML_UNUSED(valid);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint4 x8_lds4(uint32_t saddr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(saddr));
    return v;
#else
    GGML_UNUSED(saddr);
    NO_DEVICE_CODE;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void x8_bar_init(uint32_t addr, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
#else
    GGML_UNUSED(addr); GGML_UNUSED(count);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void x8_bar_inval(uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(addr) : "memory");
#else
    GGML_UNUSED(addr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void x8_bar_sent(uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(addr) : "memory");
#else
    GGML_UNUSED(addr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void x8_bar_wait(uint32_t addr, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
    } while (!ok);
#else
    GGML_UNUSED(addr); GGML_UNUSED(parity);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void x8_bar_arrive_lane0(uint32_t addr, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("{ .reg .pred p; .reg .b64 tok; setp.eq.u32 p, %1, 0; @p mbarrier.arrive.shared.b64 tok, [%0]; }\n"
        :: "r"(addr), "r"(lane) : "memory");
#else
    GGML_UNUSED(addr); GGML_UNUSED(lane);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ unsigned x8_atomic_inc_acq_rel_gpu(unsigned * addr, unsigned limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;\n"
        : "=r"(old) : "l"(addr), "r"(limit) : "memory");
    return old;
#else
    GGML_UNUSED(addr); GGML_UNUSED(limit);
    NO_DEVICE_CODE;
    return 0u;
#endif
}

static __device__ __forceinline__ void x8_extract_sc_mn(const uint4 & h, int k32,
                                                        uint32_t & sc, uint32_t & mn) {
    if (k32 < 4) {
        sc = (h.y >> (k32 * 8)) & 63u;
        mn = (h.z >> (k32 * 8)) & 63u;
    } else {
        const int j = k32 - 4;
        const uint32_t b0 = (h.y >> (j * 8)) & 0xFFu;
        const uint32_t b1 = (h.z >> (j * 8)) & 0xFFu;
        const uint32_t b2 = (h.w >> (j * 8)) & 0xFFu;
        sc = (b2 & 0x0Fu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4)    | ((b1 >> 6) << 4);
    }
}

static __device__ __forceinline__ void x8_header_dm(const uint4 & h, float & d, float & dmin) {
    const half2 v = *reinterpret_cast<const half2 *>(&h.x);
    d    = __low2float(v);
    dmin = __high2float(v);
}

static __device__ __forceinline__ void x8_mma_zero(int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    GGML_UNUSED(a0); GGML_UNUSED(a1); GGML_UNUSED(a2); GGML_UNUSED(a3);
    GGML_UNUSED(b0); GGML_UNUSED(b1);
    d0 = d1 = d2 = d3 = 0;
    NO_DEVICE_CODE;
#endif
}

// High-nibble XOR-8 gives signed int8 16 * (q_hi - 8), so d2/d3 are exact multiples of 16.
static __device__ __forceinline__ void x8_k32_sq(
        int32_t d0, int32_t d1, int32_t d2, int32_t d3,
        int32_t xs0, int32_t xs1, uint32_t sc_lo, uint32_t sc_hi,
        int32_t & sq_lo0, int32_t & sq_lo1, int32_t & sq_hi0, int32_t & sq_hi1) {
    sq_lo0 += (int32_t) sc_lo * d0;
    sq_lo1 += (int32_t) sc_lo * d1;
    sq_hi0 += (int32_t) sc_hi * ((d2 >> 4) + (xs0 << 3));
    sq_hi1 += (int32_t) sc_hi * ((d3 >> 4) + (xs1 << 3));
}

static __device__ __forceinline__ int32_t x8_xs32_from_u4(uint4 v, int k32) {
    const int widx = k32 >> 1;
    const uint32_t w = (widx == 0) ? v.x : (widx == 1) ? v.y : (widx == 2) ? v.z : v.w;
    return (int32_t)(int16_t)((w >> ((k32 & 1) * 16)) & 0xFFFFu);
}

static __device__ __forceinline__ float x8_float_from_u4(uint4 v, int idx) {
    const uint32_t w = (idx == 0) ? v.x : (idx == 1) ? v.y : (idx == 2) ? v.z : v.w;
    return __uint_as_float(w);
}

static __device__ __forceinline__ float x8_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ int32_t x8_warp_sum(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint32_t x8_pack_4_nibbles(uint32_t lo_n, uint32_t hi_n) {
    return (lo_n & 0x0F0F0F0Fu) | (((hi_n & 0x0F0F0F0Fu) ^ 0x08080808u) << 4);
}

template <int MR, int NT, bool ACTIVE>
struct x8_sq_regs;

template <int MR, int NT>
struct x8_sq_regs<MR, NT, true> {
    int32_t lo[MR][NT][2];
    int32_t hi[MR][NT][2];
    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int rr = 0; rr < MR; ++rr)
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                lo[rr][n][0] = lo[rr][n][1] = hi[rr][n][0] = hi[rr][n][1] = 0;
    }
};

template <int MR, int NT>
struct x8_sq_regs<MR, NT, false> {
    __device__ __forceinline__ void zero() {}
};

// ============================================================================
// Repack / unpack kernels (exact 144 B/block)
// ============================================================================

__global__ void __launch_bounds__(128) k_q4k_to_xor8(
        const block_q4_K * __restrict__ src,
        uint4 * __restrict__ W,
        uint4 * __restrict__ H,
        int n_tiles,
        int n_groups) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_g = blockIdx.x * 4 + warp;
    const int total_tg = n_tiles * n_groups;
    if (tile_g >= total_tg) {
        return;
    }
    const int tile = tile_g / n_groups;
    const int g    = tile_g - tile * n_groups;

    const int r = lane >> 2;
    const int c = lane & 3;

    const block_q4_K * blk_lo = src + ((size_t)(tile * Q4K_X8_TILE_ROWS + r) * n_groups + g);
    const block_q4_K * blk_hi = src + ((size_t)(tile * Q4K_X8_TILE_ROWS + r + 8) * n_groups + g);

    if (c == 0) {
        const size_t h_base = ((size_t) tile * n_groups + g) * 16 + r * 2;
        H[h_base + 0] = *reinterpret_cast<const uint4 *>(blk_lo);
        H[h_base + 1] = *reinterpret_cast<const uint4 *>(blk_hi);
    }

    const size_t w_base = ((size_t) tile * n_groups + g) * 128;
    const int k_off0 = c * 4;
    const int k_off1 = k_off0 + 16;

    #pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        const uint32_t u_lo0 = *reinterpret_cast<const uint32_t *>(blk_lo->qs + k4 * 32 + k_off0);
        const uint32_t u_hi0 = *reinterpret_cast<const uint32_t *>(blk_hi->qs + k4 * 32 + k_off0);
        const uint32_t u_lo1 = *reinterpret_cast<const uint32_t *>(blk_lo->qs + k4 * 32 + k_off1);
        const uint32_t u_hi1 = *reinterpret_cast<const uint32_t *>(blk_hi->qs + k4 * 32 + k_off1);

        uint4 packed;
        packed.x = x8_pack_4_nibbles(u_lo0, u_hi0);
        packed.y = x8_pack_4_nibbles(u_lo1, u_hi1);
        packed.z = x8_pack_4_nibbles(u_lo0 >> 4, u_hi0 >> 4);
        packed.w = x8_pack_4_nibbles(u_lo1 >> 4, u_hi1 >> 4);
        W[w_base + k4 * 32 + lane] = packed;
    }
}

__global__ void __launch_bounds__(128) k_xor8_to_q4k(
        const uint4 * __restrict__ W,
        const uint4 * __restrict__ H,
        block_q4_K * __restrict__ dst,
        int n_tiles,
        int n_groups) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_g = blockIdx.x * 4 + warp;
    const int total_tg = n_tiles * n_groups;
    if (tile_g >= total_tg) {
        return;
    }
    const int tile = tile_g / n_groups;
    const int g    = tile_g - tile * n_groups;

    const int r = lane >> 2;
    const int c = lane & 3;

    block_q4_K * blk_lo = dst + ((size_t)(tile * Q4K_X8_TILE_ROWS + r) * n_groups + g);
    block_q4_K * blk_hi = dst + ((size_t)(tile * Q4K_X8_TILE_ROWS + r + 8) * n_groups + g);

    if (c == 0) {
        const size_t h_base = ((size_t) tile * n_groups + g) * 16 + r * 2;
        *reinterpret_cast<uint4 *>(blk_lo) = H[h_base + 0];
        *reinterpret_cast<uint4 *>(blk_hi) = H[h_base + 1];
    }

    const size_t w_base = ((size_t) tile * n_groups + g) * 128;
    const int k_off0 = c * 4;
    const int k_off1 = k_off0 + 16;

    #pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        const uint4 p = W[w_base + k4 * 32 + lane];
        const uint32_t lo0 = (p.x & 0x0F0F0F0Fu) | ((p.z & 0x0F0F0F0Fu) << 4);
        const uint32_t lo1 = (p.y & 0x0F0F0F0Fu) | ((p.w & 0x0F0F0F0Fu) << 4);
        const uint32_t hi0 = (((p.x >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u) |
                             ((((p.z >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u) << 4);
        const uint32_t hi1 = (((p.y >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u) |
                             ((((p.w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u) << 4);

        *reinterpret_cast<uint32_t *>(blk_lo->qs + k4 * 32 + k_off0) = lo0;
        *reinterpret_cast<uint32_t *>(blk_lo->qs + k4 * 32 + k_off1) = lo1;
        *reinterpret_cast<uint32_t *>(blk_hi->qs + k4 * 32 + k_off0) = hi0;
        *reinterpret_cast<uint32_t *>(blk_hi->qs + k4 * 32 + k_off1) = hi1;
    }
}

// ============================================================================
// Activation quantization kernels
// ============================================================================

struct x8_act_ptrs {
    uint4 *   xq4;
    int16_t * xs32;
    float *   sx;
    float *   inv_sx;
};

static inline size_t x8_xq4_bytes(int cols, int m_pad) {
    const int n_groups = cols / Q4K_X8_GROUP;
    const int total_nt = m_pad / 8;
    return align_up_256((size_t) n_groups * total_nt * 128u * sizeof(uint4));
}

static inline size_t x8_xs32_bytes(int cols, int m_pad) {
    const int n_groups = cols / Q4K_X8_GROUP;
    return align_up_256((size_t) n_groups * m_pad * 8u * sizeof(int16_t));
}

static inline size_t x8_sx_bytes(int cols, int m_pad, int act_grp) {
    const int n_groups = cols / Q4K_X8_GROUP;
    if (act_grp == 0) {
        return align_up_256((size_t) m_pad * sizeof(float));
    } else if (act_grp == 64) {
        return align_up_256((size_t) n_groups * m_pad * 4u * sizeof(float));
    }
    return align_up_256((size_t) n_groups * m_pad * 8u * sizeof(float));
}

static inline x8_act_ptrs x8_split_act_scratch(void * base, int cols, int m_pad, int act_grp) {
    char * p = reinterpret_cast<char *>(base);
    x8_act_ptrs out;
    out.xq4 = reinterpret_cast<uint4 *>(p);
    p += x8_xq4_bytes(cols, m_pad);
    out.xs32 = reinterpret_cast<int16_t *>(p);
    p += x8_xs32_bytes(cols, m_pad);
    out.sx = reinterpret_cast<float *>(p);
    p += x8_sx_bytes(cols, m_pad, act_grp);
    out.inv_sx = (act_grp == 0) ? reinterpret_cast<float *>(p) : nullptr;
    return out;
}

static __device__ __forceinline__ int32_t x8_quant_s8(float v, float inv) {
    if (!isfinite(v) || inv == 0.0f) {
        return 0;
    }
    int32_t q = __float2int_rn(v * inv);
    if (q < -127) q = -127;
    if (q >  127) q =  127;
    return q;
}

static __device__ __forceinline__ void x8_pack_b_frag(int32_t q, int lane, uint32_t & b0, uint32_t & b1) {
    const uint32_t c0 = (uint32_t)(uint8_t) q;
    const uint32_t c1 = __shfl_down_sync(0xffffffffu, c0, 1);
    const uint32_t c2 = __shfl_down_sync(0xffffffffu, c0, 2);
    const uint32_t c3 = __shfl_down_sync(0xffffffffu, c0, 3);
    const uint32_t p4 = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    const int src_lo = (lane & 3) * 4;
    b0 = __shfl_sync(0xffffffffu, p4, src_lo);
    b1 = __shfl_sync(0xffffffffu, p4, src_lo + 16);
}

__global__ void __launch_bounds__(256) k_q4k_x8_tok_amax(
        const float * __restrict__ X,
        float * __restrict__ sx,
        float * __restrict__ inv_sx,
        int cols,
        int M,
        int m_pad,
        int x_ld) {
    const int tok = blockIdx.x;
    if (tok >= m_pad) {
        return;
    }
    if (tok >= M) {
        if (threadIdx.x == 0) {
            sx[tok] = 0.0f;
            inv_sx[tok] = 0.0f;
        }
        return;
    }
    const float * row = X + (size_t) tok * x_ld;
    float amax = 0.0f;
    for (int k = threadIdx.x; k < cols; k += 256) {
        const float v = row[k];
        if (isfinite(v)) {
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = x8_warp_max(amax);
    __shared__ float s_max[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_max[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < 8) ? s_max[lane] : 0.0f;
        wmax = x8_warp_max(wmax);
        if (lane == 0) {
            const float s   = (wmax > 0.0f) ? (wmax / 127.0f) : 0.0f;
            const float inv = (wmax > 0.0f) ? (127.0f / wmax) : 0.0f;
            sx[tok]     = s;
            inv_sx[tok] = inv;
        }
    }
}

template <int ACT_GRP>
__global__ void __launch_bounds__(256) k_q4k_x8_pack(
        const float * __restrict__ X,
        const float * __restrict__ inv_sx_tok,
        uint4 * __restrict__ xq4,
        int16_t * __restrict__ xs32,
        float * __restrict__ sx_grp,
        int cols,
        int M,
        int m_pad,
        int x_ld) {
    const int g        = blockIdx.x;
    const int nt       = blockIdx.y;
    const int total_nt = m_pad / 8;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int tok      = nt * 8 + warp;

    uint4 * xq_base = xq4 + ((size_t) g * total_nt + nt) * 128;
    int16_t * xs_base = xs32 + ((size_t) g * m_pad + tok) * 8;

    if (tok >= M) {
        if (lane < 4) {
            const int dst_lane = warp * 4 + lane;
            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                xq_base[k4 * 32 + dst_lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane == 0) {
            *reinterpret_cast<uint4 *>(xs_base) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (ACT_GRP == 64) {
                *reinterpret_cast<float4 *>(sx_grp + ((size_t) g * m_pad + tok) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            } else if constexpr (ACT_GRP == 32) {
                float * sp = sx_grp + ((size_t) g * m_pad + tok) * 8;
                *reinterpret_cast<float4 *>(sp + 0) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4 *>(sp + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        return;
    }

    const float * x_g = X + (size_t) tok * x_ld + (size_t) g * Q4K_X8_GROUP;
    const float inv_tok = (ACT_GRP == 0) ? inv_sx_tok[tok] : 0.0f;
    int16_t xs_vals[8];
    float sx4[4];
    float sx8[8];

    #pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        const float v_e = x_g[(k4 * 2 + 0) * 32 + lane];
        const float v_o = x_g[(k4 * 2 + 1) * 32 + lane];

        float inv_e = inv_tok;
        float inv_o = inv_tok;
        if constexpr (ACT_GRP == 64) {
            float amax = fmaxf(isfinite(v_e) ? fabsf(v_e) : 0.0f,
                               isfinite(v_o) ? fabsf(v_o) : 0.0f);
            amax = x8_warp_max(amax);
            const float s   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            inv_e = inv_o = inv;
            sx4[k4] = s;
        } else if constexpr (ACT_GRP == 32) {
            float amax_e = x8_warp_max(isfinite(v_e) ? fabsf(v_e) : 0.0f);
            float amax_o = x8_warp_max(isfinite(v_o) ? fabsf(v_o) : 0.0f);
            sx8[k4 * 2 + 0] = (amax_e > 0.0f) ? (amax_e / 127.0f) : 0.0f;
            sx8[k4 * 2 + 1] = (amax_o > 0.0f) ? (amax_o / 127.0f) : 0.0f;
            inv_e = (amax_e > 0.0f) ? (127.0f / amax_e) : 0.0f;
            inv_o = (amax_o > 0.0f) ? (127.0f / amax_o) : 0.0f;
        }

        const int32_t q_e = x8_quant_s8(v_e, inv_e);
        const int32_t q_o = x8_quant_s8(v_o, inv_o);
        const int32_t s_e = x8_warp_sum(q_e);
        const int32_t s_o = x8_warp_sum(q_o);
        xs_vals[k4 * 2 + 0] = (int16_t) s_e;
        xs_vals[k4 * 2 + 1] = (int16_t) s_o;

        uint32_t b_e0, b_e1, b_o0, b_o1;
        x8_pack_b_frag(q_e, lane, b_e0, b_e1);
        x8_pack_b_frag(q_o, lane, b_o0, b_o1);
        if (lane < 4) {
            xq_base[k4 * 32 + warp * 4 + lane] = make_uint4(b_e0, b_e1, b_o0, b_o1);
        }
    }

    if (lane == 0) {
        uint4 xsu;
        xsu.x = (uint32_t)(uint16_t) xs_vals[0] | ((uint32_t)(uint16_t) xs_vals[1] << 16);
        xsu.y = (uint32_t)(uint16_t) xs_vals[2] | ((uint32_t)(uint16_t) xs_vals[3] << 16);
        xsu.z = (uint32_t)(uint16_t) xs_vals[4] | ((uint32_t)(uint16_t) xs_vals[5] << 16);
        xsu.w = (uint32_t)(uint16_t) xs_vals[6] | ((uint32_t)(uint16_t) xs_vals[7] << 16);
        *reinterpret_cast<uint4 *>(xs_base) = xsu;

        if constexpr (ACT_GRP == 64) {
            *reinterpret_cast<float4 *>(sx_grp + ((size_t) g * m_pad + tok) * 4) =
                make_float4(sx4[0], sx4[1], sx4[2], sx4[3]);
        } else if constexpr (ACT_GRP == 32) {
            float * sp = sx_grp + ((size_t) g * m_pad + tok) * 8;
            *reinterpret_cast<float4 *>(sp + 0) = make_float4(sx8[0], sx8[1], sx8[2], sx8[3]);
            *reinterpret_cast<float4 *>(sp + 4) = make_float4(sx8[4], sx8[5], sx8[6], sx8[7]);
        }
    }
    (void) cols;
}

// ============================================================================
// Tier 1: Warp-split Tensor Core kernel (M = 2..32, narrow/medium rows)
// ============================================================================

template <int NWARPS, int TN, int ACT_GRP>
__global__ void __launch_bounds__(NWARPS * 32)
k_q4k_xor8_tc_warpsplit(
        const uint4 * __restrict__ W,
        const uint4 * __restrict__ H,
        const uint4 * __restrict__ xq4,
        const int16_t * __restrict__ xs32,
        const float * __restrict__ sx,
        float * __restrict__ Y,
        int M,
        int rows,
        int n_groups,
        int m_pad,
        int y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float s_part[NWARPS][TN][32][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= (rows >> 4)) {
        return;
    }
    const int total_nt = m_pad >> 3;
    const int g0 = (warp * n_groups) / NWARPS;
    const int g1 = ((warp + 1) * n_groups) / NWARPS;

    float acc[TN][4] = {};
    const size_t tile_w_base = (size_t) tile * n_groups * 128 + lane;
    const size_t tile_h_base = (size_t) tile * n_groups * 16 + r * 2;

    if (g0 < g1) {
        uint4 next0 = x8_ldg_stream_u4(&W[tile_w_base + (size_t) g0 * 128 + 0]);
        uint4 next1 = x8_ldg_stream_u4(&W[tile_w_base + (size_t) g0 * 128 + 32]);
        uint4 next2 = x8_ldg_stream_u4(&W[tile_w_base + (size_t) g0 * 128 + 64]);
        uint4 next3 = x8_ldg_stream_u4(&W[tile_w_base + (size_t) g0 * 128 + 96]);

        for (int g = g0; g < g1; ++g) {
            const uint4 q[4] = { next0, next1, next2, next3 };
            if (g + 1 < g1) {
                const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
                next0 = x8_ldg_stream_u4(&W[nw + 0]);
                next1 = x8_ldg_stream_u4(&W[nw + 32]);
                next2 = x8_ldg_stream_u4(&W[nw + 64]);
                next3 = x8_ldg_stream_u4(&W[nw + 96]);
            }

            const uint4 h_lo = H[tile_h_base + (size_t) g * 16 + 0];
            const uint4 h_hi = H[tile_h_base + (size_t) g * 16 + 1];
            float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
            x8_header_dm(h_lo, d_lo_f, dmin_lo_f);
            x8_header_dm(h_hi, d_hi_f, dmin_hi_f);

            x8_sq_regs<1, TN, (ACT_GRP == 0)> sq;
            sq.zero();
            const size_t xq_g_base = (size_t) g * total_nt * 128 + lane;

            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                uint4 bv[TN];
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    bv[tt] = xq4[xq_g_base + (size_t) tt * 128 + k4 * 32];
                }

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k32 = 2 * k4 + sub;
                    const uint32_t w0 = sub ? q[k4].z : q[k4].x;
                    const uint32_t w1 = sub ? q[k4].w : q[k4].y;
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    x8_extract_sc_mn(h_lo, k32, sc_lo, mn_lo);
                    x8_extract_sc_mn(h_hi, k32, sc_hi, mn_hi);

                    #pragma unroll
                    for (int tt = 0; tt < TN; ++tt) {
                        int32_t d[4];
                        x8_mma_zero(d[0], d[1], d[2], d[3],
                                    w0 & 0x0F0F0F0Fu, w0 & 0xF0F0F0F0u,
                                    w1 & 0x0F0F0F0Fu, w1 & 0xF0F0F0F0u,
                                    sub ? bv[tt].z : bv[tt].x,
                                    sub ? bv[tt].w : bv[tt].y);
                        const int tok0 = tt * 8 + 2 * c;
                        const int32_t xs0 = (int32_t) xs32[((size_t) g * m_pad + tok0 + 0) * 8 + k32];
                        const int32_t xs1 = (int32_t) xs32[((size_t) g * m_pad + tok0 + 1) * 8 + k32];

                        if constexpr (ACT_GRP == 0) {
                            x8_k32_sq(d[0], d[1], d[2], d[3], xs0, xs1, sc_lo, sc_hi,
                                      sq.lo[0][tt][0], sq.lo[0][tt][1], sq.hi[0][tt][0], sq.hi[0][tt][1]);
                        } else {
                            const int32_t ql0 = (int32_t) sc_lo * d[0];
                            const int32_t ql1 = (int32_t) sc_lo * d[1];
                            const int32_t qh0 = (int32_t) sc_hi * ((d[2] >> 4) + (xs0 << 3));
                            const int32_t qh1 = (int32_t) sc_hi * ((d[3] >> 4) + (xs1 << 3));
                            const int32_t ml0 = (int32_t) mn_lo * xs0;
                            const int32_t ml1 = (int32_t) mn_lo * xs1;
                            const int32_t mh0 = (int32_t) mn_hi * xs0;
                            const int32_t mh1 = (int32_t) mn_hi * xs1;
                            const float s0 = (ACT_GRP == 64)
                                ? sx[((size_t) g * m_pad + tok0 + 0) * 4 + k4]
                                : sx[((size_t) g * m_pad + tok0 + 0) * 8 + k32];
                            const float s1 = (ACT_GRP == 64)
                                ? sx[((size_t) g * m_pad + tok0 + 1) * 4 + k4]
                                : sx[((size_t) g * m_pad + tok0 + 1) * 8 + k32];
                            acc[tt][0] = fmaf(s0, fmaf(d_lo_f, (float) ql0, -dmin_lo_f * (float) ml0), acc[tt][0]);
                            acc[tt][1] = fmaf(s1, fmaf(d_lo_f, (float) ql1, -dmin_lo_f * (float) ml1), acc[tt][1]);
                            acc[tt][2] = fmaf(s0, fmaf(d_hi_f, (float) qh0, -dmin_hi_f * (float) mh0), acc[tt][2]);
                            acc[tt][3] = fmaf(s1, fmaf(d_hi_f, (float) qh1, -dmin_hi_f * (float) mh1), acc[tt][3]);
                        }
                    }
                }
            }

            if constexpr (ACT_GRP == 0) {
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const int tok0 = tt * 8 + 2 * c;
                    int32_t sm_lo0 = 0, sm_lo1 = 0, sm_hi0 = 0, sm_hi1 = 0;
                    #pragma unroll
                    for (int k32 = 0; k32 < 8; ++k32) {
                        uint32_t s_d, m_lo, m_hi;
                        x8_extract_sc_mn(h_lo, k32, s_d, m_lo);
                        x8_extract_sc_mn(h_hi, k32, s_d, m_hi);
                        (void) s_d;
                        const int32_t xs0 = (int32_t) xs32[((size_t) g * m_pad + tok0 + 0) * 8 + k32];
                        const int32_t xs1 = (int32_t) xs32[((size_t) g * m_pad + tok0 + 1) * 8 + k32];
                        sm_lo0 += (int32_t) m_lo * xs0;
                        sm_lo1 += (int32_t) m_lo * xs1;
                        sm_hi0 += (int32_t) m_hi * xs0;
                        sm_hi1 += (int32_t) m_hi * xs1;
                    }
                    acc[tt][0] += fmaf(d_lo_f, (float) sq.lo[0][tt][0], -dmin_lo_f * (float) sm_lo0);
                    acc[tt][1] += fmaf(d_lo_f, (float) sq.lo[0][tt][1], -dmin_lo_f * (float) sm_lo1);
                    acc[tt][2] += fmaf(d_hi_f, (float) sq.hi[0][tt][0], -dmin_hi_f * (float) sm_hi0);
                    acc[tt][3] += fmaf(d_hi_f, (float) sq.hi[0][tt][1], -dmin_hi_f * (float) sm_hi1);
                }
            }
        }
    }

    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_part[warp][tt][lane][i] = acc[tt][i];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int row0 = tile * 16 + r;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            float v[4] = { acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3] };
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[i] += s_part[w][tt][lane][i];
                }
            }
            const int tok0 = tt * 8 + 2 * c;
            if (tok0 < M) {
                const float mul0 = (ACT_GRP == 0) ? sx[tok0] : 1.0f;
                Y[(size_t) tok0 * y_ld + row0] = v[0] * mul0;
                Y[(size_t) tok0 * y_ld + row1] = v[2] * mul0;
            }
            if (tok0 + 1 < M) {
                const float mul1 = (ACT_GRP == 0) ? sx[tok0 + 1] : 1.0f;
                Y[(size_t)(tok0 + 1) * y_ld + row0] = v[1] * mul1;
                Y[(size_t)(tok0 + 1) * y_ld + row1] = v[3] * mul1;
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(H); GGML_UNUSED(xq4); GGML_UNUSED(xs32);
    GGML_UNUSED(sx); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(rows);
    GGML_UNUSED(n_groups); GGML_UNUSED(m_pad); GGML_UNUSED(y_ld);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// Tier 2: Shared-X tile-per-warp Tensor Core kernel (wide / unaligned fallback)
// ============================================================================

template <int NWARPS, int TN, int ACT_GRP>
__global__ void __launch_bounds__(NWARPS * 32)
k_q4k_xor8_tc_fast(
        const uint4 * __restrict__ W,
        const uint4 * __restrict__ H,
        const uint4 * __restrict__ xq4,
        const int16_t * __restrict__ xs32,
        const float * __restrict__ sx,
        float * __restrict__ Y,
        int M,
        int rows,
        int n_groups,
        int m_pad,
        int y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint2 smem_x[8][TN][32];
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int nt_base  = blockIdx.x * TN;
    const int tile     = blockIdx.y * NWARPS + warp;
    const int total_nt = m_pad >> 3;
    const bool tile_ok = (tile < (rows >> 4));

    float acc[TN][4] = {};
    const size_t tile_w_base = tile_ok ? ((size_t) tile * n_groups * 128 + lane) : 0;
    const size_t tile_h_base = tile_ok ? ((size_t) tile * n_groups * 16 + r * 2) : 0;

    for (int g = 0; g < n_groups; ++g) {
        constexpr int TOTAL_U4 = 4 * TN * 32;
        for (int idx = threadIdx.x; idx < TOTAL_U4; idx += NWARPS * 32) {
            const int l   = idx & 31;
            const int rem = idx >> 5;
            const int tt  = rem % TN;
            const int k4  = rem / TN;
            const int nt  = nt_base + tt;
            if (nt < total_nt) {
                const uint4 q = xq4[((size_t) g * total_nt + nt) * 128 + k4 * 32 + l];
                smem_x[k4 * 2 + 0][tt][l] = make_uint2(q.x, q.y);
                smem_x[k4 * 2 + 1][tt][l] = make_uint2(q.z, q.w);
            } else {
                smem_x[k4 * 2 + 0][tt][l] = make_uint2(0u, 0u);
                smem_x[k4 * 2 + 1][tt][l] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (tile_ok) {
            const size_t nw = tile_w_base + (size_t) g * 128;
            const uint4 q[4] = {
                x8_ldg_stream_u4(&W[nw + 0]),
                x8_ldg_stream_u4(&W[nw + 32]),
                x8_ldg_stream_u4(&W[nw + 64]),
                x8_ldg_stream_u4(&W[nw + 96])
            };
            const uint4 h_lo = H[tile_h_base + (size_t) g * 16 + 0];
            const uint4 h_hi = H[tile_h_base + (size_t) g * 16 + 1];
            float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
            x8_header_dm(h_lo, d_lo_f, dmin_lo_f);
            x8_header_dm(h_hi, d_hi_f, dmin_hi_f);

            x8_sq_regs<1, TN, (ACT_GRP == 0)> sq;
            sq.zero();

            #pragma unroll 1
            for (int k4 = 0; k4 < 4; ++k4) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k32 = 2 * k4 + sub;
                    const uint32_t w0 = sub ? q[k4].z : q[k4].x;
                    const uint32_t w1 = sub ? q[k4].w : q[k4].y;
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    x8_extract_sc_mn(h_lo, k32, sc_lo, mn_lo);
                    x8_extract_sc_mn(h_hi, k32, sc_hi, mn_hi);

                    #pragma unroll
                    for (int tt = 0; tt < TN; ++tt) {
                        const uint2 bv = smem_x[k32][tt][lane];
                        int32_t d[4];
                        x8_mma_zero(d[0], d[1], d[2], d[3],
                                    w0 & 0x0F0F0F0Fu, w0 & 0xF0F0F0F0u,
                                    w1 & 0x0F0F0F0Fu, w1 & 0xF0F0F0F0u,
                                    bv.x, bv.y);
                        const int tok0 = (nt_base + tt) * 8 + 2 * c;
                        const int32_t xs0 = (tok0 + 0 < m_pad) ? (int32_t) xs32[((size_t) g * m_pad + tok0 + 0) * 8 + k32] : 0;
                        const int32_t xs1 = (tok0 + 1 < m_pad) ? (int32_t) xs32[((size_t) g * m_pad + tok0 + 1) * 8 + k32] : 0;

                        if constexpr (ACT_GRP == 0) {
                            x8_k32_sq(d[0], d[1], d[2], d[3], xs0, xs1, sc_lo, sc_hi,
                                      sq.lo[0][tt][0], sq.lo[0][tt][1], sq.hi[0][tt][0], sq.hi[0][tt][1]);
                        } else {
                            const int32_t ql0 = (int32_t) sc_lo * d[0];
                            const int32_t ql1 = (int32_t) sc_lo * d[1];
                            const int32_t qh0 = (int32_t) sc_hi * ((d[2] >> 4) + (xs0 << 3));
                            const int32_t qh1 = (int32_t) sc_hi * ((d[3] >> 4) + (xs1 << 3));
                            const int32_t ml0 = (int32_t) mn_lo * xs0;
                            const int32_t ml1 = (int32_t) mn_lo * xs1;
                            const int32_t mh0 = (int32_t) mn_hi * xs0;
                            const int32_t mh1 = (int32_t) mn_hi * xs1;
                            const float s0 = (tok0 + 0 < m_pad)
                                ? ((ACT_GRP == 64) ? sx[((size_t) g * m_pad + tok0 + 0) * 4 + k4]
                                                   : sx[((size_t) g * m_pad + tok0 + 0) * 8 + k32])
                                : 0.0f;
                            const float s1 = (tok0 + 1 < m_pad)
                                ? ((ACT_GRP == 64) ? sx[((size_t) g * m_pad + tok0 + 1) * 4 + k4]
                                                   : sx[((size_t) g * m_pad + tok0 + 1) * 8 + k32])
                                : 0.0f;
                            acc[tt][0] = fmaf(s0, fmaf(d_lo_f, (float) ql0, -dmin_lo_f * (float) ml0), acc[tt][0]);
                            acc[tt][1] = fmaf(s1, fmaf(d_lo_f, (float) ql1, -dmin_lo_f * (float) ml1), acc[tt][1]);
                            acc[tt][2] = fmaf(s0, fmaf(d_hi_f, (float) qh0, -dmin_hi_f * (float) mh0), acc[tt][2]);
                            acc[tt][3] = fmaf(s1, fmaf(d_hi_f, (float) qh1, -dmin_hi_f * (float) mh1), acc[tt][3]);
                        }
                    }
                }
            }

            if constexpr (ACT_GRP == 0) {
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const int tok0 = (nt_base + tt) * 8 + 2 * c;
                    if (tok0 >= m_pad) continue;
                    int32_t sm_lo0 = 0, sm_lo1 = 0, sm_hi0 = 0, sm_hi1 = 0;
                    #pragma unroll
                    for (int k32 = 0; k32 < 8; ++k32) {
                        uint32_t s_d, m_lo, m_hi;
                        x8_extract_sc_mn(h_lo, k32, s_d, m_lo);
                        x8_extract_sc_mn(h_hi, k32, s_d, m_hi);
                        (void) s_d;
                        const int32_t xs0 = (tok0 + 0 < m_pad) ? (int32_t) xs32[((size_t) g * m_pad + tok0 + 0) * 8 + k32] : 0;
                        const int32_t xs1 = (tok0 + 1 < m_pad) ? (int32_t) xs32[((size_t) g * m_pad + tok0 + 1) * 8 + k32] : 0;
                        sm_lo0 += (int32_t) m_lo * xs0;
                        sm_lo1 += (int32_t) m_lo * xs1;
                        sm_hi0 += (int32_t) m_hi * xs0;
                        sm_hi1 += (int32_t) m_hi * xs1;
                    }
                    acc[tt][0] += fmaf(d_lo_f, (float) sq.lo[0][tt][0], -dmin_lo_f * (float) sm_lo0);
                    acc[tt][1] += fmaf(d_lo_f, (float) sq.lo[0][tt][1], -dmin_lo_f * (float) sm_lo1);
                    acc[tt][2] += fmaf(d_hi_f, (float) sq.hi[0][tt][0], -dmin_hi_f * (float) sm_hi0);
                    acc[tt][3] += fmaf(d_hi_f, (float) sq.hi[0][tt][1], -dmin_hi_f * (float) sm_hi1);
                }
            }
        }
        __syncthreads();
    }

    if (tile_ok) {
        const int row0 = tile * 16 + r;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            const int tok0 = (nt_base + tt) * 8 + 2 * c;
            if (tok0 >= m_pad) continue;
            if (tok0 < M) {
                const float mul0 = (ACT_GRP == 0) ? sx[tok0] : 1.0f;
                Y[(size_t) tok0 * y_ld + row0] = acc[tt][0] * mul0;
                Y[(size_t) tok0 * y_ld + row1] = acc[tt][2] * mul0;
            }
            if (tok0 + 1 < M) {
                const float mul1 = (ACT_GRP == 0) ? sx[tok0 + 1] : 1.0f;
                Y[(size_t)(tok0 + 1) * y_ld + row0] = acc[tt][1] * mul1;
                Y[(size_t)(tok0 + 1) * y_ld + row1] = acc[tt][3] * mul1;
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(H); GGML_UNUSED(xq4); GGML_UNUSED(xs32);
    GGML_UNUSED(sx); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(rows);
    GGML_UNUSED(n_groups); GGML_UNUSED(m_pad); GGML_UNUSED(y_ld);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// Tier 3: Persistent cp.async.cg + mbarrier kernel (M = 33..64, wide M=17..32)
// ============================================================================

template <int RW, int TW, int MR, int NT, int NS, int ACT_GRP>
static __host__ __device__ constexpr int q4k_x8_persist_smem_bytes() {
    constexpr int ROWS    = RW * MR * 16;
    constexpr int TOK     = TW * NT * 8;
    constexpr int ST      = ROWS * 32 + TOK * 64;
    constexpr int SX_TOK  = (ACT_GRP == 0) ? 0 : (ACT_GRP == 64 ? 16 : 32);
    constexpr int RB      = ROWS * 16 + TOK * 16 + TOK * SX_TOK;
    constexpr int REC_OFF = ((NS * ST + 2 * NS * 8) + 15) & ~15;
    return REC_OFF + 4 * RB;
}

template <int RW, int TW, int MR, int NT, int NS, int ACT_GRP>
__global__ void __launch_bounds__(256, 1)
k_q4k_xor8_persistent(
        const uint4 * __restrict__ W,
        const uint4 * __restrict__ H,
        const uint4 * __restrict__ xq4,
        const int16_t * __restrict__ xs32,
        const float * __restrict__ sx,
        float * __restrict__ Y,
        int M,
        int rows,
        int n_groups,
        int m_pad,
        unsigned * __restrict__ ticket,
        unsigned * __restrict__ flags,
        int32_t * __restrict__ ws,
        int n_units,
        int full_units,
        int k_q,
        int total_work,
        int nrb,
        int ntb,
        int rgrp,
        int y_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(RW * TW == 8, "persistent CTA must have 8 warps");
    static_assert(NS >= 4 && NS <= 8, "NS must satisfy 4-slot record-ring proof");
    static_assert(MR * NT <= 16, "K-split workspace assumes MR*NT <= 16");
    static_assert(q4k_x8_persist_smem_bytes<RW, TW, MR, NT, NS, ACT_GRP>() <= Q4K_X8_MAX_SMEM,
                  "persistent SMEM exceeds sm_86 opt-in limit");

    constexpr int CTA_TILES     = RW * MR;
    constexpr int ROWS          = CTA_TILES * 16;
    constexpr int TOK           = TW * NT * 8;
    constexpr int NTC           = TOK / 8;
    constexpr int WB            = ROWS * 32;
    constexpr int XB            = TOK * 64;
    constexpr int ST            = WB + XB;
    constexpr int SX_TOK_B      = (ACT_GRP == 0) ? 0 : (ACT_GRP == 64 ? 16 : 32);
    constexpr int SX_U4_PER_TOK = SX_TOK_B / 16;
    constexpr int RB            = ROWS * 16 + TOK * 16 + TOK * SX_TOK_B;
    constexpr int REC_OFF       = ((NS * ST + 2 * NS * 8) + 15) & ~15;
    constexpr int NW_TOTAL      = WB / 16;
    constexpr int NX_TOTAL      = XB / 16;
    constexpr int NW            = (NW_TOTAL + 255) / 256;
    constexpr int NX            = (NX_TOTAL + 255) / 256;
    constexpr int NREC_U4       = ROWS + TOK + TOK * SX_U4_PER_TOK;

    extern __shared__ __align__(128) char sm[];
    const uint32_t s0    = x8_smem_addr(sm);
    const uint32_t full  = s0 + NS * ST;
    const uint32_t empty = full + NS * 8;
    const uint32_t rec   = s0 + REC_OFF;

    __shared__ int      s_work;
    __shared__ unsigned s_arr;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int rw       = warp / TW;
    const int tw       = warp % TW;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int total_nt = m_pad >> 3;

    bool bar_live = false;

    for (;;) {
        if (tid == 0) {
            s_work = (int) atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        }
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) {
            if (tid == 0 && bar_live) {
                for (int i = 0; i < NS; ++i) {
                    x8_bar_inval(full + i * 8);
                    x8_bar_inval(empty + i * 8);
                }
            }
            break;
        }

        int unit, g_beg, g_end;
        bool is_ksplit = false;
        int tail_i = 0, k_idx = 0;
        if (work_id < full_units) {
            unit  = work_id;
            g_beg = 0;
            g_end = n_groups;
        } else {
            is_ksplit = true;
            k_idx  = work_id - full_units;
            tail_i = k_idx / k_q;
            const int piece = k_idx - tail_i * k_q;
            unit   = full_units + tail_i;
            g_beg  = (piece * n_groups) / k_q;
            g_end  = ((piece + 1) * n_groups) / k_q;
        }

        const int grp     = unit / (rgrp * ntb);
        const int gsz     = (rgrp < nrb - grp * rgrp) ? rgrp : (nrb - grp * rgrp);
        const int ix      = unit - grp * rgrp * ntb;
        const int row_blk = grp * rgrp + ix % gsz;
        const int tok_blk = ix / gsz;
        const int tile0   = row_blk * CTA_TILES;
        const int tok_nt0 = tok_blk * NTC;

        if (tid == 0) {
            if (bar_live) {
                for (int i = 0; i < NS; ++i) {
                    x8_bar_inval(full + i * 8);
                    x8_bar_inval(empty + i * 8);
                }
            }
            for (int i = 0; i < NS; ++i) {
                x8_bar_init(full + i * 8, 256);
                x8_bar_init(empty + i * 8, 8);
            }
            bar_live = true;
        }
        __syncthreads();

        const int g_cnt = g_end - g_beg;
        const int NK    = g_cnt * 4;
        int ii = 0, is = 0, ci = 0, cs = 0;

        const uint4 * wp[NW];
        #pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = tid + u * 256;
            if (idx < NW_TOTAL) {
                wp[u] = W + ((size_t)(tile0 + (idx >> 5)) * n_groups + g_beg) * 128 + (idx & 31);
            } else {
                wp[u] = W;
            }
        }
        const uint4 * xp[NX];
        bool xok[NX];
        #pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int idx = tid + u * 256;
            if (idx < NX_TOTAL) {
                const int nt = tok_nt0 + (idx >> 5);
                xok[u] = (nt < total_nt);
                xp[u]  = xok[u] ? (xq4 + ((size_t) g_beg * total_nt + nt) * 128 + (idx & 31)) : xq4;
            } else {
                xok[u] = false;
                xp[u]  = xq4;
            }
        }

        int iss_kg = 0;
        const size_t xg_step = (size_t) total_nt * 128 - 96;

        auto issue = [&](int k4) {
            if (is) {
                x8_bar_wait(empty + ii * 8, (is - 1) & 1);
            }
            const uint32_t d = s0 + ii * ST;
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL) {
                    x8_cp16_pred(d + idx * 16, wp[u], true);
                }
            }
            #pragma unroll
            for (int u = 0; u < NX; ++u) {
                const int idx = tid + u * 256;
                if (idx < NX_TOTAL) {
                    x8_cp16_pred(d + WB + idx * 16, xp[u], xok[u]);
                }
            }
            if (k4 == 0) {
                const int g = g_beg + iss_kg;
                const uint32_t rbase = rec + (iss_kg & 3) * RB;
                for (int idx = tid; idx < NREC_U4; idx += 256) {
                    if (idx < ROWS) {
                        const uint4 * src = H + ((size_t)(tile0 + (idx >> 4)) * n_groups + g) * 16 + (idx & 15);
                        x8_cp16_pred(rbase + idx * 16, src, true);
                    } else if (idx < ROWS + TOK) {
                        const int j = idx - ROWS;
                        const int tok_abs = tok_blk * TOK + j;
                        const bool ok = (tok_abs < m_pad);
                        const uint4 * src = reinterpret_cast<const uint4 *>(
                            xs32 + ((size_t) g * m_pad + (ok ? tok_abs : 0)) * 8);
                        x8_cp16_pred(rbase + ROWS * 16 + j * 16, src, ok);
                    } else if constexpr (ACT_GRP != 0) {
                        const int s_idx = idx - (ROWS + TOK);
                        const int j     = s_idx / SX_U4_PER_TOK;
                        const int part  = s_idx - j * SX_U4_PER_TOK;
                        const int tok_abs = tok_blk * TOK + j;
                        const bool ok = (tok_abs < m_pad);
                        const uint4 * src = reinterpret_cast<const uint4 *>(
                            sx + ((size_t) g * m_pad + (ok ? tok_abs : 0)) * (SX_U4_PER_TOK * 4) + part * 4);
                        x8_cp16_pred(rbase + (ROWS + TOK) * 16 + s_idx * 16, src, ok);
                    }
                }
                ++iss_kg;
            }
            x8_bar_sent(full + ii * 8);
            if (++ii == NS) {
                ii = 0;
                ++is;
            }
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL) {
                    wp[u] += 32;
                }
            }
            if (k4 == 3) {
                #pragma unroll
                for (int u = 0; u < NX; ++u) {
                    if (xok[u]) xp[u] += xg_step;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < NX; ++u) {
                    if (xok[u]) xp[u] += 32;
                }
            }
        };

        const int k_pref = ((NS - 1) < NK) ? (NS - 1) : NK;
        for (int k = 0; k < k_pref; ++k) {
            issue(k & 3);
        }
        int k_issued = k_pref;

        float acc[MR][NT][4];
        #pragma unroll
        for (int rr = 0; rr < MR; ++rr)
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                acc[rr][n][0] = acc[rr][n][1] = acc[rr][n][2] = acc[rr][n][3] = 0.0f;

        #pragma unroll 1
        for (int kg = 0; kg < g_cnt; ++kg) {
            x8_sq_regs<MR, NT, (ACT_GRP == 0)> sq;
            sq.zero();

            const uint32_t rbase   = rec + (kg & 3) * RB;
            const uint32_t sx_base = rbase + (ROWS + TOK) * 16;

            for (int k4 = 0; k4 < 4; ++k4) {
                x8_bar_wait(full + ci * 8, cs & 1);
                const uint32_t so = ci * ST;

                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const int k32 = 2 * k4 + sub;
                    uint32_t sc_lo[MR], sc_hi[MR], mn_lo[MR], mn_hi[MR];
                    #pragma unroll
                    for (int rr = 0; rr < MR; ++rr) {
                        const uint32_t hb = rbase + (rw * MR + rr) * 256 + r * 32;
                        x8_extract_sc_mn(x8_lds4(hb), k32, sc_lo[rr], mn_lo[rr]);
                        x8_extract_sc_mn(x8_lds4(hb + 16), k32, sc_hi[rr], mn_hi[rr]);
                    }
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const uint4 bv = x8_lds4(s0 + so + WB + (tw * NT + n) * 512 + lane * 16);
                        const int rel0 = (tw * NT + n) * 8 + 2 * c;
                        const int32_t xs0 = x8_xs32_from_u4(x8_lds4(rbase + ROWS * 16 + (rel0 + 0) * 16), k32);
                        const int32_t xs1 = x8_xs32_from_u4(x8_lds4(rbase + ROWS * 16 + (rel0 + 1) * 16), k32);

                        float s0_grp = 0.0f, s1_grp = 0.0f;
                        if constexpr (ACT_GRP == 64) {
                            s0_grp = x8_float_from_u4(x8_lds4(sx_base + (rel0 + 0) * 16), k4);
                            s1_grp = x8_float_from_u4(x8_lds4(sx_base + (rel0 + 1) * 16), k4);
                        } else if constexpr (ACT_GRP == 32) {
                            const int part = k32 >> 2;
                            const int idx  = k32 & 3;
                            s0_grp = x8_float_from_u4(x8_lds4(sx_base + ((rel0 + 0) * 2 + part) * 16), idx);
                            s1_grp = x8_float_from_u4(x8_lds4(sx_base + ((rel0 + 1) * 2 + part) * 16), idx);
                        }

                        #pragma unroll
                        for (int rr = 0; rr < MR; ++rr) {
                            const uint4 w = x8_lds4(s0 + so + (rw * MR + rr) * 512 + lane * 16);
                            const uint32_t word0 = sub ? w.z : w.x;
                            const uint32_t word1 = sub ? w.w : w.y;
                            int32_t d0, d1, d2, d3;
                            x8_mma_zero(d0, d1, d2, d3,
                                        word0 & 0x0F0F0F0Fu, word0 & 0xF0F0F0F0u,
                                        word1 & 0x0F0F0F0Fu, word1 & 0xF0F0F0F0u,
                                        sub ? bv.z : bv.x, sub ? bv.w : bv.y);
                            if constexpr (ACT_GRP == 0) {
                                x8_k32_sq(d0, d1, d2, d3, xs0, xs1, sc_lo[rr], sc_hi[rr],
                                          sq.lo[rr][n][0], sq.lo[rr][n][1],
                                          sq.hi[rr][n][0], sq.hi[rr][n][1]);
                            } else {
                                const uint32_t hb = rbase + (rw * MR + rr) * 256 + r * 32;
                                float d_lo_f, dm_lo_f, d_hi_f, dm_hi_f;
                                x8_header_dm(x8_lds4(hb), d_lo_f, dm_lo_f);
                                x8_header_dm(x8_lds4(hb + 16), d_hi_f, dm_hi_f);
                                const int32_t ql0 = (int32_t) sc_lo[rr] * d0;
                                const int32_t ql1 = (int32_t) sc_lo[rr] * d1;
                                const int32_t qh0 = (int32_t) sc_hi[rr] * ((d2 >> 4) + (xs0 << 3));
                                const int32_t qh1 = (int32_t) sc_hi[rr] * ((d3 >> 4) + (xs1 << 3));
                                const int32_t ml0 = (int32_t) mn_lo[rr] * xs0;
                                const int32_t ml1 = (int32_t) mn_lo[rr] * xs1;
                                const int32_t mh0 = (int32_t) mn_hi[rr] * xs0;
                                const int32_t mh1 = (int32_t) mn_hi[rr] * xs1;
                                acc[rr][n][0] = fmaf(s0_grp, fmaf(d_lo_f, (float) ql0, -dm_lo_f * (float) ml0), acc[rr][n][0]);
                                acc[rr][n][1] = fmaf(s1_grp, fmaf(d_lo_f, (float) ql1, -dm_lo_f * (float) ml1), acc[rr][n][1]);
                                acc[rr][n][2] = fmaf(s0_grp, fmaf(d_hi_f, (float) qh0, -dm_hi_f * (float) mh0), acc[rr][n][2]);
                                acc[rr][n][3] = fmaf(s1_grp, fmaf(d_hi_f, (float) qh1, -dm_hi_f * (float) mh1), acc[rr][n][3]);
                            }
                        }
                    }
                }

                __syncwarp();
                x8_bar_arrive_lane0(empty + ci * 8, lane);
                if (++ci == NS) {
                    ci = 0;
                    ++cs;
                }
                if (k_issued < NK) {
                    issue((k4 + NS - 1) & 3);
                    ++k_issued;
                }
            }

            if constexpr (ACT_GRP == 0) {
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const uint32_t hb = rbase + (rw * MR + rr) * 256 + r * 32;
                    const uint4 h_lo = x8_lds4(hb);
                    const uint4 h_hi = x8_lds4(hb + 16);
                    float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
                    x8_header_dm(h_lo, d_lo_f, dmin_lo_f);
                    x8_header_dm(h_hi, d_hi_f, dmin_hi_f);

                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int rel0 = (tw * NT + n) * 8 + 2 * c;
                        const uint4 xu0 = x8_lds4(rbase + ROWS * 16 + (rel0 + 0) * 16);
                        const uint4 xu1 = x8_lds4(rbase + ROWS * 16 + (rel0 + 1) * 16);
                        int32_t sm_lo[2] = {}, sm_hi[2] = {};
                        #pragma unroll
                        for (int k32 = 0; k32 < 8; ++k32) {
                            uint32_t s0_, m_lo, s1_, m_hi;
                            x8_extract_sc_mn(h_lo, k32, s0_, m_lo);
                            x8_extract_sc_mn(h_hi, k32, s1_, m_hi);
                            (void) s0_; (void) s1_;
                            const int32_t x0 = x8_xs32_from_u4(xu0, k32);
                            const int32_t x1 = x8_xs32_from_u4(xu1, k32);
                            sm_lo[0] += (int32_t) m_lo * x0;
                            sm_lo[1] += (int32_t) m_lo * x1;
                            sm_hi[0] += (int32_t) m_hi * x0;
                            sm_hi[1] += (int32_t) m_hi * x1;
                        }
                        acc[rr][n][0] += fmaf(d_lo_f, (float) sq.lo[rr][n][0], -dmin_lo_f * (float) sm_lo[0]);
                        acc[rr][n][1] += fmaf(d_lo_f, (float) sq.lo[rr][n][1], -dmin_lo_f * (float) sm_lo[1]);
                        acc[rr][n][2] += fmaf(d_hi_f, (float) sq.hi[rr][n][0], -dmin_hi_f * (float) sm_hi[0]);
                        acc[rr][n][3] += fmaf(d_hi_f, (float) sq.hi[rr][n][1], -dmin_hi_f * (float) sm_hi[1]);
                    }
                }
            }
        }

        if (!is_ksplit) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    if (tok0 >= m_pad) continue;
                    if (tok0 < M) {
                        const float mul0 = (ACT_GRP == 0) ? sx[tok0] : 1.0f;
                        Y[(size_t) tok0 * y_ld + row0] = acc[rr][n][0] * mul0;
                        Y[(size_t) tok0 * y_ld + row1] = acc[rr][n][2] * mul0;
                    }
                    if (tok0 + 1 < M) {
                        const float mul1 = (ACT_GRP == 0) ? sx[tok0 + 1] : 1.0f;
                        Y[(size_t)(tok0 + 1) * y_ld + row0] = acc[rr][n][1] * mul1;
                        Y[(size_t)(tok0 + 1) * y_ld + row1] = acc[rr][n][3] * mul1;
                    }
                }
            }
        } else {
            constexpr int NELEM = MR * NT;
            uint4 * ws4 = reinterpret_cast<uint4 *>(ws);
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int elem = rr * NT + n;
                    ws4[((size_t) k_idx * NELEM + elem) * 256 + tid] = make_uint4(
                        __float_as_uint(acc[rr][n][0]), __float_as_uint(acc[rr][n][1]),
                        __float_as_uint(acc[rr][n][2]), __float_as_uint(acc[rr][n][3]));
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                s_arr = x8_atomic_inc_acq_rel_gpu(&flags[tail_i], (unsigned)(k_q - 1));
            }
            __syncthreads();
            if (s_arr == (unsigned)(k_q - 1)) {
                __threadfence();
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const int tile = tile0 + rw * MR + rr;
                    const int row0 = tile * 16 + r;
                    const int row1 = row0 + 8;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                        if (tok0 >= m_pad) continue;
                        const int elem = rr * NT + n;
                        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                        for (int p = 0; p < k_q; ++p) {
                            const uint4 v = x8_ldcg_u4(
                                ws4 + ((size_t)(tail_i * k_q + p) * NELEM + elem) * 256 + tid);
                            f0 += __uint_as_float(v.x);
                            f1 += __uint_as_float(v.y);
                            f2 += __uint_as_float(v.z);
                            f3 += __uint_as_float(v.w);
                        }
                        if (tok0 < M) {
                            const float mul0 = (ACT_GRP == 0) ? sx[tok0] : 1.0f;
                            Y[(size_t) tok0 * y_ld + row0] = f0 * mul0;
                            Y[(size_t) tok0 * y_ld + row1] = f2 * mul0;
                        }
                        if (tok0 + 1 < M) {
                            const float mul1 = (ACT_GRP == 0) ? sx[tok0 + 1] : 1.0f;
                            Y[(size_t)(tok0 + 1) * y_ld + row0] = f1 * mul1;
                            Y[(size_t)(tok0 + 1) * y_ld + row1] = f3 * mul1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    (void) rows;
    (void) n_units;
#else
    GGML_UNUSED(W); GGML_UNUSED(H); GGML_UNUSED(xq4); GGML_UNUSED(xs32);
    GGML_UNUSED(sx); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(rows);
    GGML_UNUSED(n_groups); GGML_UNUSED(m_pad); GGML_UNUSED(ticket); GGML_UNUSED(flags);
    GGML_UNUSED(ws); GGML_UNUSED(n_units); GGML_UNUSED(full_units); GGML_UNUSED(k_q);
    GGML_UNUSED(total_work); GGML_UNUSED(nrb); GGML_UNUSED(ntb); GGML_UNUSED(rgrp); GGML_UNUSED(y_ld);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// Per-device persistent workspace with per-context slot table
// ============================================================================

struct x8_slot_ws {
    unsigned * ticket = nullptr;
    unsigned * flags  = nullptr;
    int32_t *  ws     = nullptr;
    bool       ready  = false;
};

struct x8_dev_state {
    int        sms      = 0;
    int        smpbo    = 0;
    bool       attr_set = false;
    x8_slot_ws standalone;
    x8_slot_ws slots[Q4K_X8_N_SLOTS];
#ifndef Q4K_XOR8_STANDALONE
    ggml_cuda_slot_table * table = nullptr;
#endif
};

static std::mutex   g_ws_mu;
static x8_dev_state g_dev[GGML_CUDA_MAX_DEVICES];
#ifndef Q4K_XOR8_STANDALONE
static std::atomic<uint64_t> g_q4k_xor8_gen{1};
#endif

template <int RW, int TW, int MR, int NT, int NS, int ACT_GRP>
static bool register_persist_attr() {
    constexpr int smem = q4k_x8_persist_smem_bytes<RW, TW, MR, NT, NS, ACT_GRP>();
    cudaError_t e1 = cudaFuncSetAttribute(
        k_q4k_xor8_persistent<RW, TW, MR, NT, NS, ACT_GRP>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e1 != cudaSuccess) {
        return false;
    }
    (void) cudaFuncSetAttribute(
        k_q4k_xor8_persistent<RW, TW, MR, NT, NS, ACT_GRP>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    return true;
}

template <int ACT_GRP>
static bool register_persist_attrs_for_grp() {
    bool ok = true;
    ok &= register_persist_attr<4, 2, 4, 1, 8, ACT_GRP>();
    ok &= register_persist_attr<4, 2, 4, 2, 7, ACT_GRP>();
    ok &= register_persist_attr<8, 1, 2, 5, 6, ACT_GRP>();
    ok &= register_persist_attr<8, 1, 1, 5, 8, ACT_GRP>();
    ok &= register_persist_attr<4, 2, 4, 3, 5, ACT_GRP>();
    ok &= register_persist_attr<4, 2, 2, 3, 7, ACT_GRP>();
    ok &= register_persist_attr<4, 2, 4, 4, 5, ACT_GRP>();
    ok &= register_persist_attr<4, 2, 2, 4, 7, ACT_GRP>();
    return ok;
}

static void free_slot_ws(x8_slot_ws & s) {
    if (s.ticket) { (void) cudaFree(s.ticket); s.ticket = nullptr; }
    if (s.flags)  { (void) cudaFree(s.flags);  s.flags  = nullptr; }
    if (s.ws)     { (void) cudaFree(s.ws);     s.ws     = nullptr; }
    s.ready = false;
}

static bool ensure_dev_attrs_locked(int device) {
    x8_dev_state & d = g_dev[device];
    if (d.sms == 0) {
        int sms = 0, smpbo = 0;
        (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        (void) cudaDeviceGetAttribute(&smpbo, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        d.sms   = (sms > 0) ? sms : 82;
        d.smpbo = smpbo;
    }
    if (d.smpbo < Q4K_X8_MAX_SMEM) {
        return false;
    }
    if (!d.attr_set) {
        bool ok = true;
        ok &= register_persist_attrs_for_grp<0>();
        ok &= register_persist_attrs_for_grp<64>();
        ok &= register_persist_attrs_for_grp<32>();
        if (!ok) {
            return false;
        }
        d.attr_set = true;
    }
    return true;
}

static bool acquire_slot_ws_locked(
        int device,
        const void * ws_key,
        cudaStream_t stream,
        int & out_sms,
        x8_slot_ws * & out_slot) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    x8_dev_state & d = g_dev[device];

    const int prev_dev = x8_get_device();
    if (prev_dev != device && !x8_set_device(device)) {
        return false;
    }

    auto restore = [&]() {
        if (prev_dev != device) {
            (void) x8_set_device(prev_dev);
        }
    };

    if (!ensure_dev_attrs_locked(device)) {
        restore();
        return false;
    }

    x8_slot_ws * slot = nullptr;
    if (ws_key == nullptr) {
        slot = &d.standalone;
    } else {
#ifndef Q4K_XOR8_STANDALONE
        if (!d.table) {
            d.table = new ggml_cuda_slot_table("q4k-xor8-tc", Q4K_X8_N_SLOTS);
        }
        const int idx = d.table->get(ws_key);
        if (idx < 0) {
            restore();
            return false;
        }
        slot = &d.slots[idx];
#else
        const size_t idx = (std::hash<const void *>{}(ws_key)) % Q4K_X8_N_SLOTS;
        slot = &d.slots[idx];
#endif
    }

    if (slot->ready) {
        out_sms  = d.sms;
        out_slot = slot;
        restore();
        return true;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        restore();
        return false;
    }

    const int n_flags = std::max(d.sms, Q4K_X8_MAX_TAIL);
    const size_t ws_bytes = (size_t) Q4K_X8_MAX_TAIL * 16u * 256u * 4u * sizeof(int32_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        free_b < ws_bytes + Q4K_X8_MIN_FREE_VRAM) {
        restore();
        return false;
    }

    if (!slot->ticket && cudaMalloc(&slot->ticket, sizeof(unsigned)) != cudaSuccess) {
        free_slot_ws(*slot);
        restore();
        return false;
    }
    if (!slot->flags && cudaMalloc(&slot->flags, (size_t) n_flags * sizeof(unsigned)) != cudaSuccess) {
        free_slot_ws(*slot);
        restore();
        return false;
    }
    if (!slot->ws && cudaMalloc(&slot->ws, ws_bytes) != cudaSuccess) {
        free_slot_ws(*slot);
        restore();
        return false;
    }

    if (cudaMemsetAsync(slot->ticket, 0, sizeof(unsigned), stream) != cudaSuccess ||
        cudaMemsetAsync(slot->flags, 0, (size_t) n_flags * sizeof(unsigned), stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        free_slot_ws(*slot);
        restore();
        return false;
    }

    slot->ready = true;
    out_sms  = d.sms;
    out_slot = slot;
    restore();
    return true;
}

// ============================================================================
// Persistent kernel launch helpers
// ============================================================================

template <int RW, int TW, int MR, int NT, int NS, int ACT_GRP>
static bool launch_persist_cfg(
        const uint4 * W, const uint4 * H, const uint4 * xq4,
        const int16_t * xs32, const float * sx, float * Y,
        int M, int rows, int cols, int m_pad, int y_ld,
        int k_q_override, int device, cudaStream_t stream, const void * ws_key) {
    constexpr int CTA_TILES  = RW * MR;
    constexpr int ROWS       = CTA_TILES * 16;
    constexpr int TOK        = TW * NT * 8;
    constexpr int NTC        = TOK / 8;
    constexpr int SMEM_BYTES = q4k_x8_persist_smem_bytes<RW, TW, MR, NT, NS, ACT_GRP>();

    int sms = 0;
    x8_slot_ws * slot = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        if (!acquire_slot_ws_locked(device, ws_key, stream, sms, slot)) {
            return false;
        }
    }

    const int n_groups = cols / Q4K_X8_GROUP;
    const int n_tiles  = rows / 16;
    const int total_nt = m_pad / 8;
    const int nrb      = n_tiles / CTA_TILES;
    const int ntb      = (total_nt + NTC - 1) / NTC;
    const int n_units  = nrb * ntb;
    if (n_units <= 0 || n_groups <= 0) {
        return false;
    }

    const int rem   = n_units % sms;
    const int max_k = std::min(n_groups / 2, Q4K_X8_MAX_KSPLIT);
    int k_q = 1;
    if (rem > 0 && max_k >= 2) {
        if (k_q_override >= 1) {
            k_q = std::min(k_q_override, max_k);
            if (rem * k_q > Q4K_X8_MAX_TAIL) {
                k_q = std::max(1, Q4K_X8_MAX_TAIL / rem);
            }
        } else {
            const double ks_ov = 2.0;
            const int full_rounds = (n_units - rem) / sms;
            const double full_cost = (double) full_rounds * (double) n_groups;
            double best_cost = full_cost + (double) n_groups;
            for (int k = 2; k <= max_k; ++k) {
                if (rem * k > Q4K_X8_MAX_TAIL) break;
                const int piece_waves = (rem * k + sms - 1) / sms;
                const double piece_groups = (double)((n_groups + k - 1) / k) + ks_ov;
                const double cost = full_cost + (double) piece_waves * piece_groups;
                if (cost < best_cost - 1e-9) {
                    best_cost = cost;
                    k_q = k;
                }
            }
        }
    }

    const int tail_cnt   = (k_q > 1) ? rem : 0;
    const int full_units = n_units - tail_cnt;
    const int total_work = full_units + tail_cnt * k_q;
    const int grid       = (total_work < sms) ? total_work : sms;

    int rgrp = (int)((3u << 20) / ((size_t) ROWS * (size_t) cols / 2u));
    if (rgrp < 1) rgrp = 1;

    k_q4k_xor8_persistent<RW, TW, MR, NT, NS, ACT_GRP><<<grid, 256, SMEM_BYTES, stream>>>(
        W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad,
        slot->ticket, slot->flags, slot->ws, n_units, full_units, k_q, total_work,
        nrb, ntb, rgrp, y_ld);
    return (cudaPeekAtLastError() == cudaSuccess);
}

template <int ACT_GRP>
static bool dispatch_warpsplit(
        const uint4 * W, const uint4 * H, const uint4 * xq4,
        const int16_t * xs32, const float * sx, float * Y,
        int M, int rows, int n_groups, int m_pad, int tn, int y_ld,
        cudaStream_t stream) {
    const int n_tiles = rows >> 4;
    if (tn == 1) {
        k_q4k_xor8_tc_warpsplit<4, 1, ACT_GRP><<<n_tiles, 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
    } else if (tn == 2) {
        k_q4k_xor8_tc_warpsplit<4, 2, ACT_GRP><<<n_tiles, 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
    } else if (tn == 3) {
        k_q4k_xor8_tc_warpsplit<4, 3, ACT_GRP><<<n_tiles, 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
    } else {
        k_q4k_xor8_tc_warpsplit<4, 4, ACT_GRP><<<n_tiles, 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
    }
    return (cudaPeekAtLastError() == cudaSuccess);
}

template <int ACT_GRP>
static bool dispatch_tc_fast(
        const uint4 * W, const uint4 * H, const uint4 * xq4,
        const int16_t * xs32, const float * sx, float * Y,
        int M, int rows, int n_groups, int m_pad, int total_nt, int y_ld,
        cudaStream_t stream) {
    const int n_tiles = rows >> 4;
    if (total_nt <= 4) {
        const int gy = (n_tiles + 3) / 4;
        if (total_nt == 1) {
            k_q4k_xor8_tc_fast<4, 1, ACT_GRP><<<dim3(1, gy), 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
        } else if (total_nt == 2) {
            k_q4k_xor8_tc_fast<4, 2, ACT_GRP><<<dim3(1, gy), 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
        } else if (total_nt == 3) {
            k_q4k_xor8_tc_fast<4, 3, ACT_GRP><<<dim3(1, gy), 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
        } else {
            k_q4k_xor8_tc_fast<4, 4, ACT_GRP><<<dim3(1, gy), 128, 0, stream>>>(W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
        }
    } else {
        k_q4k_xor8_tc_fast<8, 8, ACT_GRP><<<dim3((total_nt + 7) / 8, (n_tiles + 7) / 8), 256, 0, stream>>>(
            W, H, xq4, xs32, sx, Y, M, rows, n_groups, m_pad, y_ld);
    }
    return (cudaPeekAtLastError() == cudaSuccess);
}

template <int ACT_GRP>
static bool dispatch_persist_by_shape(
        const uint4 * W, const uint4 * H, const uint4 * xq4,
        const int16_t * xs32, const float * sx, float * Y,
        int M, int rows, int cols, int m_pad, int total_nt, int y_ld,
        bool force_persist, int k_q_override, int device, cudaStream_t stream, const void * ws_key) {
    const bool r256 = (rows % 256) == 0;
    const bool r128 = (rows % 128) == 0;
    if (!r128) {
        return false;
    }
    if (total_nt == 2 && (force_persist || (r256 && rows > 8704))) {
        if (r256) return launch_persist_cfg<4, 2, 4, 1, 8, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
        return false;
    }
    if (total_nt >= 3 && total_nt <= 4 && (force_persist || (r256 && rows > 8704))) {
        if (r256) return launch_persist_cfg<4, 2, 4, 2, 7, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
        return false;
    }
    if (total_nt == 5) {
        if (r256) return launch_persist_cfg<8, 1, 2, 5, 6, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
        return launch_persist_cfg<8, 1, 1, 5, 8, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
    }
    if (total_nt == 6) {
        if (r256) return launch_persist_cfg<4, 2, 4, 3, 5, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
        return launch_persist_cfg<4, 2, 2, 3, 7, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
    }
    if (total_nt >= 7 && total_nt <= 8) {
        if (r256) return launch_persist_cfg<4, 2, 4, 4, 5, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
        return launch_persist_cfg<4, 2, 2, 4, 7, ACT_GRP>(W, H, xq4, xs32, sx, Y, M, rows, cols, m_pad, y_ld, k_q_override, device, stream, ws_key);
    }
    return false;
}

template <int ACT_GRP>
static bool matmul_dispatch_grp(
        const uint4 * W, const uint4 * H, const x8_act_ptrs & act, float * Y,
        int rows, int cols, int M, int m_pad, int y_ld,
        int mode, int k_q_override, int device, cudaStream_t stream, const void * ws_key) {
    const int n_groups = cols / Q4K_X8_GROUP;
    const int n_tiles  = rows / 16;
    const int total_nt = m_pad / 8;

    if (mode == 1) {
        if (total_nt <= 4) {
            return dispatch_warpsplit<ACT_GRP>(W, H, act.xq4, act.xs32, act.sx, Y, M, rows, n_groups, m_pad, total_nt, y_ld, stream);
        }
        return false;
    }
    if (mode == 2) {
        return dispatch_tc_fast<ACT_GRP>(W, H, act.xq4, act.xs32, act.sx, Y, M, rows, n_groups, m_pad, total_nt, y_ld, stream);
    }
    if (mode == 3) {
        return dispatch_persist_by_shape<ACT_GRP>(W, H, act.xq4, act.xs32, act.sx, Y,
                M, rows, cols, m_pad, total_nt, y_ld, true, k_q_override, device, stream, ws_key);
    }

    // Auto dispatch:
    //   M=2..32 (total_nt <= 4): tc_warpsplit beats both tc_fast and persistent across all tested shapes.
    //   M=33..64 (total_nt 5..8): persistent when rows % 128 == 0, else tc_fast.
    if (total_nt <= 4) {
        return dispatch_warpsplit<ACT_GRP>(W, H, act.xq4, act.xs32, act.sx, Y, M, rows, n_groups, m_pad, total_nt, y_ld, stream);
    }
    if (total_nt >= 5 && total_nt <= 8 && (rows % 128) == 0) {
        if (dispatch_persist_by_shape<ACT_GRP>(W, H, act.xq4, act.xs32, act.sx, Y,
                M, rows, cols, m_pad, total_nt, y_ld, false, k_q_override, device, stream, ws_key)) {
            return true;
        }
    }
    return dispatch_tc_fast<ACT_GRP>(W, H, act.xq4, act.xs32, act.sx, Y, M, rows, n_groups, m_pad, total_nt, y_ld, stream);
}

#ifndef Q4K_XOR8_STANDALONE
// ============================================================================
// Lazy shadow weight cache keyed on (buffer, data, ne0, ne1, device)
// ============================================================================

struct x8_cache_key {
    ggml_backend_buffer_t buffer;
    const void *          data;
    int64_t               ne0;
    int64_t               ne1;
    int                   device;

    bool operator==(const x8_cache_key & o) const {
        return buffer == o.buffer && data == o.data &&
               ne0 == o.ne0 && ne1 == o.ne1 && device == o.device;
    }
};

struct x8_cache_hash {
    size_t operator()(const x8_cache_key & k) const {
        size_t h = std::hash<const void *>{}(k.buffer);
        h ^= std::hash<const void *>{}(k.data) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(k.ne0)       + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(k.ne1)       + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.device)        + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct x8_cache_entry {
    void * base  = nullptr; // single 144 B/block allocation: W [w_bytes] followed by H [h_bytes]
    void * W     = nullptr;
    void * H     = nullptr;
    size_t bytes = 0;
};

static std::mutex g_cache_mu;
static std::unordered_map<x8_cache_key, x8_cache_entry, x8_cache_hash> g_cache;
static std::unordered_map<x8_cache_key, size_t, x8_cache_hash>         g_cache_skip;

static void bump_gen() {
    g_q4k_xor8_gen.fetch_add(1, std::memory_order_release);
}

static bool evict_buffer_locked(ggml_backend_buffer_t buffer) {
    bool evicted = false;
    for (auto it = g_cache.begin(); it != g_cache.end(); ) {
        if (it->first.buffer == buffer) {
            if (it->second.base) {
                const int prev_dev = x8_get_device();
                if (prev_dev != it->first.device) (void) x8_set_device(it->first.device);
                (void) cudaFree(it->second.base);
                if (prev_dev != it->first.device) (void) x8_set_device(prev_dev);
            }
            it = g_cache.erase(it);
            evicted = true;
        } else {
            ++it;
        }
    }
    for (auto it = g_cache_skip.begin(); it != g_cache_skip.end(); ) {
        if (it->first.buffer == buffer) {
            it = g_cache_skip.erase(it);
        } else {
            ++it;
        }
    }
    return evicted;
}

static bool evict_range_locked(const void * ptr, size_t span) {
    if (!ptr || span == 0) {
        return false;
    }
    const uintptr_t w_beg = (uintptr_t) ptr;
    const uintptr_t w_end = w_beg + span;
    if (w_end < w_beg) {
        return false;
    }
    bool evicted = false;
    for (auto it = g_cache.begin(); it != g_cache.end(); ) {
        const uintptr_t e_beg = (uintptr_t) it->first.data;
        const uintptr_t e_end = e_beg + it->second.bytes;
        if (w_beg < e_end && e_beg < w_end) {
            if (it->second.base) {
                const int prev_dev = x8_get_device();
                if (prev_dev != it->first.device) (void) x8_set_device(it->first.device);
                (void) cudaFree(it->second.base);
                if (prev_dev != it->first.device) (void) x8_set_device(prev_dev);
            }
            it = g_cache.erase(it);
            evicted = true;
        } else {
            ++it;
        }
    }
    for (auto it = g_cache_skip.begin(); it != g_cache_skip.end(); ) {
        const uintptr_t e_beg = (uintptr_t) it->first.data;
        const uintptr_t e_end = e_beg + it->second;
        if (w_beg < e_end && e_beg < w_end) {
            it = g_cache_skip.erase(it);
        } else {
            ++it;
        }
    }
    return evicted;
}

static bool get_or_repack_weight(
        int device,
        const ggml_tensor * src0,
        cudaStream_t stream,
        const void * & out_w,
        const void * & out_h) {
    const int rows = (int) src0->ne[1];
    const int cols = (int) src0->ne[0];
    const x8_cache_key key{ src0->buffer, src0->data, src0->ne[0], src0->ne[1], device };

    std::lock_guard<std::mutex> lk(g_cache_mu);
    auto it = g_cache.find(key);
    if (it != g_cache.end()) {
        out_w = it->second.W;
        out_h = it->second.H;
        return true;
    }
    if (g_cache_skip.find(key) != g_cache_skip.end()) {
        return false;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }

    const size_t wb = q4k_xor8_w_bytes(rows, cols);
    const size_t hb = q4k_xor8_h_bytes(rows, cols);
    const size_t total = wb + hb;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < total + Q4K_X8_MIN_FREE_VRAM) {
        g_cache_skip[key] = total;
        return false;
    }

    void * base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess) {
        g_cache_skip[key] = total;
        return false;
    }
    void * W = base;
    void * H = reinterpret_cast<uint8_t *>(base) + wb;
    q4k_xor8_repack_raw(src0->data, W, H, rows, cols, stream);
    if (cudaPeekAtLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaFree(base);
        g_cache_skip[key] = total;
        return false;
    }

    g_cache[key] = x8_cache_entry{ base, W, H, total };
    bump_gen();
    out_w = W;
    out_h = H;
    return true;
}
#endif // !Q4K_XOR8_STANDALONE

} // namespace

// ============================================================================
// Public standalone API
// ============================================================================

size_t q4k_xor8_w_bytes(int rows, int cols) {
    return (size_t) rows * (size_t)(cols / Q4K_X8_GROUP) * 128u;
}

size_t q4k_xor8_h_bytes(int rows, int cols) {
    return (size_t) rows * (size_t)(cols / Q4K_X8_GROUP) * 16u;
}

size_t q4k_xor8_act_scratch_bytes(int cols, int m_pad, int act_grp) {
    size_t n = x8_xq4_bytes(cols, m_pad) + x8_xs32_bytes(cols, m_pad) + x8_sx_bytes(cols, m_pad, act_grp);
    if (act_grp == 0) {
        n += align_up_256((size_t) m_pad * sizeof(float));
    }
    return n;
}

void q4k_xor8_repack_raw(
        const void * src_q4k, void * dst_w, void * dst_h,
        int rows, int cols, cudaStream_t stream) {
    const int n_tiles  = rows / Q4K_X8_TILE_ROWS;
    const int n_groups = cols / Q4K_X8_GROUP;
    const int total_tg = n_tiles * n_groups;
    if (total_tg <= 0) {
        return;
    }
    k_q4k_to_xor8<<<(total_tg + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const block_q4_K *>(src_q4k),
        reinterpret_cast<uint4 *>(dst_w),
        reinterpret_cast<uint4 *>(dst_h),
        n_tiles, n_groups);
}

void q4k_xor8_unpack_raw(
        const void * src_w, const void * src_h, void * dst_q4k,
        int rows, int cols, cudaStream_t stream) {
    const int n_tiles  = rows / Q4K_X8_TILE_ROWS;
    const int n_groups = cols / Q4K_X8_GROUP;
    const int total_tg = n_tiles * n_groups;
    if (total_tg <= 0) {
        return;
    }
    k_xor8_to_q4k<<<(total_tg + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src_w),
        reinterpret_cast<const uint4 *>(src_h),
        reinterpret_cast<block_q4_K *>(dst_q4k),
        n_tiles, n_groups);
}

void q4k_xor8_quant_x_raw(
        const float * x_f32, void * act_scratch,
        int cols, int M, int m_pad, int x_ld, int act_grp,
        cudaStream_t stream) {
    const int n_groups = cols / Q4K_X8_GROUP;
    const int total_nt = m_pad / 8;
    const x8_act_ptrs act = x8_split_act_scratch(act_scratch, cols, m_pad, act_grp);
    const dim3 grid(n_groups, total_nt);

    if (act_grp == 0) {
        k_q4k_x8_tok_amax<<<m_pad, 256, 0, stream>>>(x_f32, act.sx, act.inv_sx, cols, M, m_pad, x_ld);
        k_q4k_x8_pack<0><<<grid, 256, 0, stream>>>(x_f32, act.inv_sx, act.xq4, act.xs32, nullptr, cols, M, m_pad, x_ld);
    } else if (act_grp == 64) {
        k_q4k_x8_pack<64><<<grid, 256, 0, stream>>>(x_f32, nullptr, act.xq4, act.xs32, act.sx, cols, M, m_pad, x_ld);
    } else {
        k_q4k_x8_pack<32><<<grid, 256, 0, stream>>>(x_f32, nullptr, act.xq4, act.xs32, act.sx, cols, M, m_pad, x_ld);
    }
}

bool q4k_xor8_matmul_raw(
        const void * W, const void * H, const void * act_scratch,
        float * Y_f32, int rows, int cols, int M, int m_pad, int y_ld,
        int act_grp, int mode, int k_q_override, int device, cudaStream_t stream,
        const void * ws_key) {
    if (!W || !H || !act_scratch || !Y_f32) {
        return false;
    }
    if (rows <= 0 || (rows % 16) != 0 || cols <= 0 || (cols % 256) != 0 ||
        M < 2 || m_pad < align_up_8(M) || (m_pad % 8) != 0 || y_ld < rows) {
        return false;
    }
    const x8_act_ptrs act = x8_split_act_scratch(const_cast<void *>(act_scratch), cols, m_pad, act_grp);
    const uint4 * W4 = reinterpret_cast<const uint4 *>(W);
    const uint4 * H4 = reinterpret_cast<const uint4 *>(H);
    if (act_grp == 0) {
        return matmul_dispatch_grp<0>(W4, H4, act, Y_f32, rows, cols, M, m_pad, y_ld, mode, k_q_override, device, stream, ws_key);
    } else if (act_grp == 64) {
        return matmul_dispatch_grp<64>(W4, H4, act, Y_f32, rows, cols, M, m_pad, y_ld, mode, k_q_override, device, stream, ws_key);
    }
    return matmul_dispatch_grp<32>(W4, H4, act, Y_f32, rows, cols, M, m_pad, y_ld, mode, k_q_override, device, stream, ws_key);
}

bool q4k_xor8_init_device(int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    int sms = 0;
    x8_slot_ws * slot = nullptr;
    return acquire_slot_ws_locked(device, nullptr, stream, sms, slot);
}

void q4k_xor8_free_device_ws(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_ws_mu);
    x8_dev_state & d = g_dev[device];
    const int prev_dev = x8_get_device();
    if (prev_dev != device) (void) x8_set_device(device);
    free_slot_ws(d.standalone);
    for (int i = 0; i < Q4K_X8_N_SLOTS; ++i) {
        free_slot_ws(d.slots[i]);
    }
    d.sms = 0;
    d.smpbo = 0;
    d.attr_set = false;
    if (prev_dev != device) (void) x8_set_device(prev_dev);
}

// ============================================================================
// GGML backend integration
// ============================================================================

#ifndef Q4K_XOR8_STANDALONE

bool ggml_cuda_q4k_xor8_any_enabled() {
    return q4k_xor8_draft_enabled() || q4k_xor8_target_enabled();
}

uint64_t ggml_cuda_q4k_xor8_generation() {
    return g_q4k_xor8_gen.load(std::memory_order_acquire);
}

void ggml_cuda_q4k_xor8_on_tensor_write(const ggml_tensor * tensor, size_t offset, size_t size) {
    if (!tensor || !tensor->data || size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_cache.empty() && g_cache_skip.empty()) {
        return;
    }
    if (evict_range_locked((const uint8_t *) tensor->data + offset, size)) {
        bump_gen();
    }
}

void ggml_cuda_q4k_xor8_on_buffer_clear(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_cache.empty() && g_cache_skip.empty()) {
        return;
    }
    if (evict_buffer_locked(buffer)) {
        bump_gen();
    }
}

void ggml_cuda_q4k_xor8_on_buffer_free(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_cache.empty() && g_cache_skip.empty()) {
        return;
    }
    if (evict_buffer_locked(buffer)) {
        bump_gen();
    }
}

bool ggml_cuda_q4k_xor8_try_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        bool is_draft_graph) {
    const bool enabled = is_draft_graph ? q4k_xor8_draft_enabled() : q4k_xor8_target_enabled();
    if (!enabled) {
        return false;
    }

    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev_info.cc) ||
        dev_info.cc < GGML_CUDA_CC_AMPERE ||
        dev_info.cc >= GGML_CUDA_CC_HOPPER) {
        return false;
    }

    if (!src0 || !src1 || !dst ||
        src0->type != GGML_TYPE_Q4_K ||
        src1->type != GGML_TYPE_F32 ||
        dst->type  != GGML_TYPE_F32) {
        return false;
    }
    if (src0->view_src != nullptr || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->buffer == nullptr ||
        src0->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
        ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    // Only cache immutable model weights (mirrors other Q4_K caches).
    // Runtime-rewritten tensors such as compact draft heads keep raw Q4_K layout.
    if (strncmp(src0->name, "blk.", 4) != 0 && strcmp(src0->name, "output.weight") != 0) {
        return false;
    }
    if ((((uintptr_t) src0->data) & 15u) != 0u || src1->data == dst->data) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    if (K < 256 || (K % 256) != 0 || N < 16 || (N % 16) != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q4_K) ||
        src0->nb[1] != (size_t)(K / 256) * sizeof(block_q4_K)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const bool batched_contig = (src1->ne[2] == 1 && src1->ne[3] == 1) ||
                                (ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    if (!batched_contig) {
        return false;
    }

    const int64_t M_i64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (M_i64 < 2 || M_i64 > q4k_xor8_max_m()) {
        return false;
    }

    const int64_t x_ld = (src1->ne[2] == 1 && src1->ne[3] == 1) ? (int64_t)(src1->nb[1] / sizeof(float)) : K;
    const int64_t y_ld = (src1->ne[2] == 1 && src1->ne[3] == 1) ? (int64_t)(dst->nb[1]  / sizeof(float)) : N;
    if ((src1->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0 ||
        x_ld < K || y_ld < N) {
        return false;
    }

    const int rows    = (int) N;
    const int cols    = (int) K;
    const int M       = (int) M_i64;
    const int m_pad   = align_up_8(M);
    const int act_grp = is_draft_graph ? q4k_xor8_draft_grp() : q4k_xor8_target_grp();

    const void * W = nullptr;
    const void * H = nullptr;
    if (!get_or_repack_weight(ctx.device, src0, ctx.stream(), W, H)) {
        return false;
    }

    const size_t act_bytes = q4k_xor8_act_scratch_bytes(cols, m_pad, act_grp);
    ggml_cuda_pool_alloc<uint8_t> act_buf(ctx.pool(), act_bytes);

    q4k_xor8_quant_x_raw(
        reinterpret_cast<const float *>(src1->data), act_buf.get(),
        cols, M, m_pad, (int) x_ld, act_grp, ctx.stream());

    // Pass ctx.stream() as ws_key so even side streams within one context never share ticket/flags/ws.
    const bool ok = q4k_xor8_matmul_raw(
        W, H, act_buf.get(),
        reinterpret_cast<float *>(dst->data),
        rows, cols, M, m_pad, (int) y_ld,
        act_grp, /*mode=*/0, /*k_q_override=*/0,
        ctx.device, ctx.stream(), /*ws_key=*/(const void *) ctx.stream());

    if (ok) {
        static std::atomic_flag logged_draft  = ATOMIC_FLAG_INIT;
        static std::atomic_flag logged_target = ATOMIC_FLAG_INIT;
        if (is_draft_graph) {
            if (!logged_draft.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("q4k-xor8-tc: ENGAGED (draft, act_grp=%d, first: %s %dx%dx%d; GGML_CUDA_Q4K_XOR8_TC=0 off)\n",
                        act_grp, src0->name, rows, M, cols);
            }
        } else {
            if (!logged_target.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("q4k-xor8-tc: ENGAGED (target, act_grp=%d, first: %s %dx%dx%d; GGML_CUDA_Q4K_XOR8_TARGET=0 off)\n",
                        act_grp, src0->name, rows, M, cols);
            }
        }
    }
    return ok;
}

#else // Q4K_XOR8_STANDALONE

bool ggml_cuda_q4k_xor8_any_enabled() { return false; }
uint64_t ggml_cuda_q4k_xor8_generation() { return 0; }
void ggml_cuda_q4k_xor8_on_tensor_write(const ggml_tensor *, size_t, size_t) {}
void ggml_cuda_q4k_xor8_on_buffer_clear(ggml_backend_buffer_t) {}
void ggml_cuda_q4k_xor8_on_buffer_free(ggml_backend_buffer_t) {}
bool ggml_cuda_q4k_xor8_try_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) { return false; }

#endif // !Q4K_XOR8_STANDALONE

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_cuda_q4k_xor8_any_enabled() { return false; }
uint64_t ggml_cuda_q4k_xor8_generation() { return 0; }
void ggml_cuda_q4k_xor8_on_tensor_write(const ggml_tensor *, size_t, size_t) {}
void ggml_cuda_q4k_xor8_on_buffer_clear(ggml_backend_buffer_t) {}
void ggml_cuda_q4k_xor8_on_buffer_free(ggml_backend_buffer_t) {}
bool ggml_cuda_q4k_xor8_try_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) { return false; }

size_t q4k_xor8_w_bytes(int, int) { return 0; }
size_t q4k_xor8_h_bytes(int, int) { return 0; }
size_t q4k_xor8_act_scratch_bytes(int, int, int) { return 0; }
void q4k_xor8_repack_raw(const void *, void *, void *, int, int, cudaStream_t) {}
void q4k_xor8_unpack_raw(const void *, const void *, void *, int, int, cudaStream_t) {}
void q4k_xor8_quant_x_raw(const float *, void *, int, int, int, int, int, cudaStream_t) {}
bool q4k_xor8_matmul_raw(const void *, const void *, const void *, float *, int, int, int, int, int, int, int, int, int, cudaStream_t, const void *) { return false; }
bool q4k_xor8_init_device(int, cudaStream_t) { return false; }
void q4k_xor8_free_device_ws(int) {}

#endif
