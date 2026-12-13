#include "common.cuh"
#include "ai65a16.cuh"
#include "ai65-verify-fast.cuh"
#include "p35-ai65.cuh"
#include "ai4.cuh"
#include "unary.cuh"
#include "../ggml-ai65nl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <utility>

// AI6.5NL (GGML_TYPE_AI65NL) Ampere SM 8.0+ unquantized-activation decode kernel (default T = 1;
// optional T = 1..8 via GGML_CUDA_AI65NL_A16_MAXT=8 or GGML_CUDA_AI65NL_MMV_FEW=0).
// Uses zero-SMEM LUT (__ldg 8 KB read-only L1 or 1-register SHFL.IDX) + 64 KB L1 carveout +
// float4 LDG.E.128 Xrot loads + double-buffered cp.async.cg 128-bit slab loads (1,696 B/unit).

static std::atomic<uint64_t> g_ai65a16_fires[2] = { {0}, {0} }; // [0]=dense, [1]=id

uint64_t ggml_cuda_ai65a16_fire_count(int which) {
    if (which == 0) {
        return g_ai65a16_fires[0].load(std::memory_order_relaxed);
    }
    if (which == 1) {
        return g_ai65a16_fires[1].load(std::memory_order_relaxed);
    }
    return g_ai65a16_fires[0].load(std::memory_order_relaxed) +
           g_ai65a16_fires[1].load(std::memory_order_relaxed);
}

void ggml_cuda_ai65a16_fire_reset(void) {
    g_ai65a16_fires[0].store(0, std::memory_order_relaxed);
    g_ai65a16_fires[1].store(0, std::memory_order_relaxed);
}

static int ai65nl_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

static bool ai65nl_master_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL", 1) != 0;
    return on;
}

static bool ai65nl_decode_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL_DECODE", 1) != 0;
    return on;
}

static int ai65nl_a16_max_t() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AI65NL_A16_MAXT");
        if (e != nullptr && e[0] != '\0') {
            return std::max(0, std::min(8, std::atoi(e)));
        }
        // When Tensor-Core mmv-few is enabled (default=1), a16 handles T=1 (exact FP32 Xrot)
        // and mmv-few handles T=2..8 at HBM bandwidth via IMMA.16832.S8.S8.
        const bool mmv_few = ai65nl_env_int("GGML_CUDA_AI65NL_MMV_FEW", 1) != 0;
        return mmv_few ? 1 : 8;
    }();
    return v;
}

// 0 = __ldg 8 KB read-only L1/TEX cache (default for v1, 0 SMEM, 64 KB L1 fits K=8192 Xrot + LUT)
// 1 = 1-register SHFL.IDX (0 SMEM, 0 L1 footprint, 0 bank conflicts)
// 2 = legacy 8 KB SMEM LUT (for A/B comparison)
static int ai65nl_a16_lut_mode() {
    static const int v = std::max(0, std::min(2, ai65nl_env_int("GGML_CUDA_AI65NL_A16_LUT", 0)));
    return v;
}

// T=1 v2 zero-weight-SMEM + inline in-register WHT kernel (eliminates separate Xrot launch & weight SMEM).
// Set GGML_CUDA_AI65NL_T1_V2=0 to revert to legacy v1 rot + cp.async path for A/B.
static bool ai65nl_t1_v2_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL_T1_V2", 1) != 0;
    return on;
}

// T=1 v2 LUT mode:
//   0 = 4 KB uint16_t SMEM s_lut + 0x6400 FP16 magic (half s_lut traffic + 48 warps/SM!) [default]
//   1 = __ldg 8 KB read-only L1 (0 s_lut SMEM -> 48 warps/SM + 96 KB L1)
//   2 = branchless 1-register SHFL.IDX (0 s_lut SMEM, 0 L1 footprint, 0 branches)
//   3 = 8 KB half2 SMEM s_lut (32-bit LDS, 0 PRMT/HADD2, A/B vs mode 0)
static int ai65nl_t1_lut_mode() {
    static const int v = std::max(0, std::min(3, ai65nl_env_int("GGML_CUDA_AI65NL_T1_LUT", 0)));
    return v;
}

// T=1 v2 SLABS=2 for medium/large M (4096..32767, e.g. 8192x8192, 9216x2560): amortizes WHT + s_lut 2x.
static bool ai65nl_t1_slabs2_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL_T1_SLABS2", 1) != 0;
    return on;
}

// T=1 v2 fused gate+up+GLU kernel (eliminates 2nd launch, 2nd WHT, 2nd s_lut load, & intermediate write/read).
static bool ai65nl_t1_glu_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL_T1_GLU", 1) != 0;
    return on;
}

// T=1 v2 grouped dense projections sharing X (e.g. attn_qkv + attn_gate, attn_q + attn_k + attn_v).
static bool ai65nl_t1_group_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL_T1_GROUP", 1) != 0;
    return on;
}

// T=1 v8 single-launch inline-WHT -> INT8 dp4a.s32.s32 + high-KW full-slab kernels (default 1; =0 for exact FP32 A/B).
static bool ai65nl_t1_dp4a_on() {
    static const bool on = ai65nl_env_int("GGML_CUDA_AI65NL_T1_DP4A", 1) != 0;
    return on;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// 2048 x half2 (low=MAG45[m0], high=MAG45[m1], packed uint32_t, 8 KB).
static __device__ __align__(16) const uint32_t d_ai65_pair_lut_h2[2048] = AI65NL_PAIR_LUT_H2_INIT;

// 2048 x uint8x2 (low=MAG45[m0], high=MAG45[m1], packed uint16_t, 4 KB -> half the SMEM load traffic!).
static __device__ __align__(16) const uint16_t d_ai65_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

// 32 x (half lo | (half hi << 16)): lane l holds MAG45[l] (low) and [MAG45[32..44], BONUS11[0..10], 127x8] (high).
static __device__ __align__(16) const uint32_t d_ai65_rmag_h2[32] = {
    0x54603c00u, 0x54904200u, 0x54c04500u, 0x54f04700u,
    0x55204800u, 0x55604900u, 0x55a04a00u, 0x55e04b00u,
    0x56204c00u, 0x56704c80u, 0x56c04d00u, 0x57204d80u,
    0x57904e00u, 0x44004e80u, 0x49804f00u, 0x4cc04f80u,
    0x4ec05000u, 0x50605040u, 0x51605080u, 0x52e050c0u,
    0x53c05100u, 0x54b05140u, 0x55805180u, 0x569051e0u,
    0x57f05220u, 0x57f05260u, 0x57f052c0u, 0x57f05300u,
    0x57f05360u, 0x57f053a0u, 0x57f05400u, 0x57f05430u,
};

static __device__ __forceinline__ void ai65_cp_async16(void * smem, const void * gmem, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "}\n"
        :: "r"(dst_addr), "l"(gmem), "r"(pred ? 1 : 0));
#else
    if (pred) {
        *reinterpret_cast<uint4 *>(smem) = *reinterpret_cast<const uint4 *>(gmem);
    }
#endif
}

static __device__ __forceinline__ void ai65_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void ai65_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// -----------------------------------------------------------------------------
// In-warp / half-warp WHT rotation (matches ai65nl_rotate_n in ggml-ai65nl.h)
// -----------------------------------------------------------------------------

static __device__ __forceinline__ float4 ai65_load_f4(const float * p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

static __device__ __forceinline__ void ai65_store_f4(float * p, float4 v) {
    *reinterpret_cast<float4 *>(p) = v;
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_ai65nl_rot256(
        const float * __restrict__ X,
        float       * __restrict__ Xrot,
        int K,
        int T) {
    const int nblocks = K >> 8; // K / 256
    const int tid = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    const int tot_warps = T * nblocks;
    if (g_warp >= tot_warps) {
        return;
    }
    const int tok = g_warp / nblocks;
    const int blk = g_warp - tok * nblocks;
    const int64_t base = static_cast<int64_t>(tok) * K + static_cast<int64_t>(blk) * 256 + lane * 8;

    const float4 f0 = ai65_load_f4(X + base,     ALIGNED16);
    const float4 f1 = ai65_load_f4(X + base + 4, ALIGNED16);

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

    ai65_store_f4(Xrot + base,     make_float4(v[0], v[1], v[2], v[3]));
    ai65_store_f4(Xrot + base + 4, make_float4(v[4], v[5], v[6], v[7]));
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_ai65nl_rot128(
        const float * __restrict__ X,
        float       * __restrict__ Xrot,
        int K,
        int T) {
    const int nblocks = K >> 7; // K / 128
    const int tid = threadIdx.x;
    const int hw = tid >> 4;    // 16 threads per half-warp (128-pt block)
    const int hl = tid & 15;
    const int g_hw = blockIdx.x * (blockDim.x >> 4) + hw;
    const int tot_hw = T * nblocks;
    if (g_hw >= tot_hw) {
        return;
    }
    const int tok = g_hw / nblocks;
    const int blk = g_hw - tok * nblocks;
    const int64_t base = static_cast<int64_t>(tok) * K + static_cast<int64_t>(blk) * 128 + hl * 8;

    const float4 f0 = ai65_load_f4(X + base,     ALIGNED16);
    const float4 f1 = ai65_load_f4(X + base + 4, ALIGNED16);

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
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (hl & m) ? (o - v[q]) : (v[q] + o);
        }
    }

    ai65_store_f4(Xrot + base,     make_float4(v[0], v[1], v[2], v[3]));
    ai65_store_f4(Xrot + base + 4, make_float4(v[4], v[5], v[6], v[7]));
}

static void launch_ai65nl_rot(const float * X, float * Xrot, int K, int T, cudaStream_t stream) {
    if (T <= 0 || K <= 0) {
        return;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    if ((K & 255) == 0) {
        const int tot_warps = T * (K >> 8);
        // Fan out small T=1 rotations across SMs (1 warp/CTA when <= 82 warps).
        const int nthr   = (tot_warps <= 82) ? 32 : 256;
        const int w_cta  = nthr >> 5;
        const int blocks = (tot_warps + w_cta - 1) / w_cta;
        if (aligned16) {
            k_ai65nl_rot256<true><<<blocks, nthr, 0, stream>>>(X, Xrot, K, T);
        } else {
            k_ai65nl_rot256<false><<<blocks, nthr, 0, stream>>>(X, Xrot, K, T);
        }
    } else {
        const int tot_hw = T * (K >> 7);
        const int nthr   = (tot_hw <= 164) ? 32 : 256;
        const int hw_cta = nthr >> 4;
        const int blocks = (tot_hw + hw_cta - 1) / hw_cta;
        if (aligned16) {
            k_ai65nl_rot128<true><<<blocks, nthr, 0, stream>>>(X, Xrot, K, T);
        } else {
            k_ai65nl_rot128<false><<<blocks, nthr, 0, stream>>>(X, Xrot, K, T);
        }
    }
}

// -----------------------------------------------------------------------------
// Compile-time rolling 13-bit unpack + float4 Xrot dot over 32 pairs (16 quads)
// -----------------------------------------------------------------------------

template <int LUT_MODE>
static __device__ __forceinline__ float2 ai65nl_decode_pair_f2(
        uint32_t raw,
        const uint32_t * __restrict__ s_lut,
        uint32_t r_mag_h2) {
    const uint32_t u11 = raw & 0x7FFu;
    uint32_t mh2;
    if constexpr (LUT_MODE == 0) {
        mh2 = __ldg(d_ai65_pair_lut_h2 + u11);
    } else if constexpr (LUT_MODE == 1) {
        const uint32_t q = (u11 * 1457u) >> 16;
        const uint32_t r = u11 - q * 45u;
        uint32_t i0 = r;
        uint32_t i1 = q;
        if (__any_sync(0xffffffffu, q == 45u)) {
            if (q == 45u) {
                i0 = ((r < 11u) | (r == 22u)) ? 56u : (34u + r);
                i1 = (r < 11u) ? (45u + r) : 56u;
            }
        }
        const uint32_t w0 = __shfl_sync(0xffffffffu, r_mag_h2, static_cast<int>(i0));
        const uint32_t w1 = __shfl_sync(0xffffffffu, r_mag_h2, static_cast<int>(i1));
        const uint32_t h0 = (i0 & 32u) ? (w0 >> 16) : w0;
        const uint32_t h1 = (i1 & 32u) ? (w1 >> 16) : w1;
        mh2 = __byte_perm(h0, h1, 0x5410u);
    } else {
        mh2 = s_lut[u11];
    }
    const uint32_t sm = (raw & 0x1800u) * 0x00080010u;
    mh2 ^= (sm & 0x80008000u);
    __half2 h2;
    memcpy(&h2, &mh2, sizeof(h2));
    return __half22float2(h2);
}

template <int P>
static __device__ __forceinline__ uint32_t ai65nl_extract_raw13(
        const uint32_t * __restrict__ words_hm,
        uint32_t & w_cur) {
    constexpr int bit = P * 13;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    if constexpr (bo == 0) {
        return w_cur;
    } else if constexpr (bo <= 19) {
        return w_cur >> bo;
    } else {
        const uint32_t w_nxt = words_hm[(wi + 1) * 16];
        const uint32_t raw   = __funnelshift_r(w_cur, w_nxt, bo);
        w_cur = w_nxt;
        return raw;
    }
}

template <int Q, int MAX_T, bool USE_CNT, int LUT_MODE>
static __device__ __forceinline__ void ai65nl_half_quad_step(
        const uint32_t * __restrict__ words_hm,
        const uint32_t * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ Xrot_off,
        const int        (&x_offs)[MAX_T],
        const int cnt,
        uint32_t & w_cur,
        float (&acc)[MAX_T]) {
    const uint32_t raw0 = ai65nl_extract_raw13<2 * Q>(words_hm, w_cur);
    const float2 w01    = ai65nl_decode_pair_f2<LUT_MODE>(raw0, s_lut, r_mag_h2);
    const uint32_t raw1 = ai65nl_extract_raw13<2 * Q + 1>(words_hm, w_cur);
    const float2 w23    = ai65nl_decode_pair_f2<LUT_MODE>(raw1, s_lut, r_mag_h2);

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!USE_CNT || t < cnt) {
            const float4 xv = __ldg(reinterpret_cast<const float4 *>(Xrot_off + static_cast<int64_t>(x_offs[t]) + 4 * Q));
            acc[t] = __fmaf_rn(w01.x, xv.x, acc[t]);
            acc[t] = __fmaf_rn(w01.y, xv.y, acc[t]);
            acc[t] = __fmaf_rn(w23.x, xv.z, acc[t]);
            acc[t] = __fmaf_rn(w23.y, xv.w, acc[t]);
        }
    }
}

template <int MAX_T, bool USE_CNT, int LUT_MODE, size_t... Qs>
static __device__ __forceinline__ void ai65nl_half_quads(
        const uint32_t * __restrict__ words_hm,
        const uint32_t * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ Xrot_off,
        const int        (&x_offs)[MAX_T],
        const int cnt,
        uint32_t & w_cur,
        float (&acc)[MAX_T],
        std::index_sequence<Qs...>) {
    (ai65nl_half_quad_step<static_cast<int>(Qs), MAX_T, USE_CNT, LUT_MODE>(
        words_hm, s_lut, r_mag_h2, Xrot_off, x_offs, cnt, w_cur, acc), ...);
}

template <int MAX_T, bool USE_CNT, int LUT_MODE>
static __device__ __forceinline__ void ai65nl_half_dot(
        const uint32_t * __restrict__ words_hm,
        const uint32_t * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ Xrot,
        const int        (&x_offs)[MAX_T],
        const int        x_off,
        const int        cnt,
        const uint8_t  * __restrict__ unit_s,
        int              m,
        int              u_odd,
        float            (&total)[MAX_T]) {
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }

    const float * const Xrot_off = Xrot + x_off;
    uint32_t w_cur = words_hm[0];
    ai65nl_half_quads<MAX_T, USE_CNT, LUT_MODE>(
        words_hm, s_lut, r_mag_h2, Xrot_off, x_offs, cnt, w_cur, acc, std::make_index_sequence<16>{});

    const float dm = __half2float(reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664))[m]);
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!USE_CNT || t < cnt) {
            total[t] = __fmaf_rn(acc[t], dm, total[t]);
        }
    }
}

template <int WARPS, int T, int LUT_MODE>
static __global__ void __launch_bounds__(WARPS * 32, (T >= 5) ? 1 : 2) k_ai65nl_a16_dense(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ Xrot,
        float         * __restrict__ Y,
        int64_t ldy,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = (LUT_MODE == 2) ? 8192 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t * const s_lut     = reinterpret_cast<uint32_t *>(smem);
    uint8_t  * const ring_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;   // 0 or 1
    const int m    = lane & 15;   // row inside 16-row slab

    const uint32_t r_mag_h2 = (LUT_MODE == 1) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 512; i += WARPS * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_h2)[i];
        }
        __syncthreads();
    }

    const int slab = blockIdx.x;
    const int nk   = K >> 7; // units along K
    const uint8_t * const W_slab = W + static_cast<int64_t>(slab) * nk * UNIT_BYTES;

    int x_offs[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        x_offs[t] = t * K;
    }

    float total[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        total[t] = 0.0f;
    }

    const int u0 = warp;
    uint8_t * const warp_ring = ring_base + warp * (2 * UNIT_BYTES);

    auto load_unit = [&](int u, int stage) {
        uint8_t       * dst = warp_ring + stage * UNIT_BYTES;
        const uint8_t * src = W_slab + static_cast<int64_t>(u) * UNIT_BYTES;
#pragma unroll
        for (int i = lane; i < 106; i += 32) {
            ai65_cp_async16(dst + i * 16, src + i * 16, u < nk);
        }
        ai65_cp_async_commit();
    };

    if (u0 < nk) {
        load_unit(u0, 0);
    }

    int stage = 0;
    for (int u = u0; u < nk; u += WARPS) {
        const int u_next = u + WARPS;
        if (u_next < nk) {
            load_unit(u_next, stage ^ 1);
            ai65_cp_async_wait<1>();
        } else {
            ai65_cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t  * unit_s   = warp_ring + stage * UNIT_BYTES;
        const int        u_odd    = ((WARPS & 1) == 0) ? (warp & 1) : (u & 1);
        const uint32_t * words_hm = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0)) + h * (13 * 16) + m;

        ai65nl_half_dot<T, false, LUT_MODE>(
            words_hm, s_lut, r_mag_h2, Xrot, x_offs, u * 128 + h * 64, T, unit_s, m, u_odd, total);
        stage ^= 1;
    }

    ai65_cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(ring_base);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        red[((warp * 2 + h) * 16 + m) * T + t] = total[t];
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const int row_out = slab * 16 + lane;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS * 2; ++w) {
                sum += red[(w * 16 + lane) * T + t];
            }
            Y[static_cast<int64_t>(t) * ldy + row_out] = sum;
        }
    }
}

// Direct route-indexed MoE T=1 kernel: grid = (M/16, n_used) — ZERO wasted inactive-expert CTAs!
template <int WARPS, int LUT_MODE>
static __global__ void __launch_bounds__(WARPS * 32) k_ai65nl_a16_id_t1(
        const uint8_t * __restrict__ W,
        int64_t nb02,
        const char    * __restrict__ ids,
        int64_t ids_nb0,
        const float   * __restrict__ Xrot,
        float         * __restrict__ Y,
        int64_t ldy,
        int K,
        int ne11,
        int n_expert,
        bool zero_skipped) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = (LUT_MODE == 2) ? 8192 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t * const s_lut     = reinterpret_cast<uint32_t *>(smem);
    uint8_t  * const ring_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const int slab = blockIdx.x;
    const int route = blockIdx.y; // 0 .. n_used - 1
    const int eid = *reinterpret_cast<const int32_t *>(ids + static_cast<int64_t>(route) * ids_nb0);

    if (eid < 0 || eid >= n_expert) {
        if (zero_skipped && tid < 16) {
            Y[static_cast<int64_t>(route) * ldy + slab * 16 + tid] = 0.0f;
        }
        return;
    }

    const uint32_t r_mag_h2 = (LUT_MODE == 1) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 512; i += WARPS * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_h2)[i];
        }
        __syncthreads();
    }

    const int nk = K >> 7;
    const uint8_t * const W_slab = W + static_cast<int64_t>(eid) * nb02 + static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    const int x_offs[1] = { (ne11 == 1) ? 0 : (route * K) };
    float total[1] = { 0.0f };

    const int u0 = warp;
    uint8_t * const warp_ring = ring_base + warp * (2 * UNIT_BYTES);

    auto load_unit = [&](int u, int stage) {
        uint8_t       * dst = warp_ring + stage * UNIT_BYTES;
        const uint8_t * src = W_slab + static_cast<int64_t>(u) * UNIT_BYTES;
#pragma unroll
        for (int i = lane; i < 106; i += 32) {
            ai65_cp_async16(dst + i * 16, src + i * 16, u < nk);
        }
        ai65_cp_async_commit();
    };

    if (u0 < nk) {
        load_unit(u0, 0);
    }

    int stage = 0;
    for (int u = u0; u < nk; u += WARPS) {
        const int u_next = u + WARPS;
        if (u_next < nk) {
            load_unit(u_next, stage ^ 1);
            ai65_cp_async_wait<1>();
        } else {
            ai65_cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t  * unit_s   = warp_ring + stage * UNIT_BYTES;
        const int        u_odd    = ((WARPS & 1) == 0) ? (warp & 1) : (u & 1);
        const uint32_t * words_hm = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0)) + h * (13 * 16) + m;

        ai65nl_half_dot<1, false, LUT_MODE>(
            words_hm, s_lut, r_mag_h2, Xrot, x_offs, u * 128 + h * 64, 1, unit_s, m, u_odd, total);
        stage ^= 1;
    }

    ai65_cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(ring_base);
    red[(warp * 2 + h) * 16 + m] = total[0];
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS * 2; ++w) {
            sum += red[w * 16 + lane];
        }
        Y[static_cast<int64_t>(route) * ldy + slab * 16 + lane] = sum;
    }
}

static __device__ __forceinline__ void ai65_divmod_small(int r, int n_used, int & t, int & u) {
    t = 0;
    u = r;
    while (u >= n_used) {
        u -= n_used;
        ++t;
    }
}

// Multi-token fallback MoE a16 kernel (only used if GGML_CUDA_AI65NL_A16_MAXT > 1 or MMV_FEW=0).
template <int WARPS, int MAX_C, int LUT_MODE>
static __global__ void __launch_bounds__(WARPS * 32) k_ai65nl_a16_id(
        const uint8_t * __restrict__ W,
        int64_t nb02,
        const char    * __restrict__ ids,
        int64_t ids_nb0,
        int64_t ids_nb1,
        const float   * __restrict__ Xrot,
        float         * __restrict__ Y,
        int64_t ldy,
        int K,
        int n_used,
        int n_tok,
        int ne11,
        int n_expert) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = (LUT_MODE == 2) ? 8192 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t * const s_lut     = reinterpret_cast<uint32_t *>(smem);
    uint8_t  * const ring_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const int slab = blockIdx.x;
    const int e    = blockIdx.y;
    const int n_pairs = n_used * n_tok;

    __shared__ uint32_t s_mask[2];

    if (e == n_expert) {
        if (warp < 2) {
            const int r = tid;
            bool skip = false;
            if (r < n_pairs) {
                int t, u;
                ai65_divmod_small(r, n_used, t, u);
                const int eid = *reinterpret_cast<const int32_t *>(ids + u * ids_nb0 + t * ids_nb1);
                skip = (eid < 0 || eid >= n_expert);
            }
            const uint32_t bm = __ballot_sync(0xffffffffu, skip);
            if (lane == 0) {
                s_mask[warp] = bm;
            }
        }
        __syncthreads();
        uint64_t skip_mask = static_cast<uint64_t>(s_mask[0]) | (static_cast<uint64_t>(s_mask[1]) << 32);
        if (skip_mask == 0ULL) {
            return;
        }
        if (tid < 16) {
            const int row_out = slab * 16 + tid;
            while (skip_mask != 0ULL) {
                const int r = __ffsll(static_cast<long long>(skip_mask)) - 1;
                skip_mask &= (skip_mask - 1ULL);
                Y[static_cast<int64_t>(r) * ldy + row_out] = 0.0f;
            }
        }
        return;
    }

    if (warp < 2) {
        const int r = tid;
        bool match = false;
        if (r < n_pairs) {
            int t, u;
            ai65_divmod_small(r, n_used, t, u);
            const int eid = *reinterpret_cast<const int32_t *>(ids + u * ids_nb0 + t * ids_nb1);
            match = (eid == e);
        }
        const uint32_t bm = __ballot_sync(0xffffffffu, match);
        if (lane == 0) {
            s_mask[warp] = bm;
        }
    }
    __syncthreads();

    uint64_t mask = static_cast<uint64_t>(s_mask[0]) | (static_cast<uint64_t>(s_mask[1]) << 32);
    if (mask == 0ULL) {
        return;
    }

    __shared__ int s_ycols[MAX_C];

    const uint32_t r_mag_h2 = (LUT_MODE == 1) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 512; i += WARPS * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_h2)[i];
        }
        __syncthreads();
    }

    const int nk = K >> 7;
    const uint8_t * const W_slab = W + static_cast<int64_t>(e) * nb02 + static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    uint8_t * const warp_ring = ring_base + warp * (2 * UNIT_BYTES);
    const int u0 = warp;

    auto load_unit = [&](int u, int stage) {
        uint8_t       * dst = warp_ring + stage * UNIT_BYTES;
        const uint8_t * src = W_slab + static_cast<int64_t>(u) * UNIT_BYTES;
#pragma unroll
        for (int i = lane; i < 106; i += 32) {
            ai65_cp_async16(dst + i * 16, src + i * 16, u < nk);
        }
        ai65_cp_async_commit();
    };

    while (mask != 0ULL) {
        int cnt = 0;
        int x_offs[MAX_C];
#pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (mask != 0ULL) {
                const int r = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= (mask - 1ULL);
                int t, u;
                ai65_divmod_small(r, n_used, t, u);
                const int xslot = (ne11 == 1) ? t : (t * ne11 + u);
                x_offs[c] = xslot * K;
                if (tid == 0) {
                    s_ycols[c] = r;
                }
                ++cnt;
            } else {
                x_offs[c] = 0;
                if (tid == 0) {
                    s_ycols[c] = -1;
                }
            }
        }

        float total[MAX_C];
#pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            total[c] = 0.0f;
        }

        if (u0 < nk) {
            load_unit(u0, 0);
        }

        int stage = 0;
        for (int u = u0; u < nk; u += WARPS) {
            const int u_next = u + WARPS;
            if (u_next < nk) {
                load_unit(u_next, stage ^ 1);
                ai65_cp_async_wait<1>();
            } else {
                ai65_cp_async_wait<0>();
            }
            __syncwarp();

            const uint8_t  * unit_s   = warp_ring + stage * UNIT_BYTES;
            const int        u_odd    = ((WARPS & 1) == 0) ? (warp & 1) : (u & 1);
            const uint32_t * words_hm = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0)) + h * (13 * 16) + m;

            ai65nl_half_dot<MAX_C, MAX_C != 1, LUT_MODE>(
                words_hm, s_lut, r_mag_h2, Xrot, x_offs, u * 128 + h * 64, cnt, unit_s, m, u_odd, total);
            stage ^= 1;
        }

        ai65_cp_async_wait<0>();
        __syncthreads();

        float * const red = reinterpret_cast<float *>(ring_base);
#pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cnt) {
                red[((warp * 2 + h) * 16 + m) * MAX_C + c] = total[c];
            }
        }
        __syncthreads();

        if (warp == 0 && lane < 16) {
            const int row_out = slab * 16 + lane;
#pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS * 2; ++w) {
                        sum += red[(w * 16 + lane) * MAX_C + c];
                    }
                    Y[static_cast<int64_t>(s_ycols[c]) * ldy + row_out] = sum;
                }
            }
        }

        if (mask != 0ULL) {
            __syncthreads();
        }
    }
}

// =============================================================================
// T=1 v2 Zero-Weight-SMEM + Inline In-Register WHT Kernels (Dense Full/Half + MoE ID)
//   - Eliminates separate k_ai65nl_rot kernel launch AND global Xrot write/read
//   - Zero weight SMEM: direct coalesced ld.global.cg (L1-bypassing, 100% sector-coalesced)
//   - Inline 32-lane WHT256 (rb=256) / WHT128 (rb=128) in registers -> 1-4 KB s_x broadcast
//   - LUT_MODE 0: 8 KB SMEM s_lut (32-bit LDS, ~3 cyc/lookup, 0 64-bit addr math) [default]
//   - LUT_MODE 1: __ldg 8 KB read-only L1 (0 s_lut SMEM, 48 warps/SM, 96 KB L1)
//   - LUT_MODE 2: branchless 1-register SHFL.IDX (0 s_lut SMEM, 0 L1, 0 branches)
// =============================================================================

static __device__ __forceinline__ void ai65_cp_async16_ca(void * smem, const void * gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem));
#else
    *reinterpret_cast<uint4 *>(smem) = *reinterpret_cast<const uint4 *>(gmem);
#endif
}

template <int LUT_MODE>
static __host__ __device__ constexpr int ai65nl_t1_lut_bytes() {
    return (LUT_MODE == 0) ? 4096 : ((LUT_MODE == 3) ? 8192 : 0);
}

template <int KW, int LUT_MODE>
static __device__ __forceinline__ void ai65_load_slut(void * __restrict__ s_lut, int tid) {
    if constexpr (LUT_MODE == 0) {
        constexpr int N_VEC   = 256; // 4096 B / 16 B
        constexpr int N_ITERS = (N_VEC + KW * 32 - 1) / (KW * 32);
#pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            const int idx = it * (KW * 32) + tid;
            if ((N_VEC % (KW * 32) == 0) || idx < N_VEC) {
                ai65_cp_async16_ca(reinterpret_cast<uint4 *>(s_lut) + idx,
                                   reinterpret_cast<const uint4 *>(d_ai65_pair_lut_u16) + idx);
            }
        }
        ai65_cp_async_commit();
        ai65_cp_async_wait<0>();
        __syncthreads();
    } else if constexpr (LUT_MODE == 3) {
        constexpr int N_VEC   = 512; // 8192 B / 16 B
        constexpr int N_ITERS = (N_VEC + KW * 32 - 1) / (KW * 32);
#pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            const int idx = it * (KW * 32) + tid;
            if ((N_VEC % (KW * 32) == 0) || idx < N_VEC) {
                ai65_cp_async16_ca(reinterpret_cast<uint4 *>(s_lut) + idx,
                                   reinterpret_cast<const uint4 *>(d_ai65_pair_lut_h2) + idx);
            }
        }
        ai65_cp_async_commit();
        ai65_cp_async_wait<0>();
        __syncthreads();
    }
}

static __device__ __forceinline__ uint32_t ai65_ld_nc_na_u32(const uint32_t * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint16_t ai65_ld_nc_na_u16(const uint16_t * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.b16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

// Inline 256-point WHT (32 lanes x 8 floats = 256 floats) -> writes Xrot[0..255] to s_x_warp.
// Caller guarantees 16-byte alignment of X_blk (unaligned inputs fall back to v1).
static __device__ __forceinline__ void ai65_inline_wht256(
        const float * __restrict__ X_blk,
        float       * __restrict__ s_x_warp,
        int lane) {
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 8));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 8 + 4));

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

    *reinterpret_cast<float4 *>(s_x_warp + lane * 8)     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4 *>(s_x_warp + lane * 8 + 4) = make_float4(v[4], v[5], v[6], v[7]);
    __syncwarp();
}

// Inline 128-point WHT (32 lanes x 4 floats = 128 floats) -> writes Xrot[0..127] to s_x_warp.
// Exact bit-composition of Sylvester FWHT: local bits 0..1 on q=0..3, warp-shfl bits 2..6 on lane=0..31.
static __device__ __forceinline__ void ai65_inline_wht128(
        const float * __restrict__ X_blk,
        float       * __restrict__ s_x_warp,
        int lane) {
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 4));

    const uint32_t sw = ai4_dev_sign_bits[lane >> 3];
    const int sbase = (lane & 7) << 2;
    constexpr float nrm = 0.08838834764831845f; // 1 / sqrt(128)

    float v0 = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    float v1 = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    float v2 = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    float v3 = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);

    // Local 4-point butterfly (bits 0 and 1)
    { const float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { const float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { const float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { const float a = v1, b = v3; v1 = a + b; v3 = a - b; }

    // Warp 32-lane butterfly (bits 2..6)
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, m);
        const bool neg = (lane & m) != 0;
        v0 = neg ? (o0 - v0) : (v0 + o0);
        v1 = neg ? (o1 - v1) : (v1 + o1);
        v2 = neg ? (o2 - v2) : (v2 + o2);
        v3 = neg ? (o3 - v3) : (v3 + o3);
    }

    *reinterpret_cast<float4 *>(s_x_warp + lane * 4) = make_float4(v0, v1, v2, v3);
    __syncwarp();
}

template <int LUT_MODE>
static __device__ __forceinline__ float2 ai65nl_decode_pair_f2_v2(
        uint32_t raw,
        const void * __restrict__ s_lut,
        uint32_t r_mag_h2) {
    const uint32_t u11 = raw & 0x7FFu;
    uint32_t mh2;
    if constexpr (LUT_MODE == 0) {
        // 4 KB uint16_t SMEM LUT + exact 0x6400 (1024.0h) FP16 magic unpack (PRMT + HADD2, 0 I2F!).
        const uint32_t mu16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t *>(s_lut)[u11]);
        const uint32_t h2_bias = __byte_perm(mu16, 0x00006464u, 0x5140u);
        __half2 h2_b;
        memcpy(&h2_b, &h2_bias, sizeof(h2_b));
        const __half2 h2_m = __hsub2(h2_b, __halves2half2(__ushort_as_half(0x6400u), __ushort_as_half(0x6400u)));
        memcpy(&mh2, &h2_m, sizeof(mh2));
    } else if constexpr (LUT_MODE == 3) {
        mh2 = reinterpret_cast<const uint32_t *>(s_lut)[u11];
    } else if constexpr (LUT_MODE == 1) {
        mh2 = __ldg(d_ai65_pair_lut_h2 + u11);
    } else {
        // 100% branchless div45 + SHFL.IDX (0 SMEM, 0 L1, 0 branches)
        const uint32_t q = (u11 * 1457u) >> 16;
        const uint32_t r = u11 - q * 45u;
        const bool is_b  = (q == 45u);
        const bool lo_b  = (r < 11u);
        const uint32_t bi0 = (lo_b | (r == 22u)) ? 56u : (34u + r);
        const uint32_t bi1 = lo_b ? (45u + r) : 56u;
        const uint32_t i0  = is_b ? bi0 : r;
        const uint32_t i1  = is_b ? bi1 : q;
        const uint32_t w0  = __shfl_sync(0xffffffffu, r_mag_h2, static_cast<int>(i0));
        const uint32_t w1  = __shfl_sync(0xffffffffu, r_mag_h2, static_cast<int>(i1));
        const uint32_t h0  = (i0 & 32u) ? (w0 >> 16) : w0;
        const uint32_t h1  = (i1 & 32u) ? (w1 >> 16) : w1;
        mh2 = __byte_perm(h0, h1, 0x5410u);
    }
    const uint32_t sm = (raw & 0x1800u) * 0x00080010u;
    mh2 ^= (sm & 0x80008000u);
    __half2 h2;
    memcpy(&h2, &mh2, sizeof(h2));
    return __half22float2(h2);
}

template <int P, int NW>
static __device__ __forceinline__ uint32_t ai65nl_extract_reg13(const uint32_t (&w)[NW]) {
    constexpr int bit = P * 13;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    static_assert(wi < NW, "word index out of bounds");
    if constexpr (bo == 0) {
        return w[wi];
    } else if constexpr (bo <= 19) {
        return w[wi] >> bo;
    } else {
        static_assert(wi + 1 < NW, "next word index out of bounds");
        return __funnelshift_r(w[wi], w[wi + 1], bo);
    }
}

template <int Q, int NW, int LUT_MODE>
static __device__ __forceinline__ void ai65nl_reg_quad_step(
        const uint32_t (&w)[NW],
        const void     * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ sx_ptr,
        float & acc) {
    const uint32_t raw0 = ai65nl_extract_reg13<2 * Q,     NW>(w);
    const float2   w01  = ai65nl_decode_pair_f2_v2<LUT_MODE>(raw0, s_lut, r_mag_h2);
    const uint32_t raw1 = ai65nl_extract_reg13<2 * Q + 1, NW>(w);
    const float2   w23  = ai65nl_decode_pair_f2_v2<LUT_MODE>(raw1, s_lut, r_mag_h2);
    const float4   xv   = *reinterpret_cast<const float4 *>(sx_ptr + 4 * Q);
    acc = __fmaf_rn(w01.x, xv.x, acc);
    acc = __fmaf_rn(w01.y, xv.y, acc);
    acc = __fmaf_rn(w23.x, xv.z, acc);
    acc = __fmaf_rn(w23.y, xv.w, acc);
}

template <int NW, int LUT_MODE, size_t... Qs>
static __device__ __forceinline__ void ai65nl_reg_quads(
        const uint32_t (&w)[NW],
        const void     * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ sx_ptr,
        float & acc,
        std::index_sequence<Qs...>) {
    (ai65nl_reg_quad_step<static_cast<int>(Qs), NW, LUT_MODE>(w, s_lut, r_mag_h2, sx_ptr, acc), ...);
}

// Full-slab (16 rows x 128 K) direct zero-weight-SMEM dot for one mirrored 1,696-B unit (100% 64B-aligned words!).
template <int LUT_MODE>
static __device__ __forceinline__ float ai65nl_unit_dot_full_direct(
        const uint8_t  * __restrict__ unit_ptr,
        const void     * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ s_x_unit,
        int h,
        int m,
        int unit_odd) {
    const uint16_t d_bits = ai65_ld_nc_na_u16(reinterpret_cast<const uint16_t *>(unit_ptr + (unit_odd ? 0 : 1664)) + m);
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + (unit_odd ? 32 : 0)) + h * (13 * 16) + m;

    uint32_t w[13];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = ai65_ld_nc_na_u32(words_hm + i * 16);
    }

    float acc = 0.0f;
    ai65nl_reg_quads<13, LUT_MODE>(w, s_lut, r_mag_h2, s_x_unit + h * 64, acc, std::make_index_sequence<16>{});
    return acc * __half2float(__ushort_as_half(d_bits));
}

// Half-slab (8 rows x 128 K) direct zero-weight-SMEM dot for one mirrored 1,696-B unit.
template <int LUT_MODE>
static __device__ __forceinline__ float ai65nl_unit_dot_half_direct(
        const uint8_t  * __restrict__ unit_ptr,
        const void     * __restrict__ s_lut,
        uint32_t r_mag_h2,
        const float    * __restrict__ s_x_unit,
        int q,
        int m,
        int unit_odd) {
    const int h    = q >> 1;
    const int hi_q = q & 1;

    const uint16_t d_bits = ai65_ld_nc_na_u16(reinterpret_cast<const uint16_t *>(unit_ptr + (unit_odd ? 0 : 1664)) + m);
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + (unit_odd ? 32 : 0)) + (h * 13 + hi_q * 6) * 16 + m;

    uint32_t w[7];
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        w[i] = ai65_ld_nc_na_u32(words_hm + i * 16);
    }

    const uint32_t sh = static_cast<uint32_t>(hi_q << 4);
    w[0] = __funnelshift_r(w[0], w[1], sh);
    w[1] = __funnelshift_r(w[1], w[2], sh);
    w[2] = __funnelshift_r(w[2], w[3], sh);
    w[3] = __funnelshift_r(w[3], w[4], sh);
    w[4] = __funnelshift_r(w[4], w[5], sh);
    w[5] = __funnelshift_r(w[5], w[6], sh);
    w[6] = __funnelshift_r(w[6], 0u,   sh);

    float acc = 0.0f;
    ai65nl_reg_quads<7, LUT_MODE>(w, s_lut, r_mag_h2, s_x_unit + q * 32, acc, std::make_index_sequence<8>{});
    return acc * __half2float(__ushort_as_half(d_bits));
}

static __device__ __forceinline__ float ai65nl_apply_glu_single(
        float g, float u, enum ggml_glu_op glu_op, float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return u * ggml_cuda_op_silu_single(g);
        case GGML_GLU_OP_GEGLU:        return u * ggml_cuda_op_gelu_single(g);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(g, u);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(g, u, glu_limit);
        default:                       return u * g;
    }
}

template <int KW>
static __host__ __device__ constexpr int ai65nl_t1_minb() {
    return (KW == 8) ? 4 : ((KW == 5) ? 6 : 8);
}

// Dense T=1 Full-Slab kernel (SLABS=1/2 for M=4096..32767; SLABS=4 for huge M >= 32768 e.g. lm_head).
template <int KW, int RB, int SLABS, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, (LUT_MODE == 1 && SLABS >= 2 && KW == 4) ? 6 : ai65nl_t1_minb<KW>()) k_ai65nl_t1_dense_full(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int nslabs,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int slab0 = static_cast<int>(blockIdx.x) * SLABS;
    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_bytes = static_cast<int64_t>(nk) * UNIT_BYTES;
    float * const s_x_warp = s_x_base + warp * RB;

    float total[SLABS];
#pragma unroll
    for (int s = 0; s < SLABS; ++s) {
        total[s] = 0.0f;
    }

    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X + static_cast<int64_t>(b) * 256, s_x_warp, lane);
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                if (SLABS == 1 || (slab0 + s) < nslabs) {
                    const uint8_t * const W_u = W + static_cast<int64_t>(slab0 + s) * slab_bytes +
                                                static_cast<int64_t>(b) * (2 * UNIT_BYTES);
                    total[s] += ai65nl_unit_dot_full_direct<LUT_MODE>(W_u,              s_lut, r_mag_h2, s_x_warp,       h, m, 0);
                    total[s] += ai65nl_unit_dot_full_direct<LUT_MODE>(W_u + UNIT_BYTES, s_lut, r_mag_h2, s_x_warp + 128, h, m, 1);
                }
            }
        } else {
            ai65_inline_wht128(X + static_cast<int64_t>(b) * 128, s_x_warp, lane);
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                if (SLABS == 1 || (slab0 + s) < nslabs) {
                    const uint8_t * const W_u = W + static_cast<int64_t>(slab0 + s) * slab_bytes +
                                                static_cast<int64_t>(b) * UNIT_BYTES;
                    total[s] += ai65nl_unit_dot_full_direct<LUT_MODE>(W_u, s_lut, r_mag_h2, s_x_warp, h, m, b & 1);
                }
            }
        }
    }

#pragma unroll
    for (int s = 0; s < SLABS; ++s) {
        total[s] += __shfl_xor_sync(0xffffffffu, total[s], 16);
    }
    __syncthreads();

    if (h == 0) {
#pragma unroll
        for (int s = 0; s < SLABS; ++s) {
            s_x_base[(warp * SLABS + s) * 16 + m] = total[s];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
#pragma unroll
        for (int s = 0; s < SLABS; ++s) {
            if (SLABS == 1 || (slab0 + s) < nslabs) {
                float sum = s_x_base[s * 16 + lane];
#pragma unroll
                for (int w = 1; w < KW; ++w) {
                    sum += s_x_base[(w * SLABS + s) * 16 + lane];
                }
                Y[(slab0 + s) * 16 + lane] = sum;
            }
        }
    }
}

// Dense T=1 Half-Slab kernel (8 rows/CTA -> 2x CTA count on small/medium M < 4096 e.g. 2304x2304, 2560x*).
template <int KW, int RB, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_minb<KW>()) k_ai65nl_t1_dense_half(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q    = lane >> 3;
    const int m_in = lane & 7;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int slab   = static_cast<int>(blockIdx.x) >> 1;
    const int r_base = (static_cast<int>(blockIdx.x) & 1) * 8;
    const int m      = r_base + m_in;
    const int nk     = K >> 7;
    const int n_rot  = (RB == 256) ? (K >> 8) : nk;
    const uint8_t * const W_slab = W + static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    float * const s_x_warp = s_x_base + warp * RB;

    float total = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X + static_cast<int64_t>(b) * 256, s_x_warp, lane);
            const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            total += ai65nl_unit_dot_half_direct<LUT_MODE>(W_u,              s_lut, r_mag_h2, s_x_warp,       q, m, 0);
            total += ai65nl_unit_dot_half_direct<LUT_MODE>(W_u + UNIT_BYTES, s_lut, r_mag_h2, s_x_warp + 128, q, m, 1);
        } else {
            ai65_inline_wht128(X + static_cast<int64_t>(b) * 128, s_x_warp, lane);
            const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * UNIT_BYTES;
            total += ai65nl_unit_dot_half_direct<LUT_MODE>(W_u, s_lut, r_mag_h2, s_x_warp, q, m, b & 1);
        }
    }

    total += __shfl_xor_sync(0xffffffffu, total, 8);
    total += __shfl_xor_sync(0xffffffffu, total, 16);
    __syncthreads();

    if (q == 0) {
        s_x_base[warp * 8 + m_in] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float sum = s_x_base[lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sum += s_x_base[w * 8 + lane];
        }
        Y[slab * 16 + r_base + lane] = sum;
    }
}

// Fused Dense T=1 Gate + Up + GLU Full-Slab kernel (reuses inline WHT & s_lut across gate + up!).
// Processes 1 slab of BOTH W_gate and W_up per CTA (= 2 slabs/CTA -> 2x WHT & 2x s_lut amortization, 0 spills!).
template <int KW, int RB, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_minb<KW>()) k_ai65nl_t1_dense_glu_full(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int K,
        enum ggml_glu_op glu_op,
        float glu_limit) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int slab  = static_cast<int>(blockIdx.x);
    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_off = static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    float * const s_x_warp = s_x_base + warp * RB;

    float tot_g = 0.0f, tot_u = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X + static_cast<int64_t>(b) * 256, s_x_warp, lane);
            const int64_t off0 = slab_off + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            // Single sequential loop over (u2, gate/up) so only ONE unit_dot (13 weight regs) is inlined -> STACK:0!
#pragma unroll 1
            for (int step = 0; step < 4; ++step) {
                const int u2 = step >> 1;
                const int gu = step & 1;
                const uint8_t * const W_cur = (gu == 0) ? W_gate : W_up;
                const float v = ai65nl_unit_dot_full_direct<LUT_MODE>(
                        W_cur + off0 + u2 * UNIT_BYTES, s_lut, r_mag_h2, s_x_warp + u2 * 128, h, m, u2);
                if (gu == 0) {
                    tot_g += v;
                } else {
                    tot_u += v;
                }
            }
        } else {
            ai65_inline_wht128(X + static_cast<int64_t>(b) * 128, s_x_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * UNIT_BYTES;
#pragma unroll 1
            for (int gu = 0; gu < 2; ++gu) {
                const uint8_t * const W_cur = (gu == 0) ? W_gate : W_up;
                const float v = ai65nl_unit_dot_full_direct<LUT_MODE>(
                        W_cur + off, s_lut, r_mag_h2, s_x_warp, h, m, b & 1);
                if (gu == 0) {
                    tot_g += v;
                } else {
                    tot_u += v;
                }
            }
        }
    }

    tot_g += __shfl_xor_sync(0xffffffffu, tot_g, 16);
    tot_u += __shfl_xor_sync(0xffffffffu, tot_u, 16);
    __syncthreads();

    if (h == 0) {
        s_x_base[(warp * 2 + 0) * 16 + m] = tot_g;
        s_x_base[(warp * 2 + 1) * 16 + m] = tot_u;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sg = s_x_base[lane];
        float su = s_x_base[16 + lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sg += s_x_base[(w * 2 + 0) * 16 + lane];
            su += s_x_base[(w * 2 + 1) * 16 + lane];
        }
        Y[slab * 16 + lane] = ai65nl_apply_glu_single(sg, su, glu_op, glu_limit);
    }
}

// Fused Dense T=1 Gate + Up + GLU Half-Slab kernel (for M < 4096).
template <int KW, int RB, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_minb<KW>()) k_ai65nl_t1_dense_glu_half(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int K,
        enum ggml_glu_op glu_op,
        float glu_limit) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q    = lane >> 3;
    const int m_in = lane & 7;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int slab   = static_cast<int>(blockIdx.x) >> 1;
    const int r_base = (static_cast<int>(blockIdx.x) & 1) * 8;
    const int m      = r_base + m_in;
    const int nk     = K >> 7;
    const int n_rot  = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_off = static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    float * const s_x_warp = s_x_base + warp * RB;

    float tot_g = 0.0f, tot_u = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X + static_cast<int64_t>(b) * 256, s_x_warp, lane);
            const int64_t off0 = slab_off + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
#pragma unroll 1
            for (int u2 = 0; u2 < 2; ++u2) {
                const int64_t off = off0 + u2 * UNIT_BYTES;
                const float * const sx_u = s_x_warp + u2 * 128;
                tot_g += ai65nl_unit_dot_half_direct<LUT_MODE>(W_gate + off, s_lut, r_mag_h2, sx_u, q, m, u2);
                tot_u += ai65nl_unit_dot_half_direct<LUT_MODE>(W_up   + off, s_lut, r_mag_h2, sx_u, q, m, u2);
            }
        } else {
            ai65_inline_wht128(X + static_cast<int64_t>(b) * 128, s_x_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * UNIT_BYTES;
#pragma unroll 1
            for (int gu = 0; gu < 2; ++gu) {
                const uint8_t * const W_cur = (gu == 0) ? W_gate : W_up;
                const float v = ai65nl_unit_dot_half_direct<LUT_MODE>(W_cur + off, s_lut, r_mag_h2, s_x_warp, q, m, b & 1);
                if (gu == 0) tot_g += v;
                else         tot_u += v;
            }
        }
    }

    tot_g += __shfl_xor_sync(0xffffffffu, tot_g, 8);
    tot_g += __shfl_xor_sync(0xffffffffu, tot_g, 16);
    tot_u += __shfl_xor_sync(0xffffffffu, tot_u, 8);
    tot_u += __shfl_xor_sync(0xffffffffu, tot_u, 16);
    __syncthreads();

    if (q == 0) {
        s_x_base[(warp * 2 + 0) * 8 + m_in] = tot_g;
        s_x_base[(warp * 2 + 1) * 8 + m_in] = tot_u;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float sg = s_x_base[lane];
        float su = s_x_base[8 + lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sg += s_x_base[(w * 2 + 0) * 8 + lane];
            su += s_x_base[(w * 2 + 1) * 8 + lane];
        }
        Y[slab * 16 + r_base + lane] = ai65nl_apply_glu_single(sg, su, glu_op, glu_limit);
    }
}

// MoE T=1 Direct route-indexed kernel: grid = (M/16, n_used), zero weight SMEM + inline WHT.
template <int KW, int RB, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_minb<KW>()) k_ai65nl_t1_id(
        const uint8_t * __restrict__ W,
        int64_t nb02,
        const char    * __restrict__ ids,
        int64_t ids_nb0,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int64_t ldy,
        int K,
        int ne11,
        int n_expert,
        bool zero_skipped) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid   = threadIdx.x;
    const int slab  = static_cast<int>(blockIdx.x);
    const int route = static_cast<int>(blockIdx.y);
    const int eid   = *reinterpret_cast<const int32_t *>(ids + static_cast<int64_t>(route) * ids_nb0);

    if (eid < 0 || eid >= n_expert) {
        if (zero_skipped && tid < 16) {
            Y[static_cast<int64_t>(route) * ldy + slab * 16 + tid] = 0.0f;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const uint8_t * const W_slab = W + static_cast<int64_t>(eid) * nb02 + static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    const float   * const X_row  = X + ((ne11 == 1) ? 0 : static_cast<int64_t>(route) * K);
    float * const s_x_warp = s_x_base + warp * RB;

    float total = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X_row + static_cast<int64_t>(b) * 256, s_x_warp, lane);
            const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            total += ai65nl_unit_dot_full_direct<LUT_MODE>(W_u,              s_lut, r_mag_h2, s_x_warp,       h, m, 0);
            total += ai65nl_unit_dot_full_direct<LUT_MODE>(W_u + UNIT_BYTES, s_lut, r_mag_h2, s_x_warp + 128, h, m, 1);
        } else {
            ai65_inline_wht128(X_row + static_cast<int64_t>(b) * 128, s_x_warp, lane);
            const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * UNIT_BYTES;
            total += ai65nl_unit_dot_full_direct<LUT_MODE>(W_u, s_lut, r_mag_h2, s_x_warp, h, m, b & 1);
        }
    }

    total += __shfl_xor_sync(0xffffffffu, total, 16);
    __syncthreads();

    if (h == 0) {
        s_x_base[warp * 16 + m] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = s_x_base[lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sum += s_x_base[w * 16 + lane];
        }
        Y[static_cast<int64_t>(route) * ldy + slab * 16 + lane] = sum;
    }
}

struct ai65nl_t1_grp_desc {
    const uint8_t * W[4];
    float         * Y[4];
    int             slab_end[4];
    int             n_grp;
};

// Grouped Dense T=1 Full-Slab kernel (up to 4 projections sharing identical X, e.g. attn_qkv+gate or q+k+v).
template <int KW, int RB, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_minb<KW>()) k_ai65nl_t1_dense_group_full(
        ai65nl_t1_grp_desc desc,
        const float * __restrict__ X,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int gslab = static_cast<int>(blockIdx.x);
    const uint8_t * W = desc.W[0];
    float         * Y = desc.Y[0];
    int prev_end = 0;
    if (desc.n_grp > 1 && gslab >= desc.slab_end[0]) { W = desc.W[1]; Y = desc.Y[1]; prev_end = desc.slab_end[0]; }
    if (desc.n_grp > 2 && gslab >= desc.slab_end[1]) { W = desc.W[2]; Y = desc.Y[2]; prev_end = desc.slab_end[1]; }
    if (desc.n_grp > 3 && gslab >= desc.slab_end[2]) { W = desc.W[3]; Y = desc.Y[3]; prev_end = desc.slab_end[2]; }
    const int local_slab = gslab - prev_end;

    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_off = static_cast<int64_t>(local_slab) * nk * UNIT_BYTES;
    float * const s_x_warp = s_x_base + warp * RB;

    float total = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X + static_cast<int64_t>(b) * 256, s_x_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            total += ai65nl_unit_dot_full_direct<LUT_MODE>(W + off,              s_lut, r_mag_h2, s_x_warp,       h, m, 0);
            total += ai65nl_unit_dot_full_direct<LUT_MODE>(W + off + UNIT_BYTES, s_lut, r_mag_h2, s_x_warp + 128, h, m, 1);
        } else {
            ai65_inline_wht128(X + static_cast<int64_t>(b) * 128, s_x_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * UNIT_BYTES;
            total += ai65nl_unit_dot_full_direct<LUT_MODE>(W + off, s_lut, r_mag_h2, s_x_warp, h, m, b & 1);
        }
    }

    total += __shfl_xor_sync(0xffffffffu, total, 16);
    __syncthreads();

    if (h == 0) {
        s_x_base[warp * 16 + m] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = s_x_base[lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sum += s_x_base[w * 16 + lane];
        }
        Y[local_slab * 16 + lane] = sum;
    }
}

// Grouped Dense T=1 Half-Slab kernel (when total_slabs < 256).
template <int KW, int RB, int LUT_MODE>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_minb<KW>()) k_ai65nl_t1_dense_group_half(
        ai65nl_t1_grp_desc desc,
        const float * __restrict__ X,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = ai65nl_t1_lut_bytes<LUT_MODE>();

    extern __shared__ __align__(16) uint8_t smem[];
    void  * const s_lut    = smem;
    float * const s_x_base = reinterpret_cast<float *>(smem + LUT_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q    = lane >> 3;
    const int m_in = lane & 7;

    const uint32_t r_mag_h2 = (LUT_MODE == 2) ? __ldg(d_ai65_rmag_h2 + lane) : 0u;
    ai65_load_slut<KW, LUT_MODE>(s_lut, tid);

    const int gslab  = static_cast<int>(blockIdx.x) >> 1;
    const int r_base = (static_cast<int>(blockIdx.x) & 1) * 8;
    const int m      = r_base + m_in;

    const uint8_t * W = desc.W[0];
    float         * Y = desc.Y[0];
    int prev_end = 0;
    if (desc.n_grp > 1 && gslab >= desc.slab_end[0]) { W = desc.W[1]; Y = desc.Y[1]; prev_end = desc.slab_end[0]; }
    if (desc.n_grp > 2 && gslab >= desc.slab_end[1]) { W = desc.W[2]; Y = desc.Y[2]; prev_end = desc.slab_end[1]; }
    if (desc.n_grp > 3 && gslab >= desc.slab_end[2]) { W = desc.W[3]; Y = desc.Y[3]; prev_end = desc.slab_end[2]; }
    const int local_slab = gslab - prev_end;

    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_off = static_cast<int64_t>(local_slab) * nk * UNIT_BYTES;
    float * const s_x_warp = s_x_base + warp * RB;

    float total = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            ai65_inline_wht256(X + static_cast<int64_t>(b) * 256, s_x_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            total += ai65nl_unit_dot_half_direct<LUT_MODE>(W + off,              s_lut, r_mag_h2, s_x_warp,       q, m, 0);
            total += ai65nl_unit_dot_half_direct<LUT_MODE>(W + off + UNIT_BYTES, s_lut, r_mag_h2, s_x_warp + 128, q, m, 1);
        } else {
            ai65_inline_wht128(X + static_cast<int64_t>(b) * 128, s_x_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * UNIT_BYTES;
            total += ai65nl_unit_dot_half_direct<LUT_MODE>(W + off, s_lut, r_mag_h2, s_x_warp, q, m, b & 1);
        }
    }

    total += __shfl_xor_sync(0xffffffffu, total, 8);
    total += __shfl_xor_sync(0xffffffffu, total, 16);
    __syncthreads();

    if (q == 0) {
        s_x_base[warp * 8 + m_in] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float sum = s_x_base[lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sum += s_x_base[w * 8 + lane];
        }
        Y[local_slab * 16 + r_base + lane] = sum;
    }
}

// Collision-free, multi-GPU-safe per-instantiation carveout initializer.
static void ai65nl_t1_set_carveout_once(
        std::atomic<uint32_t> & dev_mask, int device, const void * fn, int carveout) {
    const uint32_t bit = 1u << (static_cast<unsigned>(device) & 31u);
    if ((dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
        cudaGetLastError();
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

// =============================================================================
// T=1 v8 Single-Launch Inline-WHT -> INT8 dp4a.s32.s32 + High-KW Full-Slab Engine
//   - Single kernel launch (0 separate rot launch, 0 global Xrot, 0 atomicAdd)
//   - Inline WHT256/128 -> symmetric per-128 INT8 s_xq (4x smaller SMEM: 256/128 B/warp)
//   - 4x LDS.128 loads xq[0..15] ONCE into regs (reused across SLABS & gate+up in GLU)
//   - 26-bit quad extract + 4 KB s_lut_u16 + 16x IDP4A.S8.S8 (~45% fewer insns vs FP32!)
//   - High-KW full slabs (KW up to 16) saturate 82 SMs on M < 4096 with 0 half-slab word-6 waste
//   - Mirrored 1,696 B (6.625 bpw) layout: 100% 64B-aligned weight words on every unit
// =============================================================================

static __device__ __forceinline__ uint32_t ai65_q8_pack4(
        float a, float b, float c, float d, float inv_s) {
    const int q0 = max(-127, min(127, __float2int_rn(a * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(b * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(c * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(d * inv_s)));
    return  (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
           ((static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)))) << 8) |
           ((static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)))) << 16) |
           ((static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)))) << 24);
}

// Inline 256-point WHT -> two per-128 INT8 vectors in s_xq_warp[0..255] + returns (dx0, dx1) in regs.
static __device__ __forceinline__ float2 ai65_inline_wht256_q8(
        const float * __restrict__ X_blk,
        uint8_t     * __restrict__ s_xq_warp,
        int lane) {
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 8));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 8 + 4));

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

    // Independent 16-lane half-warp amax: lanes 0..15 -> unit 2b, lanes 16..31 -> unit 2b+1.
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    const float dx    = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const uint32_t q0 = ai65_q8_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t q1 = ai65_q8_pack4(v[4], v[5], v[6], v[7], inv_s);
    *reinterpret_cast<uint2 *>(s_xq_warp + lane * 8) = make_uint2(q0, q1);
    __syncwarp();

    const float dx0 = __shfl_sync(0xffffffffu, dx, 0);
    const float dx1 = __shfl_sync(0xffffffffu, dx, 16);
    return make_float2(dx0, dx1);
}

// Inline 128-point WHT -> per-128 INT8 vector in s_xq_warp[0..127] + returns dx in regs.
static __device__ __forceinline__ float ai65_inline_wht128_q8(
        const float * __restrict__ X_blk,
        uint8_t     * __restrict__ s_xq_warp,
        int lane) {
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 4));

    const uint32_t sw = ai4_dev_sign_bits[lane >> 3];
    const int sbase = (lane & 7) << 2;
    constexpr float nrm = 0.08838834764831845f;

    float v0 = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    float v1 = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    float v2 = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    float v3 = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);

    { const float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { const float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { const float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { const float a = v1, b = v3; v1 = a + b; v3 = a - b; }

#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, m);
        const bool neg = (lane & m) != 0;
        v0 = neg ? (o0 - v0) : (v0 + o0);
        v1 = neg ? (o1 - v1) : (v1 + o1);
        v2 = neg ? (o2 - v2) : (v2 + o2);
        v3 = neg ? (o3 - v3) : (v3 + o3);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

    const float dx    = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    reinterpret_cast<uint32_t *>(s_xq_warp)[lane] = ai65_q8_pack4(v0, v1, v2, v3, inv_s);
    __syncwarp();
    return dx;
}

static __device__ __forceinline__ void ai65_load_xq64(
        const uint8_t * __restrict__ s_xq_unit,
        int h,
        uint32_t (&xq)[16]) {
    const uint4 * const p = reinterpret_cast<const uint4 *>(s_xq_unit + h * 64);
    const uint4 v0 = p[0];
    const uint4 v1 = p[1];
    const uint4 v2 = p[2];
    const uint4 v3 = p[3];
    xq[ 0] = v0.x; xq[ 1] = v0.y; xq[ 2] = v0.z; xq[ 3] = v0.w;
    xq[ 4] = v1.x; xq[ 5] = v1.y; xq[ 6] = v1.z; xq[ 7] = v1.w;
    xq[ 8] = v2.x; xq[ 9] = v2.y; xq[10] = v2.z; xq[11] = v2.w;
    xq[12] = v3.x; xq[13] = v3.y; xq[14] = v3.z; xq[15] = v3.w;
}

template <int Q>
static __device__ __forceinline__ uint32_t ai65nl_extract_reg26(const uint32_t (&w)[13]) {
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

template <int Q>
static __device__ __forceinline__ void ai65nl_dp4a_quad_step(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        int & acc_i) {
    const uint32_t bits26 = ai65nl_extract_reg26<Q>(w);
    const uint32_t p01    = static_cast<uint32_t>(s_lut_u16[bits26 & 0x7FFu]);
    const uint32_t p23    = static_cast<uint32_t>(s_lut_u16[(bits26 >> 13) & 0x7FFu]);
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    const uint32_t s4     = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4   = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t w0123  = (p0123 ^ (add4 * 255u)) + add4;
    acc_i = ggml_cuda_dp4a(static_cast<int>(w0123), static_cast<int>(xq[Q]), acc_i);
}

template <size_t... Qs>
static __device__ __forceinline__ void ai65nl_dp4a_quads(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        int & acc_i,
        std::index_sequence<Qs...>) {
    (ai65nl_dp4a_quad_step<static_cast<int>(Qs)>(w, s_lut_u16, xq, acc_i), ...);
}

// PARITY: 0 = compile-time even unit ([words|d]), 1 = compile-time odd ([d|words]), -1 = runtime unit_odd.
template <int PARITY>
static __device__ __forceinline__ float ai65nl_unit_dot_dp4a(
        const uint8_t  * __restrict__ unit_ptr,
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        float dx,
        int h,
        int m,
        int unit_odd) {
    const size_t d_off = (PARITY == 0) ? 1664u : ((PARITY == 1) ? 0u  : (unit_odd ? 0u  : 1664u));
    const size_t w_off = (PARITY == 0) ? 0u    : ((PARITY == 1) ? 32u : (unit_odd ? 32u : 0u));

    const uint16_t d_bits = ai65_ld_nc_na_u16(reinterpret_cast<const uint16_t *>(unit_ptr + d_off) + m);
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + w_off) + h * (13 * 16) + m;

    uint32_t w[13];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = ai65_ld_nc_na_u32(words_hm + i * 16);
    }

    int acc_i = 0;
    ai65nl_dp4a_quads(w, s_lut_u16, xq, acc_i, std::make_index_sequence<16>{});
    return __int2float_rn(acc_i) * (__half2float(__ushort_as_half(d_bits)) * dx);
}

template <int KW>
static __host__ __device__ constexpr int ai65nl_t1_dp4a_minb() {
    if constexpr (KW == 3)  return 10;
    if constexpr (KW == 4)  return 8;
    if constexpr (KW == 5)  return 6;
    if constexpr (KW == 8)  return 4;
    if constexpr (KW == 9)  return 3;
    if constexpr (KW == 10) return 3;
    if constexpr (KW == 12) return 2;
    return 2; // KW == 16
}

// Dense T=1 v8 dp4a Full-Slab kernel (SLABS=1 for general M; SLABS=4 for huge M >= 32768 e.g. lm_head).
template <int KW, int RB, int SLABS>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_dp4a_minb<KW>()) k_ai65nl_t1_dp4a_full(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int nslabs,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = 4096;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const s_xq_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    ai65_load_slut<KW, 0>(s_lut_u16, tid);

    const int slab0 = static_cast<int>(blockIdx.x) * SLABS;
    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_bytes = static_cast<int64_t>(nk) * UNIT_BYTES;
    uint8_t * const s_xq_warp = s_xq_base + warp * RB;

    float total[SLABS];
#pragma unroll
    for (int s = 0; s < SLABS; ++s) {
        total[s] = 0.0f;
    }

    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            const float2 dxs = ai65_inline_wht256_q8(X + static_cast<int64_t>(b) * 256, s_xq_warp, lane);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                if (SLABS == 1 || (slab0 + s) < nslabs) {
                    const uint8_t * const W_u = W + static_cast<int64_t>(slab0 + s) * slab_bytes +
                                                static_cast<int64_t>(b) * (2 * UNIT_BYTES);
                    total[s] += ai65nl_unit_dot_dp4a<0>(W_u, s_lut_u16, xq, dxs.x, h, m, 0);
                }
            }
            ai65_load_xq64(s_xq_warp + 128, h, xq);
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                if (SLABS == 1 || (slab0 + s) < nslabs) {
                    const uint8_t * const W_u = W + static_cast<int64_t>(slab0 + s) * slab_bytes +
                                                static_cast<int64_t>(b) * (2 * UNIT_BYTES) + UNIT_BYTES;
                    total[s] += ai65nl_unit_dot_dp4a<1>(W_u, s_lut_u16, xq, dxs.y, h, m, 1);
                }
            }
        } else {
            const float dx = ai65_inline_wht128_q8(X + static_cast<int64_t>(b) * 128, s_xq_warp, lane);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                if (SLABS == 1 || (slab0 + s) < nslabs) {
                    const uint8_t * const W_u = W + static_cast<int64_t>(slab0 + s) * slab_bytes +
                                                static_cast<int64_t>(b) * UNIT_BYTES;
                    total[s] += ai65nl_unit_dot_dp4a<-1>(W_u, s_lut_u16, xq, dx, h, m, b & 1);
                }
            }
        }
    }

#pragma unroll
    for (int s = 0; s < SLABS; ++s) {
        total[s] += __shfl_xor_sync(0xffffffffu, total[s], 16);
    }
    __syncthreads();

    // Reuse s_lut (4096 B = 1024 floats) for cross-warp reduction -> 0 extra SMEM!
    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
#pragma unroll
        for (int s = 0; s < SLABS; ++s) {
            s_red[(warp * SLABS + s) * 16 + m] = total[s];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
#pragma unroll
        for (int s = 0; s < SLABS; ++s) {
            if (SLABS == 1 || (slab0 + s) < nslabs) {
                float sum = s_red[s * 16 + lane];
#pragma unroll
                for (int w = 1; w < KW; ++w) {
                    sum += s_red[(w * SLABS + s) * 16 + lane];
                }
                Y[(slab0 + s) * 16 + lane] = sum;
            }
        }
    }
}

// Fused Dense T=1 v8 dp4a Gate + Up + GLU Full-Slab kernel (reuses xq[16] in regs across W_gate & W_up!).
template <int KW, int RB>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_dp4a_minb<KW>()) k_ai65nl_t1_dp4a_glu_full(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int K,
        enum ggml_glu_op glu_op,
        float glu_limit) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = 4096;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const s_xq_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    ai65_load_slut<KW, 0>(s_lut_u16, tid);

    const int slab  = static_cast<int>(blockIdx.x);
    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_off = static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    uint8_t * const s_xq_warp = s_xq_base + warp * RB;

    float tot_g = 0.0f, tot_u = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            const float2 dxs = ai65_inline_wht256_q8(X + static_cast<int64_t>(b) * 256, s_xq_warp, lane);
            const int64_t off0 = slab_off + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
#pragma unroll 1
            for (int u2 = 0; u2 < 2; ++u2) {
                uint32_t xq[16];
                ai65_load_xq64(s_xq_warp + u2 * 128, h, xq);
                const float dx = (u2 == 0) ? dxs.x : dxs.y;
                const int64_t off = off0 + u2 * UNIT_BYTES;
#pragma unroll 1
                for (int gu = 0; gu < 2; ++gu) {
                    const uint8_t * const W_cur = (gu == 0) ? W_gate : W_up;
                    const float v = ai65nl_unit_dot_dp4a<-1>(W_cur + off, s_lut_u16, xq, dx, h, m, u2);
                    if (gu == 0) tot_g += v;
                    else         tot_u += v;
                }
            }
        } else {
            const float dx = ai65_inline_wht128_q8(X + static_cast<int64_t>(b) * 128, s_xq_warp, lane);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
            const int64_t off = slab_off + static_cast<int64_t>(b) * UNIT_BYTES;
#pragma unroll 1
            for (int gu = 0; gu < 2; ++gu) {
                const uint8_t * const W_cur = (gu == 0) ? W_gate : W_up;
                const float v = ai65nl_unit_dot_dp4a<-1>(W_cur + off, s_lut_u16, xq, dx, h, m, b & 1);
                if (gu == 0) tot_g += v;
                else         tot_u += v;
            }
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
        for (int w = 1; w < KW; ++w) {
            sg += s_red[(w * 2 + 0) * 16 + lane];
            su += s_red[(w * 2 + 1) * 16 + lane];
        }
        Y[slab * 16 + lane] = ai65nl_apply_glu_single(sg, su, glu_op, glu_limit);
    }
}

// Grouped Dense T=1 v8 dp4a Full-Slab kernel (up to 4 projections sharing identical X).
template <int KW, int RB>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_dp4a_minb<KW>()) k_ai65nl_t1_dp4a_group_full(
        ai65nl_t1_grp_desc desc,
        const float * __restrict__ X,
        int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = 4096;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const s_xq_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    ai65_load_slut<KW, 0>(s_lut_u16, tid);

    const int gslab = static_cast<int>(blockIdx.x);
    const uint8_t * W = desc.W[0];
    float         * Y = desc.Y[0];
    int prev_end = 0;
    if (desc.n_grp > 1 && gslab >= desc.slab_end[0]) { W = desc.W[1]; Y = desc.Y[1]; prev_end = desc.slab_end[0]; }
    if (desc.n_grp > 2 && gslab >= desc.slab_end[1]) { W = desc.W[2]; Y = desc.Y[2]; prev_end = desc.slab_end[1]; }
    if (desc.n_grp > 3 && gslab >= desc.slab_end[2]) { W = desc.W[3]; Y = desc.Y[3]; prev_end = desc.slab_end[2]; }
    const int local_slab = gslab - prev_end;

    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const int64_t slab_off = static_cast<int64_t>(local_slab) * nk * UNIT_BYTES;
    uint8_t * const s_xq_warp = s_xq_base + warp * RB;

    float total = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            const float2 dxs = ai65_inline_wht256_q8(X + static_cast<int64_t>(b) * 256, s_xq_warp, lane);
            const int64_t off = slab_off + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
            total += ai65nl_unit_dot_dp4a<0>(W + off, s_lut_u16, xq, dxs.x, h, m, 0);
            ai65_load_xq64(s_xq_warp + 128, h, xq);
            total += ai65nl_unit_dot_dp4a<1>(W + off + UNIT_BYTES, s_lut_u16, xq, dxs.y, h, m, 1);
        } else {
            const float dx = ai65_inline_wht128_q8(X + static_cast<int64_t>(b) * 128, s_xq_warp, lane);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
            const int64_t off = slab_off + static_cast<int64_t>(b) * UNIT_BYTES;
            total += ai65nl_unit_dot_dp4a<-1>(W + off, s_lut_u16, xq, dx, h, m, b & 1);
        }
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
        for (int w = 1; w < KW; ++w) {
            sum += s_red[w * 16 + lane];
        }
        Y[local_slab * 16 + lane] = sum;
    }
}

// MoE T=1 v8 dp4a Direct route-indexed kernel: grid = (M/16, n_used).
template <int KW, int RB>
static __global__ void __launch_bounds__(KW * 32, ai65nl_t1_dp4a_minb<KW>()) k_ai65nl_t1_dp4a_id(
        const uint8_t * __restrict__ W,
        int64_t nb02,
        const char    * __restrict__ ids,
        int64_t ids_nb0,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        int64_t ldy,
        int K,
        int ne11,
        int n_expert,
        bool zero_skipped) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = 4096;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const s_xq_base = smem + LUT_BYTES;

    const int tid   = threadIdx.x;
    const int slab  = static_cast<int>(blockIdx.x);
    const int route = static_cast<int>(blockIdx.y);
    const int eid   = *reinterpret_cast<const int32_t *>(ids + static_cast<int64_t>(route) * ids_nb0);

    if (eid < 0 || eid >= n_expert) {
        if (zero_skipped && tid < 16) {
            Y[static_cast<int64_t>(route) * ldy + slab * 16 + tid] = 0.0f;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    ai65_load_slut<KW, 0>(s_lut_u16, tid);

    const int nk    = K >> 7;
    const int n_rot = (RB == 256) ? (K >> 8) : nk;
    const uint8_t * const W_slab = W + static_cast<int64_t>(eid) * nb02 + static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    const float   * const X_row  = X + ((ne11 == 1) ? 0 : static_cast<int64_t>(route) * K);
    uint8_t * const s_xq_warp = s_xq_base + warp * RB;

    float total = 0.0f;
    for (int b = warp; b < n_rot; b += KW) {
        if constexpr (RB == 256) {
            const float2 dxs = ai65_inline_wht256_q8(X_row + static_cast<int64_t>(b) * 256, s_xq_warp, lane);
            const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
            total += ai65nl_unit_dot_dp4a<0>(W_u, s_lut_u16, xq, dxs.x, h, m, 0);
            ai65_load_xq64(s_xq_warp + 128, h, xq);
            total += ai65nl_unit_dot_dp4a<1>(W_u + UNIT_BYTES, s_lut_u16, xq, dxs.y, h, m, 1);
        } else {
            const float dx = ai65_inline_wht128_q8(X_row + static_cast<int64_t>(b) * 128, s_xq_warp, lane);
            uint32_t xq[16];
            ai65_load_xq64(s_xq_warp, h, xq);
            const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * UNIT_BYTES;
            total += ai65nl_unit_dot_dp4a<-1>(W_u, s_lut_u16, xq, dx, h, m, b & 1);
        }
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
        for (int w = 1; w < KW; ++w) {
            sum += s_red[w * 16 + lane];
        }
        Y[static_cast<int64_t>(route) * ldy + slab * 16 + lane] = sum;
    }
}

static int ai65nl_t1_dp4a_pick_kw(int n_rot, bool high_kw, bool allow_kw8) {
    if (high_kw) {
        static constexpr int kws[] = { 16, 12, 10, 9, 8, 5, 4, 3 };
        for (int kw : kws) {
            if (n_rot >= kw && (n_rot % kw) == 0) return kw;
        }
        return (n_rot >= 16) ? 8 : 4;
    }
    if (allow_kw8 && n_rot >= 16 && (n_rot % 8) == 0) return 8;
    if (n_rot >= 4 && (n_rot % 4) == 0) return 4;
    if (n_rot >= 5 && (n_rot % 5) == 0) return 5;
    if (n_rot >= 3 && (n_rot % 3) == 0) return 3;
    return 4;
}

template <int KW, int RB, int SLABS>
static void launch_ai65nl_t1_dp4a_full_impl(
        const uint8_t * W, const float * X, float * Y, int nslabs, int K, int device, cudaStream_t stream) {
    constexpr int smem_bytes = 4096 + KW * RB;
    constexpr int carveout   = static_cast<int>(cudaSharedmemCarveoutMaxShared);
    const int blocks = (nslabs + SLABS - 1) / SLABS;
    static std::atomic<uint32_t> done{0};
    ai65nl_t1_set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_t1_dp4a_full<KW, RB, SLABS>), carveout);
    k_ai65nl_t1_dp4a_full<KW, RB, SLABS><<<blocks, KW * 32, smem_bytes, stream>>>(W, X, Y, nslabs, K);
}

template <int RB>
static void launch_ai65nl_t1_dp4a_dense_dispatch(
        const uint8_t * W, const float * X, float * Y, int M, int K, int device, cudaStream_t stream) {
    const int nslabs = M / 16;
    const int n_rot  = (RB == 256) ? (K >> 8) : (K >> 7);
    if (nslabs >= 2048) {
        const int kw = ai65nl_t1_dp4a_pick_kw(n_rot, false, false);
        switch (kw) {
            case 3:  launch_ai65nl_t1_dp4a_full_impl<3, RB, 4>(W, X, Y, nslabs, K, device, stream); break;
            case 5:  launch_ai65nl_t1_dp4a_full_impl<5, RB, 4>(W, X, Y, nslabs, K, device, stream); break;
            default: launch_ai65nl_t1_dp4a_full_impl<4, RB, 4>(W, X, Y, nslabs, K, device, stream); break;
        }
        return;
    }
    const bool high_kw = (nslabs < 256);
    const int kw = ai65nl_t1_dp4a_pick_kw(n_rot, high_kw, true);
    // [P35-AI65PF] same math, first-rotation weight prefetch (GGML_CUDA_P35_AI65PF=1|2, default off)
    if (RB == 256 && ggml_cuda_p35_ai65pf_enabled() && ggml_cuda_p35_ai65pf_full(W, X, Y, nslabs, K, kw, stream)) {
        return;
    }
    switch (kw) {
        case 3:  launch_ai65nl_t1_dp4a_full_impl<3,  RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        case 5:  launch_ai65nl_t1_dp4a_full_impl<5,  RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        case 8:  launch_ai65nl_t1_dp4a_full_impl<8,  RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        case 9:  launch_ai65nl_t1_dp4a_full_impl<9,  RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        case 10: launch_ai65nl_t1_dp4a_full_impl<10, RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        case 12: launch_ai65nl_t1_dp4a_full_impl<12, RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        case 16: launch_ai65nl_t1_dp4a_full_impl<16, RB, 1>(W, X, Y, nslabs, K, device, stream); break;
        default: launch_ai65nl_t1_dp4a_full_impl<4,  RB, 1>(W, X, Y, nslabs, K, device, stream); break;
    }
}

template <int KW, int RB>
static void launch_ai65nl_t1_dp4a_glu_impl(
        const uint8_t * W_up, const uint8_t * W_gate, const float * X, float * Y,
        int M, int K, enum ggml_glu_op glu_op, float glu_limit, int device, cudaStream_t stream) {
    constexpr int smem_bytes = 4096 + KW * RB;
    constexpr int carveout   = static_cast<int>(cudaSharedmemCarveoutMaxShared);
    static std::atomic<uint32_t> done{0};
    ai65nl_t1_set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_t1_dp4a_glu_full<KW, RB>), carveout);
    k_ai65nl_t1_dp4a_glu_full<KW, RB><<<M / 16, KW * 32, smem_bytes, stream>>>(
        W_up, W_gate, X, Y, K, glu_op, glu_limit);
}

template <int RB>
static void launch_ai65nl_t1_dp4a_glu_dispatch(
        const uint8_t * W_up, const uint8_t * W_gate, const float * X, float * Y,
        int M, int K, enum ggml_glu_op glu_op, float glu_limit, int device, cudaStream_t stream) {
    const int nslabs   = M / 16;
    const int n_rot    = (RB == 256) ? (K >> 8) : (K >> 7);
    const bool high_kw = (nslabs < 256);
    const int kw = ai65nl_t1_dp4a_pick_kw(n_rot, high_kw, true);
    switch (kw) {
        case 3:  launch_ai65nl_t1_dp4a_glu_impl<3,  RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        case 5:  launch_ai65nl_t1_dp4a_glu_impl<5,  RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        case 8:  launch_ai65nl_t1_dp4a_glu_impl<8,  RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        case 9:  launch_ai65nl_t1_dp4a_glu_impl<9,  RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        case 10: launch_ai65nl_t1_dp4a_glu_impl<10, RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        case 12: launch_ai65nl_t1_dp4a_glu_impl<12, RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        case 16: launch_ai65nl_t1_dp4a_glu_impl<16, RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        default: launch_ai65nl_t1_dp4a_glu_impl<4,  RB>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
    }
}

template <int KW, int RB>
static void launch_ai65nl_t1_dp4a_group_impl(
        const ai65nl_t1_grp_desc & desc, const float * X, int total_slabs, int K, int device, cudaStream_t stream) {
    constexpr int smem_bytes = 4096 + KW * RB;
    constexpr int carveout   = static_cast<int>(cudaSharedmemCarveoutMaxShared);
    static std::atomic<uint32_t> done{0};
    ai65nl_t1_set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_t1_dp4a_group_full<KW, RB>), carveout);
    k_ai65nl_t1_dp4a_group_full<KW, RB><<<total_slabs, KW * 32, smem_bytes, stream>>>(desc, X, K);
}

template <int RB>
static void launch_ai65nl_t1_dp4a_group_dispatch(
        const ai65nl_t1_grp_desc & desc, const float * X, int total_slabs, int K, int device, cudaStream_t stream) {
    const int n_rot    = (RB == 256) ? (K >> 8) : (K >> 7);
    const bool high_kw = (total_slabs < 256);
    const int kw = ai65nl_t1_dp4a_pick_kw(n_rot, high_kw, true);
    switch (kw) {
        case 3:  launch_ai65nl_t1_dp4a_group_impl<3,  RB>(desc, X, total_slabs, K, device, stream); break;
        case 5:  launch_ai65nl_t1_dp4a_group_impl<5,  RB>(desc, X, total_slabs, K, device, stream); break;
        case 8:  launch_ai65nl_t1_dp4a_group_impl<8,  RB>(desc, X, total_slabs, K, device, stream); break;
        case 9:  launch_ai65nl_t1_dp4a_group_impl<9,  RB>(desc, X, total_slabs, K, device, stream); break;
        case 10: launch_ai65nl_t1_dp4a_group_impl<10, RB>(desc, X, total_slabs, K, device, stream); break;
        case 12: launch_ai65nl_t1_dp4a_group_impl<12, RB>(desc, X, total_slabs, K, device, stream); break;
        case 16: launch_ai65nl_t1_dp4a_group_impl<16, RB>(desc, X, total_slabs, K, device, stream); break;
        default: launch_ai65nl_t1_dp4a_group_impl<4,  RB>(desc, X, total_slabs, K, device, stream); break;
    }
}

template <int KW, int RB>
static void launch_ai65nl_t1_dp4a_id_impl(
        const uint8_t * W, int64_t nb02, const char * ids, int64_t ids_nb0,
        const float * X, float * Y, int64_t ldy, int M, int K,
        int n_used, int ne11, int n_expert, bool zero_skipped, int device, cudaStream_t stream) {
    constexpr int smem_bytes = 4096 + KW * RB;
    constexpr int carveout   = static_cast<int>(cudaSharedmemCarveoutMaxShared);
    const dim3 grid(static_cast<unsigned>(M / 16), static_cast<unsigned>(n_used));
    static std::atomic<uint32_t> done{0};
    ai65nl_t1_set_carveout_once(done, device, reinterpret_cast<const void *>(k_ai65nl_t1_dp4a_id<KW, RB>), carveout);
    k_ai65nl_t1_dp4a_id<KW, RB><<<grid, KW * 32, smem_bytes, stream>>>(
        W, nb02, ids, ids_nb0, X, Y, ldy, K, ne11, n_expert, zero_skipped);
}

template <int RB>
static void launch_ai65nl_t1_dp4a_id_dispatch(
        const uint8_t * W, int64_t nb02, const char * ids, int64_t ids_nb0,
        const float * X, float * Y, int64_t ldy, int M, int K,
        int n_used, int ne11, int n_expert, bool zero_skipped, int device, cudaStream_t stream) {
    const int n_rot = (RB == 256) ? (K >> 8) : (K >> 7);
    const int kw    = ai65nl_t1_dp4a_pick_kw(n_rot, false, false);
    switch (kw) {
        case 3:  launch_ai65nl_t1_dp4a_id_impl<3, RB>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
        case 5:  launch_ai65nl_t1_dp4a_id_impl<5, RB>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
        default: launch_ai65nl_t1_dp4a_id_impl<4, RB>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
    }
}

static int ai65nl_t1_pick_kw(int n_rot, bool allow_kw8) {
    if (allow_kw8 && n_rot >= 16 && (n_rot % 8) == 0) return 8;
    if (n_rot >= 4 && (n_rot % 4) == 0) return 4;
    if (n_rot >= 5 && (n_rot % 5) == 0) return 5;
    if (n_rot >= 3 && (n_rot % 3) == 0) return 3;
    return 4;
}

template <int KW, int RB, int LUT_MODE>
static void launch_ai65nl_t1_dense_impl(
        const uint8_t * W, const float * X, float * Y, int M, int K, bool use_slabs2, int device, cudaStream_t stream) {
    const int nslabs = M / 16;
    constexpr int lut_bytes  = ai65nl_t1_lut_bytes<LUT_MODE>();
    constexpr int smem_bytes = lut_bytes + KW * RB * static_cast<int>(sizeof(float));
    constexpr int carveout = (LUT_MODE == 0 || LUT_MODE == 3)
        ? static_cast<int>(cudaSharedmemCarveoutMaxShared)
        : static_cast<int>(cudaSharedmemCarveoutMaxL1);

    if (nslabs >= 2048) {
        constexpr int SLABS = 4;
        const int blocks = (nslabs + SLABS - 1) / SLABS;
        static std::atomic<uint32_t> done_s4{0};
        ai65nl_t1_set_carveout_once(done_s4, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_full<KW, RB, SLABS, LUT_MODE>), carveout);
        k_ai65nl_t1_dense_full<KW, RB, SLABS, LUT_MODE><<<blocks, KW * 32, smem_bytes, stream>>>(
            W, X, Y, nslabs, K);
    } else if (nslabs >= 256) {
        if (use_slabs2) {
            constexpr int SLABS = 2;
            const int blocks = (nslabs + SLABS - 1) / SLABS;
            static std::atomic<uint32_t> done_s2{0};
            ai65nl_t1_set_carveout_once(done_s2, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_full<KW, RB, SLABS, LUT_MODE>), carveout);
            k_ai65nl_t1_dense_full<KW, RB, SLABS, LUT_MODE><<<blocks, KW * 32, smem_bytes, stream>>>(
                W, X, Y, nslabs, K);
        } else {
            constexpr int SLABS = 1;
            static std::atomic<uint32_t> done_s1{0};
            ai65nl_t1_set_carveout_once(done_s1, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_full<KW, RB, SLABS, LUT_MODE>), carveout);
            k_ai65nl_t1_dense_full<KW, RB, SLABS, LUT_MODE><<<nslabs, KW * 32, smem_bytes, stream>>>(
                W, X, Y, nslabs, K);
        }
    } else {
        static std::atomic<uint32_t> done_h{0};
        ai65nl_t1_set_carveout_once(done_h, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_half<KW, RB, LUT_MODE>), carveout);
        k_ai65nl_t1_dense_half<KW, RB, LUT_MODE><<<nslabs * 2, KW * 32, smem_bytes, stream>>>(
            W, X, Y, K);
    }
}

template <int RB>
static void launch_ai65nl_t1_dense_dispatch(
        const uint8_t * W, const float * X, float * Y, int M, int K, int lut_mode, int device, cudaStream_t stream) {
    const int nslabs = M / 16;
    const int n_rot  = (RB == 256) ? (K >> 8) : (K >> 7);
    const bool use_slabs2 = ai65nl_t1_slabs2_on() && (nslabs >= 256 && nslabs < 2048);
    const bool allow_kw8  = use_slabs2 && (lut_mode == 0 || lut_mode == 3);
    const int kw = ai65nl_t1_pick_kw(n_rot, allow_kw8);

    if (lut_mode == 3) {
        switch (kw) {
            case 3: launch_ai65nl_t1_dense_impl<3, RB, 3>(W, X, Y, M, K, use_slabs2, device, stream); break;
            case 5: launch_ai65nl_t1_dense_impl<5, RB, 3>(W, X, Y, M, K, use_slabs2, device, stream); break;
            case 8: launch_ai65nl_t1_dense_impl<8, RB, 3>(W, X, Y, M, K, use_slabs2, device, stream); break;
            default: launch_ai65nl_t1_dense_impl<4, RB, 3>(W, X, Y, M, K, use_slabs2, device, stream); break;
        }
    } else if (lut_mode == 1) {
        if (kw == 3) launch_ai65nl_t1_dense_impl<3, RB, 1>(W, X, Y, M, K, use_slabs2, device, stream);
        else         launch_ai65nl_t1_dense_impl<4, RB, 1>(W, X, Y, M, K, use_slabs2, device, stream);
    } else if (lut_mode == 2) {
        if (kw == 3) launch_ai65nl_t1_dense_impl<3, RB, 2>(W, X, Y, M, K, use_slabs2, device, stream);
        else         launch_ai65nl_t1_dense_impl<4, RB, 2>(W, X, Y, M, K, use_slabs2, device, stream);
    } else {
        switch (kw) {
            case 3: launch_ai65nl_t1_dense_impl<3, RB, 0>(W, X, Y, M, K, use_slabs2, device, stream); break;
            case 5: launch_ai65nl_t1_dense_impl<5, RB, 0>(W, X, Y, M, K, use_slabs2, device, stream); break;
            case 8: launch_ai65nl_t1_dense_impl<8, RB, 0>(W, X, Y, M, K, use_slabs2, device, stream); break;
            default: launch_ai65nl_t1_dense_impl<4, RB, 0>(W, X, Y, M, K, use_slabs2, device, stream); break;
        }
    }
}

template <int KW, int RB, int LUT_MODE>
static void launch_ai65nl_t1_group_impl(
        const ai65nl_t1_grp_desc & desc, const float * X, int total_slabs, int K, int device, cudaStream_t stream) {
    constexpr int lut_bytes  = ai65nl_t1_lut_bytes<LUT_MODE>();
    constexpr int smem_bytes = lut_bytes + KW * RB * static_cast<int>(sizeof(float));
    constexpr int carveout = (LUT_MODE == 0 || LUT_MODE == 3)
        ? static_cast<int>(cudaSharedmemCarveoutMaxShared)
        : static_cast<int>(cudaSharedmemCarveoutMaxL1);

    if (total_slabs >= 256) {
        static std::atomic<uint32_t> done_gf{0};
        ai65nl_t1_set_carveout_once(done_gf, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_group_full<KW, RB, LUT_MODE>), carveout);
        k_ai65nl_t1_dense_group_full<KW, RB, LUT_MODE><<<total_slabs, KW * 32, smem_bytes, stream>>>(desc, X, K);
    } else {
        static std::atomic<uint32_t> done_gh{0};
        ai65nl_t1_set_carveout_once(done_gh, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_group_half<KW, RB, LUT_MODE>), carveout);
        k_ai65nl_t1_dense_group_half<KW, RB, LUT_MODE><<<total_slabs * 2, KW * 32, smem_bytes, stream>>>(desc, X, K);
    }
}

template <int RB>
static void launch_ai65nl_t1_group_dispatch(
        const ai65nl_t1_grp_desc & desc, const float * X, int total_slabs, int K, int lut_mode, int device, cudaStream_t stream) {
    const int n_rot = (RB == 256) ? (K >> 8) : (K >> 7);
    const int kw    = ai65nl_t1_pick_kw(n_rot, false);
    if (lut_mode == 3) {
        switch (kw) {
            case 3: launch_ai65nl_t1_group_impl<3, RB, 3>(desc, X, total_slabs, K, device, stream); break;
            case 5: launch_ai65nl_t1_group_impl<5, RB, 3>(desc, X, total_slabs, K, device, stream); break;
            default: launch_ai65nl_t1_group_impl<4, RB, 3>(desc, X, total_slabs, K, device, stream); break;
        }
    } else {
        switch (kw) {
            case 3: launch_ai65nl_t1_group_impl<3, RB, 0>(desc, X, total_slabs, K, device, stream); break;
            case 5: launch_ai65nl_t1_group_impl<5, RB, 0>(desc, X, total_slabs, K, device, stream); break;
            default: launch_ai65nl_t1_group_impl<4, RB, 0>(desc, X, total_slabs, K, device, stream); break;
        }
    }
}

template <int KW, int RB, int LUT_MODE>
static void launch_ai65nl_t1_glu_impl(
        const uint8_t * W_up, const uint8_t * W_gate, const float * X, float * Y,
        int M, int K, enum ggml_glu_op glu_op, float glu_limit, int device, cudaStream_t stream) {
    const int nslabs = M / 16;
    constexpr int lut_bytes  = ai65nl_t1_lut_bytes<LUT_MODE>();
    constexpr int smem_bytes = lut_bytes + KW * RB * static_cast<int>(sizeof(float));
    constexpr int carveout = (LUT_MODE == 0 || LUT_MODE == 3)
        ? static_cast<int>(cudaSharedmemCarveoutMaxShared)
        : static_cast<int>(cudaSharedmemCarveoutMaxL1);

    if (nslabs >= 256) {
        static std::atomic<uint32_t> done_gluf{0};
        ai65nl_t1_set_carveout_once(done_gluf, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_glu_full<KW, RB, LUT_MODE>), carveout);
        k_ai65nl_t1_dense_glu_full<KW, RB, LUT_MODE><<<nslabs, KW * 32, smem_bytes, stream>>>(
            W_up, W_gate, X, Y, K, glu_op, glu_limit);
    } else {
        static std::atomic<uint32_t> done_gluh{0};
        ai65nl_t1_set_carveout_once(done_gluh, device, reinterpret_cast<const void *>(k_ai65nl_t1_dense_glu_half<KW, RB, LUT_MODE>), carveout);
        k_ai65nl_t1_dense_glu_half<KW, RB, LUT_MODE><<<nslabs * 2, KW * 32, smem_bytes, stream>>>(
            W_up, W_gate, X, Y, K, glu_op, glu_limit);
    }
}

template <int RB>
static void launch_ai65nl_t1_glu_dispatch(
        const uint8_t * W_up, const uint8_t * W_gate, const float * X, float * Y,
        int M, int K, enum ggml_glu_op glu_op, float glu_limit, int lut_mode, int device, cudaStream_t stream) {
    const int nslabs = M / 16;
    const int n_rot  = (RB == 256) ? (K >> 8) : (K >> 7);
    const bool allow_kw8 = (nslabs >= 256);
    const int kw = ai65nl_t1_pick_kw(n_rot, allow_kw8);

    if (lut_mode == 3) {
        switch (kw) {
            case 3: launch_ai65nl_t1_glu_impl<3, RB, 3>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
            case 5: launch_ai65nl_t1_glu_impl<5, RB, 3>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
            case 8: launch_ai65nl_t1_glu_impl<8, RB, 3>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
            default: launch_ai65nl_t1_glu_impl<4, RB, 3>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        }
    } else {
        switch (kw) {
            case 3: launch_ai65nl_t1_glu_impl<3, RB, 0>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
            case 5: launch_ai65nl_t1_glu_impl<5, RB, 0>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
            case 8: launch_ai65nl_t1_glu_impl<8, RB, 0>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
            default: launch_ai65nl_t1_glu_impl<4, RB, 0>(W_up, W_gate, X, Y, M, K, glu_op, glu_limit, device, stream); break;
        }
    }
}

template <int KW, int RB, int LUT_MODE>
static void launch_ai65nl_t1_id_impl(
        const uint8_t * W, int64_t nb02, const char * ids, int64_t ids_nb0,
        const float * X, float * Y, int64_t ldy, int M, int K,
        int n_used, int ne11, int n_expert, bool zero_skipped, int device, cudaStream_t stream) {
    constexpr int lut_bytes  = ai65nl_t1_lut_bytes<LUT_MODE>();
    constexpr int smem_bytes = lut_bytes + KW * RB * static_cast<int>(sizeof(float));
    constexpr int carveout = (LUT_MODE == 0 || LUT_MODE == 3)
        ? static_cast<int>(cudaSharedmemCarveoutMaxShared)
        : static_cast<int>(cudaSharedmemCarveoutMaxL1);
    const dim3 grid(static_cast<unsigned>(M / 16), static_cast<unsigned>(n_used));
    static std::atomic<uint32_t> done_id{0};
    ai65nl_t1_set_carveout_once(done_id, device, reinterpret_cast<const void *>(k_ai65nl_t1_id<KW, RB, LUT_MODE>), carveout);
    k_ai65nl_t1_id<KW, RB, LUT_MODE><<<grid, KW * 32, smem_bytes, stream>>>(
        W, nb02, ids, ids_nb0, X, Y, ldy, K, ne11, n_expert, zero_skipped);
}

template <int RB>
static void launch_ai65nl_t1_id_dispatch(
        const uint8_t * W, int64_t nb02, const char * ids, int64_t ids_nb0,
        const float * X, float * Y, int64_t ldy, int M, int K,
        int n_used, int ne11, int n_expert, bool zero_skipped, int lut_mode, int device, cudaStream_t stream) {
    const int n_rot = (RB == 256) ? (K >> 8) : (K >> 7);
    const int kw    = ai65nl_t1_pick_kw(n_rot, false);
    if (lut_mode == 3) {
        switch (kw) {
            case 3: launch_ai65nl_t1_id_impl<3, RB, 3>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
            case 5: launch_ai65nl_t1_id_impl<5, RB, 3>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
            default: launch_ai65nl_t1_id_impl<4, RB, 3>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
        }
    } else if (lut_mode == 1) {
        if (kw == 3) launch_ai65nl_t1_id_impl<3, RB, 1>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
        else         launch_ai65nl_t1_id_impl<4, RB, 1>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
    } else if (lut_mode == 2) {
        if (kw == 3) launch_ai65nl_t1_id_impl<3, RB, 2>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
        else         launch_ai65nl_t1_id_impl<4, RB, 2>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
    } else {
        switch (kw) {
            case 3: launch_ai65nl_t1_id_impl<3, RB, 0>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
            case 5: launch_ai65nl_t1_id_impl<5, RB, 0>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
            default: launch_ai65nl_t1_id_impl<4, RB, 0>(W, nb02, ids, ids_nb0, X, Y, ldy, M, K, n_used, ne11, n_expert, zero_skipped, device, stream); break;
        }
    }
}

template <int WARPS, int T, int LUT_MODE>
static void launch_ai65nl_a16_dense_tl(
        const uint8_t * W, const float * Xrot, float * Y, int64_t ldy, int M, int K, int device, cudaStream_t stream) {
    const int nslabs = M / 16;
    const int smem_bytes = ((LUT_MODE == 2) ? 8192 : 0) + WARPS * 2 * 1696;
    constexpr int carveout = (LUT_MODE == 2) ? static_cast<int>(cudaSharedmemCarveoutMaxShared) : 50;
    static std::atomic<uint32_t> done_v1{0};
    ai65nl_t1_set_carveout_once(done_v1, device, reinterpret_cast<const void *>(k_ai65nl_a16_dense<WARPS, T, LUT_MODE>), carveout);
    k_ai65nl_a16_dense<WARPS, T, LUT_MODE><<<nslabs, WARPS * 32, smem_bytes, stream>>>(W, Xrot, Y, ldy, K);
}

template <int WARPS, int T>
static void launch_ai65nl_a16_dense_t(
        const uint8_t * W, const float * Xrot, float * Y, int64_t ldy, int M, int K, int lut_mode, int device, cudaStream_t stream) {
    if (lut_mode == 1) {
        launch_ai65nl_a16_dense_tl<WARPS, T, 1>(W, Xrot, Y, ldy, M, K, device, stream);
    } else if (lut_mode == 2) {
        launch_ai65nl_a16_dense_tl<WARPS, T, 2>(W, Xrot, Y, ldy, M, K, device, stream);
    } else {
        launch_ai65nl_a16_dense_tl<WARPS, T, 0>(W, Xrot, Y, ldy, M, K, device, stream);
    }
}

template <int WARPS>
static void launch_ai65nl_a16_dense(
        const uint8_t * W, const float * Xrot, float * Y, int64_t ldy, int M, int T, int K, int lut_mode, int device, cudaStream_t stream) {
    switch (T) {
        case 1: launch_ai65nl_a16_dense_t<WARPS, 1>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 2: launch_ai65nl_a16_dense_t<WARPS, 2>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 3: launch_ai65nl_a16_dense_t<WARPS, 3>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 4: launch_ai65nl_a16_dense_t<WARPS, 4>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 5: launch_ai65nl_a16_dense_t<WARPS, 5>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 6: launch_ai65nl_a16_dense_t<WARPS, 6>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 7: launch_ai65nl_a16_dense_t<WARPS, 7>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        case 8: launch_ai65nl_a16_dense_t<WARPS, 8>(W, Xrot, Y, ldy, M, K, lut_mode, device, stream); break;
        default: GGML_ABORT("invalid T for ai65nl dense decode");
    }
}

bool ggml_cuda_ai65nl_a16_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ai65nl_master_on() || !ai65nl_decode_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T64 < 1 || T64 > ai65nl_a16_max_t()) {
        return false;
    }
    const int T = static_cast<int>(T64);
    const int K = static_cast<int>(src0->ne[0]);
    const int M = static_cast<int>(src0->ne[1]);
    if (M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int device    = ctx.device;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0u);
    if (T == 1 && ai65nl_t1_v2_on() && aligned16) {
        const bool is_256    = (K & 255) == 0;
        const uint8_t * W    = reinterpret_cast<const uint8_t *>(src0->data);
        const float   * X    = reinterpret_cast<const float *>(src1->data);
        float         * Y    = reinterpret_cast<float *>(dst->data);

        if (ai65nl_t1_dp4a_on()) {
            if (is_256) launch_ai65nl_t1_dp4a_dense_dispatch<256>(W, X, Y, M, K, device, stream);
            else        launch_ai65nl_t1_dp4a_dense_dispatch<128>(W, X, Y, M, K, device, stream);
        } else {
            const int lut_mode = ai65nl_t1_lut_mode();
            if (is_256) launch_ai65nl_t1_dense_dispatch<256>(W, X, Y, M, K, lut_mode, device, stream);
            else        launch_ai65nl_t1_dense_dispatch<128>(W, X, Y, M, K, lut_mode, device, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        g_ai65a16_fires[0].fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    ggml_cuda_pool_alloc<float> xrot(ctx.pool(), static_cast<size_t>(T) * K);
    launch_ai65nl_rot(reinterpret_cast<const float *>(src1->data), xrot.get(), K, T, stream);

    const int lut_mode = ai65nl_a16_lut_mode();
    const int nk = K >> 7;
    if ((nk % 4) != 0 && (nk % 3) == 0) {
        launch_ai65nl_a16_dense<3>(
            reinterpret_cast<const uint8_t *>(src0->data), xrot.get(),
            reinterpret_cast<float *>(dst->data), M, M, T, K, lut_mode, device, stream);
    } else {
        launch_ai65nl_a16_dense<4>(
            reinterpret_cast<const uint8_t *>(src0->data), xrot.get(),
            reinterpret_cast<float *>(dst->data), M, M, T, K, lut_mode, device, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai65a16_fires[0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ggml_cuda_ai65nl_a16_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n) {
    if (!ai65nl_master_on() || !ai65nl_decode_on() || !ai65nl_t1_v2_on() || !ai65nl_t1_group_on()) {
        return false;
    }
    if (n < 2 || n > 4) {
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
    if (T64 != 1) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(src1->data) & 15u) != 0u) {
        return false;
    }
    const int K = static_cast<int>(dsts[0]->src[0]->ne[0]);
    if (K <= 0 || (K & 127) != 0) {
        return false;
    }

    ai65nl_t1_grp_desc desc{};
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
        total_slabs += static_cast<int>(w->ne[1] / 16);
        desc.W[j]        = reinterpret_cast<const uint8_t *>(w->data);
        desc.Y[j]        = reinterpret_cast<float *>(d->data);
        desc.slab_end[j] = total_slabs;
    }
    if (total_slabs <= 0) {
        return false;
    }

    if (ggml_cuda_ai65nl_verify_fast_group_try(ctx, dsts, n)) {
        return true;
    }

    cudaStream_t stream = ctx.stream();
    const int device    = ctx.device;
    const bool is_256   = (K & 255) == 0;
    const float * X     = reinterpret_cast<const float *>(src1->data);

    if (ai65nl_t1_dp4a_on()) {
        if (is_256) launch_ai65nl_t1_dp4a_group_dispatch<256>(desc, X, total_slabs, K, device, stream);
        else        launch_ai65nl_t1_dp4a_group_dispatch<128>(desc, X, total_slabs, K, device, stream);
    } else {
        const int lut_mode = ai65nl_t1_lut_mode();
        if (is_256) launch_ai65nl_t1_group_dispatch<256>(desc, X, total_slabs, K, lut_mode, device, stream);
        else        launch_ai65nl_t1_group_dispatch<128>(desc, X, total_slabs, K, lut_mode, device, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai65a16_fires[0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ggml_cuda_ai65nl_a16_glu_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * gate_w,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        enum ggml_glu_op glu_op,
        float glu_limit) {
    if (!ai65nl_master_on() || !ai65nl_decode_on() || !ai65nl_t1_v2_on() || !ai65nl_t1_glu_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (up_w->type != GGML_TYPE_AI65NL || gate_w->type != GGML_TYPE_AI65NL ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(up_w) || !ggml_is_contiguous(gate_w) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (up_w->ne[2] != 1 || up_w->ne[3] != 1 || gate_w->ne[2] != 1 || gate_w->ne[3] != 1) {
        return false;
    }
    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T64 >= 2 && T64 <= 8) {
        return ggml_cuda_ai65nl_verify_fast_glu_try(ctx, up_w, gate_w, src1, dst, glu_op, glu_limit);
    }
    if (T64 != 1) {
        return false;
    }
    const int K = static_cast<int>(up_w->ne[0]);
    const int M = static_cast<int>(up_w->ne[1]);
    if (M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0 ||
            gate_w->ne[0] != K || gate_w->ne[1] != M) {
        return false;
    }

    if (ggml_cuda_ai65nl_verify_fast_glu_try(ctx, up_w, gate_w, src1, dst, glu_op, glu_limit)) {
        return true;
    }

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0u);
    if (!aligned16) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int device    = ctx.device;
    const bool is_256   = (K & 255) == 0;
    const uint8_t * Wu  = reinterpret_cast<const uint8_t *>(up_w->data);
    const uint8_t * Wg  = reinterpret_cast<const uint8_t *>(gate_w->data);
    const float   * X   = reinterpret_cast<const float *>(src1->data);
    float         * Y   = reinterpret_cast<float *>(dst->data);

    if (ai65nl_t1_dp4a_on()) {
        if (is_256) launch_ai65nl_t1_dp4a_glu_dispatch<256>(Wu, Wg, X, Y, M, K, glu_op, glu_limit, device, stream);
        else        launch_ai65nl_t1_dp4a_glu_dispatch<128>(Wu, Wg, X, Y, M, K, glu_op, glu_limit, device, stream);
    } else {
        const int lut_mode = ai65nl_t1_lut_mode();
        if (is_256) launch_ai65nl_t1_glu_dispatch<256>(Wu, Wg, X, Y, M, K, glu_op, glu_limit, lut_mode, device, stream);
        else        launch_ai65nl_t1_glu_dispatch<128>(Wu, Wg, X, Y, M, K, glu_op, glu_limit, lut_mode, device, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai65a16_fires[0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

template <int WARPS, int LUT_MODE>
static void launch_ai65nl_a16_id_t1_l(
        const uint8_t * W, int64_t nb02, const char * ids, int64_t ids_nb0,
        const float * Xrot, float * Y, int64_t ldy, int M, int K,
        int n_used, int ne11, int n_expert, bool zero_skipped, int device, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(M / 16), static_cast<unsigned>(n_used));
    const int smem_bytes = ((LUT_MODE == 2) ? 8192 : 0) + WARPS * 2 * 1696;
    constexpr int carveout = (LUT_MODE == 2) ? static_cast<int>(cudaSharedmemCarveoutMaxShared) : 50;
    static std::atomic<uint32_t> done_idt1{0};
    ai65nl_t1_set_carveout_once(done_idt1, device, reinterpret_cast<const void *>(k_ai65nl_a16_id_t1<WARPS, LUT_MODE>), carveout);
    k_ai65nl_a16_id_t1<WARPS, LUT_MODE><<<grid, WARPS * 32, smem_bytes, stream>>>(
        W, nb02, ids, ids_nb0, Xrot, Y, ldy, K, ne11, n_expert, zero_skipped);
}

template <int WARPS, int MAX_C, int LUT_MODE>
static void launch_ai65nl_a16_id_cl(
        const uint8_t * W, int64_t nb02, const char * ids, int64_t ids_nb0, int64_t ids_nb1,
        const float * Xrot, float * Y, int64_t ldy, int M, int K,
        int n_used, int n_tok, int ne11, int n_expert, bool zero_skipped, int device, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(M / 16), static_cast<unsigned>(n_expert + (zero_skipped ? 1 : 0)));
    const int smem_bytes = ((LUT_MODE == 2) ? 8192 : 0) + WARPS * 2 * 1696;
    constexpr int carveout = (LUT_MODE == 2) ? static_cast<int>(cudaSharedmemCarveoutMaxShared) : 50;
    static std::atomic<uint32_t> done_idcl{0};
    ai65nl_t1_set_carveout_once(done_idcl, device, reinterpret_cast<const void *>(k_ai65nl_a16_id<WARPS, MAX_C, LUT_MODE>), carveout);
    k_ai65nl_a16_id<WARPS, MAX_C, LUT_MODE><<<grid, WARPS * 32, smem_bytes, stream>>>(
        W, nb02, ids, ids_nb0, ids_nb1, Xrot, Y, ldy, K, n_used, n_tok, ne11, n_expert);
}

bool ggml_cuda_ai65nl_a16_id_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        float * y_into) {
    if (!ai65nl_master_on() || !ai65nl_decode_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int K        = static_cast<int>(src0->ne[0]);
    const int M        = static_cast<int>(src0->ne[1]);
    const int n_expert = static_cast<int>(src0->ne[2]);
    const int ne11     = static_cast<int>(src1->ne[1]);
    const int n_used   = static_cast<int>(ids->ne[0]);
    const int n_tok    = static_cast<int>(ids->ne[1]);
    const int n_pairs  = n_used * n_tok;

    if (n_tok < 1 || n_tok > ai65nl_a16_max_t() || (n_tok > 1 && n_pairs > 64) || n_expert <= 0 ||
            M <= 0 || K <= 0 || (M & 15) != 0 || (K & 127) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int device    = ctx.device;
    float * const y_out = y_into ? y_into : reinterpret_cast<float *>(dst->data);
    const bool zero_skipped = (y_into == nullptr);

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0u);
    if (n_tok == 1 && ai65nl_t1_v2_on() && aligned16) {
        const bool is_256    = (K & 255) == 0;
        const uint8_t * W    = reinterpret_cast<const uint8_t *>(src0->data);
        const char    * idp  = reinterpret_cast<const char *>(ids->data);
        const float   * X    = reinterpret_cast<const float *>(src1->data);

        if (ai65nl_t1_dp4a_on()) {
            if (is_256) launch_ai65nl_t1_dp4a_id_dispatch<256>(W, src0->nb[2], idp, ids->nb[0], X, y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            else        launch_ai65nl_t1_dp4a_id_dispatch<128>(W, src0->nb[2], idp, ids->nb[0], X, y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
        } else {
            const int lut_mode = ai65nl_t1_lut_mode();
            if (is_256) launch_ai65nl_t1_id_dispatch<256>(W, src0->nb[2], idp, ids->nb[0], X, y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, lut_mode, device, stream);
            else        launch_ai65nl_t1_id_dispatch<128>(W, src0->nb[2], idp, ids->nb[0], X, y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, lut_mode, device, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        g_ai65a16_fires[1].fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    const int n_x_rows = ne11 * n_tok;
    ggml_cuda_pool_alloc<float> xrot(ctx.pool(), static_cast<size_t>(n_x_rows) * K);
    launch_ai65nl_rot(reinterpret_cast<const float *>(src1->data), xrot.get(), K, n_x_rows, stream);

    const int nk = K >> 7;
    const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
    const int lut_mode = ai65nl_a16_lut_mode();

    if (n_tok == 1) {
        if (use3) {
            if (lut_mode == 1) {
                launch_ai65nl_a16_id_t1_l<3, 1>(
                    reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                    reinterpret_cast<const char *>(ids->data), ids->nb[0],
                    xrot.get(), y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            } else if (lut_mode == 2) {
                launch_ai65nl_a16_id_t1_l<3, 2>(
                    reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                    reinterpret_cast<const char *>(ids->data), ids->nb[0],
                    xrot.get(), y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            } else {
                launch_ai65nl_a16_id_t1_l<3, 0>(
                    reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                    reinterpret_cast<const char *>(ids->data), ids->nb[0],
                    xrot.get(), y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            }
        } else {
            if (lut_mode == 1) {
                launch_ai65nl_a16_id_t1_l<4, 1>(
                    reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                    reinterpret_cast<const char *>(ids->data), ids->nb[0],
                    xrot.get(), y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            } else if (lut_mode == 2) {
                launch_ai65nl_a16_id_t1_l<4, 2>(
                    reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                    reinterpret_cast<const char *>(ids->data), ids->nb[0],
                    xrot.get(), y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            } else {
                launch_ai65nl_a16_id_t1_l<4, 0>(
                    reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                    reinterpret_cast<const char *>(ids->data), ids->nb[0],
                    xrot.get(), y_out, M, M, K, n_used, ne11, n_expert, zero_skipped, device, stream);
            }
        }
    } else {
        if (use3) {
            launch_ai65nl_a16_id_cl<3, 4, 0>(
                reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                reinterpret_cast<const char *>(ids->data), ids->nb[0], ids->nb[1],
                xrot.get(), y_out, M, M, K, n_used, n_tok, ne11, n_expert, zero_skipped, device, stream);
        } else {
            launch_ai65nl_a16_id_cl<4, 4, 0>(
                reinterpret_cast<const uint8_t *>(src0->data), src0->nb[2],
                reinterpret_cast<const char *>(ids->data), ids->nb[0], ids->nb[1],
                xrot.get(), y_out, M, M, K, n_used, n_tok, ne11, n_expert, zero_skipped, device, stream);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    g_ai65a16_fires[1].fetch_add(1, std::memory_order_relaxed);
    return true;
}

#else

bool ggml_cuda_ai65nl_a16_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_ai65nl_a16_group_try(ggml_backend_cuda_context &, ggml_tensor * const *, int) {
    return false;
}

bool ggml_cuda_ai65nl_a16_glu_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, enum ggml_glu_op, float) {
    return false;
}

bool ggml_cuda_ai65nl_a16_id_try(ggml_backend_cuda_context &, const ggml_tensor *, float *) {
    return false;
}

#endif
