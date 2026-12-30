#include "g15-q4u-igemm.cuh"
#include "g15-q4u-s4.cuh"
#include "w4a8-imma-prefill.cuh"
#include "pf-wave1-cache.cuh"
#include "ampere-opt.cuh"
#include "cp-async.cuh"
#include "ggml-backend-impl.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace q4uig {

static constexpr int BM      = 128;
static constexpr int BN      = 128;
static constexpr int BK      = 128;
static constexpr int NSTAGE  = 3;
static constexpr int NWARPS  = 8;
static constexpr int NTHR    = NWARPS * 32;
static constexpr int M_STRIP = 2048;

static constexpr size_t SA_STAGE_B = (size_t) BM * BK; // 16,384 B
static constexpr size_t SB_STAGE_B = (size_t) BN * BK; // 16,384 B
static constexpr size_t SMEM_B     = NSTAGE * (SA_STAGE_B + SB_STAGE_B); // 98,304 B
static_assert(SMEM_B <= 101376, "q4u igemm smem must fit SM 8.6 99 KiB limit");

static inline int env_int(const char * name, int defval) {
    const char * e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : defval;
}

static inline int igemm_mode() {
    // 0 = OFF (default; opt-in via GGML_CUDA_Q4U_IGEMM=1), -1 = auto on >= 20 GiB Ampere GPUs, 1 = force ON
    static const int m = []() {
        const char * e = std::getenv("GGML_CUDA_Q4U_IGEMM");
        if (e && *e) {
            return std::atoi(e);
        }
        return 0;
    }();
    return m;
}

static inline int igemm_grp() {
    static const int g = []() {
        const int v = env_int("GGML_CUDA_Q4U_IGEMM_GRP", 64);
        if (v == 128 || v == 64 || v == 32) {
            return v;
        }
        return 64;
    }();
    return g;
}

static inline int igemm_min_n() {
    static const int mn = std::max(64, env_int("GGML_CUDA_Q4U_IGEMM_MIN_N", 512));
    return mn;
}

static inline bool igemm_device_ok(int device) {
    const int mode = igemm_mode();
    if (mode == 0) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (!GGML_CUDA_CC_IS_NVIDIA(info.cc) || info.cc < GGML_CUDA_CC_AMPERE || info.cc >= GGML_CUDA_CC_HOPPER) {
        return false;
    }
    // auto is measured on Ampere only: Ada takes it with an explicit GGML_CUDA_Q4U_IGEMM=1
    if (mode < 0 && info.cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return false;
    }
    if (info.smpbo < SMEM_B) {
        return false;
    }
    if (mode > 0) {
        return true;
    }
    return info.total_vram >= ((size_t) 20u << 30);
}

// Unpack 4 signed 4-bit nibbles (stored as (q - 8) & 0x0F in G15_Q4U) into 4 signed int8 bytes [-8, +7].
static __device__ __forceinline__ uint32_t s4x4_to_s8x4(uint32_t v16) {
    const uint32_t b = (v16 & 0x000Fu)
                     | ((v16 & 0x00F0u) << 4)
                     | ((v16 & 0x0F00u) << 8)
                     | ((v16 & 0xF000u) << 12);
    return b | ((b & 0x08080808u) * 0x1Eu);
}

// Convert 4 unsigned 4-bit values [0, 15] in byte lanes into 4 signed int8 bytes (q - 8) in [-8, +7].
static __device__ __forceinline__ uint32_t u4x4_to_s8x4(uint32_t u) {
    const uint32_t b = u ^ 0x08080808u;
    return b | ((b & 0x08080808u) * 0x1Eu);
}

static __device__ __forceinline__ void unpack_q4k_scales(const uint8_t * sc, uint8_t & s0, uint8_t & m0, int & uniform) {
    uint8_t s[8], m[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63u;
        m[j] = sc[j + 4] & 63u;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        s[j] = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4)    | ((sc[j] >> 6) << 4);
    }
    s0 = s[0];
    m0 = m[0];
    int ok = 1;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        ok &= (s[j] == s0) & (m[j] == m0);
    }
    uniform = ok;
}

static __global__ void k_check_q4k_uniform(const block_q4_K * __restrict__ blocks, int64_t n_blocks, int * __restrict__ bad_flag) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    int bad = 0;
    for (int64_t i = idx; i < n_blocks; i += stride) {
        uint8_t s0, m0;
        int ok;
        unpack_q4k_scales(blocks[i].scales, s0, m0, ok);
        if (!ok) {
            bad = 1;
            break;
        }
    }
    if (bad) {
        atomicOr(bad_flag, 1);
    }
}

// Decode compact 133 B/block Q4U tiles for strip [m0_slab .. m0_slab + m_slabs) into
// m16n8k32 fragment-major uint4 A-fragments [m_slab][ch128][k32][lane] (each byte in 0..15)
// and per-unit float2 (d_eff, m_eff) table [m_slab][iu][r].
static __global__ void __launch_bounds__(128) k_decode_q4u_strip(
        const uint8_t * __restrict__ W,
        uint4         * __restrict__ A_frag,
        float2        * __restrict__ dm_out,
        int m0_slab, int m_slabs, int n_units) {
    const int iu    = blockIdx.x;
    const int w_loc = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int s_loc = blockIdx.y * 4 + w_loc;
    if (s_loc >= m_slabs) {
        return;
    }
    const int rt = m0_slab + s_loc;
    const uint8_t * tile = W + ((int64_t) rt * n_units + iu) * G15_Q4U_TILE_BYTES;

    const int g    = lane >> 2;
    const int kg   = lane & 3;
    const int src0 = (g << 2) | (kg >> 1);
    const int src1 = (g << 2) | (2 + (kg >> 1));
    const int pick_hi = kg & 1;

    const int n_ch128 = n_units * 2;
    uint4 * a_base = A_frag + ((int64_t) s_loc * n_ch128 + (iu * 2)) * 128;

#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        const uint4 p = ((const uint4 *) (tile + kc * 512))[lane];
        const int ch_off = (kc >> 1) * 128;
        const int k32_lo = (kc & 1) * 2;

        // First 32 elements of the 64-element chunk (p.x = r0, p.y = r1)
        {
            const uint32_t x_lo = s4x4_to_s8x4(p.x & 0xFFFFu);
            const uint32_t x_hi = s4x4_to_s8x4(p.x >> 16);
            const uint32_t y_lo = s4x4_to_s8x4(p.y & 0xFFFFu);
            const uint32_t y_hi = s4x4_to_s8x4(p.y >> 16);

            const uint32_t sx0_lo = __shfl_sync(0xffffffffu, x_lo, src0);
            const uint32_t sx0_hi = __shfl_sync(0xffffffffu, x_hi, src0);
            const uint32_t sy0_lo = __shfl_sync(0xffffffffu, y_lo, src0);
            const uint32_t sy0_hi = __shfl_sync(0xffffffffu, y_hi, src0);
            const uint32_t sx1_lo = __shfl_sync(0xffffffffu, x_lo, src1);
            const uint32_t sx1_hi = __shfl_sync(0xffffffffu, x_hi, src1);
            const uint32_t sy1_lo = __shfl_sync(0xffffffffu, y_lo, src1);
            const uint32_t sy1_hi = __shfl_sync(0xffffffffu, y_hi, src1);
            a_base[ch_off + k32_lo * 32 + lane] = make_uint4(
                pick_hi ? sx0_hi : sx0_lo,
                pick_hi ? sy0_hi : sy0_lo,
                pick_hi ? sx1_hi : sx1_lo,
                pick_hi ? sy1_hi : sy1_lo);
        }

        // Second 32 elements of the 64-element chunk (p.z = r0, p.w = r1)
        {
            const uint32_t x_lo = s4x4_to_s8x4(p.z & 0xFFFFu);
            const uint32_t x_hi = s4x4_to_s8x4(p.z >> 16);
            const uint32_t y_lo = s4x4_to_s8x4(p.w & 0xFFFFu);
            const uint32_t y_hi = s4x4_to_s8x4(p.w >> 16);

            const uint32_t sx0_lo = __shfl_sync(0xffffffffu, x_lo, src0);
            const uint32_t sx0_hi = __shfl_sync(0xffffffffu, x_hi, src0);
            const uint32_t sy0_lo = __shfl_sync(0xffffffffu, y_lo, src0);
            const uint32_t sy0_hi = __shfl_sync(0xffffffffu, y_hi, src0);
            const uint32_t sx1_lo = __shfl_sync(0xffffffffu, x_lo, src1);
            const uint32_t sx1_hi = __shfl_sync(0xffffffffu, x_hi, src1);
            const uint32_t sy1_lo = __shfl_sync(0xffffffffu, y_lo, src1);
            const uint32_t sy1_hi = __shfl_sync(0xffffffffu, y_hi, src1);
            a_base[ch_off + (k32_lo + 1) * 32 + lane] = make_uint4(
                pick_hi ? sx0_hi : sx0_lo,
                pick_hi ? sy0_hi : sy0_lo,
                pick_hi ? sx1_hi : sx1_lo,
                pick_hi ? sy1_hi : sy1_lo);
        }
    }

    if (lane < 16) {
        const half2 dm_h = ((const half2 *) (tile + G15_Q4U_DM_OFFSET))[lane];
        const float2 dm  = __half22float2(dm_h);
        const float m0   = float(tile[G15_Q4U_M_OFFSET + lane]);
        // Centered identity: d*q - m = d*(q - 8) - (m - 8*d)
        dm_out[((int64_t) s_loc * n_units + iu) * 16 + lane] = make_float2(dm.x, dm.y * m0 - 8.0f * dm.x);
    }
}

// Decode raw uniform-scale 144 B/block block_q4_K for strip [m0_slab .. m0_slab + m_slabs)
// directly into m16n8k32 fragment-major uint4 A-fragments (zero shuffles, zero SMEM).
static __global__ void __launch_bounds__(128) k_decode_q4k_strip(
        const block_q4_K * __restrict__ W,
        uint4            * __restrict__ A_frag,
        float2           * __restrict__ dm_out,
        int m0_slab, int m_slabs, int n_units) {
    const int iu    = blockIdx.x;
    const int w_loc = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int s_loc = blockIdx.y * 4 + w_loc;
    if (s_loc >= m_slabs) {
        return;
    }
    const int row0 = (m0_slab + s_loc) * 16;
    const int r0   = lane >> 2;
    const int kg   = lane & 3;

    const block_q4_K * b0 = W + (int64_t) (row0 + r0) * n_units + iu;
    const block_q4_K * b1 = W + (int64_t) (row0 + r0 + 8) * n_units + iu;

    const int n_ch128 = n_units * 2;
    uint4 * a_base = A_frag + ((int64_t) s_loc * n_ch128 + (iu * 2)) * 128;

#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        const uint32_t w0_lo = *(const uint32_t *) (b0->qs + 32 * kc + 4 * kg);
        const uint32_t w0_hi = *(const uint32_t *) (b0->qs + 32 * kc + 16 + 4 * kg);
        const uint32_t w1_lo = *(const uint32_t *) (b1->qs + 32 * kc + 4 * kg);
        const uint32_t w1_hi = *(const uint32_t *) (b1->qs + 32 * kc + 16 + 4 * kg);

        const int ch_off = (kc >> 1) * 128;
        const int k32_lo = (kc & 1) * 2;

        a_base[ch_off + k32_lo * 32 + lane] = make_uint4(
            u4x4_to_s8x4(w0_lo & 0x0F0F0F0Fu),
            u4x4_to_s8x4(w1_lo & 0x0F0F0F0Fu),
            u4x4_to_s8x4(w0_hi & 0x0F0F0F0Fu),
            u4x4_to_s8x4(w1_hi & 0x0F0F0F0Fu));
        a_base[ch_off + (k32_lo + 1) * 32 + lane] = make_uint4(
            u4x4_to_s8x4((w0_lo >> 4) & 0x0F0F0F0Fu),
            u4x4_to_s8x4((w1_lo >> 4) & 0x0F0F0F0Fu),
            u4x4_to_s8x4((w0_hi >> 4) & 0x0F0F0F0Fu),
            u4x4_to_s8x4((w1_hi >> 4) & 0x0F0F0F0Fu));
    }

    if (lane < 16) {
        const block_q4_K * br = W + (int64_t) (row0 + lane) * n_units + iu;
        uint8_t s0, m0;
        int ok;
        unpack_q4k_scales(br->scales, s0, m0, ok);
        const float2 dm = __half22float2(br->dm);
        const float d_eff = dm.x * float(s0);
        const float m_eff = dm.y * float(m0);
        // Centered identity: d*q - m = d*(q - 8) - (m - 8*d)
        dm_out[((int64_t) s_loc * n_units + iu) * 16 + lane] = make_float2(d_eff, m_eff - 8.0f * d_eff);
    }
}

// Quantize F32 X [N, K] into:
//   - X_q8     [n_ch128][N_pad][128] (int8_t, symmetric per-GRP amax / 127)
//   - X_sc     [K/GRP][N_pad]        (float scale)
//   - X_sum256 [K/256][N_pad]        (exact FP32 sum over 256 elements)
template <int GRP>
static __global__ void __launch_bounds__(256) k_quant_x(
        const float * __restrict__ X,
        int8_t      * __restrict__ X_q8,
        float       * __restrict__ X_sc,
        float       * __restrict__ X_sum256,
        int N, int N_pad, int n_units, int x_ld) {
    const int iu  = blockIdx.x;
    const int n   = blockIdx.y;
    const int tid = threadIdx.x;
    const int ch128 = iu * 2 + (tid >> 7);
    const int k128  = tid & 127;

    constexpr int SUBS_256 = 256 / GRP;
    if (n >= N) {
        X_q8[((int64_t) ch128 * N_pad + n) * 128 + k128] = 0;
        if (tid < SUBS_256) {
            X_sc[(int64_t) (iu * SUBS_256 + tid) * N_pad + n] = 0.0f;
        }
        if (tid == 0) {
            X_sum256[(int64_t) iu * N_pad + n] = 0.0f;
        }
        return;
    }

    const float x = X[(int64_t) n * x_ld + iu * 256 + tid];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float wmax = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }

    __shared__ float s_sum[8];
    __shared__ float s_max[8];
    if (lane == 0) {
        s_max[warp] = wmax;
    }
    __syncthreads();

    float amax;
    int sub;
    if constexpr (GRP == 32) {
        amax = wmax;
        sub  = warp;
    } else if constexpr (GRP == 64) {
        sub  = warp >> 1;
        amax = fmaxf(s_max[sub * 2], s_max[sub * 2 + 1]);
    } else {
        sub  = warp >> 2;
        amax = fmaxf(fmaxf(s_max[sub * 4 + 0], s_max[sub * 4 + 1]),
                     fmaxf(s_max[sub * 4 + 2], s_max[sub * 4 + 3]));
    }

    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = (amax > 0.0f) ? __float2int_rn(x * inv) : 0;
    qi = max(-127, min(127, qi));

    X_q8[((int64_t) ch128 * N_pad + n) * 128 + k128] = (int8_t) qi;
    if ((tid & (GRP - 1)) == 0) {
        X_sc[(int64_t) (iu * SUBS_256 + sub) * N_pad + n] = scale;
    }

    // Sum of quantized activations (exact match to d*(q-8)*xq - (m-8*d)*sum(xq) = w . xq, zero DC bias!)
    int wqsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wqsum += __shfl_xor_sync(0xffffffffu, wqsum, off);
    }
    if (lane == 0) {
        s_sum[warp] = (float) wqsum * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]
                  + s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7];
        X_sum256[(int64_t) iu * N_pad + n] = tot;
    }
}

static __device__ __forceinline__ void cp_async_16_z(uint32_t smem_addr, const void * glob_ptr, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "r"(src_bytes));
#else
    GGML_UNUSED_VARS(smem_addr, glob_ptr, valid);
#endif
}

static __device__ __forceinline__ void ldmatrix_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, smem_addr);
#endif
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int & d0, int & d1, int & d2, int & d3,
        const uint4 & a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a, b0, b1);
#endif
}

// 128x128 8-warp 3-stage cp.async IGEMM over predecoded Q4U/Q4_K A-fragments and quantized X_q8.
template <int GRP>
static __global__ void __launch_bounds__(NTHR, 1) k_q4u_igemm(
        const uint4  * __restrict__ A_frag,
        const float2 * __restrict__ dm_tbl,
        const uint4  * __restrict__ X_q8_u4,
        const float  * __restrict__ X_sc,
        const float  * __restrict__ X_sum256,
        float        * __restrict__ Y,
        int m_cur, int m_slabs, int N, int N_pad, int n_units, int y_ld, int swiz_g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int bm = blockIdx.x;
    int bn = blockIdx.y;
    if (swiz_g > 1) {
        const int gm  = gridDim.x;
        const int gn  = gridDim.y;
        const int lin = bm + bn * gm;
        const int g_tiles = swiz_g * gn;
        const int g_id    = lin / g_tiles;
        const int rem     = lin - g_id * g_tiles;
        const int bm_base = g_id * swiz_g;
        const int gm_this = min(swiz_g, gm - bm_base);
        bn = rem / gm_this;
        bm = bm_base + (rem - bn * gm_this);
    }

    const int bm_slab = bm * 8;
    const int bm0     = bm * BM;
    const int bn0     = bn * BN;
    const int n_ch128 = n_units * 2;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 (each covers 4 slabs = 64 M-rows)
    const int wn   = warp & 3;  // 0..3 (each covers 4 n8 tiles = 32 N-cols)

    extern __shared__ __align__(16) uint8_t smem[];
    uint4 * sA_base = reinterpret_cast<uint4 *>(smem);
    uint4 * sB_base = reinterpret_cast<uint4 *>(smem + NSTAGE * SA_STAGE_B);
    const uint32_t sA_u32 = (uint32_t) __cvta_generic_to_shared(sA_base);
    const uint32_t sB_u32 = (uint32_t) __cvta_generic_to_shared(sB_base);

    auto load_stage = [&](int ch128, int st) {
        const uint32_t a_st = sA_u32 + (uint32_t) (st * SA_STAGE_B);
        const uint32_t b_st = sB_u32 + (uint32_t) (st * SB_STAGE_B);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx  = i * NTHR + tid; // 0..1023
            const int slab = idx >> 7;       // 0..7
            const int rem  = idx & 127;      // 0..127
            const int abs_slab = bm_slab + slab;
            const bool a_ok = abs_slab < m_slabs;
            const uint4 * a_ptr = a_ok ? (A_frag + ((int64_t) abs_slab * n_ch128 + ch128) * 128 + rem) : A_frag;
            cp_async_16_z(a_st + (uint32_t) idx * 16u, a_ptr, a_ok);

            const int n_loc = idx >> 3;      // 0..127
            const int k_u4  = idx & 7;       // 0..7
            const int k_swz = k_u4 ^ (n_loc & 7);
            const uint4 * b_ptr = X_q8_u4 + ((int64_t) ch128 * N_pad + (bn0 + n_loc)) * 8 + k_u4;
            cp_async_16_z(b_st + (uint32_t) ((n_loc << 3) | k_swz) * 16u, b_ptr, true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int preload = min(NSTAGE - 1, n_ch128);
    for (int p = 0; p < preload; ++p) {
        load_stage(p, p);
    }

    float acc_f[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc_f[mi][ni][0] = 0.0f;
            acc_f[mi][ni][1] = 0.0f;
            acc_f[mi][ni][2] = 0.0f;
            acc_f[mi][ni][3] = 0.0f;
        }
    }

    const int r0_in_16 = lane >> 2;        // 0..7
    const int c0_in_8  = (lane & 3) * 2;   // 0, 2, 4, 6
    const int b_n_p0   = wn * 32 + 0  + ((lane >> 4) << 3) + (lane & 7);
    const int b_n_p1   = wn * 32 + 16 + ((lane >> 4) << 3) + (lane & 7);
    const int b_k_bit  = (lane >> 3) & 1;

    constexpr int SUBS        = 128 / GRP;
    constexpr int K32_PER_SUB = GRP / 32;

    float2 dm_r0[4];
    float2 dm_r1[4];

    for (int ch128 = 0; ch128 < n_ch128; ++ch128) {
        const int next_ch = ch128 + (NSTAGE - 1);
        if (next_ch < n_ch128) {
            load_stage(next_ch, next_ch % NSTAGE);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(NSTAGE - 1));
        } else if (ch128 + 1 < n_ch128) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int st = ch128 % NSTAGE;
        const uint4 * sA_st = sA_base + (size_t) st * 1024;
        const uint32_t sB_st = sB_u32 + (uint32_t) (st * SB_STAGE_B);

        const int iu = ch128 >> 1;
        if ((ch128 & 1) == 0) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int abs_slab = bm_slab + wm * 4 + mi;
                if (abs_slab < m_slabs) {
                    const int64_t base = ((int64_t) abs_slab * n_units + iu) * 16;
                    dm_r0[mi] = __ldg(&dm_tbl[base + r0_in_16]);
                    dm_r1[mi] = __ldg(&dm_tbl[base + r0_in_16 + 8]);
                } else {
                    dm_r0[mi] = make_float2(0.0f, 0.0f);
                    dm_r1[mi] = make_float2(0.0f, 0.0f);
                }
            }
        }

#pragma unroll
        for (int sub = 0; sub < SUBS; ++sub) {
            int acc_i[4][4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_i[mi][ni][0] = 0;
                    acc_i[mi][ni][1] = 0;
                    acc_i[mi][ni][2] = 0;
                    acc_i[mi][ni][3] = 0;
                }
            }

#pragma unroll
            for (int kk = 0; kk < K32_PER_SUB; ++kk) {
                const int k32 = sub * K32_PER_SUB + kk;
                const int k_u4 = (k32 << 1) | b_k_bit;

                uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_x4(b0, b1, b2, b3, sB_st + (uint32_t) ((b_n_p0 << 3) | (k_u4 ^ (b_n_p0 & 7))) * 16u);
                ldmatrix_x4(b4, b5, b6, b7, sB_st + (uint32_t) ((b_n_p1 << 3) | (k_u4 ^ (b_n_p1 & 7))) * 16u);

#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 a = sA_st[(wm * 4 + mi) * 128 + k32 * 32 + lane];
                    mma_m16n8k32_s8(acc_i[mi][0][0], acc_i[mi][0][1], acc_i[mi][0][2], acc_i[mi][0][3], a, b0, b1);
                    mma_m16n8k32_s8(acc_i[mi][1][0], acc_i[mi][1][1], acc_i[mi][1][2], acc_i[mi][1][3], a, b2, b3);
                    mma_m16n8k32_s8(acc_i[mi][2][0], acc_i[mi][2][1], acc_i[mi][2][2], acc_i[mi][2][3], a, b4, b5);
                    mma_m16n8k32_s8(acc_i[mi][3][0], acc_i[mi][3][1], acc_i[mi][3][2], acc_i[mi][3][3], a, b6, b7);
                }
            }

            const int g_idx = ch128 * SUBS + sub;
            const float * xsc_row = X_sc + (int64_t) g_idx * N_pad + bn0 + wn * 32;
            float xs0[4], xs1[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                xs0[ni] = __ldg(&xsc_row[ni * 8 + c0_in_8]);
                xs1[ni] = __ldg(&xsc_row[ni * 8 + c0_in_8 + 1]);
            }

#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const float d0 = dm_r0[mi].x;
                const float d1 = dm_r1[mi].x;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_f[mi][ni][0] = fmaf((float) acc_i[mi][ni][0], d0 * xs0[ni], acc_f[mi][ni][0]);
                    acc_f[mi][ni][1] = fmaf((float) acc_i[mi][ni][1], d0 * xs1[ni], acc_f[mi][ni][1]);
                    acc_f[mi][ni][2] = fmaf((float) acc_i[mi][ni][2], d1 * xs0[ni], acc_f[mi][ni][2]);
                    acc_f[mi][ni][3] = fmaf((float) acc_i[mi][ni][3], d1 * xs1[ni], acc_f[mi][ni][3]);
                }
            }
        }

        if ((ch128 & 1) == 1) {
            const float * xsum_row = X_sum256 + (int64_t) iu * N_pad + bn0 + wn * 32;
            float xm0[4], xm1[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                xm0[ni] = __ldg(&xsum_row[ni * 8 + c0_in_8]);
                xm1[ni] = __ldg(&xsum_row[ni * 8 + c0_in_8 + 1]);
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const float m0 = -dm_r0[mi].y;
                const float m1 = -dm_r1[mi].y;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_f[mi][ni][0] = fmaf(m0, xm0[ni], acc_f[mi][ni][0]);
                    acc_f[mi][ni][1] = fmaf(m0, xm1[ni], acc_f[mi][ni][1]);
                    acc_f[mi][ni][2] = fmaf(m1, xm0[ni], acc_f[mi][ni][2]);
                    acc_f[mi][ni][3] = fmaf(m1, xm1[ni], acc_f[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = bm0 + (wm * 4 + mi) * 16 + r0_in_16;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn0 + wn * 32 + ni * 8 + c0_in_8;
            const int c1 = c0 + 1;
            if (c0 < N) {
                if (r0 < m_cur) Y[(int64_t) c0 * y_ld + r0] = acc_f[mi][ni][0];
                if (r1 < m_cur) Y[(int64_t) c0 * y_ld + r1] = acc_f[mi][ni][2];
            }
            if (c1 < N) {
                if (r0 < m_cur) Y[(int64_t) c1 * y_ld + r0] = acc_f[mi][ni][1];
                if (r1 < m_cur) Y[(int64_t) c1 * y_ld + r1] = acc_f[mi][ni][3];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_frag, dm_tbl, X_q8_u4, X_sc, X_sum256, Y, m_cur, m_slabs, N, N_pad, n_units, y_ld, swiz_g);
#endif
}

template <int GRP>
static void ensure_smem_attr(int device) {
    static bool init[GGML_CUDA_MAX_DEVICES] = {false};
    if (!init[device]) {
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void *>(k_q4u_igemm<GRP>),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int) SMEM_B));
        init[device] = true;
    }
}

struct q4k_unif_entry {
    ggml_backend_buffer_t buffer = nullptr;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int     dev = -1;
    bool    uniform = false;
};

static std::mutex                                        g_unif_mu;
static std::unordered_map<const void *, q4k_unif_entry>  g_unif_map;

static bool check_q4k_uniform_cached(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        cudaStream_t stream) {
    {
        std::lock_guard<std::mutex> lk(g_unif_mu);
        auto it = g_unif_map.find(src0->data);
        if (it != g_unif_map.end() &&
                it->second.buffer == src0->buffer &&
                it->second.ne0 == src0->ne[0] &&
                it->second.ne1 == src0->ne[1] &&
                it->second.dev == ctx.device) {
            return it->second.uniform;
        }
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const int64_t n_blocks = (src0->ne[0] / G15_Q4U_GROUP_K) * src0->ne[1];
    ggml_cuda_pool_alloc<int> bad_d(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(bad_d.get(), 0, sizeof(int), stream));
    const int blocks = (int) std::min<int64_t>((n_blocks + 255) / 256, 4096);
    k_check_q4k_uniform<<<blocks, 256, 0, stream>>>((const block_q4_K *) src0->data, n_blocks, bad_d.get());
    int bad_h = 1;
    CUDA_CHECK(cudaMemcpyAsync(&bad_h, bad_d.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const bool ok = (bad_h == 0);
    {
        std::lock_guard<std::mutex> lk(g_unif_mu);
        g_unif_map[src0->data] = q4k_unif_entry{ src0->buffer, src0->ne[0], src0->ne[1], ctx.device, ok };
    }
    return ok;
}

static bool run_igemm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        bool is_q4u) {
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int N = (int) src1->ne[1];
    const int x_ld = (int) (src1->nb[1] / sizeof(float));
    const int y_ld = (int) (dst->nb[1] / sizeof(float));
    const int n_units = K / 256;
    const int n_ch128 = n_units * 2;
    const int N_pad   = (N + BN - 1) & ~(BN - 1);
    const int grp     = igemm_grp();
    const int n_grp   = K / grp;

    cudaStream_t stream = ctx.stream();

    // Acquire or allocate quantized activation buffer (reused across Q/K/V and Gate/Up via pf-wave1-cache).
    const size_t xq_b   = GGML_PAD((size_t) n_ch128 * (size_t) N_pad * 128u, (size_t) 256);
    const size_t xsc_b  = GGML_PAD((size_t) n_grp   * (size_t) N_pad * sizeof(float), (size_t) 256);
    const size_t xsum_b = GGML_PAD((size_t) n_units * (size_t) N_pad * sizeof(float), (size_t) 256);
    const size_t act_b  = xq_b + xsc_b + xsum_b;

    ggml_cuda_pool_alloc<char> act_pool(ctx.pool());
    char * act_ptr = nullptr;
    bool act_hit = false;
    if (ggml_cuda_pf_act_cache_on() && ggml_is_contiguous(src1)) {
        // Use distinct kind=6 (disjoint from pf-wave1-cache enum 0..5) and param=grp.
        const int rc = ggml_cuda_pf_act_acquire(
            ctx, /*kind=*/6, /*param=*/grp,
            src1->data, (size_t) N * (size_t) K * sizeof(float),
            N, K, K, act_b, xq_b, act_ptr);
        if (rc >= 0) {
            act_hit = (rc > 0);
        }
    }
    if (act_ptr == nullptr) {
        act_pool.alloc(act_b);
        act_ptr = act_pool.get();
    }

    int8_t * X_q8     = reinterpret_cast<int8_t *>(act_ptr);
    float  * X_sc     = reinterpret_cast<float  *>(act_ptr + xq_b);
    float  * X_sum256 = reinterpret_cast<float  *>(act_ptr + xq_b + xsc_b);

    if (!act_hit) {
        const dim3 qgrid(n_units, N_pad);
        if (grp == 128) {
            k_quant_x<128><<<qgrid, 256, 0, stream>>>((const float *) src1->data, X_q8, X_sc, X_sum256, N, N_pad, n_units, x_ld);
        } else if (grp == 32) {
            k_quant_x<32><<<qgrid, 256, 0, stream>>>((const float *) src1->data, X_q8, X_sc, X_sum256, N, N_pad, n_units, x_ld);
        } else {
            k_quant_x<64><<<qgrid, 256, 0, stream>>>((const float *) src1->data, X_q8, X_sc, X_sum256, N, N_pad, n_units, x_ld);
        }
    }

    const int m_strip_max = std::min(M, M_STRIP);
    const int s_strip_max = m_strip_max / 16;
    const size_t a_strip_u4 = (size_t) s_strip_max * (size_t) n_ch128 * 128u;
    const size_t dm_strip_n = (size_t) s_strip_max * (size_t) n_units * 16u;
    ggml_cuda_pool_alloc<uint4>  A_frag(ctx.pool(), a_strip_u4);
    ggml_cuda_pool_alloc<float2> dm_tbl(ctx.pool(), dm_strip_n);

    if (grp == 128)      ensure_smem_attr<128>(ctx.device);
    else if (grp == 32)  ensure_smem_attr<32>(ctx.device);
    else                 ensure_smem_attr<64>(ctx.device);

    const bool swiz_on = ggml_cuda_amp_l2_swizzle_on();
    const int gn = N_pad / BN;

    for (int m0 = 0; m0 < M; m0 += M_STRIP) {
        const int m_cur   = std::min(M_STRIP, M - m0);
        const int m0_slab = m0 / 16;
        const int m_slabs = m_cur / 16;

        const dim3 dgrid(n_units, (m_slabs + 3) / 4);
        if (is_q4u) {
            k_decode_q4u_strip<<<dgrid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, A_frag.get(), dm_tbl.get(), m0_slab, m_slabs, n_units);
        } else {
            k_decode_q4k_strip<<<dgrid, 128, 0, stream>>>(
                (const block_q4_K *) src0->data, A_frag.get(), dm_tbl.get(), m0_slab, m_slabs, n_units);
        }

        const int gm = (m_cur + BM - 1) / BM;
        const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, (int64_t) BM * K, (int64_t) BN * K) : 0;
        const dim3 ggrid(gm, gn);
        float * Y_strip = (float *) dst->data + m0;
        if (grp == 128) {
            k_q4u_igemm<128><<<ggrid, NTHR, SMEM_B, stream>>>(
                A_frag.get(), dm_tbl.get(), reinterpret_cast<const uint4 *>(X_q8), X_sc, X_sum256,
                Y_strip, m_cur, m_slabs, N, N_pad, n_units, y_ld, swiz);
        } else if (grp == 32) {
            k_q4u_igemm<32><<<ggrid, NTHR, SMEM_B, stream>>>(
                A_frag.get(), dm_tbl.get(), reinterpret_cast<const uint4 *>(X_q8), X_sc, X_sum256,
                Y_strip, m_cur, m_slabs, N, N_pad, n_units, y_ld, swiz);
        } else {
            k_q4u_igemm<64><<<ggrid, NTHR, SMEM_B, stream>>>(
                A_frag.get(), dm_tbl.get(), reinterpret_cast<const uint4 *>(X_q8), X_sc, X_sum256,
                Y_strip, m_cur, m_slabs, N, N_pad, n_units, y_ld, swiz);
        }
    }

    CUDA_CHECK(cudaGetLastError());

    static std::atomic_flag logged_q4u = ATOMIC_FLAG_INIT;
    static std::atomic_flag logged_q4k = ATOMIC_FLAG_INIT;
    if (is_q4u) {
        if (!logged_q4u.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("g15-q4u-igemm: ENGAGED on compact 133B Q4U (BM=128 BN=128 BK=128 3-stage, grp=%d, min_n=%d; GGML_CUDA_Q4U_IGEMM=0 off)\n",
                grp, igemm_min_n());
        }
    } else {
        if (!logged_q4k.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("g15-q4u-igemm: ENGAGED on uniform raw 144B Q4_K (BM=128 BN=128 BK=128 3-stage, grp=%d, min_n=%d; GGML_CUDA_Q4U_IGEMM=0 off)\n",
                grp, igemm_min_n());
        }
    }
    return true;
}

static bool common_shape_ok(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!igemm_device_ok(ctx.device)) {
        return false;
    }
    if (!src0 || !src1 || !dst ||
            src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->view_src != nullptr || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N < igemm_min_n() || K < 256 || (K % 256) != 0 || M < 16 || (M % 16) != 0) {
        return false;
    }
    const int64_t n_units = K / 256;
    if (src0->nb[0] != sizeof(block_q4_K) || src0->nb[1] != (size_t) n_units * sizeof(block_q4_K) ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    return true;
}

} // namespace q4uig

bool ggml_cuda_q4u_igemm_try_q4u(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (ggml_cuda_w4a8_prefill_try_q4u(ctx, src0, src1, dst)) {
        return true;
    }
    if (!q4uig::common_shape_ok(ctx, src0, src1, dst)) {
        return false;
    }
    return q4uig::run_igemm(ctx, src0, src1, dst, /*is_q4u=*/true);
}

bool ggml_cuda_q4u_igemm_try_q4k(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (ggml_cuda_w4a8_prefill_try_q4k(ctx, src0, src1, dst)) {
        return true;
    }
    if (!q4uig::common_shape_ok(ctx, src0, src1, dst)) {
        return false;
    }
    if (!src0->buffer ||
            ggml_backend_buffer_get_type(src0->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (src0->name[0] != '\0' && strcmp(src0->name, "token_embd.weight") == 0) {
        return false;
    }
    if (!q4uig::check_q4k_uniform_cached(ctx, src0, ctx.stream())) {
        return false;
    }
    return q4uig::run_igemm(ctx, src0, src1, dst, /*is_q4u=*/false);
}

void ggml_cuda_q4u_igemm_on_buffer_free(ggml_backend_buffer_t buffer) {
    if (!buffer) {
        return;
    }
    ggml_cuda_w4a8_prefill_on_buffer_free(buffer);
    std::lock_guard<std::mutex> lk(q4uig::g_unif_mu);
    for (auto it = q4uig::g_unif_map.begin(); it != q4uig::g_unif_map.end(); ) {
        if (it->second.buffer == buffer) {
            it = q4uig::g_unif_map.erase(it);
        } else {
            ++it;
        }
    }
}

#else

bool ggml_cuda_q4u_igemm_try_q4u(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_q4u_igemm_try_q4k(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
void ggml_cuda_q4u_igemm_on_buffer_free(ggml_backend_buffer_t) {}

#endif
