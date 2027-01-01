// Zero-calibration 1-bit bmma (m16n8k256 xor.popc) draft vocabulary screen head
// with fast Tensor-Core Stage-0 dense scoring and exact top-K merge for DFlash-2
// drafting on Ampere (sm_80+).

#ifdef DFLASH2_BMMA_SCREEN_STANDALONE
#include "dflash2-bmma-screen.cuh"
#include "ggml-ait5v.h"
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include "ggml-common.h"
#else
#include "common.cuh"
#include "dflash2-bmma-screen.cuh"
#include "ggml-ait5v.h"
#include "g15-q4u-s4.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "q8p.cuh"
#include "win-vram.h"
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

// ---------------------------------------------------------------------------
// Environment controls & counters
// ---------------------------------------------------------------------------

static bool bm_env_is_false(const char * v) {
    return strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
           strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 ||
           strcmp(v, "no") == 0 || strcmp(v, "NO") == 0;
}

bool ggml_cuda_dflash_bmma_screen_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const char * v = std::getenv("LLAMA_DFLASH_BMMA_SCREEN");
    if (v != nullptr && v[0] != '\0') {
        return !bm_env_is_false(v);
    }
    const char * d = std::getenv("LLAMA_DEFAULTS");
    if (d != nullptr && strcmp(d, "legacy") == 0) {
        return false;
    }
    return true;
#else
    return false;
#endif
}

int ggml_cuda_dflash_bmma_screen_dense() {
    const char * v = std::getenv("LLAMA_DFLASH_BMMA_DENSE");
    if (v == nullptr || v[0] == '\0') {
        return DF2_BMMA_DEFAULT_DENSE;
    }
    char * end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || val < 0) {
        return DF2_BMMA_DEFAULT_DENSE;
    }
    const long clamped = (val > (long) INT_MAX) ? (long) INT_MAX : val;
    return (int) (clamped & ~15L);
}

int ggml_cuda_dflash_bmma_screen_cpw() {
    const char * v = std::getenv("LLAMA_DFLASH_BMMA_CPW");
    if (v == nullptr || v[0] == '\0') {
        return DF2_BMMA_DEFAULT_CPW;
    }
    const int val = std::atoi(v);
    if (val <= 1) {
        return 1;
    }
    if (val <= 2) {
        return 2;
    }
    return 4;
}

bool ggml_cuda_dflash_bmma_screen_type_supported(ggml_type type, int64_t K, int64_t N) {
    if (K < 256 || K > DF2_BMMA_MAX_K || (K % 256) != 0 || N < 16) {
        return false;
    }
    // Check default static+dynamic SMEM budget (<= 49152 B) for prep kernel.
    const size_t prep_smem = (size_t) K * sizeof(float) +
                             ((type == GGML_TYPE_AIT5V_U2_512) ? (8u * (256u + 32u) * sizeof(float) + 64u) : 64u);
    if (prep_smem > 49152u) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_AIT5V_U2_512:
            return (K % AIT5V_BLOCK_K) == 0 && (N % AIT5V_SLAB_ROWS) == 0;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

static std::atomic<uint64_t> g_bmma_fires{0};
static std::atomic<uint64_t> g_bmma_skip_vram{0};

uint64_t ggml_cuda_dflash_bmma_screen_fire_count() {
    return g_bmma_fires.load(std::memory_order_relaxed);
}

uint64_t ggml_cuda_dflash_bmma_screen_skip_vram_count() {
    return g_bmma_skip_vram.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

enum BmTypeTag : int {
    BM_TYPE_AIT5V  = 0,
    BM_TYPE_Q4_K   = 1,
    BM_TYPE_IQ4_XS = 2,
    BM_TYPE_Q4_0   = 3,
    BM_TYPE_Q8_0   = 4,
    BM_TYPE_F16    = 5,
    BM_TYPE_BF16   = 6,
    BM_TYPE_F32    = 7,
};

static int bm_type_tag(ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT5V_U2_512: return BM_TYPE_AIT5V;
        case GGML_TYPE_Q4_K:         return BM_TYPE_Q4_K;
        case GGML_TYPE_IQ4_XS:       return BM_TYPE_IQ4_XS;
        case GGML_TYPE_Q4_0:         return BM_TYPE_Q4_0;
        case GGML_TYPE_Q8_0:         return BM_TYPE_Q8_0;
        case GGML_TYPE_F16:          return BM_TYPE_F16;
        case GGML_TYPE_BF16:         return BM_TYPE_BF16;
        case GGML_TYPE_F32:          return BM_TYPE_F32;
        default:                     return -1;
    }
}

static size_t bm_default_row_bytes(ggml_type type, int K) {
    switch (type) {
        case GGML_TYPE_AIT5V_U2_512: return 0; // slab-packed 16x512
        case GGML_TYPE_Q4_K:         return (size_t) (K / QK_K)  * sizeof(block_q4_K);
        case GGML_TYPE_IQ4_XS:       return (size_t) (K / QK_K)  * sizeof(block_iq4_xs);
        case GGML_TYPE_Q4_0:         return (size_t) (K / QK4_0) * sizeof(block_q4_0);
        case GGML_TYPE_Q8_0:         return (size_t) (K / QK8_0) * sizeof(block_q8_0);
        case GGML_TYPE_F16:          return (size_t) K * sizeof(uint16_t);
        case GGML_TYPE_BF16:         return (size_t) K * sizeof(uint16_t);
        case GGML_TYPE_F32:          return (size_t) K * sizeof(float);
        default:                     return 0;
    }
}

// H256 sign vector and AIT5V odd multipliers (identical to ggml-ait5v.h / ait5v-kern.cuh).
__device__ __constant__ static const uint32_t bm_c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__device__ __constant__ static const uint32_t bm_c_ait5v_k0[4] = {
    AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3
};

__device__ __constant__ static const uint32_t bm_c_ait5v_k1[4] = {
    AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3
};

static constexpr int BM_HB_SMEM_NG_CAP  = 26;   // 3 * 2 * 26 * 32 * 8 B = 39,936 B
static constexpr int BM_STAGE3_CAND_CAP = 4096;
static constexpr int BM_STAGE3_DENSE_CAP = 128;
static constexpr int BM_PREP_SMEM_W     = 256 + 8 * 4;

enum BmPrepMode : int {
    BM_PREP_AIT5V = 0, // H256 rotate -> h_work + Q8 (per-256) + row_valid + optional 3-bitplane b1
    BM_PREP_Q8_32 = 1, // Q8_1 (per-32) + row_valid + optional 3-bitplane b1
    BM_PREP_FLOAT = 2, // row_valid + optional 3-bitplane b1
};

// ---------------------------------------------------------------------------
// Small device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bm_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float bm_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int bm_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t bm_load_u32_b2(const uint8_t * p) {
    const uint16_t * h = reinterpret_cast<const uint16_t *>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t bm_ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ void bm_cp_async_cg16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

__device__ __forceinline__ void bm_cp_async_ca8(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sm_addr), "l"(src) : "memory");
}

__device__ __forceinline__ void bm_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void bm_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void bm_mma_m16n8k32_u8s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void bm_mma_m16n8k32_s8s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bm_ait5v_decode_q4_u8(
        uint32_t w_prev, uint32_t w_cur, uint32_t lane_perm,
        uint32_t k0, uint32_t k1, uint32_t fine_sh3) {
    const uint32_t st = bm_ptx_prmt(w_prev, w_cur, lane_perm);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return (qa + qb) * 3u + fine_sh3;
}

__device__ __forceinline__ void bm_ait5v_unpack_fine_pair_sh3(
        uint32_t p0, uint32_t p1, uint32_t p2, int t, uint32_t & f_lo_sh3, uint32_t & f_hi_sh3) {
    const int sh2 = t << 1;
    f_lo_sh3 = (((p0 >> sh2) & 0x03030303u) << 3) | (((p2 >> t)       & 0x01010101u) << 5);
    f_hi_sh3 = (((p1 >> sh2) & 0x03030303u) << 3) | (((p2 >> (t + 4)) & 0x01010101u) << 5);
}
#endif // __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint64_t bm_warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) {
            v = o;
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t bm_warp_min_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o < v) {
            v = o;
        }
    }
    return v;
}

// Monotonic uint32 mapping of finite float values; tie-breaks by smaller token id.
// Key 0ull is unambiguously reserved as the empty/invalid sentinel (since finite
// -FLT_MAX maps to high32 = 0x00800000u > 0).
__device__ __forceinline__ uint32_t bm_f32_to_ord(float v) {
    if (v == 0.0f) {
        v = 0.0f;
    }
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float bm_ord_to_f32(uint32_t ord) {
    const uint32_t raw = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : (~ord);
    return __uint_as_float(raw);
}

__device__ __forceinline__ uint64_t bm_make_key(float v, int id) {
    return ((uint64_t) bm_f32_to_ord(v) << 32) | (uint64_t) ((uint32_t) (~id));
}

__device__ __forceinline__ uint32_t bm_iq4nl_map4(uint32_t nib4) {
    const uint32_t sel = (nib4 & 0xFu) | ((nib4 >> 4) & 0xF0u) |
                         ((nib4 >> 8) & 0xF00u) | ((nib4 >> 12) & 0xF000u);
    constexpr uint32_t t0 = 0xBFAD9881u; // -127, -104,  -83,  -65
    constexpr uint32_t t1 = 0xF6EADDCFu; //  -49,  -35,  -22,  -10
    constexpr uint32_t t2 = 0x26190D01u; //    1,   13,   25,   38
    constexpr uint32_t t3 = 0x71594535u; //   53,   69,   89,  113
    const uint32_t lo = __byte_perm(t0, t1, sel);
    const uint32_t hi = __byte_perm(t2, t3, sel);
    const uint32_t mask = 0x3210u | ((sel & 0x8888u) >> 1);
    return __byte_perm(lo, hi, mask);
}

__device__ __forceinline__ float bm_iq4nl_val(uint32_t idx) {
    return (float) (int8_t) (bm_iq4nl_map4(idx & 0xFu) & 0xFFu);
}

__device__ __forceinline__ void bm_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j + 0] >> 6) << 4);
    }
}

__device__ __forceinline__ uint32_t bm_ait5v_coarse_u32(uint32_t state, int ph) {
    const uint32_t a  = state * bm_c_ait5v_k0[ph & 3];
    const uint32_t b  = state * bm_c_ait5v_k1[ph & 3];
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}

__device__ __forceinline__ uint32_t bm_ait5v_fine_sh3(const uint32_t * fw_grp, int m) {
    const uint32_t lo_w = (m < 4) ? fw_grp[0] : fw_grp[1];
    return (((lo_w >> ((m & 3) << 1)) & 0x03030303u) << 3) |
           (((fw_grp[2] >> (m & 7)) & 0x01010101u) << 5);
}

__device__ __forceinline__ uint32_t bm_ait5v_state(const uint8_t * sb, int s) {
    return ((uint32_t) sb[(s - 3) & 127] << 24) |
           ((uint32_t) sb[(s - 2) & 127] << 16) |
           ((uint32_t) sb[(s - 1) & 127] << 8)  |
           ((uint32_t) sb[s & 127]);
}

__device__ __forceinline__ float bm_f16_to_f32(uint16_t h) {
    half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ float bm_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

// ---------------------------------------------------------------------------
// 0. Load-time GPU packers -> W_sign [n_vtiles][n_g][32][uint4], row_scale, col_abs
//    Grid: (n_vtiles, n_g), Block: 32 (1 warp per (tile, 256-col group))
//    Note: atomicAdd accumulation into row_scale/col_abs is non-associative across
//    runs, which only affects Stage-1 approximate screening order; Stage-0/Stage-2
//    exact FP32 logits are deterministic.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(32)
k_bmma_pack_ait5v(
        const uint8_t * __restrict__ W,
        uint4         * __restrict__ w_sign,
        float         * __restrict__ row_scale,
        float         * __restrict__ col_abs,
        int n_vocab, int n_g, int tile_offset) {
    const int tile = blockIdx.x + tile_offset;
    const int g    = blockIdx.y;
    const int lane = threadIdx.x;
    const int r    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3

    const int n_blk_k = n_g >> 1;
    const int bi      = g >> 1;
    const int g_half  = g & 1;

    const int v_lo  = tile * 16 + r;
    const int v_hi  = v_lo + 8;
    const bool ok_lo = (v_lo < n_vocab);
    const bool ok_hi = (v_hi < n_vocab);

    const uint8_t * blk = W + ((size_t) tile * (size_t) n_blk_k + (size_t) bi) * AIT5V_BLOCK_BYTES;
    const float d_lo = ok_lo ? bm_f16_to_f32(reinterpret_cast<const uint16_t *>(blk)[r])     : 0.0f;
    const float d_hi = ok_hi ? bm_f16_to_f32(reinterpret_cast<const uint16_t *>(blk)[r + 8]) : 0.0f;
    const uint8_t * cw_lo = blk + AIT5V_SCALE_BYTES + (size_t) r * 128u;
    const uint8_t * cw_hi = blk + AIT5V_SCALE_BYTES + (size_t) (r + 8) * 128u;
    const uint32_t * fw_lo = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) r * AIT5V_FINE_ROW_WORDS;
    const uint32_t * fw_hi = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) (r + 8) * AIT5V_FINE_ROW_WORDS;

    const bool sample_col = (col_abs != nullptr) && ((tile & 63) == 0);
    const float inv_k = 1.0f / (float) (n_g * 256);

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float sum_abs_lo = 0.0f;
    float sum_abs_hi = 0.0f;

    #pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
        uint32_t bits_lo = 0u;
        uint32_t bits_hi = 0u;
        const int s_base = g_half * 64 + k32 * 8 + c * 2;

        #pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
            const int s = s_base + hs;
            const int grp = s >> 3;
            const int m   = s & 7;
            uint32_t q_lo_u = 0u, q_hi_u = 0u;
            if (ok_lo) {
                const uint32_t st = bm_ait5v_state(cw_lo, s);
                q_lo_u = bm_ait5v_coarse_u32(st, s & 3) * 3u + bm_ait5v_fine_sh3(fw_lo + grp * 3, m);
            }
            if (ok_hi) {
                const uint32_t st = bm_ait5v_state(cw_hi, s);
                q_hi_u = bm_ait5v_coarse_u32(st, s & 3) * 3u + bm_ait5v_fine_sh3(fw_hi + grp * 3, m);
            }
            const int bit_base = c * 8 + hs * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vl = ok_lo ? d_lo * ((float) ((q_lo_u >> (j * 8)) & 0xFFu) - AIT5V_CENTRE) : 0.0f;
                float vh = ok_hi ? d_hi * ((float) ((q_hi_u >> (j * 8)) & 0xFFu) - AIT5V_CENTRE) : 0.0f;
                if (!isfinite(vl)) { vl = 0.0f; }
                if (!isfinite(vh)) { vh = 0.0f; }
                if (vl >= 0.0f) { bits_lo |= (1u << (bit_base + j)); }
                if (vh >= 0.0f) { bits_hi |= (1u << (bit_base + j)); }
                const float al = fabsf(vl);
                const float ah = fabsf(vh);
                sum_abs_lo += al;
                sum_abs_hi += ah;
                if (sample_col) {
                    atomicAdd(&col_abs[g * 256 + k32 * 32 + bit_base + j], al + ah);
                }
            }
        }

        bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 1);
        bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 2);
        bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 1);
        bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 2);

        if (k32 == c)     { a0 = bits_lo; a1 = bits_hi; }
        if (k32 == c + 4) { a2 = bits_lo; a3 = bits_hi; }
    }

    w_sign[((size_t) tile * (size_t) n_g + (size_t) g) * 32u + (size_t) lane] = make_uint4(a0, a1, a2, a3);

    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 2);
    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 1);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 2);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 1);
    if (c == 0) {
        if (ok_lo) { atomicAdd(&row_scale[v_lo], sum_abs_lo * inv_k); }
        if (ok_hi) { atomicAdd(&row_scale[v_hi], sum_abs_hi * inv_k); }
    }
}

__device__ __forceinline__ float bm_dequant_elem_row(
        const uint8_t * row_ptr, int k_col, int type_tag) {
    if (type_tag == BM_TYPE_Q4_K) {
        const block_q4_K * b = reinterpret_cast<const block_q4_K *>(row_ptr) + (k_col >> 8);
        const int off  = k_col & 255;
        const int il   = off >> 6;         // 0..3
        const int rem  = off & 63;
        const bool hi  = rem >= 32;
        const int l    = rem & 31;
        uint8_t sc = 0, mn = 0;
        bm_get_scale_min_k4(il * 2 + (hi ? 1 : 0), b->scales, sc, mn);
        const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&b->dm));
        const uint8_t qbyte = b->qs[il * 32 + l];
        const int q = hi ? (qbyte >> 4) : (qbyte & 0x0F);
        return dm.x * (float) sc * (float) q - dm.y * (float) mn;
    } else if (type_tag == BM_TYPE_IQ4_XS) {
        const block_iq4_xs * b = reinterpret_cast<const block_iq4_xs *>(row_ptr) + (k_col >> 8);
        const int off = k_col & 255;
        const int ib  = off >> 5;          // 0..7
        const int rem = off & 31;
        const bool hi = rem >= 16;
        const int l   = rem & 15;
        const int ls  = (int) (((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                               (((b->scales_h >> (2 * ib)) & 3u) << 4)) - 32;
        const float d = bm_f16_to_f32(*(const uint16_t *) &b->d) * (float) ls;
        const uint8_t qbyte = b->qs[ib * 16 + l];
        return d * bm_iq4nl_val(hi ? (qbyte >> 4) : (qbyte & 0x0Fu));
    } else if (type_tag == BM_TYPE_Q4_0) {
        const block_q4_0 * b = reinterpret_cast<const block_q4_0 *>(row_ptr) + (k_col >> 5);
        const int off = k_col & 31;
        const float d = bm_f16_to_f32(*(const uint16_t *) &b->d);
        const uint8_t qbyte = b->qs[off & 15];
        const int q = (off >= 16) ? (int) (qbyte >> 4) : (int) (qbyte & 0x0F);
        return d * (float) (q - 8);
    } else if (type_tag == BM_TYPE_Q8_0) {
        const block_q8_0 * b = reinterpret_cast<const block_q8_0 *>(row_ptr) + (k_col >> 5);
        const float d = bm_f16_to_f32(*(const uint16_t *) &b->d);
        return d * (float) b->qs[k_col & 31];
    } else if (type_tag == BM_TYPE_F16) {
        return bm_f16_to_f32(reinterpret_cast<const uint16_t *>(row_ptr)[k_col]);
    } else if (type_tag == BM_TYPE_BF16) {
        return bm_bf16_to_f32(reinterpret_cast<const uint16_t *>(row_ptr)[k_col]);
    } else {
        return reinterpret_cast<const float *>(row_ptr)[k_col];
    }
}

template <int TYPE_TAG>
__global__ void __launch_bounds__(32)
k_bmma_pack_rowwise(
        const uint8_t * __restrict__ W,
        uint4         * __restrict__ w_sign,
        float         * __restrict__ row_scale,
        float         * __restrict__ col_abs,
        int n_vocab, int n_g, size_t row_bytes, int tile_offset) {
    const int tile = blockIdx.x + tile_offset;
    const int g    = blockIdx.y;
    const int lane = threadIdx.x;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    const int v_lo  = tile * 16 + r;
    const int v_hi  = v_lo + 8;
    const bool ok_lo = (v_lo < n_vocab);
    const bool ok_hi = (v_hi < n_vocab);

    const uint8_t * ptr_lo = ok_lo ? (W + (size_t) v_lo * row_bytes) : nullptr;
    const uint8_t * ptr_hi = ok_hi ? (W + (size_t) v_hi * row_bytes) : nullptr;
    const bool sample_col  = (col_abs != nullptr) && ((tile & 63) == 0);
    const float inv_k = 1.0f / (float) (n_g * 256);

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float sum_abs_lo = 0.0f;
    float sum_abs_hi = 0.0f;

    #pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
        uint32_t bits_lo = 0u;
        uint32_t bits_hi = 0u;
        const int bit_base = c * 8;
        const int k_base   = g * 256 + k32 * 32 + bit_base;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vl = ok_lo ? bm_dequant_elem_row(ptr_lo, k_base + j, TYPE_TAG) : 0.0f;
            float vh = ok_hi ? bm_dequant_elem_row(ptr_hi, k_base + j, TYPE_TAG) : 0.0f;
            if (!isfinite(vl)) { vl = 0.0f; }
            if (!isfinite(vh)) { vh = 0.0f; }
            if (vl >= 0.0f) { bits_lo |= (1u << (bit_base + j)); }
            if (vh >= 0.0f) { bits_hi |= (1u << (bit_base + j)); }
            const float al = fabsf(vl);
            const float ah = fabsf(vh);
            sum_abs_lo += al;
            sum_abs_hi += ah;
            if (sample_col) {
                atomicAdd(&col_abs[k_base + j], al + ah);
            }
        }

        bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 1);
        bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 2);
        bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 1);
        bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 2);

        if (k32 == c)     { a0 = bits_lo; a1 = bits_hi; }
        if (k32 == c + 4) { a2 = bits_lo; a3 = bits_hi; }
    }

    w_sign[((size_t) tile * (size_t) n_g + (size_t) g) * 32u + (size_t) lane] = make_uint4(a0, a1, a2, a3);

    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 2);
    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 1);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 2);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 1);
    if (c == 0) {
        if (ok_lo) { atomicAdd(&row_scale[v_lo], sum_abs_lo * inv_k); }
        if (ok_hi) { atomicAdd(&row_scale[v_hi], sum_abs_hi * inv_k); }
    }
}

__global__ void __launch_bounds__(256)
k_bmma_normalize_col_abs(float * __restrict__ col_abs, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sum = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float v = col_abs[i];
        if (isfinite(v) && v > 0.0f) {
            sum += v;
        }
    }
    sum = bm_warp_sum_f32(sum);
    __shared__ float s_w[8];
    if (lane == 0) { s_w[warp] = sum; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        v = bm_warp_sum_f32(v);
        if (lane == 0) {
            const float mean = v / (float) K;
            s_w[0] = (isfinite(mean) && mean > 0.0f) ? (1.0f / mean) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_mean = s_w[0];
    for (int i = tid; i < K; i += 256) {
        const float v = col_abs[i];
        if (inv_mean > 0.0f && isfinite(v) && v > 0.0f) {
            col_abs[i] = v * inv_mean;
        } else {
            col_abs[i] = 1.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Prep + fused Stage-0 Q8 quantization + 3-bitplane greedy residual binary coding
//    For AIT5V_U2_512, also applies H256 Walsh-Hadamard rotation into h_work and
//    quantizes each rotated H256 block into (h_q8, h_xd, h_xs).
//    For Q4_K / IQ4_XS / Q4_0 / Q8_0, quantizes each 32-elem sub-block into Q8_1
//    (h_q8, h_xd, h_xs).
//    Tracks exact per-row finiteness in h_row_valid[row].
//    Grid: (out_rows), Block: 256 (8 warps)
//    Dynamic SMEM: do_b1 ? (K * sizeof(float)) : 0
// ---------------------------------------------------------------------------

template <int PREP_MODE>
__global__ void __launch_bounds__(256)
k_bmma_prep_quant_b1(
        const float * __restrict__ h_in,
        float       * __restrict__ h_work,      // non-null when PREP_MODE == BM_PREP_AIT5V
        int8_t      * __restrict__ h_q8,        // nullable when !do_q8
        float       * __restrict__ h_xd,        // nullable when !do_q8
        float       * __restrict__ h_xs,        // nullable when !do_q8
        int32_t     * __restrict__ h_row_valid, // [out_rows]
        const float * __restrict__ col_abs,
        uint2       * __restrict__ h_bits,      // [3][n_bt][n_g][32]
        float       * __restrict__ h_alpha,     // [3][DF2_BMMA_MAX_ROWS]
        int out_rows, int K, int n_g, int n_bt, int do_q8, int do_b1) {
    const int row = blockIdx.x;
    if (row >= out_rows) { return; }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float s_res[]; // [K] when do_b1 != 0
    __shared__ float s_sum[8];
    __shared__ int   s_bad[8];
    __shared__ __align__(16) float s_fwht[PREP_MODE == BM_PREP_AIT5V ? 8 : 1][PREP_MODE == BM_PREP_AIT5V ? BM_PREP_SMEM_W : 1];

    const float * src = h_in + (size_t) row * (size_t) K;
    int local_bad = 0;

    if constexpr (PREP_MODE == BM_PREP_AIT5V) {
        float * dst = (h_work != nullptr) ? (h_work + (size_t) row * (size_t) K) : nullptr;
        const int s_st = (lane << 2) + ((lane >> 3) << 2);
        const int s_ld = (lane << 3) + ((lane >> 2) << 2);
        const uint32_t sw = bm_c_sign_bits[lane >> 2];
        const int sb = (lane & 3) << 3;
        constexpr float nrm = 0.0625f;
        float * s = s_fwht[warp];

        for (int hb = warp; hb < n_g; hb += 8) {
            const float4 * xp = reinterpret_cast<const float4 *>(src + hb * 256);
            *reinterpret_cast<float4 *>(s + s_st)              = __ldg(xp + lane);
            *reinterpret_cast<float4 *>(s + (128 + 16) + s_st) = __ldg(xp + 32 + lane);
            __syncwarp();
            const float4 f0 = *reinterpret_cast<const float4 *>(s + s_ld);
            const float4 f1 = *reinterpret_cast<const float4 *>(s + s_ld + 4);

            float v[8];
            v[0] = f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm);
            v[1] = f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm);
            v[2] = f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm);
            v[3] = f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm);
            v[4] = f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm);
            v[5] = f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm);
            v[6] = f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm);
            v[7] = f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm);

            float t0, t1;
            t0 = v[0] + v[1]; t1 = v[0] - v[1]; v[0] = t0; v[1] = t1;
            t0 = v[2] + v[3]; t1 = v[2] - v[3]; v[2] = t0; v[3] = t1;
            t0 = v[4] + v[5]; t1 = v[4] - v[5]; v[4] = t0; v[5] = t1;
            t0 = v[6] + v[7]; t1 = v[6] - v[7]; v[6] = t0; v[7] = t1;

            t0 = v[0] + v[2]; t1 = v[0] - v[2]; v[0] = t0; v[2] = t1;
            t0 = v[1] + v[3]; t1 = v[1] - v[3]; v[1] = t0; v[3] = t1;
            t0 = v[4] + v[6]; t1 = v[4] - v[6]; v[4] = t0; v[6] = t1;
            t0 = v[5] + v[7]; t1 = v[5] - v[7]; v[5] = t0; v[7] = t1;

            t0 = v[0] + v[4]; t1 = v[0] - v[4]; v[0] = t0; v[4] = t1;
            t0 = v[1] + v[5]; t1 = v[1] - v[5]; v[1] = t0; v[5] = t1;
            t0 = v[2] + v[6]; t1 = v[2] - v[6]; v[2] = t0; v[6] = t1;
            t0 = v[3] + v[7]; t1 = v[3] - v[7]; v[3] = t0; v[7] = t1;

            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                const bool hi = (lane & mask) != 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
                    v[k] = hi ? (o - v[k]) : (v[k] + o);
                }
            }

            const int base = hb * 256 + lane * 8;
            if (dst != nullptr) {
                *reinterpret_cast<float4 *>(dst + base + 0) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4 *>(dst + base + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (!isfinite(v[k])) { local_bad = 1; }
                if (do_b1) {
                    s_res[base + k] = v[k] * __ldg(&col_abs[base + k]);
                }
            }
            if (do_q8 && h_q8 != nullptr) {
                float amax = fmaxf(
                    fmaxf(fmaxf(isfinite(v[0]) ? fabsf(v[0]) : 0.0f, isfinite(v[1]) ? fabsf(v[1]) : 0.0f),
                          fmaxf(isfinite(v[2]) ? fabsf(v[2]) : 0.0f, isfinite(v[3]) ? fabsf(v[3]) : 0.0f)),
                    fmaxf(fmaxf(isfinite(v[4]) ? fabsf(v[4]) : 0.0f, isfinite(v[5]) ? fabsf(v[5]) : 0.0f),
                          fmaxf(isfinite(v[6]) ? fabsf(v[6]) : 0.0f, isfinite(v[7]) ? fabsf(v[7]) : 0.0f)));
                amax = bm_warp_max_f32(amax);
                const float d_x   = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int sum_q = 0;
                uint32_t p0 = 0u, p1 = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int qi = (isfinite(v[k]) && inv_s > 0.0f)
                        ? max(-127, min(127, __float2int_rn(v[k] * inv_s))) : 0;
                    sum_q += qi;
                    p0 |= ((uint32_t)(uint8_t)(int8_t) qi) << (k << 3);
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int qi = (isfinite(v[k + 4]) && inv_s > 0.0f)
                        ? max(-127, min(127, __float2int_rn(v[k + 4] * inv_s))) : 0;
                    sum_q += qi;
                    p1 |= ((uint32_t)(uint8_t)(int8_t) qi) << (k << 3);
                }
                *reinterpret_cast<uint2 *>(h_q8 + (size_t) row * (size_t) K + (size_t) base) = make_uint2(p0, p1);
                sum_q = bm_warp_sum_i32(sum_q);
                if (lane == 0) {
                    const size_t job = (size_t) row * (size_t) n_g + (size_t) hb;
                    h_xd[job] = d_x;
                    h_xs[job] = (float) sum_q * d_x;
                }
            }
        }
    } else if constexpr (PREP_MODE == BM_PREP_Q8_32) {
        const size_t n_sb = (size_t) n_g * 8u;
        for (int g = 0; g < n_g; ++g) {
            const int idx = g * 256 + tid;
            const float x = __ldg(&src[idx]);
            const bool ok = isfinite(x);
            if (!ok) { local_bad = 1; }
            if (do_b1) {
                s_res[idx] = x * __ldg(&col_abs[idx]);
            }
            if (do_q8 && h_q8 != nullptr) {
                const float amax  = bm_warp_max_f32(ok ? fabsf(x) : 0.0f);
                const float d_x   = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = (ok && inv_s > 0.0f) ? max(-127, min(127, __float2int_rn(x * inv_s))) : 0;
                h_q8[(size_t) row * (size_t) K + (size_t) idx] = (int8_t) qi;
                const int sum_q = bm_warp_sum_i32(qi);
                if (lane == 0) {
                    const size_t job = (size_t) row * n_sb + (size_t) g * 8u + (size_t) warp;
                    h_xd[job] = d_x;
                    h_xs[job] = (float) sum_q * d_x;
                }
            }
        }
    } else { // BM_PREP_FLOAT
        for (int k = tid; k < K; k += 256) {
            const float x = __ldg(&src[k]);
            if (!isfinite(x)) { local_bad = 1; }
            if (do_b1) {
                s_res[k] = x * __ldg(&col_abs[k]);
            }
        }
    }

    // Reduce row finiteness flag across all 8 warps.
    const int warp_bad = (__any_sync(0xffffffffu, local_bad != 0)) ? 1 : 0;
    if (lane == 0) { s_bad[warp] = warp_bad; }
    __syncthreads();
    if (tid == 0 && h_row_valid != nullptr) {
        const int any_bad = s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3] |
                            s_bad[4] | s_bad[5] | s_bad[6] | s_bad[7];
        h_row_valid[row] = (any_bad == 0) ? 1 : 0;
    }

    if (!do_b1) {
        return;
    }

    const int bt      = row >> 3;
    const int r_in_bt = row & 7;
    const int half_k  = tid >> 7;        // 0 (k=0..127) or 1 (k=128..255)
    const int dest_c  = (tid >> 5) & 3;  // 0..3
    const int bit_j   = tid & 31;
    const int dst_lane = (r_in_bt << 2) | dest_c;
    const float inv_k = 1.0f / (float) K;

    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        float sa = 0.0f;
        for (int g = 0; g < n_g; ++g) {
            const float rv = s_res[g * 256 + tid];
            sa += isfinite(rv) ? fabsf(rv) : 0.0f;
        }
        sa = bm_warp_sum_f32(sa);
        if (lane == 0) { s_sum[warp] = sa; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? s_sum[tid] : 0.0f;
            v = bm_warp_sum_f32(v);
            if (tid == 0) {
                const float alpha = v * inv_k;
                s_sum[0] = alpha;
                h_alpha[p * DF2_BMMA_MAX_ROWS + row] = alpha;
            }
        }
        __syncthreads();
        const float alpha = s_sum[0];

        for (int g = 0; g < n_g; ++g) {
            const int idx = g * 256 + tid;
            const float rv = s_res[idx];
            const uint32_t sgn = (rv >= 0.0f) ? 1u : 0u;
            const uint32_t mask = __ballot_sync(0xffffffffu, sgn != 0u);
            if (bit_j == 0) {
                uint32_t * slot = reinterpret_cast<uint32_t *>(
                    &h_bits[(((size_t) p * (size_t) n_bt + (size_t) bt) * (size_t) n_g + (size_t) g) * 32u + (size_t) dst_lane]);
                slot[half_k] = mask;
            }
            s_res[idx] = rv - (sgn ? alpha : -alpha);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. Exact single-row and batched-row dot product helpers (Stage 0 & Stage 2)
// ---------------------------------------------------------------------------

template <int TYPE_TAG, int BR, bool USE_LDG = true>
__device__ __forceinline__ void bm_dot_row_multi(
        const uint8_t * __restrict__ W,
        int                          vid,
        int                          K,
        int                          n_g,
        size_t                       row_bytes,
        const float * __restrict__   h_base, // [out_rows, K] starting at r0
        int                          r_cnt,
        int                          lane,
        float                        (&acc)[BR]) {
    auto load_f4 = [](const float * p) -> float4 {
        if constexpr (USE_LDG) {
            return __ldg(reinterpret_cast<const float4 *>(p));
        } else {
            return *reinterpret_cast<const float4 *>(p);
        }
    };
    #pragma unroll
    for (int br = 0; br < BR; ++br) {
        acc[br] = 0.0f;
    }

    if constexpr (TYPE_TAG == BM_TYPE_AIT5V) {
        const int n_blk_k = n_g >> 1;
        const int slab    = vid >> 4;
        const int r_in    = vid & 15;
        for (int bi = 0; bi < n_blk_k; ++bi) {
            const uint8_t * blk = W + ((size_t) slab * (size_t) n_blk_k + (size_t) bi) * AIT5V_BLOCK_BYTES;
            const float d = bm_f16_to_f32(reinterpret_cast<const uint16_t *>(blk)[r_in]);
            const uint8_t  * cw = blk + AIT5V_SCALE_BYTES + (size_t) r_in * 128u;
            const uint32_t * fw = reinterpret_cast<const uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) r_in * AIT5V_FINE_ROW_WORDS;
            float sum_qx[BR];
            float sum_x[BR];
            #pragma unroll
            for (int br = 0; br < BR; ++br) { sum_qx[br] = 0.0f; sum_x[br] = 0.0f; }

            #pragma unroll 4
            for (int step_it = 0; step_it < 4; ++step_it) {
                const int s = lane + step_it * 32;
                const uint32_t st = bm_ait5v_state(cw, s);
                const uint32_t q_u32 = bm_ait5v_coarse_u32(st, s & 3) * 3u +
                                       bm_ait5v_fine_sh3(fw + (s >> 3) * 3, s & 7);
                const float q0 = (float) ( q_u32        & 0xFFu);
                const float q1 = (float) ((q_u32 >>  8) & 0xFFu);
                const float q2 = (float) ((q_u32 >> 16) & 0xFFu);
                const float q3 = (float) ((q_u32 >> 24) & 0xFFu);
                const int k0 = bi * 512 + s * 4;
                #pragma unroll
                for (int br = 0; br < BR; ++br) {
                    if (br < r_cnt) {
                        const float4 xv = load_f4(h_base + (size_t) br * (size_t) K + k0);
                        sum_qx[br] = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, sum_qx[br]))));
                        sum_x[br] += xv.x + xv.y + xv.z + xv.w;
                    }
                }
            }
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    acc[br] = fmaf(d, fmaf(-AIT5V_CENTRE, sum_x[br], sum_qx[br]), acc[br]);
                }
            }
        }
    } else if constexpr (TYPE_TAG == BM_TYPE_Q4_K) {
        const block_q4_K * row = reinterpret_cast<const block_q4_K *>(W + (size_t) vid * row_bytes);
        const int il = lane >> 3; // 0..3
        const int ir = lane & 7;  // 0..7
        for (int g = 0; g < n_g; ++g) {
            const block_q4_K * b = row + g;
            const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&b->dm));
            uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            bm_get_scale_min_k4(il * 2 + 0, b->scales, sc0, mn0);
            bm_get_scale_min_k4(il * 2 + 1, b->scales, sc1, mn1);
            const float d1 = dm.x * (float) sc0;
            const float m1 = dm.y * (float) mn0;
            const float d2 = dm.x * (float) sc1;
            const float m2 = dm.y * (float) mn1;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t *>(b->qs + il * 32 + ir * 4));
            const float ql0 = (float) ((qw      ) & 0x0Fu);
            const float ql1 = (float) ((qw >>  8) & 0x0Fu);
            const float ql2 = (float) ((qw >> 16) & 0x0Fu);
            const float ql3 = (float) ((qw >> 24) & 0x0Fu);
            const float qh0 = (float) ((qw >>  4) & 0x0Fu);
            const float qh1 = (float) ((qw >> 12) & 0x0Fu);
            const float qh2 = (float) ((qw >> 20) & 0x0Fu);
            const float qh3 = (float) ((qw >> 28) & 0x0Fu);
            const int k0 = g * 256 + il * 64 + ir * 4;
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    const float * xp = h_base + (size_t) br * (size_t) K + k0;
                    const float4 xlo = load_f4(xp);
                    const float4 xhi = load_f4(xp + 32);
                    const float sq_lo = fmaf(ql0, xlo.x, fmaf(ql1, xlo.y, fmaf(ql2, xlo.z, ql3 * xlo.w)));
                    const float sx_lo = xlo.x + xlo.y + xlo.z + xlo.w;
                    const float sq_hi = fmaf(qh0, xhi.x, fmaf(qh1, xhi.y, fmaf(qh2, xhi.z, qh3 * xhi.w)));
                    const float sx_hi = xhi.x + xhi.y + xhi.z + xhi.w;
                    acc[br] = fmaf(d1, sq_lo, fmaf(-m1, sx_lo, fmaf(d2, sq_hi, fmaf(-m2, sx_hi, acc[br]))));
                }
            }
        }
    } else if constexpr (TYPE_TAG == BM_TYPE_IQ4_XS) {
        const block_iq4_xs * row = reinterpret_cast<const block_iq4_xs *>(W + (size_t) vid * row_bytes);
        const int ib = lane >> 2; // 0..7 (4 contiguous lanes per 32-elem sub-block)
        const int il = lane & 3;  // 0..3 (contiguous 16 B qs & 64 B x loads)
        for (int g = 0; g < n_g; ++g) {
            const block_iq4_xs * b = row + g;
            const int ls = (int) (((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                  (((b->scales_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float d = bm_f16_to_f32(*(const uint16_t *) &b->d) * (float) ls;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t *>(b->qs + ib * 16 + il * 4));
            const uint32_t m_lo = bm_iq4nl_map4(qw);
            const uint32_t m_hi = bm_iq4nl_map4(qw >> 4);
            const float ql0 = (float) (int8_t) ( m_lo        & 0xFFu);
            const float ql1 = (float) (int8_t) ((m_lo >>  8) & 0xFFu);
            const float ql2 = (float) (int8_t) ((m_lo >> 16) & 0xFFu);
            const float ql3 = (float) (int8_t) ((m_lo >> 24) & 0xFFu);
            const float qh0 = (float) (int8_t) ( m_hi        & 0xFFu);
            const float qh1 = (float) (int8_t) ((m_hi >>  8) & 0xFFu);
            const float qh2 = (float) (int8_t) ((m_hi >> 16) & 0xFFu);
            const float qh3 = (float) (int8_t) ((m_hi >> 24) & 0xFFu);
            const int k0 = g * 256 + ib * 32 + il * 4;
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    const float * xp = h_base + (size_t) br * (size_t) K + k0;
                    const float4 xlo = load_f4(xp);
                    const float4 xhi = load_f4(xp + 16);
                    const float dot = fmaf(ql0, xlo.x, fmaf(ql1, xlo.y, fmaf(ql2, xlo.z, fmaf(ql3, xlo.w,
                                      fmaf(qh0, xhi.x, fmaf(qh1, xhi.y, fmaf(qh2, xhi.z, qh3 * xhi.w)))))));
                    acc[br] = fmaf(d, dot, acc[br]);
                }
            }
        }
    } else if constexpr (TYPE_TAG == BM_TYPE_Q4_0) {
        const block_q4_0 * row = reinterpret_cast<const block_q4_0 *>(W + (size_t) vid * row_bytes);
        const int n_blk = K >> 5;
        const int sub   = lane & 3;
        for (int bi = lane >> 2; bi < n_blk; bi += 8) {
            const block_q4_0 * b = row + bi;
            const float d = bm_f16_to_f32(*(const uint16_t *) &b->d);
            uint32_t qw;
            memcpy(&qw, b->qs + sub * 4, sizeof(qw));
            const float ql0 = (float) ((int) ((qw      ) & 0x0Fu) - 8);
            const float ql1 = (float) ((int) ((qw >>  8) & 0x0Fu) - 8);
            const float ql2 = (float) ((int) ((qw >> 16) & 0x0Fu) - 8);
            const float ql3 = (float) ((int) ((qw >> 24) & 0x0Fu) - 8);
            const float qh0 = (float) ((int) ((qw >>  4) & 0x0Fu) - 8);
            const float qh1 = (float) ((int) ((qw >> 12) & 0x0Fu) - 8);
            const float qh2 = (float) ((int) ((qw >> 20) & 0x0Fu) - 8);
            const float qh3 = (float) ((int) ((qw >> 28) & 0x0Fu) - 8);
            const int k0 = bi * 32 + sub * 4;
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    const float * xp = h_base + (size_t) br * (size_t) K + k0;
                    const float4 xlo = load_f4(xp);
                    const float4 xhi = load_f4(xp + 16);
                    const float dot = fmaf(ql0, xlo.x, fmaf(ql1, xlo.y, fmaf(ql2, xlo.z, fmaf(ql3, xlo.w,
                                      fmaf(qh0, xhi.x, fmaf(qh1, xhi.y, fmaf(qh2, xhi.z, qh3 * xhi.w)))))));
                    acc[br] = fmaf(d, dot, acc[br]);
                }
            }
        }
    } else if constexpr (TYPE_TAG == BM_TYPE_Q8_0) {
        const block_q8_0 * row = reinterpret_cast<const block_q8_0 *>(W + (size_t) vid * row_bytes);
        const int n_blk = K >> 5;
        const int sub   = lane & 3;
        for (int bi = lane >> 2; bi < n_blk; bi += 8) {
            const block_q8_0 * b = row + bi;
            const float d = bm_f16_to_f32(*(const uint16_t *) &b->d);
            const int8_t * qs = b->qs + sub * 8;
            const int k0 = bi * 32 + sub * 8;
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    const float * xp = h_base + (size_t) br * (size_t) K + k0;
                    const float4 x0 = load_f4(xp);
                    const float4 x1 = load_f4(xp + 4);
                    const float dot = fmaf((float) qs[0], x0.x, fmaf((float) qs[1], x0.y,
                                      fmaf((float) qs[2], x0.z, fmaf((float) qs[3], x0.w,
                                      fmaf((float) qs[4], x1.x, fmaf((float) qs[5], x1.y,
                                      fmaf((float) qs[6], x1.z, (float) qs[7] * x1.w)))))));
                    acc[br] = fmaf(d, dot, acc[br]);
                }
            }
        }
    } else if constexpr (TYPE_TAG == BM_TYPE_F16 || TYPE_TAG == BM_TYPE_BF16) {
        const uint16_t * row = reinterpret_cast<const uint16_t *>(W + (size_t) vid * row_bytes);
        for (int k = lane * 4; k < K; k += 128) {
            const uint2 u = __ldg(reinterpret_cast<const uint2 *>(row + k));
            float w0, w1, w2, w3;
            if constexpr (TYPE_TAG == BM_TYPE_F16) {
                const float2 p0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
                w0 = p0.x; w1 = p0.y; w2 = p1.x; w3 = p1.y;
            } else {
                w0 = bm_bf16_to_f32((uint16_t) (u.x & 0xFFFFu));
                w1 = bm_bf16_to_f32((uint16_t) (u.x >> 16));
                w2 = bm_bf16_to_f32((uint16_t) (u.y & 0xFFFFu));
                w3 = bm_bf16_to_f32((uint16_t) (u.y >> 16));
            }
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    const float4 xv = load_f4(h_base + (size_t) br * (size_t) K + k);
                    acc[br] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[br]))));
                }
            }
        }
    } else { // BM_TYPE_F32
        const float * row = reinterpret_cast<const float *>(W + (size_t) vid * row_bytes);
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg(reinterpret_cast<const float4 *>(row + k));
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br < r_cnt) {
                    const float4 xv = load_f4(h_base + (size_t) br * (size_t) K + k);
                    acc[br] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[br]))));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Stage 0: Fast Native Tensor-Core IMMA (quantized) / Tiled FP32 (float)
//    dense scoring over [d0, d0 + cur_n_dense) -> dense_scores [out_rows, cur_n_dense],
//    followed by lazy single-winner rescan top-K into dense_part_{ids,vals}.
// ---------------------------------------------------------------------------

template <int NTILES>
__global__ void __launch_bounds__(128, NTILES == 1 ? 6 : 5)
k_bmma_stage0_imma_ait5v(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ h_q8,
        const float   * __restrict__ h_xd,
        const float   * __restrict__ h_xs,
        float         * __restrict__ dense_scores, // [out_rows, cur_n_dense]
        int d0, int cur_n_dense, int n_vtiles, int K, int out_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NTILES == 1 || NTILES == 2, "NTILES in {1,2}");
    const int loc_slab = blockIdx.x;
    const int slab     = (d0 >> 4) + loc_slab;
    if (slab >= n_vtiles || loc_slab * 16 >= cur_n_dense) { return; }

    const int r0    = blockIdx.y * (NTILES * 8);
    const int r_cnt = min(NTILES * 8, out_rows - r0);
    if (r_cnt <= 0) { return; }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int n_blk  = K >> 9;
    const int n_h256 = K >> 8;
    const size_t slab_bytes = (size_t) n_blk * AIT5V_BLOCK_BYTES;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_bytes;
    const bool aligned16 = (((uintptr_t) W) & 15u) == 0u;

    __shared__ __align__(16) uint8_t s_ring[2][AIT5V_BLOCK_BYTES];

    const uint32_t k0_t   = bm_c_ait5v_k0[t];
    const uint32_t k1_t   = bm_c_ait5v_k1[t];
    const uint32_t perm_t = 0x1234u + 0x1111u * (uint32_t) t;
    constexpr float neg_c = -AIT5V_CENTRE;

    auto stage_cta128 = [&](uint8_t * dst_sm, const uint8_t * src_gm) {
        if (aligned16) {
            const uint32_t sm_base = (uint32_t) __cvta_generic_to_shared(dst_sm);
            #pragma unroll
            for (int i = tid; i < 322; i += 128) {
                bm_cp_async_cg16(sm_base + (uint32_t) (i * 16), src_gm + (size_t) i * 16u);
            }
            bm_cp_async_commit();
        } else {
            for (int i = tid; i < 322; i += 128) {
                uint32_t tmp[4];
                memcpy(tmp, src_gm + (size_t) i * 16u, 16);
                *reinterpret_cast<uint4 *>(dst_sm + i * 16) = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int h256   = warp >> 1; // warps 0,1 -> H256 #0; warps 2,3 -> H256 #1
    const int sub    = warp & 1;  // sub=0 -> groups 0..3; sub=1 -> groups 4..7
    const int g_base = h256 * 8 + sub * 4;

    int stage = 0;
    if (n_blk > 0) {
        stage_cta128(s_ring[0], slab_ptr);
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        if (aligned16) {
            bm_cp_async_wait<0>();
        }
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage_cta128(s_ring[stage ^ 1], slab_ptr + (size_t) (blk + 1) * AIT5V_BLOCK_BYTES);
        }

        const uint8_t  * cur = s_ring[stage];
        const uint16_t * sd  = reinterpret_cast<const uint16_t *>(cur);
        const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(cur + AIT5V_SCALE_BYTES) + g * 32;
        const uint32_t * cw1 = cw0 + 8 * 32;
        const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(cur + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + g * 48;
        const uint32_t * fw1 = fw0 + 8 * 48;

        const float d_lo = bm_f16_to_f32(sd[g]);
        const float d_hi = bm_f16_to_f32(sd[g + 8]);

        uint32_t wp0 = cw0[(g_base * 2 - 1) & 31];
        uint32_t wp1 = cw1[(g_base * 2 - 1) & 31];

        // 4 MMAs = 128 elems, u8 in [0..236], |s8| <= 127 => |c| <= 3,836,416 < 2^22 -> bit-exact bias I2F.
        int c_int[NTILES][4];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            c_int[nt][0] = 0x4B400000; c_int[nt][1] = 0x4B400000;
            c_int[nt][2] = 0x4B400000; c_int[nt][3] = 0x4B400000;
        }

        #pragma unroll 2
        for (int j_loc = 0; j_loc < 4; ++j_loc) {
            const int grp = g_base + j_loc;
            const uint32_t w0_a = cw0[grp * 2 + 0], w0_b = cw0[grp * 2 + 1];
            const uint32_t w1_a = cw1[grp * 2 + 0], w1_b = cw1[grp * 2 + 1];
            uint32_t f0_lo, f0_hi, f1_lo, f1_hi;
            bm_ait5v_unpack_fine_pair_sh3(fw0[grp * 3 + 0], fw0[grp * 3 + 1], fw0[grp * 3 + 2], t, f0_lo, f0_hi);
            bm_ait5v_unpack_fine_pair_sh3(fw1[grp * 3 + 0], fw1[grp * 3 + 1], fw1[grp * 3 + 2], t, f1_lo, f1_hi);

            uint32_t a[4];
            a[0] = bm_ait5v_decode_q4_u8(wp0,  w0_a, perm_t, k0_t, k1_t, f0_lo);
            a[1] = bm_ait5v_decode_q4_u8(wp1,  w1_a, perm_t, k0_t, k1_t, f1_lo);
            a[2] = bm_ait5v_decode_q4_u8(w0_a, w0_b, perm_t, k0_t, k1_t, f0_hi);
            a[3] = bm_ait5v_decode_q4_u8(w1_a, w1_b, perm_t, k0_t, k1_t, f1_hi);
            wp0 = w0_b;
            wp1 = w1_b;

            const int k_off = blk * 512 + grp * 32;
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok_loc = nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (tok_loc < r_cnt) {
                    const uint32_t * xp = reinterpret_cast<const uint32_t *>(h_q8 + (size_t) (r0 + tok_loc) * (size_t) K + k_off);
                    b0 = __ldg(xp + t);
                    b1 = __ldg(xp + 4 + t);
                }
                bm_mma_m16n8k32_u8s8(c_int[nt], a, b0, b1);
            }
        }

        const int h_idx = blk * 2 + h256;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0_loc = nt * 8 + 2 * t;
            const int c1_loc = c0_loc + 1;
            if (c0_loc < r_cnt) {
                const int gr0   = r0 + c0_loc;
                const float xd0 = __ldg(h_xd + (size_t) gr0 * (size_t) n_h256 + h_idx);
                const float c0  = (sub == 0) ? (__ldg(h_xs + (size_t) gr0 * (size_t) n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][0] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][0]), 12582912.0f), xd0, c0), acc[nt][0]);
                acc[nt][2] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][2]), 12582912.0f), xd0, c0), acc[nt][2]);
            }
            if (c1_loc < r_cnt) {
                const int gr1   = r0 + c1_loc;
                const float xd1 = __ldg(h_xd + (size_t) gr1 * (size_t) n_h256 + h_idx);
                const float c1  = (sub == 0) ? (__ldg(h_xs + (size_t) gr1 * (size_t) n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][1] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][1]), 12582912.0f), xd1, c1), acc[nt][1]);
                acc[nt][3] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][3]), 12582912.0f), xd1, c1), acc[nt][3]);
            }
        }
        stage ^= 1;
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    constexpr int W_STRIDE = NTILES * 128;
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 0] = acc[nt][0];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 1] = acc[nt][1];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 2] = acc[nt][2];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 3] = acc[nt][3];
    }
    __syncthreads();
    if (warp == 0) {
        const int loc_lo = loc_slab * 16 + g;
        const int loc_hi = loc_lo + 8;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int base = nt * 128 + lane * 4;
            const float v0 = s_red[base + 0] + s_red[W_STRIDE + base + 0] + s_red[2 * W_STRIDE + base + 0] + s_red[3 * W_STRIDE + base + 0];
            const float v1 = s_red[base + 1] + s_red[W_STRIDE + base + 1] + s_red[2 * W_STRIDE + base + 1] + s_red[3 * W_STRIDE + base + 1];
            const float v2 = s_red[base + 2] + s_red[W_STRIDE + base + 2] + s_red[2 * W_STRIDE + base + 2] + s_red[3 * W_STRIDE + base + 2];
            const float v3 = s_red[base + 3] + s_red[W_STRIDE + base + 3] + s_red[2 * W_STRIDE + base + 3] + s_red[3 * W_STRIDE + base + 3];
            const int c0_loc = nt * 8 + 2 * t;
            const int c1_loc = c0_loc + 1;
            if (c0_loc < r_cnt) {
                const size_t roff = (size_t) (r0 + c0_loc) * (size_t) cur_n_dense;
                if (loc_lo < cur_n_dense) { dense_scores[roff + loc_lo] = v0; }
                if (loc_hi < cur_n_dense) { dense_scores[roff + loc_hi] = v2; }
            }
            if (c1_loc < r_cnt) {
                const size_t roff = (size_t) (r0 + c1_loc) * (size_t) cur_n_dense;
                if (loc_lo < cur_n_dense) { dense_scores[roff + loc_lo] = v1; }
                if (loc_hi < cur_n_dense) { dense_scores[roff + loc_hi] = v3; }
            }
        }
    }
#else
    (void) W; (void) h_q8; (void) h_xd; (void) h_xs; (void) dense_scores;
    (void) d0; (void) cur_n_dense; (void) n_vtiles; (void) K; (void) out_rows;
#endif
}

// Generic 4-warp per-warp double-buffered IMMA kernel for row-wise quantized types:
// Q4_K (144 B / 256), IQ4_XS (136 B -> 144 B padded / 256), Q4_0 (144 B / 256), Q8_0 (272 B / 256).
template <int TYPE_TAG, int NTILES>
__global__ void __launch_bounds__(128)
k_bmma_stage0_imma_rowwise(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ h_q8,
        const float   * __restrict__ h_xd,
        const float   * __restrict__ h_xs,
        float         * __restrict__ dense_scores, // [out_rows, cur_n_dense]
        int d0, int cur_n_dense, int n_vocab, int K, int n_g, size_t row_bytes, int out_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NTILES == 1 || NTILES == 2, "NTILES in {1,2}");
    constexpr int UNIT_B    = (TYPE_TAG == BM_TYPE_Q4_K)   ? 144 :
                              (TYPE_TAG == BM_TYPE_IQ4_XS) ? 136 :
                              (TYPE_TAG == BM_TYPE_Q4_0)   ? 144 : 272;
    constexpr int STRIDE_B  = (TYPE_TAG == BM_TYPE_Q8_0)   ? 272 : 144;
    constexpr bool USE_CA8  = (TYPE_TAG == BM_TYPE_IQ4_XS);
    constexpr int CHUNK_B   = USE_CA8 ? 8 : 16;
    constexpr int N_CHUNKS  = UNIT_B / CHUNK_B; // 9 (Q4_K/Q4_0), 17 (IQ4_XS/Q8_0)
    constexpr int TOT_COPY  = 16 * N_CHUNKS;

    const int loc_base = blockIdx.x * 16;
    if (loc_base >= cur_n_dense) { return; }
    const int vid_base = d0 + loc_base;

    const int r0    = blockIdx.y * (NTILES * 8);
    const int r_cnt = min(NTILES * 8, out_rows - r0);
    if (r_cnt <= 0) { return; }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_r  = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const size_t n_sb = (size_t) n_g * 8u;
    const bool aligned = ((((uintptr_t) W) | row_bytes) & (size_t) (CHUNK_B - 1)) == 0u;

    __shared__ __align__(16) uint8_t s_ring[4][2][16 * STRIDE_B];

    auto load_stage = [&](int stage, int g_idx) {
        uint8_t * dst_buf = s_ring[warp][stage];
        const uint32_t sm_base = (uint32_t) __cvta_generic_to_shared(dst_buf);
        if (aligned) {
            #pragma unroll
            for (int c = lane; c < TOT_COPY; c += 32) {
                const int r_loc = c / N_CHUNKS;
                const int chk   = c - r_loc * N_CHUNKS;
                const int vid   = min(vid_base + r_loc, n_vocab - 1);
                const uint8_t * src = W + (size_t) vid * row_bytes + (size_t) g_idx * (size_t) UNIT_B + (size_t) chk * CHUNK_B;
                const uint32_t dst_addr = sm_base + (uint32_t) (r_loc * STRIDE_B + chk * CHUNK_B);
                if constexpr (USE_CA8) {
                    bm_cp_async_ca8(dst_addr, src);
                } else {
                    bm_cp_async_cg16(dst_addr, src);
                }
            }
            bm_cp_async_commit();
        } else {
            for (int c = lane; c < TOT_COPY; c += 32) {
                const int r_loc = c / N_CHUNKS;
                const int chk   = c - r_loc * N_CHUNKS;
                const int vid   = min(vid_base + r_loc, n_vocab - 1);
                const uint8_t * src = W + (size_t) vid * row_bytes + (size_t) g_idx * (size_t) UNIT_B + (size_t) chk * CHUNK_B;
                uint8_t * dst = dst_buf + r_loc * STRIDE_B + chk * CHUNK_B;
                if constexpr (USE_CA8) {
                    uint32_t v[2];
                    memcpy(v, src, 8);
                    *reinterpret_cast<uint2 *>(dst) = make_uint2(v[0], v[1]);
                } else {
                    uint32_t v[4];
                    memcpy(v, src, 16);
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
                }
            }
        }
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    int stage = 0;
    if (warp < n_g) {
        load_stage(0, warp);
    }

    for (int g_idx = warp; g_idx < n_g; g_idx += 4) {
        if (aligned) {
            bm_cp_async_wait<0>();
        }
        __syncwarp();
        if (g_idx + 4 < n_g) {
            load_stage(stage ^ 1, g_idx + 4);
        }

        const uint8_t * cur    = s_ring[warp][stage];
        const uint8_t * row_lo = cur + g_r * STRIDE_B;
        const uint8_t * row_hi = cur + (g_r + 8) * STRIDE_B;

        if constexpr (TYPE_TAG == BM_TYPE_Q4_K) {
            const block_q4_K * b_lo = reinterpret_cast<const block_q4_K *>(row_lo);
            const block_q4_K * b_hi = reinterpret_cast<const block_q4_K *>(row_hi);
            const float2 dm_lo = __half22float2(*reinterpret_cast<const half2 *>(&b_lo->dm));
            const float2 dm_hi = __half22float2(*reinterpret_cast<const half2 *>(&b_hi->dm));

            float sum_d[NTILES][4];
            float sum_m[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                sum_d[nt][0] = 0.0f; sum_d[nt][1] = 0.0f; sum_d[nt][2] = 0.0f; sum_d[nt][3] = 0.0f;
                sum_m[nt][0] = 0.0f; sum_m[nt][1] = 0.0f; sum_m[nt][2] = 0.0f; sum_m[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int j  = s >> 1;
                const int sh = (s & 1) << 2;
                const uint32_t ql0 = *reinterpret_cast<const uint32_t *>(b_lo->qs + j * 32 + t * 4);
                const uint32_t ql1 = *reinterpret_cast<const uint32_t *>(b_lo->qs + j * 32 + 16 + t * 4);
                const uint32_t qh0 = *reinterpret_cast<const uint32_t *>(b_hi->qs + j * 32 + t * 4);
                const uint32_t qh1 = *reinterpret_cast<const uint32_t *>(b_hi->qs + j * 32 + 16 + t * 4);
                uint32_t a[4] = {
                    (ql0 >> sh) & 0x0F0F0F0Fu,
                    (qh0 >> sh) & 0x0F0F0F0Fu,
                    (ql1 >> sh) & 0x0F0F0F0Fu,
                    (qh1 >> sh) & 0x0F0F0F0Fu,
                };
                uint8_t sc_lo = 0, mn_lo = 0, sc_hi = 0, mn_hi = 0;
                bm_get_scale_min_k4(s, b_lo->scales, sc_lo, mn_lo);
                bm_get_scale_min_k4(s, b_hi->scales, sc_hi, mn_hi);
                const int sb    = g_idx * 8 + s;
                const int k_off = sb * 32;

                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tok_loc = nt * 8 + g_r;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_loc < r_cnt) {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(h_q8 + (size_t) (r0 + tok_loc) * (size_t) K + k_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + 4 + t);
                    }
                    int c[4] = { 0, 0, 0, 0 };
                    bm_mma_m16n8k32_s8s8(c, a, b0, b1);

                    const int c0_loc = nt * 8 + 2 * t;
                    const int c1_loc = c0_loc + 1;
                    if (c0_loc < r_cnt) {
                        const size_t xoff = (size_t) (r0 + c0_loc) * n_sb + (size_t) sb;
                        const float xd0 = __ldg(&h_xd[xoff]);
                        const float xs0 = __ldg(&h_xs[xoff]);
                        sum_d[nt][0] = fmaf((float) (c[0] * (int) sc_lo), xd0, sum_d[nt][0]);
                        sum_d[nt][2] = fmaf((float) (c[2] * (int) sc_hi), xd0, sum_d[nt][2]);
                        sum_m[nt][0] = fmaf((float) mn_lo, xs0, sum_m[nt][0]);
                        sum_m[nt][2] = fmaf((float) mn_hi, xs0, sum_m[nt][2]);
                    }
                    if (c1_loc < r_cnt) {
                        const size_t xoff = (size_t) (r0 + c1_loc) * n_sb + (size_t) sb;
                        const float xd1 = __ldg(&h_xd[xoff]);
                        const float xs1 = __ldg(&h_xs[xoff]);
                        sum_d[nt][1] = fmaf((float) (c[1] * (int) sc_lo), xd1, sum_d[nt][1]);
                        sum_d[nt][3] = fmaf((float) (c[3] * (int) sc_hi), xd1, sum_d[nt][3]);
                        sum_m[nt][1] = fmaf((float) mn_lo, xs1, sum_m[nt][1]);
                        sum_m[nt][3] = fmaf((float) mn_hi, xs1, sum_m[nt][3]);
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                acc[nt][0] = fmaf(dm_lo.x, sum_d[nt][0], fmaf(-dm_lo.y, sum_m[nt][0], acc[nt][0]));
                acc[nt][1] = fmaf(dm_lo.x, sum_d[nt][1], fmaf(-dm_lo.y, sum_m[nt][1], acc[nt][1]));
                acc[nt][2] = fmaf(dm_hi.x, sum_d[nt][2], fmaf(-dm_hi.y, sum_m[nt][2], acc[nt][2]));
                acc[nt][3] = fmaf(dm_hi.x, sum_d[nt][3], fmaf(-dm_hi.y, sum_m[nt][3], acc[nt][3]));
            }
        } else if constexpr (TYPE_TAG == BM_TYPE_IQ4_XS) {
            const block_iq4_xs * b_lo = reinterpret_cast<const block_iq4_xs *>(row_lo);
            const block_iq4_xs * b_hi = reinterpret_cast<const block_iq4_xs *>(row_hi);
            const float d_lo = bm_f16_to_f32(*(const uint16_t *) &b_lo->d);
            const float d_hi = bm_f16_to_f32(*(const uint16_t *) &b_hi->d);
            const uint16_t sh_lo = b_lo->scales_h;
            const uint16_t sh_hi = b_hi->scales_h;
            const uint32_t sl_lo = *reinterpret_cast<const uint32_t *>(b_lo->scales_l);
            const uint32_t sl_hi = *reinterpret_cast<const uint32_t *>(b_hi->scales_l);

            float sum_d[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                sum_d[nt][0] = 0.0f; sum_d[nt][1] = 0.0f; sum_d[nt][2] = 0.0f; sum_d[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint32_t qw_lo = *reinterpret_cast<const uint32_t *>(b_lo->qs + s * 16 + t * 4);
                const uint32_t qw_hi = *reinterpret_cast<const uint32_t *>(b_hi->qs + s * 16 + t * 4);
                uint32_t a[4] = {
                    bm_iq4nl_map4(qw_lo),
                    bm_iq4nl_map4(qw_hi),
                    bm_iq4nl_map4(qw_lo >> 4),
                    bm_iq4nl_map4(qw_hi >> 4),
                };
                const int ls_lo = (int) (((sl_lo >> (4 * s)) & 0x0Fu) | (((sh_lo >> (2 * s)) & 3u) << 4)) - 32;
                const int ls_hi = (int) (((sl_hi >> (4 * s)) & 0x0Fu) | (((sh_hi >> (2 * s)) & 3u) << 4)) - 32;
                const int sb    = g_idx * 8 + s;
                const int k_off = sb * 32;

                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tok_loc = nt * 8 + g_r;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_loc < r_cnt) {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(h_q8 + (size_t) (r0 + tok_loc) * (size_t) K + k_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + 4 + t);
                    }
                    int c[4] = { 0, 0, 0, 0 };
                    bm_mma_m16n8k32_s8s8(c, a, b0, b1);

                    const int c0_loc = nt * 8 + 2 * t;
                    const int c1_loc = c0_loc + 1;
                    if (c0_loc < r_cnt) {
                        const float xd0 = __ldg(&h_xd[(size_t) (r0 + c0_loc) * n_sb + (size_t) sb]);
                        sum_d[nt][0] = fmaf((float) (c[0] * ls_lo), xd0, sum_d[nt][0]);
                        sum_d[nt][2] = fmaf((float) (c[2] * ls_hi), xd0, sum_d[nt][2]);
                    }
                    if (c1_loc < r_cnt) {
                        const float xd1 = __ldg(&h_xd[(size_t) (r0 + c1_loc) * n_sb + (size_t) sb]);
                        sum_d[nt][1] = fmaf((float) (c[1] * ls_lo), xd1, sum_d[nt][1]);
                        sum_d[nt][3] = fmaf((float) (c[3] * ls_hi), xd1, sum_d[nt][3]);
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                acc[nt][0] = fmaf(d_lo, sum_d[nt][0], acc[nt][0]);
                acc[nt][1] = fmaf(d_lo, sum_d[nt][1], acc[nt][1]);
                acc[nt][2] = fmaf(d_hi, sum_d[nt][2], acc[nt][2]);
                acc[nt][3] = fmaf(d_hi, sum_d[nt][3], acc[nt][3]);
            }
        } else if constexpr (TYPE_TAG == BM_TYPE_Q4_0) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const block_q4_0 * b_lo = reinterpret_cast<const block_q4_0 *>(row_lo) + s;
                const block_q4_0 * b_hi = reinterpret_cast<const block_q4_0 *>(row_hi) + s;
                const float d_lo = bm_f16_to_f32(*(const uint16_t *) &b_lo->d);
                const float d_hi = bm_f16_to_f32(*(const uint16_t *) &b_hi->d);
                const uint32_t qw_lo = bm_load_u32_b2(b_lo->qs + t * 4);
                const uint32_t qw_hi = bm_load_u32_b2(b_hi->qs + t * 4);
                uint32_t a[4] = {
                    __vsub4(qw_lo & 0x0F0F0F0Fu, 0x08080808u),
                    __vsub4(qw_hi & 0x0F0F0F0Fu, 0x08080808u),
                    __vsub4((qw_lo >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                    __vsub4((qw_hi >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                };
                const int sb    = g_idx * 8 + s;
                const int k_off = sb * 32;

                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tok_loc = nt * 8 + g_r;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_loc < r_cnt) {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(h_q8 + (size_t) (r0 + tok_loc) * (size_t) K + k_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + 4 + t);
                    }
                    int c[4] = { 0, 0, 0, 0 };
                    bm_mma_m16n8k32_s8s8(c, a, b0, b1);

                    const int c0_loc = nt * 8 + 2 * t;
                    const int c1_loc = c0_loc + 1;
                    if (c0_loc < r_cnt) {
                        const float xd0 = __ldg(&h_xd[(size_t) (r0 + c0_loc) * n_sb + (size_t) sb]);
                        acc[nt][0] = fmaf(d_lo * xd0, (float) c[0], acc[nt][0]);
                        acc[nt][2] = fmaf(d_hi * xd0, (float) c[2], acc[nt][2]);
                    }
                    if (c1_loc < r_cnt) {
                        const float xd1 = __ldg(&h_xd[(size_t) (r0 + c1_loc) * n_sb + (size_t) sb]);
                        acc[nt][1] = fmaf(d_lo * xd1, (float) c[1], acc[nt][1]);
                        acc[nt][3] = fmaf(d_hi * xd1, (float) c[3], acc[nt][3]);
                    }
                }
            }
        } else { // BM_TYPE_Q8_0
            #pragma unroll 2
            for (int s = 0; s < 8; ++s) {
                const block_q8_0 * b_lo = reinterpret_cast<const block_q8_0 *>(row_lo) + s;
                const block_q8_0 * b_hi = reinterpret_cast<const block_q8_0 *>(row_hi) + s;
                const float d_lo = bm_f16_to_f32(*(const uint16_t *) &b_lo->d);
                const float d_hi = bm_f16_to_f32(*(const uint16_t *) &b_hi->d);
                uint32_t a[4] = {
                    bm_load_u32_b2(reinterpret_cast<const uint8_t *>(b_lo->qs) + t * 4),
                    bm_load_u32_b2(reinterpret_cast<const uint8_t *>(b_hi->qs) + t * 4),
                    bm_load_u32_b2(reinterpret_cast<const uint8_t *>(b_lo->qs) + 16 + t * 4),
                    bm_load_u32_b2(reinterpret_cast<const uint8_t *>(b_hi->qs) + 16 + t * 4),
                };
                const int sb    = g_idx * 8 + s;
                const int k_off = sb * 32;

                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tok_loc = nt * 8 + g_r;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_loc < r_cnt) {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(h_q8 + (size_t) (r0 + tok_loc) * (size_t) K + k_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + 4 + t);
                    }
                    int c[4] = { 0, 0, 0, 0 };
                    bm_mma_m16n8k32_s8s8(c, a, b0, b1);

                    const int c0_loc = nt * 8 + 2 * t;
                    const int c1_loc = c0_loc + 1;
                    if (c0_loc < r_cnt) {
                        const float xd0 = __ldg(&h_xd[(size_t) (r0 + c0_loc) * n_sb + (size_t) sb]);
                        acc[nt][0] = fmaf(d_lo * xd0, (float) c[0], acc[nt][0]);
                        acc[nt][2] = fmaf(d_hi * xd0, (float) c[2], acc[nt][2]);
                    }
                    if (c1_loc < r_cnt) {
                        const float xd1 = __ldg(&h_xd[(size_t) (r0 + c1_loc) * n_sb + (size_t) sb]);
                        acc[nt][1] = fmaf(d_lo * xd1, (float) c[1], acc[nt][1]);
                        acc[nt][3] = fmaf(d_hi * xd1, (float) c[3], acc[nt][3]);
                    }
                }
            }
        }

        __syncwarp();
        stage ^= 1;
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    constexpr int W_STRIDE = NTILES * 128;
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 0] = acc[nt][0];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 1] = acc[nt][1];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 2] = acc[nt][2];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 3] = acc[nt][3];
    }
    __syncthreads();
    if (warp == 0) {
        const int loc_lo = loc_base + g_r;
        const int loc_hi = loc_lo + 8;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int base = nt * 128 + lane * 4;
            const float v0 = s_red[base + 0] + s_red[W_STRIDE + base + 0] + s_red[2 * W_STRIDE + base + 0] + s_red[3 * W_STRIDE + base + 0];
            const float v1 = s_red[base + 1] + s_red[W_STRIDE + base + 1] + s_red[2 * W_STRIDE + base + 1] + s_red[3 * W_STRIDE + base + 1];
            const float v2 = s_red[base + 2] + s_red[W_STRIDE + base + 2] + s_red[2 * W_STRIDE + base + 2] + s_red[3 * W_STRIDE + base + 2];
            const float v3 = s_red[base + 3] + s_red[W_STRIDE + base + 3] + s_red[2 * W_STRIDE + base + 3] + s_red[3 * W_STRIDE + base + 3];
            const int c0_loc = nt * 8 + 2 * t;
            const int c1_loc = c0_loc + 1;
            if (c0_loc < r_cnt) {
                const size_t roff = (size_t) (r0 + c0_loc) * (size_t) cur_n_dense;
                if (loc_lo < cur_n_dense) { dense_scores[roff + loc_lo] = v0; }
                if (loc_hi < cur_n_dense) { dense_scores[roff + loc_hi] = v2; }
            }
            if (c1_loc < r_cnt) {
                const size_t roff = (size_t) (r0 + c1_loc) * (size_t) cur_n_dense;
                if (loc_lo < cur_n_dense) { dense_scores[roff + loc_lo] = v1; }
                if (loc_hi < cur_n_dense) { dense_scores[roff + loc_hi] = v3; }
            }
        }
    }
#else
    (void) W; (void) h_q8; (void) h_xd; (void) h_xs; (void) dense_scores;
    (void) d0; (void) cur_n_dense; (void) n_vocab; (void) K; (void) n_g; (void) row_bytes; (void) out_rows;
#endif
}

// Fast tiled FP32 Stage-0 dense scorer for F16 / BF16 / F32 (single pass over W per 8/16 rows).
template <int TYPE_TAG, int NTILES>
__global__ void __launch_bounds__(256)
k_bmma_stage0_float(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ h_src,
        float         * __restrict__ dense_scores, // [out_rows, cur_n_dense]
        int d0, int cur_n_dense, int K, size_t row_bytes, int out_rows) {
    constexpr int BR = NTILES * 8;
    const int r0     = blockIdx.y * BR;
    const int r_cnt  = min(BR, out_rows - r0);
    if (r_cnt <= 0) { return; }

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int loc_v = blockIdx.x * 8 + warp;
    const bool ok_v = (loc_v < cur_n_dense);
    const uint8_t * row_ptr = ok_v ? (W + (size_t) (d0 + loc_v) * row_bytes) : nullptr;

    __shared__ __align__(16) float s_h[BR][128];

    float acc[BR];
    #pragma unroll
    for (int br = 0; br < BR; ++br) { acc[br] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += 128) {
        // Cooperatively load [r_cnt, 128] floats of h_src into SMEM (coalesced).
        const int tot = r_cnt * 128;
        for (int i = tid; i < tot; i += 256) {
            const int br = i >> 7;
            const int kc = i & 127;
            s_h[br][kc] = __ldg(&h_src[(size_t) (r0 + br) * (size_t) K + k0 + kc]);
        }
        __syncthreads();

        if (ok_v) {
            float w0, w1, w2, w3;
            const int kc = lane * 4;
            if constexpr (TYPE_TAG == BM_TYPE_F16) {
                const uint2 u = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(row_ptr) + k0 + kc));
                const float2 p0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
                w0 = p0.x; w1 = p0.y; w2 = p1.x; w3 = p1.y;
            } else if constexpr (TYPE_TAG == BM_TYPE_BF16) {
                const uint2 u = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(row_ptr) + k0 + kc));
                w0 = bm_bf16_to_f32((uint16_t) (u.x & 0xFFFFu));
                w1 = bm_bf16_to_f32((uint16_t) (u.x >> 16));
                w2 = bm_bf16_to_f32((uint16_t) (u.y & 0xFFFFu));
                w3 = bm_bf16_to_f32((uint16_t) (u.y >> 16));
            } else {
                const float4 wv = __ldg(reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(row_ptr) + k0 + kc));
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            }
            #pragma unroll
            for (int br = 0; br < BR; ++br) {
                if (br >= r_cnt) { break; }
                const float4 xv = *reinterpret_cast<const float4 *>(&s_h[br][kc]);
                acc[br] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[br]))));
            }
        }
        __syncthreads();
    }

    if (ok_v) {
        #pragma unroll
        for (int br = 0; br < BR; ++br) {
            if (br >= r_cnt) { break; }
            const float v = bm_warp_sum_f32(acc[br]);
            if (lane == 0) {
                dense_scores[(size_t) (r0 + br) * (size_t) cur_n_dense + (size_t) loc_v] = v;
            }
        }
    }
}

// Fast 1-pass exact Pigeonhole top-K selector over L2-resident dense_scores [out_rows, cur_n_dense].
// 512 threads (16 warps):
//   - Fast path (3 __syncthreads total): each of 16 warps finds its top-2 (n_keep<=32) or top-4
//     (n_keep<=64) per-thread maxima with zero barriers -> min over those 32/64 values is a
//     guaranteed exact lower bound T_cut. Survivors (typically ~40 keys) are gathered from
//     registers into s_cand and warp 0 selects exact top-n_keep with zero barriers.
//   - Adversarial overflow fallback (if s_cnt > BM_STAGE0_TOPK_CAND_CAP): exact n_keep-round
//     block-max T_cut guarantees <= n_keep * 17 <= 1088 survivors.
// Supports multi-chunk accumulation when n_dense > DF2_BMMA_DENSE_CHUNK (has_prev != 0).
static constexpr int BM_STAGE0_TOPK_CAND_CAP = 1152; // >= 64 * 17 = 1088 worst-case survivors

__global__ void __launch_bounds__(512)
k_bmma_stage0_topk(
        const float   * __restrict__ dense_scores,    // [out_rows, cur_n_dense]
        const int32_t * __restrict__ h_row_valid,     // [out_rows]
        int32_t       * __restrict__ dense_part_ids,  // [out_rows, n_keep]
        float         * __restrict__ dense_part_vals, // [out_rows, n_keep]
        int out_rows, int d0, int cur_n_dense, int n_keep, int has_prev) {
    const int row = blockIdx.x;
    if (row >= out_rows || n_keep <= 0) { return; }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (h_row_valid != nullptr && h_row_valid[row] == 0) {
        if (tid < n_keep) {
            const size_t off = (size_t) row * (size_t) n_keep + (size_t) tid;
            dense_part_ids[off]  = -1;
            dense_part_vals[off] = -INFINITY;
        }
        return;
    }

    __shared__ uint64_t s_cand[BM_STAGE0_TOPK_CAND_CAP];
    __shared__ uint64_t s_wtop[64];
    __shared__ uint64_t s_wmax[16];
    __shared__ uint64_t s_picked;
    __shared__ int      s_cnt;

    if (tid == 0) { s_cnt = 0; }

    uint64_t prev_key = 0ull;
    uint64_t t_max    = 0ull;
    if (has_prev && tid < n_keep) {
        const size_t off  = (size_t) row * (size_t) n_keep + (size_t) tid;
        const int32_t pid = dense_part_ids[off];
        const float   pv  = dense_part_vals[off];
        if (pid >= 0 && isfinite(pv)) {
            prev_key = bm_make_key(pv, pid);
            t_max    = prev_key;
        }
    }

    const float * r_scores = dense_scores + (size_t) row * (size_t) cur_n_dense;
    float rv[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = tid + j * 512;
        if (idx < cur_n_dense) {
            const float v = r_scores[idx];
            rv[j] = v;
            if (isfinite(v)) {
                const uint64_t key = bm_make_key(v, d0 + idx);
                if (key > t_max) { t_max = key; }
            }
        } else {
            rv[j] = -INFINITY;
        }
    }
    const uint64_t orig_tmax = t_max;

    // Fast Pass 1 (1 barrier): each of 16 warps takes top-2 (n_keep<=32) or top-4 (n_keep<=64).
    const int w_take = (n_keep <= 32) ? 2 : 4;
    {
        uint64_t tmp = orig_tmax;
        for (int j = 0; j < w_take; ++j) {
            const uint64_t wm = bm_warp_max_u64(tmp);
            if (lane == 0) { s_wtop[warp * w_take + j] = wm; }
            if (tmp == wm) { tmp = 0ull; }
        }
    }
    __syncthreads();

    if (warp == 0) {
        uint64_t v = s_wtop[lane];
        if (w_take == 4) {
            const uint64_t v2 = s_wtop[lane + 32];
            if (v2 < v) { v = v2; }
        }
        v = bm_warp_min_u64(v);
        if (lane == 0) { s_picked = (v == 0ull) ? 1ull : v; }
    }
    __syncthreads();
    uint64_t T_cut = s_picked;

    auto gather_survivors = [&](uint64_t thresh) {
        if (orig_tmax >= thresh) {
            if (prev_key >= thresh) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < BM_STAGE0_TOPK_CAND_CAP) { s_cand[pos] = prev_key; }
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int idx = tid + j * 512;
                if (idx < cur_n_dense) {
                    const float v = rv[j];
                    if (isfinite(v)) {
                        const uint64_t key = bm_make_key(v, d0 + idx);
                        if (key >= thresh) {
                            const int pos = atomicAdd(&s_cnt, 1);
                            if (pos < BM_STAGE0_TOPK_CAND_CAP) { s_cand[pos] = key; }
                        }
                    }
                }
            }
        }
    };

    gather_survivors(T_cut);
    __syncthreads();

    // Exact overflow fallback (adversarial distribution where >1152 elements beat fast T_cut).
    if (s_cnt > BM_STAGE0_TOPK_CAND_CAP) {
        __syncthreads();
        if (tid == 0) { s_cnt = 0; }
        uint64_t cur_max = orig_tmax;
        T_cut = 1ull;
        for (int r = 0; r < n_keep; ++r) {
            const uint64_t wmax = bm_warp_max_u64(cur_max);
            if (lane == 0) { s_wmax[warp] = wmax; }
            __syncthreads();
            if (warp == 0) {
                uint64_t b = (lane < 16) ? s_wmax[lane] : 0ull;
                b = bm_warp_max_u64(b);
                if (lane == 0) { s_picked = b; }
            }
            __syncthreads();
            const uint64_t picked = s_picked;
            if (picked == 0ull) {
                T_cut = 1ull;
                break;
            }
            T_cut = picked;
            if (cur_max == picked) { cur_max = 0ull; }
            __syncthreads();
        }
        gather_survivors(T_cut);
        __syncthreads();
    }

    const int n_cand = min(s_cnt, BM_STAGE0_TOPK_CAND_CAP);

    // Zero-barrier warp-0 exact top-n_keep over the compact survivor list.
    if (warp == 0) {
        const size_t row_off = (size_t) row * (size_t) n_keep;
        for (int k = 0; k < n_keep; ++k) {
            uint64_t best = 0ull;
            int best_i    = -1;
            for (int i = lane; i < n_cand; i += 32) {
                const uint64_t kv = s_cand[i];
                if (kv > best) {
                    best   = kv;
                    best_i = i;
                }
            }
            const uint64_t gbest = bm_warp_max_u64(best);
            if (gbest == 0ull) {
                for (int kk = k + lane; kk < n_keep; kk += 32) {
                    dense_part_ids[row_off + kk]  = -1;
                    dense_part_vals[row_off + kk] = -INFINITY;
                }
                break;
            }
            if (lane == 0) {
                dense_part_ids[row_off + k]  = (int32_t) (~(uint32_t) (gbest & 0xffffffffull));
                dense_part_vals[row_off + k] = bm_ord_to_f32((uint32_t) (gbest >> 32));
            }
            if (best_i >= 0 && best == gbest) {
                s_cand[best_i] = 0ull;
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Stage 1: 1-bit bmma.m16n8k256.xor.popc tail screen over [first_tile, n_vtiles)
//    Grid: (DF2_BMMA_N_CTA, ceil(out_rows / 16)), Block: 256 (8 warps)
//    Emits sentinel -1 for empty / non-finite slots.
// ---------------------------------------------------------------------------

template <int C_W>
__global__ void __launch_bounds__(256)
k_bmma_stage1_screen(
        const uint4   * __restrict__ w_sign,
        const float   * __restrict__ row_scale,
        const uint2   * __restrict__ h_bits,   // [3][n_bt][n_g][32]
        const float   * __restrict__ h_alpha,  // [3][DF2_BMMA_MAX_ROWS]
        int32_t       * __restrict__ cand_ids, // [out_rows, DF2_BMMA_N_WARPS_TOT * C_W]
        int first_tile, int n_vtiles, int n_vocab, int n_g, int out_rows, int n_bt) {
    const int rt = blockIdx.y;
    const int r0 = rt * 16;
    const int rows_in_rt = min(16, out_rows - r0);
    if (rows_in_rt <= 0) { return; }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r      = lane >> 2;
    const int c      = lane & 3;
    const int gwarp  = blockIdx.x * DF2_BMMA_WARPS + warp;
    const int v_cand = DF2_BMMA_N_WARPS_TOT * C_W;
    const int bt0    = rt * 2;
    const int bt1    = bt0 + 1;
    const bool has_bt1 = (bt1 < n_bt);
    const bool use_smem_hb = (n_g <= BM_HB_SMEM_NG_CAP);
    const float k_f = (float) (n_g * 256);

    __shared__ uint2    s_hb[3][2][BM_HB_SMEM_NG_CAP][32];
    __shared__ float    s_ha[3][16];
    __shared__ float    s_hc[16];
    __shared__ uint64_t s_best[DF2_BMMA_WARPS][16][C_W];

    if (use_smem_hb) {
        const int g_stride = n_g * 32;
        const int tot = 3 * 2 * g_stride;
        for (int i = tid; i < tot; i += 256) {
            const int tmp   = i / g_stride;
            const int off   = i - tmp * g_stride;
            const int p     = tmp >> 1;
            const int b_loc = tmp & 1;
            const int b_glb = bt0 + b_loc;
            const int g_idx = off >> 5;
            const int l_idx = off & 31;
            s_hb[p][b_loc][g_idx][l_idx] = (b_glb < n_bt)
                ? h_bits[((size_t) p * (size_t) n_bt + (size_t) b_glb) * (size_t) g_stride + (size_t) off]
                : make_uint2(0u, 0u);
        }
    }
    if (tid < 48) {
        const int p  = tid >> 4;
        const int ri = tid & 15;
        s_ha[p][ri] = (r0 + ri < out_rows) ? h_alpha[p * DF2_BMMA_MAX_ROWS + r0 + ri] : 0.0f;
    }
    if (tid < 16) {
        s_hc[tid] = (tid < rows_in_rt)
            ? (h_alpha[r0 + tid] + h_alpha[DF2_BMMA_MAX_ROWS + r0 + tid] + h_alpha[2 * DF2_BMMA_MAX_ROWS + r0 + tid]) * k_f
            : 0.0f;
    }
    for (int i = tid; i < DF2_BMMA_WARPS * 16 * C_W; i += 256) {
        reinterpret_cast<uint64_t *>(s_best)[i] = 0ull;
    }
    __syncthreads();

    const float a0_lo  = s_ha[0][2 * c],     a0_hi  = s_ha[0][2 * c + 1];
    const float a1_lo  = s_ha[1][2 * c],     a1_hi  = s_ha[1][2 * c + 1];
    const float a2_lo  = s_ha[2][2 * c],     a2_hi  = s_ha[2][2 * c + 1];
    const float c_lo   = s_hc[2 * c],        c_hi   = s_hc[2 * c + 1];
    const float a0_lo2 = s_ha[0][8 + 2 * c], a0_hi2 = s_ha[0][8 + 2 * c + 1];
    const float a1_lo2 = s_ha[1][8 + 2 * c], a1_hi2 = s_ha[1][8 + 2 * c + 1];
    const float a2_lo2 = s_ha[2][8 + 2 * c], a2_hi2 = s_ha[2][8 + 2 * c + 1];
    const float c_lo2  = s_hc[8 + 2 * c],    c_hi2  = s_hc[8 + 2 * c + 1];

    const size_t hb_plane_stride = (size_t) n_bt * (size_t) n_g * 32u;
    const size_t hb_bt_stride    = (size_t) n_g * 32u;

    for (int tile = first_tile + gwarp; tile < n_vtiles; tile += DF2_BMMA_N_WARPS_TOT) {
        const size_t tile_base = (size_t) tile * (size_t) n_g * 32u + (size_t) lane;
        const int v_lo = tile * 16 + r;
        const int v_hi = v_lo + 8;
        const bool ok_lo = (v_lo < n_vocab);
        const bool ok_hi = (v_hi < n_vocab);
        const float rs_lo = ok_lo ? row_scale[v_lo] : 0.0f;
        const float rs_hi = ok_hi ? row_scale[v_hi] : 0.0f;

        int d0[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        int d1[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        int d2[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        uint4 next_aw = __ldg(&w_sign[tile_base]);
        #pragma unroll 1
        for (int g = 0; g < n_g; ++g) {
            const uint4 aw = next_aw;
            if (g + 1 < n_g) {
                next_aw = __ldg(&w_sign[tile_base + (size_t) (g + 1) * 32u]);
            }
            #pragma unroll
            for (int bt = 0; bt < 2; ++bt) {
                if (bt == 1 && !has_bt1) { break; }
                uint2 b0, b1, b2;
                if (use_smem_hb) {
                    b0 = s_hb[0][bt][g][lane];
                    b1 = s_hb[1][bt][g][lane];
                    b2 = s_hb[2][bt][g][lane];
                } else {
                    const size_t bt_off = (size_t) (bt0 + bt) * hb_bt_stride + (size_t) g * 32u + (size_t) lane;
                    b0 = __ldg(&h_bits[0 * hb_plane_stride + bt_off]);
                    b1 = __ldg(&h_bits[1 * hb_plane_stride + bt_off]);
                    b2 = __ldg(&h_bits[2 * hb_plane_stride + bt_off]);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d0[bt][0]), "+r"(d0[bt][1]), "+r"(d0[bt][2]), "+r"(d0[bt][3])
                    : "r"(aw.x), "r"(aw.y), "r"(aw.z), "r"(aw.w), "r"(b0.x), "r"(b0.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d1[bt][0]), "+r"(d1[bt][1]), "+r"(d1[bt][2]), "+r"(d1[bt][3])
                    : "r"(aw.x), "r"(aw.y), "r"(aw.z), "r"(aw.w), "r"(b1.x), "r"(b1.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d2[bt][0]), "+r"(d2[bt][1]), "+r"(d2[bt][2]), "+r"(d2[bt][3])
                    : "r"(aw.x), "r"(aw.y), "r"(aw.z), "r"(aw.w), "r"(b2.x), "r"(b2.y));
#else
                (void) aw; (void) b0; (void) b1; (void) b2;
#endif
            }
        }

        const float s00_l = rs_lo * (c_lo  - 2.0f * (a0_lo  * d0[0][0] + a1_lo  * d1[0][0] + a2_lo  * d2[0][0]));
        const float s00_h = rs_hi * (c_lo  - 2.0f * (a0_lo  * d0[0][2] + a1_lo  * d1[0][2] + a2_lo  * d2[0][2]));
        const float s01_l = rs_lo * (c_hi  - 2.0f * (a0_hi  * d0[0][1] + a1_hi  * d1[0][1] + a2_hi  * d2[0][1]));
        const float s01_h = rs_hi * (c_hi  - 2.0f * (a0_hi  * d0[0][3] + a1_hi  * d1[0][3] + a2_hi  * d2[0][3]));
        const float s10_l = rs_lo * (c_lo2 - 2.0f * (a0_lo2 * d0[1][0] + a1_lo2 * d1[1][0] + a2_lo2 * d2[1][0]));
        const float s10_h = rs_hi * (c_lo2 - 2.0f * (a0_lo2 * d0[1][2] + a1_lo2 * d1[1][2] + a2_lo2 * d2[1][2]));
        const float s11_l = rs_lo * (c_hi2 - 2.0f * (a0_hi2 * d0[1][1] + a1_hi2 * d1[1][1] + a2_hi2 * d2[1][1]));
        const float s11_h = rs_hi * (c_hi2 - 2.0f * (a0_hi2 * d0[1][3] + a1_hi2 * d1[1][3] + a2_hi2 * d2[1][3]));

        #pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            if (dr >= rows_in_rt) { break; }
            const int target_c = (dr & 7) >> 1;
            const int sel      = ((dr >> 3) << 1) | (dr & 1);
            uint64_t kl = 0ull, kh = 0ull;
            if (c == target_c) {
                const float vl = (sel == 0) ? s00_l : (sel == 1) ? s01_l : (sel == 2) ? s10_l : s11_l;
                const float vh = (sel == 0) ? s00_h : (sel == 1) ? s01_h : (sel == 2) ? s10_h : s11_h;
                if (ok_lo && isfinite(vl)) { kl = bm_make_key(vl, v_lo); }
                if (ok_hi && isfinite(vh)) { kh = bm_make_key(vh, v_hi); }
            }
            const uint64_t thresh   = s_best[warp][dr][C_W - 1];
            const uint64_t cand_max = (kl > kh) ? kl : kh;
            if (__any_sync(0xffffffffu, cand_max > thresh)) {
                #pragma unroll
                for (int round = 0; round < C_W; ++round) {
                    const uint64_t best = bm_warp_max_u64((kl > kh) ? kl : kh);
                    if (best <= s_best[warp][dr][C_W - 1]) { break; }
                    if (lane == 0) {
                        int pos = C_W - 1;
                        while (pos > 0 && best > s_best[warp][dr][pos - 1]) {
                            s_best[warp][dr][pos] = s_best[warp][dr][pos - 1];
                            --pos;
                        }
                        s_best[warp][dr][pos] = best;
                    }
                    __syncwarp();
                    if (kl == best)      { kl = 0ull; }
                    else if (kh == best) { kh = 0ull; }
                }
            }
        }
    }

    for (int dr = 0; dr < rows_in_rt; ++dr) {
        if (lane < C_W) {
            const uint64_t k = s_best[warp][dr][lane];
            const int32_t vid = (k > 0ull) ? (int32_t) (~(uint32_t) (k & 0xffffffffull)) : -1;
            cand_ids[(size_t) (r0 + dr) * (size_t) v_cand + (size_t) gwarp * (size_t) C_W + (size_t) lane] = vid;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Stage 2: Exact FP32 rescore of screened tail candidates + optional fused
//    Stage-0 dense finalists (skipping id < 0).
//    Grid: (ceil((v_cand + n_dense_rescore) / 32), out_rows), Block: 256 (8 warps x 4 cands)
//    Dynamic SMEM: K * sizeof(float) (exact FP32 input vector reused 32x)
// ---------------------------------------------------------------------------

template <int TYPE_TAG>
__global__ void __launch_bounds__(256)
k_bmma_stage2_rescore(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ h_src,
        const int32_t * __restrict__ cand_ids,
        float         * __restrict__ cand_vals,
        const int32_t * __restrict__ dense_ids,
        float         * __restrict__ dense_vals,
        int n_vocab, int K, int n_g, size_t row_bytes, int out_rows,
        int v_cand, int n_dense_rescore) {
    const int row = blockIdx.y;
    if (row >= out_rows) { return; }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float s_x[]; // [K]
    const float * x_src = h_src + (size_t) row * (size_t) K;
    for (int i = tid; i < K; i += 256) {
        s_x[i] = __ldg(&x_src[i]);
    }
    __syncthreads();

    const int total_cands = v_cand + n_dense_rescore;
    const int ci_base     = blockIdx.x * 32 + warp * 4;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        const int ci = ci_base + cc;
        if (ci >= total_cands) { break; }
        const bool is_tail = (ci < v_cand);
        const int  idx     = is_tail ? ci : (ci - v_cand);
        const int32_t vid  = is_tail
            ? cand_ids[(size_t) row * (size_t) v_cand + (size_t) idx]
            : dense_ids[(size_t) row * (size_t) n_dense_rescore + (size_t) idx];
        float * dst_val = is_tail
            ? &cand_vals[(size_t) row * (size_t) v_cand + (size_t) idx]
            : &dense_vals[(size_t) row * (size_t) n_dense_rescore + (size_t) idx];
        if (!df2_bmma_id_valid(vid, n_vocab)) {
            if (lane == 0) { *dst_val = -INFINITY; }
            continue;
        }
        float acc[1];
        bm_dot_row_multi<TYPE_TAG, 1, false>(W, vid, K, n_g, row_bytes, s_x, 1, lane, acc);
        const float val = bm_warp_sum_f32(acc[0]);
        if (lane == 0) {
            *dst_val = isfinite(val) ? val : -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Stage 3: Exact top-K merge of dense partials + screened tail candidates
//    Grid: (out_rows), Block: 256 (8 warps)
//    Static SMEM: 40 KiB (4096 + 1024 uint64 keys) -> 0 B local stack!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
k_bmma_stage3_topk_merge(
        const int32_t * __restrict__ cand_ids,
        const float   * __restrict__ cand_vals,
        const int32_t * __restrict__ dense_part_ids,
        const float   * __restrict__ dense_part_vals,
        const int32_t * __restrict__ id_map,
        int32_t       * __restrict__ topk_ids,
        float         * __restrict__ topk_vals,
        int out_rows, int n_vocab, int v_cand, int n_dense_part,
        int top_k, float logit_scale, int sentinel_id_neg1) {
    const int row = blockIdx.x;
    if (row >= out_rows) { return; }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint64_t s_top[DF2_BMMA_MAX_TOPK];
    __shared__ uint64_t s_wmax[8];
    __shared__ uint64_t s_picked;
    __shared__ uint64_t s_keys[BM_STAGE3_CAND_CAP + BM_STAGE3_DENSE_CAP];

    const int n_screen = (v_cand <= BM_STAGE3_CAND_CAP) ? v_cand : BM_STAGE3_CAND_CAP;
    const int n_dense  = (dense_part_ids != nullptr && dense_part_vals != nullptr)
                       ? ((n_dense_part <= BM_STAGE3_DENSE_CAP) ? n_dense_part : BM_STAGE3_DENSE_CAP)
                       : 0;
    const int n_tot = n_screen + n_dense;

    const int32_t * r_cids  = cand_ids  + (size_t) row * (size_t) v_cand;
    const float   * r_cvals = cand_vals + (size_t) row * (size_t) v_cand;
    const int32_t * r_dids  = dense_part_ids  ? (dense_part_ids  + (size_t) row * (size_t) n_dense_part) : nullptr;
    const float   * r_dvals = dense_part_vals ? (dense_part_vals + (size_t) row * (size_t) n_dense_part) : nullptr;

    for (int i = tid; i < n_tot; i += 256) {
        const bool is_scr = (i < n_screen);
        const int idx     = is_scr ? i : (i - n_screen);
        const int32_t id  = is_scr ? r_cids[idx]  : r_dids[idx];
        float v           = is_scr ? r_cvals[idx] : r_dvals[idx];
        uint64_t key = 0ull;
        if (df2_bmma_id_valid(id, n_vocab) && isfinite(v)) {
            if (logit_scale != 1.0f) {
                v *= logit_scale;
            }
            if (isfinite(v)) {
                key = bm_make_key(v, id);
            }
        }
        s_keys[i] = key;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        uint64_t best = 0ull;
        for (int i = tid; i < n_tot; i += 256) {
            const uint64_t kv = s_keys[i];
            if (kv > best) { best = kv; }
        }
        best = bm_warp_max_u64(best);
        if (lane == 0) { s_wmax[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            uint64_t b = (lane < 8) ? s_wmax[lane] : 0ull;
            b = bm_warp_max_u64(b);
            if (lane == 0) {
                s_picked = b;
                s_top[k] = b;
            }
        }
        __syncthreads();
        const uint64_t picked = s_picked;
        if (picked == 0ull) {
            if (tid < top_k) {
                for (int kk = k; kk < top_k; ++kk) {
                    s_top[kk] = 0ull;
                }
            }
            break;
        }
        for (int i = tid; i < n_tot; i += 256) {
            if (s_keys[i] == picked) {
                s_keys[i] = 0ull;
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        const size_t out_off = (size_t) row * (size_t) top_k + (size_t) tid;
        const uint64_t k = s_top[tid];
        const int32_t empty_id = sentinel_id_neg1 ? -1 : ((id_map != nullptr) ? id_map[0] : 0);
        if (k == 0ull) {
            topk_ids[out_off]  = empty_id;
            topk_vals[out_off] = -INFINITY;
        } else {
            const int32_t raw_id = (int32_t) (~(uint32_t) (k & 0xffffffffull));
            const float   val    = bm_ord_to_f32((uint32_t) (k >> 32));
            if (df2_bmma_id_valid(raw_id, n_vocab) && isfinite(val)) {
                topk_ids[out_off]  = (id_map != nullptr) ? id_map[raw_id] : raw_id;
                topk_vals[out_off] = val;
            } else {
                topk_ids[out_off]  = empty_id;
                topk_vals[out_off] = -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

static inline bool bm_is_quant_stage0_tag(int tag) {
    return tag == BM_TYPE_AIT5V || tag == BM_TYPE_Q4_K || tag == BM_TYPE_IQ4_XS ||
           tag == BM_TYPE_Q4_0  || tag == BM_TYPE_Q8_0;
}

template <int TYPE_TAG>
static void bm_launch_stage0_rowwise(
        const uint8_t * W, const int8_t * h_q8, const float * h_xd, const float * h_xs,
        float * dense_scores, int d0, int cur_n_dense, int n_vocab, int K, int n_g,
        size_t row_bytes, int out_rows, cudaStream_t stream) {
    const int n_tiles = (cur_n_dense + 15) >> 4;
    if (out_rows <= 8) {
        k_bmma_stage0_imma_rowwise<TYPE_TAG, 1><<<dim3(n_tiles, 1), 128, 0, stream>>>(
                W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vocab, K, n_g, row_bytes, out_rows);
    } else {
        k_bmma_stage0_imma_rowwise<TYPE_TAG, 2><<<dim3(n_tiles, (out_rows + 15) >> 4), 128, 0, stream>>>(
                W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vocab, K, n_g, row_bytes, out_rows);
    }
}

template <int TYPE_TAG>
static void bm_launch_stage0_float(
        const uint8_t * W, const float * h_src, float * dense_scores,
        int d0, int cur_n_dense, int K, size_t row_bytes, int out_rows, cudaStream_t stream) {
    const int n_blocks_v = (cur_n_dense + 7) >> 3;
    if (out_rows <= 8) {
        k_bmma_stage0_float<TYPE_TAG, 1><<<dim3(n_blocks_v, 1), 256, 0, stream>>>(
                W, h_src, dense_scores, d0, cur_n_dense, K, row_bytes, out_rows);
    } else {
        k_bmma_stage0_float<TYPE_TAG, 2><<<dim3(n_blocks_v, (out_rows + 15) >> 4), 256, 0, stream>>>(
                W, h_src, dense_scores, d0, cur_n_dense, K, row_bytes, out_rows);
    }
}

template <int TYPE_TAG>
static void bm_launch_stage2(
        const uint8_t * W, const float * h_src,
        const int32_t * cand_ids, float * cand_vals,
        const int32_t * dense_ids, float * dense_vals,
        int n_vocab, int K, int n_g, size_t row_bytes,
        int out_rows, int v_cand, int n_dense_rescore, cudaStream_t stream) {
    const int total_cands = v_cand + n_dense_rescore;
    if (total_cands <= 0) { return; }
    dim3 g((total_cands + 31) / 32, out_rows);
    const size_t smem = (size_t) K * sizeof(float);
    k_bmma_stage2_rescore<TYPE_TAG><<<g, 256, smem, stream>>>(
            W, h_src, cand_ids, cand_vals, dense_ids, dense_vals,
            n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore);
}

static void bm_dispatch_stage0_gemm(
        int tag, const uint8_t * W, const float * h_src,
        const int8_t * h_q8, const float * h_xd, const float * h_xs,
        float * dense_scores, int d0, int cur_n_dense, int n_vocab, int n_vtiles,
        int K, int n_g, size_t row_bytes, int out_rows, cudaStream_t stream) {
    switch (tag) {
        case BM_TYPE_AIT5V: {
            const int n_slabs = (cur_n_dense + 15) >> 4;
            if (out_rows <= 8) {
                k_bmma_stage0_imma_ait5v<1><<<dim3(n_slabs, 1), 128, 0, stream>>>(
                        W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vtiles, K, out_rows);
            } else {
                k_bmma_stage0_imma_ait5v<2><<<dim3(n_slabs, (out_rows + 15) >> 4), 128, 0, stream>>>(
                        W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vtiles, K, out_rows);
            }
            break;
        }
        case BM_TYPE_Q4_K:   bm_launch_stage0_rowwise<BM_TYPE_Q4_K  >(W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vocab, K, n_g, row_bytes, out_rows, stream); break;
        case BM_TYPE_IQ4_XS: bm_launch_stage0_rowwise<BM_TYPE_IQ4_XS>(W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vocab, K, n_g, row_bytes, out_rows, stream); break;
        case BM_TYPE_Q4_0:   bm_launch_stage0_rowwise<BM_TYPE_Q4_0  >(W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vocab, K, n_g, row_bytes, out_rows, stream); break;
        case BM_TYPE_Q8_0:   bm_launch_stage0_rowwise<BM_TYPE_Q8_0  >(W, h_q8, h_xd, h_xs, dense_scores, d0, cur_n_dense, n_vocab, K, n_g, row_bytes, out_rows, stream); break;
        case BM_TYPE_F16:    bm_launch_stage0_float<BM_TYPE_F16 >(W, h_src, dense_scores, d0, cur_n_dense, K, row_bytes, out_rows, stream); break;
        case BM_TYPE_BF16:   bm_launch_stage0_float<BM_TYPE_BF16>(W, h_src, dense_scores, d0, cur_n_dense, K, row_bytes, out_rows, stream); break;
        case BM_TYPE_F32:    bm_launch_stage0_float<BM_TYPE_F32 >(W, h_src, dense_scores, d0, cur_n_dense, K, row_bytes, out_rows, stream); break;
        default: break;
    }
}

static void bm_dispatch_stage2(
        int tag, const uint8_t * W, const float * h_src,
        const int32_t * cand_ids, float * cand_vals,
        const int32_t * dense_ids, float * dense_vals,
        int n_vocab, int K, int n_g, size_t row_bytes,
        int out_rows, int v_cand, int n_dense_rescore, cudaStream_t stream) {
    switch (tag) {
        case BM_TYPE_AIT5V:  bm_launch_stage2<BM_TYPE_AIT5V >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_Q4_K:   bm_launch_stage2<BM_TYPE_Q4_K  >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_IQ4_XS: bm_launch_stage2<BM_TYPE_IQ4_XS>(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_Q4_0:   bm_launch_stage2<BM_TYPE_Q4_0  >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_Q8_0:   bm_launch_stage2<BM_TYPE_Q8_0  >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_F16:    bm_launch_stage2<BM_TYPE_F16   >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_BF16:   bm_launch_stage2<BM_TYPE_BF16  >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        case BM_TYPE_F32:    bm_launch_stage2<BM_TYPE_F32   >(W, h_src, cand_ids, cand_vals, dense_ids, dense_vals, n_vocab, K, n_g, row_bytes, out_rows, v_cand, n_dense_rescore, stream); break;
        default: break;
    }
}

static void bm_launch_stage1(
        const void * w_sign, const float * row_scale, const void * h_bits, const float * h_alpha,
        int32_t * cand_ids, int first_tile, int n_vtiles, int n_vocab, int n_g,
        int out_rows, int n_bt, int c_per_warp, cudaStream_t stream) {
    dim3 g(DF2_BMMA_N_CTA, (out_rows + 15) >> 4);
    if (c_per_warp <= 1) {
        k_bmma_stage1_screen<1><<<g, 256, 0, stream>>>(
                (const uint4 *) w_sign, row_scale, (const uint2 *) h_bits, h_alpha,
                cand_ids, first_tile, n_vtiles, n_vocab, n_g, out_rows, n_bt);
    } else if (c_per_warp <= 2) {
        k_bmma_stage1_screen<2><<<g, 256, 0, stream>>>(
                (const uint4 *) w_sign, row_scale, (const uint2 *) h_bits, h_alpha,
                cand_ids, first_tile, n_vtiles, n_vocab, n_g, out_rows, n_bt);
    } else {
        k_bmma_stage1_screen<4><<<g, 256, 0, stream>>>(
                (const uint4 *) w_sign, row_scale, (const uint2 *) h_bits, h_alpha,
                cand_ids, first_tile, n_vtiles, n_vocab, n_g, out_rows, n_bt);
    }
}

// ---------------------------------------------------------------------------
// Global immutable pack cache + per-(device, stream) scratch cache
// ---------------------------------------------------------------------------

struct bm_pack_entry {
    df2_bmma_screen_ctx  ctx;
    void               * w_buf    = nullptr; // ggml_backend_buffer_t for exact free eviction
    size_t               w_nbytes = 0;       // byte span of w_ptr for write invalidation
    cudaEvent_t          ready_ev = nullptr;
    bool                 ready    = false;
};

struct bm_scratch_key {
    int          device;
    cudaStream_t stream;
    bool operator==(const bm_scratch_key & o) const {
        return device == o.device && stream == o.stream;
    }
};

struct bm_scratch_key_hash {
    size_t operator()(const bm_scratch_key & k) const {
        size_t h = (size_t) k.device * 1315423911u;
        h ^= (size_t) (uintptr_t) k.stream + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
};

struct bm_scratch_entry {
    int       device          = -1;
    int       max_n_g         = 0;
    int       max_K_work      = 0;
    int       max_K_q8        = 0;
    float   * h_work          = nullptr;
    int8_t  * h_q8            = nullptr;
    float   * h_xd            = nullptr;
    float   * h_xs            = nullptr;
    int32_t * h_row_valid     = nullptr;
    float   * dense_scores    = nullptr;
    void    * h_bits          = nullptr;
    float   * h_alpha         = nullptr;
    int32_t * cand_ids        = nullptr;
    float   * cand_vals       = nullptr;
    int32_t * dense_part_ids  = nullptr;
    float   * dense_part_vals = nullptr;
};

struct bm_cache_key {
    int          device;
    const void * w_ptr;
    ggml_type    w_type;
    int          n_vocab;
    int          K;
    bool operator==(const bm_cache_key & o) const {
        return device == o.device && w_ptr == o.w_ptr && w_type == o.w_type &&
               n_vocab == o.n_vocab && K == o.K;
    }
};

struct bm_cache_key_hash {
    size_t operator()(const bm_cache_key & k) const {
        size_t h = (size_t) k.device * 1315423911u;
        h ^= (size_t) (uintptr_t) k.w_ptr + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (size_t) k.w_type + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (size_t) k.n_vocab * 2654435761u + (size_t) k.K * 40503u;
        return h;
    }
};

static std::mutex g_bm_cache_mu;
static std::unordered_map<bm_cache_key, bm_pack_entry, bm_cache_key_hash> g_bm_pack_cache;
static std::unordered_set<bm_cache_key, bm_cache_key_hash> g_bm_skip_cache;
static std::unordered_map<bm_scratch_key, bm_scratch_entry, bm_scratch_key_hash> g_bm_scratch_cache;
// Outgrown scratch buffers are retired (not freed while captured graphs may still reference them).
static std::vector<std::pair<int, void *>> g_bm_retired_ptrs;

struct bm_dev_guard {
    int prev = -1;
    bool changed = false;
    explicit bm_dev_guard(int target) {
        if (target >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) {
                changed = true;
            }
        }
    }
    ~bm_dev_guard() {
        if (changed && prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
};

static void bm_free_scratch(bm_scratch_entry & s) {
    auto sf = [](void *& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
    void * t;
    t = s.h_work;          sf(t); s.h_work = nullptr;
    t = s.h_q8;            sf(t); s.h_q8 = nullptr;
    t = s.h_xd;            sf(t); s.h_xd = nullptr;
    t = s.h_xs;            sf(t); s.h_xs = nullptr;
    t = s.h_row_valid;     sf(t); s.h_row_valid = nullptr;
    t = s.dense_scores;    sf(t); s.dense_scores = nullptr;
    sf(s.h_bits);
    t = s.h_alpha;         sf(t); s.h_alpha = nullptr;
    t = s.cand_ids;        sf(t); s.cand_ids = nullptr;
    t = s.cand_vals;       sf(t); s.cand_vals = nullptr;
    t = s.dense_part_ids;  sf(t); s.dense_part_ids = nullptr;
    t = s.dense_part_vals; sf(t); s.dense_part_vals = nullptr;
    s = bm_scratch_entry{};
}

static bool bm_get_free_vram(int dev, size_t * free_out) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return false;
    }
#ifndef DFLASH2_BMMA_SCREEN_STANDALONE
    ggml_cuda_win_nvml_clamp_free(dev, &free_b);
#else
    (void) dev;
#endif
    *free_out = free_b;
    return true;
}

static bool bm_launch_pack_tiles(
        int tag, const void * w_ptr, void * w_sign, float * row_scale, float * col_abs,
        int n_vocab, int n_g, size_t row_b, int tile_lo, int n_tiles, cudaStream_t stream) {
    dim3 pack_grid(n_tiles, n_g);
    switch (tag) {
        case BM_TYPE_AIT5V:
            k_bmma_pack_ait5v<<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, tile_lo);
            return true;
        case BM_TYPE_Q4_K:
            k_bmma_pack_rowwise<BM_TYPE_Q4_K><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        case BM_TYPE_IQ4_XS:
            k_bmma_pack_rowwise<BM_TYPE_IQ4_XS><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        case BM_TYPE_Q4_0:
            k_bmma_pack_rowwise<BM_TYPE_Q4_0><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        case BM_TYPE_Q8_0:
            k_bmma_pack_rowwise<BM_TYPE_Q8_0><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        case BM_TYPE_F16:
            k_bmma_pack_rowwise<BM_TYPE_F16><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        case BM_TYPE_BF16:
            k_bmma_pack_rowwise<BM_TYPE_BF16><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        case BM_TYPE_F32:
            k_bmma_pack_rowwise<BM_TYPE_F32><<<pack_grid, 32, 0, stream>>>(
                    (const uint8_t *) w_ptr, (uint4 *) w_sign, row_scale, col_abs, n_vocab, n_g, row_b, tile_lo);
            return true;
        default:
            return false;
    }
}

static bool bm_pack_only_init(
        df2_bmma_screen_ctx & ctx,
        const void *          w_ptr,
        ggml_type             w_type,
        int                   n_vocab,
        int                   K,
        size_t                w_row_bytes,
        size_t                min_free_vram_bytes,
        bool                  alloc_scratch,
        cudaStream_t          stream) {
    ggml_cuda_dflash_bmma_screen_free(ctx);

    if (w_ptr == nullptr || !ggml_cuda_dflash_bmma_screen_type_supported(w_type, K, n_vocab)) {
        return false;
    }
    const int tag = bm_type_tag(w_type);
    if (tag < 0) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    int cc_major = 0;
    int cc_minor = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return false;
    }
    const int cc = cc_major * 100 + cc_minor * 10;
    if (cc < 800) {
        return false;
    }
    // Blackwell (sm_100+/sm_120+) lacks native 1-bit BMMA hardware and software-emulates
    // mma.sync.m16n8k256.b1.xor.popc via 8x IMMA.16832.U8.U8; skip Stage-1 BMMA unless forced.
    if (cc >= 1000) {
        const char * force_arch = std::getenv("LLAMA_DFLASH_BMMA_FORCE_ARCH");
        if (force_arch == nullptr || force_arch[0] == '\0' || bm_env_is_false(force_arch)) {
            static std::atomic<bool> logged_arch_skip{false};
            if (!logged_arch_skip.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "dflash2-bmma-screen: skipping 1-bit BMMA Stage-1 on sm_%d (emulated); set LLAMA_DFLASH_BMMA_FORCE_ARCH=1 to override\n", cc / 10);
            }
            return false;
        }
    }

    const int n_vtiles = (n_vocab + 15) / 16;
    const int n_g      = K / 256;
    const int max_bt   = (DF2_BMMA_MAX_ROWS + 7) >> 3;
    const size_t row_b = (w_row_bytes > 0) ? w_row_bytes : bm_default_row_bytes(w_type, K);
    if (w_type != GGML_TYPE_AIT5V_U2_512 && row_b == 0) {
        return false;
    }

    const size_t sz_w_sign    = (size_t) n_vtiles * (size_t) n_g * 32u * sizeof(uint4);
    const size_t sz_row_scale = (size_t) n_vocab * sizeof(float);
    const size_t sz_col_abs   = (size_t) K * sizeof(float);
    const bool need_q8        = alloc_scratch && bm_is_quant_stage0_tag(tag);
    const size_t sz_h_work    = (alloc_scratch && w_type == GGML_TYPE_AIT5V_U2_512)
                              ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) K * sizeof(float)) : 0u;
    const size_t sz_h_q8      = need_q8 ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) K * sizeof(int8_t)) : 0u;
    const size_t sz_h_xd      = need_q8 ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) (K / 32) * sizeof(float)) : 0u;
    const size_t sz_h_xs      = need_q8 ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) (K / 32) * sizeof(float)) : 0u;
    const size_t sz_row_valid = alloc_scratch ? ((size_t) DF2_BMMA_MAX_ROWS * sizeof(int32_t)) : 0u;
    const size_t sz_d_scores  = alloc_scratch ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) DF2_BMMA_DENSE_CHUNK * sizeof(float)) : 0u;
    const size_t sz_h_bits    = alloc_scratch ? (3u * (size_t) max_bt * (size_t) n_g * 32u * sizeof(uint2)) : 0u;
    const size_t sz_h_alpha   = alloc_scratch ? (3u * (size_t) DF2_BMMA_MAX_ROWS * sizeof(float)) : 0u;
    const size_t sz_cand_ids  = alloc_scratch ? ((size_t) DF2_BMMA_MAX_ROWS * 4096u * sizeof(int32_t)) : 0u;
    const size_t sz_cand_vals = alloc_scratch ? ((size_t) DF2_BMMA_MAX_ROWS * 4096u * sizeof(float)) : 0u;
    const size_t sz_d_ids     = alloc_scratch ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) BM_STAGE3_DENSE_CAP * sizeof(int32_t)) : 0u;
    const size_t sz_d_vals    = alloc_scratch ? ((size_t) DF2_BMMA_MAX_ROWS * (size_t) BM_STAGE3_DENSE_CAP * sizeof(float)) : 0u;

    const size_t total_alloc = sz_w_sign + sz_row_scale + sz_col_abs + sz_h_work +
                               sz_h_q8 + sz_h_xd + sz_h_xs + sz_row_valid + sz_d_scores +
                               sz_h_bits + sz_h_alpha + sz_cand_ids + sz_cand_vals + sz_d_ids + sz_d_vals;

    // VRAM headroom guard (clamped via NVML on Windows WDDM in ggml-cuda builds).
    size_t free_b = 0;
    if (!bm_get_free_vram(dev, &free_b) || free_b < min_free_vram_bytes + total_alloc) {
        g_bmma_skip_vram.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    auto alloc = [&](void ** pp, size_t n) -> bool {
        if (n == 0) { *pp = nullptr; return true; }
        if (cudaMalloc(pp, n) != cudaSuccess) {
            (void) cudaGetLastError(); // clear sticky error from handled allocation failure
            return false;
        }
        return true;
    };

    if (!alloc(&ctx.w_sign, sz_w_sign) ||
        !alloc((void **) &ctx.row_scale, sz_row_scale) ||
        !alloc((void **) &ctx.col_abs, sz_col_abs) ||
        !alloc((void **) &ctx.h_work, sz_h_work) ||
        !alloc((void **) &ctx.h_q8, sz_h_q8) ||
        !alloc((void **) &ctx.h_xd, sz_h_xd) ||
        !alloc((void **) &ctx.h_xs, sz_h_xs) ||
        !alloc((void **) &ctx.h_row_valid, sz_row_valid) ||
        !alloc((void **) &ctx.dense_scores, sz_d_scores) ||
        !alloc(&ctx.h_bits, sz_h_bits) ||
        !alloc((void **) &ctx.h_alpha, sz_h_alpha) ||
        !alloc((void **) &ctx.cand_ids, sz_cand_ids) ||
        !alloc((void **) &ctx.cand_vals, sz_cand_vals) ||
        !alloc((void **) &ctx.dense_part_ids, sz_d_ids) ||
        !alloc((void **) &ctx.dense_part_vals, sz_d_vals)) {
        ggml_cuda_dflash_bmma_screen_free(ctx);
        return false;
    }

    if (cudaMemsetAsync(ctx.row_scale, 0, sz_row_scale, stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.col_abs, 0, sz_col_abs, stream) != cudaSuccess) {
        ggml_cuda_dflash_bmma_screen_free(ctx);
        return false;
    }

    if (!bm_launch_pack_tiles(tag, w_ptr, ctx.w_sign, ctx.row_scale, ctx.col_abs,
                              n_vocab, n_g, row_b, /*tile_lo=*/0, n_vtiles, stream)) {
        ggml_cuda_dflash_bmma_screen_free(ctx);
        return false;
    }
    k_bmma_normalize_col_abs<<<1, 256, 0, stream>>>(ctx.col_abs, K);
    if (cudaGetLastError() != cudaSuccess) {
        ggml_cuda_dflash_bmma_screen_free(ctx);
        return false;
    }

    ctx.device      = dev;
    ctx.w_type      = w_type;
    ctx.w_ptr       = w_ptr;
    ctx.n_vocab     = n_vocab;
    ctx.K           = K;
    ctx.n_vtiles    = n_vtiles;
    ctx.n_g         = n_g;
    ctx.w_row_bytes = row_b;
    ctx.alloc_bytes = total_alloc;
    return true;
}

#ifndef DFLASH2_BMMA_SCREEN_STANDALONE
static bool bm_ensure_scratch(
        bm_scratch_entry & s,
        int                dev,
        int                need_n_g,
        int                need_K_work,
        int                need_K_q8,
        size_t             min_free_vram_bytes,
        bool               capturing) {
    const bool ok_base = (s.cand_ids != nullptr && s.cand_vals != nullptr &&
                          s.dense_part_ids != nullptr && s.dense_part_vals != nullptr &&
                          s.h_alpha != nullptr && s.h_row_valid != nullptr &&
                          s.dense_scores != nullptr);
    const bool ok_hb   = (s.h_bits != nullptr && s.max_n_g >= need_n_g);
    const bool ok_hw   = (need_K_work == 0) || (s.h_work != nullptr && s.max_K_work >= need_K_work);
    const bool ok_q8   = (need_K_q8 == 0) || (s.h_q8 != nullptr && s.h_xd != nullptr && s.h_xs != nullptr && s.max_K_q8 >= need_K_q8);
    if (ok_base && ok_hb && ok_hw && ok_q8) {
        return true;
    }
    if (capturing) {
        return false;
    }
    const int max_bt = (DF2_BMMA_MAX_ROWS + 7) >> 3;
    const size_t sz_base = ok_base ? 0u :
            ((size_t) DF2_BMMA_MAX_ROWS * (4096u * 2u + BM_STAGE3_DENSE_CAP * 2u + 3u + 1u + (size_t) DF2_BMMA_DENSE_CHUNK) * sizeof(float));
    const size_t sz_hb = ok_hb ? 0u : (3u * (size_t) max_bt * (size_t) need_n_g * 32u * sizeof(uint2));
    const size_t sz_hw = ok_hw ? 0u : ((size_t) DF2_BMMA_MAX_ROWS * (size_t) need_K_work * sizeof(float));
    const size_t sz_q8_buf = ok_q8 ? 0u : ((size_t) DF2_BMMA_MAX_ROWS * (size_t) need_K_q8 * sizeof(int8_t));
    const size_t sz_xd_buf = ok_q8 ? 0u : ((size_t) DF2_BMMA_MAX_ROWS * (size_t) (need_K_q8 / 32) * sizeof(float));
    const size_t sz_q8_tot = sz_q8_buf + 2u * sz_xd_buf;
    size_t free_b = 0;
    if (!bm_get_free_vram(dev, &free_b) || free_b < min_free_vram_bytes + sz_base + sz_hb + sz_hw + sz_q8_tot) {
        g_bmma_skip_vram.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    auto alloc = [&](void ** pp, size_t n) -> bool {
        if (cudaMalloc(pp, n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    if (!ok_base) {
        if (!alloc((void **) &s.h_alpha, 3u * (size_t) DF2_BMMA_MAX_ROWS * sizeof(float)) ||
            !alloc((void **) &s.h_row_valid, (size_t) DF2_BMMA_MAX_ROWS * sizeof(int32_t)) ||
            !alloc((void **) &s.dense_scores, (size_t) DF2_BMMA_MAX_ROWS * (size_t) DF2_BMMA_DENSE_CHUNK * sizeof(float)) ||
            !alloc((void **) &s.cand_ids, (size_t) DF2_BMMA_MAX_ROWS * 4096u * sizeof(int32_t)) ||
            !alloc((void **) &s.cand_vals, (size_t) DF2_BMMA_MAX_ROWS * 4096u * sizeof(float)) ||
            !alloc((void **) &s.dense_part_ids, (size_t) DF2_BMMA_MAX_ROWS * (size_t) BM_STAGE3_DENSE_CAP * sizeof(int32_t)) ||
            !alloc((void **) &s.dense_part_vals, (size_t) DF2_BMMA_MAX_ROWS * (size_t) BM_STAGE3_DENSE_CAP * sizeof(float))) {
            bm_free_scratch(s);
            return false;
        }
    }
    if (!ok_hb) {
        void * new_hb = nullptr;
        if (!alloc(&new_hb, sz_hb)) { return false; }
        if (s.h_bits != nullptr) { g_bm_retired_ptrs.push_back({ dev, s.h_bits }); }
        s.h_bits  = new_hb;
        s.max_n_g = need_n_g;
    }
    if (!ok_hw) {
        void * new_hw = nullptr;
        if (!alloc(&new_hw, sz_hw)) { return false; }
        if (s.h_work != nullptr) { g_bm_retired_ptrs.push_back({ dev, s.h_work }); }
        s.h_work     = (float *) new_hw;
        s.max_K_work = need_K_work;
    }
    if (!ok_q8) {
        void * new_q8 = nullptr;
        void * new_xd = nullptr;
        void * new_xs = nullptr;
        if (!alloc(&new_q8, sz_q8_buf) || !alloc(&new_xd, sz_xd_buf) || !alloc(&new_xs, sz_xd_buf)) {
            if (new_q8 != nullptr) { cudaFree(new_q8); }
            if (new_xd != nullptr) { cudaFree(new_xd); }
            if (new_xs != nullptr) { cudaFree(new_xs); }
            return false;
        }
        if (s.h_q8 != nullptr) { g_bm_retired_ptrs.push_back({ dev, s.h_q8 }); }
        if (s.h_xd != nullptr) { g_bm_retired_ptrs.push_back({ dev, s.h_xd }); }
        if (s.h_xs != nullptr) { g_bm_retired_ptrs.push_back({ dev, s.h_xs }); }
        s.h_q8     = (int8_t *) new_q8;
        s.h_xd     = (float  *) new_xd;
        s.h_xs     = (float  *) new_xs;
        s.max_K_q8 = need_K_q8;
    }
    s.device = dev;
    return true;
}
#endif // !DFLASH2_BMMA_SCREEN_STANDALONE

static bool bm_forward_impl(
        const df2_bmma_screen_ctx & pack,
        float *                     h_work,
        int8_t *                    h_q8,
        float *                     h_xd,
        float *                     h_xs,
        int32_t *                   h_row_valid,
        float *                     dense_scores,
        void *                      h_bits,
        float *                     h_alpha,
        int32_t *                   cand_ids,
        float *                     cand_vals,
        int32_t *                   dense_part_ids,
        float *                     dense_part_vals,
        const float *               h_in,
        int                         out_rows,
        int                         top_k,
        int                         n_dense,
        int                         c_per_warp,
        float                       logit_scale,
        const int32_t *             id_map,
        int32_t *                   topk_ids,
        float *                     topk_vals,
        cudaStream_t                stream,
        df2_bmma_screen_stage_ms *  stage_ms,
        bool                        sentinel_id_neg1) {
    if (pack.w_sign == nullptr || h_in == nullptr || topk_ids == nullptr || topk_vals == nullptr) {
        return false;
    }
    if (h_bits == nullptr || h_alpha == nullptr || cand_ids == nullptr || cand_vals == nullptr ||
        dense_part_ids == nullptr || dense_part_vals == nullptr ||
        h_row_valid == nullptr || dense_scores == nullptr) {
        return false;
    }
    if (out_rows < 1 || out_rows > DF2_BMMA_MAX_ROWS || top_k < 1 || top_k > DF2_BMMA_MAX_TOPK) {
        return false;
    }
    if (!(logit_scale > 0.0f) || !std::isfinite(logit_scale)) {
        return false;
    }
    const int tag = bm_type_tag(pack.w_type);
    if (tag < 0) {
        return false;
    }
    const bool is_ait5v       = (tag == BM_TYPE_AIT5V);
    const bool is_quant_stage = bm_is_quant_stage0_tag(tag);
    if (is_ait5v && h_work == nullptr) {
        return false;
    }

    const int cpw = (c_per_warp <= 1) ? 1 : (c_per_warp <= 2 ? 2 : 4);
    const int n_dense_clamped = std::max(0, std::min(pack.n_vocab, n_dense & ~15));
    const int first_tile = n_dense_clamped >> 4;
    const bool has_tail  = (first_tile < pack.n_vtiles);
    const bool has_dense = (n_dense_clamped > 0);
    if (has_dense && is_quant_stage && (h_q8 == nullptr || h_xd == nullptr || h_xs == nullptr)) {
        return false;
    }
    const int v_cand = has_tail ? (DF2_BMMA_N_WARPS_TOT * cpw) : 0;
    const int n_bt   = (out_rows <= 16) ? 2 : ((out_rows + 7) >> 3);

    // For quantized Stage-0 IMMA, keep top-32 (top_k<=16) or top-64 (top_k<=32) dense finalists
    // and rescore them in exact FP32 fused inside Stage 2 so every returned logit matches exact FP32.
    const int n_dense_keep = has_dense
            ? std::min(n_dense_clamped, is_quant_stage ? (top_k <= 16 ? 32 : 64) : top_k)
            : 0;
    const int n_dense_rescore = (has_dense && is_quant_stage) ? n_dense_keep : 0;

    const float * h_src  = is_ait5v ? h_work : h_in;
    const size_t prep_sm = has_tail ? ((size_t) pack.K * sizeof(float)) : 0u;
    const int do_q8      = (has_dense && is_quant_stage) ? 1 : 0;
    const int do_b1      = has_tail ? 1 : 0;

    cudaEvent_t ev[6] = {};
    if (stage_ms != nullptr) {
        for (int e = 0; e < 6; ++e) { cudaEventCreate(&ev[e]); }
        cudaEventRecord(ev[0], stream);
    }

    // 1. Prep (optional H256 rotation for AIT5V) + fused Q8 activation quant + optional 3-bitplane coding
    if (is_ait5v) {
        k_bmma_prep_quant_b1<BM_PREP_AIT5V><<<out_rows, 256, prep_sm, stream>>>(
                h_in, h_work, h_q8, h_xd, h_xs, h_row_valid,
                pack.col_abs, (uint2 *) h_bits, h_alpha,
                out_rows, pack.K, pack.n_g, n_bt, do_q8, do_b1);
    } else if (is_quant_stage) {
        k_bmma_prep_quant_b1<BM_PREP_Q8_32><<<out_rows, 256, prep_sm, stream>>>(
                h_in, nullptr, h_q8, h_xd, h_xs, h_row_valid,
                pack.col_abs, (uint2 *) h_bits, h_alpha,
                out_rows, pack.K, pack.n_g, n_bt, do_q8, do_b1);
    } else {
        k_bmma_prep_quant_b1<BM_PREP_FLOAT><<<out_rows, 256, prep_sm, stream>>>(
                h_in, nullptr, nullptr, nullptr, nullptr, h_row_valid,
                pack.col_abs, (uint2 *) h_bits, h_alpha,
                out_rows, pack.K, pack.n_g, n_bt, 0, do_b1);
    }
    if (stage_ms != nullptr) { cudaEventRecord(ev[1], stream); }

    // 2. Stage 0: fast native Tensor-Core IMMA (or tiled FP32) over [0, n_dense_clamped)
    //    chunked at DF2_BMMA_DENSE_CHUNK, followed by 1-pass Pigeonhole top-K.
    if (has_dense) {
        for (int d0 = 0; d0 < n_dense_clamped; d0 += DF2_BMMA_DENSE_CHUNK) {
            const int cur_n = std::min(DF2_BMMA_DENSE_CHUNK, n_dense_clamped - d0);
            bm_dispatch_stage0_gemm(
                    tag, (const uint8_t *) pack.w_ptr, h_src,
                    h_q8, h_xd, h_xs, dense_scores,
                    d0, cur_n, pack.n_vocab, pack.n_vtiles,
                    pack.K, pack.n_g, pack.w_row_bytes, out_rows, stream);
            k_bmma_stage0_topk<<<out_rows, 512, 0, stream>>>(
                    dense_scores, h_row_valid, dense_part_ids, dense_part_vals,
                    out_rows, d0, cur_n, n_dense_keep, (d0 > 0) ? 1 : 0);
        }
    }
    if (stage_ms != nullptr) { cudaEventRecord(ev[2], stream); }

    // 3. Stage 1: 1-bit bmma tail screen
    if (has_tail) {
        bm_launch_stage1(
                pack.w_sign, pack.row_scale, h_bits, h_alpha,
                cand_ids, first_tile, pack.n_vtiles, pack.n_vocab, pack.n_g,
                out_rows, n_bt, cpw, stream);
    }
    if (stage_ms != nullptr) { cudaEventRecord(ev[3], stream); }

    // 4. Stage 2: exact FP32 rescore of screened tail candidates + fused dense finalists
    if (v_cand + n_dense_rescore > 0) {
        bm_dispatch_stage2(
                tag, (const uint8_t *) pack.w_ptr, h_src,
                cand_ids, cand_vals,
                dense_part_ids, dense_part_vals,
                pack.n_vocab, pack.K, pack.n_g, pack.w_row_bytes,
                out_rows, v_cand, n_dense_rescore, stream);
    }
    if (stage_ms != nullptr) { cudaEventRecord(ev[4], stream); }

    // 5. Stage 3: exact top-K merge with isfinite() and sentinel/safe-id handling
    k_bmma_stage3_topk_merge<<<out_rows, 256, 0, stream>>>(
            cand_ids, cand_vals,
            has_dense ? dense_part_ids  : nullptr,
            has_dense ? dense_part_vals : nullptr,
            id_map,
            topk_ids, topk_vals,
            out_rows, pack.n_vocab, v_cand, n_dense_keep, top_k, logit_scale,
            sentinel_id_neg1 ? 1 : 0);
    if (stage_ms != nullptr) {
        cudaEventRecord(ev[5], stream);
        cudaEventSynchronize(ev[5]);
        cudaEventElapsedTime(&stage_ms->prep_quant, ev[0], ev[1]);
        cudaEventElapsedTime(&stage_ms->dense,      ev[1], ev[2]);
        cudaEventElapsedTime(&stage_ms->bmma,       ev[2], ev[3]);
        cudaEventElapsedTime(&stage_ms->rescore,    ev[3], ev[4]);
        cudaEventElapsedTime(&stage_ms->merge,      ev[4], ev[5]);
        cudaEventElapsedTime(&stage_ms->total,      ev[0], ev[5]);
        for (int e = 0; e < 6; ++e) { cudaEventDestroy(ev[e]); }
    }

    return cudaGetLastError() == cudaSuccess;
}

} // namespace

// ---------------------------------------------------------------------------
// Public C++ API
// ---------------------------------------------------------------------------

void ggml_cuda_dflash_bmma_screen_free(df2_bmma_screen_ctx & ctx) {
    auto safe_free = [](void *& p) {
        if (p != nullptr) {
            cudaFree(p);
            p = nullptr;
        }
    };
    safe_free(ctx.w_sign);
    void * tmp;
    tmp = ctx.row_scale;       safe_free(tmp); ctx.row_scale = nullptr;
    tmp = ctx.col_abs;         safe_free(tmp); ctx.col_abs = nullptr;
    tmp = ctx.h_work;          safe_free(tmp); ctx.h_work = nullptr;
    tmp = ctx.h_q8;            safe_free(tmp); ctx.h_q8 = nullptr;
    tmp = ctx.h_xd;            safe_free(tmp); ctx.h_xd = nullptr;
    tmp = ctx.h_xs;            safe_free(tmp); ctx.h_xs = nullptr;
    tmp = ctx.h_row_valid;     safe_free(tmp); ctx.h_row_valid = nullptr;
    tmp = ctx.dense_scores;    safe_free(tmp); ctx.dense_scores = nullptr;
    safe_free(ctx.h_bits);
    tmp = ctx.h_alpha;         safe_free(tmp); ctx.h_alpha = nullptr;
    tmp = ctx.cand_ids;        safe_free(tmp); ctx.cand_ids = nullptr;
    tmp = ctx.cand_vals;       safe_free(tmp); ctx.cand_vals = nullptr;
    tmp = ctx.dense_part_ids;  safe_free(tmp); ctx.dense_part_ids = nullptr;
    tmp = ctx.dense_part_vals; safe_free(tmp); ctx.dense_part_vals = nullptr;
    ctx = df2_bmma_screen_ctx{};
}

void ggml_cuda_dflash_bmma_screen_clear_cache() {
    std::lock_guard<std::mutex> lock(g_bm_cache_mu);
    for (auto & kv : g_bm_pack_cache) {
        bm_dev_guard dg(kv.second.ctx.device);
        if (kv.second.ready_ev != nullptr) {
            cudaEventDestroy(kv.second.ready_ev);
            kv.second.ready_ev = nullptr;
        }
        ggml_cuda_dflash_bmma_screen_free(kv.second.ctx);
    }
    g_bm_pack_cache.clear();
    for (auto & kv : g_bm_scratch_cache) {
        bm_dev_guard dg(kv.second.device);
        bm_free_scratch(kv.second);
    }
    g_bm_scratch_cache.clear();
    for (auto & rp : g_bm_retired_ptrs) {
        bm_dev_guard dg(rp.first);
        if (rp.second != nullptr) {
            cudaFree(rp.second);
        }
    }
    g_bm_retired_ptrs.clear();
    g_bm_skip_cache.clear();
}

bool ggml_cuda_dflash_bmma_screen_init(
        df2_bmma_screen_ctx & ctx,
        const void *          w_ptr,
        ggml_type             w_type,
        int                   n_vocab,
        int                   K,
        size_t                w_row_bytes,
        size_t                min_free_vram_bytes,
        cudaStream_t          stream) {
    return bm_pack_only_init(ctx, w_ptr, w_type, n_vocab, K, w_row_bytes,
                             min_free_vram_bytes, /*alloc_scratch=*/true, stream);
}

bool ggml_cuda_dflash_bmma_screen_forward(
        df2_bmma_screen_ctx &      ctx,
        const float *              h_in,
        int                        out_rows,
        int                        top_k,
        int                        n_dense,
        int                        c_per_warp,
        float                      logit_scale,
        const int32_t *            id_map,
        int32_t *                  topk_ids,
        float *                    topk_vals,
        cudaStream_t               stream,
        df2_bmma_screen_stage_ms * stage_ms,
        bool                       sentinel_id_neg1) {
    return bm_forward_impl(
            ctx, ctx.h_work, ctx.h_q8, ctx.h_xd, ctx.h_xs, ctx.h_row_valid, ctx.dense_scores,
            ctx.h_bits, ctx.h_alpha,
            ctx.cand_ids, ctx.cand_vals, ctx.dense_part_ids, ctx.dense_part_vals,
            h_in, out_rows, top_k, n_dense, c_per_warp, logit_scale,
            id_map, topk_ids, topk_vals, stream, stage_ms, sentinel_id_neg1);
}

bool ggml_cuda_dflash_bmma_screen_repack_range(
        df2_bmma_screen_ctx & ctx,
        size_t                byte_offset,
        size_t                byte_size,
        cudaStream_t          stream) {
    if (ctx.w_sign == nullptr || ctx.row_scale == nullptr || ctx.w_ptr == nullptr || byte_size == 0) {
        return false;
    }
    const int tag = bm_type_tag(ctx.w_type);
    if (tag < 0 || ctx.n_vtiles <= 0 || ctx.n_g <= 0) {
        return false;
    }
    const size_t total_w_bytes = (tag == BM_TYPE_AIT5V)
            ? ((size_t) ctx.n_vtiles * (size_t) (ctx.n_g >> 1) * AIT5V_BLOCK_BYTES)
            : ((size_t) ctx.n_vocab * ctx.w_row_bytes);
    if (byte_offset >= total_w_bytes) {
        return false;
    }
    const size_t end_b = std::min(total_w_bytes, byte_offset + byte_size);
    if (end_b <= byte_offset) {
        return false;
    }
    int tile_lo = 0, tile_hi = 0;
    if (tag == BM_TYPE_AIT5V) {
        const size_t slab_b = (size_t) (ctx.n_g >> 1) * AIT5V_BLOCK_BYTES;
        if (slab_b == 0) { return false; }
        tile_lo = (int) (byte_offset / slab_b);
        tile_hi = (int) ((end_b - 1) / slab_b);
    } else {
        if (ctx.w_row_bytes == 0) { return false; }
        tile_lo = (int) ((byte_offset / ctx.w_row_bytes) >> 4);
        tile_hi = (int) (((end_b - 1) / ctx.w_row_bytes) >> 4);
    }
    tile_lo = std::max(0, std::min(ctx.n_vtiles - 1, tile_lo));
    tile_hi = std::max(tile_lo, std::min(ctx.n_vtiles - 1, tile_hi));
    const int n_tiles = tile_hi - tile_lo + 1;
    const int v_lo = tile_lo * 16;
    const int v_hi = std::min(ctx.n_vocab, (tile_hi + 1) * 16);
    if (v_hi <= v_lo) {
        return false;
    }
    bm_dev_guard dg(ctx.device);
    if (cudaMemsetAsync(ctx.row_scale + v_lo, 0, (size_t) (v_hi - v_lo) * sizeof(float), stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // col_abs is left untouched (null) so in-place tile repacks never race or drift col_abs.
    if (!bm_launch_pack_tiles(tag, ctx.w_ptr, ctx.w_sign, ctx.row_scale, nullptr,
                              ctx.n_vocab, ctx.n_g, ctx.w_row_bytes, tile_lo, n_tiles, stream)) {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

#ifndef DFLASH2_BMMA_SCREEN_STANDALONE

void ggml_cuda_dflash_bmma_screen_on_buffer_free(ggml_backend_buffer * buffer) {
    if (buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_bm_cache_mu);
    for (auto it = g_bm_pack_cache.begin(); it != g_bm_pack_cache.end(); ) {
        if (it->second.w_buf == buffer) {
            bm_dev_guard dg(it->second.ctx.device);
            if (it->second.ready_ev != nullptr) {
                cudaEventDestroy(it->second.ready_ev);
                it->second.ready_ev = nullptr;
            }
            ggml_cuda_dflash_bmma_screen_free(it->second.ctx);
            g_bm_skip_cache.erase(it->first);
            it = g_bm_pack_cache.erase(it);
        } else {
            ++it;
        }
    }
    g_bm_skip_cache.clear();
}

void ggml_cuda_dflash_bmma_screen_on_tensor_write(
        ggml_backend_buffer * buffer,
        const void *          tensor_data,
        size_t                offset,
        size_t                size,
        cudaStream_t          stream) {
    if (buffer == nullptr || tensor_data == nullptr || size == 0) {
        return;
    }
    const uintptr_t wr_lo = (uintptr_t) tensor_data + offset;
    const uintptr_t wr_hi = wr_lo + size;
    std::lock_guard<std::mutex> lock(g_bm_cache_mu);
    for (auto & kv : g_bm_pack_cache) {
        bm_pack_entry & pe = kv.second;
        if (pe.w_buf == buffer && pe.ctx.w_ptr != nullptr && pe.w_nbytes > 0) {
            const uintptr_t pk_lo = (uintptr_t) pe.ctx.w_ptr;
            const uintptr_t pk_hi = pk_lo + pe.w_nbytes;
            if (wr_lo < pk_hi && pk_lo < wr_hi) {
                // Ensure initial pack has completed on this stream before repacking overlapping tiles.
                if (!pe.ready && pe.ready_ev != nullptr) {
                    const cudaError_t qerr = cudaEventQuery(pe.ready_ev);
                    if (qerr == cudaSuccess) {
                        pe.ready = true;
                    } else if (qerr == cudaErrorNotReady) {
                        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
                            (void) cudaStreamWaitEvent(stream, pe.ready_ev, 0);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                // Repack affected 16-row tiles IN PLACE (never cudaFree): captured CUDA graphs
                // retain valid w_sign/row_scale/col_abs pointers and see refreshed weights on replay.
                const size_t ov_lo = (wr_lo > pk_lo ? wr_lo : pk_lo) - pk_lo;
                const size_t ov_hi = (wr_hi < pk_hi ? wr_hi : pk_hi) - pk_lo;
                if (!ggml_cuda_dflash_bmma_screen_repack_range(pe.ctx, ov_lo, ov_hi - ov_lo, stream)) {
                    GGML_LOG_WARN("%s: [DFLASH2-BMMA-SCREEN] partial tile repack failed (off=%zu len=%zu)\n",
                                  __func__, ov_lo, ov_hi - ov_lo);
                }
            }
        }
    }
}

namespace {

static bool bm_is_view_or_reshape(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static const ggml_tensor * bm_base_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static const ggml_tensor * bm_unwrap_zero_offset(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        if (t->view_offs != 0) {
            return nullptr;
        }
        t = t->view_src;
    }
    return t;
}

static bool bm_shape_eq(const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return t != nullptr && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == ne3;
}

static bool bm_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) { return false; }
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return pa < pb + nb && pb < pa + na;
}

static bool bm_tensor_on_ctx_device(const ggml_backend_cuda_context * ctx, const ggml_tensor * t) {
    const ggml_tensor * b = bm_base_tensor(t);
    if (b == nullptr || t->data == nullptr || b->buffer == nullptr) {
        return false;
    }
    const int buf_dev = ggml_cuda_q8p_buffer_device(b->buffer);
    if (buf_dev < 0) {
        return false;
    }
    return ctx == nullptr || buf_dev == ctx->device;
}

// Require explicit DFlash-2 lattice tag so target-model sampling graphs (llama-sampler,
// mtp-chain-sample) are never intercepted.
static bool bm_cgraph_has_dflash2_lattice(const ggml_cgraph * cgraph, int after_idx) {
    for (int j = after_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t != nullptr && std::strcmp(t->name, "dflash2_lattice") == 0) {
            return true;
        }
    }
    return false;
}

struct bm_graph_match {
    int     end_idx = -1;
    int32_t k       = 0;
    int32_t T       = 0;
    float   scale   = 1.0f;

    const ggml_tensor * w         = nullptr;
    const ggml_tensor * x         = nullptr;
    const ggml_tensor * id_map    = nullptr;
    ggml_tensor       * unary_dst = nullptr;
    ggml_tensor       * cand_dst  = nullptr;
};

static bool bm_tensor_exposed_outside(
        const ggml_cgraph * cgraph, int i, int end_idx, const ggml_tensor * target) {
    if (target == nullptr) { return false; }
    if (target->flags & GGML_TENSOR_FLAG_OUTPUT) { return true; }
    std::unordered_map<const ggml_tensor *, int> internal_uses;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) { ++internal_uses[t->src[s]]; }
        }
    }
    const bool has_uc = (cgraph->use_counts != nullptr && cgraph->visited_hash_set.size > 0);
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t || bm_base_tensor(t) != target) { continue; }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) { return true; }
        if (has_uc) {
            const size_t ph = ggml_hash_find(&cgraph->visited_hash_set, t);
            if (ph == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, ph)) {
                return true;
            }
            const auto it = internal_uses.find(t);
            const int intern = (it != internal_uses.end()) ? it->second : 0;
            if (cgraph->use_counts[ph] != intern) { return true; }
        }
    }
    for (int m = end_idx + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && bm_base_tensor(t->src[s]) == target) { return true; }
        }
    }
    return false;
}

static bool bm_verify_closed(
        const ggml_cgraph *                             cgraph,
        int                                             i,
        int                                             end_idx,
        const std::unordered_set<const ggml_tensor *> & owned,
        const std::unordered_set<const ggml_tensor *> & exposed) {
    size_t seen = 0;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr || bm_is_view_or_reshape(t->op)) { continue; }
        if (t->view_src != nullptr || owned.count(t) == 0) { return false; }
        ++seen;
    }
    if (seen != owned.size()) { return false; }

    std::unordered_map<const ggml_tensor *, int> internal_uses;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) { ++internal_uses[t->src[s]]; }
        }
    }
    const bool has_uc = (cgraph->use_counts != nullptr && cgraph->visited_hash_set.size > 0);
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t || t->op == GGML_OP_NONE) { continue; }
        const ggml_tensor * base = bm_base_tensor(t);
        if (owned.count(base) == 0 || exposed.count(base) != 0) { continue; }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) { return false; }
        if (has_uc) {
            const size_t ph = ggml_hash_find(&cgraph->visited_hash_set, t);
            if (ph == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, ph)) {
                return false;
            }
            const auto it = internal_uses.find(t);
            const int intern = (it != internal_uses.end()) ? it->second : 0;
            if (cgraph->use_counts[ph] != intern) { return false; }
        }
    }
    for (int m = end_idx + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (!t) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) {
                const ggml_tensor * base = bm_base_tensor(t->src[s]);
                if (owned.count(base) != 0 && exposed.count(base) == 0) { return false; }
            }
        }
    }
    return true;
}

static bool bm_match_graph(
        const ggml_backend_cuda_context * ctx,
        const ggml_cgraph *               cgraph,
        int                               i,
        bool                              check_ptrs,
        bm_graph_match &                  out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) { return false; }
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
            mm->view_src != nullptr || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            mm->src[0] == nullptr || mm->src[1] == nullptr ||
            mm->src[2] != nullptr || mm->src[3] != nullptr ||
            !ggml_is_contiguous(mm) || mm->ne[2] != 1 || mm->ne[3] != 1 ||
            ggml_get_op_params_i32(mm, 1) != 0) {
        return false;
    }

    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[0] != x->ne[0] || mm->ne[0] != w->ne[1] || mm->ne[1] != x->ne[1]) {
        return false;
    }

    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    const int64_t T = x->ne[1];
    const int n_dense = ggml_cuda_dflash_bmma_screen_dense();
    if (!ggml_cuda_dflash_bmma_screen_type_supported(w->type, K, N) ||
            T < 1 || T > DF2_BMMA_MAX_ROWS || N <= (int64_t) n_dense) {
        return false;
    }

    if (check_ptrs && ctx != nullptr) {
        if (!bm_tensor_on_ctx_device(ctx, w) || !bm_tensor_on_ctx_device(ctx, x)) { return false; }
        // Reject weights repacked in place by Q8P or compact Q4U (different layout than raw ggml type).
        if (ggml_cuda_q8p_touches(w) || ggml_cuda_q8p_touches(x) ||
            g15_q4u_s4_touches(w) || g15_q4u_s4_is_compact(w)) {
            return false;
        }
        const ggml_tensor * wb = bm_base_tensor(w);
        if (wb->buffer == nullptr || ggml_backend_buffer_get_usage(wb->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }

    auto next_compute = [&](int from, int lim) -> int {
        for (int j = from; j < std::min(cgraph->n_nodes, lim); ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t == nullptr) { return -1; }
            if (!bm_is_view_or_reshape(t->op)) { return j; }
        }
        return -1;
    };

    int cur_idx = next_compute(i + 1, i + 8);
    if (cur_idx < 0) { return false; }

    const ggml_tensor * scale_node = nullptr;
    const ggml_tensor * logits_cur = mm;
    float scale_val = 1.0f;
    if (cgraph->nodes[cur_idx]->op == GGML_OP_SCALE) {
        const ggml_tensor * sc = cgraph->nodes[cur_idx];
        float s = 0.0f, b = 0.0f;
        std::memcpy(&s, (const float *) sc->op_params + 0, sizeof(float));
        std::memcpy(&b, (const float *) sc->op_params + 1, sizeof(float));
        if (sc->src[0] != mm || sc->type != GGML_TYPE_F32 || sc->view_src != nullptr ||
                (sc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(sc) ||
                !bm_shape_eq(sc, N, T, 1, 1) || b != 0.0f || !(s > 0.0f) || !std::isfinite(s)) {
            return false;
        }
        scale_node = sc;
        logits_cur = sc;
        scale_val  = s;
        cur_idx = next_compute(cur_idx + 1, cur_idx + 8);
        if (cur_idx < 0) { return false; }
    }

    ggml_tensor * cand_raw = cgraph->nodes[cur_idx];
    if (cand_raw->op != GGML_OP_TOP_K || cand_raw->type != GGML_TYPE_I32 || cand_raw->view_src != nullptr ||
            !ggml_is_contiguous(cand_raw) || cand_raw->ne[0] < 1 || cand_raw->ne[0] > DF2_BMMA_MAX_TOPK ||
            cand_raw->ne[0] > N || cand_raw->ne[1] != T || cand_raw->ne[2] != 1 || cand_raw->ne[3] != 1 ||
            cand_raw->src[0] == nullptr || bm_unwrap_zero_offset(cand_raw->src[0]) != logits_cur ||
            !ggml_is_contiguous(cand_raw->src[0]) || cand_raw->src[0]->ne[0] != N || cand_raw->src[0]->ne[1] != T) {
        return false;
    }
    const int32_t k = (int32_t) cand_raw->ne[0];

    const int unary_idx = next_compute(cur_idx + 1, cur_idx + 8);
    if (unary_idx < 0) { return false; }
    ggml_tensor * unary_gr = cgraph->nodes[unary_idx];
    if (unary_gr->op != GGML_OP_GET_ROWS || unary_gr->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(unary_gr) || !bm_shape_eq(unary_gr, 1, k, T, 1) ||
            unary_gr->src[0] == nullptr || bm_unwrap_zero_offset(unary_gr->src[0]) != logits_cur ||
            !ggml_is_contiguous(unary_gr->src[0]) || !bm_shape_eq(unary_gr->src[0], 1, N, T, 1) ||
            unary_gr->src[1] == nullptr || bm_unwrap_zero_offset(unary_gr->src[1]) != cand_raw ||
            !ggml_is_contiguous(unary_gr->src[1]) || ggml_nelements(unary_gr->src[1]) != (int64_t) k * T) {
        return false;
    }

    int end_idx = unary_idx;
    ggml_tensor * cand_dst = cand_raw;
    const ggml_tensor * id_map = nullptr;
    const ggml_tensor * cand_cont = nullptr;
    ggml_tensor * mapped_gr = nullptr;

    const int after_idx = next_compute(unary_idx + 1, unary_idx + 8);
    if (after_idx >= 0) {
        int probe_idx = after_idx;
        const ggml_tensor * maybe_cont = cgraph->nodes[probe_idx];
        const ggml_tensor * cand_for_map = cand_raw;
        if (maybe_cont->op == GGML_OP_CONT && maybe_cont->type == GGML_TYPE_I32 &&
                maybe_cont->view_src == nullptr && ggml_is_contiguous(maybe_cont) &&
                maybe_cont->src[0] != nullptr && ggml_is_contiguous(maybe_cont->src[0]) &&
                bm_unwrap_zero_offset(maybe_cont->src[0]) == cand_raw &&
                ggml_nelements(maybe_cont) == (int64_t) k * T) {
            cand_cont = maybe_cont;
            cand_for_map = maybe_cont;
            probe_idx = next_compute(probe_idx + 1, probe_idx + 8);
        }
        if (probe_idx >= 0) {
            ggml_tensor * mg = cgraph->nodes[probe_idx];
            if (mg->op == GGML_OP_GET_ROWS && mg->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(mg) && bm_shape_eq(mg, 1, (int64_t) k * T, 1, 1) &&
                    mg->src[0] != nullptr && mg->src[1] != nullptr &&
                    bm_unwrap_zero_offset(mg->src[1]) == cand_for_map &&
                    ggml_is_contiguous(mg->src[1]) && ggml_nelements(mg->src[1]) == (int64_t) k * T) {
                const ggml_tensor * map_base = bm_unwrap_zero_offset(mg->src[0]);
                if (map_base != nullptr && map_base != logits_cur && map_base->type == GGML_TYPE_I32 &&
                        ggml_is_contiguous(mg->src[0]) && ggml_is_contiguous(map_base) &&
                        ggml_nelements(map_base) == N && bm_shape_eq(mg->src[0], 1, N, 1, 1)) {
                    mapped_gr = mg;
                    id_map    = map_base;
                    cand_dst  = mg;
                    end_idx   = probe_idx;
                }
            }
        }
    }

    // Must belong to a DFlash-2 selector graph (never target-model backend sampling).
    if (!bm_cgraph_has_dflash2_lattice(cgraph, end_idx)) {
        return false;
    }

    if (mapped_gr != nullptr && bm_tensor_exposed_outside(cgraph, i, end_idx, cand_raw)) {
        return false;
    }

    std::unordered_set<const ggml_tensor *> owned = { mm, cand_raw, unary_gr };
    if (scale_node != nullptr) { owned.insert(scale_node); }
    if (mapped_gr  != nullptr) {
        if (cand_cont != nullptr) { owned.insert(cand_cont); }
        owned.insert(mapped_gr);
    }

    std::unordered_set<const ggml_tensor *> exposed = { unary_gr, cand_dst };
    if (!bm_verify_closed(cgraph, i, end_idx, owned, exposed)) {
        return false;
    }

    if (check_ptrs) {
        if (!bm_tensor_on_ctx_device(ctx, unary_gr) || !bm_tensor_on_ctx_device(ctx, cand_dst) ||
            (id_map != nullptr && !bm_tensor_on_ctx_device(ctx, id_map))) {
            return false;
        }
        const size_t u_b = ggml_nbytes(unary_gr);
        const size_t c_b = ggml_nbytes(cand_dst);
        if (bm_ranges_overlap(w->data, ggml_nbytes(w), unary_gr->data, u_b) ||
            bm_ranges_overlap(w->data, ggml_nbytes(w), cand_dst->data, c_b) ||
            bm_ranges_overlap(x->data, ggml_nbytes(x), unary_gr->data, u_b) ||
            bm_ranges_overlap(x->data, ggml_nbytes(x), cand_dst->data, c_b) ||
            bm_ranges_overlap(unary_gr->data, u_b, cand_dst->data, c_b)) {
            return false;
        }
        if (id_map != nullptr) {
            if (bm_ranges_overlap(id_map->data, ggml_nbytes(id_map), unary_gr->data, u_b) ||
                bm_ranges_overlap(id_map->data, ggml_nbytes(id_map), cand_dst->data, c_b)) {
                return false;
            }
        }
    }

    out.end_idx   = end_idx;
    out.k         = k;
    out.T         = (int32_t) T;
    out.scale     = scale_val;
    out.w         = w;
    out.x         = x;
    out.id_map    = id_map;
    out.unary_dst = unary_gr;
    out.cand_dst  = cand_dst;
    return true;
}

} // namespace

void ggml_cuda_dflash2_bmma_screen_optimize(
        ggml_cgraph *                        cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    if (!ggml_cuda_dflash_bmma_screen_enabled()) {
        return;
    }
    auto pin_dep = [&](const ggml_tensor * t, ggml_tensor * last) {
        if (t == nullptr || last == nullptr) { return; }
        const ggml_tensor * base = bm_base_tensor(t);
        if (base != last) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(base), last);
        }
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || node->op != GGML_OP_MUL_MAT) { continue; }
        bm_graph_match m;
        if (bm_match_graph(nullptr, cgraph, i, /*check_ptrs=*/false, m)) {
            ggml_tensor * last = cgraph->nodes[m.end_idx];
            pin_dep(m.w, last);
            pin_dep(m.x, last);
            pin_dep(m.id_map, last);
            pin_dep(m.unary_dst, last);
            pin_dep(m.cand_dst, last);
            i = m.end_idx;
        }
    }
}

int ggml_cuda_try_fuse_dflash2_bmma_screen(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes ||
            !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (!ggml_cuda_dflash_bmma_screen_enabled()) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node == nullptr || node->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    bm_graph_match m;
    if (!bm_match_graph(&ctx, cgraph, i, /*check_ptrs=*/true, m)) {
        return 0;
    }

    const int n_vocab = (int) m.w->ne[1];
    const int K       = (int) m.w->ne[0];
    const int n_g     = K / 256;
    const size_t rb   = (m.w->type == GGML_TYPE_AIT5V_U2_512) ? 0u : m.w->nb[1];
    const bm_cache_key key{ ctx.device, m.w->data, m.w->type, n_vocab, K };
    const bm_scratch_key skey{ ctx.device, ctx.stream() };

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
                            cap_status == cudaStreamCaptureStatusActive);

    std::lock_guard<std::mutex> lock(g_bm_cache_mu);
    if (g_bm_skip_cache.count(key) != 0) {
        return 0;
    }

    auto pit = g_bm_pack_cache.find(key);
    if (pit == g_bm_pack_cache.end()) {
        if (capturing) {
            return 0;
        }
        bm_pack_entry pe;
        if (!bm_pack_only_init(
                pe.ctx, m.w->data, m.w->type, n_vocab, K, rb,
                DF2_BMMA_MIN_FREE_VRAM_BYTES, /*alloc_scratch=*/false, ctx.stream())) {
            g_bm_skip_cache.insert(key);
            return 0;
        }
        if (cudaEventCreateWithFlags(&pe.ready_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(pe.ready_ev, ctx.stream()) != cudaSuccess) {
            if (pe.ready_ev != nullptr) {
                cudaEventDestroy(pe.ready_ev);
                pe.ready_ev = nullptr;
            }
            (void) cudaGetLastError();
            ggml_cuda_dflash_bmma_screen_free(pe.ctx);
            g_bm_skip_cache.insert(key);
            return 0;
        }
        pe.w_buf    = bm_base_tensor(m.w)->buffer;
        pe.w_nbytes = ggml_nbytes(m.w);
        pit = g_bm_pack_cache.emplace(key, pe).first;
    } else if (!pit->second.ready) {
        if (pit->second.ready_ev == nullptr) {
            return 0;
        }
        const cudaError_t qerr = cudaEventQuery(pit->second.ready_ev);
        if (qerr == cudaSuccess) {
            pit->second.ready = true;
        } else if (qerr == cudaErrorNotReady) {
            if (capturing) {
                return 0; // Never wait on an external event across a CUDA graph capture boundary.
            }
            if (cudaStreamWaitEvent(ctx.stream(), pit->second.ready_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return 0;
            }
        } else {
            (void) cudaGetLastError();
            return 0;
        }
    }

    bm_scratch_entry & sc = g_bm_scratch_cache[skey];
    const int need_K_work = (m.w->type == GGML_TYPE_AIT5V_U2_512) ? K : 0;
    const int need_K_q8   = bm_is_quant_stage0_tag(bm_type_tag(m.w->type)) ? K : 0;
    if (!bm_ensure_scratch(sc, ctx.device, n_g, need_K_work, need_K_q8, DF2_BMMA_MIN_FREE_VRAM_BYTES, capturing)) {
        return 0;
    }

    const int n_dense = ggml_cuda_dflash_bmma_screen_dense();
    const int cpw     = ggml_cuda_dflash_bmma_screen_cpw();
    // Pass sentinel_id_neg1=false in graph fusion so downstream consumers always see
    // in-range ids paired with -INFINITY scores on non-finite rows.
    const bool ok = bm_forward_impl(
            pit->second.ctx,
            sc.h_work, sc.h_q8, sc.h_xd, sc.h_xs, sc.h_row_valid, sc.dense_scores,
            sc.h_bits, sc.h_alpha,
            sc.cand_ids, sc.cand_vals, sc.dense_part_ids, sc.dense_part_vals,
            (const float *) m.x->data,
            m.T, m.k, n_dense, cpw, m.scale,
            m.id_map ? (const int32_t *) m.id_map->data : nullptr,
            (int32_t *) m.cand_dst->data,
            (float *) m.unary_dst->data,
            ctx.stream(),
            nullptr,
            /*sentinel_id_neg1=*/false);
    if (!ok) {
        return 0;
    }

    g_bmma_fires.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("%s: [DFLASH2-BMMA-SCREEN] engaged %s (N=%d, K=%d, T=%d, k=%d, dense=%d, cpw=%d, pack=%.1f MiB, scale=%.4f)\n",
                __func__, ggml_type_name(m.w->type), n_vocab, K, m.T, m.k, n_dense, cpw,
                (double) pit->second.ctx.alloc_bytes / 1048576.0, (double) m.scale);
    }
    return m.end_idx - i;
}

#endif // !DFLASH2_BMMA_SCREEN_STANDALONE

#else // GGML_USE_HIP || GGML_USE_MUSA

#ifndef DFLASH2_BMMA_SCREEN_STANDALONE
void ggml_cuda_dflash_bmma_screen_on_buffer_free(ggml_backend_buffer *) {}
void ggml_cuda_dflash_bmma_screen_on_tensor_write(ggml_backend_buffer *, const void *, size_t, size_t, cudaStream_t) {}
void ggml_cuda_dflash2_bmma_screen_optimize(ggml_cgraph *, ggml_backend_graph_optimize_params *) {}
int  ggml_cuda_try_fuse_dflash2_bmma_screen(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }
#endif

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
