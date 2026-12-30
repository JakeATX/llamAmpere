#include "w4a8-imma-prefill.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef GGML_CUDA_W4A8_STANDALONE
#include <cuda_fp16.h>
#else
#include "g15-q4u-s4.cuh"
#include "ggml-backend-impl.h"
#include <mutex>
#include <unordered_map>
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Weights are read in place. A lane of a warp is lane = 4 g + t (g = 0..7, t = 0..3); one ring stage holds 64 columns.
//
// Q4U tile (16 rows x 256 columns, 2128 B): 4 chunks of 64 columns with one uint4 per lane. Words x / y hold columns 8 t .. 8 t + 7 of rows g / g + 8, words z / w columns 32 + 8 t .., column i of the 8 in nibble i, stored as q ^ 8.
//   The order of columns inside an m16n8k32 step is free if A and B agree: (v << 4) & 0xF0F0F0F0 takes the even columns, v & 0xF0F0F0F0 the odd ones.
// Raw Q4_K: each 32 B run of a row holds columns 0..31 of the chunk in the low nibbles and 32..63 in the high ones. The rows lie in shared memory such that one ldmatrix.x4 returns the words of rows g and g + 8.
//
// Every nibble becomes the int8 16 (q - 8), as nibble ^ 8 in the high half of a byte is the two's complement q - 8. With value = d q - m of a group (d = d * s0, m = dmin * m0):
//   sum_k (d q_k - m) x_k = d * sum_g (sx_g / 16) acc_g + z * sum_g sx_g xsum_g,   acc_g = 16 sum_k (q_k - 8) xq_k,   z = 8 d - m
// d and 8 d are exact in FP32 and z is rounded once, so d == 0 with m != 0 needs no special case.
//
// The IMMA sum of an activation group starts at MAGIC_BITS (1.5 * 2^23) and stays below 2^22 in magnitude, so its bits are the float MAGIC + acc and one subtraction gives acc exactly.

namespace ampw4a8 {

static constexpr int      GK         = 256;
static constexpr uint32_t MAGIC_BITS = 0x4B400000u;
static constexpr float    MAGIC_F    = 12582912.0f;
static constexpr int      SMEM_LIMIT = 101376;

static constexpr int Q4K_BLOCK = 144;
static constexpr int Q4K_SC    = 4;
static constexpr int Q4K_QS    = 16;
static constexpr int Q4U_TILE  = 2128;
static constexpr int Q4U_DM    = 2048;
static constexpr int Q4U_M0    = 2112;

static_assert(MAGIC_BITS == (((uint32_t) (127 + 23) << 23) | (1u << 22)), "MAGIC_BITS is the float 1.5 * 2^23");
static_assert(MAGIC_F == 1.5f * 8388608.0f, "MAGIC_F is the float 1.5 * 2^23");
static_assert(64 * 128 * 127 < (1 << 22), "the IMMA sum of 64 columns must fit the magic float");

#ifndef GGML_CUDA_W4A8_STANDALONE
static_assert(sizeof(block_q4_K) == Q4K_BLOCK, "block_q4_K size");
static_assert(offsetof(block_q4_K, scales) == Q4K_SC && offsetof(block_q4_K, qs) == Q4K_QS, "block_q4_K layout");
static_assert(G15_Q4U_TILE_BYTES == Q4U_TILE && G15_Q4U_DM_OFFSET == Q4U_DM && G15_Q4U_M_OFFSET == Q4U_M0, "Q4U layout");
#endif

template <typename... A> static __host__ __device__ __forceinline__ void unused(const A &...) {}

static inline size_t pad256(size_t n) {
    return (n + 255) & ~(size_t) 255;
}

// ---------------------------------------------------------------------------------------------------------------------
// raw Q4_K: a group must be one (d, m) pair

static __global__ void __launch_bounds__(256) k_check_q4k(const uint8_t * __restrict__ src, int64_t n_blocks, int * __restrict__ bad) {
    int my_bad = 0;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n_blocks; i += (int64_t) gridDim.x * 256) {
        const uint8_t * b  = src + i * Q4K_BLOCK;
        const uint8_t * sc = b + Q4K_SC;
        const half2 dm = *reinterpret_cast<const half2 *>(b);
        const int s0 = sc[0] & 63;
        const int m0 = sc[4] & 63;
        int same = 1;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            const int sj = j < 4 ? (sc[j] & 63)     : ((sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4));
            const int mj = j < 4 ? (sc[j + 4] & 63) : ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
            same &= (sj == s0) & (mj == m0);
        }
        my_bad |= !same || !isfinite(__low2float(dm)) || !isfinite(__high2float(dm));
    }
    if (my_bad) {
        atomicOr(bad, 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// activations

// below this a group counts as zero: 127 / amax must stay finite
static constexpr float AMAX_MIN = 1.0e-30f;

// largest |x| of every token, one block per token (GRP = 0 only)
static __global__ void __launch_bounds__(256) k_token_max(const float * __restrict__ x, int x_ld, int K, float * __restrict__ tmax) {
    __shared__ float s_max[8];
    const int tid = threadIdx.x;
    const float * xr = x + (size_t) blockIdx.x * x_ld;
    float am = 0.0f;
    for (int k = tid; k < K; k += 256) {
        am = fmaxf(am, fabsf(xr[k]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    if ((tid & 31) == 0) {
        s_max[tid >> 5] = am;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            am = fmaxf(am, s_max[i]);
        }
        tmax[blockIdx.x] = am;
    }
}

// One warp per (token, 256 columns), 8 columns per lane, warp shuffles only
template <int GRP, bool VEC>
static __global__ void __launch_bounds__(256) k_quant_act(
        const float * __restrict__ x, int x_ld, int K, int T, int ldt, int kind,
        uint8_t * __restrict__ xq, float * __restrict__ sx, float * __restrict__ xs, const float * __restrict__ tmax) {
    constexpr int SUB   = GRP == 32 ? 32 : 64; // columns per stored scale
    constexpr int LANES = SUB / 8;

    const int lane = threadIdx.x & 31;
    const int G    = K / GK;
    const int n    = T * G;

    for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < n; i += gridDim.x * 8) {
        const int tok = i / G;
        const int gr  = i - tok * G;
        const float * xr = x + (size_t) tok * x_ld + gr * GK + lane * 8;
        float v[8];
        if constexpr (VEC) {
            const float4 a = reinterpret_cast<const float4 *>(xr)[0];
            const float4 b = reinterpret_cast<const float4 *>(xr)[1];
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = xr[e];
            }
        }

        float am = 0.0f;
        if constexpr (GRP == 0) {
            am = tmax[tok];
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                am = fmaxf(am, fabsf(v[e]));
            }
#pragma unroll
            for (int o = LANES / 2; o > 0; o >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            }
        }
        const bool  live  = am > AMAX_MIN;
        const float scale = live ? __fdiv_rn(am, 127.0f) : 0.0f;
        const float inv   = live ? __fdiv_rn(127.0f, am) : 0.0f;

        // word 0 / 1: even / odd columns (Q4U) or columns 0..3 / 4..7 (Q4_K) of this lane's 8, see act_pos
        const bool q4u = kind == SRC_Q4U;
        int      sum  = 0;
        uint32_t w[2] = { 0u, 0u };
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int q = max(-127, min(127, __float2int_rn(__fmul_rn(v[e], inv))));
            const uint32_t b = (uint32_t) (q & 255);
            const int wi = q4u ? (e & 1)        : (e >> 2);
            const int sh = q4u ? (e >> 1) * 8   : (e & 3) * 8;
            w[0] |= wi == 0 ? b << sh : 0u;
            w[1] |= wi == 1 ? b << sh : 0u;
            sum  += q;
        }
        const int u  = lane & 7;
        const int p0 = q4u ? (u & 3) * 16 + (u >> 2) * 8 : (u & 1) * 32 + (u >> 1) * 4;
        uint8_t * dst = xq + (size_t) tok * K + gr * GK + (lane >> 3) * 64 + p0;
        *reinterpret_cast<uint32_t *>(dst)                   = w[0];
        *reinterpret_cast<uint32_t *>(dst + (q4u ? 4 : 16)) = w[1];

#pragma unroll
        for (int o = LANES / 2; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if ((lane & (LANES - 1)) == 0) {
            sx[(size_t) (gr * (GK / SUB) + lane / LANES) * ldt + tok] = __fmul_rn(scale, 0.0625f);
        }
        float ws = __fmul_rn((float) sum, scale);
#pragma unroll
        for (int o = 16; o >= LANES; o >>= 1) {
            ws = __fadd_rn(ws, __shfl_xor_sync(0xffffffffu, ws, o));
        }
        if (lane == 0) {
            xs[(size_t) gr * ldt + tok] = ws;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM

// Block = RW x TW warps; a warp owns MR tiles of 16 rows and NT groups of 8 tokens. One ring stage = 64 columns of the block's weights and tokens plus the token scales; the first stage of a 256-column group also carries that group's factors and token sums.
template <int MR_, int NT_, int RW_, int TW_>
struct tile_shape {
    static constexpr int MR = MR_, NT = NT_, RW = RW_, TW = TW_;
    static constexpr int NWARP = RW * TW;
    static constexpr int NTH   = NWARP * 32;
    static constexpr int TILES = RW * MR;
    static constexpr int ROWS  = TILES * 16;
    static constexpr int TOK   = TW * NT * 8;

    static constexpr int PART_U4 = NTH * MR * NT; // float4 of one piece's partial sums

    static_assert(128 % TOK == 0, "token blocks must tile the padded token stride");
};

using shape_prefill = tile_shape<4, 4, 2, 4>; // 128 rows x 128 tokens, 8 warps
using shape_verify  = tile_shape<2, 2, 4, 2>; // 128 rows x 32 tokens, 8 warps

template <typename SH, int KIND_, int SUB_>
struct tile_cfg : SH {
    static constexpr int KIND = KIND_;
    static constexpr int NSUB = 64 / SUB_;          // activation scales per token and stage
    static constexpr int SMAX = SH::TOK > 32 ? 7 : 12;

    static constexpr int F_TILE = KIND == SRC_Q4U ? Q4U_TILE - Q4U_DM : 16 * Q4K_QS; // factor bytes per tile and group

    static constexpr int W_B  = SH::ROWS * 32;
    static constexpr int X_B  = SH::TOK * 64;
    static constexpr int SX_B = SH::TOK * 4 * NSUB;
    static constexpr int XS_B = SH::TOK * 4;
    static constexpr int F_B  = SH::TILES * F_TILE;
    static constexpr int ST_B = W_B + X_B + SX_B + XS_B + F_B;

    static constexpr int X_OFF  = W_B;
    static constexpr int SX_OFF = X_OFF + X_B;
    static constexpr int XS_OFF = SX_OFF + SX_B;
    static constexpr int F_OFF  = XS_OFF + XS_B;

    static constexpr int TAIL_MAX = SMAX * 16 + 16;
    static constexpr int S_FIT    = (SMEM_LIMIT - TAIL_MAX) / ST_B;
    static constexpr int S        = S_FIT < SMAX ? S_FIT : SMAX;
    static constexpr int BAR_OFF  = S * ST_B;
    static constexpr int TK_OFF   = BAR_OFF + 2 * S * 8;
    static constexpr int SMEM     = TK_OFF + 16;

    static constexpr int W_U4  = W_B / 16;
    static constexpr int X_U4  = X_B / 16;
    static constexpr int SX_U4 = SX_B / 16;
    static constexpr int XS_U4 = XS_B / 16;
    static constexpr int F_U4  = F_B / 16;
    static constexpr int NW    = (W_U4 + SH::NTH - 1) / SH::NTH;
    static constexpr int NX    = (X_U4 + SH::NTH - 1) / SH::NTH;

    static_assert(S >= 4, "at least four ring stages");
    static_assert(SMEM <= SMEM_LIMIT, "shared memory must fit the 99 KiB sm_86 limit");
    static_assert(SX_U4 + XS_U4 + F_U4 <= SH::NTH, "one record copy per thread");
    static_assert(ST_B % 128 == 0, "stage alignment");
};

static constexpr int VERIFY_MAX_N = 64;
static constexpr int T_ALIGN      = 128;  // ldt of the token scales and sums: every token block reads whole 16 B records
static constexpr size_t WS_CAP    = (size_t) 16 << 20;

struct plan {
    int full;   // units 0 .. full - 1 run whole
    int parts;  // units full .. split along K into `parts` pieces each
    int total;  // tickets that carry work
    int rgrp;   // row blocks that share one pass over the token blocks (L2 reuse of weights)
    int nrb;
    int ntb;
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t smem_u32(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void cp16(uint32_t dst, const void * src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void bar_init(uint32_t bar, int count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}

// arrives on `bar` once every cp.async this thread issued so far has landed (counted against the init count)
static __device__ __forceinline__ void bar_arrive_copies(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(bar) : "memory");
}

static __device__ __forceinline__ void bar_arrive(uint32_t bar) {
    unsigned long long state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(state) : "r"(bar) : "memory");
    unused(state);
}

static __device__ __forceinline__ void bar_wait(uint32_t bar, uint32_t parity) {
    uint32_t done;
    do {
        asm volatile(
            "{\n"
            " .reg .pred p;\n"
            " mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    } while (!done);
}

// 8x8 matrices of 16-bit elements: matrix i has its row j at the address of lane 8 i + j, lane l receives words l % 4 of row l / 4 of all four
static __device__ __forceinline__ uint4 ldmatrix_x4(uint32_t addr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

// d = a * b + MAGIC_BITS (first k32 step of an activation group)
static __device__ __forceinline__ void imma_first(uint32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC_BITS));
}

static __device__ __forceinline__ void imma(uint32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A fragment of k32 step H (0 or 1) of a stage, every byte 16 (q - 8)
template <int KIND, int H>
static __device__ __forceinline__ void a_frag(uint32_t (&a)[4], const uint4 & w) {
    if constexpr (KIND == SRC_Q4U) {
        const uint32_t lo = H == 0 ? w.x : w.z; // row g
        const uint32_t hi = H == 0 ? w.y : w.w; // row g + 8
        a[0] = (lo << 4) & 0xF0F0F0F0u;
        a[1] = (hi << 4) & 0xF0F0F0F0u;
        a[2] = lo & 0xF0F0F0F0u;
        a[3] = hi & 0xF0F0F0F0u;
    } else {
        constexpr int SH = H == 0 ? 4 : 0;
        a[0] = ((w.x << SH) ^ 0x80808080u) & 0xF0F0F0F0u;
        a[1] = ((w.y << SH) ^ 0x80808080u) & 0xF0F0F0F0u;
        a[2] = ((w.z << SH) ^ 0x80808080u) & 0xF0F0F0F0u;
        a[3] = ((w.w << SH) ^ 0x80808080u) & 0xF0F0F0F0u;
    }
}

// f += acc * (d * sx), c = MAGIC_BITS + acc
static __device__ __forceinline__ float fold(float f, uint32_t c, float d, float sx) {
    return __fmaf_rn(__fsub_rn(__uint_as_float(c), MAGIC_F), __fmul_rn(d, sx), f);
}

// {d, z = 8 d - m} of one row from the factor bytes of its tile and group
template <int KIND>
static __device__ __forceinline__ float2 row_factors(const uint8_t * f, int row) {
    float d, dmin, m0;
    if constexpr (KIND == SRC_Q4U) {
        const half2 dm = *reinterpret_cast<const half2 *>(f + row * 4);
        d    = __low2float(dm);
        dmin = __high2float(dm);
        m0   = (float) (uint32_t) f[Q4U_M0 - Q4U_DM + row];
    } else {
        const uint8_t * b = f + row * Q4K_QS;
        const half2 dm = *reinterpret_cast<const half2 *>(b);
        d    = __fmul_rn(__low2float(dm), (float) (uint32_t) (b[Q4K_SC] & 63));
        dmin = __high2float(dm);
        m0   = (float) (uint32_t) (b[Q4K_SC + 4] & 63);
    }
    return make_float2(d, __fmaf_rn(-dmin, m0, __fmul_rn(d, 8.0f)));
}

#endif // !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

template <typename C>
static __global__ void __launch_bounds__(C::NTH, 1) k_w4a8_gemm(
        const uint8_t * __restrict__ w,
        const uint8_t * __restrict__ xq,
        const float   * __restrict__ sx,
        const float   * __restrict__ xs,
        float         * __restrict__ y,
        int M, int K, int T, int ldt, int y_ld,
        const plan pl,
        unsigned int  * __restrict__ ctr,
        float4        * __restrict__ ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MR = C::MR, NT = C::NT, TW = C::TW, S = C::S, NTH = C::NTH, NSUB = C::NSUB, KIND = C::KIND;
    constexpr bool Q4U = KIND == SRC_Q4U;

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t s_base    = smem_u32(smem);
    const uint32_t bar_full  = s_base + C::BAR_OFF;
    const uint32_t bar_empty = bar_full + S * 8;
    volatile int * s_tk = reinterpret_cast<volatile int *>(smem + C::TK_OFF); // [0], [1]: tickets, [2]: split arrivals

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int rw   = warp / TW;
    const int tw   = warp % TW;
    const int G       = K / GK;
    const int n_tiles = M / 16;

    if (tid == 0) {
        for (int i = 0; i < S; ++i) {
            bar_init(bar_full  + i * 8, NTH);
            bar_init(bar_empty + i * 8, C::NWARP);
        }
    }
    __syncthreads();

    // per-lane byte offsets inside a stage
    const int w_off  = ((rw * MR) * 32 + lane) * 16;                    // + r * 512
    const int x_off  = C::X_OFF + (((tw * NT) * 8 + g) * 4 + t) * 16;  // + n * 512
    const int tk_off = ((tw * NT) * 8 + 2 * t) * 4;                    // + n * 32
    const int f_off  = C::F_OFF + (rw * MR) * C::F_TILE;               // + r * F_TILE

    int fill_slot = 0, fill_round = 0;
    int use_slot  = 0, use_round  = 0;
    int tk_sel    = 0;

#pragma unroll 1
    for (;;) {
        if (tid == 0) {
            s_tk[tk_sel] = (int) atomicAdd(ctr, 1u);
        }
        __syncthreads();
        const int u = s_tk[tk_sel];
        tk_sel ^= 1;
        if (u >= pl.total) {
            break;
        }

        const bool whole = u < pl.full;
        const int  piece = whole ? 0 : (u - pl.full) % pl.parts;
        const int  unit  = whole ? u : pl.full + (u - pl.full) / pl.parts;
        const int  gb    = whole ? 0 : (piece * G) / pl.parts;
        const int  ge    = whole ? G : ((piece + 1) * G) / pl.parts;
        const int  NK    = (ge - gb) * 4;

        // rgrp row blocks pass over all token blocks together
        const int rg    = unit / (pl.rgrp * pl.ntb);
        const int rg_n  = min(pl.rgrp, pl.nrb - rg * pl.rgrp);
        const int ix    = unit - rg * pl.rgrp * pl.ntb;
        const int rb    = rg * pl.rgrp + ix % rg_n;
        const int tb    = ix / rg_n;
        const int tile0 = rb * C::TILES;
        const int tok0  = tb * C::TOK;
        const int ntile = min(C::TILES, n_tiles - tile0);
        const int ntok  = min(C::TOK, T - tok0);

        // loader sources of this thread; an out-of-range copy reads 0 bytes from a valid address and clears its slot
        const uint8_t * wsrc[C::NW];
        bool wok[C::NW];
#pragma unroll
        for (int i = 0; i < C::NW; ++i) {
            const int p  = tid + i * NTH;
            const int q  = p & 31;
            wok[i] = (p >> 5) < ntile;
            const size_t tl = tile0 + (wok[i] ? p >> 5 : 0);
            if constexpr (Q4U) {
                wsrc[i] = w + (tl * G + gb) * Q4U_TILE + q * 16;
            } else {
                // slot 16 h + row: bytes 16 h .. of the row's 32 B run
                wsrc[i] = w + ((tl * 16 + (q & 15)) * G + gb) * Q4K_BLOCK + Q4K_QS + (q >> 4) * 16;
            }
        }
        const uint8_t * xsrc[C::NX];
        bool xok[C::NX];
#pragma unroll
        for (int i = 0; i < C::NX; ++i) {
            const int p  = tid + i * NTH;
            const int tl = p >> 2;
            xok[i]  = tl < ntok;
            xsrc[i] = xq + (size_t) (tok0 + (xok[i] ? tl : 0)) * K + (size_t) gb * GK + (p & 3) * 16;
        }

        auto issue = [&](int k) {
            constexpr int W_STEP = Q4U ? 512 : 32;
            constexpr int W_GAP  = Q4U ? Q4U_TILE - 4 * 512 : Q4K_BLOCK - 4 * 32;
            if (fill_round > 0) {
                bar_wait(bar_empty + fill_slot * 8, (fill_round - 1) & 1);
            }
            const uint32_t dst = s_base + fill_slot * C::ST_B;
#pragma unroll
            for (int i = 0; i < C::NW; ++i) {
                const int p = tid + i * NTH;
                if (C::NW * NTH == C::W_U4 || p < C::W_U4) {
                    cp16(dst + p * 16, wsrc[i], wok[i]);
                }
                wsrc[i] += W_STEP + ((k & 3) == 3 ? W_GAP : 0);
            }
#pragma unroll
            for (int i = 0; i < C::NX; ++i) {
                const int p = tid + i * NTH;
                if (C::NX * NTH == C::X_U4 || p < C::X_U4) {
                    cp16(dst + C::X_OFF + p * 16, xsrc[i], xok[i]);
                }
                xsrc[i] += 64;
            }
            if (tid < C::SX_U4) {
                constexpr int REC = C::TOK / 4;
                cp16(dst + C::SX_OFF + tid * 16, sx + (size_t) ((gb * 4 + k) * NSUB + tid / REC) * ldt + tok0 + (tid % REC) * 4, true);
            } else if ((k & 3) == 0) {
                const int gr = gb + (k >> 2);
                const int q  = tid - C::SX_U4;
                const int qf = q - C::XS_U4;
                if (qf < 0) {
                    cp16(dst + C::XS_OFF + q * 16, xs + (size_t) gr * ldt + tok0 + q * 4, true);
                } else if (qf < C::F_U4) {
                    constexpr int REC = C::F_TILE / 16;
                    const int  tl = qf / REC;
                    const int  j  = qf % REC;
                    const bool ok = tl < ntile;
                    const size_t ta = tile0 + (ok ? tl : 0);
                    const uint8_t * p = Q4U ? w + (ta * G + gr) * Q4U_TILE + Q4U_DM + j * 16
                                            : w + ((ta * 16 + j) * G + gr) * Q4K_BLOCK;
                    cp16(dst + C::F_OFF + qf * 16, p, ok);
                }
            }
            bar_arrive_copies(bar_full + fill_slot * 8);
            if (++fill_slot == S) {
                fill_slot = 0;
                ++fill_round;
            }
        };

#pragma unroll 1
        for (int k = 0; k < S - 1 && k < NK; ++k) {
            issue(k);
        }

        float f[MR][NT][4];
        float d[MR][2];
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            d[r][0] = d[r][1] = 0.0f;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    f[r][n][e] = 0.0f;
                }
            }
        }

#pragma unroll 1
        for (int gi = 0; gi < ge - gb; ++gi) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int k = gi * 4 + h;
                bar_wait(bar_full + use_slot * 8, use_round & 1);
                const uint8_t * st = smem + use_slot * C::ST_B;

                if (h == 0) {
                    float2 su[NT];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        su[n] = *reinterpret_cast<const float2 *>(st + C::XS_OFF + tk_off + n * 32);
                    }
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const float2 lo = row_factors<KIND>(st + f_off + r * C::F_TILE, g);
                        const float2 hi = row_factors<KIND>(st + f_off + r * C::F_TILE, g + 8);
                        d[r][0] = lo.x;
                        d[r][1] = hi.x;
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            f[r][n][0] = __fmaf_rn(lo.y, su[n].x, f[r][n][0]);
                            f[r][n][1] = __fmaf_rn(lo.y, su[n].y, f[r][n][1]);
                            f[r][n][2] = __fmaf_rn(hi.y, su[n].x, f[r][n][2]);
                            f[r][n][3] = __fmaf_rn(hi.y, su[n].y, f[r][n][3]);
                        }
                    }
                }

                uint4  xv[NT];
                float2 sv[NSUB][NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    xv[n] = *reinterpret_cast<const uint4 *>(st + x_off + n * 512);
#pragma unroll
                    for (int s = 0; s < NSUB; ++s) {
                        sv[s][n] = *reinterpret_cast<const float2 *>(st + C::SX_OFF + s * C::TOK * 4 + tk_off + n * 32);
                    }
                }
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    uint4 wv;
                    if constexpr (Q4U) {
                        wv = *reinterpret_cast<const uint4 *>(st + w_off + r * 512);
                    } else {
                        wv = ldmatrix_x4(s_base + use_slot * C::ST_B + w_off + r * 512);
                    }
                    uint32_t a0[4], a1[4];
                    a_frag<KIND, 0>(a0, wv);
                    a_frag<KIND, 1>(a1, wv);

                    uint32_t c[NSUB][NT][4];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        imma_first(c[0][n], a0, xv[n].x, xv[n].y);
                    }
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if constexpr (NSUB == 2) {
                            imma_first(c[1][n], a1, xv[n].z, xv[n].w);
                        } else {
                            imma(c[0][n], a1, xv[n].z, xv[n].w);
                        }
                    }
#pragma unroll
                    for (int s = 0; s < NSUB; ++s) {
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            f[r][n][0] = fold(f[r][n][0], c[s][n][0], d[r][0], sv[s][n].x);
                            f[r][n][1] = fold(f[r][n][1], c[s][n][1], d[r][0], sv[s][n].y);
                            f[r][n][2] = fold(f[r][n][2], c[s][n][2], d[r][1], sv[s][n].x);
                            f[r][n][3] = fold(f[r][n][3], c[s][n][3], d[r][1], sv[s][n].y);
                        }
                    }
                }

                __syncwarp();
                if (lane == 0) {
                    bar_arrive(bar_empty + use_slot * 8);
                }
                if (++use_slot == S) {
                    use_slot = 0;
                    ++use_round;
                }
                if (k + S - 1 < NK) {
                    issue(k + S - 1);
                }
            }
        }

        // a piece of a split unit leaves its sums; the last piece to arrive adds all of them in piece order and writes
        bool emit = true;
        if (!whole) {
            const int j = unit - pl.full;
            float4 * wp = ws + (size_t) (j * pl.parts + piece) * C::PART_U4 + tid;
#pragma unroll
            for (int r = 0; r < MR; ++r) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    __stcg(wp + (r * NT + n) * NTH, make_float4(f[r][n][0], f[r][n][1], f[r][n][2], f[r][n][3]));
                    f[r][n][0] = f[r][n][1] = f[r][n][2] = f[r][n][3] = 0.0f;
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                s_tk[2] = (int) atomicAdd(ctr + 1 + j, 1u);
            }
            __syncthreads();
            emit = s_tk[2] == pl.parts - 1;
            if (emit) {
                __threadfence();
#pragma unroll 1
                for (int q = 0; q < pl.parts; ++q) {
                    const float4 * rp = ws + (size_t) (j * pl.parts + q) * C::PART_U4 + tid;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            const float4 v = __ldcg(rp + (r * NT + n) * NTH);
                            f[r][n][0] = __fadd_rn(f[r][n][0], v.x);
                            f[r][n][1] = __fadd_rn(f[r][n][1], v.y);
                            f[r][n][2] = __fadd_rn(f[r][n][2], v.z);
                            f[r][n][3] = __fadd_rn(f[r][n][3], v.w);
                        }
                    }
                }
            }
        }

        if (emit) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tk = (tw * NT + n) * 8 + 2 * t + e;
                    if (tk >= ntok) {
                        continue;
                    }
                    float * yr = y + (size_t) (tok0 + tk) * y_ld + (size_t) tile0 * 16 + g;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const int tl = rw * MR + r;
                        if (tl < ntile) {
                            yr[tl * 16]     = f[r][n][e];
                            yr[tl * 16 + 8] = f[r][n][2 + e];
                        }
                    }
                }
            }
        }
    }
#else
    unused(w, xq, sx, xs, y, M, K, T, ldt, y_ld, pl, ctr, ws);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// host side

static int act_ldt(int T) {
    return (T + T_ALIGN - 1) / T_ALIGN * T_ALIGN;
}

static bool grp_ok(int grp) {
    return grp == 64 || grp == 32 || grp == 0;
}

int check_q4k(const void * src, int M, int K, int * bad_dev, cudaStream_t stream) {
    if (M <= 0 || K <= 0 || K % GK != 0) {
        return 1;
    }
    const int64_t n_blocks = (int64_t) M * (K / GK);
    k_check_q4k<<<(int) std::min<int64_t>((n_blocks + 255) / 256, 4096), 256, 0, stream>>>((const uint8_t *) src, n_blocks, bad_dev);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

static size_t sx_bytes(int K, int T, int grp) {
    return pad256((size_t) (K / (grp == 32 ? 32 : 64)) * act_ldt(T) * sizeof(float));
}

static size_t xs_bytes(int K, int T) {
    return pad256((size_t) (K / GK) * act_ldt(T) * sizeof(float));
}

// grp 0 appends the per-token maxima
size_t act_bytes(int K, int T, int grp) {
    return pad256((size_t) T * K) + sx_bytes(K, T, grp) + xs_bytes(K, T) + (grp == 0 ? pad256((size_t) T * sizeof(float)) : 0);
}

void act_views(void * base, int K, int T, int grp, uint8_t ** xq, float ** sx, float ** xs, int * ldt) {
    char * p = (char *) base;
    *xq  = (uint8_t *) p;
    *sx  = (float *) (p + pad256((size_t) T * K));
    *xs  = (float *) (p + pad256((size_t) T * K) + sx_bytes(K, T, grp));
    *ldt = act_ldt(T);
}

int quant_act(const float * x, int x_ld, int K, int T, int kind, int grp, void * act, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || K % GK != 0 || x_ld < K || !grp_ok(grp) || (int64_t) T * (K / GK) > INT32_MAX / 2) {
        return 1;
    }
    uint8_t * xq; float * sx; float * xs; int ldt;
    act_views(act, K, T, grp, &xq, &sx, &xs, &ldt);
    float * tmax = nullptr;
    if (grp == 0) {
        tmax = (float *) ((char *) xs + xs_bytes(K, T));
        k_token_max<<<T, 256, 0, stream>>>(x, x_ld, K, tmax);
    }
    const bool vec    = (x_ld % 4) == 0 && ((uintptr_t) x % 16) == 0;
    const int  blocks = std::min((T * (K / GK) + 7) / 8, 8192);
    auto * kern = grp == 64 ? (vec ? k_quant_act<64, true> : k_quant_act<64, false>)
                : grp == 32 ? (vec ? k_quant_act<32, true> : k_quant_act<32, false>)
                :             (vec ? k_quant_act< 0, true> : k_quant_act< 0, false>);
    kern<<<blocks, 256, 0, stream>>>(x, x_ld, K, T, ldt, kind, xq, sx, xs, tmax);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

// Tail of the last wave: split the leftover units along K when that ends sooner. A piece costs about OVH groups beside
// its own (ring fill, partial sums out and back).
template <typename C>
static plan make_plan(int M, int K, int T, int nsm) {
    const int G   = K / GK;
    const int nrb = (M / 16 + C::TILES - 1) / C::TILES;
    const int ntb = (T + C::TOK - 1) / C::TOK;
    const int U   = nrb * ntb;
    plan p;
    p.full  = U;
    p.parts = 1;
    p.total = U;
    p.rgrp  = ntb <= 4 ? 1 : std::min(nrb, 8);
    p.nrb   = nrb;
    p.ntb   = ntb;

    const int rem = U % nsm;
    if (rem == 0 || G < 2) {
        return p;
    }
    constexpr double OVH = 2.0;
    const double piece_b = (double) C::PART_U4 * 16.0;
    double best   = G + OVH;
    int    best_q = 1;
    for (int q = 2; q <= std::min(G, 32); ++q) {
        if ((double) rem * q * piece_b > (double) WS_CAP) {
            break;
        }
        const double waves = (double) ((rem * q + nsm - 1) / nsm);
        const double cost  = waves * ((double) ((G + q - 1) / q) + OVH);
        if (cost < 0.97 * best) {
            best   = cost;
            best_q = q;
        }
    }
    if (best_q > 1) {
        p.full  = U - rem;
        p.parts = best_q;
        p.total = p.full + rem * best_q;
    }
    return p;
}

template <typename C>
static size_t ws_bytes_cfg(int M, int K, int T, int nsm) {
    const plan p = make_plan<C>(M, K, T, nsm);
    const int  split = p.parts > 1 ? p.total - p.full : 0;
    const int  n_split_units = p.parts > 1 ? split / p.parts : 0;
    return pad256((size_t) (1 + n_split_units) * sizeof(unsigned int)) + (size_t) split * C::PART_U4 * 16;
}

size_t gemm_ws_bytes(int M, int K, int T, int nsm) {
    nsm = std::max(1, nsm);
    return T <= VERIFY_MAX_N ? ws_bytes_cfg<shape_verify>(M, K, T, nsm) : ws_bytes_cfg<shape_prefill>(M, K, T, nsm);
}

template <typename SH>
static constexpr int smem_max_shape() {
    return std::max(std::max(tile_cfg<SH, SRC_Q4U, 64>::SMEM, tile_cfg<SH, SRC_Q4U, 32>::SMEM),
                    std::max(tile_cfg<SH, SRC_Q4K, 64>::SMEM, tile_cfg<SH, SRC_Q4K, 32>::SMEM));
}

int smem_bytes_max() {
    return std::max(smem_max_shape<shape_prefill>(), smem_max_shape<shape_verify>());
}

template <typename C>
static int launch_gemm(const void * w, const void * act, int grp, float * y, int M, int K, int T, int y_ld, int nsm,
        void * ws, cudaStream_t stream) {
    static std::atomic<bool> attr_done[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 2;
    }
    if (dev < 0 || dev >= 64 || !attr_done[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(reinterpret_cast<const void *>(k_w4a8_gemm<C>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            return 2;
        }
        if (dev >= 0 && dev < 64) {
            attr_done[dev].store(true, std::memory_order_release);
        }
    }

    const plan p = make_plan<C>(M, K, T, nsm);
    const int  n_split_units = p.parts > 1 ? (p.total - p.full) / p.parts : 0;
    unsigned int * ctr = (unsigned int *) ws;
    float4 * partial = (float4 *) ((char *) ws + pad256((size_t) (1 + n_split_units) * sizeof(unsigned int)));
    if (cudaMemsetAsync(ctr, 0, (size_t) (1 + n_split_units) * sizeof(unsigned int), stream) != cudaSuccess) {
        return 2;
    }

    uint8_t * xq; float * sx; float * xs; int ldt;
    act_views(const_cast<void *>(act), K, T, grp, &xq, &sx, &xs, &ldt);

    const int blocks = std::max(1, std::min(nsm, p.total));
    k_w4a8_gemm<C><<<blocks, C::NTH, C::SMEM, stream>>>((const uint8_t *) w, xq, sx, xs, y, M, K, T, ldt, y_ld, p, ctr, partial);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int gemm(const void * w, int kind, const void * act, int grp, float * y, int M, int K, int T, int y_ld, int nsm,
         void * ws, cudaStream_t stream) {
    if (M <= 0 || M % 16 != 0 || K <= 0 || K % GK != 0 || T <= 0 || y_ld < M || !grp_ok(grp) || (kind != SRC_Q4K && kind != SRC_Q4U)) {
        return 1;
    }
    nsm = std::max(1, nsm);
    // grp 0 stores the token's scale once per 64 columns and runs the group-64 kernel
    const bool verify = T <= VERIFY_MAX_N;
    auto * fn = kind == SRC_Q4U
        ? (grp == 32 ? (verify ? launch_gemm<tile_cfg<shape_verify, SRC_Q4U, 32>> : launch_gemm<tile_cfg<shape_prefill, SRC_Q4U, 32>>)
                     : (verify ? launch_gemm<tile_cfg<shape_verify, SRC_Q4U, 64>> : launch_gemm<tile_cfg<shape_prefill, SRC_Q4U, 64>>))
        : (grp == 32 ? (verify ? launch_gemm<tile_cfg<shape_verify, SRC_Q4K, 32>> : launch_gemm<tile_cfg<shape_prefill, SRC_Q4K, 32>>)
                     : (verify ? launch_gemm<tile_cfg<shape_verify, SRC_Q4K, 64>> : launch_gemm<tile_cfg<shape_prefill, SRC_Q4K, 64>>));
    return fn(w, act, grp, y, M, K, T, y_ld, nsm, ws, stream);
}

} // namespace ampw4a8

// ---------------------------------------------------------------------------------------------------------------------
// ggml glue

#ifndef GGML_CUDA_W4A8_STANDALONE

namespace ampw4a8 {

static int env_int(const char * name, int defval) {
    const char * e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : defval;
}

static bool enabled() {
    static const bool on = env_int("GGML_CUDA_W4A8_PREFILL", 0) != 0;
    return on;
}

static int min_n() {
    static const int v = std::max(1, env_int("GGML_CUDA_W4A8_PREFILL_MIN_N", 33));
    return v;
}

static int max_n() {
    static const int v = std::max(0, env_int("GGML_CUDA_W4A8_PREFILL_MAX_N", 0));
    return v;
}

static int act_grp() {
    static const int v = []() {
        const int g = env_int("GGML_CUDA_W4A8_PREFILL_GRP", 64);
        if (!grp_ok(g)) {
            GGML_LOG_WARN("w4a8-imma-prefill: GGML_CUDA_W4A8_PREFILL_GRP=%d is not 64, 32 or 0, using 64\n", g);
            return 64;
        }
        return g;
    }();
    return v;
}

static bool device_ok(int device) {
    const auto & info = ggml_cuda_info().devices[device];
    return GGML_CUDA_CC_IS_NVIDIA(info.cc) &&
           info.cc >= GGML_CUDA_CC_AMPERE && info.cc < GGML_CUDA_CC_HOPPER &&
           ggml_cuda_highest_compiled_arch(info.cc) >= GGML_CUDA_CC_AMPERE &&
           info.smpbo >= (size_t) smem_bytes_max();
}

static bool shape_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!src0 || !src1 || !dst ||
            src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->view_src != nullptr || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K < GK || K % GK != 0 || K > INT32_MAX / 2 || M < 16 || M % 16 != 0 || M > INT32_MAX / 2 || N * (K / GK) > INT32_MAX / 2 ||
            src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q4_K) || src0->nb[1] != (size_t) (K / GK) * sizeof(block_q4_K) ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (src1->nb[1] / sizeof(float) > (size_t) INT32_MAX || dst->nb[1] / sizeof(float) > (size_t) INT32_MAX) {
        return false;
    }
    return true;
}

// What happened to a weight at N >= min_n
struct weight_entry {
    ggml_backend_buffer_t buffer = nullptr;
    int64_t  ne0  = 0;
    int64_t  ne1  = 0;
    int      dev  = -1;
    int      kind = SRC_Q4U;
    bool     uniform = true;  // raw Q4_K: every group is one (d, m) pair
    uint64_t uses    = 0;     // products run on W4A8
};

static std::mutex                                     g_mu;
static std::unordered_map<const void *, weight_entry> g_weights;
static size_t                                         g_scratch_peak = 0; // activations + partial sums of one product
static size_t                                         g_logged       = 0; // weights in the last summary

static weight_entry * find_locked(int device, const ggml_tensor * src0, int kind) {
    auto it = g_weights.find(src0->data);
    if (it == g_weights.end()) {
        return nullptr;
    }
    weight_entry & e = it->second;
    return e.buffer == src0->buffer && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1] && e.dev == device && e.kind == kind ? &e : nullptr;
}

static weight_entry & add_locked(int device, const ggml_tensor * src0, int kind, bool uniform) {
    weight_entry e;
    e.buffer  = src0->buffer;
    e.ne0     = src0->ne[0];
    e.ne1     = src0->ne[1];
    e.dev     = device;
    e.kind    = kind;
    e.uniform = uniform;
    return g_weights[src0->data] = e;
}

static void log_summary_locked(const char * when) {
    size_t n_u = 0, n_k = 0, n_bad = 0;
    double mib = 0.0;
    for (const auto & kv : g_weights) {
        const weight_entry & e = kv.second;
        if (e.uses == 0) {
            n_bad++;
            continue;
        }
        (e.kind == SRC_Q4U ? n_u : n_k)++;
        mib += (double) e.ne1 * (double) (e.ne0 / GK) * (e.kind == SRC_Q4U ? Q4U_TILE / 16 : Q4K_BLOCK) / (1024.0 * 1024.0);
    }
    GGML_LOG_INFO("w4a8-imma-prefill: SUMMARY (%s): %zu/%zu weights at N >= %d on W4A8 (%zu compact Q4U, %zu raw Q4_K, %.1f MiB read in place), "
                  "%zu declined, extra weight VRAM 0 MiB, scratch peak %.1f MiB, grp=%d\n",
        when, n_u + n_k, g_weights.size(), min_n(), n_u, n_k, mib, n_bad, (double) g_scratch_peak / (1024.0 * 1024.0), act_grp());
    g_logged = g_weights.size();
}

// true if every group of a raw Q4_K weight is one (d, m) pair; checked once per weight, false while an unknown weight is met during graph capture
static bool check_uniform(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (const weight_entry * e = find_locked(ctx.device, src0, SRC_Q4K)) {
            return e->uniform;
        }
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    ggml_cuda_pool_alloc<int> bad_d(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(bad_d.get(), 0, sizeof(int), stream));
    const int rc = check_q4k(src0->data, (int) src0->ne[1], (int) src0->ne[0], bad_d.get(), stream);
    int bad_h = 1;
    CUDA_CHECK(cudaMemcpyAsync(&bad_h, bad_d.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const bool uniform = rc == 0 && bad_h == 0;
    std::lock_guard<std::mutex> lk(g_mu);
    add_locked(ctx.device, src0, SRC_Q4K, uniform);
    if (!uniform) {
        GGML_LOG_INFO("w4a8-imma-prefill: declined %s: Q4_K scales differ inside a 256 block\n", src0->name);
    }
    return uniform;
}

static bool run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int kind) {
    if (!src0 || !src1 || !dst || src1->ne[1] < min_n() || (max_n() > 0 && src1->ne[1] > max_n()) || !device_ok(ctx.device)) {
        return false;
    }
    if (!shape_ok(src0, src1, dst)) {
        // only a property of the weight itself is recorded, not the shape of one product
        if (src0->ne[0] % GK != 0 || src0->ne[1] % 16 != 0) {
            std::lock_guard<std::mutex> lk(g_mu);
            if (find_locked(ctx.device, src0, kind) == nullptr) {
                add_locked(ctx.device, src0, kind, false);
                GGML_LOG_INFO("w4a8-imma-prefill: declined %s: %lld x %lld is not a multiple of 256 x 16\n",
                    src0->name, (long long) src0->ne[0], (long long) src0->ne[1]);
            }
        }
        return false;
    }
    if (kind == SRC_Q4K && !check_uniform(ctx, src0)) {
        return false;
    }

    const int K    = (int) src0->ne[0];
    const int M    = (int) src0->ne[1];
    const int N    = (int) src1->ne[1];
    const int x_ld = (int) (src1->nb[1] / sizeof(float));
    const int y_ld = (int) (dst->nb[1] / sizeof(float));
    const int nsm  = ggml_cuda_info().devices[ctx.device].nsm;
    const int grp  = act_grp();
    cudaStream_t stream = ctx.stream();

    const size_t act_b = act_bytes(K, N, grp);
    const size_t ws_b  = gemm_ws_bytes(M, K, N, nsm);
    ggml_cuda_pool_alloc<char> act(ctx.pool(), act_b);
    ggml_cuda_pool_alloc<char> ws(ctx.pool(), ws_b);
    if (quant_act((const float *) src1->data, x_ld, K, N, kind, grp, act.get(), stream) != 0 ||
            gemm(src0->data, kind, act.get(), grp, (float *) dst->data, M, K, N, y_ld, nsm, ws.get(), stream) != 0) {
        GGML_ABORT("w4a8-imma-prefill: launch failed (%s)", cudaGetErrorString(cudaGetLastError()));
    }

    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("w4a8-imma-prefill: ENGAGED on %s %s in place (M=%d K=%d N=%d, activation grp=%d%s, verify tiles for N<=%d, min_n=%d max_n=%d; GGML_CUDA_W4A8_PREFILL=0 off)\n",
            kind == SRC_Q4U ? "compact Q4U" : "uniform Q4_K", src0->name, M, K, N, grp, grp == 0 ? " = per token" : "", VERIFY_MAX_N, min_n(), max_n());
    }

    std::lock_guard<std::mutex> lk(g_mu);
    weight_entry * e = find_locked(ctx.device, src0, kind);
    if (e == nullptr) {
        e = &add_locked(ctx.device, src0, kind, true);
    }
    g_scratch_peak = std::max(g_scratch_peak, act_b + ws_b);
    // a weight seen again after new ones were added: a full pass over the model is done
    if (++e->uses > 1 && g_logged != g_weights.size()) {
        log_summary_locked("first repeat");
    }
    return true;
}

} // namespace ampw4a8

bool ggml_cuda_w4a8_prefill_try_q4u(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ampw4a8::enabled()) {
        return false;
    }
    return ampw4a8::run(ctx, src0, src1, dst, ampw4a8::SRC_Q4U);
}

bool ggml_cuda_w4a8_prefill_try_q4k(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ampw4a8::enabled()) {
        return false;
    }
    if (!src0 || !src0->buffer ||
            ggml_backend_buffer_get_type(src0->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (strcmp(src0->name, "token_embd.weight") == 0) {
        return false;
    }
    return ampw4a8::run(ctx, src0, src1, dst, ampw4a8::SRC_Q4K);
}

void ggml_cuda_w4a8_prefill_on_buffer_free(ggml_backend_buffer_t buffer) {
    if (!buffer || !ampw4a8::enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lk(ampw4a8::g_mu);
    bool logged = false;
    for (auto it = ampw4a8::g_weights.begin(); it != ampw4a8::g_weights.end(); ) {
        if (it->second.buffer == buffer) {
            if (!logged) {
                ampw4a8::log_summary_locked("buffer free");
                logged = true;
            }
            it = ampw4a8::g_weights.erase(it);
        } else {
            ++it;
        }
    }
}

#endif // GGML_CUDA_W4A8_STANDALONE

#else // GGML_USE_HIP || GGML_USE_MUSA

namespace ampw4a8 {
int    check_q4k(const void *, int, int, int *, cudaStream_t) { return -1; }
size_t act_bytes(int, int, int) { return 0; }
void   act_views(void *, int, int, int, uint8_t ** xq, float ** sx, float ** xs, int * ldt) { *xq = nullptr; *sx = nullptr; *xs = nullptr; *ldt = 0; }
int    quant_act(const float *, int, int, int, int, int, void *, cudaStream_t) { return -1; }
size_t gemm_ws_bytes(int, int, int, int) { return 0; }
int    gemm(const void *, int, const void *, int, float *, int, int, int, int, int, void *, cudaStream_t) { return -1; }
int    smem_bytes_max() { return 0; }
} // namespace ampw4a8

#ifndef GGML_CUDA_W4A8_STANDALONE
bool ggml_cuda_w4a8_prefill_try_q4u(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_w4a8_prefill_try_q4k(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
void ggml_cuda_w4a8_prefill_on_buffer_free(ggml_backend_buffer_t) {}
#endif

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
