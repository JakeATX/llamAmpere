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

// Layouts
//
// Weights, per tile of 16 rows and group of 256 columns: 4 chunks of 64 columns, 512 B each = one uint4 per lane.
//   lane = 4 g + t (g = 0..7, t = 0..3); word j (0..3) of the lane holds columns 16 j + 4 t + e of the chunk in byte e.
//   low nibble  = q of row g            (0..15, read as int8 with & 0x0F0F0F0F)
//   high nibble = q ^ 8 of row g + 8    (& 0xF0F0F0F0 reads it as the int8 16 (q - 8))
//   Words 0, 1 are the A fragment (rows g and g + 8, k = 4 t .. and 16 + 4 t ..) of the first m16n8k32 step, words 2, 3
//   of the second one.
// Factors, per tile and group: float4 per g = {d / grid, -m / grid} of row g, {d / (16 grid), -m / grid} of row g + 8,
//   with d = d * s0 and m = dmin * m0 of the Q4_K group and grid the row's power of two (so both are exact).
//   Row g:     sum_k (d q_k - m) x_k = grid * (acc * s + xsum * m')
//   Row g + 8: acc = 16 sum q x - 128 xsum, so acc + 128 xsum = 16 sum q x exactly (integers below 2^24) and the
//              same form applies with s = d / (16 grid). No large terms cancel after a rounding.
// Activations: per token and chunk of 64 columns, byte 16 t + 4 j + e = column 16 j + 4 t + e, so lane (g, t) reads the
//   B fragments of token g for both k32 steps as one uint4. xs = exact int8 sums per (group, token), sx = amax / 127.
//
// Group term: the IMMA sum of a group starts at MAGIC_BITS (1.5 * 2^23) and stays below 2^22 in magnitude, so its bits
// are the float MAGIC + acc. The term acc * s + xsum * m' is rounded to an integer once (by adding MAGIC) and its bits
// are added to a uint32 that started at -groups * MAGIC_BITS. grid keeps 127 * sum_k |d q_k - m| of every group of the
// row below 2^22 grid units, so no activation can push a term out of range.

namespace ampw4a8 {

static constexpr int      GK         = 256;
static constexpr uint32_t MAGIC_BITS = 0x4B400000u;
static constexpr float    MAGIC_F    = 12582912.0f;
static constexpr int      SMEM_LIMIT = 101376;
static constexpr int      MAX_GROUPS = 512;   // G * 2^22 must stay below 2^31

static constexpr int Q4K_BLOCK = 144;
static constexpr int Q4K_SC    = 4;
static constexpr int Q4K_QS    = 16;
static constexpr int Q4U_TILE  = 2128;
static constexpr int Q4U_DM    = 2048;
static constexpr int Q4U_M0    = 2112;

static_assert(MAGIC_BITS == (((uint32_t) (127 + 23) << 23) | (1u << 22)), "MAGIC_BITS is the float 1.5 * 2^23");
static_assert(MAGIC_F == 1.5f * 8388608.0f, "MAGIC_F is the float 1.5 * 2^23");
static_assert(256 * 128 * 127 < (1 << 22), "a group's IMMA sum must fit the magic float");
static_assert(256 * 15 * 127 < (1 << 22), "a group's IMMA sum must fit the magic float");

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
// repack

// q (0..15) of (row, column k) of either source
static __device__ __forceinline__ int src_q(const uint8_t * __restrict__ src, int kind, int G, int row, int k) {
    const int gr = k >> 8;
    const int kk = k & 255;
    if (kind == SRC_Q4K) {
        const uint8_t b = src[((size_t) row * G + gr) * Q4K_BLOCK + Q4K_QS + (kk >> 6) * 32 + (kk & 31)];
        return (kk & 32) ? (b >> 4) : (b & 15);
    }
    // Q4U chunk: lane 4 g + t holds 8 columns 8 t .. (words x / y: rows g / g + 8) and 32 + 8 t .. (words z / w),
    // column i of 8 in nibble i, stored as q ^ 8
    const int rr   = row & 15;
    const int c64  = kk & 63;
    const int word = ((c64 >> 5) << 1) | (rr >> 3);
    const int i    = c64 & 7;
    const uint8_t * tile = src + ((size_t) (row >> 4) * G + gr) * Q4U_TILE;
    const uint8_t b = tile[(kk >> 6) * 512 + ((rr & 7) * 4 + ((c64 >> 3) & 3)) * 16 + word * 4 + (i >> 1)];
    return ((b >> ((i & 1) * 4)) & 15) ^ 8;
}

// value of (row, group) = d * q - m; ok = 0 if the 8 sub-block scales or mins of a Q4_K group differ
static __device__ __forceinline__ void src_dm(const uint8_t * __restrict__ src, int kind, int G, int row, int gr,
        float & d, float & m, int & ok) {
    if (kind == SRC_Q4K) {
        const uint8_t * b  = src + ((size_t) row * G + gr) * Q4K_BLOCK;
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
        d  = __fmul_rn(__low2float(dm), (float) s0);
        m  = __fmul_rn(__high2float(dm), (float) m0);
        ok = same;
    } else {
        const uint8_t * tile = src + ((size_t) (row >> 4) * G + gr) * Q4U_TILE;
        const half2 dm = *reinterpret_cast<const half2 *>(tile + Q4U_DM + (row & 15) * 4);
        d  = __low2float(dm);
        m  = __fmul_rn(__high2float(dm), (float) tile[Q4U_M0 + (row & 15)]);
        ok = 1;
    }
}

// one block per tile of 16 rows
static __global__ void __launch_bounds__(256) k_repack(
        const uint8_t * __restrict__ src, int kind, int K,
        uint4 * __restrict__ tiles, float4 * __restrict__ factors, float * __restrict__ grid,
        int * __restrict__ bad, int grid_shift) {
    __shared__ float s_top[16];
    __shared__ float s_inv[16];

    const int tile = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int G    = K / GK;
    const int row0 = tile * 16;

    if (tid < 16) {
        s_top[tid] = 0.0f;
    }
    __syncthreads();

    // worst-case magnitude of a group term: 127 * sum_k |d q_k - m|
    int my_bad = 0;
    for (int p = warp; p < 16 * G; p += 8) {
        const int r  = p & 15;
        const int gr = p >> 4;
        float d, m;
        int ok;
        src_dm(src, kind, G, row0 + r, gr, d, m, ok);
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = src_q(src, kind, G, row0 + r, gr * GK + j * 32 + lane);
            a += fabsf(__fmaf_rn(d, (float) q, -m));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
        }
        if (lane == 0) {
            const float v = __fmul_rn(a, 127.0f);
            if (!ok || !(v <= 1.0e37f) || !isfinite(d) || !isfinite(m)) {
                my_bad = 1;
            } else {
                atomicMax(reinterpret_cast<int *>(&s_top[r]), __float_as_int(v));
            }
        }
    }
    if (my_bad) {
        atomicOr(bad, 1);
    }
    __syncthreads();

    if (tid < 16) {
        const float top = s_top[tid];
        float g   = 1.0f;
        float inv = 0.0f;
        if (top > 0.0f) {
            int e;
            const float f  = frexpf(__fmul_rn(top, 1.001f), &e); // top * 1.001 = f * 2^e, f in [0.5, 1)
            const int   ce = (f == 0.5f) ? e - 1 : e;            // ceil(log2(top * 1.001))
            g   = ldexpf(1.0f, ce - grid_shift);
            inv = ldexpf(1.0f, grid_shift - ce);
        }
        grid[row0 + tid] = g;
        s_inv[tid] = inv; // 0 for an all-zero row: its factors are 0
    }
    __syncthreads();

    uint4 * tw = tiles + (size_t) tile * G * 128;
    for (int u = tid; u < G * 128; u += 256) {
        const int gr = u >> 7;
        const int c  = (u >> 5) & 3;
        const int ln = u & 31;
        const int g  = ln >> 2;
        const int t  = ln & 3;
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t v = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int k  = gr * GK + c * 64 + 16 * j + 4 * t + e;
                const int lo = src_q(src, kind, G, row0 + g, k);
                const int hi = src_q(src, kind, G, row0 + g + 8, k) ^ 8;
                v |= (uint32_t) (lo | (hi << 4)) << (8 * e);
            }
            w[j] = v;
        }
        tw[u] = make_uint4(w[0], w[1], w[2], w[3]);
    }

    for (int i = tid; i < G * 8; i += 256) {
        const int gr = i >> 3;
        const int g  = i & 7;
        float dl, ml, dh, mh;
        int ok;
        src_dm(src, kind, G, row0 + g,     gr, dl, ml, ok);
        src_dm(src, kind, G, row0 + g + 8, gr, dh, mh, ok);
        const float il = s_inv[g];
        const float ih = s_inv[g + 8];
        factors[((size_t) tile * G + gr) * 8 + g] = make_float4(
            __fmul_rn(dl, il),
            __fmul_rn(-ml, il),
            __fmul_rn(__fmul_rn(dh, ih), 0.0625f),
            __fmul_rn(-mh, ih));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// activations: one block per token (tokens T .. ldt only clear their sums)

template <bool VEC>
static __global__ void __launch_bounds__(256) k_quant_act(
        const float * __restrict__ x, int x_ld, int K, int T, int ldt,
        uint4 * __restrict__ xq, float * __restrict__ xs, float * __restrict__ sx) {
    __shared__ float s_max[8];

    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G    = K / GK;

    if (tok >= T) {
        for (int gr = tid; gr < G; gr += 256) {
            xs[(size_t) gr * ldt + tok] = 0.0f;
        }
        if (tid == 0) {
            sx[tok] = 0.0f;
        }
        return;
    }

    const float * xr = x + (size_t) tok * x_ld;
    auto ld4 = [&](int col) -> float4 {
        if constexpr (VEC) {
            return *reinterpret_cast<const float4 *>(xr + col);
        } else {
            return make_float4(xr[col], xr[col + 1], xr[col + 2], xr[col + 3]);
        }
    };

    float am = 0.0f;
    for (int i = tid; i < K / 4; i += 256) {
        const float4 v = ld4(4 * i);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    if (lane == 0) {
        s_max[warp] = am;
    }
    __syncthreads();
    am = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
               fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));

    const float scale = am > 0.0f ? __fdiv_rn(am, 127.0f) : 0.0f;
    const float inv   = am > 0.0f ? __fdiv_rn(127.0f, am) : 0.0f;

    // slot s = 4 * chunk + t: 16 bytes, columns 64 chunk + 16 j + 4 t + e; 16 slots per group
    const int n_slots = K / 16;
    uint4 * xq_row = xq + (size_t) tok * n_slots;
    for (int s0 = warp * 32; s0 < n_slots; s0 += 256) {
        const int  s  = s0 + lane;
        const bool ok = s < n_slots;
        int sum = 0;
        if (ok) {
            const int col = (s >> 2) * 64 + (s & 3) * 4;
            uint32_t w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = ld4(col + 16 * j);
                const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(v.x, inv))));
                const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(v.y, inv))));
                const int q2 = max(-127, min(127, __float2int_rn(__fmul_rn(v.z, inv))));
                const int q3 = max(-127, min(127, __float2int_rn(__fmul_rn(v.w, inv))));
                sum += q0 + q1 + q2 + q3;
                w[j] = (uint32_t) (q0 & 255) | ((uint32_t) (q1 & 255) << 8) | ((uint32_t) (q2 & 255) << 16) | ((uint32_t) (q3 & 255) << 24);
            }
            xq_row[s] = make_uint4(w[0], w[1], w[2], w[3]);
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (ok && (lane & 15) == 0) {
            xs[(size_t) (s >> 4) * ldt + tok] = (float) sum;
        }
    }
    if (tid == 0) {
        sx[tok] = scale;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM

// Block = RW x TW warps; a warp owns MR tiles of 16 rows and NT groups of 8 tokens. One ring stage = 64 columns of the
// block's weights and tokens; the stage that ends a group also carries that group's factors and token sums.
template <int MR_, int NT_, int RW_, int TW_, int SMAX_>
struct tile_cfg {
    static constexpr int MR = MR_, NT = NT_, RW = RW_, TW = TW_;
    static constexpr int NWARP = RW * TW;
    static constexpr int NTH   = NWARP * 32;
    static constexpr int TILES = RW * MR;
    static constexpr int ROWS  = TILES * 16;
    static constexpr int TOK   = TW * NT * 8;

    static constexpr int W_B   = ROWS * 32;
    static constexpr int X_B   = TOK * 64;
    static constexpr int F_B   = TILES * 128;
    static constexpr int SUM_B = TOK * 4;
    static constexpr int ST_B  = W_B + X_B + F_B + SUM_B;

    static constexpr int TAIL_MAX = SMAX_ * 16 + 16;
    static constexpr int S_FIT    = (SMEM_LIMIT - TAIL_MAX) / ST_B;
    static constexpr int S        = S_FIT < SMAX_ ? S_FIT : SMAX_;
    static constexpr int BAR_OFF  = S * ST_B;
    static constexpr int TK_OFF   = BAR_OFF + 2 * S * 8;
    static constexpr int SMEM     = TK_OFF + 16;

    static constexpr int W_U4 = W_B / 16;
    static constexpr int X_U4 = X_B / 16;
    static constexpr int NW   = (W_U4 + NTH - 1) / NTH;
    static constexpr int NX   = (X_U4 + NTH - 1) / NTH;
    static constexpr int F_U4 = F_B / 16;
    static constexpr int SUM_U4 = SUM_B / 16;

    static constexpr int PART_U4 = NTH * MR * NT; // uint4 of one piece's partial sums

    static_assert(S >= 4, "at least four ring stages");
    static_assert(SMEM <= SMEM_LIMIT, "shared memory must fit the 99 KiB sm_86 limit");
    static_assert(F_U4 + SUM_U4 <= NTH, "one record copy per thread");
    static_assert(128 % TOK == 0, "token blocks must tile the padded sum stride");
    static_assert(ST_B % 16 == 0, "stage alignment");
};

using cfg_prefill = tile_cfg<4, 4, 2, 4, 7>;  // 128 rows x 128 tokens, 8 warps
using cfg_verify  = tile_cfg<2, 2, 4, 2, 12>; // 128 rows x 32 tokens, 8 warps

static constexpr int VERIFY_MAX_N = 64;
static constexpr int T_ALIGN      = 128;  // ldt of the token sums: every token block reads whole 16 B records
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

// d = a * b + MAGIC_BITS (first k32 step of a group)
static __device__ __forceinline__ void imma_first(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(MAGIC_BITS));
}

static __device__ __forceinline__ void imma(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// bits of MAGIC + round(acc * s + xsum * m); c = MAGIC_BITS + acc
static __device__ __forceinline__ uint32_t term_lo(uint32_t c, float xsum, float s, float m) {
    const float acc = __fsub_rn(__uint_as_float(c), MAGIC_F);
    const float v   = __fmaf_rn(xsum, m, __fmul_rn(acc, s));
    return __float_as_uint(__fadd_rn(v, MAGIC_F));
}

// the same for a high row, whose acc is 16 sum q x - 128 xsum
static __device__ __forceinline__ uint32_t term_hi(uint32_t c, float xsum, float s, float m) {
    const float acc = __fmaf_rn(xsum, 128.0f, __fsub_rn(__uint_as_float(c), MAGIC_F));
    const float v   = __fmaf_rn(xsum, m, __fmul_rn(acc, s));
    return __float_as_uint(__fadd_rn(v, MAGIC_F));
}

#endif // !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

template <typename C>
static __global__ void __launch_bounds__(C::NTH, 1) k_w4a8_gemm(
        const uint4   * __restrict__ tiles,
        const float4  * __restrict__ factors,
        const float   * __restrict__ grid,
        const uint8_t * __restrict__ xq,
        const float   * __restrict__ xs,
        const float   * __restrict__ sx,
        float         * __restrict__ y,
        int M, int K, int T, int ldt, int y_ld,
        const plan pl,
        unsigned int  * __restrict__ ctr,
        uint4         * __restrict__ ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MR = C::MR, NT = C::NT, TW = C::TW, S = C::S, NTH = C::NTH;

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
    const int w_off   = ((rw * MR) * 32 + lane) * 16;                               // + r * 512
    const int x_off   = C::W_B + (((tw * NT) * 8 + g) * 4 + t) * 16;               // + n * 512
    const int f_off   = C::W_B + C::X_B + ((rw * MR) * 8 + g) * 16;                // + r * 128
    const int sum_off = C::W_B + C::X_B + C::F_B + ((tw * NT) * 8 + 2 * t) * 4;    // + n * 32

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
        const uint4 * wsrc[C::NW];
        bool wok[C::NW];
#pragma unroll
        for (int i = 0; i < C::NW; ++i) {
            const int p  = tid + i * NTH;
            const int tl = p >> 5;
            wok[i]  = tl < ntile;
            wsrc[i] = tiles + ((size_t) (tile0 + (wok[i] ? tl : 0)) * G + gb) * 128 + (p & 31);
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
                wsrc[i] += 32;
            }
#pragma unroll
            for (int i = 0; i < C::NX; ++i) {
                const int p = tid + i * NTH;
                if (C::NX * NTH == C::X_U4 || p < C::X_U4) {
                    cp16(dst + C::W_B + p * 16, xsrc[i], xok[i]);
                }
                xsrc[i] += 64;
            }
            if ((k & 3) == 3) {
                const int gr = gb + (k >> 2);
                if (tid < C::F_U4) {
                    const int  tl = tid >> 3;
                    const bool ok = tl < ntile;
                    cp16(dst + C::W_B + C::X_B + tid * 16,
                         factors + ((size_t) (tile0 + (ok ? tl : 0)) * G + gr) * 8 + (tid & 7), ok);
                } else if (tid < C::F_U4 + C::SUM_U4) {
                    const int q = tid - C::F_U4;
                    cp16(dst + C::W_B + C::X_B + C::F_B + q * 16, xs + (size_t) gr * ldt + tok0 + 4 * q, true);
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

        uint32_t f[MR][NT][4];
        uint32_t c[MR][NT][4];
        const uint32_t f_start = 0u - (uint32_t) (ge - gb) * MAGIC_BITS;
#pragma unroll
        for (int r = 0; r < MR; ++r) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    f[r][n][e] = f_start;
                    c[r][n][e] = 0u;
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

                uint4 xv[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    xv[n] = *reinterpret_cast<const uint4 *>(st + x_off + n * 512);
                }
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    const uint4 wv = *reinterpret_cast<const uint4 *>(st + w_off + r * 512);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (h == 0) {
                            imma_first(c[r][n], wv.x & 0x0F0F0F0Fu, wv.x & 0xF0F0F0F0u, wv.y & 0x0F0F0F0Fu, wv.y & 0xF0F0F0F0u, xv[n].x, xv[n].y);
                        } else {
                            imma(c[r][n], wv.x & 0x0F0F0F0Fu, wv.x & 0xF0F0F0F0u, wv.y & 0x0F0F0F0Fu, wv.y & 0xF0F0F0F0u, xv[n].x, xv[n].y);
                        }
                        imma(c[r][n], wv.z & 0x0F0F0F0Fu, wv.z & 0xF0F0F0F0u, wv.w & 0x0F0F0F0Fu, wv.w & 0xF0F0F0F0u, xv[n].z, xv[n].w);
                    }
                }

                if (h == 3) {
                    float2 su[NT];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        su[n] = *reinterpret_cast<const float2 *>(st + sum_off + n * 32);
                    }
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const float4 fv = *reinterpret_cast<const float4 *>(st + f_off + r * 128);
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            f[r][n][0] += term_lo(c[r][n][0], su[n].x, fv.x, fv.y);
                            f[r][n][1] += term_lo(c[r][n][1], su[n].y, fv.x, fv.y);
                            f[r][n][2] += term_hi(c[r][n][2], su[n].x, fv.z, fv.w);
                            f[r][n][3] += term_hi(c[r][n][3], su[n].y, fv.z, fv.w);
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

        // a piece of a split unit leaves its sums; the last piece to arrive adds the others and writes
        bool emit = true;
        if (!whole) {
            const int j = unit - pl.full;
            uint4 * wp = ws + (size_t) (j * pl.parts + piece) * C::PART_U4 + tid;
#pragma unroll
            for (int r = 0; r < MR; ++r) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    __stcg(wp + (r * NT + n) * NTH, make_uint4(f[r][n][0], f[r][n][1], f[r][n][2], f[r][n][3]));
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
                    if (q == piece) {
                        continue;
                    }
                    const uint4 * rp = ws + (size_t) (j * pl.parts + q) * C::PART_U4 + tid;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            const uint4 v = __ldcg(rp + (r * NT + n) * NTH);
                            f[r][n][0] += v.x;
                            f[r][n][1] += v.y;
                            f[r][n][2] += v.z;
                            f[r][n][3] += v.w;
                        }
                    }
                }
            }
        }

        if (emit) {
            float g_lo[MR], g_hi[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                const int tl = min(rw * MR + r, ntile - 1);
                g_lo[r] = __ldg(grid + (tile0 + tl) * 16 + g);
                g_hi[r] = __ldg(grid + (tile0 + tl) * 16 + g + 8);
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tk = (tw * NT + n) * 8 + 2 * t + e;
                    if (tk >= ntok) {
                        continue;
                    }
                    const float z = __ldg(sx + tok0 + tk);
                    float * yr = y + (size_t) (tok0 + tk) * y_ld + (size_t) tile0 * 16 + g;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const int tl = rw * MR + r;
                        if (tl < ntile) {
                            yr[tl * 16]     = __fmul_rn(__int2float_rn((int) f[r][n][e]),     __fmul_rn(g_lo[r], z));
                            yr[tl * 16 + 8] = __fmul_rn(__int2float_rn((int) f[r][n][2 + e]), __fmul_rn(g_hi[r], z));
                        }
                    }
                }
            }
        }
    }
#else
    unused(tiles, factors, grid, xq, xs, sx, y, M, K, T, ldt, y_ld, pl, ctr, ws);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// host side

static int act_ldt(int T) {
    return (T + T_ALIGN - 1) / T_ALIGN * T_ALIGN;
}

size_t weight_bytes(int M, int K) {
    const size_t G = (size_t) K / GK;
    return pad256((size_t) M * K / 2) + pad256((size_t) M * G * 8) + pad256((size_t) M * sizeof(float));
}

void weight_views(void * base, int M, int K, void ** tiles, void ** factors, float ** grid) {
    const size_t G = (size_t) K / GK;
    char * p = (char *) base;
    *tiles   = p;
    *factors = p + pad256((size_t) M * K / 2);
    *grid    = (float *) (p + pad256((size_t) M * K / 2) + pad256((size_t) M * G * 8));
}

int repack(const void * src, int kind, int M, int K, void * wbase, int * bad_dev, int grid_shift, cudaStream_t stream) {
    if (M <= 0 || K <= 0 || M % 16 != 0 || K % GK != 0 || K / GK > MAX_GROUPS || (kind != SRC_Q4K && kind != SRC_Q4U)) {
        return 1;
    }
    void * tiles; void * factors; float * grid;
    weight_views(wbase, M, K, &tiles, &factors, &grid);
    k_repack<<<M / 16, 256, 0, stream>>>((const uint8_t *) src, kind, K, (uint4 *) tiles, (float4 *) factors, grid,
                                         bad_dev, grid_shift == 21 ? 21 : 22);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

size_t act_bytes(int K, int T) {
    const size_t ldt = (size_t) act_ldt(T);
    return pad256((size_t) T * K) + pad256((size_t) (K / GK) * ldt * sizeof(float)) + pad256(ldt * sizeof(float));
}

void act_views(void * base, int K, int T, uint8_t ** xq, float ** xs, float ** sx, int * ldt) {
    const size_t l = (size_t) act_ldt(T);
    char * p = (char *) base;
    *xq  = (uint8_t *) p;
    *xs  = (float *) (p + pad256((size_t) T * K));
    *sx  = (float *) (p + pad256((size_t) T * K) + pad256((size_t) (K / GK) * l * sizeof(float)));
    *ldt = (int) l;
}

int quant_act(const float * x, int x_ld, int K, int T, void * act, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || K % GK != 0 || x_ld < K) {
        return 1;
    }
    uint8_t * xq; float * xs; float * sx; int ldt;
    act_views(act, K, T, &xq, &xs, &sx, &ldt);
    const bool vec = (x_ld % 4) == 0 && ((uintptr_t) x % 16) == 0;
    if (vec) {
        k_quant_act<true><<<ldt, 256, 0, stream>>>(x, x_ld, K, T, ldt, (uint4 *) xq, xs, sx);
    } else {
        k_quant_act<false><<<ldt, 256, 0, stream>>>(x, x_ld, K, T, ldt, (uint4 *) xq, xs, sx);
    }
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
    return T <= VERIFY_MAX_N ? ws_bytes_cfg<cfg_verify>(M, K, T, nsm) : ws_bytes_cfg<cfg_prefill>(M, K, T, nsm);
}

int smem_bytes_max() {
    return std::max(cfg_prefill::SMEM, cfg_verify::SMEM);
}

template <typename C>
static int launch_gemm(const void * wbase, const void * act, float * y, int M, int K, int T, int y_ld, int nsm,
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
    uint4 * partial = (uint4 *) ((char *) ws + pad256((size_t) (1 + n_split_units) * sizeof(unsigned int)));
    if (cudaMemsetAsync(ctr, 0, (size_t) (1 + n_split_units) * sizeof(unsigned int), stream) != cudaSuccess) {
        return 2;
    }

    void * tiles; void * factors; float * grid;
    weight_views(const_cast<void *>(wbase), M, K, &tiles, &factors, &grid);
    uint8_t * xq; float * xs; float * sx; int ldt;
    act_views(const_cast<void *>(act), K, T, &xq, &xs, &sx, &ldt);

    const int blocks = std::max(1, std::min(nsm, p.total));
    k_w4a8_gemm<C><<<blocks, C::NTH, C::SMEM, stream>>>(
        (const uint4 *) tiles, (const float4 *) factors, grid, xq, xs, sx, y, M, K, T, ldt, y_ld, p, ctr, partial);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int gemm(const void * wbase, const void * act, float * y, int M, int K, int T, int y_ld, int nsm,
         void * ws, cudaStream_t stream) {
    if (M <= 0 || M % 16 != 0 || K % GK != 0 || K / GK < 1 || K / GK > MAX_GROUPS || T <= 0 || y_ld < M) {
        return 1;
    }
    nsm = std::max(1, nsm);
    if (T <= VERIFY_MAX_N) {
        return launch_gemm<cfg_verify>(wbase, act, y, M, K, T, y_ld, nsm, ws, stream);
    }
    return launch_gemm<cfg_prefill>(wbase, act, y, M, K, T, y_ld, nsm, ws, stream);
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
    static const int v = std::max(1, env_int("GGML_CUDA_W4A8_PREFILL_MIN_N", 17));
    return v;
}

static int max_n() {
    static const int v = std::max(0, env_int("GGML_CUDA_W4A8_PREFILL_MAX_N", 0));
    return v;
}

static size_t cache_cap_bytes() {
    static const size_t v = (size_t) std::max(0, env_int("GGML_CUDA_W4A8_PREFILL_CACHE_MB", 12288)) << 20;
    return v;
}

static int grid_shift() {
    static const int v = env_int("GGML_CUDA_W4A8_PREFILL_GRID_SAFE", 0) != 0 ? 21 : 22;
    return v;
}

static bool ephemeral() {
    static const bool on = env_int("GGML_CUDA_W4A8_PREFILL_EPHEMERAL", 0) != 0;
    return on;
}

// free VRAM a repack must leave for the pool and compute buffers
static constexpr size_t VRAM_RESERVE = (size_t) 1024 << 20;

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
    if (N < min_n() || (max_n() > 0 && N > max_n()) || N > INT32_MAX / 2) {
        return false;
    }
    if (K < GK || K % GK != 0 || K / GK > MAX_GROUPS || M < 16 || M % 16 != 0 || M > INT32_MAX / 2 ||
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

struct cache_entry {
    ggml_backend_buffer_t buffer = nullptr;
    int64_t ne0   = 0;
    int64_t ne1   = 0;
    int     dev   = -1;
    bool    ok    = false;
    void *  mem   = nullptr;
    size_t  bytes = 0;
};

static std::mutex                                    g_mu;
static std::unordered_map<const void *, cache_entry> g_cache;
static size_t                                        g_cache_bytes = 0;

static void drop_locked(cache_entry & e) {
    if (e.mem) {
        int cur = -1;
        CUDA_CHECK(cudaGetDevice(&cur));
        ggml_cuda_set_device(e.dev);
        CUDA_CHECK(cudaFree(e.mem));
        ggml_cuda_set_device(cur);
        g_cache_bytes -= e.bytes;
        e.mem   = nullptr;
        e.bytes = 0;
    }
}

// Repacked weights of src0, built on first use; nullptr if they cannot be cached (sets *try_ephemeral if cache was full)
static const void * get_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, int kind, bool * try_ephemeral) {
    *try_ephemeral = false;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_cache.find(src0->data);
    if (it != g_cache.end()) {
        cache_entry & e = it->second;
        if (e.buffer == src0->buffer && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1] && e.dev == ctx.device) {
            if (!e.ok && e.bytes == 0 && e.mem == nullptr && ephemeral()) {
                // Only skip if we know it was a format rejection, not a cache-full miss;
                // cache-full entries aren't stored when ephemeral() is true.
                return nullptr;
            }
            return e.ok ? e.mem : nullptr;
        }
        drop_locked(e);
        g_cache.erase(it);
    }

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr; // not cached: build outside capture
    }

    const int M = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    cache_entry e;
    e.buffer = src0->buffer;
    e.ne0    = src0->ne[0];
    e.ne1    = src0->ne[1];
    e.dev    = ctx.device;

    const size_t need = weight_bytes(M, K);
    size_t free_b = 0, total_b = 0;
    bool room = g_cache_bytes + need <= cache_cap_bytes();
    if (room) {
        room = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need + VRAM_RESERVE;
    }
    if (room && cudaMalloc(&e.mem, need) != cudaSuccess) {
        (void) cudaGetLastError();
        e.mem = nullptr;
        room  = false;
    }
    if (!room) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("w4a8-imma-prefill: weight cache full (%.1f MiB used, cap %zu MiB); %s\n",
                double(g_cache_bytes) / (1024.0 * 1024.0), cache_cap_bytes() >> 20,
                ephemeral() ? "using ephemeral pool repack for remaining weights" : "further weights use the existing path");
        }
        if (ephemeral()) {
            *try_ephemeral = true;
            return nullptr;
        }
        g_cache[src0->data] = e;
        return nullptr;
    }
    e.bytes = need;
    g_cache_bytes += need;

    ggml_cuda_pool_alloc<int> bad_d(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(bad_d.get(), 0, sizeof(int), stream));
    const int rc = repack(src0->data, kind, M, K, e.mem, bad_d.get(), grid_shift(), stream);
    int bad_h = 1;
    CUDA_CHECK(cudaMemcpyAsync(&bad_h, bad_d.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    e.ok = rc == 0 && bad_h == 0;
    if (!e.ok) {
        drop_locked(e);
    }
    g_cache[src0->data] = e;
    return e.ok ? e.mem : nullptr;
}

static void record_reject(int device, const ggml_tensor * src0) {
    std::lock_guard<std::mutex> lk(g_mu);
    cache_entry e;
    e.buffer = src0->buffer;
    e.ne0    = src0->ne[0];
    e.ne1    = src0->ne[1];
    e.dev    = device;
    e.ok     = false;
    g_cache[src0->data] = e;
}

static bool run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int kind) {
    if (!device_ok(ctx.device) || !shape_ok(src0, src1, dst)) {
        return false;
    }
    bool try_eph = false;
    const void * wbase = get_weights(ctx, src0, kind, &try_eph);
    const int K    = (int) src0->ne[0];
    const int M    = (int) src0->ne[1];
    const int N    = (int) src1->ne[1];
    const int x_ld = (int) (src1->nb[1] / sizeof(float));
    const int y_ld = (int) (dst->nb[1] / sizeof(float));
    const int nsm  = ggml_cuda_info().devices[ctx.device].nsm;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<char> w_tmp(ctx.pool());
    if (!wbase) {
        if (!try_eph) {
            return false;
        }
        w_tmp.alloc(weight_bytes(M, K));
        ggml_cuda_pool_alloc<int> bad_d(ctx.pool(), 1);
        CUDA_CHECK(cudaMemsetAsync(bad_d.get(), 0, sizeof(int), stream));
        const int rc = repack(src0->data, kind, M, K, w_tmp.get(), bad_d.get(), grid_shift(), stream);
        int bad_h = 1;
        CUDA_CHECK(cudaMemcpyAsync(&bad_h, bad_d.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rc != 0 || bad_h != 0) {
            record_reject(ctx.device, src0);
            return false;
        }
        wbase = w_tmp.get();
    }

    ggml_cuda_pool_alloc<char> act(ctx.pool(), act_bytes(K, N));
    ggml_cuda_pool_alloc<char> ws(ctx.pool(), gemm_ws_bytes(M, K, N, nsm));
    if (quant_act((const float *) src1->data, x_ld, K, N, act.get(), stream) != 0 ||
            gemm(wbase, act.get(), (float *) dst->data, M, K, N, y_ld, nsm, ws.get(), stream) != 0) {
        GGML_ABORT("w4a8-imma-prefill: launch failed (%s)", cudaGetErrorString(cudaGetLastError()));
    }

    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("w4a8-imma-prefill: ENGAGED on %s %s (M=%d K=%d N=%d; prefill 128x128 %d-stage, verify 128x32 %d-stage for N<=%d; "
                      "min_n=%d max_n=%d cache cap %zu MiB, ephemeral=%d, grid shift %d; GGML_CUDA_W4A8_PREFILL=0 off)\n",
            kind == SRC_Q4U ? "compact Q4U" : "uniform Q4_K", src0->name, M, K, N,
            cfg_prefill::S, cfg_verify::S, VERIFY_MAX_N, min_n(), max_n(), cache_cap_bytes() >> 20, ephemeral() ? 1 : 0, grid_shift());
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
    for (auto it = ampw4a8::g_cache.begin(); it != ampw4a8::g_cache.end(); ) {
        if (it->second.buffer == buffer) {
            ampw4a8::drop_locked(it->second);
            it = ampw4a8::g_cache.erase(it);
        } else {
            ++it;
        }
    }
}

#endif // GGML_CUDA_W4A8_STANDALONE

#else // GGML_USE_HIP || GGML_USE_MUSA

namespace ampw4a8 {
size_t weight_bytes(int, int) { return 0; }
void   weight_views(void *, int, int, void ** tiles, void ** factors, float ** grid) { *tiles = nullptr; *factors = nullptr; *grid = nullptr; }
int    repack(const void *, int, int, int, void *, int *, int, cudaStream_t) { return -1; }
size_t act_bytes(int, int) { return 0; }
void   act_views(void *, int, int, uint8_t ** xq, float ** xs, float ** sx, int * ldt) { *xq = nullptr; *xs = nullptr; *sx = nullptr; *ldt = 0; }
int    quant_act(const float *, int, int, int, void *, cudaStream_t) { return -1; }
size_t gemm_ws_bytes(int, int, int, int) { return 0; }
int    gemm(const void *, const void *, float *, int, int, int, int, int, void *, cudaStream_t) { return -1; }
int    smem_bytes_max() { return 0; }
} // namespace ampw4a8

#ifndef GGML_CUDA_W4A8_STANDALONE
bool ggml_cuda_w4a8_prefill_try_q4u(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_w4a8_prefill_try_q4k(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
void ggml_cuda_w4a8_prefill_on_buffer_free(ggml_backend_buffer_t) {}
#endif

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
