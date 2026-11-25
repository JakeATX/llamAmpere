// AMPFABLE kernel microbench (dev only, sm_86). Self-contained: no ggml link.
//   nvcc -std=c++17 -O3 -arch=sm_86 --ptxas-options=-v -o ampbench ampbench.cu
//   ampbench [M K N]...            (default shape list when no arguments)
// Kernels:
//   shipped   : verbatim copy of the fractional decode kernel on int/v0.8-cand (AIF25_U2 / AIF25_U2_512 / AIF175_U2)
//   trellis   : AMPF25 / AMPF175 (same level math; L-bit state, one circular stream per 128-column chunk,
//               per-chunk offset table so any K % 128 == 0 works)
//   ampf8     : 8-bit fragment-native weights + integer sub-scale per (row, 32 columns)
//   ampf6     : D4* coset code (6-bit magnitude + one half-step bit per 4 weights) + the same sub-scale
//   probe     : reads the ampf8 bytes and xors them (bandwidth ceiling for this access pattern)
// Every kernel is checked against a CPU reference built from the same bytes before it is timed.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static __device__ __forceinline__ void cp_async16(void * smem, const void * gmem, bool pred) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n> static __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(n)); }
static __device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#define AIF_MUL 0x87D8D12Du
struct k5win { int w0, w1, sh; };

template <uint32_t MULT>
static __device__ __forceinline__ uint32_t lv1_u(const uint32_t s) {
    return __dp4a(s * MULT, 0x40404040u, 128u - 32768u);
}
static __device__ __forceinline__ uint32_t pack4_b1(const uint32_t r0, const uint32_t r1, const uint32_t r2, const uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

// ================================================================================================ shipped (verbatim)
namespace shipped {

template <int B, int V>
static __device__ __forceinline__ k5win frac_row_win(const int R) {
    constexpr int BITS  = 128 * B / V;
    constexpr int WORDS = 4 * B / V;
    int s = (B * 8 / V) * (R + 1) - 32;
    if (s < 0) s += BITS;
    k5win w;
    w.w0 = s >> 5;
    w.sh = s & 31;
    w.w1 = (w.w0 + 1 == WORDS) ? 0 : (w.w0 + 1);
    return w;
}

template <int B, int V, uint32_t C>
static __device__ __forceinline__ void levels8_frac(const uint32_t f, uint32_t & lo, uint32_t & hi) {
    constexpr uint32_t C2 = (uint32_t) ((uint64_t) C * C);
    constexpr int sh0 = (B == 7 && V == 4) ? 11 : 15;
    constexpr int sh1 = (B == 7 && V == 4) ?  7 : 10;
    constexpr int sh2 = (B == 7 && V == 4) ?  4 :  5;
    const uint32_t s0 = (f >> sh0) & 0xFFFFu;
    const uint32_t s1 = (f >> sh1) & 0xFFFFu;
    const uint32_t s2 = (f >> sh2) & 0xFFFFu;
    const uint32_t s3 =  f         & 0xFFFFu;
    lo = pack4_b1(lv1_u<C>(s0), lv1_u<C2>(s0), lv1_u<C>(s1), lv1_u<C2>(s1));
    hi = pack4_b1(lv1_u<C>(s2), lv1_u<C2>(s2), lv1_u<C>(s3), lv1_u<C2>(s3));
}

template <int B, int V, uint32_t C, int XSH, bool ROW_SCALE, int SCALE_CHUNKS>
static __global__ void __launch_bounds__(128, 6) k_aif_decode_fast(
        const uint8_t * __restrict__ weights,
        const int8_t  * __restrict__ x,
        const float   * __restrict__ xs,
        float         * __restrict__ y,
        int M, int K, int N) {
    constexpr int PB    = 256 * B / V;
    constexpr int ST    = PB + 32;
    constexpr int CHP   = PB / 16;
    constexpr int TW    = 4 * B / V;
    constexpr int BLK_B = ROW_SCALE ? (32 + SCALE_CHUNKS * PB) : (32 + PB);

    __shared__ __align__(16) uint8_t ring_all[4 * 2 * ST];
    __shared__ __align__(16) float   partial[4][8][16];

    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int nu    = K / 128;
    const int64_t nbase = (int64_t) blockIdx.y * 8;
    const int64_t mbase = (int64_t) blockIdx.x * 16;

    const k5win wa = frac_row_win<B, V>(g);
    const k5win wb = frac_row_win<B, V>(g + 8);

    uint8_t * ring = ring_all + warp * (2 * ST);
    const uint32_t * tl0    = (const uint32_t *) ring + t * TW;
    const uint32_t * pa0_s0 = tl0 + wa.w0;
    const uint32_t * pa1_s0 = tl0 + wa.w1;
    const uint32_t * pb0_s0 = tl0 + wb.w0;
    const uint32_t * pb1_s0 = tl0 + wb.w1;

    const uint8_t * slab_base = ROW_SCALE
        ? (weights + (int64_t) blockIdx.x * (nu / SCALE_CHUNKS) * BLK_B)
        : (weights + (int64_t) blockIdx.x * nu * BLK_B);

    const uint8_t * blk_ptr = ROW_SCALE
        ? (slab_base + (int64_t) (SCALE_CHUNKS == 4 ? 0 : (warp / SCALE_CHUNKS)) * BLK_B)
        : (slab_base + (int64_t) warp * BLK_B);
    int cur_sub = ROW_SCALE ? (SCALE_CHUNKS == 4 ? warp : (warp % SCALE_CHUNKS)) : 0;

    auto load_cur = [&](int slot) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * pay = ROW_SCALE ? (blk_ptr + 32 + cur_sub * PB) : (blk_ptr + 32);
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, pay + r * 512 + lane * 16, true);
            }
        }
        if (lane < 2) {
            cp_async16(st + PB + lane * 16, blk_ptr + lane * 16, true);
        }
    };

    auto adv4 = [&]() {
        if constexpr (ROW_SCALE) {
            if constexpr (SCALE_CHUNKS == 4) {
                blk_ptr += BLK_B;
            } else {
                if (cur_sub >= 1) {
                    cur_sub -= 1;
                    blk_ptr += BLK_B;
                } else {
                    cur_sub = 4;
                }
            }
        } else {
            blk_ptr += 4 * BLK_B;
        }
    };

    const bool has_row = (nbase + g < N);
    const int8_t * xu = x + (has_row ? (nbase + g) : 0) * K + (int64_t) warp * 128 + t * 8;

    const int nmy = (nu - warp + 3) >> 2;
    const int xsn = nu >> XSH;
    const bool live_s0 = (nbase + 2 * t < N);
    const bool live_s1 = (nbase + 2 * t + 1 < N);
    const float * xs0 = live_s0 ? (xs + (nbase + 2 * t) * xsn + (warp >> XSH)) : nullptr;
    const float * xs1 = live_s1 ? (xs + (nbase + 2 * t + 1) * xsn + (warp >> XSH)) : nullptr;
    constexpr int XS_STEP = 4 >> XSH;

    if (nmy > 0) {
        load_cur(0);
    }
    cp_async_commit();

    float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto step = [&](int i, int slot) {
        cp_async_wait<0>();
        __syncwarp();
        if (i + 1 < nmy) {
            adv4();
            load_cur(slot ^ 1);
        }
        cp_async_commit();

        const int soff = slot * (ST / 4);
        const __half * sc = (const __half *) (ring + slot * ST + PB);

        int c[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int joff = soff + 4 * j * TW;
            uint32_t a[4];
            levels8_frac<B, V, C>(__funnelshift_l(pa1_s0[joff], pa0_s0[joff], wa.sh), a[0], a[2]);
            levels8_frac<B, V, C>(__funnelshift_l(pb1_s0[joff], pb0_s0[joff], wb.sh), a[1], a[3]);
            uint2 bv = make_uint2(0u, 0u);
            if (has_row) {
                bv = __ldg((const uint2 *) (xu + j * 32));
            }
            mma_s8(c, a, bv.x, bv.y);
        }

        const float d0 = __half2float(sc[g]);
        const float d1 = __half2float(sc[g + 8]);
        const float s0 = live_s0 ? __ldg(xs0) : 0.0f;
        const float s1 = live_s1 ? __ldg(xs1) : 0.0f;
        sum[0] += c[0] * d0 * s0;
        sum[1] += c[1] * d0 * s1;
        sum[2] += c[2] * d1 * s0;
        sum[3] += c[3] * d1 * s1;
        xu  += 4 * 128;
        xs0 += XS_STEP;
        xs1 += XS_STEP;
    };

#pragma unroll 1
    for (int i0 = 0; i0 < nmy; i0 += 2) {
        if (i0 < nmy)     step(i0,     0);
        if (i0 + 1 < nmy) step(i0 + 1, 1);
    }
    cp_async_wait<0>();

    partial[warp][2 * t][g]         = sum[0];
    partial[warp][2 * t + 1][g]     = sum[1];
    partial[warp][2 * t][g + 8]     = sum[2];
    partial[warp][2 * t + 1][g + 8] = sum[3];
    __syncthreads();
    const int n = threadIdx.x >> 4;
    const int r = threadIdx.x & 15;
    if (nbase + n < N) {
        y[(nbase + n) * M + mbase + r] =
            (partial[0][n][r] + partial[1][n][r]) + (partial[2][n][r] + partial[3][n][r]);
    }
}

} // namespace shipped

// ================================================================================================ AMPF trellis
namespace ampf {

// Row window in the chained stream: word index relative to the tile's first word. A negative start (-1) is the last
// word of the previous tile; tile 0 wraps to the last word of the chunk.
template <int B, int V>
static __device__ __forceinline__ k5win row_win(const int R) {
    const int s = (B * 8 / V) * (R + 1) - 32;
    k5win w;
    w.w0 = s >> 5;          // arithmetic shift: -1 for a negative start
    w.sh = s & 31;
    w.w1 = w.w0 + 1;        // used only when sh != 0, and then it is inside the same tile
    return w;
}

template <int B, int V, uint32_t C, int L>
static __device__ __forceinline__ void levels8(const uint32_t f, uint32_t & lo, uint32_t & hi) {
    constexpr uint32_t C2 = (uint32_t) ((uint64_t) C * C);
    constexpr uint32_t MASK = (1u << L) - 1u;
    constexpr int sh0 = (B == 7 && V == 4) ? 11 : 15;
    constexpr int sh1 = (B == 7 && V == 4) ?  7 : 10;
    constexpr int sh2 = (B == 7 && V == 4) ?  4 :  5;
    static_assert(sh0 + L <= 32, "state does not fit the 32-bit row window");
    const uint32_t s0 = (sh0 + L == 32) ? (f >> sh0) : ((f >> sh0) & MASK);
    const uint32_t s1 = (f >> sh1) & MASK;
    const uint32_t s2 = (f >> sh2) & MASK;
    const uint32_t s3 =  f         & MASK;
    lo = pack4_b1(lv1_u<C>(s0), lv1_u<C2>(s0), lv1_u<C>(s1), lv1_u<C2>(s1));
    hi = pack4_b1(lv1_u<C>(s2), lv1_u<C2>(s2), lv1_u<C>(s3), lv1_u<C2>(s3));
}

// ctab[u] = (payload offset, row-scale offset) of chunk u inside one 16-row slab.
template <int B, int V, uint32_t C, int XSH, int L>
static __global__ void __launch_bounds__(128, 6) k_trellis(
        const uint8_t * __restrict__ weights,
        const uint2   * __restrict__ ctab,
        const int64_t slab_bytes,
        const int8_t  * __restrict__ x,
        const float   * __restrict__ xs,
        float         * __restrict__ y,
        int M, int K, int N) {
    constexpr int PB  = 256 * B / V;
    constexpr int ST  = PB + 32;
    constexpr int CHP = PB / 16;
    constexpr int TW  = 4 * B / V;
    constexpr int CW  = 16 * TW;

    __shared__ __align__(16) uint8_t ring_all[4 * 2 * ST];
    __shared__ __align__(16) float   partial[4][8][16];

    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int nu    = K / 128;
    const int64_t nbase = (int64_t) blockIdx.y * 8;
    const int64_t mbase = (int64_t) blockIdx.x * 16;

    const k5win wa = row_win<B, V>(g);
    const k5win wb = row_win<B, V>(g + 8);

    uint8_t * ring = ring_all + warp * (2 * ST);
    const uint32_t * tl0 = (const uint32_t *) ring + t * TW;
    const uint32_t * pa0 = tl0 + wa.w0;
    const uint32_t * pa1 = tl0 + wa.w1;
    const uint32_t * pb0 = tl0 + wb.w0;
    const uint32_t * pb1 = tl0 + wb.w1;
    const int wrap_a = (t == 0 && wa.w0 < 0) ? CW : 0;   // tile 0 of the chunk: previous word is the chunk's last

    const uint8_t * slab = weights + (int64_t) blockIdx.x * slab_bytes;

    auto load_cur = [&](int slot, const uint2 o) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * pay = slab + o.x;
        const uint8_t * scp = slab + o.y;
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, pay + r * 512 + lane * 16, true);
            }
        }
        if (lane < 2) {
            cp_async16(st + PB + lane * 16, scp + lane * 16, true);
        }
    };

    const bool has_row = (nbase + g < N);
    const int8_t * xu = x + (has_row ? (nbase + g) : 0) * K + (int64_t) warp * 128 + t * 8;

    const int nmy = (nu - warp + 3) >> 2;
    const int xsn = nu >> XSH;
    const bool live_s0 = (nbase + 2 * t < N);
    const bool live_s1 = (nbase + 2 * t + 1 < N);
    const float * xs0 = live_s0 ? (xs + (nbase + 2 * t) * xsn + (warp >> XSH)) : nullptr;
    const float * xs1 = live_s1 ? (xs + (nbase + 2 * t + 1) * xsn + (warp >> XSH)) : nullptr;
    constexpr int XS_STEP = 4 >> XSH;

    // The offset-table entry is read one step ahead so the next prefetch never waits on a table load.
    uint2 o_nxt = make_uint2(0u, 0u);
    if (nmy > 0) {
        load_cur(0, __ldg(ctab + warp));
    }
    if (nmy > 1) {
        o_nxt = __ldg(ctab + warp + 4);
    }
    cp_async_commit();

    float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto step = [&](int i, int slot) {
        cp_async_wait<0>();
        __syncwarp();
        if (i + 1 < nmy) {
            load_cur(slot ^ 1, o_nxt);
        }
        if (i + 2 < nmy) {
            o_nxt = __ldg(ctab + warp + 4 * (i + 2));
        }
        cp_async_commit();

        const int soff = slot * (ST / 4);
        const __half * sc = (const __half *) (ring + slot * ST + PB);

        int c[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int joff = soff + 4 * j * TW;
            const int wr   = (j == 0) ? wrap_a : 0;
            uint32_t a[4];
            levels8<B, V, C, L>(__funnelshift_l(pa1[joff], pa0[joff + wr], wa.sh), a[0], a[2]);
            levels8<B, V, C, L>(__funnelshift_l(pb1[joff], pb0[joff], wb.sh), a[1], a[3]);
            uint2 bv = make_uint2(0u, 0u);
            if (has_row) {
                bv = __ldg((const uint2 *) (xu + j * 32));
            }
            mma_s8(c, a, bv.x, bv.y);
        }

        const float d0 = __half2float(sc[g]);
        const float d1 = __half2float(sc[g + 8]);
        const float s0 = live_s0 ? __ldg(xs0) : 0.0f;
        const float s1 = live_s1 ? __ldg(xs1) : 0.0f;
        sum[0] += c[0] * d0 * s0;
        sum[1] += c[1] * d0 * s1;
        sum[2] += c[2] * d1 * s0;
        sum[3] += c[3] * d1 * s1;
        xu  += 4 * 128;
        xs0 += XS_STEP;
        xs1 += XS_STEP;
    };

#pragma unroll 1
    for (int i0 = 0; i0 < nmy; i0 += 2) {
        if (i0 < nmy)     step(i0,     0);
        if (i0 + 1 < nmy) step(i0 + 1, 1);
    }
    cp_async_wait<0>();

    partial[warp][2 * t][g]         = sum[0];
    partial[warp][2 * t + 1][g]     = sum[1];
    partial[warp][2 * t][g + 8]     = sum[2];
    partial[warp][2 * t + 1][g + 8] = sum[3];
    __syncthreads();
    const int n = threadIdx.x >> 4;
    const int r = threadIdx.x & 15;
    if (nbase + n < N) {
        y[(nbase + n) * M + mbase + r] =
            (partial[0][n][r] + partial[1][n][r]) + (partial[2][n][r] + partial[3][n][r]);
    }
}

// ------------------------------------------------------------------------------------------------ AMPF8 / AMPF6
// Chunk (16 rows x 128 columns) = 4 fragment blocks + 48 bytes of sub-scales (16 rows x 4 x 6 bits, row r at bit 24r).
//   AMPF8 block: 512 bytes, lane l owns bytes 16l..16l+15 = its four IMMA A words.
//   AMPF6 block: 384 bytes (lane l owns 12 bytes: three words of 6-bit fields, the fourth word's fields in the top two
//                bits of each byte) + 16 bytes of coset nibbles (lane l: bits 4l..4l+3).
// sx[blk * NP + n] = sum of the 32 int8 activations of token n in column block blk (int32).
constexpr int AMPF8_BLOCK = 512, AMPF8_CHUNK = 4 * 512 + 48;
constexpr int AMPF6_BLOCK = 400, AMPF6_CHUNK = 4 * 400 + 48;

template <int FMT, int XSH>   // FMT 8 or 6
static __global__ void __launch_bounds__(128, 8) k_scalar(
        const uint8_t * __restrict__ weights,
        const uint2   * __restrict__ ctab,
        const int64_t slab_bytes,
        const int8_t  * __restrict__ x,
        const float   * __restrict__ xs,
        const int     * __restrict__ sx,
        float         * __restrict__ y,
        int M, int K, int N, int NP) {
    constexpr int BLK = FMT == 8 ? AMPF8_BLOCK : AMPF6_BLOCK;

    __shared__ __align__(16) float partial[4][8][16];

    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int nu    = K / 128;
    const int64_t nbase = (int64_t) blockIdx.y * 8;
    const int64_t mbase = (int64_t) blockIdx.x * 16;
    const uint8_t * slab = weights + (int64_t) blockIdx.x * slab_bytes;

    const bool has_row = (nbase + g < N);
    const int8_t * xu = x + (has_row ? (nbase + g) : 0) * K + t * 8;
    const int xsn = nu >> XSH;
    const bool live_s0 = (nbase + 2 * t < N);
    const bool live_s1 = (nbase + 2 * t + 1 < N);
    const int * sxp = sx + nbase + 2 * t;           // (n = 2t, 2t + 1) pair; NP is a multiple of 8 so this is in bounds

    // sub-scale words of rows g and g + 8: row r sits at bit 24r of twelve 32-bit words
    const int wa_i = (24 * g) >> 5,       wa_s = (24 * g) & 31;
    const int wb_i = (24 * (g + 8)) >> 5, wb_s = (24 * (g + 8)) & 31;

    float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

#pragma unroll 1
    for (int u = warp; u < nu; u += 4) {
        const uint2 o = __ldg(ctab + u);
        const uint8_t * cp = slab + o.x;
        const __half * sc = (const __half *) (slab + o.y);
        const uint32_t * sub = (const uint32_t *) (cp + 4 * BLK);
        // rows with shift 8 end exactly at their word's top; the second word is read only when the field crosses
        const uint32_t sa = wa_s <= 8 ? (__ldg(sub + wa_i) >> wa_s) : __funnelshift_r(__ldg(sub + wa_i), __ldg(sub + wa_i + 1), wa_s);
        const uint32_t sb = wb_s <= 8 ? (__ldg(sub + wb_i) >> wb_s) : __funnelshift_r(__ldg(sub + wb_i), __ldg(sub + wb_i + 1), wb_s);

        int acc[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a[4];
            int bias;
            if constexpr (FMT == 8) {
                const uint4 w = __ldg((const uint4 *) (cp + j * BLK + lane * 16));
                a[0] = w.x; a[1] = w.y; a[2] = w.z; a[3] = w.w;
                bias = 1;                                   // value = 2q + 1
            } else {
                const uint32_t * wp = (const uint32_t *) (cp + j * BLK + lane * 12);
                const uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 1), w2 = __ldg(wp + 2);
                const uint32_t cw = __ldg((const uint32_t *) (cp + j * BLK + 384) + (lane >> 3));
                const uint32_t cm = (((cw >> (4 * (lane & 7))) & 15u) * 0x00204081u) & 0x01010101u;
                const uint32_t m3 = ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x0c0c0c0cu) | ((w2 >> 2) & 0x30303030u);
                a[0] = 2u * (w0 & 0x3f3f3f3fu) + cm;        // u = 2m + c, 0..127
                a[1] = 2u * (w1 & 0x3f3f3f3fu) + cm;
                a[2] = 2u * (w2 & 0x3f3f3f3fu) + cm;
                a[3] = 2u * m3 + cm;
                bias = -127;                                // value = 2u - 127
            }
            uint2 bv = make_uint2(0u, 0u);
            if (has_row) {
                bv = __ldg((const uint2 *) (xu + (int64_t) u * 128 + j * 32));
            }
            int c[4] = { 0, 0, 0, 0 };
            mma_s8(c, a, bv.x, bv.y);
            const int2 s2 = __ldg((const int2 *) (sxp + (int64_t) (u * 4 + j) * NP));
            const int da = 32 + (int) ((sa >> (6 * j)) & 63u);
            const int db = 32 + (int) ((sb >> (6 * j)) & 63u);
            acc[0] += (2 * c[0] + bias * s2.x) * da;
            acc[1] += (2 * c[1] + bias * s2.y) * da;
            acc[2] += (2 * c[2] + bias * s2.x) * db;
            acc[3] += (2 * c[3] + bias * s2.y) * db;
        }
        const float d0 = __half2float(sc[g]);
        const float d1 = __half2float(sc[g + 8]);
        const float s0 = live_s0 ? __ldg(xs + (nbase + 2 * t) * xsn + (u >> XSH)) : 0.0f;
        const float s1 = live_s1 ? __ldg(xs + (nbase + 2 * t + 1) * xsn + (u >> XSH)) : 0.0f;
        sum[0] += (float) acc[0] * d0 * s0;
        sum[1] += (float) acc[1] * d0 * s1;
        sum[2] += (float) acc[2] * d1 * s0;
        sum[3] += (float) acc[3] * d1 * s1;
    }

    partial[warp][2 * t][g]         = sum[0];
    partial[warp][2 * t + 1][g]     = sum[1];
    partial[warp][2 * t][g + 8]     = sum[2];
    partial[warp][2 * t + 1][g + 8] = sum[3];
    __syncthreads();
    const int n = threadIdx.x >> 4;
    const int r = threadIdx.x & 15;
    if (nbase + n < N) {
        y[(nbase + n) * M + mbase + r] =
            (partial[0][n][r] + partial[1][n][r]) + (partial[2][n][r] + partial[3][n][r]);
    }
}

// Bandwidth probe: same CTA / warp / chunk walk as k_scalar<8>, loads only.
static __global__ void __launch_bounds__(128, 8) k_probe(
        const uint8_t * __restrict__ weights, const uint2 * __restrict__ ctab, const int64_t slab_bytes, uint32_t * __restrict__ out, int K) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint8_t * slab = weights + (int64_t) blockIdx.x * slab_bytes;
    uint32_t acc = 0;
#pragma unroll 1
    for (int u = warp; u < K / 128; u += 4) {
        const uint2 o = __ldg(ctab + u);
        const uint8_t * cp = slab + o.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 w = __ldg((const uint4 *) (cp + j * AMPF8_BLOCK + lane * 16));
            acc ^= w.x ^ w.y ^ w.z ^ w.w;
        }
    }
    if (acc == 0x12345678u) out[blockIdx.x] = acc;   // keep the loads alive
}

} // namespace ampf

// ================================================================================================ host side
static std::vector<int> chunk_rule(int K) {
    const int n = K / 128, nb = (n + 4) / 5, base = n / nb, extra = n % nb;
    std::vector<int> v;
    for (int i = 0; i < nb; ++i) v.push_back(base + (i < extra ? 1 : 0));
    return v;
}

static float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu, x;
    if (e == 0) { if (m == 0) x = sign; else { int k = -1; do { k++; m <<= 1; } while (!(m & 0x400u)); x = sign | ((uint32_t) (127 - 15 - k) << 23) | ((m & 0x3ffu) << 13); } }
    else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}
static int level_c(uint32_t state, uint32_t C) {
    const uint32_t x = state * C;
    const int b = (int) (x & 255) + (int) ((x >> 8) & 255) + (int) ((x >> 16) & 255) + (int) (x >> 24);
    return ((b + 2) >> 2) - 128;
}
// L-bit window of a circular MSB-first stream (little-endian 32-bit words) ending at bit `end` (exclusive).
static uint32_t stream_window(const uint8_t * p, int nbits, int end, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) {
        int b = ((end - L + i) % nbits + nbits) % nbits;
        uint32_t word; memcpy(&word, p + 4 * (b / 32), 4);
        s = (s << 1) | ((word >> (31 - b % 32)) & 1u);
    }
    return s;
}

struct Layout {
    std::vector<uint2> ctab;     // per chunk: payload offset, scale offset
    int64_t slab_bytes = 0;
};
static Layout make_layout(int K, int chunk_bytes, int fixed_chunks /* 0 = chunk rule */) {
    Layout l;
    std::vector<int> blocks;
    if (fixed_chunks) blocks.assign(K / 128 / fixed_chunks, fixed_chunks); else blocks = chunk_rule(K);
    int64_t off = 0;
    for (int n : blocks) {
        const int64_t sc = off; off += 32;
        for (int i = 0; i < n; ++i) { l.ctab.push_back(make_uint2((uint32_t) off, (uint32_t) sc)); off += chunk_bytes; }
    }
    l.slab_bytes = off;
    return l;
}

struct Bench {
    int M, K, N, NP;
    std::vector<int8_t> x; std::vector<float> xs1, xs0; std::vector<int> sx;   // xs1: per 256, xs0: per 128
    int8_t * d_x = nullptr; float * d_xs = nullptr; int * d_sx = nullptr; float * d_y = nullptr;
    int xsh = 1;
};

template <typename F>
static void time_launch(const char * name, const Bench & b, double bytes, double maxerr, F && launch) {
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    launch(); CK(cudaDeviceSynchronize());
    float ms = 0; int reps = 1;
    while (true) {   // calibrate to about 0.25 s per trial
        CK(cudaEventRecord(e0)); for (int i = 0; i < reps; ++i) launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms > 250.0f || reps > (1 << 20)) break;
        reps *= 2;
    }
    std::vector<double> us;
    for (int tr = 0; tr < 7; ++tr) {
        CK(cudaEventRecord(e0)); for (int i = 0; i < reps; ++i) launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        us.push_back(1000.0 * ms / reps);
    }
    std::sort(us.begin(), us.end());
    printf("BENCH %-14s M=%d K=%d N=%d bytes=%.0f bpw=%.4f us_med=%.2f us_min=%.2f GBs_med=%.1f GBs_max=%.1f Gw_s=%.1f maxrel=%.2e\n",
           name, b.M, b.K, b.N, bytes, 8.0 * bytes / ((double) b.M * b.K), us[3], us[0], bytes / us[3] / 1e3, bytes / us[0] / 1e3,
           (double) b.M * b.K / us[3] / 1e3, maxerr);
    fflush(stdout);
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}

static double check_rows(const Bench & b, const std::vector<double> & ref, const std::vector<int> & rows) {
    std::vector<float> y((size_t) b.N * b.M);
    CK(cudaMemcpy(y.data(), b.d_y, y.size() * 4, cudaMemcpyDeviceToHost));
    double maxrel = 0, scale = 0;
    for (double v : ref) scale = std::max(scale, fabs(v));
    for (int n = 0; n < b.N; ++n) for (size_t i = 0; i < rows.size(); ++i) {
        const double r = ref[(size_t) n * rows.size() + i], g = y[(size_t) n * b.M + rows[i]];
        maxrel = std::max(maxrel, fabs(r - g) / (scale > 0 ? scale : 1));
    }
    return maxrel;
}

// rows checked on the CPU: the first, a middle and the last 16-row slab
static std::vector<int> check_row_list(int M) {
    std::vector<int> r;
    for (int s : { 0, (M / 16) / 2, M / 16 - 1 }) for (int i = 0; i < 16; ++i) r.push_back(s * 16 + i);
    return r;
}

// ---------------------------------------------------------------- trellis formats (shipped layout and AMPF layout)
template <int B, int V, int L, bool CHAIN>
static std::vector<double> trellis_ref(const Bench & b, const std::vector<uint8_t> & w, const Layout & lay, const std::vector<int> & rows) {
    constexpr int PB = 256 * B / V, TBITS = 128 * B / V;
    const uint32_t C = AIF_MUL, C2 = (uint32_t) ((uint64_t) C * C);
    std::vector<double> ref((size_t) b.N * rows.size(), 0.0);
    const int nu = b.K / 128;
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const int row = rows[ri], sl = row / 16, R = row % 16;
        const uint8_t * slab = w.data() + (size_t) sl * lay.slab_bytes;
        for (int u = 0; u < nu; ++u) {
            const uint8_t * pay = slab + lay.ctab[u].x;
            uint16_t h; memcpy(&h, slab + lay.ctab[u].y + 2 * R, 2);
            const float d = h2f(h);
            int lev[128];
            for (int tile = 0; tile < 16; ++tile) {
                for (int p = 0; p < 4; ++p) {
                    int end_local;   // end bit of pair p of row R inside the tile
                    if (B == 5) end_local = 20 * R + 5 * (p + 1);
                    else end_local = 14 * R + (p == 0 ? 3 : p == 1 ? 7 : p == 2 ? 10 : 14);
                    uint32_t s;
                    if (CHAIN) s = stream_window(pay, 16 * TBITS, tile * TBITS + end_local, L);
                    else       s = stream_window(pay + tile * (TBITS / 8), TBITS, end_local, L);
                    lev[tile * 8 + 2 * p]     = level_c(s, C);
                    lev[tile * 8 + 2 * p + 1] = level_c(s, C2);
                }
            }
            for (int n = 0; n < b.N; ++n) {
                int c = 0;
                for (int k = 0; k < 128; ++k) c += lev[k] * (int) b.x[(size_t) n * b.K + u * 128 + k];
                const float xs = b.xsh ? b.xs1[(size_t) n * (nu >> 1) + (u >> 1)] : b.xs0[(size_t) n * nu + u];
                ref[(size_t) n * rows.size() + ri] += (double) ((float) c * d * xs);
            }
        }
    }
    (void) PB;
    return ref;
}

static void fill_random(std::vector<uint8_t> & w, const Layout & lay, int M, std::mt19937 & rng) {
    w.resize((size_t) (M / 16) * lay.slab_bytes);
    for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t v = rng(); memcpy(&w[i], &v, 4); }
    // row scales: fp16 in [0.002, 0.02)
    std::uniform_real_distribution<float> ds(0.002f, 0.02f);
    for (int sl = 0; sl < M / 16; ++sl) {
        uint32_t last = 0xffffffffu;
        for (const uint2 & c : lay.ctab) {
            if (c.y == last) continue;
            last = c.y;
            for (int r = 0; r < 16; ++r) {
                const __half h = __float2half(ds(rng));
                memcpy(&w[(size_t) sl * lay.slab_bytes + c.y + 2 * r], &h, 2);
            }
        }
    }
}

static void run_shape(int M, int K, int N) {
    std::mt19937 rng(1234u + M + 7 * K + 13 * N);
    Bench b; b.M = M; b.K = K; b.N = N; b.NP = 8 * ((N + 7) / 8);
    const int nu = K / 128;
    b.xsh = (K % 256 == 0) ? 1 : 0;
    b.x.resize((size_t) N * K);
    for (auto & v : b.x) v = (int8_t) ((int) (rng() % 255) - 127);
    std::uniform_real_distribution<float> dx(0.5f, 1.5f);
    b.xs0.resize((size_t) N * nu); for (auto & v : b.xs0) v = dx(rng);
    b.xs1.resize((size_t) N * std::max(1, nu / 2)); for (auto & v : b.xs1) v = dx(rng);
    b.sx.assign((size_t) (K / 32) * b.NP, 0);
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) b.sx[(size_t) (k / 32) * b.NP + n] += b.x[(size_t) n * K + k];
    CK(cudaMalloc(&b.d_x, b.x.size())); CK(cudaMemcpy(b.d_x, b.x.data(), b.x.size(), cudaMemcpyHostToDevice));
    const std::vector<float> & xsv = b.xsh ? b.xs1 : b.xs0;
    CK(cudaMalloc(&b.d_xs, xsv.size() * 4)); CK(cudaMemcpy(b.d_xs, xsv.data(), xsv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b.d_sx, b.sx.size() * 4)); CK(cudaMemcpy(b.d_sx, b.sx.data(), b.sx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b.d_y, (size_t) N * M * 4));
    const std::vector<int> rows = check_row_list(M);
    const dim3 grid(M / 16, (N + 7) / 8);

    auto upload = [&](const std::vector<uint8_t> & w, const Layout & lay, uint8_t *& dw, uint2 *& dt) {
        CK(cudaMalloc(&dw, w.size() + 64)); CK(cudaMemset(dw, 0, w.size() + 64)); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dt, lay.ctab.size() * sizeof(uint2))); CK(cudaMemcpy(dt, lay.ctab.data(), lay.ctab.size() * sizeof(uint2), cudaMemcpyHostToDevice));
    };

    // ---- shipped AIF25_U2 (K % 640) or AIF25_U2_512 (K % 512), and AIF175_U2 (K % 512)
    for (int which = 0; which < 3; ++which) {
        const bool is175 = which == 2;
        const int sc = which == 0 ? 5 : 4;
        if (K % (sc * 128)) { printf("BENCH %-14s M=%d K=%d N=%d NA (K not a multiple of %d)\n", which == 0 ? "ship_aif25u2" : which == 1 ? "ship_aif25_512" : "ship_aif175u2", M, K, N, sc * 128); continue; }
        if (which == 0 || which == 1) { if (which == 1 && K % 640 == 0) continue; }
        if (is175 && !b.xsh) continue;
        const int PB = is175 ? 448 : 640;
        const Layout lay = make_layout(K, PB, sc);
        std::vector<uint8_t> w; fill_random(w, lay, M, rng);
        uint8_t * dw; uint2 * dt; upload(w, lay, dw, dt);
        std::vector<double> ref = is175 ? trellis_ref<7, 4, 16, false>(b, w, lay, rows) : trellis_ref<5, 2, 16, false>(b, w, lay, rows);
        auto launch = [&]() {
            if (is175)            shipped::k_aif_decode_fast<7, 4, AIF_MUL, 1, true, 4><<<grid, 128>>>(dw, b.d_x, b.d_xs, b.d_y, M, K, N);
            else if (sc == 5 && b.xsh)  shipped::k_aif_decode_fast<5, 2, AIF_MUL, 1, true, 5><<<grid, 128>>>(dw, b.d_x, b.d_xs, b.d_y, M, K, N);
            else if (sc == 5)     shipped::k_aif_decode_fast<5, 2, AIF_MUL, 0, true, 5><<<grid, 128>>>(dw, b.d_x, b.d_xs, b.d_y, M, K, N);
            else                  shipped::k_aif_decode_fast<5, 2, AIF_MUL, 1, true, 4><<<grid, 128>>>(dw, b.d_x, b.d_xs, b.d_y, M, K, N);
        };
        if (sc == 4 && !is175 && !b.xsh) { cudaFree(dw); cudaFree(dt); continue; }
        launch(); CK(cudaDeviceSynchronize());
        const double err = check_rows(b, ref, rows);
        time_launch(which == 0 ? "ship_aif25u2" : which == 1 ? "ship_aif25_512" : "ship_aif175u2", b, (double) w.size(), err, launch);
        cudaFree(dw); cudaFree(dt);
    }

    // ---- AMPF25 (L = 17) and AMPF175 (L = 18): chunk rule, chained streams
    for (int which = 0; which < 2; ++which) {
        const bool is175 = which == 1;
        const int PB = is175 ? 448 : 640;
        const Layout lay = make_layout(K, PB, 0);
        std::vector<uint8_t> w; fill_random(w, lay, M, rng);
        uint8_t * dw; uint2 * dt; upload(w, lay, dw, dt);
        std::vector<double> ref = is175 ? trellis_ref<7, 4, 18, true>(b, w, lay, rows) : trellis_ref<5, 2, 17, true>(b, w, lay, rows);
        const int64_t sb = lay.slab_bytes;
        auto launch = [&]() {
            if (is175) { if (b.xsh) ampf::k_trellis<7, 4, AIF_MUL, 1, 18><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_y, M, K, N);
                         else       ampf::k_trellis<7, 4, AIF_MUL, 0, 18><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_y, M, K, N); }
            else       { if (b.xsh) ampf::k_trellis<5, 2, AIF_MUL, 1, 17><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_y, M, K, N);
                         else       ampf::k_trellis<5, 2, AIF_MUL, 0, 17><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_y, M, K, N); }
        };
        launch(); CK(cudaDeviceSynchronize());
        const double err = check_rows(b, ref, rows);
        time_launch(is175 ? "ampf175" : "ampf25", b, (double) w.size(), err, launch);
        cudaFree(dw); cudaFree(dt);
    }

    // ---- AMPF8 / AMPF6 / probe
    for (int fmt : { 8, 6 }) {
        const int CB = fmt == 8 ? ampf::AMPF8_CHUNK : ampf::AMPF6_CHUNK, BLK = fmt == 8 ? ampf::AMPF8_BLOCK : ampf::AMPF6_BLOCK;
        const Layout lay = make_layout(K, CB, 0);
        std::vector<uint8_t> w; fill_random(w, lay, M, rng);
        uint8_t * dw; uint2 * dt; upload(w, lay, dw, dt);
        std::vector<double> ref((size_t) N * rows.size(), 0.0);
        for (size_t ri = 0; ri < rows.size(); ++ri) {
            const int row = rows[ri], sl = row / 16, R = row % 16, g = R & 7, hi = R >> 3;
            const uint8_t * slab = w.data() + (size_t) sl * lay.slab_bytes;
            for (int u = 0; u < nu; ++u) {
                const uint8_t * cp = slab + lay.ctab[u].x;
                uint16_t h; memcpy(&h, slab + lay.ctab[u].y + 2 * R, 2);
                const float d = h2f(h);
                uint32_t sub = 0;   // 24 bits at bit 24R of the 48-byte area
                for (int i = 0; i < 3; ++i) sub |= (uint32_t) cp[4 * BLK + 3 * R + i] << (8 * i);
                for (int n = 0; n < N; ++n) {
                    long long acc = 0;
                    for (int j = 0; j < 4; ++j) {
                        int c = 0;
                        for (int t = 0; t < 4; ++t) {
                            const int lane = g * 4 + t;
                            for (int half = 0; half < 2; ++half) {       // fragment word 2*half + hi: columns 8t + 4*half ..
                                const int word = 2 * half + hi;
                                for (int i = 0; i < 4; ++i) {
                                    int v;
                                    if (fmt == 8) {
                                        v = (int8_t) cp[j * BLK + lane * 16 + word * 4 + i];
                                    } else {
                                        const uint8_t * rec = cp + j * BLK + lane * 12;
                                        int m;
                                        if (word < 3) m = rec[word * 4 + i] & 0x3f;
                                        else m = (rec[i] >> 6) | ((rec[4 + i] >> 6) << 2) | ((rec[8 + i] >> 6) << 4);
                                        const int cb = (cp[j * BLK + 384 + lane / 2] >> (4 * (lane & 1) + i)) & 1;
                                        v = 2 * m + cb;
                                    }
                                    c += v * (int) b.x[(size_t) n * K + u * 128 + j * 32 + t * 8 + half * 4 + i];
                                }
                            }
                        }
                        const int dsub = 32 + (int) ((sub >> (6 * j)) & 63u);
                        const int sxv = b.sx[(size_t) (u * 4 + j) * b.NP + n];
                        acc += (long long) (2 * c + (fmt == 8 ? 1 : -127) * sxv) * dsub;
                    }
                    const float xs = b.xsh ? b.xs1[(size_t) n * (nu >> 1) + (u >> 1)] : b.xs0[(size_t) n * nu + u];
                    ref[(size_t) n * rows.size() + ri] += (double) ((float) acc * d * xs);
                }
            }
        }
        const int64_t sb = lay.slab_bytes; const int NP = b.NP;
        auto launch = [&]() {
            if (fmt == 8) { if (b.xsh) ampf::k_scalar<8, 1><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_sx, b.d_y, M, K, N, NP);
                            else       ampf::k_scalar<8, 0><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_sx, b.d_y, M, K, N, NP); }
            else          { if (b.xsh) ampf::k_scalar<6, 1><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_sx, b.d_y, M, K, N, NP);
                            else       ampf::k_scalar<6, 0><<<grid, 128>>>(dw, dt, sb, b.d_x, b.d_xs, b.d_sx, b.d_y, M, K, N, NP); }
        };
        launch(); CK(cudaDeviceSynchronize());
        const double err = check_rows(b, ref, rows);
        time_launch(fmt == 8 ? "ampf8" : "ampf6", b, (double) w.size(), err, launch);
        if (fmt == 8 && N == 1) {
            uint32_t * dout; CK(cudaMalloc(&dout, (size_t) (M / 16) * 4));
            auto probe = [&]() { ampf::k_probe<<<dim3(M / 16), 128>>>(dw, dt, sb, dout, K); };
            time_launch("probe_ldg", b, (double) w.size(), 0.0, probe);
            cudaFree(dout);
        }
        cudaFree(dw); cudaFree(dt);
    }
    cudaFree(b.d_x); cudaFree(b.d_xs); cudaFree(b.d_sx); cudaFree(b.d_y);
}

int main(int argc, char ** argv) {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("DEVICE %s sm_%d%d\n", p.name, p.major, p.minor);
    std::vector<int> shapes;
    for (int i = 1; i + 2 < argc; i += 3) { shapes.push_back(atoi(argv[i])); shapes.push_back(atoi(argv[i + 1])); shapes.push_back(atoi(argv[i + 2])); }
    if (shapes.empty()) {
        // (M, K): Qwen 27B gate / down / attention-out, Inkling experts and attention, Qwen3.5-4B, Flash-Next expert
        const int mk[][2] = { {17408, 5120}, {5120, 17408}, {5120, 6144}, {2304, 2304}, {2304, 1152}, {3072, 2304}, {2304, 3072},
                              {9216, 2560}, {2560, 9216}, {2560, 640} };
        for (auto & s : mk) for (int n : { 1, 5 }) { shapes.push_back(s[0]); shapes.push_back(s[1]); shapes.push_back(n); }
    }
    for (size_t i = 0; i < shapes.size(); i += 3) run_shape(shapes[i], shapes[i + 1], shapes[i + 2]);
    printf("BENCH_DONE\n");
    return 0;
}
