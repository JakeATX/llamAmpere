// sm_86 int8 tensor-core MUL_MAT_ID for MoE prompt batches with low-bit grid experts.
//
// Every supported weight type is an int8 code times a scale that is constant over (part of) a 32-element run, and the
// activations are the same Q8_1 blocks the dp4a MMQ path uses. So one m16n8k32.s8.s8.s32 per 32 elements gives the
// exact integer dot product; only the drain into FP32 (once per 32 elements) rounds. FP16 tensor cores are not used:
// FP16 accumulation would be inexact and FP32 accumulation from FP16 runs at half rate.
//
// Codes (w) and row factors (f) per type, value = sum_m f_m * w_m (+ fs * column sum for IQ1_S):
//   IQ1_S   w = (nibble - 1) * odd_scale, f = d, fs = +-0.125 * d * odd_scale (column sum comes with the activations)
//   IQ1_M   w1 = (nibble - 1) * odd_scale16, w2 = +-odd_scale16 (the per-8 grid shift), f = d, d / 8
//   Q1_0    w = +-1, f = d
//   IQ2_XXS w = signed grid value, f = d * odd_scale32 / 8
//   IQ2_XS, IQ2_S: w = signed grid value, scale per 16 elements, so one m16n8k16 per half
//
// Tile: 128 weight rows x BN activation columns of one expert, 8 warps of 16 rows. Weights are decoded in registers
// from global memory (through L1), activations are staged in shared memory with a two-stage cp.async ring.

#include "nk-iq-moe-tc.cuh"
#include "mmid.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>

static std::atomic<int64_t> g_iqtc_launches{0};

int64_t ggml_backend_cuda_iq_moe_tc_launches(void) {
    return g_iqtc_launches.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int IQTC_BM       = 128;                  // weight rows per tile
constexpr int IQTC_THREADS  = 256;
constexpr int IQTC_COL      = (int) sizeof(block_q8_1_mmq); // 144 B per activation column and 128 elements
constexpr int IQTC_MAGIC    = 0x4B400000;           // 1.5 * 2^23: int accumulator seeded with it reads back as float
constexpr float IQTC_MAGICF = 12582912.0f;

static_assert(IQTC_COL == 144, "activation block size");

// signed bytes of (u * s - s) for bytes u in {0, 1, 2} and s in [1, 15]
static __device__ __forceinline__ uint32_t iqtc_center_scale(const uint32_t u, const uint32_t s) {
    return ((u * s | 0x80808080u) - s * 0x01010101u) ^ 0x80808080u;
}

// 4 bits -> 4 byte masks (0x00 / 0xFF)
static __device__ __forceinline__ uint32_t iqtc_byte_mask(const uint32_t bits4) {
    return ((bits4 * 0x00204081u) & 0x01010101u) * 0xFFu;
}

static __device__ __forceinline__ uint32_t iqtc_apply_signs(const uint32_t g, const uint32_t bits4) {
    const uint32_t m = iqtc_byte_mask(bits4);
    return __vsub4(g ^ m, m);
}

// decode(): the two 4-byte code words of one row that lane position t (0..3) needs for the 32-element run s:
// word t (elements 4t..4t+3) into w[m][0] and word t+4 (elements 16+4t..) into w[m][1], for each MMA m.
template <ggml_type type> struct iqtc_dec;

template <> struct iqtc_dec<GGML_TYPE_IQ1_S> {
    static constexpr int  NMMA = 1;
    static constexpr bool SUMS = true;   // activations carry (scale, sum) pairs
    static constexpr int  K_BLOCK = 256;
    static __device__ __forceinline__ void decode(const char * row, const int s, const int t,
            uint32_t (&w)[1][2], float (&f)[1], float & fs) {
        const block_iq1_s * blk = (const block_iq1_s *) row + (s >> 3);
        const int      ib = s & 7;
        const uint32_t qh = blk->qh[ib];
        const uint32_t sc = ((qh >> 11) & 0x0Eu) + 1u;
        const int      il = t >> 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int      g_il = il + 2 * h;
            const uint32_t g    = iq1s_grid_gpu[blk->qs[4 * ib + g_il] | (((qh >> (3 * g_il)) & 7u) << 8)];
            w[0][h] = iqtc_center_scale((g >> (4 * (t & 1))) & 0x0F0F0F0Fu, sc);
        }
        f[0] = __half2float(blk->d);
        fs   = f[0] * float(sc) * ((qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA);
    }
};

template <> struct iqtc_dec<GGML_TYPE_IQ1_M> {
    static constexpr int  NMMA = 2;
    static constexpr bool SUMS = false;
    static constexpr int  K_BLOCK = 256;
    static __device__ __forceinline__ void decode(const char * row, const int s, const int t,
            uint32_t (&w)[2][2], float (&f)[2], float & fs) {
        const block_iq1_m * blk = (const block_iq1_m *) row + (s >> 3);
        const int        ib = s & 7;
        const uint16_t * sc = (const uint16_t *) blk->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const uint32_t scw = sc[ib >> 1];
        const int      il  = t >> 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int      g_il = il + 2 * h;               // h is also the 16-element half
            const uint32_t mul  = 2u * ((scw >> (3 * ((2 * ib + h) & 3))) & 7u) + 1u;
            const uint32_t qh   = blk->qh[2 * ib + (g_il >> 1)];
            const uint32_t g    = iq1s_grid_gpu[blk->qs[4 * ib + g_il] | (((qh >> (4 * (g_il & 1))) & 7u) << 8)];
            w[0][h] = iqtc_center_scale((g >> (4 * (t & 1))) & 0x0F0F0F0Fu, mul);
            w[1][h] = ((qh & (0x08u << (4 * (g_il & 1)))) ? (256u - mul) : mul) * 0x01010101u;
        }
        f[0] = __half2float(scale.f16);
        f[1] = f[0] * IQ1M_DELTA;
        fs   = 0.0f;
    }
};

template <> struct iqtc_dec<GGML_TYPE_Q1_0> {
    static constexpr int  NMMA = 1;
    static constexpr bool SUMS = false;
    static constexpr int  K_BLOCK = QK1_0;
    static_assert(QK1_0 == 128, "Q1_0 block");
    static __device__ __forceinline__ void decode(const char * row, const int s, const int t,
            uint32_t (&w)[1][2], float (&f)[1], float & fs) {
        const block_q1_0 * blk = (const block_q1_0 *) row + (s >> 2);
        const int ib = s & 3;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int      word = t + 4 * h;
            const uint32_t bits = (blk->qs[4 * ib + (word >> 1)] >> (4 * (word & 1))) & 0xFu;
            w[0][h] = 0x01010101u | (~iqtc_byte_mask(bits) & 0xFEFEFEFEu); // bit set: 0x01, clear: 0xFF
        }
        f[0] = __half2float(blk->d);
        fs   = 0.0f;
    }
};

template <> struct iqtc_dec<GGML_TYPE_IQ2_XXS> {
    static constexpr int  NMMA = 1;
    static constexpr bool SUMS = false;
    static constexpr int  K_BLOCK = 256;
    static __device__ __forceinline__ void decode(const char * row, const int s, const int t,
            uint32_t (&w)[1][2], float (&f)[1], float & fs) {
        const block_iq2_xxs * blk = (const block_iq2_xxs *) row + (s >> 3);
        const uint16_t * q     = blk->qs + 4 * (s & 7);
        const uint8_t  * gidx  = (const uint8_t *) q;
        const uint32_t   aux32 = q[2] | ((uint32_t) q[3] << 16);
        const int        il    = t >> 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int      g_il  = il + 2 * h;
            const uint32_t g     = ((const uint32_t *) iq2xxs_grid)[2 * gidx[g_il] + (t & 1)];
            const uint32_t signs = ksigns_iq2xs[(aux32 >> (7 * g_il)) & 127u];
            w[0][h] = iqtc_apply_signs(g, (signs >> (4 * (t & 1))) & 0xFu);
        }
        f[0] = __half2float(blk->d) * float((aux32 >> 27) | 1u) * 0.125f;
        fs   = 0.0f;
    }
};

template <> struct iqtc_dec<GGML_TYPE_IQ2_XS> {
    static constexpr int  NMMA = 2;
    static constexpr bool SUMS = false;
    static constexpr int  K_BLOCK = 256;
    static __device__ __forceinline__ void decode(const char * row, const int s, const int t,
            uint32_t (&w)[2][2], float (&f)[2], float & fs) {
        const block_iq2_xs * blk = (const block_iq2_xs *) row + (s >> 3);
        const int      ib = s & 7;
        const uint32_t sc = blk->scales[ib];
        const float    d8 = __half2float(blk->d) * 0.125f;
        const int      il = t >> 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t q = blk->qs[4 * ib + il + 2 * h];
            const uint32_t g = ((const uint32_t *) iq2xs_grid)[2 * (q & 511u) + (t & 1)];
            w[h][h]     = iqtc_apply_signs(g, ((uint32_t) ksigns_iq2xs[q >> 9] >> (4 * (t & 1))) & 0xFu);
            w[h][1 - h] = 0u;
        }
        f[0] = d8 * float(2u * (sc & 15u) + 1u);
        f[1] = d8 * float(2u * (sc >> 4) + 1u);
        fs   = 0.0f;
    }
};

template <> struct iqtc_dec<GGML_TYPE_IQ2_S> {
    static constexpr int  NMMA = 2;
    static constexpr bool SUMS = false;
    static constexpr int  K_BLOCK = 256;
    static __device__ __forceinline__ void decode(const char * row, const int s, const int t,
            uint32_t (&w)[2][2], float (&f)[2], float & fs) {
        const block_iq2_s * blk = (const block_iq2_s *) row + (s >> 3);
        const int      ib = s & 7;
        const uint32_t sc = blk->scales[ib];
        const uint32_t qh = blk->qh[ib];
        const float    d8 = __half2float(blk->d) * 0.125f;
        const int      il = t >> 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int      g_il  = il + 2 * h;
            const uint32_t idx   = blk->qs[4 * ib + g_il] | ((qh << (8 - 2 * g_il)) & 0x300u);
            const uint32_t g     = ((const uint32_t *) iq2s_grid)[2 * idx + (t & 1)];
            const uint32_t signs = blk->qs[QK_K / 8 + 4 * ib + g_il];
            w[h][h]     = iqtc_apply_signs(g, (signs >> (4 * (t & 1))) & 0xFu);
            w[h][1 - h] = 0u;
        }
        f[0] = d8 * float(2u * (sc & 15u) + 1u);
        f[1] = d8 * float(2u * (sc >> 4) + 1u);
        fs   = 0.0f;
    }
};

static __device__ __forceinline__ void iqtc_cp16(const uint32_t dst, const void * src, const int n) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
#else
    GGML_UNUSED_VARS(dst, src, n);
#endif
}

// one K=128 activation block of up to BN columns; columns past n_valid are zero-filled
static __device__ __forceinline__ void iqtc_load(const uint32_t dst, const char * src, const int n_valid, const int n_load) {
#pragma unroll 1
    for (int i = threadIdx.x; i < n_load * (IQTC_COL / 16); i += IQTC_THREADS) {
        const int col = i / (IQTC_COL / 16);
        iqtc_cp16(dst + i * 16, src + (col < n_valid ? i * 16 : 0), col < n_valid ? 16 : 0);
    }
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

static __device__ __forceinline__ void iqtc_mma(float (&acc)[4], const uint32_t (&a)[4], const int b0, const int b1,
        const float f_lo, const float f_hi, const float d0, const float d1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    int c0, c1, c2, c3;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(IQTC_MAGIC));
    acc[0] += (__int_as_float(c0) - IQTC_MAGICF) * (f_lo * d0);
    acc[1] += (__int_as_float(c1) - IQTC_MAGICF) * (f_lo * d1);
    acc[2] += (__int_as_float(c2) - IQTC_MAGICF) * (f_hi * d0);
    acc[3] += (__int_as_float(c3) - IQTC_MAGICF) * (f_hi * d1);
#else
    GGML_UNUSED_VARS(acc, a, b0, b1, f_lo, f_hi, d0, d1);
#endif
}

// 16-wide form: one register per row, for the types whose scale changes every 16 elements
static __device__ __forceinline__ void iqtc_mma16(float (&acc)[4], const uint32_t a0, const uint32_t a1, const int b,
        const float f_lo, const float f_hi, const float d0, const float d1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    int c0, c1, c2, c3;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(b), "r"(IQTC_MAGIC));
    acc[0] += (__int_as_float(c0) - IQTC_MAGICF) * (f_lo * d0);
    acc[1] += (__int_as_float(c1) - IQTC_MAGICF) * (f_lo * d1);
    acc[2] += (__int_as_float(c2) - IQTC_MAGICF) * (f_hi * d0);
    acc[3] += (__int_as_float(c3) - IQTC_MAGICF) * (f_hi * d1);
#else
    GGML_UNUSED_VARS(acc, a0, a1, b, f_lo, f_hi, d0, d1);
#endif
}

// IQ1_M, second row factor = first / 8: 8 * C1 + C2 stays an exact integer well inside the biased-float range
static __device__ __forceinline__ void iqtc_mma_chain8(float (&acc)[4], const uint32_t (&a1)[4], const uint32_t (&a2)[4],
        const int b0, const int b1, const float f_lo, const float f_hi, const float d0, const float d1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    int c[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c[i] = c[i] * 8 + IQTC_MAGIC;
    }
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a2[0]), "r"(a2[1]), "r"(a2[2]), "r"(a2[3]), "r"(b0), "r"(b1));
    acc[0] += (__int_as_float(c[0]) - IQTC_MAGICF) * (0.125f * f_lo * d0);
    acc[1] += (__int_as_float(c[1]) - IQTC_MAGICF) * (0.125f * f_lo * d1);
    acc[2] += (__int_as_float(c[2]) - IQTC_MAGICF) * (0.125f * f_hi * d0);
    acc[3] += (__int_as_float(c[3]) - IQTC_MAGICF) * (0.125f * f_hi * d1);
#else
    GGML_UNUSED_VARS(acc, a1, a2, b0, b1, f_lo, f_hi, d0, d1);
#endif
}

template <ggml_type type, int BN>
__launch_bounds__(IQTC_THREADS)
static __global__ void k_iq_moe_tc(
        const char * __restrict__ x, const char * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst, const int m, const int ncols_y, const int ksteps,
        const int64_t nb_row, const int64_t nb_expert, const int64_t stride_col_dst, const int nti) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    using dec = iqtc_dec<type>;
    constexpr int NMMA  = dec::NMMA;
    constexpr int NJ    = BN / 8;
    constexpr int STAGE = BN * IQTC_COL;

    const int it = blockIdx.x % nti;
    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.x / nti];
    const int n_valid = ts.col_high - ts.col_low;
    if (n_valid <= 0) {
        return; // uniform over the block, before any barrier
    }
    const int n_load = (n_valid + 7) & ~7;

    __shared__ __align__(16) char smem[2 * STAGE];
    __shared__ int ids_s[BN];
    if (threadIdx.x < n_valid) {
        ids_s[threadIdx.x] = ids_dst[ts.col_low + threadIdx.x];
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g    = lane >> 2; // row within the warp's 8-row group
    const int t    = lane & 3;

    const int    m0    = it * IQTC_BM;
    const int    row0  = m0 + warp * 16 + g;
    const int    row1  = row0 + 8;
    const char * xe    = x + (int64_t) ts.expert * nb_expert;
    const char * x0    = xe + (int64_t) min(row0, m - 1) * nb_row;
    const char * x1    = xe + (int64_t) min(row1, m - 1) * nb_row;
    const char * ybase = y + (int64_t) ts.col_low * IQTC_COL;
    const int64_t ystride = (int64_t) ncols_y * IQTC_COL;

    const uint32_t s0 = (uint32_t) __cvta_generic_to_shared(smem);
    const int      nk = ksteps / 4; // 128-element activation blocks

    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }

    iqtc_load(s0, ybase, n_valid, n_load);

#pragma unroll 1
    for (int kk = 0; kk < nk; ++kk) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if (kk + 1 < nk) {
            iqtc_load(s0 + ((kk + 1) & 1) * STAGE, ybase + (kk + 1) * ystride, n_valid, n_load);
        }
        const char * stage = smem + (kk & 1) * STAGE;

#pragma unroll 1
        for (int p = 0; p < 2; ++p) { // 64 elements per pass, one ldmatrix.x4 per column tile
            uint32_t A[2][NMMA][4];
            float    f0[2][NMMA], f1[2][NMMA], fs0[2], fs1[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int s = kk * 4 + p * 2 + q;
                uint32_t w0[NMMA][2], w1[NMMA][2];
                dec::decode(x0, s, t, w0, f0[q], fs0[q]);
                dec::decode(x1, s, t, w1, f1[q], fs1[q]);
#pragma unroll
                for (int n = 0; n < NMMA; ++n) {
                    A[q][n][0] = w0[n][0];
                    A[q][n][1] = w1[n][0];
                    A[q][n][2] = w0[n][1];
                    A[q][n][3] = w1[n][1];
                }
            }

#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j * 8 < n_valid) {
                    const uint32_t baddr = s0 + (kk & 1) * STAGE + (j * 8 + (lane & 7)) * IQTC_COL
                        + 16 + p * 64 + (lane >> 4) * 32 + ((lane >> 3) & 1) * 16;
                    int b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(baddr));
                    const char * c0 = stage + (j * 8 + 2 * t)     * IQTC_COL;
                    const char * c1 = stage + (j * 8 + 2 * t + 1) * IQTC_COL;
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int k32 = p * 2 + q;
                        float d0, d1;
                        if constexpr (dec::SUMS) {
                            const half2 ds0 = ((const half2 *) c0)[k32];
                            const half2 ds1 = ((const half2 *) c1)[k32];
                            d0 = __low2float(ds0);
                            d1 = __low2float(ds1);
                            const float a0 = __high2float(ds0);
                            const float a1 = __high2float(ds1);
                            acc[j][0] += fs0[q] * a0;
                            acc[j][1] += fs0[q] * a1;
                            acc[j][2] += fs1[q] * a0;
                            acc[j][3] += fs1[q] * a1;
                        } else {
                            d0 = ((const float *) c0)[k32];
                            d1 = ((const float *) c1)[k32];
                        }
                        if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
                            // one MMA per 16-element half, each with its own scale
                            iqtc_mma16(acc[j], A[q][0][0], A[q][0][1], b[2 * q], f0[q][0], f1[q][0], d0, d1);
                            iqtc_mma16(acc[j], A[q][1][2], A[q][1][3], b[2 * q + 1], f0[q][1], f1[q][1], d0, d1);
                        } else if constexpr (type == GGML_TYPE_IQ1_M) {
                            iqtc_mma_chain8(acc[j], A[q][0], A[q][1], b[2 * q], b[2 * q + 1], f0[q][0], f1[q][0], d0, d1);
                        } else {
#pragma unroll
                            for (int n = 0; n < NMMA; ++n) {
                                iqtc_mma(acc[j], A[q][n], b[2 * q], b[2 * q + 1], f0[q][n], f1[q][n], d0, d1);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads(); // the stage is overwritten by the next load
    }

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int cl = j * 8 + 2 * t;
        if (cl < n_valid) {
            float * d0 = dst + (int64_t) ids_s[cl] * stride_col_dst;
            if (row0 < m) { d0[row0] = acc[j][0]; }
            if (row1 < m) { d0[row1] = acc[j][2]; }
        }
        if (cl + 1 < n_valid) {
            float * d1 = dst + (int64_t) ids_s[cl + 1] * stride_col_dst;
            if (row0 < m) { d1[row0] = acc[j][1]; }
            if (row1 < m) { d1[row1] = acc[j][3]; }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, tile_spec, dst, m, ncols_y, ksteps, nb_row, nb_expert, stride_col_dst, nti);
    NO_DEVICE_CODE;
#endif
}

struct iqtc_args {
    const char * x; const char * y; const int32_t * ids_dst; const ggml_cuda_mm_id_tile_spec * tile_spec; float * dst;
    int m; int ncols_y; int ksteps; int64_t nb_row; int64_t nb_expert; int64_t stride_col_dst; int ntj;
};

template <ggml_type type, int BN>
static void iqtc_launch(const iqtc_args & a, cudaStream_t stream) {
    const int nti = (a.m + IQTC_BM - 1) / IQTC_BM;
    k_iq_moe_tc<type, BN><<<nti * a.ntj, IQTC_THREADS, 0, stream>>>(
        a.x, a.y, a.ids_dst, a.tile_spec, a.dst, a.m, a.ncols_y, a.ksteps, a.nb_row, a.nb_expert, a.stride_col_dst, nti);
    CUDA_CHECK(cudaGetLastError());
}

template <int BN>
static void iqtc_launch_type(const ggml_type type, const iqtc_args & a, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   iqtc_launch<GGML_TYPE_IQ1_S,   BN>(a, stream); break;
        case GGML_TYPE_IQ1_M:   iqtc_launch<GGML_TYPE_IQ1_M,   BN>(a, stream); break;
        case GGML_TYPE_Q1_0:    iqtc_launch<GGML_TYPE_Q1_0,    BN>(a, stream); break;
        case GGML_TYPE_IQ2_XXS: iqtc_launch<GGML_TYPE_IQ2_XXS, BN>(a, stream); break;
        case GGML_TYPE_IQ2_XS:  iqtc_launch<GGML_TYPE_IQ2_XS,  BN>(a, stream); break;
        case GGML_TYPE_IQ2_S:   iqtc_launch<GGML_TYPE_IQ2_S,   BN>(a, stream); break;
        default: GGML_ABORT("%s: unsupported type %s", __func__, ggml_type_name(type));
    }
}

// read on every call (not cached) so that one process can compare the two paths
static int iqtc_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' ? atoi(e) : def;
}

} // namespace

// tile width: the narrow tile unless experts get many tokens on average
static int iqtc_tile_width(const int64_t ne_get_rows, const int64_t n_experts) {
    return ne_get_rows / n_experts > 32 ? 64 : 32;
}

bool ggml_cuda_iq_moe_tc_wants(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    switch (src0->type) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_Q1_0:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
            break;
        default:
            return false;
    }
    if (iqtc_env_int("GGML_CUDA_IQ_MOE_TC", 0) == 0) {
        return false;
    }
    // IQ1_M has its own opt-in on top: large batches on the existing path use FP32 activations, this one int8
    if (src0->type == GGML_TYPE_IQ1_M && iqtc_env_int("GGML_CUDA_IQ_MOE_TC_IQ1M", 0) == 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return false;
    }
    // src[3] is the per-route skip value of a hot/cold bank split: left to the existing paths
    if (dst->src[3] != nullptr || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    const int64_t n_experts = src0->ne[2];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_tokens  = src1->ne[2];
    const int64_t m         = src0->ne[1];
    // smallest batch: IQ2 was not faster than dp4a at 32 tokens in the kernel timing, and was at 128
    const bool iq2 = src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_S;
    if (n_tokens < iqtc_env_int("GGML_CUDA_IQ_MOE_TC_MIN", iq2 ? 128 : 32) || n_tokens > INT_MAX / 1024 || n_used <= 0 ||
            n_experts <= 0) {
        return false;
    }
    // largest batch, as columns per expert on average: at 192 IQ1_S and IQ2 were slower than dp4a (IQ2_S already near
    // parity at 64), Q1_0 and IQ1_M were not
    const int max_cols = src0->type == GGML_TYPE_Q1_0 || src0->type == GGML_TYPE_IQ1_M ? INT_MAX :
        src0->type == GGML_TYPE_IQ2_S ? 48 : 96;
    if (n_tokens * n_used / n_experts > iqtc_env_int("GGML_CUDA_IQ_MOE_TC_MAX", max_cols)) {
        return false;
    }
    // whole activation blocks of 128, whole weight blocks, plain F32 activations in evenly strided rows
    if (src0->ne[0] % 128 != 0 || src0->ne[0] % ggml_blck_size(src0->type) != 0 || m <= 0 || m > INT_MAX - IQTC_BM ||
            n_experts <= 0 || n_experts >= 32768 || src0->ne[3] != 1 || src1->type != GGML_TYPE_F32 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] == 0 || src1->nb[1] % sizeof(float) != 0 ||
            src1->nb[2] % src1->nb[1] != 0 || (src1->ne[1] != 1 && src1->ne[1] != n_used)) {
        return false;
    }
    const int64_t ne_get_rows = n_tokens * n_used;
    if (ne_get_rows > INT_MAX / 16 || dst->nb[0] != sizeof(float) || dst->nb[2] != n_used * dst->nb[1]) {
        return false;
    }
    const int     bn  = iqtc_tile_width(ne_get_rows, n_experts);
    const int64_t ntj = (ne_get_rows + bn - 1) / bn + n_experts;
    return (m + IQTC_BM - 1) / IQTC_BM * ntj <= INT_MAX;
}

bool ggml_cuda_iq_moe_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_iq_moe_tc_wants(dst)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int64_t n_experts   = src0->ne[2];
    const int64_t n_used      = ids->ne[0];
    const int64_t n_tokens    = src1->ne[2];
    const int64_t ne_get_rows = n_tokens * n_used;
    const int64_t m           = src0->ne[1];

    cudaStream_t stream = ctx.stream();

    const int bn  = iqtc_tile_width(ne_get_rows, n_experts);
    const int ntj = (int) ((ne_get_rows + bn - 1) / bn + n_experts);

    // gate / up: one activation row per token, quantized once and scattered to its expert slots
    const bool dedup = src1->ne[1] == 1 && n_used > 1;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + bn - 1);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // routes with id < 0 get no column, which can leave tile_spec entries unwritten: zeroed entries are skipped
    CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, ntj * sizeof(ggml_cuda_mm_id_tile_spec), stream));

    const int si1 = (int) (ids->nb[1] / sizeof(int32_t));
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        (int) n_experts, (int) n_tokens, (int) n_used, (int) src1->ne[1], bn, si1,
        (int) (src1->nb[2] / src1->nb[1]), /*write_inverse =*/ dedup, stream, &ctx.pool());
    CUDA_CHECK(cudaGetLastError());

    const int64_t ne10        = src1->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> act(ctx.pool(), ne_get_rows * ne10_padded / QK8_1_MMQ * sizeof(block_q8_1_mmq));

    // IQ1_S needs the (scale, sum) activation layout, as the dp4a path does; the others only the float scale
    const ggml_type act_type = src0->type == GGML_TYPE_IQ1_S ? GGML_TYPE_IQ1_S : GGML_TYPE_IQ2_XXS;
    const float * x = (const float *) src1->data;
    const int64_t s01 = src1->nb[1] / sizeof(float);
    const int64_t s02 = src1->nb[2] / sizeof(float);
    if (dedup) {
        quantize_scatter_mmq_q8_1_cuda(x, ids_src1.get(), act.get(), act_type, ne10, s02, ne10_padded,
            n_tokens, ne_get_rows, (int) n_used, stream);
    } else {
        quantize_mmq_q8_1_cuda(x, ids_src1.get(), act.get(), act_type, ne10, s01, s02, src1->nb[3] / sizeof(float),
            ne10_padded, ne_get_rows, 1, 1, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const iqtc_args a = {
        (const char *) src0->data, act.get(), ids_dst.get(), tile_spec.get(), (float *) dst->data,
        (int) m, (int) ne_get_rows, (int) (ne10 / 32), (int64_t) src0->nb[1], (int64_t) src0->nb[2],
        (int64_t) (dst->nb[1] / sizeof(float)), ntj};

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("%s: GGML_CUDA_IQ_MOE_TC engaged (type=%s tokens=%lld n_used=%lld experts=%lld m=%lld k=%lld bn=%d)\n",
            __func__, ggml_type_name(src0->type), (long long) n_tokens, (long long) n_used, (long long) n_experts,
            (long long) m, (long long) ne10, bn);
    }

    g_iqtc_launches.fetch_add(1, std::memory_order_relaxed);

    if (bn == 64) {
        iqtc_launch_type<64>(src0->type, a, stream);
    } else {
        iqtc_launch_type<32>(src0->type, a, stream);
    }

    // routes with id < 0 got no column: zero their dst slots
    ggml_cuda_mm_ids_zero_skipped((const int32_t *) ids->data, si1, (int) n_tokens, (int) n_used, (float *) dst->data,
        dst->ne[0], dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), stream);
    return true;
}

#else

bool ggml_cuda_iq_moe_tc_wants(const ggml_tensor *) {
    return false;
}

bool ggml_cuda_iq_moe_tc_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif
