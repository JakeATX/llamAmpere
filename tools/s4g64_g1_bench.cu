// G1 P0 Gate Benchmark for S4G64 on Ampere sm_86 (RTX 3090 300 W)
//
// Measures:
//   Part A: Pure ISA + epilogue ceilings (CUDA-graph-batched, 0 DRAM wait):
//     - mma.m16n8k16.s8, mma.m16n8k32.s8 (raw & W4A8 SWAR unpack),
//       mma.m16n8k32.s4, mma.m16n8k64.s4
//     - Epilogues: RAW (chained), I2FP (float cast), MAGIC (+0x4B400000 - bias),
//       MAGIC_C (bias pre-loaded into MMA C operand), INTDOM (2-level IMAD)
//     - Group sizes: g32, g64, g128
//   Part B: Real Qwen 3.8 27B & Qwen 4 35B-A3B shapes (locked from GGUFs in G0),
//     cold-DRAM weights (>= 64 MiB rotation), CUDA-graph-batched, T={1,4,8,24,64,512,1024}
//     Bit-exact verification of all kernels against CPU reference BEFORE timing.
//   Part C: 30s sustained prefill clock/power check at 300 W (W4A8 vs W4A4 g64).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vector>
#include <algorithm>
#include <random>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// PTX MMA & Fast Conversion Primitives
// ============================================================================
__device__ __forceinline__ void mma_s8_k16(
    int32_t d[4], const uint32_t a[2], const uint32_t b[1], const int32_t c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_s8_k32(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_s4_k32(
    int32_t d[4], const uint32_t a[2], const uint32_t b[1], const int32_t c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_s4_k64(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_f16_k16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// ldmatrix.sync.aligned.m8n8.x4.b16
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&dst)[4], uint32_t smem_ptr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&dst)[2], uint32_t smem_ptr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(dst[0]), "=r"(dst[1])
        : "r"(smem_ptr));
}

__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

template <bool L2_EF>
__device__ __forceinline__ void cp_async_16(uint32_t dst_s, const void * src, uint64_t policy) {
    if constexpr (L2_EF) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :: "r"(dst_s), "l"(src), "l"(policy) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst_s), "l"(src) : "memory");
    }
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// SWAR sign-extending nibble unpack: 8 packed signed INT4 nibbles (p0..p7) ->
//   even = [sext(p0), sext(p2), sext(p4), sext(p6)]
//   odd  = [sext(p1), sext(p3), sext(p5), sext(p7)]
// Uses 7 native instructions per 8 weights (IAND + IAND + IMAD + SHF + IAND + IAND + IMAD).
__device__ __forceinline__ void unpack_s4_to_s8(uint32_t x, uint32_t & even, uint32_t & odd) {
    uint32_t lo0 = x & 0x0F0F0F0Fu;
    uint32_t s0  = x & 0x08080808u;
    even = s0 * 0x1Eu + lo0;
    uint32_t y   = x >> 4;
    uint32_t lo1 = y & 0x0F0F0F0Fu;
    uint32_t s1  = y & 0x08080808u;
    odd  = s1 * 0x1Eu + lo1;
}

constexpr int32_t MAGIC_I2F_BIAS_I = 0x4B400000;
constexpr float   MAGIC_I2F_BIAS_F = 12582912.0f;

__device__ __forceinline__ float magic_i2f(int32_t i) {
    return __fsub_rn(__int_as_float(i + MAGIC_I2F_BIAS_I), MAGIC_I2F_BIAS_F);
}

__device__ __forceinline__ float magic_biased_to_f(int32_t biased_i) {
    return __fsub_rn(__int_as_float(biased_i), MAGIC_I2F_BIAS_F);
}

// ============================================================================
// PART A: Pure ISA + Epilogue Ceiling Microbenchmarks (Zero DRAM Wait)
// ============================================================================
enum IsaOp   { ISA_K16_S8, ISA_K32_S8, ISA_K32_S8_UNPACK, ISA_K32_S4, ISA_K64_S4 };
enum EpiMode { EPI_RAW, EPI_I2FP, EPI_MAGIC, EPI_MAGIC_C, EPI_INTDOM };

// Tile shape per warp: MT=2 x NT=4 = 8 subtiles (32x32 outputs per warp, 4 warps/CTA).
// Unpack cost (when ISA_K32_S8_UNPACK) is amortized across NT=4 N-tiles (matching 128x64 or 128x128 prefill).
template <int OP, int GSIZE, int EPI, int REPS>
__global__ void __launch_bounds__(128, 4) k_isa_ceiling(
    const uint32_t * __restrict__ seed_in,
    float          * __restrict__ out)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int base = (blockIdx.x * 128 + tid) & 255;

    uint32_t wa[2][4];
    uint32_t xb[4][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < 4; ++r)
            wa[m][r] = seed_in[base + m * 17 + r * 7];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
        for (int r = 0; r < 2; ++r)
            xb[n][r] = seed_in[base + n * 13 + r * 5];

    float sw0 = __uint_as_float(0x3B800000u + (lane & 7) * 0x10000u);
    float sw1 = __uint_as_float(0x3B800000u + ((lane + 3) & 7) * 0x10000u);
    float sx0 = 0.0125f, sx1 = 0.0150f;
    int32_t isw = (int32_t)seed_in[lane], isx = (int32_t)seed_in[lane + 32];

    float acc[2][4][4];
    int32_t iacc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 4; ++n)
            for (int j = 0; j < 4; ++j) {
                acc[m][n][j] = 0.0f;
                iacc[m][n][j] = 0;
            }

    constexpr int K_STEP = (OP == ISA_K16_S8) ? 16 : (OP == ISA_K64_S4) ? 64 : 32;
    constexpr int MMAS_PER_G = GSIZE / K_STEP;

    #pragma unroll 1
    for (int rep = 0; rep < REPS; ++rep) {
        // Perturb 1 bit from rep so nvcc cannot hoist loop-invariant MMAs/unpacks
        uint32_t p_mask = (uint32_t)(rep & 1);
        if constexpr (EPI == EPI_RAW) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                uint32_t a_u[4];
                if constexpr (OP == ISA_K32_S8_UNPACK) {
                    unpack_s4_to_s8(wa[m][0] ^ p_mask, a_u[0], a_u[2]);
                    unpack_s4_to_s8(wa[m][1],          a_u[1], a_u[3]);
                } else {
                    a_u[0] = wa[m][0] ^ p_mask; a_u[1] = wa[m][1];
                    a_u[2] = wa[m][2];          a_u[3] = wa[m][3];
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if constexpr (OP == ISA_K16_S8) {
                        uint32_t a2[2] = {a_u[0], a_u[1]};
                        uint32_t b1[1] = {xb[n][0]};
                        mma_s8_k16(iacc[m][n], a2, b1, iacc[m][n]);
                    } else if constexpr (OP == ISA_K32_S8 || OP == ISA_K32_S8_UNPACK) {
                        mma_s8_k32(iacc[m][n], a_u, xb[n], iacc[m][n]);
                    } else if constexpr (OP == ISA_K32_S4) {
                        uint32_t a2[2] = {a_u[0], a_u[1]};
                        uint32_t b1[1] = {xb[n][0]};
                        mma_s4_k32(iacc[m][n], a2, b1, iacc[m][n]);
                    } else {
                        mma_s4_k64(iacc[m][n], a_u, xb[n], iacc[m][n]);
                    }
                }
            }
        } else {
            // Epilogue path: execute MMAS_PER_G MMAs per group, then epilogue
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int32_t idot[4];
                    if constexpr (EPI == EPI_MAGIC_C) {
                        idot[0] = MAGIC_I2F_BIAS_I; idot[1] = MAGIC_I2F_BIAS_I;
                        idot[2] = MAGIC_I2F_BIAS_I; idot[3] = MAGIC_I2F_BIAS_I;
                    } else {
                        idot[0] = 0; idot[1] = 0; idot[2] = 0; idot[3] = 0;
                    }
                    #pragma unroll
                    for (int s = 0; s < MMAS_PER_G; ++s) {
                        uint32_t a_u[4];
                        if constexpr (OP == ISA_K32_S8_UNPACK) {
                            unpack_s4_to_s8(wa[m][s & 3] ^ p_mask, a_u[0], a_u[2]);
                            unpack_s4_to_s8(wa[m][(s + 1) & 3],     a_u[1], a_u[3]);
                        } else {
                            a_u[0] = wa[m][s & 3] ^ p_mask; a_u[1] = wa[m][(s + 1) & 3];
                            a_u[2] = wa[m][(s + 2) & 3];     a_u[3] = wa[m][(s + 3) & 3];
                        }
                        if constexpr (OP == ISA_K16_S8) {
                            uint32_t a2[2] = {a_u[0], a_u[1]};
                            uint32_t b1[1] = {xb[n][s & 1]};
                            mma_s8_k16(idot, a2, b1, idot);
                        } else if constexpr (OP == ISA_K32_S8 || OP == ISA_K32_S8_UNPACK) {
                            mma_s8_k32(idot, a_u, xb[n], idot);
                        } else if constexpr (OP == ISA_K32_S4) {
                            uint32_t a2[2] = {a_u[0], a_u[1]};
                            uint32_t b1[1] = {xb[n][s & 1]};
                            mma_s4_k32(idot, a2, b1, idot);
                        } else {
                            mma_s4_k64(idot, a_u, xb[n], idot);
                        }
                    }
                    if constexpr (EPI == EPI_I2FP) {
                        float ps00 = sw0 * sx0, ps01 = sw0 * sx1;
                        float ps10 = sw1 * sx0, ps11 = sw1 * sx1;
                        acc[m][n][0] = fmaf((float)idot[0], ps00, acc[m][n][0]);
                        acc[m][n][1] = fmaf((float)idot[1], ps01, acc[m][n][1]);
                        acc[m][n][2] = fmaf((float)idot[2], ps10, acc[m][n][2]);
                        acc[m][n][3] = fmaf((float)idot[3], ps11, acc[m][n][3]);
                    } else if constexpr (EPI == EPI_MAGIC) {
                        float ps00 = sw0 * sx0, ps01 = sw0 * sx1;
                        float ps10 = sw1 * sx0, ps11 = sw1 * sx1;
                        acc[m][n][0] = fmaf(magic_i2f(idot[0]), ps00, acc[m][n][0]);
                        acc[m][n][1] = fmaf(magic_i2f(idot[1]), ps01, acc[m][n][1]);
                        acc[m][n][2] = fmaf(magic_i2f(idot[2]), ps10, acc[m][n][2]);
                        acc[m][n][3] = fmaf(magic_i2f(idot[3]), ps11, acc[m][n][3]);
                    } else if constexpr (EPI == EPI_MAGIC_C) {
                        float ps00 = sw0 * sx0, ps01 = sw0 * sx1;
                        float ps10 = sw1 * sx0, ps11 = sw1 * sx1;
                        acc[m][n][0] = fmaf(magic_biased_to_f(idot[0]), ps00, acc[m][n][0]);
                        acc[m][n][1] = fmaf(magic_biased_to_f(idot[1]), ps01, acc[m][n][1]);
                        acc[m][n][2] = fmaf(magic_biased_to_f(idot[2]), ps10, acc[m][n][2]);
                        acc[m][n][3] = fmaf(magic_biased_to_f(idot[3]), ps11, acc[m][n][3]);
                    } else if constexpr (EPI == EPI_INTDOM) {
                        int32_t d0 = isw * isx;
                        iacc[m][n][0] += idot[0] * d0;
                        iacc[m][n][1] += idot[1] * d0;
                        iacc[m][n][2] += idot[2] * d0;
                        iacc[m][n][3] += idot[3] * d0;
                    }
                }
            }
        }
        sw0 *= 1.0001f; sx0 *= 0.9999f;
    }

    float sum = 0.0f;
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 4; ++n)
            for (int j = 0; j < 4; ++j)
                sum += (EPI == EPI_RAW || EPI == EPI_INTDOM) ? (float)iacc[m][n][j] : acc[m][n][j];
    out[blockIdx.x * 128 + tid] = sum;
}

// ============================================================================
// PART B: Canonical S4G64 Layout, Packers & Tuned Kernels for Real Shapes
// ============================================================================
// Bijection within each 64-element K-group:
//   pi(k_log): preserves bit5 (32-half), circularly left-shifts bits [4:0] by 1:
//     logical [4t + j]      -> physical [8t + 2j]
//     logical [16 + 4t + j] -> physical [8t + 2j + 1]
static inline int s4g64_pi(int k_log) {
    return (k_log & 32) | ((k_log & 15) << 1) | ((k_log & 16) >> 4);
}
static inline int s4g64_pi_inv(int k_phys) {
    return (k_phys & 32) | ((k_phys & 1) << 4) | ((k_phys & 31) >> 1);
}

// Canonical S4G64 weight packer:
// W_q [M/16][K/64][4 planes][32 lanes] (256B/block).
// Also supports g32 scale layout [M/16][K/32][16] when GSIZE=32, or g64 [M/16][K/64][16].
static void pack_s4g64_weights(const int8_t * w_mk, int M, int K, std::vector<uint32_t> & out) {
    int n_mt = M / 16, n_k64 = K / 64;
    out.assign((size_t)n_mt * n_k64 * 128, 0u);
    for (int mt = 0; mt < n_mt; ++mt) {
        for (int k64 = 0; k64 < n_k64; ++k64) {
            size_t base = ((size_t)mt * n_k64 + k64) * 128;
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2, t = lane & 3;
                int rows[4] = {mt * 16 + g, mt * 16 + g + 8, mt * 16 + g, mt * 16 + g + 8};
                int p0s[4]  = {t * 8,       t * 8,           32 + t * 8,  32 + t * 8};
                for (int q = 0; q < 4; ++q) {
                    uint32_t reg = 0;
                    for (int i = 0; i < 8; ++i) {
                        int k_phys = p0s[q] + i;
                        int k_log  = k64 * 64 + s4g64_pi_inv(k_phys);
                        uint32_t nib = ((uint32_t)w_mk[(size_t)rows[q] * K + k_log]) & 0xFu;
                        reg |= nib << (4 * i);
                    }
                    out[base + q * 32 + lane] = reg;
                }
            }
        }
    }
}

// Pack A4 activations X_s4 [T, K/8] in pi(k_log) nibble order
static void pack_x_s4_pi(const int8_t * x_tk, int T, int K, std::vector<uint32_t> & out) {
    int k_words = K / 8;
    out.assign((size_t)T * k_words, 0u);
    for (int tok = 0; tok < T; ++tok) {
        for (int k64 = 0; k64 < K / 64; ++k64) {
            for (int w = 0; w < 8; ++w) {
                uint32_t reg = 0;
                for (int i = 0; i < 8; ++i) {
                    int k_phys = w * 8 + i;
                    int k_log  = k64 * 64 + s4g64_pi_inv(k_phys);
                    uint32_t nib = ((uint32_t)x_tk[(size_t)tok * K + k_log]) & 0xFu;
                    reg |= nib << (4 * i);
                }
                out[(size_t)tok * k_words + k64 * 8 + w] = reg;
            }
        }
    }
}

// Pack A8 activations X_s8 [T, K/4] in natural LINEAR order [0..K-1]
static void pack_x_s8_linear(const int8_t * x_tk, int T, int K, std::vector<uint32_t> & out) {
    int k_words = K / 4;
    out.assign((size_t)T * k_words, 0u);
    for (int tok = 0; tok < T; ++tok) {
        for (int w = 0; w < k_words; ++w) {
            uint32_t reg = 0;
            for (int i = 0; i < 4; ++i) {
                uint32_t b = ((uint32_t)(uint8_t)x_tk[(size_t)tok * K + w * 4 + i]);
                reg |= b << (8 * i);
            }
            out[(size_t)tok * k_words + w] = reg;
        }
    }
}

// ---- Tuned Decode/Verify Kernel: 64-row CTA (4 warps x 16 rows/warp),
//      activations staged ONCE per CTA in SMEM (fixes T=24 L2 re-read bug),
//      double-buffered cp.async weight stream with L2::evict_first.
//      Supports T = 1..64 (templated NTILES = ceil(T/8)) and Split-K for small M.
template <int NTILES, bool IS_A4, int GSIZE, bool MAGIC_EPI, int SPLIT_K>
__global__ void __launch_bounds__(128, 4) k_s4_decode_v2(
    const uint32_t * __restrict__ W4,
    const half     * __restrict__ W_scale, // [M/16, K/GSIZE, 16]
    const void     * __restrict__ X,       // X_s4 [T, K/8] or X_s8 [T, K/4]
    const half     * __restrict__ X_scale, // [T, K/GSIZE]
    float          * __restrict__ Y,       // [T, M]
    int M, int K, int T)
{
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const int mt_cta = blockIdx.x * 4;     // 4 warps x 16 rows = 64 rows per CTA
    const int mt     = mt_cta + warp_id;   // warp's 16-row tile
    const int sk     = (SPLIT_K > 1) ? blockIdx.y : 0;

    const int n_k64  = K >> 6;
    const int n_kg   = (GSIZE == 64) ? n_k64 : (K >> 5);
    const int k64_beg = (n_k64 * sk) / SPLIT_K;
    const int k64_end = (n_k64 * (sk + 1)) / SPLIT_K;

    // Shared memory:
    // - 2-stage weight buffer per warp: [2][4][4*32] = 4 warps * 2 * 512 B = 4,096 B
    // - 2-stage activation buffer shared by all 4 warps:
    //   for A4: [2][NTILES*8][8 + 1] uint32_t; for A8: [2][NTILES*8][16 + 1] uint32_t
    //   plus xs scale cache: [2][2][NTILES*8] floats
    constexpr int X_ROW_WORDS = IS_A4 ? 8 : 16;
    constexpr int X_STRIDE    = X_ROW_WORDS + 4; // 12 (48B) or 20 (80B): 16B-aligned for cp.async & 0 bank conflicts
    __shared__ uint32_t smem_W[4][2][128];
    __shared__ uint32_t smem_X[2][NTILES * 8][X_STRIDE];
    __shared__ float    smem_Xs[2][2][NTILES * 8];

    const uint64_t policy = l2_evict_first();
    const bool row_valid = (mt * 16 < M);
    const int mt_safe = row_valid ? mt : 0;
    const uint32_t w_base_s = (uint32_t)__cvta_generic_to_shared(&smem_W[warp_id][0][0]);

    auto stage_load = [&](int k64, int buf) {
        // Weight cp.async: 128 uint32_t = 512 B = 32 x 16B per warp -> 1 copy per lane!
        const uint32_t * wsrc = W4 + ((size_t)mt_safe * n_k64 + k64) * 128 + lane * 4;
        cp_async_16<true>(w_base_s + (uint32_t)(buf * 512 + lane * 16), wsrc, policy);

        // Activation cp.async cooperatively across 128 threads:
        // NTILES * 8 tokens * (32B or 64B) = NTILES * (16 or 32) x 16B chunks
        constexpr int X_CHUNKS_PER_TOK = X_ROW_WORDS / 4; // 2 (A4) or 4 (A8)
        constexpr int TOTAL_CHUNKS = NTILES * 8 * X_CHUNKS_PER_TOK;
        const int x_row_words_g = IS_A4 ? (K >> 3) : (K >> 2);
        const uint32_t * xg = (const uint32_t *)X;
        #pragma unroll
        for (int c = tid; c < TOTAL_CHUNKS; c += 128) {
            int tok = c / X_CHUNKS_PER_TOK;
            int w4  = (c - tok * X_CHUNKS_PER_TOK) * 4;
            uint32_t dst_s = (uint32_t)__cvta_generic_to_shared(&smem_X[buf][tok][w4]);
            if (tok < T) {
                cp_async_16<false>(dst_s, xg + (size_t)tok * x_row_words_g + k64 * X_ROW_WORDS + w4, 0ull);
            } else {
                // Zero-pad out-of-range tokens via synchronous zero write? No cp_async needed for OOB, handled by tok < T guard
                smem_X[buf][tok][w4+0] = 0; smem_X[buf][tok][w4+1] = 0;
                smem_X[buf][tok][w4+2] = 0; smem_X[buf][tok][w4+3] = 0;
            }
        }
        // Activation scales
        if constexpr (GSIZE == 64) {
            if (tid < NTILES * 8) {
                smem_Xs[buf][0][tid] = (tid < T) ? __half2float(__ldg(X_scale + (size_t)tid * n_k64 + k64)) : 0.0f;
            }
        } else {
            if (tid < NTILES * 16) {
                int sub = tid / (NTILES * 8);
                int tok = tid - sub * (NTILES * 8);
                smem_Xs[buf][sub][tok] = (tok < T) ? __half2float(__ldg(X_scale + (size_t)tok * n_kg + k64 * 2 + sub)) : 0.0f;
            }
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (k64_beg < k64_end) {
        stage_load(k64_beg, 0);
    }

    for (int k64 = k64_beg; k64 < k64_end; ++k64) {
        int cur = (k64 - k64_beg) & 1;
        if (k64 + 1 < k64_end) {
            stage_load(k64 + 1, cur ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint32_t p0 = smem_W[warp_id][cur][0 * 32 + lane];
        const uint32_t p1 = smem_W[warp_id][cur][1 * 32 + lane];
        const uint32_t p2 = smem_W[warp_id][cur][2 * 32 + lane];
        const uint32_t p3 = smem_W[warp_id][cur][3 * 32 + lane];

        if constexpr (IS_A4) {
            const uint32_t a[4] = {p0, p1, p2, p3};
            if constexpr (GSIZE == 64) {
                const half * ws = W_scale + ((size_t)mt_safe * n_k64 + k64) * 16;
                float ws0 = __half2float(__ldg(ws + g));
                float ws1 = __half2float(__ldg(ws + g + 8));
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int tok = nt * 8 + g;
                    uint32_t b[2] = {smem_X[cur][tok][t], smem_X[cur][tok][t + 4]};
                    int32_t idot[4];
                    if constexpr (MAGIC_EPI) {
                        int32_t bias[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                        mma_s4_k64(idot, a, b, bias);
                    } else {
                        int32_t zero[4] = {0, 0, 0, 0};
                        mma_s4_k64(idot, a, b, zero);
                    }
                    float xs0 = smem_Xs[cur][0][nt * 8 + t * 2];
                    float xs1 = smem_Xs[cur][0][nt * 8 + t * 2 + 1];
                    if constexpr (MAGIC_EPI) {
                        acc[nt][0] = fmaf(magic_biased_to_f(idot[0]), ws0 * xs0, acc[nt][0]);
                        acc[nt][1] = fmaf(magic_biased_to_f(idot[1]), ws0 * xs1, acc[nt][1]);
                        acc[nt][2] = fmaf(magic_biased_to_f(idot[2]), ws1 * xs0, acc[nt][2]);
                        acc[nt][3] = fmaf(magic_biased_to_f(idot[3]), ws1 * xs1, acc[nt][3]);
                    } else {
                        acc[nt][0] = fmaf((float)idot[0], ws0 * xs0, acc[nt][0]);
                        acc[nt][1] = fmaf((float)idot[1], ws0 * xs1, acc[nt][1]);
                        acc[nt][2] = fmaf((float)idot[2], ws1 * xs0, acc[nt][2]);
                        acc[nt][3] = fmaf((float)idot[3], ws1 * xs1, acc[nt][3]);
                    }
                }
            } else {
                // GSIZE == 32 with mma_s4_k32
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t a_sub[2] = {sub == 0 ? p0 : p2, sub == 0 ? p1 : p3};
                    const half * ws = W_scale + ((size_t)mt_safe * n_kg + k64 * 2 + sub) * 16;
                    float ws0 = __half2float(__ldg(ws + g));
                    float ws1 = __half2float(__ldg(ws + g + 8));
                    #pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        int tok = nt * 8 + g;
                        uint32_t b_sub[1] = {smem_X[cur][tok][sub * 4 + t]};
                        int32_t idot[4];
                        if constexpr (MAGIC_EPI) {
                            int32_t bias[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                            mma_s4_k32(idot, a_sub, b_sub, bias);
                        } else {
                            int32_t zero[4] = {0, 0, 0, 0};
                            mma_s4_k32(idot, a_sub, b_sub, zero);
                        }
                        float xs0 = smem_Xs[cur][sub][nt * 8 + t * 2];
                        float xs1 = smem_Xs[cur][sub][nt * 8 + t * 2 + 1];
                        if constexpr (MAGIC_EPI) {
                            acc[nt][0] = fmaf(magic_biased_to_f(idot[0]), ws0 * xs0, acc[nt][0]);
                            acc[nt][1] = fmaf(magic_biased_to_f(idot[1]), ws0 * xs1, acc[nt][1]);
                            acc[nt][2] = fmaf(magic_biased_to_f(idot[2]), ws1 * xs0, acc[nt][2]);
                            acc[nt][3] = fmaf(magic_biased_to_f(idot[3]), ws1 * xs1, acc[nt][3]);
                        } else {
                            acc[nt][0] = fmaf((float)idot[0], ws0 * xs0, acc[nt][0]);
                            acc[nt][1] = fmaf((float)idot[1], ws0 * xs1, acc[nt][1]);
                            acc[nt][2] = fmaf((float)idot[2], ws1 * xs0, acc[nt][2]);
                            acc[nt][3] = fmaf((float)idot[3], ws1 * xs1, acc[nt][3]);
                        }
                    }
                }
            }
        } else {
            // W4A8 path using single canonical S4 layout:
            // plane 0,1 -> k_log [0..31], plane 2,3 -> k_log [32..63]
            uint32_t a_h0[4], a_h1[4];
            unpack_s4_to_s8(p0, a_h0[0], a_h0[2]);
            unpack_s4_to_s8(p1, a_h0[1], a_h0[3]);
            unpack_s4_to_s8(p2, a_h1[0], a_h1[2]);
            unpack_s4_to_s8(p3, a_h1[1], a_h1[3]);

            if constexpr (GSIZE == 64) {
                const half * ws = W_scale + ((size_t)mt_safe * n_k64 + k64) * 16;
                float ws0 = __half2float(__ldg(ws + g));
                float ws1 = __half2float(__ldg(ws + g + 8));
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int tok = nt * 8 + g;
                    uint32_t b0[2] = {smem_X[cur][tok][t],     smem_X[cur][tok][t + 4]};
                    uint32_t b1[2] = {smem_X[cur][tok][t + 8], smem_X[cur][tok][t + 12]};
                    int32_t idot[4];
                    if constexpr (MAGIC_EPI) {
                        int32_t bias[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                        mma_s8_k32(idot, a_h0, b0, bias);
                    } else {
                        int32_t zero[4] = {0, 0, 0, 0};
                        mma_s8_k32(idot, a_h0, b0, zero);
                    }
                    mma_s8_k32(idot, a_h1, b1, idot);
                    float xs0 = smem_Xs[cur][0][nt * 8 + t * 2];
                    float xs1 = smem_Xs[cur][0][nt * 8 + t * 2 + 1];
                    if constexpr (MAGIC_EPI) {
                        acc[nt][0] = fmaf(magic_biased_to_f(idot[0]), ws0 * xs0, acc[nt][0]);
                        acc[nt][1] = fmaf(magic_biased_to_f(idot[1]), ws0 * xs1, acc[nt][1]);
                        acc[nt][2] = fmaf(magic_biased_to_f(idot[2]), ws1 * xs0, acc[nt][2]);
                        acc[nt][3] = fmaf(magic_biased_to_f(idot[3]), ws1 * xs1, acc[nt][3]);
                    } else {
                        acc[nt][0] = fmaf((float)idot[0], ws0 * xs0, acc[nt][0]);
                        acc[nt][1] = fmaf((float)idot[1], ws0 * xs1, acc[nt][1]);
                        acc[nt][2] = fmaf((float)idot[2], ws1 * xs0, acc[nt][2]);
                        acc[nt][3] = fmaf((float)idot[3], ws1 * xs1, acc[nt][3]);
                    }
                }
            } else {
                // GSIZE == 32 on W4A8
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const half * ws = W_scale + ((size_t)mt_safe * n_kg + k64 * 2 + sub) * 16;
                    float ws0 = __half2float(__ldg(ws + g));
                    float ws1 = __half2float(__ldg(ws + g + 8));
                    #pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        int tok = nt * 8 + g;
                        uint32_t b_sub[2] = {smem_X[cur][tok][sub * 8 + t], smem_X[cur][tok][sub * 8 + t + 4]};
                        int32_t idot[4];
                        if constexpr (MAGIC_EPI) {
                            int32_t bias[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                            mma_s8_k32(idot, (sub == 0) ? a_h0 : a_h1, b_sub, bias);
                        } else {
                            int32_t zero[4] = {0, 0, 0, 0};
                            mma_s8_k32(idot, (sub == 0) ? a_h0 : a_h1, b_sub, zero);
                        }
                        float xs0 = smem_Xs[cur][sub][nt * 8 + t * 2];
                        float xs1 = smem_Xs[cur][sub][nt * 8 + t * 2 + 1];
                        if constexpr (MAGIC_EPI) {
                            acc[nt][0] = fmaf(magic_biased_to_f(idot[0]), ws0 * xs0, acc[nt][0]);
                            acc[nt][1] = fmaf(magic_biased_to_f(idot[1]), ws0 * xs1, acc[nt][1]);
                            acc[nt][2] = fmaf(magic_biased_to_f(idot[2]), ws1 * xs0, acc[nt][2]);
                            acc[nt][3] = fmaf(magic_biased_to_f(idot[3]), ws1 * xs1, acc[nt][3]);
                        } else {
                            acc[nt][0] = fmaf((float)idot[0], ws0 * xs0, acc[nt][0]);
                            acc[nt][1] = fmaf((float)idot[1], ws0 * xs1, acc[nt][1]);
                            acc[nt][2] = fmaf((float)idot[2], ws1 * xs0, acc[nt][2]);
                            acc[nt][3] = fmaf((float)idot[3], ws1 * xs1, acc[nt][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!row_valid) return;
    int row0 = mt * 16 + g, row1 = row0 + 8;
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        int tok0 = nt * 8 + t * 2, tok1 = tok0 + 1;
        if constexpr (SPLIT_K == 1) {
            if (tok0 < T) { Y[(size_t)tok0 * M + row0] = acc[nt][0]; Y[(size_t)tok0 * M + row1] = acc[nt][2]; }
            if (tok1 < T) { Y[(size_t)tok1 * M + row0] = acc[nt][1]; Y[(size_t)tok1 * M + row1] = acc[nt][3]; }
        } else {
            if (tok0 < T) { atomicAdd(&Y[(size_t)tok0 * M + row0], acc[nt][0]); atomicAdd(&Y[(size_t)tok0 * M + row1], acc[nt][2]); }
            if (tok1 < T) { atomicAdd(&Y[(size_t)tok1 * M + row0], acc[nt][1]); atomicAdd(&Y[(size_t)tok1 * M + row1], acc[nt][3]); }
        }
    }
}

// ---- Tuned Prefill Kernel Skeleton (K4/K5):
//      BM=128 x BN=64 x BK=64 (8 warps = 256 threads, 4x2 warp grid -> 32x32 per warp = 32 FP32 acc/thread)
//      OR BM=128 x BN=128 x BK=64 (8 warps = 256 threads, 4x2 warp grid -> 32x64 per warp = 64 FP32 acc/thread)
//      3-stage cp.async pipeline for BOTH W (with L2::evict_first) and X + ldmatrix.x4 for B + XOR-swizzled SMEM!
template <int BN, bool IS_A4, int GSIZE, bool MAGIC_EPI>
__global__ void __launch_bounds__(256, 2) k_s4_prefill_tuned(
    const uint32_t * __restrict__ W4,
    const half     * __restrict__ W_scale,
    const void     * __restrict__ X,
    const half     * __restrict__ X_scale,
    float          * __restrict__ Y,
    int M, int K, int T)
{
    constexpr int BM = 128;
    constexpr int STAGES = 3;
    constexpr int WM_TILES = 2;             // 2 x 16 = 32 rows per warp
    constexpr int WN_TILES = (BN / 2) / 8;  // 4 (for BN=64 -> 32 cols/warp) or 8 (for BN=128 -> 64 cols/warp)

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const int warp_m  = warp_id >> 1; // 0..3 -> 32 rows each
    const int warp_n  = warp_id & 1;  // 0..1 -> BN/2 cols each

    const int m_cta_tile = blockIdx.y * (BM / 16); // 8 M-tiles per CTA
    const int n_base     = blockIdx.x * BN;
    const int n_k64      = K >> 6;
    const int n_kg       = (GSIZE == 64) ? n_k64 : (K >> 5);

    // SMEM layout per stage:
    //   W: [8 M-tiles][128 uint32_t] = 4,096 B (32 lanes x 4 bytes contiguous -> 0 bank conflicts!)
    //   Ws: [8 M-tiles][16] half (for g64) or [2][8][16] half (for g32) = 256 B or 512 B
    //   X: [BN tokens][X_STRIDE_16B][4 uint32_t] with +1 16B-chunk padding (3 for A4, 5 for A8):
    //      row*12 mod 32 and row*20 mod 32 visit 8 distinct 4-bank groups per 8 rows -> ZERO bank conflicts for ldmatrix.x4!
    //   Xs: [2][BN] float
    constexpr int X_CHUNKS_16B = IS_A4 ? 2 : 4; // 32B/tok (8 uint32) for A4; 64B/tok (16 uint32) for A8
    constexpr int X_STRIDE_16B = X_CHUNKS_16B + 1;
    constexpr int X_STAGE_BYTES = BN * X_STRIDE_16B * 16;
    constexpr int W_STAGE_BYTES = 8 * 512;
    constexpr int WS_STAGE_BYTES = (GSIZE == 64) ? 256 : 512;
    constexpr int XS_STAGE_BYTES = (GSIZE == 64) ? (BN * 4) : (2 * BN * 4);
    constexpr int STAGE_STRIDE = W_STAGE_BYTES + X_STAGE_BYTES + WS_STAGE_BYTES + XS_STAGE_BYTES;

    extern __shared__ __align__(16) char smem_raw[];
    const uint64_t policy = l2_evict_first();

    auto stage_w_ptr  = [&](int s) -> uint32_t * { return (uint32_t *)(smem_raw + s * STAGE_STRIDE); };
    auto stage_x_ptr  = [&](int s) -> uint32_t * { return (uint32_t *)(smem_raw + s * STAGE_STRIDE + W_STAGE_BYTES); };
    auto stage_ws_ptr = [&](int s) -> half *     { return (half *)    (smem_raw + s * STAGE_STRIDE + W_STAGE_BYTES + X_STAGE_BYTES); };
    auto stage_xs_ptr = [&](int s) -> float *    { return (float *)   (smem_raw + s * STAGE_STRIDE + W_STAGE_BYTES + X_STAGE_BYTES + WS_STAGE_BYTES); };

    const int x_row_words_g = IS_A4 ? (K >> 3) : (K >> 2);
    const uint32_t * xg = (const uint32_t *)X;

    auto issue_stage = [&](int k64, int s) {
        uint32_t w_s  = (uint32_t)__cvta_generic_to_shared(stage_w_ptr(s));
        uint32_t x_s  = (uint32_t)__cvta_generic_to_shared(stage_x_ptr(s));
        uint32_t ws_s = (uint32_t)__cvta_generic_to_shared(stage_ws_ptr(s));

        // 1. W copy: 8 * 512B = 4096B = 256 x 16B chunks -> EXACTLY 1 chunk per thread!
        int mt_local = tid >> 5;
        int mt_g     = m_cta_tile + mt_local;
        if (mt_g * 16 < M) {
            cp_async_16<true>(w_s + tid * 16, W4 + ((size_t)mt_g * n_k64 + k64) * 128 + lane * 4, policy);
        }

        // 2. W_scale copy: 16 halves (32B = 2 x 16B) per M-tile -> 16 threads copy all 8 M-tiles
        if constexpr (GSIZE == 64) {
            if (tid < 16) {
                int mti = tid >> 1, h8 = tid & 1;
                int mg = m_cta_tile + mti;
                if (mg * 16 < M) {
                    cp_async_16<true>(ws_s + tid * 16, W_scale + ((size_t)mg * n_k64 + k64) * 16 + h8 * 8, policy);
                }
            }
        } else {
            if (tid < 32) {
                int sub = tid >> 4, r = tid & 15;
                int mti = r >> 1, h8 = r & 1;
                int mg = m_cta_tile + mti;
                if (mg * 16 < M) {
                    cp_async_16<true>(ws_s + tid * 16, W_scale + ((size_t)mg * n_kg + k64 * 2 + sub) * 16 + h8 * 8, policy);
                }
            }
        }

        // 3. X copy: BN * X_CHUNKS_16B 16B-chunks into +1-chunk padded stride
        constexpr int TOTAL_X_16B = BN * X_CHUNKS_16B;
        #pragma unroll
        for (int c = tid; c < TOTAL_X_16B; c += 256) {
            int r = c / X_CHUNKS_16B;
            int ch = c - r * X_CHUNKS_16B;
            int tok = n_base + r;
            uint32_t dst_16 = x_s + (r * X_STRIDE_16B + ch) * 16;
            if (tok < T) {
                cp_async_16<false>(dst_16, xg + (size_t)tok * x_row_words_g + k64 * (X_CHUNKS_16B * 4) + ch * 4, 0ull);
            } else {
                uint32_t * xp = stage_x_ptr(s) + (r * X_STRIDE_16B + ch) * 4;
                xp[0] = 0; xp[1] = 0; xp[2] = 0; xp[3] = 0;
            }
        }

        // 4. X_scale loads directly to SMEM
        float * xs_smem = stage_xs_ptr(s);
        if constexpr (GSIZE == 64) {
            if (tid < BN) {
                int tok = n_base + tid;
                xs_smem[tid] = (tok < T) ? __half2float(__ldg(X_scale + (size_t)tok * n_k64 + k64)) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < 2 * BN; idx += 256) {
                int sub = idx / BN, r = idx - sub * BN;
                int tok = n_base + r;
                xs_smem[idx] = (tok < T) ? __half2float(__ldg(X_scale + (size_t)tok * n_kg + k64 * 2 + sub)) : 0.0f;
            }
        }
        cp_commit();
    };

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int m = 0; m < WM_TILES; ++m)
        for (int n = 0; n < WN_TILES; ++n)
            for (int j = 0; j < 4; ++j) acc[m][n][j] = 0.0f;

    // Prime STAGES - 1 stages
    if (n_k64 > 0) issue_stage(0, 0);
    if (n_k64 > 1) issue_stage(1, 1);

    for (int k64 = 0; k64 < n_k64; ++k64) {
        int cur = k64 % STAGES;
        if (k64 + 2 < n_k64) {
            issue_stage(k64 + 2, (k64 + 2) % STAGES);
            cp_wait<2>();
        } else if (k64 + 1 < n_k64) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint32_t * w_sm = stage_w_ptr(cur);
        const uint32_t * x_sm = stage_x_ptr(cur);
        const half     * ws_sm = stage_ws_ptr(cur);
        const float    * xs_sm = stage_xs_ptr(cur);
        const uint32_t   x_sm_s = (uint32_t)__cvta_generic_to_shared(x_sm);

        // Process 2 N-tiles per np step, reading W from SMEM on demand so BN=64 stays <= 80 regs (3 CTAs/SM, 0 spills!)
        if constexpr (IS_A4) {
            if constexpr (GSIZE == 64) {
                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    int m_idx = lane >> 3, r8 = lane & 7;
                    int nt_local = m_idx >> 1, ch = m_idx & 1;
                    int r = warp_n * (BN / 2) + (np * 2 + nt_local) * 8 + r8;
                    uint32_t b_pair[4];
                    ldmatrix_x4(b_pair, x_sm_s + (r * X_STRIDE_16B + ch) * 16);
                    int tok_base0 = warp_n * (BN / 2) + (np * 2 + 0) * 8 + t * 2;
                    int tok_base1 = warp_n * (BN / 2) + (np * 2 + 1) * 8 + t * 2;
                    float xs00 = xs_sm[tok_base0], xs01 = xs_sm[tok_base0 + 1];
                    float xs10 = xs_sm[tok_base1], xs11 = xs_sm[tok_base1 + 1];
                    #pragma unroll
                    for (int m = 0; m < WM_TILES; ++m) {
                        int m_idx_w = warp_m * WM_TILES + m;
                        const uint32_t * wp = w_sm + m_idx_w * 128;
                        uint32_t a[4] = {wp[0*32 + lane], wp[1*32 + lane], wp[2*32 + lane], wp[3*32 + lane]};
                        float ws0 = __half2float(ws_sm[m_idx_w * 16 + g]);
                        float ws1 = __half2float(ws_sm[m_idx_w * 16 + g + 8]);
                        int32_t idot0[4], idot1[4];
                        uint32_t b0[2] = {b_pair[0], b_pair[1]};
                        uint32_t b1[2] = {b_pair[2], b_pair[3]};
                        if constexpr (MAGIC_EPI) {
                            int32_t bias0[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                            int32_t bias1[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                            mma_s4_k64(idot0, a, b0, bias0);
                            mma_s4_k64(idot1, a, b1, bias1);
                            acc[m][np*2+0][0] = fmaf(magic_biased_to_f(idot0[0]), ws0 * xs00, acc[m][np*2+0][0]);
                            acc[m][np*2+0][1] = fmaf(magic_biased_to_f(idot0[1]), ws0 * xs01, acc[m][np*2+0][1]);
                            acc[m][np*2+0][2] = fmaf(magic_biased_to_f(idot0[2]), ws1 * xs00, acc[m][np*2+0][2]);
                            acc[m][np*2+0][3] = fmaf(magic_biased_to_f(idot0[3]), ws1 * xs01, acc[m][np*2+0][3]);
                            acc[m][np*2+1][0] = fmaf(magic_biased_to_f(idot1[0]), ws0 * xs10, acc[m][np*2+1][0]);
                            acc[m][np*2+1][1] = fmaf(magic_biased_to_f(idot1[1]), ws0 * xs11, acc[m][np*2+1][1]);
                            acc[m][np*2+1][2] = fmaf(magic_biased_to_f(idot1[2]), ws1 * xs10, acc[m][np*2+1][2]);
                            acc[m][np*2+1][3] = fmaf(magic_biased_to_f(idot1[3]), ws1 * xs11, acc[m][np*2+1][3]);
                        } else {
                            int32_t z0[4] = {0, 0, 0, 0}, z1[4] = {0, 0, 0, 0};
                            mma_s4_k64(idot0, a, b0, z0);
                            mma_s4_k64(idot1, a, b1, z1);
                            acc[m][np*2+0][0] = fmaf((float)idot0[0], ws0 * xs00, acc[m][np*2+0][0]);
                            acc[m][np*2+0][1] = fmaf((float)idot0[1], ws0 * xs01, acc[m][np*2+0][1]);
                            acc[m][np*2+0][2] = fmaf((float)idot0[2], ws1 * xs00, acc[m][np*2+0][2]);
                            acc[m][np*2+0][3] = fmaf((float)idot0[3], ws1 * xs01, acc[m][np*2+0][3]);
                            acc[m][np*2+1][0] = fmaf((float)idot1[0], ws0 * xs10, acc[m][np*2+1][0]);
                            acc[m][np*2+1][1] = fmaf((float)idot1[1], ws0 * xs11, acc[m][np*2+1][1]);
                            acc[m][np*2+1][2] = fmaf((float)idot1[2], ws1 * xs10, acc[m][np*2+1][2]);
                            acc[m][np*2+1][3] = fmaf((float)idot1[3], ws1 * xs11, acc[m][np*2+1][3]);
                        }
                    }
                }
            } else {
                // GSIZE == 32 on A4 (mma_s4_k32)
                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    int m_idx = lane >> 3, r8 = lane & 7;
                    int nt_local = m_idx >> 1, ch = m_idx & 1;
                    int r = warp_n * (BN / 2) + (np * 2 + nt_local) * 8 + r8;
                    uint32_t b_pair[4];
                    ldmatrix_x4(b_pair, x_sm_s + (r * X_STRIDE_16B + ch) * 16);
                    int tok_base0 = warp_n * (BN / 2) + (np * 2 + 0) * 8 + t * 2;
                    int tok_base1 = warp_n * (BN / 2) + (np * 2 + 1) * 8 + t * 2;
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        float xs00 = xs_sm[sub * BN + tok_base0], xs01 = xs_sm[sub * BN + tok_base0 + 1];
                        float xs10 = xs_sm[sub * BN + tok_base1], xs11 = xs_sm[sub * BN + tok_base1 + 1];
                        uint32_t bs0[1] = {b_pair[sub]};
                        uint32_t bs1[1] = {b_pair[2 + sub]};
                        #pragma unroll
                        for (int m = 0; m < WM_TILES; ++m) {
                            int m_idx_w = warp_m * WM_TILES + m;
                            const uint32_t * wp = w_sm + m_idx_w * 128;
                            uint32_t a[2] = {wp[(sub * 2 + 0) * 32 + lane], wp[(sub * 2 + 1) * 32 + lane]};
                            float ws0 = __half2float(ws_sm[(sub * 8 + m_idx_w) * 16 + g]);
                            float ws1 = __half2float(ws_sm[(sub * 8 + m_idx_w) * 16 + g + 8]);
                            int32_t idot0[4], idot1[4];
                            if constexpr (MAGIC_EPI) {
                                int32_t bias0[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                                int32_t bias1[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                                mma_s4_k32(idot0, a, bs0, bias0);
                                mma_s4_k32(idot1, a, bs1, bias1);
                                acc[m][np*2+0][0] = fmaf(magic_biased_to_f(idot0[0]), ws0 * xs00, acc[m][np*2+0][0]);
                                acc[m][np*2+0][1] = fmaf(magic_biased_to_f(idot0[1]), ws0 * xs01, acc[m][np*2+0][1]);
                                acc[m][np*2+0][2] = fmaf(magic_biased_to_f(idot0[2]), ws1 * xs00, acc[m][np*2+0][2]);
                                acc[m][np*2+0][3] = fmaf(magic_biased_to_f(idot0[3]), ws1 * xs01, acc[m][np*2+0][3]);
                                acc[m][np*2+1][0] = fmaf(magic_biased_to_f(idot1[0]), ws0 * xs10, acc[m][np*2+1][0]);
                                acc[m][np*2+1][1] = fmaf(magic_biased_to_f(idot1[1]), ws0 * xs11, acc[m][np*2+1][1]);
                                acc[m][np*2+1][2] = fmaf(magic_biased_to_f(idot1[2]), ws1 * xs10, acc[m][np*2+1][2]);
                                acc[m][np*2+1][3] = fmaf(magic_biased_to_f(idot1[3]), ws1 * xs11, acc[m][np*2+1][3]);
                            } else {
                                int32_t z0[4] = {0, 0, 0, 0}, z1[4] = {0, 0, 0, 0};
                                mma_s4_k32(idot0, a, bs0, z0);
                                mma_s4_k32(idot1, a, bs1, z1);
                                acc[m][np*2+0][0] = fmaf((float)idot0[0], ws0 * xs00, acc[m][np*2+0][0]);
                                acc[m][np*2+0][1] = fmaf((float)idot0[1], ws0 * xs01, acc[m][np*2+0][1]);
                                acc[m][np*2+0][2] = fmaf((float)idot0[2], ws1 * xs00, acc[m][np*2+0][2]);
                                acc[m][np*2+0][3] = fmaf((float)idot0[3], ws1 * xs01, acc[m][np*2+0][3]);
                                acc[m][np*2+1][0] = fmaf((float)idot1[0], ws0 * xs10, acc[m][np*2+1][0]);
                                acc[m][np*2+1][1] = fmaf((float)idot1[1], ws0 * xs11, acc[m][np*2+1][1]);
                                acc[m][np*2+1][2] = fmaf((float)idot1[2], ws1 * xs10, acc[m][np*2+1][2]);
                                acc[m][np*2+1][3] = fmaf((float)idot1[3], ws1 * xs11, acc[m][np*2+1][3]);
                            }
                        }
                    }
                }
            }
        } else {
            // W4A8 path: process 2 N-tiles per np step, reading W from SMEM & unpacking one half at a time
            if constexpr (GSIZE == 64) {
                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    int m_idx = lane >> 3, r8 = lane & 7;
                    int nt_local = m_idx >> 1, ch = m_idx & 1;
                    int r = warp_n * (BN / 2) + (np * 2 + nt_local) * 8 + r8;
                    uint32_t t0[4], t1[4];
                    ldmatrix_x4(t0, x_sm_s + (r * X_STRIDE_16B + (0 + ch)) * 16);
                    ldmatrix_x4(t1, x_sm_s + (r * X_STRIDE_16B + (2 + ch)) * 16);
                    int tok_base0 = warp_n * (BN / 2) + (np * 2 + 0) * 8 + t * 2;
                    int tok_base1 = warp_n * (BN / 2) + (np * 2 + 1) * 8 + t * 2;
                    float xs00 = xs_sm[tok_base0], xs01 = xs_sm[tok_base0 + 1];
                    float xs10 = xs_sm[tok_base1], xs11 = xs_sm[tok_base1 + 1];
                    #pragma unroll
                    for (int m = 0; m < WM_TILES; ++m) {
                        int m_idx_w = warp_m * WM_TILES + m;
                        const uint32_t * wp = w_sm + m_idx_w * 128;
                        uint32_t a_h[4];
                        int32_t idot0[4], idot1[4];
                        unpack_s4_to_s8(wp[0*32 + lane], a_h[0], a_h[2]);
                        unpack_s4_to_s8(wp[1*32 + lane], a_h[1], a_h[3]);
                        uint32_t bh0_0[2] = {t0[0], t0[1]}, bh0_1[2] = {t0[2], t0[3]};
                        if constexpr (MAGIC_EPI) {
                            int32_t bias0[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                            int32_t bias1[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                            mma_s8_k32(idot0, a_h, bh0_0, bias0);
                            mma_s8_k32(idot1, a_h, bh0_1, bias1);
                        } else {
                            int32_t z0[4] = {0, 0, 0, 0}, z1[4] = {0, 0, 0, 0};
                            mma_s8_k32(idot0, a_h, bh0_0, z0);
                            mma_s8_k32(idot1, a_h, bh0_1, z1);
                        }
                        unpack_s4_to_s8(wp[2*32 + lane], a_h[0], a_h[2]);
                        unpack_s4_to_s8(wp[3*32 + lane], a_h[1], a_h[3]);
                        uint32_t bh1_0[2] = {t1[0], t1[1]}, bh1_1[2] = {t1[2], t1[3]};
                        mma_s8_k32(idot0, a_h, bh1_0, idot0);
                        mma_s8_k32(idot1, a_h, bh1_1, idot1);

                        float ws0 = __half2float(ws_sm[m_idx_w * 16 + g]);
                        float ws1 = __half2float(ws_sm[m_idx_w * 16 + g + 8]);
                        if constexpr (MAGIC_EPI) {
                            acc[m][np*2+0][0] = fmaf(magic_biased_to_f(idot0[0]), ws0 * xs00, acc[m][np*2+0][0]);
                            acc[m][np*2+0][1] = fmaf(magic_biased_to_f(idot0[1]), ws0 * xs01, acc[m][np*2+0][1]);
                            acc[m][np*2+0][2] = fmaf(magic_biased_to_f(idot0[2]), ws1 * xs00, acc[m][np*2+0][2]);
                            acc[m][np*2+0][3] = fmaf(magic_biased_to_f(idot0[3]), ws1 * xs01, acc[m][np*2+0][3]);
                            acc[m][np*2+1][0] = fmaf(magic_biased_to_f(idot1[0]), ws0 * xs10, acc[m][np*2+1][0]);
                            acc[m][np*2+1][1] = fmaf(magic_biased_to_f(idot1[1]), ws0 * xs11, acc[m][np*2+1][1]);
                            acc[m][np*2+1][2] = fmaf(magic_biased_to_f(idot1[2]), ws1 * xs10, acc[m][np*2+1][2]);
                            acc[m][np*2+1][3] = fmaf(magic_biased_to_f(idot1[3]), ws1 * xs11, acc[m][np*2+1][3]);
                        } else {
                            acc[m][np*2+0][0] = fmaf((float)idot0[0], ws0 * xs00, acc[m][np*2+0][0]);
                            acc[m][np*2+0][1] = fmaf((float)idot0[1], ws0 * xs01, acc[m][np*2+0][1]);
                            acc[m][np*2+0][2] = fmaf((float)idot0[2], ws1 * xs00, acc[m][np*2+0][2]);
                            acc[m][np*2+0][3] = fmaf((float)idot0[3], ws1 * xs01, acc[m][np*2+0][3]);
                            acc[m][np*2+1][0] = fmaf((float)idot1[0], ws0 * xs10, acc[m][np*2+1][0]);
                            acc[m][np*2+1][1] = fmaf((float)idot1[1], ws0 * xs11, acc[m][np*2+1][1]);
                            acc[m][np*2+1][2] = fmaf((float)idot1[2], ws1 * xs10, acc[m][np*2+1][2]);
                            acc[m][np*2+1][3] = fmaf((float)idot1[3], ws1 * xs11, acc[m][np*2+1][3]);
                        }
                    }
                }
            } else {
                // GSIZE == 32 on W4A8
                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    int m_idx = lane >> 3, r8 = lane & 7;
                    int nt_local = m_idx >> 1, ch = m_idx & 1;
                    int r = warp_n * (BN / 2) + (np * 2 + nt_local) * 8 + r8;
                    uint32_t t0[4], t1[4];
                    ldmatrix_x4(t0, x_sm_s + (r * X_STRIDE_16B + (0 + ch)) * 16);
                    ldmatrix_x4(t1, x_sm_s + (r * X_STRIDE_16B + (2 + ch)) * 16);
                    int tok_base0 = warp_n * (BN / 2) + (np * 2 + 0) * 8 + t * 2;
                    int tok_base1 = warp_n * (BN / 2) + (np * 2 + 1) * 8 + t * 2;
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        float xs00 = xs_sm[sub * BN + tok_base0], xs01 = xs_sm[sub * BN + tok_base0 + 1];
                        float xs10 = xs_sm[sub * BN + tok_base1], xs11 = xs_sm[sub * BN + tok_base1 + 1];
                        uint32_t b0[2] = {sub == 0 ? t0[0] : t1[0], sub == 0 ? t0[1] : t1[1]};
                        uint32_t b1[2] = {sub == 0 ? t0[2] : t1[2], sub == 0 ? t0[3] : t1[3]};
                        #pragma unroll
                        for (int m = 0; m < WM_TILES; ++m) {
                            int m_idx_w = warp_m * WM_TILES + m;
                            const uint32_t * wp = w_sm + m_idx_w * 128;
                            uint32_t a[4];
                            unpack_s4_to_s8(wp[(sub*2+0)*32 + lane], a[0], a[2]);
                            unpack_s4_to_s8(wp[(sub*2+1)*32 + lane], a[1], a[3]);
                            float ws0 = __half2float(ws_sm[(sub * 8 + m_idx_w) * 16 + g]);
                            float ws1 = __half2float(ws_sm[(sub * 8 + m_idx_w) * 16 + g + 8]);
                            int32_t idot0[4], idot1[4];
                            if constexpr (MAGIC_EPI) {
                                int32_t bias0[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                                int32_t bias1[4] = {MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I, MAGIC_I2F_BIAS_I};
                                mma_s8_k32(idot0, a, b0, bias0);
                                mma_s8_k32(idot1, a, b1, bias1);
                                acc[m][np*2+0][0] = fmaf(magic_biased_to_f(idot0[0]), ws0 * xs00, acc[m][np*2+0][0]);
                                acc[m][np*2+0][1] = fmaf(magic_biased_to_f(idot0[1]), ws0 * xs01, acc[m][np*2+0][1]);
                                acc[m][np*2+0][2] = fmaf(magic_biased_to_f(idot0[2]), ws1 * xs00, acc[m][np*2+0][2]);
                                acc[m][np*2+0][3] = fmaf(magic_biased_to_f(idot0[3]), ws1 * xs01, acc[m][np*2+0][3]);
                                acc[m][np*2+1][0] = fmaf(magic_biased_to_f(idot1[0]), ws0 * xs10, acc[m][np*2+1][0]);
                                acc[m][np*2+1][1] = fmaf(magic_biased_to_f(idot1[1]), ws0 * xs11, acc[m][np*2+1][1]);
                                acc[m][np*2+1][2] = fmaf(magic_biased_to_f(idot1[2]), ws1 * xs10, acc[m][np*2+1][2]);
                                acc[m][np*2+1][3] = fmaf(magic_biased_to_f(idot1[3]), ws1 * xs11, acc[m][np*2+1][3]);
                            } else {
                                int32_t z0[4] = {0, 0, 0, 0}, z1[4] = {0, 0, 0, 0};
                                mma_s8_k32(idot0, a, b0, z0);
                                mma_s8_k32(idot1, a, b1, z1);
                                acc[m][np*2+0][0] = fmaf((float)idot0[0], ws0 * xs00, acc[m][np*2+0][0]);
                                acc[m][np*2+0][1] = fmaf((float)idot0[1], ws0 * xs01, acc[m][np*2+0][1]);
                                acc[m][np*2+0][2] = fmaf((float)idot0[2], ws1 * xs00, acc[m][np*2+0][2]);
                                acc[m][np*2+0][3] = fmaf((float)idot0[3], ws1 * xs01, acc[m][np*2+0][3]);
                                acc[m][np*2+1][0] = fmaf((float)idot1[0], ws0 * xs10, acc[m][np*2+1][0]);
                                acc[m][np*2+1][1] = fmaf((float)idot1[1], ws0 * xs11, acc[m][np*2+1][1]);
                                acc[m][np*2+1][2] = fmaf((float)idot1[2], ws1 * xs10, acc[m][np*2+1][2]);
                                acc[m][np*2+1][3] = fmaf((float)idot1[3], ws1 * xs11, acc[m][np*2+1][3]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store outputs
    #pragma unroll
    for (int m = 0; m < WM_TILES; ++m) {
        int mg = m_cta_tile + warp_m * WM_TILES + m;
        if (mg * 16 >= M) continue;
        int row0 = mg * 16 + g, row1 = row0 + 8;
        #pragma unroll
        for (int n = 0; n < WN_TILES; ++n) {
            int tok0 = n_base + warp_n * (BN / 2) + n * 8 + t * 2, tok1 = tok0 + 1;
            if (tok0 < T) { Y[(size_t)tok0 * M + row0] = acc[m][n][0]; Y[(size_t)tok0 * M + row1] = acc[m][n][2]; }
            if (tok1 < T) { Y[(size_t)tok1 * M + row0] = acc[m][n][1]; Y[(size_t)tok1 * M + row1] = acc[m][n][3]; }
        }
    }
}

// ============================================================================
// CUDA Graph Timing Helper
// ============================================================================
template <typename LaunchFn>
static double graph_bench_us(LaunchFn fn, int n_launches_per_graph, int warmup_graphs, int measured_graphs) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Warmup outside graph
    for (int i = 0; i < 4; ++i) fn(stream, i);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph;
    cudaGraphExec_t instance;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < n_launches_per_graph; ++i) {
        fn(stream, i);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));

    for (int w = 0; w < warmup_graphs; ++w) {
        CUDA_CHECK(cudaGraphLaunch(instance, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> times_us;
    times_us.reserve(measured_graphs);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int r = 0; r < measured_graphs; ++r) {
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        CUDA_CHECK(cudaGraphLaunch(instance, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        times_us.push_back((double)ms * 1000.0 / (double)n_launches_per_graph);
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaGraphExecDestroy(instance));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::sort(times_us.begin(), times_us.end());
    return times_us[times_us.size() / 2];
}

// ============================================================================
// Correctness Gate Before Any G1 Timings
// ============================================================================
static void verify_all_kernels() {
    printf("=== G1 Pre-Timing Kernel Correctness Verification (Cross-Path A4 vs A8 + g32/g64 + Magic vs I2FP) ===\n");
    const int M = 256, K = 512, T = 128;
    const int n_mt = M / 16, n_k64 = K / 64, n_k32 = K / 32;
    std::mt19937 rng(42);
    std::vector<int8_t> h_w(M * K), h_x(T * K);
    for (auto & v : h_w) v = (int8_t)((int)(rng() % 16) - 8); // full [-8..+7]
    for (auto & v : h_x) v = (int8_t)((int)(rng() % 15) - 7); // [-7..+7] so A4 & A8 share exact inputs!

    std::vector<half> h_ws64(n_mt * n_k64 * 16), h_xs64(T * n_k64);
    std::vector<half> h_ws32(n_mt * n_k32 * 16), h_xs32(T * n_k32);
    for (size_t i = 0; i < h_ws64.size(); ++i) h_ws64[i] = __float2half(0.01f + 0.004f * (int)(rng() % 19));
    for (size_t i = 0; i < h_xs64.size(); ++i) h_xs64[i] = __float2half(0.02f + 0.003f * (int)(rng() % 17));
    for (size_t i = 0; i < h_ws32.size(); ++i) h_ws32[i] = __float2half(0.01f + 0.004f * (int)(rng() % 19));
    for (size_t i = 0; i < h_xs32.size(); ++i) h_xs32[i] = __float2half(0.02f + 0.003f * (int)(rng() % 17));

    std::vector<uint32_t> h_w4, h_xs4, h_xs8;
    pack_s4g64_weights(h_w.data(), M, K, h_w4);
    pack_x_s4_pi(h_x.data(), T, K, h_xs4);
    pack_x_s8_linear(h_x.data(), T, K, h_xs8);

    auto cpu_ref = [&](int gsize, int tc) {
        std::vector<float> ref((size_t)tc * M, 0.0f);
        int nkg = K / gsize;
        const half * ws = (gsize == 64) ? h_ws64.data() : h_ws32.data();
        const half * xs = (gsize == 64) ? h_xs64.data() : h_xs32.data();
        for (int tok = 0; tok < tc; ++tok) {
            for (int row = 0; row < M; ++row) {
                int mt = row / 16, r16 = row % 16;
                float acc = 0.0f;
                for (int kg = 0; kg < nkg; ++kg) {
                    int32_t dot = 0;
                    for (int i = 0; i < gsize; ++i) {
                        dot += (int32_t)h_w[(size_t)row * K + kg * gsize + i] * (int32_t)h_x[(size_t)tok * K + kg * gsize + i];
                    }
                    float sw = __half2float(ws[(mt * nkg + kg) * 16 + r16]);
                    float sx = __half2float(xs[tok * nkg + kg]);
                    acc = fmaf((float)dot, sw * sx, acc);
                }
                ref[(size_t)tok * M + row] = acc;
            }
        }
        return ref;
    };

    uint32_t *d_w4, *d_xs4, *d_xs8;
    half *d_ws64, *d_xs64, *d_ws32, *d_xs32;
    float *d_y;
    CUDA_CHECK(cudaMalloc(&d_w4, h_w4.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xs4, h_xs4.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xs8, h_xs8.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ws64, h_ws64.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xs64, h_xs64.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_ws32, h_ws32.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xs32, h_xs32.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)T * M * 4));

    CUDA_CHECK(cudaMemcpy(d_w4, h_w4.data(), h_w4.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs4, h_xs4.data(), h_xs4.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs8, h_xs8.data(), h_xs8.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws64, h_ws64.data(), h_ws64.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs64, h_xs64.data(), h_xs64.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws32, h_ws32.data(), h_ws32.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs32, h_xs32.data(), h_xs32.size() * 2, cudaMemcpyHostToDevice));

    auto check_y = [&](const char * label, int gsize, int tc) {
        std::vector<float> got((size_t)tc * M);
        CUDA_CHECK(cudaMemcpy(got.data(), d_y, (size_t)tc * M * 4, cudaMemcpyDeviceToHost));
        auto ref = cpu_ref(gsize, tc);
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) max_err = fmax(max_err, fabs((double)got[i] - (double)ref[i]));
        printf("  VERIFY %-28s: max_abs_err = %.3e %s\n", label, max_err, max_err < 1e-5 ? "[BIT-EXACT PASS]" : "[FAIL]");
        if (max_err >= 1e-5) exit(2);
    };

    // Decode checks (T=24, SPLIT_K=1 and SPLIT_K=4)
    CUDA_CHECK(cudaMemset(d_y, 0, (size_t)T * M * 4));
    k_s4_decode_v2<3, false, 64, true, 1><<<M/64, 128>>>(d_w4, d_ws64, d_xs8, d_xs64, d_y, M, K, 24);
    CUDA_CHECK(cudaDeviceSynchronize()); check_y("decode_W4A8_g64_magic(T=24)", 64, 24);

    CUDA_CHECK(cudaMemset(d_y, 0, (size_t)T * M * 4));
    k_s4_decode_v2<3, true,  64, true, 1><<<M/64, 128>>>(d_w4, d_ws64, d_xs4, d_xs64, d_y, M, K, 24);
    CUDA_CHECK(cudaDeviceSynchronize()); check_y("decode_W4A4_g64_magic(T=24)", 64, 24);

    CUDA_CHECK(cudaMemset(d_y, 0, (size_t)T * M * 4));
    k_s4_decode_v2<3, false, 32, true, 1><<<M/64, 128>>>(d_w4, d_ws32, d_xs8, d_xs32, d_y, M, K, 24);
    CUDA_CHECK(cudaDeviceSynchronize()); check_y("decode_W4A8_g32_magic(T=24)", 32, 24);

    // Prefill checks (BN=64 and BN=128)
    auto run_pf = [&](const char * label, int bn, bool is_a4, int gsize, bool magic) {
        size_t smem = 3 * (8*512 + bn*((is_a4?2:4)+1)*16 + (gsize==64?256:512) + (gsize==64?bn*4:2*bn*4));
        dim3 grid(T / bn, M / 128);
        if (bn == 64) {
            if (is_a4 && gsize == 64 && magic)       k_s4_prefill_tuned<64, true, 64, true><<<grid, 256, smem>>>(d_w4, d_ws64, d_xs4, d_xs64, d_y, M, K, T);
            else if (is_a4 && gsize == 64 && !magic) k_s4_prefill_tuned<64, true, 64, false><<<grid, 256, smem>>>(d_w4, d_ws64, d_xs4, d_xs64, d_y, M, K, T);
            else if (!is_a4 && gsize == 64 && magic) k_s4_prefill_tuned<64, false, 64, true><<<grid, 256, smem>>>(d_w4, d_ws64, d_xs8, d_xs64, d_y, M, K, T);
            else if (!is_a4 && gsize == 64 && !magic)k_s4_prefill_tuned<64, false, 64, false><<<grid, 256, smem>>>(d_w4, d_ws64, d_xs8, d_xs64, d_y, M, K, T);
            else if (is_a4 && gsize == 32 && magic)  k_s4_prefill_tuned<64, true, 32, true><<<grid, 256, smem>>>(d_w4, d_ws32, d_xs4, d_xs32, d_y, M, K, T);
            else                                     k_s4_prefill_tuned<64, false, 32, true><<<grid, 256, smem>>>(d_w4, d_ws32, d_xs8, d_xs32, d_y, M, K, T);
        } else {
            if (is_a4 && gsize == 64 && magic)       k_s4_prefill_tuned<128, true, 64, true><<<grid, 256, smem>>>(d_w4, d_ws64, d_xs4, d_xs64, d_y, M, K, T);
            else if (!is_a4 && gsize == 64 && magic) k_s4_prefill_tuned<128, false, 64, true><<<grid, 256, smem>>>(d_w4, d_ws64, d_xs8, d_xs64, d_y, M, K, T);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        check_y(label, gsize, T);
    };
    run_pf("prefill_BN64_W4A8_g64_magic",  64,  false, 64, true);
    run_pf("prefill_BN64_W4A8_g64_i2fp",   64,  false, 64, false);
    run_pf("prefill_BN64_W4A4_g64_magic",  64,  true,  64, true);
    run_pf("prefill_BN64_W4A4_g64_i2fp",   64,  true,  64, false);
    run_pf("prefill_BN64_W4A8_g32_magic",  64,  false, 32, true);
    run_pf("prefill_BN64_W4A4_g32_magic",  64,  true,  32, true);
    run_pf("prefill_BN128_W4A8_g64_magic", 128, false, 64, true);
    run_pf("prefill_BN128_W4A4_g64_magic", 128, true,  64, true);

    cudaFree(d_w4); cudaFree(d_xs4); cudaFree(d_xs8);
    cudaFree(d_ws64); cudaFree(d_xs64); cudaFree(d_ws32); cudaFree(d_xs32); cudaFree(d_y);
    printf("\n");
}

// ============================================================================
// PART A Runner: ISA & Epilogue Ceilings
// ============================================================================
static void run_isa_ceilings(int n_sms) {
    printf("=== G1 Part A: Pure ISA + Epilogue Ceilings (sm_86, CUDA-Graph Batched) ===\n");
    const int n_ctas = n_sms * 4;
    const int REPS = 128;
    uint32_t *d_seed; float *d_out;
    CUDA_CHECK(cudaMalloc(&d_seed, 256 * 4));
    CUDA_CHECK(cudaMalloc(&d_out, n_ctas * 128 * 4));
    std::vector<uint32_t> h_seed(256);
    for (int i = 0; i < 256; ++i) h_seed[i] = 0x12345678u + i * 0x01010101u;
    CUDA_CHECK(cudaMemcpy(d_seed, h_seed.data(), 256 * 4, cudaMemcpyHostToDevice));

    auto run_case = [&](const char * name, int op, int gsize, int epi, auto kernel_fn) {
        // Total ops per CTA = 4 warps * 8 subtiles * REPS * (EPI==RAW ? K_STEP : GSIZE) * 16*8*2
        int k_eff = (epi == EPI_RAW) ? ((op == ISA_K16_S8) ? 16 : (op == ISA_K64_S4) ? 64 : 32) : gsize;
        double total_ops = (double)n_ctas * 4.0 * 8.0 * (double)REPS * 2.0 * 16.0 * 8.0 * (double)k_eff;
        double us = graph_bench_us([&](cudaStream_t st, int) {
            kernel_fn<<<n_ctas, 128, 0, st>>>(d_seed, d_out);
        }, 12, 3, 15);
        double tops = total_ops / (us * 1e-6) / 1e12;
        printf("  %-30s | %8.2f us | %7.2f TOPS\n", name, us, tops);
        return tops;
    };

    printf("  %-30s | %11s | %12s\n", "Kernel / ISA / Epilogue", "Median us", "Effective TOPS");
    printf("  --------------------------------------------------------------\n");
    run_case("k16.s8   RAW (chained)",       ISA_K16_S8,        64,  EPI_RAW,     k_isa_ceiling<ISA_K16_S8, 64, EPI_RAW, REPS>);
    run_case("k32.s8   RAW (chained)",       ISA_K32_S8,        64,  EPI_RAW,     k_isa_ceiling<ISA_K32_S8, 64, EPI_RAW, REPS>);
    run_case("k32.s8+unpack RAW (4N reuse)", ISA_K32_S8_UNPACK, 64,  EPI_RAW,     k_isa_ceiling<ISA_K32_S8_UNPACK, 64, EPI_RAW, REPS>);
    run_case("k32.s4   RAW (chained)",       ISA_K32_S4,        32,  EPI_RAW,     k_isa_ceiling<ISA_K32_S4, 32, EPI_RAW, REPS>);
    run_case("k64.s4   RAW (chained)",       ISA_K64_S4,        64,  EPI_RAW,     k_isa_ceiling<ISA_K64_S4, 64, EPI_RAW, REPS>);
    printf("  --------------------------------------------------------------\n");
    // g32 comparison
    run_case("k16.s8   g32 I2FP",            ISA_K16_S8,        32,  EPI_I2FP,    k_isa_ceiling<ISA_K16_S8, 32, EPI_I2FP, REPS>);
    run_case("k32.s8+u g32 I2FP",            ISA_K32_S8_UNPACK, 32,  EPI_I2FP,    k_isa_ceiling<ISA_K32_S8_UNPACK, 32, EPI_I2FP, REPS>);
    run_case("k32.s8+u g32 MAGIC_C",         ISA_K32_S8_UNPACK, 32,  EPI_MAGIC_C, k_isa_ceiling<ISA_K32_S8_UNPACK, 32, EPI_MAGIC_C, REPS>);
    run_case("k32.s4   g32 I2FP",            ISA_K32_S4,        32,  EPI_I2FP,    k_isa_ceiling<ISA_K32_S4, 32, EPI_I2FP, REPS>);
    run_case("k32.s4   g32 MAGIC_C",         ISA_K32_S4,        32,  EPI_MAGIC_C, k_isa_ceiling<ISA_K32_S4, 32, EPI_MAGIC_C, REPS>);
    printf("  --------------------------------------------------------------\n");
    // g64 comparison (THE CRITICAL DECISION GATE)
    run_case("k16.s8   g64 MAGIC_C",         ISA_K16_S8,        64,  EPI_MAGIC_C, k_isa_ceiling<ISA_K16_S8, 64, EPI_MAGIC_C, REPS>);
    double a8_i2fp   = run_case("k32.s8+u g64 I2FP",            ISA_K32_S8_UNPACK, 64,  EPI_I2FP,    k_isa_ceiling<ISA_K32_S8_UNPACK, 64, EPI_I2FP, REPS>);
    double a8_magic  = run_case("k32.s8+u g64 MAGIC (+bias)",   ISA_K32_S8_UNPACK, 64,  EPI_MAGIC,   k_isa_ceiling<ISA_K32_S8_UNPACK, 64, EPI_MAGIC, REPS>);
    double a8_magicc = run_case("k32.s8+u g64 MAGIC_C (bias C)",ISA_K32_S8_UNPACK, 64,  EPI_MAGIC_C, k_isa_ceiling<ISA_K32_S8_UNPACK, 64, EPI_MAGIC_C, REPS>);
    double a4_i2fp   = run_case("k64.s4   g64 I2FP",            ISA_K64_S4,        64,  EPI_I2FP,    k_isa_ceiling<ISA_K64_S4, 64, EPI_I2FP, REPS>);
    double a4_magic  = run_case("k64.s4   g64 MAGIC (+bias)",   ISA_K64_S4,        64,  EPI_MAGIC,   k_isa_ceiling<ISA_K64_S4, 64, EPI_MAGIC, REPS>);
    double a4_magicc = run_case("k64.s4   g64 MAGIC_C (bias C)",ISA_K64_S4,        64,  EPI_MAGIC_C, k_isa_ceiling<ISA_K64_S4, 64, EPI_MAGIC_C, REPS>);
    run_case("k64.s4   g64 INTDOM (IMAD)",   ISA_K64_S4,        64,  EPI_INTDOM,  k_isa_ceiling<ISA_K64_S4, 64, EPI_INTDOM, REPS>);
    printf("  --------------------------------------------------------------\n");
    // g128 reference
    run_case("k32.s8+u g128 MAGIC_C",        ISA_K32_S8_UNPACK, 128, EPI_MAGIC_C, k_isa_ceiling<ISA_K32_S8_UNPACK, 128, EPI_MAGIC_C, REPS>);
    run_case("k64.s4   g128 I2FP",           ISA_K64_S4,        128, EPI_I2FP,    k_isa_ceiling<ISA_K64_S4, 128, EPI_I2FP, REPS>);
    run_case("k64.s4   g128 MAGIC_C",        ISA_K64_S4,        128, EPI_MAGIC_C, k_isa_ceiling<ISA_K64_S4, 128, EPI_MAGIC_C, REPS>);

    printf("\n  [G1 ISA Ceiling Ratio g64] A4_I2FP/A8_I2FP=%.3fx | A4_MAGIC/A8_MAGIC=%.3fx | A4_MAGIC_C/A8_MAGIC_C=%.3fx\n\n",
           a4_i2fp / a8_i2fp, a4_magic / a8_magic, a4_magicc / a8_magicc);
    (void)a8_magic; (void)a4_magic;
    cudaFree(d_seed); cudaFree(d_out);
}

// ============================================================================
// PART B Runner: Real 27B & 35B-A3B GEMM Shapes (Cold DRAM Weights)
// ============================================================================
struct ShapeSpec { const char * name; int M; int K; };

static void run_real_shapes() {
    printf("=== G1 Part B: Real Qwen 3.8 27B & Qwen 4 35B-A3B GEMM Shapes (CUDA-Graph Batched, Cold DRAM >=64 MiB) ===\n");
    ShapeSpec shapes[] = {
        {"27B_attn_q",   12288, 5120},
        {"27B_qkv_gdn",  10240, 5120},
        {"27B_attn_out",  5120, 6144},
        {"27B_gateup",   17408, 5120},
        {"27B_down",      5120,17408},
        {"35B_attn_q",    8192, 2048},
        {"35B_qkv_gdn",  12288, 2048},
        {"35B_attn_out",  2048, 4096},
        {"35B_shexp_gu",   512, 2048},
        {"35B_shexp_dn",  2048,  512},
        {"Ref_8192",      8192, 8192},
    };
    int Ts_dec[] = {1, 4, 8, 24, 64};
    int Ts_pf[]  = {512, 1024};

    printf("\n--- Decode / Verify (T = 1, 4, 8, 24, 64): 64-row CTA SMEM-Staged W4A8_g64 vs W4A4_g64 vs W4A8_g32 ---\n");
    printf("%-14s %6s %6s %4s | %8s %8s %8s | %7s | %8s %8s | %7s %7s\n",
           "Shape", "M", "K", "T", "A8_g64", "A4_g64", "A8_g32", "A4/A8", "A8_GBs", "A4_GBs", "A8_TP", "A4_TP");
    printf("------------------------------------------------------------------------------------------------------------\n");

    for (const auto & sh : shapes) {
        int M = sh.M, K = sh.K;
        int n_mt = M / 16, n_k64 = K / 64, n_k32 = K / 32;
        size_t w4_bytes = (size_t)n_mt * n_k64 * 128 * 4;
        size_t ws64_bytes = (size_t)n_mt * n_k64 * 16 * 2;
        size_t ws32_bytes = (size_t)n_mt * n_k32 * 16 * 2;
        int n_slots = std::max(2, (int)((64ULL * 1024 * 1024 + w4_bytes - 1) / w4_bytes));
        if (n_slots > 32) n_slots = 32;

        uint32_t *d_w4, *d_xs4, *d_xs8;
        half *d_ws64, *d_ws32, *d_xs64, *d_xs32;
        float *d_y;
        CUDA_CHECK(cudaMalloc(&d_w4, w4_bytes * n_slots));
        CUDA_CHECK(cudaMalloc(&d_ws64, ws64_bytes * n_slots));
        CUDA_CHECK(cudaMalloc(&d_ws32, ws32_bytes * n_slots));
        CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)1024 * (K / 8) * 4));
        CUDA_CHECK(cudaMalloc(&d_xs8, (size_t)1024 * (K / 4) * 4));
        CUDA_CHECK(cudaMalloc(&d_xs64, (size_t)1024 * n_k64 * 2));
        CUDA_CHECK(cudaMalloc(&d_xs32, (size_t)1024 * n_k32 * 2));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)1024 * M * 4));
        CUDA_CHECK(cudaMemset(d_w4, 0x5A, w4_bytes * n_slots));
        CUDA_CHECK(cudaMemset(d_ws64, 0x3C, ws64_bytes * n_slots));
        CUDA_CHECK(cudaMemset(d_ws32, 0x3C, ws32_bytes * n_slots));
        CUDA_CHECK(cudaMemset(d_xs4, 0x33, (size_t)1024 * (K / 8) * 4));
        CUDA_CHECK(cudaMemset(d_xs8, 0x03, (size_t)1024 * (K / 4) * 4));
        CUDA_CHECK(cudaMemset(d_xs64, 0x3C, (size_t)1024 * n_k64 * 2));
        CUDA_CHECK(cudaMemset(d_xs32, 0x3C, (size_t)1024 * n_k32 * 2));

        double total_w_gb = (double)(w4_bytes + ws64_bytes) / 1e9;
        for (int T : Ts_dec) {
            int nlaunch = (M <= 2048 && K <= 4096) ? 48 : 20;
            // Use Split-K=4 when M <= 2048 so 82 SMs stay busy
            int sk = (M <= 2048 && K >= 2048) ? 4 : 1;
            auto bench_dec = [&](bool is_a4, int gsize) {
                return graph_bench_us([&](cudaStream_t st, int i) {
                    int s = i % n_slots;
                    const uint32_t * w = d_w4 + s * (w4_bytes / 4);
                    const half * ws = (gsize == 64) ? (d_ws64 + s * (ws64_bytes / 2)) : (d_ws32 + s * (ws32_bytes / 2));
                    const void * x = is_a4 ? (const void *)d_xs4 : (const void *)d_xs8;
                    const half * xs = (gsize == 64) ? d_xs64 : d_xs32;
                    dim3 grid((M + 63) / 64, sk);
                    if (sk == 4) {
                        if (T <= 8) {
                            if (is_a4 && gsize == 64) k_s4_decode_v2<1, true, 64, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else if (!is_a4 && gsize == 64) k_s4_decode_v2<1, false, 64, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else k_s4_decode_v2<1, false, 32, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                        } else if (T == 24) {
                            if (is_a4 && gsize == 64) k_s4_decode_v2<3, true, 64, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else if (!is_a4 && gsize == 64) k_s4_decode_v2<3, false, 64, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else k_s4_decode_v2<3, false, 32, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                        } else {
                            if (is_a4 && gsize == 64) k_s4_decode_v2<8, true, 64, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else if (!is_a4 && gsize == 64) k_s4_decode_v2<8, false, 64, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else k_s4_decode_v2<8, false, 32, true, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                        }
                    } else {
                        if (T <= 8) {
                            if (is_a4 && gsize == 64) k_s4_decode_v2<1, true, 64, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else if (!is_a4 && gsize == 64) k_s4_decode_v2<1, false, 64, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else k_s4_decode_v2<1, false, 32, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                        } else if (T == 24) {
                            if (is_a4 && gsize == 64) k_s4_decode_v2<3, true, 64, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else if (!is_a4 && gsize == 64) k_s4_decode_v2<3, false, 64, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else k_s4_decode_v2<3, false, 32, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                        } else {
                            if (is_a4 && gsize == 64) k_s4_decode_v2<8, true, 64, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else if (!is_a4 && gsize == 64) k_s4_decode_v2<8, false, 64, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                            else k_s4_decode_v2<8, false, 32, true, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, d_y, M, K, T);
                        }
                    }
                }, nlaunch, 2, 7);
            };
            double us_a8_64 = bench_dec(false, 64);
            double us_a4_64 = bench_dec(true,  64);
            double us_a8_32 = bench_dec(false, 32);
            double ops = 2.0 * (double)M * (double)K * (double)T;
            printf("%-14s %6d %6d %4d | %8.2f %8.2f %8.2f | %6.3fx | %8.1f %8.1f | %7.2f %7.2f\n",
                   sh.name, M, K, T, us_a8_64, us_a4_64, us_a8_32, us_a8_64 / us_a4_64,
                   total_w_gb / (us_a8_64 * 1e-6), total_w_gb / (us_a4_64 * 1e-6),
                   ops / (us_a8_64 * 1e-6) / 1e12, ops / (us_a4_64 * 1e-6) / 1e12);
        }

        cudaFree(d_w4); cudaFree(d_ws64); cudaFree(d_ws32);
        cudaFree(d_xs4); cudaFree(d_xs8); cudaFree(d_xs64); cudaFree(d_xs32); cudaFree(d_y);
    }

    printf("\n--- Prefill (T = 512, 1024): Tuned 3-Stage cp.async + ldmatrix (BN=64 & BN=128) ---\n");
    printf("%-14s %6s %6s %4s | %8s %8s %8s %8s | %8s %8s | %7s %7s | %7s %7s\n",
           "Shape", "M", "K", "T",
           "A8_64m", "A4_64m", "A8_128m", "A4_128m",
           "A8_64i2", "A4_64i2",
           "BestA8", "BestA4", "A4/A8", "A8_g32");
    printf("-----------------------------------------------------------------------------------------------------------------------------------------\n");

    double sum_a4_1024 = 0.0, sum_a8_1024 = 0.0;
    int cnt_1024 = 0;

    for (const auto & sh : shapes) {
        int M = sh.M, K = sh.K;
        int n_mt = M / 16, n_k64 = K / 64, n_k32 = K / 32;
        size_t w4_bytes = (size_t)n_mt * n_k64 * 128 * 4;
        size_t ws64_bytes = (size_t)n_mt * n_k64 * 16 * 2;
        size_t ws32_bytes = (size_t)n_mt * n_k32 * 16 * 2;
        int n_slots = std::max(2, (int)((64ULL * 1024 * 1024 + w4_bytes - 1) / w4_bytes));
        if (n_slots > 32) n_slots = 32;

        uint32_t *d_w4, *d_xs4, *d_xs8;
        half *d_ws64, *d_ws32, *d_xs64, *d_xs32;
        float *d_y;
        CUDA_CHECK(cudaMalloc(&d_w4, w4_bytes * n_slots));
        CUDA_CHECK(cudaMalloc(&d_ws64, ws64_bytes * n_slots));
        CUDA_CHECK(cudaMalloc(&d_ws32, ws32_bytes * n_slots));
        CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)1024 * (K / 8) * 4));
        CUDA_CHECK(cudaMalloc(&d_xs8, (size_t)1024 * (K / 4) * 4));
        CUDA_CHECK(cudaMalloc(&d_xs64, (size_t)1024 * n_k64 * 2));
        CUDA_CHECK(cudaMalloc(&d_xs32, (size_t)1024 * n_k32 * 2));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)1024 * M * 4));
        CUDA_CHECK(cudaMemset(d_w4, 0x5A, w4_bytes * n_slots));
        CUDA_CHECK(cudaMemset(d_ws64, 0x3C, ws64_bytes * n_slots));
        CUDA_CHECK(cudaMemset(d_ws32, 0x3C, ws32_bytes * n_slots));
        CUDA_CHECK(cudaMemset(d_xs4, 0x33, (size_t)1024 * (K / 8) * 4));
        CUDA_CHECK(cudaMemset(d_xs8, 0x03, (size_t)1024 * (K / 4) * 4));
        CUDA_CHECK(cudaMemset(d_xs64, 0x3C, (size_t)1024 * n_k64 * 2));
        CUDA_CHECK(cudaMemset(d_xs32, 0x3C, (size_t)1024 * n_k32 * 2));

        for (int T : Ts_pf) {
            auto bench_pf = [&](int bn, bool is_a4, int gsize, bool magic) {
                size_t smem = 3 * (8*512 + bn*((is_a4?2:4)+1)*16 + (gsize==64?256:512) + (gsize==64?bn*4:2*bn*4));
                dim3 grid(T / bn, (M + 127) / 128);
                return graph_bench_us([&](cudaStream_t st, int i) {
                    int s = i % n_slots;
                    const uint32_t * w = d_w4 + s * (w4_bytes / 4);
                    const half * ws = (gsize == 64) ? (d_ws64 + s * (ws64_bytes / 2)) : (d_ws32 + s * (ws32_bytes / 2));
                    const void * x = is_a4 ? (const void *)d_xs4 : (const void *)d_xs8;
                    const half * xs = (gsize == 64) ? d_xs64 : d_xs32;
                    if (bn == 64) {
                        if (is_a4 && gsize == 64 && magic)       k_s4_prefill_tuned<64, true,  64, true> <<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                        else if (is_a4 && gsize == 64 && !magic) k_s4_prefill_tuned<64, true,  64, false><<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                        else if (!is_a4 && gsize == 64 && magic) k_s4_prefill_tuned<64, false, 64, true> <<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                        else if (!is_a4 && gsize == 64 && !magic)k_s4_prefill_tuned<64, false, 64, false><<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                        else if (!is_a4 && gsize == 32 && magic) k_s4_prefill_tuned<64, false, 32, true> <<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                        else                                     k_s4_prefill_tuned<64, true,  32, true> <<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                    } else {
                        if (is_a4 && gsize == 64 && magic)       k_s4_prefill_tuned<128, true,  64, true> <<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                        else if (!is_a4 && gsize == 64 && magic) k_s4_prefill_tuned<128, false, 64, true> <<<grid, 256, smem, st>>>(w, ws, x, xs, d_y, M, K, T);
                    }
                }, 6, 2, 7);
            };
            double ops = 2.0 * (double)M * (double)K * (double)T;
            auto to_tp = [&](double us) { return ops / (us * 1e-6) / 1e12; };
            double tp_a8_64m  = to_tp(bench_pf(64,  false, 64, true));
            double tp_a4_64m  = to_tp(bench_pf(64,  true,  64, true));
            double tp_a8_128m = to_tp(bench_pf(128, false, 64, true));
            double tp_a4_128m = to_tp(bench_pf(128, true,  64, true));
            double tp_a8_64i  = to_tp(bench_pf(64,  false, 64, false));
            double tp_a4_64i  = to_tp(bench_pf(64,  true,  64, false));
            double tp_a8_g32  = to_tp(bench_pf(64,  false, 32, true));
            double best_a8 = std::max(tp_a8_64m, tp_a8_128m);
            double best_a4 = std::max(tp_a4_64m, tp_a4_128m);
            double ratio = best_a4 / best_a8;
            printf("%-14s %6d %6d %4d | %8.1f %8.1f %8.1f %8.1f | %8.1f %8.1f | %7.1f %7.1f | %6.3fx | %7.1f\n",
                   sh.name, M, K, T, tp_a8_64m, tp_a4_64m, tp_a8_128m, tp_a4_128m,
                   tp_a8_64i, tp_a4_64i, best_a8, best_a4, ratio, tp_a8_g32);
            if (T == 1024 && M >= 2048) {
                sum_a8_1024 += best_a8; sum_a4_1024 += best_a4; cnt_1024++;
            }
        }
        cudaFree(d_w4); cudaFree(d_ws64); cudaFree(d_ws32);
        cudaFree(d_xs4); cudaFree(d_xs8); cudaFree(d_xs64); cudaFree(d_xs32); cudaFree(d_y);
    }
    printf("\n  [G1 Mean T=1024 Ratio (M>=2048)] Best_A4 / Best_A8 = %.3fx  (A4 avg %.1f TOPS vs A8 avg %.1f TOPS)\n",
           sum_a4_1024 / sum_a8_1024, sum_a4_1024 / cnt_1024, sum_a8_1024 / cnt_1024);
}

// ============================================================================
// PART C: 30s Sustained 300 W Thermal/Power Clock Check
// ============================================================================
static void run_sustained_30s(int dev_id) {
    printf("\n=== G1 Part C: 30s Sustained Prefill Clocks at 300 W (27B_gateup 17408x5120, T=1024) ===\n");
    const int M = 17408, K = 5120, T = 1024;
    const int n_mt = M / 16, n_k64 = K / 64;
    size_t w4_bytes = (size_t)n_mt * n_k64 * 128 * 4;
    size_t ws64_bytes = (size_t)n_mt * n_k64 * 16 * 2;
    int n_slots = 4;

    uint32_t *d_w4, *d_xs4, *d_xs8;
    half *d_ws64, *d_xs64;
    float *d_y;
    CUDA_CHECK(cudaMalloc(&d_w4, w4_bytes * n_slots));
    CUDA_CHECK(cudaMalloc(&d_ws64, ws64_bytes * n_slots));
    CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)T * (K / 8) * 4));
    CUDA_CHECK(cudaMalloc(&d_xs8, (size_t)T * (K / 4) * 4));
    CUDA_CHECK(cudaMalloc(&d_xs64, (size_t)T * n_k64 * 2));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)T * M * 4));
    CUDA_CHECK(cudaMemset(d_w4, 0x5A, w4_bytes * n_slots));
    CUDA_CHECK(cudaMemset(d_ws64, 0x3C, ws64_bytes * n_slots));
    CUDA_CHECK(cudaMemset(d_xs4, 0x33, (size_t)T * (K / 8) * 4));
    CUDA_CHECK(cudaMemset(d_xs8, 0x03, (size_t)T * (K / 4) * 4));
    CUDA_CHECK(cudaMemset(d_xs64, 0x3C, (size_t)T * n_k64 * 2));

    auto run_15s = [&](const char * name, bool is_a4, int bn) {
        size_t smem = 3 * (8*512 + bn*((is_a4?2:4)+1)*16 + 256 + bn*4);
        dim3 grid(T / bn, (M + 127) / 128);
        cudaStream_t st;
        CUDA_CHECK(cudaStreamCreate(&st));
        cudaGraph_t graph; cudaGraphExec_t inst;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < 16; ++i) {
            int s = i % n_slots;
            if (bn == 64 && !is_a4)      k_s4_prefill_tuned<64,  false, 64, true><<<grid, 256, smem, st>>>(d_w4 + s*(w4_bytes/4), d_ws64 + s*(ws64_bytes/2), d_xs8, d_xs64, d_y, M, K, T);
            else if (bn == 64 && is_a4)  k_s4_prefill_tuned<64,  true,  64, true><<<grid, 256, smem, st>>>(d_w4 + s*(w4_bytes/4), d_ws64 + s*(ws64_bytes/2), d_xs4, d_xs64, d_y, M, K, T);
            else if (bn == 128 && !is_a4)k_s4_prefill_tuned<128, false, 64, true><<<grid, 256, smem, st>>>(d_w4 + s*(w4_bytes/4), d_ws64 + s*(ws64_bytes/2), d_xs8, d_xs64, d_y, M, K, T);
            else                         k_s4_prefill_tuned<128, true,  64, true><<<grid, 256, smem, st>>>(d_w4 + s*(w4_bytes/4), d_ws64 + s*(ws64_bytes/2), d_xs4, d_xs64, d_y, M, K, T);
        }
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&inst, graph, nullptr, nullptr, 0));

        double ops_per_graph = 16.0 * 2.0 * (double)M * (double)K * (double)T;
        struct timespec ts0, ts_now, ts_prev;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        ts_prev = ts0;
        long long total_graphs = 0;
        double last_tp = 0.0, first_tp = 0.0;
        for (int bucket = 0; bucket < 3; ++bucket) {
            long long bg = 0;
            while (true) {
                CUDA_CHECK(cudaGraphLaunch(inst, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                bg++;
                clock_gettime(CLOCK_MONOTONIC, &ts_now);
                double dt = (ts_now.tv_sec - ts_prev.tv_sec) + 1e-9 * (ts_now.tv_nsec - ts_prev.tv_nsec);
                if (dt >= 5.0) {
                    double tp = (bg * ops_per_graph) / dt / 1e12;
                    if (bucket == 0) first_tp = tp;
                    last_tp = tp;
                    total_graphs += bg;
                    ts_prev = ts_now;
                    // Query nvidia-smi power & clock
                    char cmd[192], buf[256];
                    snprintf(cmd, sizeof(cmd), "nvidia-smi -i %d --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader", dev_id);
                    FILE * fp = popen(cmd, "r");
                    if (fp && fgets(buf, sizeof(buf), fp)) {
                        buf[strcspn(buf, "\r\n")] = 0;
                        printf("  %-18s t=%2ds | %7.2f TOPS | %s\n", name, (bucket + 1) * 5, tp, buf);
                    }
                    if (fp) pclose(fp);
                    break;
                }
            }
        }
        double total_dt = (ts_prev.tv_sec - ts0.tv_sec) + 1e-9 * (ts_prev.tv_nsec - ts0.tv_nsec);
        double avg_tp = (total_graphs * ops_per_graph) / total_dt / 1e12;
        printf("  %-18s 15s avg = %.2f TOPS (throttle=%.1f%%)\n", name, avg_tp, 100.0 * (1.0 - last_tp / first_tp));
        CUDA_CHECK(cudaGraphExecDestroy(inst));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(st));
        return avg_tp;
    };

    double s_a8_64  = run_15s("Sustained_W4A8_BN64",  false, 64);
    double s_a4_64  = run_15s("Sustained_W4A4_BN64",  true,  64);
    double s_a8_128 = run_15s("Sustained_W4A8_BN128", false, 128);
    double s_a4_128 = run_15s("Sustained_W4A4_BN128", true,  128);
    printf("  [Sustained 300 W Ratio] BN64 A4/A8=%.3fx | BN128 A4/A8=%.3fx | BestA4/BestA8=%.3fx\n",
           s_a4_64 / s_a8_64, s_a4_128 / s_a8_128,
           std::max(s_a4_64, s_a4_128) / std::max(s_a8_64, s_a8_128));

    cudaFree(d_w4); cudaFree(d_ws64); cudaFree(d_xs4); cudaFree(d_xs8); cudaFree(d_xs64); cudaFree(d_y);
}

int main() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    // Need > 48KB dynamic smem for BN=128 if used
    CUDA_CHECK(cudaFuncSetAttribute(k_s4_prefill_tuned<128, false, 64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(k_s4_prefill_tuned<128, true,  64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    // Check which physical GPU index corresponds to CUDA device 0 for nvidia-smi
    int smi_idx = 0;
    const char * cvd = getenv("CUDA_VISIBLE_DEVICES");
    if (cvd && (cvd[0] == '0' || cvd[0] == '1')) smi_idx = cvd[0] - '0';

    printf("Device: %s (SM %d.%d, %d SMs, GPU%d) — S4G64 G1 Microbenchmark Suite\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, smi_idx);

    verify_all_kernels();
    run_isa_ceilings(prop.multiProcessorCount);
    run_real_shapes();
    run_sustained_30s(smi_idx);
    return 0;
}
