// Ampere prefill fusion for Hyper-Connections (GGML_CUDA_HC_PREFILL_FAST=1 default ON, =0 off):
//   Stage 1: k_hc_pf_post_norm_q8  — fuses [DSV4_HC_POST +] RMS_NORM + MUL(gamma) directly into
//            K-major block-32 Q8_1 superblocks (144 B / 128 elems) + per-row FP32 RMS scales,
//            eliminating the 128 MB FP32 xn write and quantize_mmq_q8_1 read-back.
//   Stage 2: k_hc_pf_down_imma     — Ampere mma.sync.m16n8k32.s8 (magic-float bias, zero I2F,
//            2-stage cp.async pipeline, BM=64 x BN=64 @ 2 CTAs/SM, STACK:0, zero-div loads)
//            for Q8_0 hc_down[_inject] with fused scale(1/hc) + SiLU + block-32 Q8_1 epilogue
//            into K-major L2-resident lo_q8 (plus inline 4-row inject write into down_sc[R..R+3]).
//   Stage 3: k_hc_pf_up_pre_q8_0 / k_hc_pf_up_pre_q6_k — Ampere IMMA (m16n8k32 for Q8_0,
//            m16n8k16 for Q6_K, magic-float bias, BN=64 @ 2 CTAs/SM within 64 KB SMEM carveout
//            preserving 64 KB L1 cache, STACK:0) + direct zero-barrier gated DSV4_HC_PRE epilogue.
//   GGML_CUDA_HC_PREFILL_BITS=15|1|2 runs the kernels of hc-prefill-q15.cu (15-bit activations) for both products, the
//   down product or the up product; default 8 = the kernels here.

#include "hc-prefill-fast.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "hc-prefill-impl.cuh"
#include "hc-prefill-q15.cuh"
#include "q8p.cuh"

namespace hcpf {

static bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_HC_PREFILL_FAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

static int min_tokens() {
    static const int v = []() -> int {
        const char * e = std::getenv("GGML_CUDA_HC_PREFILL_MIN_T");
        if (e == nullptr || e[0] == '\0') {
            return 16;
        }
        char * end = nullptr;
        const long val = std::strtol(e, &end, 10);
        if (end == e || *end != '\0' || val < 16 || val > 65535) {
            GGML_LOG_WARN("[HC-PF-MINT] ignoring invalid GGML_CUDA_HC_PREFILL_MIN_T='%s' (expected 16..65535); keeping 16\n", e);
            return 16;
        }
        return (int) val;
    }();
    return v;
}

// GGML_CUDA_HC_PREFILL_BITS: rounding of the activations per 32 values.
//   8 (default) = both products read 8 bits; 15 = both read 15 bits; 1 = only the down input fine; 2 = only the up input fine
static int activation_bits() {
    static const int v = []() -> int {
        const char * e = std::getenv("GGML_CUDA_HC_PREFILL_BITS");
        if (e == nullptr || e[0] == '\0') {
            return 8;
        }
        char * end = nullptr;
        const long val = std::strtol(e, &end, 10);
        if (end == e || *end != '\0' || (val != 8 && val != 15 && val != 1 && val != 2)) {
            GGML_LOG_WARN("[HC-PF-FAST] ignoring invalid GGML_CUDA_HC_PREFILL_BITS='%s' (expected 8, 15, 1 or 2); keeping 8\n", e);
            return 8;
        }
        return (int) val;
    }();
    return v;
}

static bool fine_down() {
    return activation_bits() == 15 || activation_bits() == 1;
}

// Q6_K up weights keep the 8-bit kernel: with 16 values per scale they already take two multiplies per 32 values, a second
// slice would make it four
static bool fine_up(const ggml_tensor * w_up) {
    return (activation_bits() == 15 || activation_bits() == 2) && w_up->type == GGML_TYPE_Q8_0;
}

static size_t act_bytes(bool fine, int64_t T, int64_t n_sb) {
    return fine ? q15_bytes(T, n_sb) : (size_t) T * (size_t) n_sb * sizeof(Q8SuperBlock);
}

static std::atomic<int64_t> g_n_fused{0};
static std::atomic<int64_t> g_n_fine{0};

static int32_t graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

static bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return true; // fail closed on unallocated tensors
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool op_params_zero(const ggml_tensor * t) {
    for (int k = 0; k < 4; ++k) {
        if (t->op_params[k] != 0) {
            return false;
        }
    }
    return true;
}

static __device__ __forceinline__ void ldmatrix_b_q8(int (&r)[4], const char * ys, int c0, int sp, int lane) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const char * p = ys + (c0 + (lane & 7)) * int(sizeof(Q8SuperBlock)) + 16 + (sp + (lane >> 4)) * 32 + (((lane >> 3) & 1) << 4);
    const uint32_t addr = __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    GGML_UNUSED_VARS(r, ys, c0, sp, lane);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mma_m16n8k16_s8_magic(int (&d)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC_I));
#else
    GGML_UNUSED_VARS(d, a0, a1, b0);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Stage 1: [DSV4_HC_POST ->] RMS_NORM -> MUL(gamma) -> K-major Q8SuperBlock[n_sb_in, T] + row_scale
// =================================================================================================
template <bool DO_POST>
static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_post_norm_q8(
        const float * __restrict__ hx,         // DO_POST: [n_embd, T]
        const float *              residual,   // DO_POST: [n_embd, 4, T] (may alias h_out in-place); !DO_POST: norm input x
        const float * __restrict__ post,       // DO_POST: [4, T]
        float       *              h_out,      // DO_POST: [n_embd, 4, T] (may alias residual in-place)
        const float * __restrict__ gamma,      // [n_embd, 1 or 4]
        Q8SuperBlock * __restrict__ xn_q8,     // K-major: [4 * (n_embd / 128), T]
        float       * __restrict__ row_scale,  // [T, 4]
        const int n_embd,
        const int T,
        const int64_t sx1,
        const int64_t sr1, const int64_t sr2,
        const int64_t sp0, const int64_t sp1,
        const int64_t sh1, const int64_t sh2,
        const int64_t sg1,
        const float eps) {
    constexpr int MAX_ITERS = 4; // supports n_embd up to 4 * 8 * 128 = 4096
    const int s    = blockIdx.x; // 0..3
    const int t    = blockIdx.y; // 0..T-1
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_sb = n_embd >> 7; // n_embd / 128
    const float pw = DO_POST ? post[s * sp0 + (int64_t) t * sp1] : 0.0f;

    const float * hx_t  = DO_POST ? (hx + (int64_t) t * sx1) : nullptr;
    const float * res_r = residual + (int64_t) t * sr2 + (int64_t) s * sr1;
    float       * h_r   = DO_POST ? (h_out + (int64_t) t * sh2 + (int64_t) s * sh1) : nullptr;
    const float * gam_r = gamma + (int64_t) s * sg1;

    float4 v[MAX_ITERS];
    float sq = 0.0f;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int sb = warp + it * 8;
        if (sb < n_sb) {
            const int col = (sb << 7) + (lane << 2);
            float4 xi;
            if constexpr (DO_POST) {
                const float4 bx = *reinterpret_cast<const float4 *>(hx_t + col);
                const float4 rv = *reinterpret_cast<const float4 *>(res_r + col);
                xi.x = bx.x * pw + rv.x;
                xi.y = bx.y * pw + rv.y;
                xi.z = bx.z * pw + rv.z;
                xi.w = bx.w * pw + rv.w;
                *reinterpret_cast<float4 *>(h_r + col) = xi;
            } else {
                xi = *reinterpret_cast<const float4 *>(res_r + col);
            }
            v[it] = xi;
            sq += xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
        }
    }

    sq = warp_reduce_sum(sq);
    __shared__ float s_sum[8];
    if (lane == 0) {
        s_sum[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float tot = lane < 8 ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            const float sc = rsqrtf(tot / (float) n_embd + eps);
            s_sum[0] = sc;
            row_scale[(int64_t) t * HC + s] = sc;
        }
    }
    __syncthreads();
    const float scale = s_sum[0];

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int sb = warp + it * 8;
        if (sb < n_sb) {
            const int col = (sb << 7) + (lane << 2);
            const float4 g = *reinterpret_cast<const float4 *>(gam_r + col);
            const float y0 = (scale * v[it].x) * g.x;
            const float y1 = (scale * v[it].y) * g.y;
            const float y2 = (scale * v[it].z) * g.z;
            const float y3 = (scale * v[it].w) * g.w;

            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

            const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            const float d     = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);

            char4 q;
            q.x = (signed char) roundf(y0 * d_inv);
            q.y = (signed char) roundf(y1 * d_inv);
            q.z = (signed char) roundf(y2 * d_inv);
            q.w = (signed char) roundf(y3 * d_inv);

            // K-major [s * n_sb + sb, t]: coalesced 128B warp write + sequential read in down GEMM
            Q8SuperBlock * out = xn_q8 + (int64_t) (s * n_sb + sb) * T + t;
            reinterpret_cast<char4 *>(out->qs)[lane] = q;
            if ((lane & 7) == 0) {
                out->d[lane >> 3] = d;
            }
        }
    }
}

// =================================================================================================
// Stage 2: Q8_0 hc_down[_inject] IMMA (BM=64, BN=64, 2-stage = 38 KB -> 2 CTAs/SM, STACK:0!)
//   - Zero integer divisions & zero precomputed offset arrays (power-of-2 cp.async lane mapping)
//   - 2-stage overlapped cp.async pipeline + M-tile inner for L2 sharing of xn_q8 across 4 M-tiles
//   - SMEM-staged SiLU epilogue (zero register spill!) into K-major lo_q8 + inline 4-row inject
// =================================================================================================
template <bool HAS_INJ>
static constexpr __host__ __device__ int down_x_rows() { return HAS_INJ ? (BM_DOWN + HC) : BM_DOWN; }

template <bool HAS_INJ>
static constexpr __host__ __device__ int down_stage_bytes() {
    return down_x_rows<HAS_INJ>() * X_ROW_B + BN_DOWN * int(sizeof(Q8SuperBlock));
}

template <bool HAS_INJ>
static constexpr __host__ __device__ int down_smem_bytes() {
    return 2 * down_stage_bytes<HAS_INJ>(); // 38,016 B -> 2 CTAs/SM on Ampere!
}

template <bool HAS_INJ>
static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_down_imma(
        const char         * __restrict__ w,
        const Q8SuperBlock * __restrict__ xn_q8,     // K-major: [ksteps, T]
        Q8SuperBlock       * __restrict__ lo_q8,     // K-major: [R/128, T]
        float              * __restrict__ down_sc,   // HAS_INJ: write scaled inject rows R..R+3
        const int T,
        const int R,
        const int ksteps,
        const size_t row_bytes,
        const int64_t stride_sc,
        const float lo_scale) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int sb = down_stage_bytes<HAS_INJ>();
    constexpr int nb = BN_DOWN / 16; // 4 x 8 tokens per warp (wn = 0..1 -> 32 tokens/warp)
    constexpr int y_base_off = down_x_rows<HAS_INJ>() * X_ROW_B;
    extern __shared__ __align__(16) char smem[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp & 3;   // 0..3 -> 16 rows each (wm 0,1 = sub-block 0; wm 2,3 = sub-block 1)
    const int wn   = warp >> 2;  // 0..1 -> 32 tokens each
    const int g    = lane >> 2;
    const int q    = lane & 3;

    const int n_m_tiles = R / BM_DOWN; // 4 for R=256
    // M-tile inner so all 4 sibling M-tiles for the same 64 tokens share xn_q8 in L2
    const int m_tile = blockIdx.x % n_m_tiles;
    const int n_tile = blockIdx.x / n_m_tiles;
    const int m0     = m_tile * BM_DOWN;
    const int n0     = n_tile * BN_DOWN;

    // Zero-division power-of-2 cp.async mapping:
    //   W: 64 rows x 17 chunks = 4 iters of (16 rows x 16 chunks) + (tid < 64) chunk 16
    //   Y: 64 tokens x 9 chunks = 2 iters of (32 tokens x 8 qs chunks) + (tid < 64) header chunk 0
    const int w_r16 = tid >> 4; // 0..15
    const int w_c16 = tid & 15; // 0..15
    const char * w_g16_base = w + (size_t) (m0 + w_r16) * row_bytes + (size_t) w_c16 * 8;
    const char * w_g17_base = w + (size_t) (m0 + tid)   * row_bytes + 16 * 8;
    const char * wi_base    = HAS_INJ ? (w + (size_t) R * row_bytes) : nullptr;

    const int y_col8 = tid >> 3;        // 0..31
    const int y_c8   = 1 + (tid & 7);   // 1..8

    const auto load_stage = [&](char * stage, const int kk) {
        const size_t k_off = (size_t) kk * (4 * sizeof(block_q8_0));
        const char * wg = w_g16_base + k_off;
        char       * ws = stage + w_r16 * X_ROW_B + w_c16 * 8;
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            cp_async8(ws + grp * (16 * X_ROW_B), wg + (size_t) grp * 16 * row_bytes, true);
        }
        if (tid < BM_DOWN) {
            cp_async8(stage + tid * X_ROW_B + 16 * 8, w_g17_base + k_off, true);
        }
        if constexpr (HAS_INJ) {
            if (m_tile == 0) {
                if (tid < 64) {
                    cp_async8(stage + (BM_DOWN + w_r16) * X_ROW_B + w_c16 * 8,
                              wi_base + (size_t) w_r16 * row_bytes + (size_t) w_c16 * 8 + k_off, true);
                }
                if (tid < HC) {
                    cp_async8(stage + (BM_DOWN + tid) * X_ROW_B + 16 * 8,
                              wi_base + (size_t) tid * row_bytes + 16 * 8 + k_off, true);
                }
            }
        }
        const Q8SuperBlock * y_k = xn_q8 + (int64_t) kk * T;
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
            const int col = g2 * 32 + y_col8;
            const int cg  = n0 + col;
            cp_async16(stage + y_base_off + col * int(sizeof(Q8SuperBlock)) + y_c8 * 16,
                       reinterpret_cast<const char *>(y_k + min(cg, T - 1)) + y_c8 * 16, cg < T);
        }
        if (tid < BN_DOWN) {
            const int cg = n0 + tid;
            cp_async16(stage + y_base_off + tid * int(sizeof(Q8SuperBlock)),
                       reinterpret_cast<const char *>(y_k + min(cg, T - 1)), cg < T);
        }
        cp_commit();
    };

    float acc[nb][4];
#pragma unroll
    for (int j = 0; j < nb; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    float inj_acc[nb][2];
    if constexpr (HAS_INJ) {
#pragma unroll
        for (int j = 0; j < nb; ++j) {
            inj_acc[j][0] = 0.0f;
            inj_acc[j][1] = 0.0f;
        }
    }

    if (ksteps > 0) {
        load_stage(smem, 0);
    }

#pragma unroll 1
    for (int k = 0; k < ksteps; ++k) {
        cp_wait<0>();
        __syncthreads();
        const int next = k + 1;
        if (next < ksteps) {
            load_stage(smem + (next & 1) * sb, next);
        }

        const char * xs = smem + (k & 1) * sb;
        const char * ys = xs + y_base_off;

#pragma unroll
        for (int sp = 0; sp < 4; sp += 2) {
            int   a[2][4];
            float da[2][2];
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const char * rp = xs + (wm * 16 + h * 8 + g) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                    da[s2][h] = __half2float(*(const half *) rp);
                    if (s2 == 1) {
                        a[s2][h]     = ld_qs_s8<true >(rp + 2 + 4 * q);
                        a[s2][2 + h] = ld_qs_s8<true >(rp + 2 + 16 + 4 * q);
                    } else {
                        a[s2][h]     = ld_qs_s8<false>(rp + 2 + 4 * q);
                        a[s2][2 + h] = ld_qs_s8<false>(rp + 2 + 16 + 4 * q);
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < nb; ++j) {
                const int c0 = wn * (BN_DOWN / 2) + j * 8;
                const float2 d0 = *(const float2 *) (ys + (c0 + 2 * q + 0) * int(sizeof(Q8SuperBlock)) + sp * 4);
                const float2 d1 = *(const float2 *) (ys + (c0 + 2 * q + 1) * int(sizeof(Q8SuperBlock)) + sp * 4);
                int bf[4];
                ldmatrix_b_q8(bf, ys, c0, sp, lane);

#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    int d[4];
                    mma_m16n8k32_s8_magic(d, a[s2], bf[2 * s2], bf[2 * s2 + 1]);
                    const float db0 = (s2 == 0) ? d0.x : d0.y;
                    const float db1 = (s2 == 0) ? d1.x : d1.y;
                    const float f0 = __fsub_rn(__int_as_float(d[0]), MAGIC_F);
                    const float f1 = __fsub_rn(__int_as_float(d[1]), MAGIC_F);
                    const float f2 = __fsub_rn(__int_as_float(d[2]), MAGIC_F);
                    const float f3 = __fsub_rn(__int_as_float(d[3]), MAGIC_F);
                    acc[j][0] = __fmaf_rn(__fmul_rn(f0, da[s2][0]), db0, acc[j][0]);
                    acc[j][1] = __fmaf_rn(__fmul_rn(f1, da[s2][0]), db1, acc[j][1]);
                    acc[j][2] = __fmaf_rn(__fmul_rn(f2, da[s2][1]), db0, acc[j][2]);
                    acc[j][3] = __fmaf_rn(__fmul_rn(f3, da[s2][1]), db1, acc[j][3]);
                }
            }

            if constexpr (HAS_INJ) {
                if (m_tile == 0 && wm == 0) {
                    const int ir = min(g, HC - 1);
#pragma unroll
                    for (int s2 = 0; s2 < 2; ++s2) {
                        const char * rp = xs + (BM_DOWN + ir) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                        const float da_i = __half2float(*(const half *) rp);
                        int ai[4];
                        if (s2 == 1) {
                            ai[0] = ld_qs_s8<true >(rp + 2 + 4 * q);
                            ai[2] = ld_qs_s8<true >(rp + 2 + 16 + 4 * q);
                        } else {
                            ai[0] = ld_qs_s8<false>(rp + 2 + 4 * q);
                            ai[2] = ld_qs_s8<false>(rp + 2 + 16 + 4 * q);
                        }
                        ai[1] = ai[0];
                        ai[3] = ai[2];
#pragma unroll
                        for (int j = 0; j < nb; ++j) {
                            const int c0 = wn * (BN_DOWN / 2) + j * 8;
                            int bf[4];
                            ldmatrix_b_q8(bf, ys, c0, sp, lane);
                            const float db0 = *(const float *) (ys + (c0 + 2 * q + 0) * int(sizeof(Q8SuperBlock)) + (sp + s2) * 4);
                            const float db1 = *(const float *) (ys + (c0 + 2 * q + 1) * int(sizeof(Q8SuperBlock)) + (sp + s2) * 4);
                            int di[4];
                            mma_m16n8k32_s8_magic(di, ai, bf[2 * s2], bf[2 * s2 + 1]);
                            const float f0 = __fsub_rn(__int_as_float(di[0]), MAGIC_F);
                            const float f1 = __fsub_rn(__int_as_float(di[1]), MAGIC_F);
                            inj_acc[j][0] = __fmaf_rn(__fmul_rn(f0, da_i), db0, inj_acc[j][0]);
                            inj_acc[j][1] = __fmaf_rn(__fmul_rn(f1, da_i), db1, inj_acc[j][1]);
                        }
                    }
                }
            }
        }
    }

    cp_wait<0>();
    __syncthreads();

    // Write scaled inject rows directly into down_sc[R..R+3]
    if constexpr (HAS_INJ) {
        if (m_tile == 0 && wm == 0 && g < HC) {
            const int row = R + g;
#pragma unroll
            for (int j = 0; j < nb; ++j) {
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int col = n0 + wn * (BN_DOWN / 2) + j * 8 + 2 * q + cc;
                    if (col < T) {
                        down_sc[(int64_t) col * stride_sc + row] = lo_scale * inj_acc[j][cc];
                    }
                }
            }
        }
    }

    // Reuse SMEM for epilogue (22 KB total < 38 KB): store SiLU floats in SMEM instead of 16 regs!
    struct DownEpiSmem {
        float  v_silu[BN_DOWN][64]; // 16,384 B
        float  amax16[BN_DOWN][4];  //  1,024 B
        float  d2[BN_DOWN][2];      //    512 B
        int8_t qs[BN_DOWN][64];     //  4,096 B
    };
    DownEpiSmem & epi = *reinterpret_cast<DownEpiSmem *>(smem);

#pragma unroll
    for (int j = 0; j < nb; ++j) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int col_local = wn * (BN_DOWN / 2) + j * 8 + 2 * q + cc;
            const float v0 = silu_f32(lo_scale * acc[j][0 + cc]);
            const float v1 = silu_f32(lo_scale * acc[j][2 + cc]);
            epi.v_silu[col_local][wm * 16 + 0 + g] = v0;
            epi.v_silu[col_local][wm * 16 + 8 + g] = v1;

            float am16 = fmaxf(fabsf(v0), fabsf(v1));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 4));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 8));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 16));
            if (g == 0) {
                epi.amax16[col_local][wm] = am16;
            }
        }
    }
    __syncthreads();

    const int sub_pair = wm >> 1; // 0 or 1
    const int wm_lo    = sub_pair * 2;
    const int wm_hi    = wm_lo + 1;
#pragma unroll
    for (int j = 0; j < nb; ++j) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int col_local = wn * (BN_DOWN / 2) + j * 8 + 2 * q + cc;
            const float amax  = fmaxf(epi.amax16[col_local][wm_lo], epi.amax16[col_local][wm_hi]);
            const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            const float d     = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
            epi.qs[col_local][wm * 16 + 0 + g] = (int8_t) roundf(epi.v_silu[col_local][wm * 16 + 0 + g] * d_inv);
            epi.qs[col_local][wm * 16 + 8 + g] = (int8_t) roundf(epi.v_silu[col_local][wm * 16 + 8 + g] * d_inv);
            if ((wm & 1) == 0 && g == 0) {
                epi.d2[col_local][sub_pair] = d;
            }
        }
    }
    __syncthreads();

    // Coalesced stores into K-major lo_q8[sb_lo, T] (disjoint halves for even/odd m_tile!)
    const int sb_lo   = m_tile >> 1;
    const int half_lo = m_tile & 1;
    Q8SuperBlock * lo_k = lo_q8 + (int64_t) sb_lo * T;
    {
        const int col = tid >> 2;
        const int c16 = tid & 3;
        const int cg  = n0 + col;
        if (cg < T) {
            const uint4 val = reinterpret_cast<const uint4 *>(epi.qs[col])[c16];
            reinterpret_cast<uint4 *>(lo_k[cg].qs + half_lo * 64)[c16] = val;
        }
    }
    if (tid < BN_DOWN) {
        const int cg = n0 + tid;
        if (cg < T) {
            *reinterpret_cast<float2 *>(lo_k[cg].d + half_lo * 2) = *reinterpret_cast<const float2 *>(epi.d2[tid]);
        }
    }
#else
    GGML_UNUSED_VARS(w, xn_q8, lo_q8, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Stage 3A: Q8_0 hc_up IMMA + direct gated DSV4_HC_PRE epilogue (27.6 KB -> 64 KB L1, STACK:0!)
// =================================================================================================
static constexpr int UP_Q8_SMEM_BYTES = BM_UP * X_ROW_B + BN_UP * int(sizeof(Q8SuperBlock)); // 27,648 B

static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_up_pre_q8_0(
        const char         * __restrict__ w,
        const Q8SuperBlock * __restrict__ lo_q8,     // K-major: [ksteps, T]
        const float        * __restrict__ x_in,
        const float        * __restrict__ row_scale,
        const float        * __restrict__ gamma,
        float              * __restrict__ mixed,
        const int n_embd,
        const int T,
        const int ksteps,
        const size_t row_bytes,
        const int64_t sx1, const int64_t sx2,
        const int64_t sg1,
        const int64_t sd1,
        const float pre_scale) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int nb = BN_UP / 32; // 2
    constexpr int y_base_off = BM_UP * X_ROW_B;
    extern __shared__ __align__(16) char smem[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp & 1;   // 0..1 -> 16 e-positions across all 4 streams
    const int wn   = warp >> 1;  // 0..3 -> 16 tokens
    const int g    = lane >> 2;
    const int q    = lane & 3;

    // Grouped rasterization for L2 reuse of W_up and lo_q8
    const int n_eb      = n_embd / E_TILE;
    const int n_tb      = (T + BN_UP - 1) / BN_UP;
    const int bid       = blockIdx.x;
    const int per_group = GROUP_E * n_tb;
    const int group     = bid / per_group;
    const int first_e   = group * GROUP_E;
    const int ge        = min(n_eb - first_e, GROUP_E);
    const int in_grp    = bid - group * per_group;
    const int eb        = first_e + in_grp % ge;
    const int tb        = in_grp / ge;
    const int e0        = eb * E_TILE;
    const int t0        = tb * BN_UP;

    const int w_r16 = tid >> 4;
    const int w_c16 = tid & 15;
    const size_t stream_bytes = (size_t) n_embd * row_bytes;
    const char * w_e0 = w + (size_t) e0 * row_bytes;

    const int y_col8 = tid >> 3;
    const int y_c8   = 1 + (tid & 7);

    float acc[HC][nb][4];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
#pragma unroll
        for (int j = 0; j < nb; ++j) {
            acc[c][j][0] = 0.0f; acc[c][j][1] = 0.0f; acc[c][j][2] = 0.0f; acc[c][j][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int k = 0; k < ksteps; ++k) {
        const size_t k_off = (size_t) k * (4 * sizeof(block_q8_0));
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const char * ws_base = w_e0 + (size_t) s * stream_bytes + k_off;
            cp_async8(smem + (s * 32 +  0 + w_r16) * X_ROW_B + w_c16 * 8,
                      ws_base + (size_t) ( 0 + w_r16) * row_bytes + (size_t) w_c16 * 8, true);
            cp_async8(smem + (s * 32 + 16 + w_r16) * X_ROW_B + w_c16 * 8,
                      ws_base + (size_t) (16 + w_r16) * row_bytes + (size_t) w_c16 * 8, true);
        }
        if (tid < BM_UP) {
            const int s = tid >> 5;
            const int e = tid & 31;
            cp_async8(smem + tid * X_ROW_B + 16 * 8,
                      w_e0 + (size_t) s * stream_bytes + (size_t) e * row_bytes + 16 * 8 + k_off, true);
        }

        const Q8SuperBlock * y_k = lo_q8 + (int64_t) k * T;
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
            const int col = g2 * 32 + y_col8;
            const int cg  = t0 + col;
            cp_async16(smem + y_base_off + col * int(sizeof(Q8SuperBlock)) + y_c8 * 16,
                       reinterpret_cast<const char *>(y_k + min(cg, T - 1)) + y_c8 * 16, cg < T);
        }
        if (tid < BN_UP) {
            const int cg = t0 + tid;
            cp_async16(smem + y_base_off + tid * int(sizeof(Q8SuperBlock)),
                       reinterpret_cast<const char *>(y_k + min(cg, T - 1)), cg < T);
        }

        cp_commit();
        cp_wait<0>();
        __syncthreads();

        const char * xs = smem;
        const char * ys = smem + y_base_off;

#pragma unroll
        for (int sp = 0; sp < 4; sp += 2) {
            int    bf_all[nb][4];
            float2 d0_all[nb], d1_all[nb];
#pragma unroll
            for (int j = 0; j < nb; ++j) {
                const int c0 = wn * (BN_UP / 4) + j * 8;
                d0_all[j] = *(const float2 *) (ys + (c0 + 2 * q + 0) * int(sizeof(Q8SuperBlock)) + sp * 4);
                d1_all[j] = *(const float2 *) (ys + (c0 + 2 * q + 1) * int(sizeof(Q8SuperBlock)) + sp * 4);
                ldmatrix_b_q8(bf_all[j], ys, c0, sp, lane);
            }

#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const char * rp0 = xs + (c * E_TILE + wm * 16 + g    ) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                    const char * rp1 = xs + (c * E_TILE + wm * 16 + g + 8) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                    const float da0 = __half2float(*(const half *) rp0);
                    const float da1 = __half2float(*(const half *) rp1);
                    int a[4];
                    if (s2 == 1) {
                        a[0] = ld_qs_s8<true >(rp0 + 2 + 4 * q);
                        a[1] = ld_qs_s8<true >(rp1 + 2 + 4 * q);
                        a[2] = ld_qs_s8<true >(rp0 + 2 + 16 + 4 * q);
                        a[3] = ld_qs_s8<true >(rp1 + 2 + 16 + 4 * q);
                    } else {
                        a[0] = ld_qs_s8<false>(rp0 + 2 + 4 * q);
                        a[1] = ld_qs_s8<false>(rp1 + 2 + 4 * q);
                        a[2] = ld_qs_s8<false>(rp0 + 2 + 16 + 4 * q);
                        a[3] = ld_qs_s8<false>(rp1 + 2 + 16 + 4 * q);
                    }
#pragma unroll
                    for (int j = 0; j < nb; ++j) {
                        int d[4];
                        mma_m16n8k32_s8_magic(d, a, bf_all[j][2 * s2], bf_all[j][2 * s2 + 1]);
                        const float db0 = (s2 == 0) ? d0_all[j].x : d0_all[j].y;
                        const float db1 = (s2 == 0) ? d1_all[j].x : d1_all[j].y;
                        const float f0 = __fsub_rn(__int_as_float(d[0]), MAGIC_F);
                        const float f1 = __fsub_rn(__int_as_float(d[1]), MAGIC_F);
                        const float f2 = __fsub_rn(__int_as_float(d[2]), MAGIC_F);
                        const float f3 = __fsub_rn(__int_as_float(d[3]), MAGIC_F);
                        acc[c][j][0] = __fmaf_rn(__fmul_rn(f0, da0), db0, acc[c][j][0]);
                        acc[c][j][1] = __fmaf_rn(__fmul_rn(f1, da0), db1, acc[c][j][1]);
                        acc[c][j][2] = __fmaf_rn(__fmul_rn(f2, da1), db0, acc[c][j][2]);
                        acc[c][j][3] = __fmaf_rn(__fmul_rn(f3, da1), db1, acc[c][j][3]);
                    }
                }
            }
        }
        if (k + 1 < ksteps) {
            __syncthreads();
        }
    }

    up_pre_direct_epilogue(acc, x_in, row_scale, gamma, mixed,
        e0, t0, T, sx1, sx2, sg1, sd1, pre_scale, warp, lane);
#else
    GGML_UNUSED_VARS(w, lo_q8, x_in, row_scale, gamma, mixed, n_embd, T, ksteps, row_bytes, sx1, sx2, sg1, sd1, pre_scale);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Stage 3B: Q6_K hc_up IMMA + direct gated DSV4_HC_PRE epilogue (31.7 KB -> 64 KB L1, STACK:0!)
// =================================================================================================
static constexpr int Q6_Q_STRIDE = 36; // 32 int32s (128 B) + 4 pad -> 0 bank conflicts

struct UpQ6Smem {
    int32_t      sA_q[BM_UP][Q6_Q_STRIDE]; // 18,432 B
    float        sA_ds[BM_UP][8];          //  4,096 B
    Q8SuperBlock sB[BN_UP];                //  9,216 B -> 31,744 B (2 CTAs/SM in 64 KB carveout!)
};

static __device__ __forceinline__ uint32_t load_u32_b2(const uint8_t * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_up_pre_q6_k(
        const char         * __restrict__ w,
        const Q8SuperBlock * __restrict__ lo_q8,     // K-major: [ksteps, T]
        const float        * __restrict__ x_in,
        const float        * __restrict__ row_scale,
        const float        * __restrict__ gamma,
        float              * __restrict__ mixed,
        const int n_embd,
        const int T,
        const int ksteps,        // R / 128 (always even since R % 256 == 0)
        const size_t row_bytes,
        const int64_t sx1, const int64_t sx2,
        const int64_t sg1,
        const int64_t sd1,
        const float pre_scale) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int nb = BN_UP / 32; // 2
    extern __shared__ __align__(16) char smem_raw[];
    UpQ6Smem & sm = *reinterpret_cast<UpQ6Smem *>(smem_raw);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp & 1;
    const int wn   = warp >> 1;
    const int g    = lane >> 2;
    const int q    = lane & 3;

    const int n_eb      = n_embd / E_TILE;
    const int n_tb      = (T + BN_UP - 1) / BN_UP;
    const int bid       = blockIdx.x;
    const int per_group = GROUP_E * n_tb;
    const int group     = bid / per_group;
    const int first_e   = group * GROUP_E;
    const int ge        = min(n_eb - first_e, GROUP_E);
    const int in_grp    = bid - group * per_group;
    const int eb        = first_e + in_grp % ge;
    const int tb        = in_grp / ge;
    const int e0        = eb * E_TILE;
    const int t0        = tb * BN_UP;

    const int y_col8 = tid >> 3;
    const int y_c8   = 1 + (tid & 7);

    float acc[HC][nb][4];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
#pragma unroll
        for (int j = 0; j < nb; ++j) {
            acc[c][j][0] = 0.0f; acc[c][j][1] = 0.0f; acc[c][j][2] = 0.0f; acc[c][j][3] = 0.0f;
        }
    }

    const int u_row   = tid >> 1; // 0..127
    const int u_half  = tid & 1;  // 0..1
    const int u_s     = u_row >> 5;
    const int u_e     = e0 + (u_row & 31);
    const char * w_row_base = w + ((size_t) u_s * (size_t) n_embd + (size_t) u_e) * row_bytes;

#pragma unroll 1
    for (int kk = 0; kk < ksteps; ++kk) {
        const Q8SuperBlock * y_k = lo_q8 + (int64_t) kk * T;
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
            const int col = g2 * 32 + y_col8;
            const int cg  = t0 + col;
            cp_async16(reinterpret_cast<char *>(&sm.sB[col]) + y_c8 * 16,
                       reinterpret_cast<const char *>(y_k + min(cg, T - 1)) + y_c8 * 16, cg < T);
        }
        if (tid < BN_UP) {
            const int cg = t0 + tid;
            cp_async16(reinterpret_cast<char *>(&sm.sB[tid]),
                       reinterpret_cast<const char *>(y_k + min(cg, T - 1)), cg < T);
        }
        cp_commit();

        const block_q6_K * blk = reinterpret_cast<const block_q6_K *>(w_row_base) + (kk >> 1);
        const int h_off = (kk & 1);
        const uint8_t * ql = blk->ql + h_off * 64 + u_half * 16;
        const uint8_t * qh = blk->qh + h_off * 32 + u_half * 16;
        const int8_t  * sc = blk->scales + h_off * 8;
        const float d_w    = __half2float(blk->d);

        sm.sA_ds[u_row][u_half + 0] = d_w * (float) sc[u_half + 0];
        sm.sA_ds[u_row][u_half + 2] = d_w * (float) sc[u_half + 2];
        sm.sA_ds[u_row][u_half + 4] = d_w * (float) sc[u_half + 4];
        sm.sA_ds[u_row][u_half + 6] = d_w * (float) sc[u_half + 6];

        const int dst_w = u_half * 4;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t ql0 = load_u32_b2(ql + p * 4);
            const uint32_t ql1 = load_u32_b2(ql + 32 + p * 4);
            const uint32_t qhv = load_u32_b2(qh + p * 4);
            const int32_t q1 = __vsub4(((ql0     ) & 0x0F0F0F0Fu) | ((qhv << 4) & 0x30303030u), 0x20202020u);
            const int32_t q2 = __vsub4(((ql1     ) & 0x0F0F0F0Fu) | ((qhv << 2) & 0x30303030u), 0x20202020u);
            const int32_t q3 = __vsub4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qhv     ) & 0x30303030u), 0x20202020u);
            const int32_t q4 = __vsub4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qhv >> 2) & 0x30303030u), 0x20202020u);
            sm.sA_q[u_row][dst_w +  0 + p] = q1;
            sm.sA_q[u_row][dst_w +  8 + p] = q2;
            sm.sA_q[u_row][dst_w + 16 + p] = q3;
            sm.sA_q[u_row][dst_w + 24 + p] = q4;
        }

        cp_wait<0>();
        __syncthreads();

        const char * ys = reinterpret_cast<const char *>(sm.sB);

#pragma unroll
        for (int sp = 0; sp < 4; sp += 2) {
            int    bf_all[nb][4];
            float2 d0_all[nb], d1_all[nb];
#pragma unroll
            for (int j = 0; j < nb; ++j) {
                const int c0 = wn * (BN_UP / 4) + j * 8;
                d0_all[j] = *(const float2 *) (ys + (c0 + 2 * q + 0) * int(sizeof(Q8SuperBlock)) + sp * 4);
                d1_all[j] = *(const float2 *) (ys + (c0 + 2 * q + 1) * int(sizeof(Q8SuperBlock)) + sp * 4);
                ldmatrix_b_q8(bf_all[j], ys, c0, sp, lane);
            }

#pragma unroll
            for (int so = 0; so < 4; ++so) {
                const int sub = sp * 2 + so;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const int r0 = c * E_TILE + wm * 16 + g;
                    const int r1 = r0 + 8;
                    const int a0 = sm.sA_q[r0][sub * 4 + q];
                    const int a1 = sm.sA_q[r1][sub * 4 + q];
                    const float da0 = sm.sA_ds[r0][sub];
                    const float da1 = sm.sA_ds[r1][sub];
#pragma unroll
                    for (int j = 0; j < nb; ++j) {
                        int d[4];
                        mma_m16n8k16_s8_magic(d, a0, a1, bf_all[j][so]);
                        const float db0 = (so < 2) ? d0_all[j].x : d0_all[j].y;
                        const float db1 = (so < 2) ? d1_all[j].x : d1_all[j].y;
                        const float f0 = __fsub_rn(__int_as_float(d[0]), MAGIC_F);
                        const float f1 = __fsub_rn(__int_as_float(d[1]), MAGIC_F);
                        const float f2 = __fsub_rn(__int_as_float(d[2]), MAGIC_F);
                        const float f3 = __fsub_rn(__int_as_float(d[3]), MAGIC_F);
                        acc[c][j][0] = __fmaf_rn(__fmul_rn(f0, da0), db0, acc[c][j][0]);
                        acc[c][j][1] = __fmaf_rn(__fmul_rn(f1, da0), db1, acc[c][j][1]);
                        acc[c][j][2] = __fmaf_rn(__fmul_rn(f2, da1), db0, acc[c][j][2]);
                        acc[c][j][3] = __fmaf_rn(__fmul_rn(f3, da1), db1, acc[c][j][3]);
                    }
                }
            }
        }
        if (kk + 1 < ksteps) {
            __syncthreads();
        }
    }

    up_pre_direct_epilogue(acc, x_in, row_scale, gamma, mixed,
        e0, t0, T, sx1, sx2, sg1, sd1, pre_scale, warp, lane);
#else
    GGML_UNUSED_VARS(w, lo_q8, x_in, row_scale, gamma, mixed, n_embd, T, ksteps, row_bytes, sx1, sx2, sg1, sd1, pre_scale);
    NO_DEVICE_CODE;
#endif
}

template <bool HAS_INJ>
static void launch_down(
        const char * w, const Q8SuperBlock * xn_q8, Q8SuperBlock * lo_q8, float * down_sc,
        int T, int R, int ksteps, size_t row_bytes, int64_t stride_sc, float lo_scale, cudaStream_t stream) {
    constexpr int smem = down_smem_bytes<HAS_INJ>();
    CUDA_SET_SHARED_MEMORY_LIMIT((k_hc_pf_down_imma<HAS_INJ>), smem);
    const int n_m = R / BM_DOWN;
    const int n_n = (T + BN_DOWN - 1) / BN_DOWN;
    const dim3 grid((unsigned) (n_m * n_n), 1, 1);
    k_hc_pf_down_imma<HAS_INJ><<<grid, NTHREADS, smem, stream>>>(
        w, xn_q8, lo_q8, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale);
}

static void launch_up_q8(
        const char * w, const Q8SuperBlock * lo_q8, const float * x_in, const float * row_scale,
        const float * gamma, float * mixed, int n_embd, int T, int ksteps, size_t row_bytes,
        int64_t sx1, int64_t sx2, int64_t sg1, int64_t sd1, float pre_scale, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT(k_hc_pf_up_pre_q8_0, UP_Q8_SMEM_BYTES);
    const int n_eb = n_embd / E_TILE;
    const int n_tb = (T + BN_UP - 1) / BN_UP;
    const dim3 grid((unsigned) (n_eb * n_tb), 1, 1);
    k_hc_pf_up_pre_q8_0<<<grid, NTHREADS, UP_Q8_SMEM_BYTES, stream>>>(
        w, lo_q8, x_in, row_scale, gamma, mixed, n_embd, T, ksteps, row_bytes, sx1, sx2, sg1, sd1, pre_scale);
}

static void launch_up_q6(
        const char * w, const Q8SuperBlock * lo_q8, const float * x_in, const float * row_scale,
        const float * gamma, float * mixed, int n_embd, int T, int ksteps, size_t row_bytes,
        int64_t sx1, int64_t sx2, int64_t sg1, int64_t sd1, float pre_scale, cudaStream_t stream) {
    constexpr int smem = sizeof(UpQ6Smem);
    CUDA_SET_SHARED_MEMORY_LIMIT(k_hc_pf_up_pre_q6_k, smem);
    const int n_eb = n_embd / E_TILE;
    const int n_tb = (T + BN_UP - 1) / BN_UP;
    const dim3 grid((unsigned) (n_eb * n_tb), 1, 1);
    k_hc_pf_up_pre_q6_k<<<grid, NTHREADS, smem, stream>>>(
        w, lo_q8, x_in, row_scale, gamma, mixed, n_embd, T, ksteps, row_bytes, sx1, sx2, sg1, sd1, pre_scale);
}

} // namespace hcpf

int64_t ggml_cuda_hc_prefill_count(bool fine) {
    return (fine ? hcpf::g_n_fine : hcpf::g_n_fused).load(std::memory_order_relaxed);
}

int ggml_cuda_hc_prefill_fine_scratch(const ggml_tensor * hc_pre, size_t (&bytes)[3]) {
    if (!hcpf::enabled() || hcpf::activation_bits() == 8 || hc_pre->op != GGML_OP_DSV4_HC_PRE ||
            ggml_get_op_params_i32(hc_pre, 1) == 0) {
        return 0;
    }
    const auto skip_views = [](const ggml_tensor * t) {
        while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };
    const ggml_tensor * xn = hc_pre->src[0];
    const ggml_tensor * up = skip_views(hc_pre->src[1]);
    if (xn == nullptr || xn->ne[1] != hcpf::HC || xn->ne[2] < hcpf::min_tokens() || up == nullptr || up->op != GGML_OP_MUL_MAT ||
            (up->src[0]->type != GGML_TYPE_Q8_0 && up->src[0]->type != GGML_TYPE_Q6_K)) {
        return 0;
    }
    // the sizes the fusion takes, and a mode that changes something for this up weight
    const int64_t n_embd = xn->ne[0];
    const int64_t R      = up->src[0]->ne[0];
    if (xn->ne[2] > 65535 || n_embd < 256 || n_embd > 4096 || n_embd % 128 != 0 || R < 128 || R > 512 || R % 128 != 0 ||
            (up->src[0]->type == GGML_TYPE_Q6_K && R % 256 != 0) || (!hcpf::fine_down() && !hcpf::fine_up(up->src[0]))) {
        return 0;
    }
    const ggml_tensor * silu = up->src[1];
    const ggml_tensor * sc   = silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU ? skip_views(silu->src[0]) : nullptr;
    const ggml_tensor * down = sc != nullptr && sc->op == GGML_OP_SCALE ? sc->src[0] : nullptr;
    if (down == nullptr || down->op != GGML_OP_MUL_MAT || down->src[0]->type != GGML_TYPE_Q8_0) {
        return 0;
    }
    const int64_t T = xn->ne[2];
    bytes[0] = hcpf::act_bytes(hcpf::fine_down(), T, hcpf::HC * xn->ne[0] / hcpf::QK_SB);
    bytes[1] = (size_t) T * hcpf::HC * sizeof(float);
    bytes[2] = hcpf::act_bytes(hcpf::fine_up(up->src[0]), T, up->src[0]->ne[0] / hcpf::QK_SB);
    return 3;
}

int ggml_cuda_try_fuse_hc_prefill(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        ggml_cuda_hc_pf_is_local_fn is_local) {
    if (!hcpf::enabled() || !ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }
    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev_info.cc) || dev_info.cc < GGML_CUDA_CC_AMPERE || dev_info.warp_size != 32) {
        return -1;
    }

    const ggml_tensor * node  = cgraph->nodes[i];
    const ggml_tensor * hpost = nullptr;
    int n = i;
    if (node->op == GGML_OP_DSV4_HC_POST) {
        hpost = node;
        n     = i + 1;
    } else if (node->op != GGML_OP_RMS_NORM) {
        return -1;
    }
    if (n + 6 >= cgraph->n_nodes) {
        return -1;
    }

    const ggml_tensor * norm = cgraph->nodes[n];
    const ggml_tensor * mul  = cgraph->nodes[n + 1];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            (hpost != nullptr && norm->src[0] != hpost) ||
            (mul->src[0] != norm && mul->src[1] != norm)) {
        return -1;
    }
    if ((norm->flags & GGML_TENSOR_FLAG_OUTPUT) || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    if (hcpf::graph_use_count(cgraph, norm) != 1) {
        return -1;
    }

    const ggml_tensor * x_in  = norm->src[0];
    const ggml_tensor * gamma = (mul->src[0] == norm) ? mul->src[1] : mul->src[0];
    if (!x_in || !gamma || x_in->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return -1;
    }

    const int64_t n_embd = x_in->ne[0];
    const int64_t hc     = x_in->ne[1];
    const int64_t T      = x_in->ne[2];
    const int     min_t  = hcpf::min_tokens();
    if (hc != hcpf::HC || x_in->ne[3] != 1 || n_embd < 256 || n_embd > 4096 || (n_embd % 128) != 0 ||
            T < 16 || T > 65535) {
        return -1;
    }
    if (T < min_t) {
        static std::atomic<bool> logged_skip{false};
        if (!logged_skip.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[HC-PF-MINT] skipping hc_prefill_fast for small T=%lld < min_T=%d\n",
                (long long) T, min_t);
        }
        return -1;
    }
    if (!ggml_is_contiguous(mul) || x_in->nb[0] != sizeof(float) ||
            ((uintptr_t) x_in->data & 15u) != 0u || (x_in->nb[1] & 15u) != 0u || (x_in->nb[2] & 15u) != 0u) {
        return -1;
    }
    if (gamma->nb[0] != sizeof(float) || gamma->ne[0] != n_embd ||
            (gamma->ne[1] != 1 && gamma->ne[1] != hcpf::HC) || gamma->ne[2] != 1 || gamma->ne[3] != 1 ||
            ((uintptr_t) gamma->data & 15u) != 0u || (gamma->ne[1] > 1 && (gamma->nb[1] & 15u) != 0u)) {
        return -1;
    }
    if (hpost != nullptr) {
        const ggml_tensor * hx  = hpost->src[0];
        const ggml_tensor * res = hpost->src[1];
        const ggml_tensor * pw  = hpost->src[2];
        if (hpost->src[3] != nullptr || hpost->type != GGML_TYPE_F32 ||
                !hx || !res || !pw || hx->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || pw->type != GGML_TYPE_F32 ||
                hpost->ne[3] != 1 || hpost->ne[0] != hx->ne[0] || hpost->ne[1] != res->ne[1] || hpost->ne[2] != hx->ne[1] ||
                hx->ne[0] != n_embd || hx->ne[1] != T || hx->ne[2] != 1 || hx->ne[3] != 1 ||
                res->ne[0] != n_embd || res->ne[1] != hcpf::HC || res->ne[2] != T || res->ne[3] != 1 ||
                pw->ne[0] != hcpf::HC || pw->ne[1] != T || pw->ne[2] != 1 || pw->ne[3] != 1 ||
                (hpost->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                hx->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) ||
                ((uintptr_t) hx->data & 15u) != 0u || (hx->nb[1] & 15u) != 0u ||
                ((uintptr_t) res->data & 15u) != 0u || (res->nb[1] & 15u) != 0u || (res->nb[2] & 15u) != 0u ||
                (pw->nb[0] % sizeof(float)) != 0 || (pw->nb[1] % sizeof(float)) != 0) {
            return -1;
        }
    }

    // Walk forward from n + 2 to match the contiguous HC prefill subgraph:
    //   mul -> [RESHAPE/VIEW aliases] -> down_mm(Q8_0) -> down_sc(SCALE) -> [lo_v(VIEW)] ->
    //   lo_silu(SILU) -> up_mm(Q8_0|Q6_K) -> [RESHAPE/VIEW aliases] -> hc_pre(DSV4_HC_PRE gated)
    const ggml_tensor * mul_aliases[8];
    int n_mul_alias = 0;
    mul_aliases[n_mul_alias++] = mul;
    const auto is_mul_alias = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_mul_alias; ++k) {
            if (mul_aliases[k] == t) return true;
        }
        return false;
    };

    const ggml_tensor * up_aliases[8];
    int n_up_alias = 0;
    const auto is_up_alias = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_up_alias; ++k) {
            if (up_aliases[k] == t) return true;
        }
        return false;
    };

    const ggml_tensor * down_mm  = nullptr;
    const ggml_tensor * down_sc  = nullptr;
    const ggml_tensor * lo_v     = nullptr;
    const ggml_tensor * lo_silu  = nullptr;
    const ggml_tensor * up_mm    = nullptr;
    ggml_tensor       * hc_pre   = nullptr;
    int                 hc_pre_idx = -1;

    const int scan_end = std::min(cgraph->n_nodes, n + 24);
    for (int j = n + 2; j < scan_end; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) {
            if (t->type == GGML_TYPE_F32 && t->src[0] != nullptr && is_mul_alias(t->src[0]) && t->view_offs == 0 &&
                    ggml_is_contiguous(t) && ggml_nelements(t) == ggml_nelements(mul) &&
                    !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                if (n_mul_alias == 8) return -1;
                mul_aliases[n_mul_alias++] = t;
                continue;
            }
            if (down_sc != nullptr && lo_v == nullptr && t->op == GGML_OP_VIEW && t->type == GGML_TYPE_F32 &&
                    t->src[0] == down_sc && t->view_src == down_sc &&
                    t->view_offs == 0 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                lo_v = t;
                continue;
            }
            if (down_sc != nullptr && down_sc->ne[0] >= hcpf::HC && t->op == GGML_OP_VIEW &&
                    t->type == GGML_TYPE_F32 && t->src[0] == down_sc && t->view_src == down_sc &&
                    t->view_offs >= (size_t) (down_sc->ne[0] - hcpf::HC) * sizeof(float)) {
                continue;
            }
            if (up_mm != nullptr && t->type == GGML_TYPE_F32 && t->src[0] != nullptr && is_up_alias(t->src[0]) && t->view_offs == 0 &&
                    ggml_is_contiguous(t) && ggml_nelements(t) == ggml_nelements(up_mm) &&
                    !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                if (n_up_alias == 8) return -1;
                up_aliases[n_up_alias++] = t;
                continue;
            }
            return -1;
        }
        if (down_mm == nullptr && t->op == GGML_OP_MUL_MAT && t->src[1] != nullptr && is_mul_alias(t->src[1])) {
            down_mm = t;
            continue;
        }
        if (down_mm != nullptr && down_sc == nullptr && t->op == GGML_OP_SCALE && t->src[0] == down_mm) {
            down_sc = t;
            continue;
        }
        if (down_sc != nullptr && lo_silu == nullptr && t->op == GGML_OP_UNARY &&
                ggml_get_unary_op(t) == GGML_UNARY_OP_SILU &&
                (t->src[0] == (lo_v != nullptr ? lo_v : down_sc))) {
            lo_silu = t;
            continue;
        }
        if (lo_silu != nullptr && up_mm == nullptr && t->op == GGML_OP_MUL_MAT && t->src[1] == lo_silu) {
            up_mm = t;
            up_aliases[n_up_alias++] = up_mm;
            continue;
        }
        if (up_mm != nullptr && t->op == GGML_OP_DSV4_HC_PRE &&
                t->src[0] != nullptr && is_mul_alias(t->src[0]) &&
                t->src[1] != nullptr && is_up_alias(t->src[1])) {
            hc_pre     = t;
            hc_pre_idx = j;
            break;
        }
        return -1;
    }
    if (hc_pre == nullptr || down_mm == nullptr || down_sc == nullptr || lo_silu == nullptr || up_mm == nullptr) {
        return -1;
    }

    if ((down_mm->flags & GGML_TENSOR_FLAG_OUTPUT) || (down_sc->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (lo_silu->flags & GGML_TENSOR_FLAG_OUTPUT) || (up_mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    if (hcpf::graph_use_count(cgraph, down_mm) != 1 || hcpf::graph_use_count(cgraph, lo_silu) != 1) {
        return -1;
    }
    if (lo_v != nullptr && hcpf::graph_use_count(cgraph, lo_v) != 1) {
        return -1;
    }

    {
        int64_t want = 0, seen = 0;
        for (int k = 0; k < n_mul_alias; ++k) want += hcpf::graph_use_count(cgraph, mul_aliases[k]);
        for (int j = n + 2; j <= hc_pre_idx; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s] != nullptr && is_mul_alias(t->src[s])) seen++;
            }
        }
        if (seen != want) return -1;
    }
    {
        int64_t want = 0, seen = 0;
        for (int k = 0; k < n_up_alias; ++k) want += hcpf::graph_use_count(cgraph, up_aliases[k]);
        for (int j = n + 2; j <= hc_pre_idx; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s] != nullptr && is_up_alias(t->src[s])) seen++;
            }
        }
        if (seen != want) return -1;
    }

    const ggml_tensor * w_down = down_mm->src[0];
    const ggml_tensor * w_up   = up_mm->src[0];
    if (!w_down || !w_up || w_down->type != GGML_TYPE_Q8_0 ||
            (w_up->type != GGML_TYPE_Q8_0 && w_up->type != GGML_TYPE_Q6_K)) {
        return -1;
    }
    if (!hcpf::op_params_zero(down_mm) || !hcpf::op_params_zero(up_mm) ||
            down_mm->src[2] != nullptr || down_mm->src[3] != nullptr ||
            up_mm->src[2] != nullptr || up_mm->src[3] != nullptr) {
        return -1;
    }
    if (ggml_cuda_q8p_touches(w_down) || ggml_cuda_q8p_touches(w_up)) {
        return -1;
    }
    if (!is_local(ctx, w_down) || !is_local(ctx, w_up) ||
            !is_local(ctx, x_in) || !is_local(ctx, gamma) ||
            !is_local(ctx, down_sc) || !is_local(ctx, hc_pre) ||
            (hpost != nullptr && (!is_local(ctx, hpost->src[0]) || !is_local(ctx, hpost->src[1]) || !is_local(ctx, hpost->src[2])))) {
        return -1;
    }

    const int64_t hc_dim = hcpf::HC * n_embd;
    const int64_t R      = w_up->ne[0];
    const int64_t hc_inj = w_down->ne[1] - R;
    if (R < 128 || R > 512 || (R % 128) != 0 || (w_up->type == GGML_TYPE_Q6_K && (R % 256) != 0)) {
        return -1;
    }
    if (hc_inj != 0 && hc_inj != hcpf::HC) {
        return -1;
    }
    if ((hc_inj == 0) != (lo_v == nullptr)) {
        return -1;
    }
    const size_t down_row_min = (size_t) (hc_dim / QK8_0) * sizeof(block_q8_0);
    if (w_down->ne[0] != hc_dim || w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
            w_down->nb[0] != sizeof(block_q8_0) || w_down->nb[1] < down_row_min ||
            (((uintptr_t) w_down->data | w_down->nb[1]) & 7u) != 0u) {
        return -1;
    }
    if (w_up->ne[1] != hc_dim || w_up->ne[2] != 1 || w_up->ne[3] != 1) {
        return -1;
    }
    if (w_up->type == GGML_TYPE_Q8_0) {
        const size_t up_row_min = (size_t) (R / QK8_0) * sizeof(block_q8_0);
        if (w_up->nb[0] != sizeof(block_q8_0) || w_up->nb[1] < up_row_min ||
                (((uintptr_t) w_up->data | w_up->nb[1]) & 7u) != 0u) {
            return -1;
        }
    } else {
        const size_t up_row_min = (size_t) (R / QK_K) * sizeof(block_q6_K);
        if (w_up->nb[0] != sizeof(block_q6_K) || w_up->nb[1] < up_row_min ||
                (((uintptr_t) w_up->data | w_up->nb[1]) & 1u) != 0u) {
            return -1;
        }
    }

    if (down_sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(down_sc) ||
            down_sc->ne[0] != R + hc_inj || down_sc->ne[1] != T || down_sc->ne[2] != 1 || down_sc->ne[3] != 1 ||
            ggml_get_op_params_f32(down_sc, 1) != 0.0f) {
        return -1;
    }
    if (lo_v != nullptr) {
        if (lo_v->ne[0] != R || lo_v->ne[1] != T || lo_v->ne[2] != 1 || lo_v->ne[3] != 1 ||
                lo_v->nb[0] != sizeof(float) || lo_v->nb[1] != down_sc->nb[1]) {
            return -1;
        }
    }

    {
        const int32_t want = hcpf::graph_use_count(cgraph, down_sc);
        if (hc_inj == 0) {
            if (want != 1) return -1;
        } else {
            int32_t ok_uses = 1; // lo_v
            for (int j = n + 2; j < cgraph->n_nodes; ++j) {
                const ggml_tensor * t = cgraph->nodes[j];
                if (t == lo_v) continue;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (t->src[s] == down_sc) {
                        if (t->op != GGML_OP_VIEW || t->view_src != down_sc || t->type != GGML_TYPE_F32 ||
                                t->nb[0] != sizeof(float) || (t->view_offs % sizeof(float)) != 0 ||
                                t->ne[0] < 1 || t->ne[0] > hc_inj || t->ne[1] < 1 || t->ne[1] > T ||
                                t->ne[2] != 1 || t->ne[3] != 1 ||
                                (t->ne[1] > 1 && t->nb[1] != down_sc->nb[1]) ||
                                t->view_offs < (size_t) R * sizeof(float) ||
                                t->view_offs + (size_t) t->ne[0] * sizeof(float) > (size_t) (R + hc_inj) * sizeof(float)) {
                            return -1;
                        }
                        ok_uses++;
                    }
                }
            }
            if (ok_uses != want) return -1;
        }
    }

    if (hc_pre->type != GGML_TYPE_F32 || ggml_get_op_params_i32(hc_pre, 1) == 0 ||
            (hc_pre->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            hc_pre->ne[0] != n_embd || hc_pre->ne[1] != T || hc_pre->ne[2] != 1 || hc_pre->ne[3] != 1 ||
            hc_pre->nb[0] != sizeof(float) || (hc_pre->nb[1] % sizeof(float)) != 0 ||
            !ggml_are_same_shape(hc_pre->src[0], mul) || !ggml_are_same_shape(hc_pre->src[1], mul)) {
        return -1;
    }

    if (hpost != nullptr) {
        const ggml_tensor * hx  = hpost->src[0];
        const ggml_tensor * res = hpost->src[1];
        const ggml_tensor * pw  = hpost->src[2];
        if (hcpf::overlaps(hpost, hx) || hcpf::overlaps(hpost, pw) || hcpf::overlaps(hpost, gamma) ||
                hcpf::overlaps(hpost, w_down) || hcpf::overlaps(hpost, w_up)) {
            return -1;
        }
        if (hcpf::overlaps(hpost, res) && !(hpost->data == res->data && ggml_are_same_layout(hpost, res))) {
            return -1;
        }
    }
    if (hc_inj > 0) {
        if (hcpf::overlaps(down_sc, x_in) || hcpf::overlaps(down_sc, gamma) ||
                hcpf::overlaps(down_sc, w_down) || hcpf::overlaps(down_sc, w_up)) {
            return -1;
        }
    }
    if (hcpf::overlaps(hc_pre, x_in) || hcpf::overlaps(hc_pre, gamma) || hcpf::overlaps(hc_pre, w_up) ||
            (hc_inj > 0 && hcpf::overlaps(hc_pre, down_sc))) {
        return -1;
    }

    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    const float lo_scale  = ggml_get_op_params_f32(down_sc, 0);
    const float pre_scale = ggml_get_op_params_f32(hc_pre,  0);

    cudaStream_t stream = ctx.stream();
    const int n_sb_in  = (int) (hc_dim / hcpf::QK_SB);
    const int n_sb_lo  = (int) (R / hcpf::QK_SB);

    const bool fine_dn = hcpf::fine_down();
    const bool fine_up = hcpf::fine_up(w_up);

    // ggml_cuda_hc_prefill_fine_scratch() plans the same three sizes in the same order
    ggml_cuda_pool_alloc<char>  xn_buf(ctx.pool(), hcpf::act_bytes(fine_dn, T, n_sb_in));
    ggml_cuda_pool_alloc<float> row_scale(ctx.pool(), (size_t) T * hcpf::HC);
    ggml_cuda_pool_alloc<char>  lo_buf(ctx.pool(), hcpf::act_bytes(fine_up, T, n_sb_lo));
    hcpf::Q8SuperBlock * xn_q8 = reinterpret_cast<hcpf::Q8SuperBlock *>(xn_buf.get()); // unless fine_dn
    hcpf::Q8SuperBlock * lo_q8 = reinterpret_cast<hcpf::Q8SuperBlock *>(lo_buf.get()); // unless fine_up

    const int64_t sg1 = (gamma->ne[1] == 1) ? 0 : (int64_t) (gamma->nb[1] / sizeof(float));

    // Stage 1: [hc_post +] rms_norm + gamma -> K-major xn_q8 + row_scale
    if (fine_dn) {
        const ggml_tensor * hx  = hpost != nullptr ? hpost->src[0] : nullptr;
        const ggml_tensor * res = hpost != nullptr ? hpost->src[1] : x_in;
        const ggml_tensor * pw  = hpost != nullptr ? hpost->src[2] : nullptr;
        const auto stride = [](const ggml_tensor * t, int d) { return t != nullptr ? (int64_t) (t->nb[d] / sizeof(float)) : 0; };
        hcpf::launch_post_norm_q15(
            hx != nullptr ? (const float *) hx->data : nullptr, (const float *) res->data,
            pw != nullptr ? (const float *) pw->data : nullptr, hpost != nullptr ? (float *) hpost->data : nullptr,
            (const float *) gamma->data, xn_buf.get(), row_scale.get(), (int) n_embd, (int) T,
            stride(hx, 1), stride(res, 1), stride(res, 2), stride(pw, 0), stride(pw, 1), stride(hpost, 1), stride(hpost, 2),
            sg1, eps, stream);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const dim3 grid(hcpf::HC, (unsigned) T, 1);
        if (hpost != nullptr) {
            const ggml_tensor * hx  = hpost->src[0];
            const ggml_tensor * res = hpost->src[1];
            const ggml_tensor * pw  = hpost->src[2];
            hcpf::k_hc_pf_post_norm_q8<true><<<grid, hcpf::NTHREADS, 0, stream>>>(
                (const float *) hx->data,
                (const float *) res->data,
                (const float *) pw->data,
                (float *) hpost->data,
                (const float *) gamma->data,
                xn_q8,
                row_scale.get(),
                (int) n_embd, (int) T,
                (int64_t) (hx->nb[1] / sizeof(float)),
                (int64_t) (res->nb[1] / sizeof(float)), (int64_t) (res->nb[2] / sizeof(float)),
                (int64_t) (pw->nb[0] / sizeof(float)),  (int64_t) (pw->nb[1] / sizeof(float)),
                (int64_t) (hpost->nb[1] / sizeof(float)), (int64_t) (hpost->nb[2] / sizeof(float)),
                sg1, eps);
        } else {
            hcpf::k_hc_pf_post_norm_q8<false><<<grid, hcpf::NTHREADS, 0, stream>>>(
                nullptr,
                (const float *) x_in->data,
                nullptr,
                nullptr,
                (const float *) gamma->data,
                xn_q8,
                row_scale.get(),
                (int) n_embd, (int) T,
                0,
                (int64_t) (x_in->nb[1] / sizeof(float)), (int64_t) (x_in->nb[2] / sizeof(float)),
                0, 0, 0, 0,
                sg1, eps);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // Stage 2: Q8_0 hc_down[_inject] IMMA (BM=64, BN=64, 2-stage @ 2 CTAs/SM, STACK:0)
    {
        float * sc_ptr = (hc_inj > 0) ? (float *) down_sc->data : nullptr;
        const int64_t stride_sc = (int64_t) (down_sc->nb[1] / sizeof(float));
        if (fine_dn || fine_up) {
            hcpf::launch_down_q15((const char *) w_down->data, xn_buf.get(), fine_dn, lo_buf.get(), fine_up, sc_ptr,
                (int) T, (int) R, n_sb_in, w_down->nb[1], stride_sc, lo_scale, stream);
        } else if (hc_inj > 0) {
            hcpf::launch_down<true>((const char *) w_down->data, xn_q8, lo_q8, sc_ptr,
                (int) T, (int) R, n_sb_in, w_down->nb[1], stride_sc, lo_scale, stream);
        } else {
            hcpf::launch_down<false>((const char *) w_down->data, xn_q8, lo_q8, nullptr,
                (int) T, (int) R, n_sb_in, w_down->nb[1], stride_sc, lo_scale, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // Stage 3: Q8_0 or Q6_K hc_up IMMA + direct zero-barrier gated DSV4_HC_PRE epilogue
    {
        const int64_t sx1 = (int64_t) (x_in->nb[1] / sizeof(float));
        const int64_t sx2 = (int64_t) (x_in->nb[2] / sizeof(float));
        const int64_t sd1 = (int64_t) (hc_pre->nb[1] / sizeof(float));
        if (fine_up) {
            hcpf::launch_up_q15((const char *) w_up->data, lo_buf.get(), (const float *) x_in->data,
                row_scale.get(), (const float *) gamma->data, (float *) hc_pre->data,
                (int) n_embd, (int) T, n_sb_lo, w_up->nb[1], sx1, sx2, sg1, sd1, pre_scale, stream);
        } else if (w_up->type == GGML_TYPE_Q8_0) {
            hcpf::launch_up_q8((const char *) w_up->data, lo_q8, (const float *) x_in->data,
                row_scale.get(), (const float *) gamma->data, (float *) hc_pre->data,
                (int) n_embd, (int) T, n_sb_lo, w_up->nb[1], sx1, sx2, sg1, sd1, pre_scale, stream);
        } else {
            hcpf::launch_up_q6((const char *) w_up->data, lo_q8, (const float *) x_in->data,
                row_scale.get(), (const float *) gamma->data, (float *) hc_pre->data,
                (int) n_embd, (int) T, n_sb_lo, w_up->nb[1], sx1, sx2, sg1, sd1, pre_scale, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    hcpf::g_n_fused.fetch_add(1, std::memory_order_relaxed);
    if (fine_dn || fine_up) {
        hcpf::g_n_fine.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<bool> logged_fine{false};
        if (!logged_fine.exchange(true)) {
            GGML_LOG_INFO("[HC-PF-FAST] activation bits: down input %d, up input %d (GGML_CUDA_HC_PREFILL_BITS=%d, T=%lld, scratch %.1f MiB)\n",
                fine_dn ? 15 : 8, fine_up ? 15 : 8, hcpf::activation_bits(), (long long) T,
                (double) (hcpf::act_bytes(fine_dn, T, n_sb_in) + hcpf::act_bytes(fine_up, T, n_sb_lo)) / 1048576.0);
        }
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[HC-PF-FAST] engaged (post=%d, T=%lld, n_embd=%lld, R=%lld, inj=%lld, up=%s, nodes=%d)\n",
            hpost != nullptr ? 1 : 0, (long long) T, (long long) n_embd, (long long) R, (long long) hc_inj,
            ggml_type_name(w_up->type), hc_pre_idx - i + 1);
    }

    return hc_pre_idx - i;
}

#else

int ggml_cuda_try_fuse_hc_prefill(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        ggml_cuda_hc_pf_is_local_fn is_local) {
    GGML_UNUSED_VARS(ctx, cgraph, i, is_local);
    return -1;
}

int64_t ggml_cuda_hc_prefill_count(bool fine) {
    GGML_UNUSED(fine);
    return 0;
}

int ggml_cuda_hc_prefill_fine_scratch(const ggml_tensor * hc_pre, size_t (&bytes)[3]) {
    GGML_UNUSED_VARS(hc_pre, bytes);
    return 0;
}

#endif
