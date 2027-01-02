// Hyper-connection prompt kernels with 15-bit activations (GGML_CUDA_HC_PREFILL_BITS=15|1|2, see hc-prefill-fast.cu,
// which matches the graph and owns the 8-bit kernels; selected by shape and type only).
//
// Activations are q15 = 128*hi + lo with hi in [-127, 127] and lo in [-64, 63] and an own scale amax/16256 per 32 values,
// the format of hc-q8-dp4a.cu. Each 32-value block costs two mma.m16n8k32.s8 (hi, lo) instead of one.
//
// Why this form and not FP16 tensor cores (activations as half, weight * scale as half):
//   - Tensor-core time is the same: m16n8k16.f16 covers half the values of m16n8k32.s8, so both need two per block.
//   - Memory traffic is the same: 272 bytes per 128 values here, 256 as half (the 8-bit path: 144).
//   - The int8 sums are exact (|sum| <= 32*128*127 < 2^22, so the magic-number bias of the 8-bit path still holds); half
//     would round activations and scaled weights to 11 bits and lose more on small weight scales.
//   - The Q8_0 weights go from SMEM into the multiply as they are; half needs a conversion per fragment.
//
// Layout: the two slices of a superblock are one 256-byte-aligned line pair, the scales a separate dense plane, so every
// cp.async reads whole 32-byte sectors.
// SMEM: SM 8.6 gives 100 KB to shared memory. The down kernel takes 48 tokens per CTA (not 64), which keeps its two-stage
// pipeline at 45,696 bytes and 2 CTAs/SM; 64 tokens would need 54,400 bytes and fall to 1 CTA/SM.

#include <atomic>
#include <cstdint>
#include "hc-prefill-q15.cuh"
#include "ggml-impl.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace hcpf {

static constexpr int BN_DOWN15 = 48;  // 2 token halves x 3 tiles of 8

static __device__ __forceinline__ void q15_split(float v, float inv, int8_t & hi, int8_t & lo) {
    const int32_t q = max(-16256, min(16256, __float2int_rn(v * inv)));
    const int32_t h = (q + 64) >> 7;
    hi = (int8_t) h;
    lo = (int8_t) (q - h * 128);
}

static __device__ __forceinline__ void q15_scale(float amax, float & d, float & inv) {
    d   = amax > 1e-30f ? amax * (1.0f / 16256.0f) : 0.0f;
    inv = amax > 1e-30f ? 16256.0f / amax : 0.0f;
}

// B fragments of 8 token rows x 64 values (sub-blocks sp, sp + 1): r[0..1] = sub-block sp, r[2..3] = sp + 1.
// Row strides 144 and 272 are both 16 mod 128 bytes: no SMEM bank conflicts.
static __device__ __forceinline__ void ldmatrix_b(int (&r)[4], const char * qs, int stride, int c0, int sp, int lane) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const char * p = qs + (c0 + (lane & 7)) * stride + (sp + (lane >> 4)) * 32 + (((lane >> 3) & 1) << 4);
    const uint32_t addr = __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    GGML_UNUSED_VARS(r, qs, stride, c0, sp, lane);
    NO_DEVICE_CODE;
#endif
}

// Exact 16x8 block sums as float: hi (and 128*hi + lo with FINE).
template <bool FINE>
static __device__ __forceinline__ void mma_block(float (&f)[4], const int (&a)[4], int h0, int h1, int l0, int l1) {
    int dh[4];
    mma_m16n8k32_s8_magic(dh, a, h0, h1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i] = __fsub_rn(__int_as_float(dh[i]), MAGIC_F);
    }
    if constexpr (FINE) {
        int dl[4];
        mma_m16n8k32_s8_magic(dl, a, l0, l1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = __fmaf_rn(128.0f, f[i], __fsub_rn(__int_as_float(dl[i]), MAGIC_F));
        }
    }
}

// =================================================================================================
// Stage 1: [DSV4_HC_POST ->] RMS_NORM -> MUL(gamma) -> 15-bit planes + row_scale
//   Same passes as k_hc_pf_post_norm_q8; only the rounding and the output layout differ.
// =================================================================================================
template <bool DO_POST>
static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_post_norm_q15(
        const float * __restrict__ hx,         // DO_POST: [n_embd, T]
        const float *              residual,   // [n_embd, 4, T] (may alias h_out in-place)
        const float * __restrict__ post,       // DO_POST: [4, T]
        float       *              h_out,      // DO_POST: [n_embd, 4, T] (may alias residual in-place)
        const float * __restrict__ gamma,      // [n_embd, 1 or 4]
        char        * __restrict__ xn_q,
        float       * __restrict__ xn_d,
        float       * __restrict__ row_scale,  // [4, T]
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

    const int n_sb = n_embd >> 7;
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
            float4 xi = *reinterpret_cast<const float4 *>(res_r + col);
            if constexpr (DO_POST) {
                const float4 bx = *reinterpret_cast<const float4 *>(hx_t + col);
                xi.x = bx.x * pw + xi.x;
                xi.y = bx.y * pw + xi.y;
                xi.z = bx.z * pw + xi.z;
                xi.w = bx.w * pw + xi.w;
                *reinterpret_cast<float4 *>(h_r + col) = xi;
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

            float d, inv;
            q15_scale(amax, d, inv);

            int8_t h[4], l[4];
            q15_split(y0, inv, h[0], l[0]);
            q15_split(y1, inv, h[1], l[1]);
            q15_split(y2, inv, h[2], l[2]);
            q15_split(y3, inv, h[3], l[3]);

            const int64_t at = (int64_t) (s * n_sb + sb) * T + t;
            char4 * out = reinterpret_cast<char4 *>(xn_q + at * Q15_QB);
            out[lane]      = make_char4(h[0], h[1], h[2], h[3]);
            out[lane + 32] = make_char4(l[0], l[1], l[2], l[3]);
            if ((lane & 7) == 0) {
                xn_d[at * 4 + (lane >> 3)] = d;
            }
        }
    }
}

// =================================================================================================
// Stage 2: Q8_0 hc_down[_inject], 64 rows x 48 tokens per CTA, two-stage cp.async pipeline
//   X15:  15-bit input planes, else Q8SuperBlock[ksteps][T]
//   LO15: 15-bit output planes, else Q8SuperBlock[R/128][T] with the rounding of the 8-bit kernel
//   Stage buffer: weight rows (144 B each), then token rows [4 scales | hi 128 | lo 128 with X15]
// =================================================================================================
template <bool HAS_INJ, bool X15>
static constexpr __host__ __device__ int down15_stage_bytes() {
    return (HAS_INJ ? BM_DOWN + HC : BM_DOWN) * X_ROW_B + BN_DOWN15 * (X15 ? Q15_SB : int(sizeof(Q8SuperBlock)));
}

struct Down15EpiSmem {
    float  v_silu[BN_DOWN15][64]; // 12,288 B
    float  amax16[BN_DOWN15][4];  //    768 B
    float  d2[BN_DOWN15][2];      //    384 B
    int8_t qs[2][BN_DOWN15][64];  //  6,144 B (hi, lo)
};
static_assert(2 * 2 * down15_stage_bytes<true, true>() <= 102400 - 2 * 1024, "hcpf: 2 CTAs/SM within SM 8.6 shared memory");
static_assert(sizeof(Down15EpiSmem) <= 2 * down15_stage_bytes<false, false>(), "hcpf: the epilogue reuses the stage buffers");

template <bool HAS_INJ, bool X15, bool LO15>
static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_down_q15(
        const char  * __restrict__ w,
        const char  * __restrict__ xn_q,     // X15: slices, else Q8SuperBlock
        const float * __restrict__ xn_d,     // X15: scales
        char        * __restrict__ lo_q,     // LO15: slices, else Q8SuperBlock
        float       * __restrict__ lo_d,     // LO15: scales
        float       * __restrict__ down_sc,  // HAS_INJ: write scaled inject rows R..R+3
        const int T,
        const int R,
        const int ksteps,
        const size_t row_bytes,
        const int64_t stride_sc,
        const float lo_scale) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int stage_b = down15_stage_bytes<HAS_INJ, X15>();
    constexpr int y_base  = (HAS_INJ ? BM_DOWN + HC : BM_DOWN) * X_ROW_B;
    constexpr int YB      = X15 ? Q15_SB : int(sizeof(Q8SuperBlock));
    constexpr int BN_H    = BN_DOWN15 / 2;
    constexpr int nb      = BN_H / 8; // 3 x 8 tokens per warp
    extern __shared__ __align__(16) char smem[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp & 3;   // 16 rows each
    const int wn   = warp >> 2;  // 24 tokens each
    const int g    = lane >> 2;
    const int q    = lane & 3;

    // M-tile inner: the R/64 CTAs of the same 48 tokens share their activations in L2
    const int n_m_tiles = R / BM_DOWN;
    const int m_tile = blockIdx.x % n_m_tiles;
    const int n_tile = blockIdx.x / n_m_tiles;
    const int m0     = m_tile * BM_DOWN;
    const int n0     = n_tile * BN_DOWN15;

    const int r16 = tid >> 4; // 0..15
    const int c16 = tid & 15; // 0..15
    const char * wi_base = HAS_INJ ? (w + (size_t) R * row_bytes) : nullptr;

    const auto load_stage = [&](char * stage, const int kk) {
        // weights: 64 rows x 17 chunks of 8 B
        const size_t k_off = (size_t) kk * (4 * sizeof(block_q8_0));
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const int r = grp * 16 + r16;
            cp_async8(stage + r * X_ROW_B + c16 * 8, w + (size_t) (m0 + r) * row_bytes + (size_t) c16 * 8 + k_off, true);
        }
        if (tid < BM_DOWN) {
            cp_async8(stage + tid * X_ROW_B + 16 * 8, w + (size_t) (m0 + tid) * row_bytes + 16 * 8 + k_off, true);
        }
        if constexpr (HAS_INJ) {
            if (m_tile == 0) {
                if (tid < 64) {
                    cp_async8(stage + (BM_DOWN + r16) * X_ROW_B + c16 * 8,
                              wi_base + (size_t) r16 * row_bytes + (size_t) c16 * 8 + k_off, true);
                }
                if (tid < HC) {
                    cp_async8(stage + (BM_DOWN + tid) * X_ROW_B + 16 * 8,
                              wi_base + (size_t) tid * row_bytes + 16 * 8 + k_off, true);
                }
            }
        }
        // activations; token rows past T are zero-filled
        char * ys = stage + y_base;
        const int64_t k_at = (int64_t) kk * T;
        if constexpr (X15) {
#pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int col = it * 16 + r16;
                const int cg  = n0 + col;
                cp_async16(ys + col * YB + 16 + c16 * 16, xn_q + (k_at + min(cg, T - 1)) * Q15_QB + c16 * 16, cg < T);
            }
            if (tid < BN_DOWN15) {
                const int cg = n0 + tid;
                cp_async16(ys + tid * YB, xn_d + (k_at + min(cg, T - 1)) * 4, cg < T);
            }
        } else {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int col = it * 32 + (tid >> 3);
                const int cg  = n0 + col;
                if (col < BN_DOWN15) {
                    const int off = 16 + (tid & 7) * 16;
                    cp_async16(ys + col * YB + off, xn_q + (k_at + min(cg, T - 1)) * YB + off, cg < T);
                }
            }
            if (tid < BN_DOWN15) {
                const int cg = n0 + tid;
                cp_async16(ys + tid * YB, xn_q + (k_at + min(cg, T - 1)) * YB, cg < T);
            }
        }
        cp_commit();
    };

    // a[0..1] = values 4q..4q+3 of rows g, g + 8; a[2..3] = the same 16 values further
    const auto load_a = [&](int (&a)[4], const char * r0, const char * r1, const int s2) {
        if (s2 == 1) {
            a[0] = ld_qs_s8<true >(r0 + 2 + 4 * q);
            a[1] = ld_qs_s8<true >(r1 + 2 + 4 * q);
            a[2] = ld_qs_s8<true >(r0 + 2 + 16 + 4 * q);
            a[3] = ld_qs_s8<true >(r1 + 2 + 16 + 4 * q);
        } else {
            a[0] = ld_qs_s8<false>(r0 + 2 + 4 * q);
            a[1] = ld_qs_s8<false>(r1 + 2 + 4 * q);
            a[2] = ld_qs_s8<false>(r0 + 2 + 16 + 4 * q);
            a[3] = ld_qs_s8<false>(r1 + 2 + 16 + 4 * q);
        }
    };

    float acc[nb][4];
#pragma unroll
    for (int j = 0; j < nb; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }
    // The 4 inject rows: warps wm = 0..2 of the first M-tile take one 8-token tile each
    const bool inj_on = HAS_INJ && m_tile == 0 && wm < nb;
    float inj_acc[2] = { 0.0f, 0.0f };

    if (ksteps > 0) {
        load_stage(smem, 0);
    }

#pragma unroll 1
    for (int k = 0; k < ksteps; ++k) {
        cp_wait<0>();
        __syncthreads();
        const int next = k + 1;
        if (next < ksteps) {
            load_stage(smem + (next & 1) * stage_b, next);
        }

        const char * xs = smem + (k & 1) * stage_b;
        const char * ys = xs + y_base;

#pragma unroll
        for (int sp = 0; sp < 4; sp += 2) {
            int   a[2][4];
            float da[2][2];
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                const char * r0 = xs + (wm * 16 + g) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                const char * r1 = r0 + 8 * X_ROW_B;
                da[s2][0] = __half2float(*(const half *) r0);
                da[s2][1] = __half2float(*(const half *) r1);
                load_a(a[s2], r0, r1, s2);
            }

#pragma unroll
            for (int j = 0; j < nb; ++j) {
                const int c0 = wn * BN_H + j * 8;
                const float2 d0 = *(const float2 *) (ys + (c0 + 2 * q + 0) * YB + sp * 4);
                const float2 d1 = *(const float2 *) (ys + (c0 + 2 * q + 1) * YB + sp * 4);
                int bh[4], bl[4] = { 0, 0, 0, 0 };
                ldmatrix_b(bh, ys + 16, YB, c0, sp, lane);
                if constexpr (X15) {
                    ldmatrix_b(bl, ys + 16 + 128, YB, c0, sp, lane);
                }
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    float f[4];
                    mma_block<X15>(f, a[s2], bh[2 * s2], bh[2 * s2 + 1], bl[2 * s2], bl[2 * s2 + 1]);
                    const float db0 = (s2 == 0) ? d0.x : d0.y;
                    const float db1 = (s2 == 0) ? d1.x : d1.y;
                    acc[j][0] = __fmaf_rn(__fmul_rn(f[0], da[s2][0]), db0, acc[j][0]);
                    acc[j][1] = __fmaf_rn(__fmul_rn(f[1], da[s2][0]), db1, acc[j][1]);
                    acc[j][2] = __fmaf_rn(__fmul_rn(f[2], da[s2][1]), db0, acc[j][2]);
                    acc[j][3] = __fmaf_rn(__fmul_rn(f[3], da[s2][1]), db1, acc[j][3]);
                }
            }

            if constexpr (HAS_INJ) {
                if (inj_on) {
                    const int c0 = wn * BN_H + wm * 8;
                    const float2 d0 = *(const float2 *) (ys + (c0 + 2 * q + 0) * YB + sp * 4);
                    const float2 d1 = *(const float2 *) (ys + (c0 + 2 * q + 1) * YB + sp * 4);
                    int bh[4], bl[4] = { 0, 0, 0, 0 };
                    ldmatrix_b(bh, ys + 16, YB, c0, sp, lane);
                    if constexpr (X15) {
                        ldmatrix_b(bl, ys + 16 + 128, YB, c0, sp, lane);
                    }
#pragma unroll
                    for (int s2 = 0; s2 < 2; ++s2) {
                        // rows 4..15 of this tile repeat inject rows; only g < 4 is kept
                        const char * rp = xs + (BM_DOWN + min(g, HC - 1)) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                        const float da_i = __half2float(*(const half *) rp);
                        int ai[4];
                        load_a(ai, rp, rp, s2);
                        float f[4];
                        mma_block<X15>(f, ai, bh[2 * s2], bh[2 * s2 + 1], bl[2 * s2], bl[2 * s2 + 1]);
                        inj_acc[0] = __fmaf_rn(__fmul_rn(f[0], da_i), (s2 == 0) ? d0.x : d0.y, inj_acc[0]);
                        inj_acc[1] = __fmaf_rn(__fmul_rn(f[1], da_i), (s2 == 0) ? d1.x : d1.y, inj_acc[1]);
                    }
                }
            }
        }
    }

    cp_wait<0>();
    __syncthreads();

    if constexpr (HAS_INJ) {
        if (inj_on && g < HC) {
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int col = n0 + wn * BN_H + wm * 8 + 2 * q + cc;
                if (col < T) {
                    down_sc[(int64_t) col * stride_sc + R + g] = lo_scale * inj_acc[cc];
                }
            }
        }
    }

    Down15EpiSmem & epi = *reinterpret_cast<Down15EpiSmem *>(smem);

#pragma unroll
    for (int j = 0; j < nb; ++j) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int col = wn * BN_H + j * 8 + 2 * q + cc;
            const float v0 = silu_f32(lo_scale * acc[j][0 + cc]);
            const float v1 = silu_f32(lo_scale * acc[j][2 + cc]);
            epi.v_silu[col][wm * 16 + 0 + g] = v0;
            epi.v_silu[col][wm * 16 + 8 + g] = v1;

            float am16 = fmaxf(fabsf(v0), fabsf(v1));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 4));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 8));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 16));
            if (g == 0) {
                epi.amax16[col][wm] = am16;
            }
        }
    }
    __syncthreads();

    const int sub = wm >> 1; // 32-row block within the 64 rows
#pragma unroll
    for (int j = 0; j < nb; ++j) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int col = wn * BN_H + j * 8 + 2 * q + cc;
            const int r0  = wm * 16 + g;
            const float amax = fmaxf(epi.amax16[col][2 * sub], epi.amax16[col][2 * sub + 1]);
            float d, inv;
            if constexpr (LO15) {
                q15_scale(amax, d, inv);
                q15_split(epi.v_silu[col][r0 + 0], inv, epi.qs[0][col][r0 + 0], epi.qs[1][col][r0 + 0]);
                q15_split(epi.v_silu[col][r0 + 8], inv, epi.qs[0][col][r0 + 8], epi.qs[1][col][r0 + 8]);
            } else {
                inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
                d   = (amax == 0.0f) ? 0.0f : (1.0f / inv);
                epi.qs[0][col][r0 + 0] = (int8_t) roundf(epi.v_silu[col][r0 + 0] * inv);
                epi.qs[0][col][r0 + 8] = (int8_t) roundf(epi.v_silu[col][r0 + 8] * inv);
            }
            if ((wm & 1) == 0 && g == 0) {
                epi.d2[col][sub] = d;
            }
        }
    }
    __syncthreads();

    // Even and odd M-tiles fill disjoint halves of a superblock
    const int     half_lo = m_tile & 1;
    const int64_t lo_at   = (int64_t) (m_tile >> 1) * T + n0;
    {
        const int col = tid >> 2;
        const int c4  = tid & 3;
        if (col < BN_DOWN15 && n0 + col < T) {
            char * out = lo_q + (lo_at + col) * (LO15 ? Q15_QB : int(sizeof(Q8SuperBlock))) + (LO15 ? 0 : 16) + half_lo * 64;
            reinterpret_cast<uint4 *>(out)[c4] = reinterpret_cast<const uint4 *>(epi.qs[0][col])[c4];
            if constexpr (LO15) {
                reinterpret_cast<uint4 *>(out + 128)[c4] = reinterpret_cast<const uint4 *>(epi.qs[1][col])[c4];
            }
        }
    }
    if (tid < BN_DOWN15 && n0 + tid < T) {
        float * out = LO15 ? lo_d + (lo_at + tid) * 4 : reinterpret_cast<float *>(lo_q + (lo_at + tid) * int(sizeof(Q8SuperBlock)));
        reinterpret_cast<float2 *>(out)[half_lo] = *reinterpret_cast<const float2 *>(epi.d2[tid]);
    }
#else
    GGML_UNUSED_VARS(w, xn_q, xn_d, lo_q, lo_d, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Stage 3: Q8_0 hc_up + gated DSV4_HC_PRE epilogue, 4 x 32 rows x 64 tokens per CTA (k_hc_pf_up_pre_q8_0 with two slices)
// =================================================================================================
// A token row holds the scales and both slices of half a superblock, so the kernel needs no more SMEM than the 8-bit one:
// 2 CTAs/SM fit the 64 KB split and the epilogue keeps 64 KB of L1.
static constexpr int UP_YB = 16 + 2 * 64;
static constexpr int UP_Q15_SMEM_BYTES = BM_UP * X_ROW_B + BN_UP * UP_YB; // 27,648 B
static_assert(2 * UP_Q15_SMEM_BYTES <= 65536 - 2 * 1024, "hcpf: 2 CTAs/SM within the 64 KB split");

static __global__ void __launch_bounds__(NTHREADS, 2) k_hc_pf_up_pre_q15(
        const char  * __restrict__ w,
        const char  * __restrict__ lo_q,
        const float * __restrict__ lo_d,
        const float * __restrict__ x_in,
        const float * __restrict__ row_scale,
        const float * __restrict__ gamma,
        float       * __restrict__ mixed,
        const int n_embd,
        const int T,
        const int ksteps,
        const size_t row_bytes,
        const int64_t sx1, const int64_t sx2,
        const int64_t sg1,
        const int64_t sd1,
        const float pre_scale) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int nb     = BN_UP / 32; // 2
    constexpr int y_base = BM_UP * X_ROW_B;
    extern __shared__ __align__(16) char smem[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp & 1;   // 16 embedding columns across all 4 streams
    const int wn   = warp >> 1;  // 16 tokens
    const int g    = lane >> 2;
    const int q    = lane & 3;

    // Grouped rasterization for L2 reuse of the weights and the activations
    const int n_eb      = n_embd / E_TILE;
    const int n_tb      = (T + BN_UP - 1) / BN_UP;
    const int bid       = blockIdx.x;
    const int per_group = GROUP_E * n_tb;
    const int group     = bid / per_group;
    const int first_e   = group * GROUP_E;
    const int ge        = min(n_eb - first_e, GROUP_E);
    const int in_grp    = bid - group * per_group;
    const int e0        = (first_e + in_grp % ge) * E_TILE;
    const int t0        = (in_grp / ge) * BN_UP;

    const int r16 = tid >> 4;
    const int c16 = tid & 15;
    const size_t stream_bytes = (size_t) n_embd * row_bytes;
    const char * w_e0 = w + (size_t) e0 * row_bytes;

    float acc[HC][nb][4];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
#pragma unroll
        for (int j = 0; j < nb; ++j) {
            acc[c][j][0] = 0.0f; acc[c][j][1] = 0.0f; acc[c][j][2] = 0.0f; acc[c][j][3] = 0.0f;
        }
    }

    const char * ys = smem + y_base;

#pragma unroll 1
    for (int k = 0; k < ksteps; ++k) {
        const size_t k_off = (size_t) k * (4 * sizeof(block_q8_0));
#pragma unroll
        for (int i = 0; i < 2 * HC; ++i) {
            const int s = i >> 1;
            const int e = (i & 1) * 16 + r16;
            cp_async8(smem + (s * E_TILE + e) * X_ROW_B + c16 * 8,
                      w_e0 + (size_t) s * stream_bytes + (size_t) e * row_bytes + (size_t) c16 * 8 + k_off, true);
        }
        if (tid < BM_UP) {
            const int s = tid >> 5;
            const int e = tid & 31;
            cp_async8(smem + tid * X_ROW_B + 16 * 8,
                      w_e0 + (size_t) s * stream_bytes + (size_t) e * row_bytes + 16 * 8 + k_off, true);
        }

        const int64_t k_at = (int64_t) k * T;
        if (tid < BN_UP) {
            const int cg = t0 + tid;
            cp_async16(smem + y_base + tid * UP_YB, lo_d + (k_at + min(cg, T - 1)) * 4, cg < T);
        }

#pragma unroll
        for (int sp = 0; sp < 4; sp += 2) {
            if (sp > 0) {
                __syncthreads(); // every warp has read the first half
            }
            const int c8 = tid & 7;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int col = it * 32 + (tid >> 3);
                const int cg  = t0 + col;
                cp_async16(smem + y_base + col * UP_YB + 16 + c8 * 16,
                           lo_q + (k_at + min(cg, T - 1)) * Q15_QB + (c8 >> 2) * 128 + sp * 32 + (c8 & 3) * 16, cg < T);
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();

            int    bh[nb][4], bl[nb][4];
            float2 d0[nb], d1[nb];
#pragma unroll
            for (int j = 0; j < nb; ++j) {
                const int c0 = wn * (BN_UP / 4) + j * 8;
                d0[j] = *(const float2 *) (ys + (c0 + 2 * q + 0) * UP_YB + sp * 4);
                d1[j] = *(const float2 *) (ys + (c0 + 2 * q + 1) * UP_YB + sp * 4);
                ldmatrix_b(bh[j], ys + 16,      UP_YB, c0, 0, lane);
                ldmatrix_b(bl[j], ys + 16 + 64, UP_YB, c0, 0, lane);
            }

#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const char * r0 = smem + (c * E_TILE + wm * 16 + g) * X_ROW_B + (sp + s2) * int(sizeof(block_q8_0));
                    const char * r1 = r0 + 8 * X_ROW_B;
                    const float da0 = __half2float(*(const half *) r0);
                    const float da1 = __half2float(*(const half *) r1);
                    int a[4];
                    if (s2 == 1) {
                        a[0] = ld_qs_s8<true >(r0 + 2 + 4 * q);
                        a[1] = ld_qs_s8<true >(r1 + 2 + 4 * q);
                        a[2] = ld_qs_s8<true >(r0 + 2 + 16 + 4 * q);
                        a[3] = ld_qs_s8<true >(r1 + 2 + 16 + 4 * q);
                    } else {
                        a[0] = ld_qs_s8<false>(r0 + 2 + 4 * q);
                        a[1] = ld_qs_s8<false>(r1 + 2 + 4 * q);
                        a[2] = ld_qs_s8<false>(r0 + 2 + 16 + 4 * q);
                        a[3] = ld_qs_s8<false>(r1 + 2 + 16 + 4 * q);
                    }
#pragma unroll
                    for (int j = 0; j < nb; ++j) {
                        float f[4];
                        mma_block<true>(f, a, bh[j][2 * s2], bh[j][2 * s2 + 1], bl[j][2 * s2], bl[j][2 * s2 + 1]);
                        const float db0 = (s2 == 0) ? d0[j].x : d0[j].y;
                        const float db1 = (s2 == 0) ? d1[j].x : d1[j].y;
                        acc[c][j][0] = __fmaf_rn(__fmul_rn(f[0], da0), db0, acc[c][j][0]);
                        acc[c][j][1] = __fmaf_rn(__fmul_rn(f[1], da0), db1, acc[c][j][1]);
                        acc[c][j][2] = __fmaf_rn(__fmul_rn(f[2], da1), db0, acc[c][j][2]);
                        acc[c][j][3] = __fmaf_rn(__fmul_rn(f[3], da1), db1, acc[c][j][3]);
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
    GGML_UNUSED_VARS(w, lo_q, lo_d, x_in, row_scale, gamma, mixed, n_embd, T, ksteps, row_bytes, sx1, sx2, sg1, sd1, pre_scale);
    NO_DEVICE_CODE;
#endif
}

// ---- launches ----

// Two blocks of these kernels need more than the default 64 KB of shared memory an SM has; without the hint only one would run
static void prefer_smem(std::atomic<uint32_t> & done, const void * fn) {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 32) {
        (void) cudaGetLastError();
        return;
    }
    const uint32_t bit = 1u << device;
    if ((done.load(std::memory_order_relaxed) & bit) == 0) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            (void) cudaGetLastError();
        }
        done.fetch_or(bit, std::memory_order_relaxed);
    }
}

void launch_post_norm_q15(
        const float * hx, const float * residual, const float * post, float * h_out, const float * gamma,
        char * xn, float * row_scale, int n_embd, int T,
        int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t sh1, int64_t sh2, int64_t sg1,
        float eps, cudaStream_t stream) {
    float * xn_d = q15_scales(xn, T, HC * (n_embd / QK_SB));
    const dim3 grid(HC, (unsigned) T, 1);
    if (hx != nullptr) {
        k_hc_pf_post_norm_q15<true><<<grid, NTHREADS, 0, stream>>>(
            hx, residual, post, h_out, gamma, xn, xn_d, row_scale, n_embd, T, sx1, sr1, sr2, sp0, sp1, sh1, sh2, sg1, eps);
    } else {
        k_hc_pf_post_norm_q15<false><<<grid, NTHREADS, 0, stream>>>(
            hx, residual, post, h_out, gamma, xn, xn_d, row_scale, n_embd, T, sx1, sr1, sr2, sp0, sp1, sh1, sh2, sg1, eps);
    }
}

template <bool HAS_INJ, bool X15, bool LO15>
static void launch_down_impl(
        const char * w, char * xn, char * lo, float * down_sc,
        int T, int R, int ksteps, size_t row_bytes, int64_t stride_sc, float lo_scale, cudaStream_t stream) {
    constexpr int smem_b = 2 * down15_stage_bytes<HAS_INJ, X15>();
    CUDA_SET_SHARED_MEMORY_LIMIT((k_hc_pf_down_q15<HAS_INJ, X15, LO15>), smem_b);
    if constexpr (X15) {
        static std::atomic<uint32_t> carveout{0};
        prefer_smem(carveout, reinterpret_cast<const void *>(k_hc_pf_down_q15<HAS_INJ, X15, LO15>));
    }
    const float * xn_d = X15  ? q15_scales(xn, T, ksteps)    : nullptr;
    float       * lo_d = LO15 ? q15_scales(lo, T, R / QK_SB) : nullptr;
    const dim3 grid((unsigned) ((R / BM_DOWN) * ((T + BN_DOWN15 - 1) / BN_DOWN15)), 1, 1);
    k_hc_pf_down_q15<HAS_INJ, X15, LO15><<<grid, NTHREADS, smem_b, stream>>>(
        w, xn, xn_d, lo, lo_d, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale);
}

template <bool HAS_INJ>
static void launch_down_sel(
        const char * w, char * xn, bool x15, char * lo, bool lo15, float * down_sc,
        int T, int R, int ksteps, size_t row_bytes, int64_t stride_sc, float lo_scale, cudaStream_t stream) {
    GGML_ASSERT(x15 || lo15);
    if (x15 && lo15) {
        launch_down_impl<HAS_INJ, true, true>(w, xn, lo, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale, stream);
    } else if (x15) {
        launch_down_impl<HAS_INJ, true, false>(w, xn, lo, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale, stream);
    } else {
        launch_down_impl<HAS_INJ, false, true>(w, xn, lo, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale, stream);
    }
}

void launch_down_q15(
        const char * w, char * xn, bool x15, char * lo, bool lo15, float * down_sc,
        int T, int R, int ksteps, size_t row_bytes, int64_t stride_sc, float lo_scale, cudaStream_t stream) {
    if (down_sc != nullptr) {
        launch_down_sel<true>(w, xn, x15, lo, lo15, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale, stream);
    } else {
        launch_down_sel<false>(w, xn, x15, lo, lo15, down_sc, T, R, ksteps, row_bytes, stride_sc, lo_scale, stream);
    }
}

void launch_up_q15(
        const char * w, char * lo, const float * x_in, const float * row_scale,
        const float * gamma, float * mixed, int n_embd, int T, int ksteps, size_t row_bytes,
        int64_t sx1, int64_t sx2, int64_t sg1, int64_t sd1, float pre_scale, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT(k_hc_pf_up_pre_q15, UP_Q15_SMEM_BYTES);
    const dim3 grid((unsigned) ((n_embd / E_TILE) * ((T + BN_UP - 1) / BN_UP)), 1, 1);
    k_hc_pf_up_pre_q15<<<grid, NTHREADS, UP_Q15_SMEM_BYTES, stream>>>(
        w, lo, q15_scales(lo, T, ksteps), x_in, row_scale, gamma, mixed, n_embd, T, ksteps, row_bytes,
        sx1, sx2, sg1, sd1, pre_scale);
}

} // namespace hcpf

#endif
