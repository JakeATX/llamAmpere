// FATTN-F16-GQA16: Single-pass Ampere sm_86+ F16 KV FlashAttention for D=128, GQA=16, n_q=5..32.
// Processes all 16 Q heads (2 MMA groups x 8 heads) and up to 32 query rows in a single pass
// over K and V (1.0x GDDR6X KV traffic vs 2x at N=8, 4x at N=16, 6x at N=24, 8x at N=32).
// Uses cp.async swizzled KV ring, ldmatrix.x4 / ldmatrix.x4.trans, and 142 TFLOPS FP16-accum V HMMA.
// Kill switch: GGML_CUDA_FA_F16_GQA16=0 (or LLAMA_DEFAULTS=legacy).

#include "fattn-f16-gqa16.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "mma.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fattn_f16_gqa16 {

using namespace ggml_cuda_mma;

constexpr int D             = 128;
constexpr int NTC           = D / 16;          // 8 channel tiles
constexpr int NG            = 2;               // 2 MMA head groups = 16 Q heads
constexpr int STRIP_ROWS    = 16;              // 16 KV positions per strip
constexpr int ROW_BYTES     = D * 2;           // 256 B per F16 row
constexpr int KV_HALF_BYTES = STRIP_ROWS * ROW_BYTES; // 4096 B per K or V strip
constexpr int STAGE_BYTES   = 2 * KV_HALF_BYTES;      // 8192 B per (K, V) stage
constexpr int Q_WARP_BYTES  = NG * NTC * WARP_SIZE * sizeof(uint2); // 4096 B per query row (16 heads x 128 F16)

constexpr float LOG2E_F     = 1.4426950408889634074f;
constexpr float LN2_F       = 0.6931471805599453094f;

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;
typedef tile<16, 4, half2> T_CH;

static __host__ __device__ __forceinline__ constexpr int sq_rows_per_warp(const int NR) {
    return (NR <= 1) ? 0 : (NR == 2 ? 1 : 2);
}

static __host__ __device__ __forceinline__ constexpr size_t shared_bytes(const int NW, const int NR, const int NSTAGE) {
    return (size_t) NSTAGE * STAGE_BYTES + (size_t) sq_rows_per_warp(NR) * (size_t) NW * Q_WARP_BYTES;
}

static __device__ __forceinline__ uint32_t h2_as_u32(const half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ half2 u32_as_h2(const uint32_t u) {
    return *reinterpret_cast<const half2 *>(&u);
}

static __device__ __forceinline__ void cp_async_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    NO_DEVICE_CODE;
#endif
}

template <int n>
static __device__ __forceinline__ void cp_async_wait_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory");
#else
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void ldmatrix_x4(T_A & a, const uint32_t sm_addr) {
#ifdef AMPERE_MMA_AVAILABLE
    uint32_t r0, r1, r2, r3;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(sm_addr));
    a.x[0] = u32_as_h2(r0);
    a.x[1] = u32_as_h2(r1);
    a.x[2] = u32_as_h2(r2);
    a.x[3] = u32_as_h2(r3);
#else
    GGML_UNUSED_VARS(a, sm_addr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void ldmatrix_x4_trans(T_A & a, const uint32_t sm_addr) {
#ifdef AMPERE_MMA_AVAILABLE
    uint32_t r0, r1, r2, r3;
    asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(sm_addr));
    a.x[0] = u32_as_h2(r0);
    a.x[1] = u32_as_h2(r1);
    a.x[2] = u32_as_h2(r2);
    a.x[3] = u32_as_h2(r3);
#else
    GGML_UNUSED_VARS(a, sm_addr);
    NO_DEVICE_CODE;
#endif
}

template <int NW, int NR, int NSTAGE, bool MASK_PACKED, bool KQ_F16>
__launch_bounds__(WARP_SIZE * NW, (NR == 1 && NW <= 8) ? 2 : 1)
static __global__ void flash_attn_ext_f16_gqa16(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        const int  * __restrict__ KV_rows,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const char    * __restrict__ sj_kvarn_body,
        const int32_t * __restrict__ sj_kvarn_desc) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    GGML_UNUSED_VARS(sinks, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne03, nb03, ne10, ne12, ne13, nb13, nb23, ne31, ne32, ne33, nb32, nb33,
                     sj_kvarn_body, sj_kvarn_desc);

    extern __shared__ __align__(16) char smem[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid_s  = warp * WARP_SIZE + lane;
    constexpr int NTHR = NW * WARP_SIZE;

    const int z_KV   = (int) blockIdx.z;
    const int head0  = z_KV * 16;
    const int hcol   = lane >> 2;
    const int n_q_real = (int) ne01.z;

    const int nsplit   = gridDim.y;
    const int split    = blockIdx.y;
    const int n_kv_eff = KV_max ? KV_max[0] : ne11;
    const int nstrips  = n_kv_eff / STRIP_ROWS;
    const int s_lo     = (int) (((int64_t) nstrips *  split     ) / nsplit);
    const int s_hi     = (int) (((int64_t) nstrips * (split + 1)) / nsplit);

    const char * Kh = K + (size_t) z_KV * (size_t) nb12;
    const char * Vh = V + (size_t) z_KV * (size_t) nb22;

    const uint32_t ring_s = ggml_cuda_cvta_generic_to_shared(smem);
    constexpr int SQ_R = sq_rows_per_warp(NR);
    uint2 * const sQ_w = (SQ_R > 0)
        ? reinterpret_cast<uint2 *>(smem + (size_t) NSTAGE * STAGE_BYTES + (size_t) warp * (size_t) SQ_R * Q_WARP_BYTES)
        : nullptr;

    const float scale_l2 = scale * LOG2E_F;

    auto issue_strip = [&](const int s, const int stage) {
        const uint32_t dst_k_s = ring_s + (uint32_t) (stage * STAGE_BYTES);
        const uint32_t dst_v_s = dst_k_s + (uint32_t) KV_HALF_BYTES;
        const char * Kr = Kh + (size_t) (s * STRIP_ROWS) * (size_t) nb11;
        const char * Vr = Vh + (size_t) (s * STRIP_ROWS) * (size_t) nb21;
        if constexpr (NTHR == 512) {
            if (tid_s < 256) {
                const int r  = tid_s >> 4;
                const int jl = tid_s & 15;
                cp_async_cg_16<0>(dst_k_s + (uint32_t) (r * ROW_BYTES + 16 * (jl ^ (r & 7))),
                                  Kr + (size_t) r * (size_t) nb11 + (size_t) (16 * jl));
            } else {
                const int q  = tid_s - 256;
                const int r  = q >> 4;
                const int jl = q & 15;
                cp_async_cg_16<0>(dst_v_s + (uint32_t) (r * ROW_BYTES + 16 * (jl ^ (r & 7))),
                                  Vr + (size_t) r * (size_t) nb21 + (size_t) (16 * jl));
            }
        } else {
            for (int q = tid_s; q < 256; q += NTHR) {
                const int r  = q >> 4;
                const int jl = q & 15;
                const uint32_t off = (uint32_t) (r * ROW_BYTES + 16 * (jl ^ (r & 7)));
                cp_async_cg_16<0>(dst_k_s + off, Kr + (size_t) r * (size_t) nb11 + (size_t) (16 * jl));
                cp_async_cg_16<0>(dst_v_s + off, Vr + (size_t) r * (size_t) nb21 + (size_t) (16 * jl));
            }
        }
        cp_async_commit();
    };

    int q_row[NR];
    bool has_r[NR];
    const half     * mrow_h[NR];
    const uint32_t * mrow_u32[NR];
    const size_t mask_stride = MASK_PACKED ? (size_t) (nb31 & ~1) : (size_t) nb31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int qr = warp + r * NW;
        has_r[r]    = (qr < n_q_real);
        q_row[r]    = has_r[r] ? qr : (n_q_real - 1);
        const char * mp = mask + (size_t) q_row[r] * mask_stride;
        mrow_h[r]   = reinterpret_cast<const half *>(mp);
        mrow_u32[r] = reinterpret_cast<const uint32_t *>(mp);
    }

    // Preload Q:
    // - NR == 1: row 0 in q_reg
    // - NR == 2: row 0 in sQ_w[0], row 1 in q_reg
    // - NR == 4: rows 0..1 in sQ_w[0..1], row 2 in q_reg, row 3 via L2-resident __ldg (128 KB across whole GPU)
    T_B q_reg[NG][NTC];
    auto load_q_row_reg = [&](const int qr) {
        const char * Qb = Q + (size_t) qr * (size_t) nb01 + (size_t) (head0 + hcol) * (size_t) nb02;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const float * Qf = reinterpret_cast<const float *>(Qb + (size_t) (g * 8) * (size_t) nb02);
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int ch = 16 * c + 2 * (lane & 3);
                const float2 f0 = *reinterpret_cast<const float2 *>(Qf + ch);
                const float2 f1 = *reinterpret_cast<const float2 *>(Qf + ch + 8);
                q_reg[g][c].x[0] = __floats2half2_rn(f0.x * scale_l2, f0.y * scale_l2);
                q_reg[g][c].x[1] = __floats2half2_rn(f1.x * scale_l2, f1.y * scale_l2);
            }
        }
    };
    auto store_q_row_smem = [&](const int sslot, const int qr) {
        uint2 * dst_sq = sQ_w + (size_t) sslot * (Q_WARP_BYTES / sizeof(uint2));
        const char * Qb = Q + (size_t) qr * (size_t) nb01 + (size_t) (head0 + hcol) * (size_t) nb02;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const float * Qf = reinterpret_cast<const float *>(Qb + (size_t) (g * 8) * (size_t) nb02);
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int ch = 16 * c + 2 * (lane & 3);
                const float2 f0 = *reinterpret_cast<const float2 *>(Qf + ch);
                const float2 f1 = *reinterpret_cast<const float2 *>(Qf + ch + 8);
                const half2 h0 = __floats2half2_rn(f0.x * scale_l2, f0.y * scale_l2);
                const half2 h1 = __floats2half2_rn(f1.x * scale_l2, f1.y * scale_l2);
                dst_sq[(g * NTC + c) * WARP_SIZE + lane] = make_uint2(h2_as_u32(h0), h2_as_u32(h1));
            }
        }
    };

    const char * Qb_tail = (NR > 3)
        ? (Q + (size_t) q_row[NR - 1] * (size_t) nb01 + (size_t) (head0 + hcol) * (size_t) nb02)
        : nullptr;

    if constexpr (NR == 1) {
        load_q_row_reg(q_row[0]);
    } else if constexpr (NR == 2) {
        store_q_row_smem(0, q_row[0]);
        if (has_r[1]) {
            load_q_row_reg(q_row[1]);
        }
    } else {
        store_q_row_smem(0, q_row[0]);
        if (has_r[1]) {
            store_q_row_smem(1, q_row[1]);
        }
        if (has_r[2]) {
            load_q_row_reg(q_row[2]);
        }
    }

    T_CH  acc_h[NR][NG][NTC];
    float kq_max[NR][NG][2];
    float kq_sum[NR][NG][2];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            kq_max[r][g][0] = -FLT_MAX / 2;
            kq_max[r][g][1] = -FLT_MAX / 2;
            kq_sum[r][g][0] = 0.0f;
            kq_sum[r][g][1] = 0.0f;
        }
    }

    auto softmax_row = [&](const int r, const int g, T_C & kq) -> T_B {
        float mx0 = fmaxf(kq.x[0], kq.x[2]);
        float mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off, WARP_SIZE));
        }
        const float nm0 = fmaxf(kq_max[r][g][0], mx0);
        const float nm1 = fmaxf(kq_max[r][g][1], mx1);
        const bool changed = (nm0 != kq_max[r][g][0]) || (nm1 != kq_max[r][g][1]);
        if (__any_sync(0xFFFFFFFFu, changed)) {
            const float sc0 = exp2f(kq_max[r][g][0] - nm0);
            const float sc1 = exp2f(kq_max[r][g][1] - nm1);
            kq_max[r][g][0] = nm0;
            kq_max[r][g][1] = nm1;
            kq_sum[r][g][0] *= sc0;
            kq_sum[r][g][1] *= sc1;
            const half2 sc_h = __floats2half2_rn(sc0, sc1);
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc_h[r][g][c].x[0] = __hmul2(acc_h[r][g][c].x[0], sc_h);
                acc_h[r][g][c].x[1] = __hmul2(acc_h[r][g][c].x[1], sc_h);
            }
        }
        kq.x[0] = exp2f(kq.x[0] - nm0);
        kq.x[1] = exp2f(kq.x[1] - nm1);
        kq.x[2] = exp2f(kq.x[2] - nm0);
        kq.x[3] = exp2f(kq.x[3] - nm1);
        kq_sum[r][g][0] += kq.x[0] + kq.x[2];
        kq_sum[r][g][1] += kq.x[1] + kq.x[3];
        return get_transposed(get_half2(kq));
    };

    // Prime async pipeline (NSTAGE-2 strips in flight across NSTAGE buffers -> wait_group<NSTAGE-2>() + single
    // __syncthreads() per strip, 100% data-race-free since stage_i was last read before the previous __syncthreads())
    constexpr int PREFETCH = NSTAGE - 2;
    static_assert(PREFETCH >= 1, "NSTAGE must be >= 3");
    int s_iss = s_lo;
    int stage_i = 0;
#pragma unroll
    for (int pf = 0; pf < PREFETCH; ++pf) {
        if (s_iss < s_hi) {
            issue_strip(s_iss++, stage_i);
            stage_i = (stage_i + 1 == NSTAGE) ? 0 : stage_i + 1;
        } else {
            cp_async_commit();
        }
    }

    const int km_r = lane & 15;
    const int km_c_hi = lane >> 4;
    const int vm_r = ((lane >> 4) << 3) | (lane & 7);
    const int vm_c_hi = (lane >> 3) & 1;

    int stage_c = 0;
    for (int s = s_lo; s < s_hi; ++s) {
        if (s_iss < s_hi) {
            issue_strip(s_iss++, stage_i);
            stage_i = (stage_i + 1 == NSTAGE) ? 0 : stage_i + 1;
        } else {
            cp_async_commit();
        }
        cp_async_wait_group<PREFETCH>();
        __syncthreads();

        const uint32_t st_k_s = ring_s + (uint32_t) (stage_c * STAGE_BYTES);
        const uint32_t st_v_s = st_k_s + (uint32_t) KV_HALF_BYTES;
        const int p0 = s * STRIP_ROWS;

        auto load_mk = [&](const int r, float & mk0, float & mk1) -> bool {
            if constexpr (MASK_PACKED) {
                const uint32_t mw  = __ldg(&mrow_u32[r][p0 >> 5]);
                const uint32_t m16 = (mw >> (p0 & 16)) & 0xFFFFu;
                if (m16 == 0u) {
                    return false;
                }
                const int b0 = lane >> 2;
                mk0 = ((m16 >>  b0     ) & 1u) ? 0.0f : -INFINITY;
                mk1 = ((m16 >> (b0 + 8)) & 1u) ? 0.0f : -INFINITY;
                return true;
            } else {
                mk0 = __half2float(__ldg(&mrow_h[r][p0 + (lane >> 2)])) * LOG2E_F;
                mk1 = __half2float(__ldg(&mrow_h[r][p0 + (lane >> 2) + 8])) * LOG2E_F;
                if (__all_sync(0xFFFFFFFFu, mk0 == -INFINITY && mk1 == -INFINITY)) {
                    return false;
                }
                return true;
            }
        };

        auto run_row_smem = [&](const int r, const int sslot) {
            float mk0, mk1;
            if (!load_mk(r, mk0, mk1)) {
                return;
            }
            const uint2 * sq = sQ_w + (size_t) sslot * (Q_WARP_BYTES / sizeof(uint2));
            T_C kq[NG];
            if constexpr (KQ_F16) {
                T_CH kq_h[NG];
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    const int jl = 2 * c + km_c_hi;
                    T_A a;
                    ldmatrix_x4(a, st_k_s + (uint32_t) (km_r * ROW_BYTES + 16 * (jl ^ (km_r & 7))));
                    const uint2 u0 = sq[(0 * NTC + c) * WARP_SIZE + lane];
                    const uint2 u1 = sq[(1 * NTC + c) * WARP_SIZE + lane];
                    T_B b0, b1;
                    b0.x[0] = u32_as_h2(u0.x); b0.x[1] = u32_as_h2(u0.y);
                    b1.x[0] = u32_as_h2(u1.x); b1.x[1] = u32_as_h2(u1.y);
                    mma(kq_h[0], a, b0);
                    mma(kq_h[1], a, b1);
                }
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    const float2 f0 = __half22float2(kq_h[g].x[0]);
                    const float2 f1 = __half22float2(kq_h[g].x[1]);
                    kq[g].x[0] = f0.x; kq[g].x[1] = f0.y;
                    kq[g].x[2] = f1.x; kq[g].x[3] = f1.y;
                }
            } else {
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    const int jl = 2 * c + km_c_hi;
                    T_A a;
                    ldmatrix_x4(a, st_k_s + (uint32_t) (km_r * ROW_BYTES + 16 * (jl ^ (km_r & 7))));
                    const uint2 u0 = sq[(0 * NTC + c) * WARP_SIZE + lane];
                    const uint2 u1 = sq[(1 * NTC + c) * WARP_SIZE + lane];
                    T_B b0, b1;
                    b0.x[0] = u32_as_h2(u0.x); b0.x[1] = u32_as_h2(u0.y);
                    b1.x[0] = u32_as_h2(u1.x); b1.x[1] = u32_as_h2(u1.y);
                    mma(kq[0], a, b0);
                    mma(kq[1], a, b1);
                }
            }
            T_B P[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                kq[g].x[0] += mk0; kq[g].x[1] += mk0;
                kq[g].x[2] += mk1; kq[g].x[3] += mk1;
                P[g] = softmax_row(r, g, kq[g]);
            }
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int jl = 2 * c + vm_c_hi;
                T_A a;
                ldmatrix_x4_trans(a, st_v_s + (uint32_t) (vm_r * ROW_BYTES + 16 * (jl ^ (vm_r & 7))));
                mma(acc_h[r][0][c], a, P[0]);
                mma(acc_h[r][1][c], a, P[1]);
            }
        };

        auto run_row_reg = [&](const int r) {
            float mk0, mk1;
            if (!load_mk(r, mk0, mk1)) {
                return;
            }
            T_C kq[NG];
            if constexpr (KQ_F16) {
                T_CH kq_h[NG];
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    const int jl = 2 * c + km_c_hi;
                    T_A a;
                    ldmatrix_x4(a, st_k_s + (uint32_t) (km_r * ROW_BYTES + 16 * (jl ^ (km_r & 7))));
                    mma(kq_h[0], a, q_reg[0][c]);
                    mma(kq_h[1], a, q_reg[1][c]);
                }
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    const float2 f0 = __half22float2(kq_h[g].x[0]);
                    const float2 f1 = __half22float2(kq_h[g].x[1]);
                    kq[g].x[0] = f0.x; kq[g].x[1] = f0.y;
                    kq[g].x[2] = f1.x; kq[g].x[3] = f1.y;
                }
            } else {
#pragma unroll
                for (int c = 0; c < NTC; ++c) {
                    const int jl = 2 * c + km_c_hi;
                    T_A a;
                    ldmatrix_x4(a, st_k_s + (uint32_t) (km_r * ROW_BYTES + 16 * (jl ^ (km_r & 7))));
                    mma(kq[0], a, q_reg[0][c]);
                    mma(kq[1], a, q_reg[1][c]);
                }
            }
            T_B P[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                kq[g].x[0] += mk0; kq[g].x[1] += mk0;
                kq[g].x[2] += mk1; kq[g].x[3] += mk1;
                P[g] = softmax_row(r, g, kq[g]);
            }
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int jl = 2 * c + vm_c_hi;
                T_A a;
                ldmatrix_x4_trans(a, st_v_s + (uint32_t) (vm_r * ROW_BYTES + 16 * (jl ^ (vm_r & 7))));
                mma(acc_h[r][0][c], a, P[0]);
                mma(acc_h[r][1][c], a, P[1]);
            }
        };

        if constexpr (NR == 1) {
            run_row_reg(0);
        } else if constexpr (NR == 2) {
            run_row_smem(0, 0);
            if (has_r[1]) {
                run_row_reg(1);
            }
        } else {
            run_row_smem(0, 0);
            if (has_r[1]) {
                run_row_smem(1, 1);
            }
            if (has_r[2]) {
                run_row_reg(2);
            }
            if (has_r[3]) {
                float mk0, mk1;
                if (load_mk(3, mk0, mk1)) {
                    T_C kq[NG];
                    const float * Qf0 = reinterpret_cast<const float *>(Qb_tail);
                    const float * Qf1 = reinterpret_cast<const float *>(Qb_tail + (size_t) (8 * nb02));
                    if constexpr (KQ_F16) {
                        T_CH kq_h[NG];
#pragma unroll
                        for (int c = 0; c < NTC; ++c) {
                            const int jl = 2 * c + km_c_hi;
                            T_A a;
                            ldmatrix_x4(a, st_k_s + (uint32_t) (km_r * ROW_BYTES + 16 * (jl ^ (km_r & 7))));
                            const int ch = 16 * c + 2 * (lane & 3);
                            const float2 f00 = __ldg(reinterpret_cast<const float2 *>(Qf0 + ch));
                            const float2 f01 = __ldg(reinterpret_cast<const float2 *>(Qf0 + ch + 8));
                            const float2 f10 = __ldg(reinterpret_cast<const float2 *>(Qf1 + ch));
                            const float2 f11 = __ldg(reinterpret_cast<const float2 *>(Qf1 + ch + 8));
                            T_B b0, b1;
                            b0.x[0] = __floats2half2_rn(f00.x * scale_l2, f00.y * scale_l2);
                            b0.x[1] = __floats2half2_rn(f01.x * scale_l2, f01.y * scale_l2);
                            b1.x[0] = __floats2half2_rn(f10.x * scale_l2, f10.y * scale_l2);
                            b1.x[1] = __floats2half2_rn(f11.x * scale_l2, f11.y * scale_l2);
                            mma(kq_h[0], a, b0);
                            mma(kq_h[1], a, b1);
                        }
#pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            const float2 f0 = __half22float2(kq_h[g].x[0]);
                            const float2 f1 = __half22float2(kq_h[g].x[1]);
                            kq[g].x[0] = f0.x; kq[g].x[1] = f0.y;
                            kq[g].x[2] = f1.x; kq[g].x[3] = f1.y;
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < NTC; ++c) {
                            const int jl = 2 * c + km_c_hi;
                            T_A a;
                            ldmatrix_x4(a, st_k_s + (uint32_t) (km_r * ROW_BYTES + 16 * (jl ^ (km_r & 7))));
                            const int ch = 16 * c + 2 * (lane & 3);
                            const float2 f00 = __ldg(reinterpret_cast<const float2 *>(Qf0 + ch));
                            const float2 f01 = __ldg(reinterpret_cast<const float2 *>(Qf0 + ch + 8));
                            const float2 f10 = __ldg(reinterpret_cast<const float2 *>(Qf1 + ch));
                            const float2 f11 = __ldg(reinterpret_cast<const float2 *>(Qf1 + ch + 8));
                            T_B b0, b1;
                            b0.x[0] = __floats2half2_rn(f00.x * scale_l2, f00.y * scale_l2);
                            b0.x[1] = __floats2half2_rn(f01.x * scale_l2, f01.y * scale_l2);
                            b1.x[0] = __floats2half2_rn(f10.x * scale_l2, f10.y * scale_l2);
                            b1.x[1] = __floats2half2_rn(f11.x * scale_l2, f11.y * scale_l2);
                            mma(kq[0], a, b0);
                            mma(kq[1], a, b1);
                        }
                    }
                    T_B P[NG];
#pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        kq[g].x[0] += mk0; kq[g].x[1] += mk0;
                        kq[g].x[2] += mk1; kq[g].x[3] += mk1;
                        P[g] = softmax_row(3, g, kq[g]);
                    }
#pragma unroll
                    for (int c = 0; c < NTC; ++c) {
                        const int jl = 2 * c + vm_c_hi;
                        T_A a;
                        ldmatrix_x4_trans(a, st_v_s + (uint32_t) (vm_r * ROW_BYTES + 16 * (jl ^ (vm_r & 7))));
                        mma(acc_h[3][0][c], a, P[0]);
                        mma(acc_h[3][1][c], a, P[1]);
                    }
                }
            }
        }

        if constexpr (NSTAGE == 2) {
            __syncthreads();
        }
        stage_c = (stage_c + 1 == NSTAGE) ? 0 : stage_c + 1;
    }

    cp_async_wait_all();

    const bool single = (gridDim.y == 1);
    auto write_row = [&](const int r, const int q_row) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
#pragma unroll
            for (int off = 4; off < WARP_SIZE; off <<= 1) {
                kq_sum[r][g][0] += __shfl_xor_sync(0xFFFFFFFFu, kq_sum[r][g][0], off, WARP_SIZE);
                kq_sum[r][g][1] += __shfl_xor_sync(0xFFFFFFFFu, kq_sum[r][g][1], off, WARP_SIZE);
            }
            const int col0  = 2 * (lane & 3);
            const int col1  = col0 + 1;
            const int headA = head0 + g * 8 + col0;
            const int headB = head0 + g * 8 + col1;
            const float inv0 = single ? (kq_sum[r][g][0] > 0.0f ? (1.0f / kq_sum[r][g][0]) : 0.0f) : 1.0f;
            const float inv1 = single ? (kq_sum[r][g][1] > 0.0f ? (1.0f / kq_sum[r][g][1]) : 0.0f) : 1.0f;
            float * out0 = dst + ((size_t) (q_row * ne02 + headA) * gridDim.y + blockIdx.y) * D;
            float * out1 = dst + ((size_t) (q_row * ne02 + headB) * gridDim.y + blockIdx.y) * D;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const float2 f0 = __half22float2(acc_h[r][g][c].x[0]);
                const float2 f1 = __half22float2(acc_h[r][g][c].x[1]);
                const int d0 = 16 * c + (lane >> 2);
                const int d1 = d0 + 8;
                out0[d0] = f0.x * inv0;
                out0[d1] = f1.x * inv0;
                out1[d0] = f0.y * inv1;
                out1[d1] = f1.y * inv1;
            }
            if (!single && lane < 4) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2 * lane + e;
                    dst_meta[(size_t) (q_row * ne02 + head0 + g * 8 + col) * gridDim.y + blockIdx.y] =
                        make_float2(kq_max[r][g][e] * LN2_F, kq_sum[r][g][e]);
                }
            }
        }
    };

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (has_r[r]) {
            write_row(r, warp + r * NW);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
                     ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif
}

template <int NW, int NR, int NSTAGE, bool MASK_PACKED, bool KQ_F16>
static void launch_one(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = flash_attn_ext_f16_gqa16<NW, NR, NSTAGE, MASK_PACKED, KQ_F16>;
    const int id = ggml_cuda_get_device();
    static bool init[GGML_CUDA_MAX_DEVICES] = {false};
    if (!init[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        init[id] = true;
    }
    const size_t smem_b = shared_bytes(NW, NR, NSTAGE);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WARP_SIZE * NW, smem_b));
        GGML_LOG_WARN("FA F16-GQA16 ENGAGED: NW=%d NR=%d nstage=%d packed=%d kq_f16=%d smem=%zu B -> %d CTA/SM (regs %d, local %zu B)\n",
            NW, NR, NSTAGE, (int) MASK_PACKED, (int) KQ_F16, smem_b, ctas, attr.numRegs, attr.localSizeBytes);
    }
    launch_fattn<D, NW * NR, 16>(
        ctx, dst, kernel, NW, smem_b, STRIP_ROWS,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false);
}

template <int NW, int NR, int NSTAGE>
static void launch_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool mask_packed, const bool kq_f16) {
    if (kq_f16) {
        if (mask_packed) {
            launch_one<NW, NR, NSTAGE, true,  true>(ctx, dst);
        } else {
            launch_one<NW, NR, NSTAGE, false, true>(ctx, dst);
        }
    } else {
        if (mask_packed) {
            launch_one<NW, NR, NSTAGE, true,  false>(ctx, dst);
        } else {
            launch_one<NW, NR, NSTAGE, false, false>(ctx, dst);
        }
    }
}

} // namespace fattn_f16_gqa16

bool ggml_cuda_fattn_f16_gqa16_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool preserve_cand) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_FA_F16_GQA16");
        if (!e || !*e) return false; // opt-in for v0.9.4.1 (=1)
        return atoi(e) != 0;
    }();
    if (!enabled || preserve_cand) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !cp_async_available(cc)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask) {
        return false;
    }
    const bool mask_packed = (mask->type == GGML_TYPE_I32);
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
            (!mask_packed && mask->type != GGML_TYPE_F16)) {
        return false;
    }
    if (Q->ne[0] != 128 || V->ne[0] != 128 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] <= 0 || Q->ne[2] != 16 * K->ne[2]) {
        return false;
    }
    const int n_q = (int) Q->ne[1];
    static const int min_nq = [] {
        const char * e = getenv("GGML_CUDA_FA_F16_GQA16_MIN_NQ");
        if (!e || !*e) return 9;
        return std::max(5, std::min(32, atoi(e)));
    }();
    if (n_q < min_nq || n_q > 32) {
        return false;
    }
    auto reject_once = [&](const char * reason) -> bool {
        static std::atomic_flag rej_logged = ATOMIC_FLAG_INIT;
        if (!rej_logged.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("FA F16-GQA16 SKIP (%s): n_q=%d n_kv=%lld mask_type=%d mask_ne=[%lld,%lld,%lld,%lld] dst_ne=[%lld,%lld,%lld,%lld]\n",
                reason, n_q, (long long) K->ne[1], (int) mask->type,
                (long long) mask->ne[0], (long long) mask->ne[1], (long long) mask->ne[2], (long long) mask->ne[3],
                (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3]);
        }
        return false;
    };
    if (dst->src[4] != nullptr || dst->src[5] != nullptr || dst->src[6] != nullptr ||
            dst->src[7] != nullptr || dst->src[9] != nullptr || ggml_flash_attn_ext_get_lse(dst) != nullptr) {
        return reject_once("extra_src_or_lse");
    }
    if (mask->ne[2] != 1 || mask->ne[3] != 1 || K->ne[1] <= 0 || (K->ne[1] % 16) != 0 || mask->ne[1] < Q->ne[1]) {
        return reject_once("mask_or_kv_shape");
    }
    static const int64_t min_kv = [] {
        const char * e = getenv("GGML_CUDA_FA_F16_GQA16_MIN_KV");
        if (!e || !*e) return (int64_t) 8192;
        return (int64_t) std::max(0, atoi(e));
    }();
    if (K->ne[1] < min_kv) {
        return false;
    }
    if (mask_packed) {
        if ((mask->nb[1] & 3) != 0 || mask->ne[0] * 32 < K->ne[1]) {
            return reject_once("packed_mask_bounds");
        }
    } else if (mask->ne[0] < K->ne[1]) {
        return reject_once("f16_mask_bounds");
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return reject_once("bias_or_softcap");
    }
    if ((K->nb[1] % 16) != 0 || (V->nb[1] % 16) != 0 || (Q->nb[1] % 16) != 0 || (Q->nb[2] % 16) != 0) {
        return reject_once("alignment");
    }
    if (dst->ne[3] != 1 || dst->ne[2] != n_q) {
        return reject_once("dst_shape");
    }
    static const bool kq_f16 = [] {
        const char * e = getenv("GGML_CUDA_FA_F16_GQA16_KQ_F32");
        return !(e && *e && atoi(e) != 0);
    }();
    const size_t smpbo = ggml_cuda_info().devices[ctx.device].smpbo;
    if (n_q <= 8) {
        if (fattn_f16_gqa16::shared_bytes(8, 1, 4) <= smpbo) {
            fattn_f16_gqa16::launch_dispatch<8, 1, 4>(ctx, dst, mask_packed, kq_f16);
            return true;
        }
        if (fattn_f16_gqa16::shared_bytes(8, 1, 3) > smpbo) return false;
        fattn_f16_gqa16::launch_dispatch<8, 1, 3>(ctx, dst, mask_packed, kq_f16);
        return true;
    }
    if (n_q <= 12) {
        if (fattn_f16_gqa16::shared_bytes(12, 1, 4) <= smpbo) {
            fattn_f16_gqa16::launch_dispatch<12, 1, 4>(ctx, dst, mask_packed, kq_f16);
            return true;
        }
        if (fattn_f16_gqa16::shared_bytes(12, 1, 3) > smpbo) return false;
        fattn_f16_gqa16::launch_dispatch<12, 1, 3>(ctx, dst, mask_packed, kq_f16);
        return true;
    }
    if (n_q <= 16) {
        if (fattn_f16_gqa16::shared_bytes(16, 1, 4) <= smpbo) {
            fattn_f16_gqa16::launch_dispatch<16, 1, 4>(ctx, dst, mask_packed, kq_f16);
            return true;
        }
        if (fattn_f16_gqa16::shared_bytes(16, 1, 3) > smpbo) return false;
        fattn_f16_gqa16::launch_dispatch<16, 1, 3>(ctx, dst, mask_packed, kq_f16);
        return true;
    }
    if (n_q <= 24) {
        if (fattn_f16_gqa16::shared_bytes(12, 2, 3) > smpbo) return false;
        fattn_f16_gqa16::launch_dispatch<12, 2, 3>(ctx, dst, mask_packed, kq_f16);
        return true;
    }
    if (fattn_f16_gqa16::shared_bytes(8, 4, 3) > smpbo) {
        return false;
    }
    fattn_f16_gqa16::launch_dispatch<8, 4, 3>(ctx, dst, mask_packed, kq_f16);
    return true;
}
