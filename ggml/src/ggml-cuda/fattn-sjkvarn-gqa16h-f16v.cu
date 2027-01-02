// FATTN-SJKVARN-GQA16H-F16V: Ampere sm_86 single-pass GQA-32 (packed basis128) streaming reader
// combining 284 TOPS INT8 IMMA K with 142 TFLOPS full-rate FP16-accum HMMA V (T_CH acc_h[2][8]).
// Keeping acc_h in half2 halves accumulator registers (64 -> 32 regs) so NG=2 (1.0x KV DRAM read)
// compiles with 0 B register spills while doubling V tensor-core throughput on consumer Ampere sm_86.

#include "fattn-sjkvarn-gqa16h-f16v.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "mma.cuh"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace fattn_sj_kvarn_gqa16h_f16v {

using namespace ggml_cuda_mma;

constexpr int D                 = 256;
constexpr int DH                = 128;
constexpr int NTC               = D / 16;                  // 16 full channel tiles
constexpr int NTC_E             = DH / 16;                 // 8 channel tiles per half
constexpr int NG                = 2;                       // 2 MMA head groups per half (16 Q heads)
constexpr int UNIT              = 128;                     // positions per sealed record
constexpr int STRIP_BYTES       = NTC * WARP_SIZE * 4;     // 2048 B full K or V strip
constexpr int HALF_STRIP_BYTES  = NTC_E * WARP_SIZE * 4;   // 1024 B half K or V strip
constexpr int HCH               = HALF_STRIP_BYTES / 16;   // 64 x 16 B chunks per half strip
constexpr int META_BYTES        = 96;                      // ktok, vscale, vzero: 16 halves each
constexpr int META_KTOK         = 2 * HALF_STRIP_BYTES;
constexpr int META_VS           = META_KTOK + 32;
constexpr int META_VZ           = META_VS + 32;
constexpr int STAGE_BYTES_H     = 2 * HALF_STRIP_BYTES + META_BYTES; // 2144 B per half strip
constexpr int EXACT_ROW_BYTES_H = DH * 2;                  // 256 B per half exact row
constexpr int EXACT_BYTES_H     = 16 * EXACT_ROW_BYTES_H;  // 4096 B per half exact strip
constexpr int RMETA_KZ          = 2 * D;
constexpr int RMETA_VCH         = 4 * D;
constexpr int RMETA_BYTES       = 6 * D;                   // 1536 B
constexpr size_t VDEC_BYTES_H   = NTC_E * WARP_SIZE * sizeof(uint4); // 4096 B cooperative decoded V strip
constexpr size_t QI_WARP_BYTES_H = NG * (NTC_E / 2) * WARP_SIZE * sizeof(uint2); // 2048 B/warp
constexpr size_t QMETA_WARP_BYTES_H = 4 * NG * 2 * sizeof(float4); // 256 B/warp (4 lane&3 slots x 2 groups x lo/hi float4)

constexpr int32_t KBIAS_I = 0x4BC00000;
constexpr float   KBIAS_F = 25165824.0f;
constexpr float   LOG2E_F = 1.4426950408889634074f;
constexpr float   LN2_F   = 0.6931471805599453094f;

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;
typedef tile<16, 4, half2> T_CH;

static __host__ __device__ __forceinline__ constexpr size_t split_bytes_h(const int nstage) {
    const size_t body = (size_t) nstage * STAGE_BYTES_H + 2 * RMETA_BYTES;
    return body > (size_t) (2 * EXACT_BYTES_H) ? body : (size_t) (2 * EXACT_BYTES_H);
}

static __host__ __device__ __forceinline__ size_t shared_bytes_h(const int NT, const int nstage) {
    return split_bytes_h(nstage) + VDEC_BYTES_H + (size_t) NT * (QI_WARP_BYTES_H + QMETA_WARP_BYTES_H);
}

static __device__ __forceinline__ uint32_t h2_as_u32(const half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ void split_sync(const int nthreads) {
    asm volatile("bar.sync 1, %0;" :: "r"(nthreads) : "memory");
}

static __device__ __forceinline__ uint32_t lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
}

static __device__ __forceinline__ void decode_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ q) {
    const half2 m1024 = make_half2(1024.0f, 1024.0f);
    const half2 c16   = make_half2(0.0625f, 0.0625f);
    const half2 m64   = make_half2(-64.0f, -64.0f);
    const uint32_t y  = x >> 8;
    const half2 r0 = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x000F000FU, magic));
    const half2 r1 = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x00F000F0U, magic));
    const half2 r2 = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x000F000FU, magic));
    const half2 r3 = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x00F000F0U, magic));
    q[0] = __hsub2(r0, m1024);
    q[1] = __hfma2(r1, c16, m64);
    q[2] = __hsub2(r2, m1024);
    q[3] = __hfma2(r3, c16, m64);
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

static __device__ __forceinline__ void imma_u8s8(int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

template <int NT, int NSTAGE, bool BODY_NOMASK>
__launch_bounds__(WARP_SIZE * NT, (NT <= 8) ? 2 : 1)
static __global__ void flash_attn_ext_sj_kvarn_gqa16h_f16v(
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
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne01, ne03, nb03,
                     ne10, ne12, ne13, nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    extern __shared__ __align__(16) char smem[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid_s  = warp * WARP_SIZE + lane;
    constexpr int NTHR_S = NT * WARP_SIZE;

    const int half_side = (int) (blockIdx.z & 1u);
    const int z_KV      = (int) (blockIdx.z >> 1);
    const int head0     = z_KV * 32 + half_side * 16;
    const int CT0       = half_side * NTC_E;
    const int hcol      = lane >> 2;

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
    const int n_kv_pad = ne11;
    const int G16      = kv.G / 16;

    const int nsplit = gridDim.y;
    const int split  = blockIdx.y;
    const int sb0    = kv.S / 16;
    const int sb1    = kv.B / 16;
    const int nbody  = sb1 - sb0;
    const int s_lo   = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
    const int s_hi   = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);

    int gi = 0, sli = 0;
    if (s_lo < s_hi) {
        const int off0 = 16 * s_lo - kv.S;
        gi  = off0 / kv.G;
        sli = (off0 - gi * kv.G) / 16;
    }
    int gc = gi, slc = sli;
    int stage_i = 0, stage_c = 0;

    const int n_q_real = (int) ne01.z;
    const int q_row    = (warp < n_q_real) ? warp : (n_q_real - 1);
    const char  * Qf_b = Q + (size_t) q_row * nb01 + (size_t) (head0 + hcol) * nb02;
    const half  * mrow_h = (const half *) (mask + (size_t) q_row * nb31);
    const float scale_l2 = scale * LOG2E_F;

    constexpr size_t SPLIT_B = split_bytes_h(NSTAGE);
    char * ring  = smem;
    char * rmeta = ring + NSTAGE * STAGE_BYTES_H;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE * STAGE_BYTES_H;
    uint4 * const sV_dec = reinterpret_cast<uint4 *>(smem + SPLIT_B);
    uint2 * const sQi_w  = reinterpret_cast<uint2 *>(smem + SPLIT_B + VDEC_BYTES_H + (size_t) warp * QI_WARP_BYTES_H);
    float4 * const sQmeta_w = reinterpret_cast<float4 *>(smem + SPLIT_B + VDEC_BYTES_H + (size_t) NT * QI_WARP_BYTES_H + (size_t) warp * QMETA_WARP_BYTES_H);

    auto issue_half = [&](const int g, const int sl, const int stage, const bool with_meta) {
        const char * rec = fattn_sj_kvarn_rec(kv, g);
        const char * ks  = rec + sl * STRIP_BYTES + CT0 * 128;
        const char * vs  = rec + sl * STRIP_BYTES + kv.v_payload + CT0 * 128;
        const uint32_t dst_s = ring_s + stage * STAGE_BYTES_H;

        if (with_meta) {
            const uint32_t dst_m = rmeta_s + (g & 1) * RMETA_BYTES;
            if (tid_s < RMETA_VCH / 16) {
                cp_async_cg_16<0>(dst_m + 16 * tid_s, rec + kv.k_scale + 16 * tid_s);
            } else if (tid_s < RMETA_BYTES / 16) {
                const int q = tid_s - RMETA_VCH / 16;
                cp_async_cg_16<0>(dst_m + RMETA_VCH + 16 * q, rec + kv.v_ch + 16 * q);
            }
        }

        if (tid_s < HCH) {
            cp_async_cg_16<0>(dst_s + 16 * tid_s, ks + 16 * tid_s);
        } else if (tid_s < 2 * HCH) {
            const int q = tid_s - HCH;
            cp_async_cg_16<0>(dst_s + HALF_STRIP_BYTES + 16 * q, vs + 16 * q);
        }
        if (tid_s < 6) {
            const int half_off = 16 * (tid_s & 1);
            const char * src = tid_s < 2 ? rec + kv.k_tok   + sl * 32 + half_off
                             : tid_s < 4 ? rec + kv.v_scale + sl * 32 + half_off
                             :             rec + kv.v_zero  + sl * 32 + half_off;
            cp_async_cg_16<0>(dst_s + 2 * HALF_STRIP_BYTES + 16 * tid_s, src);
        }
        cp_async_commit();
    };

    if (s_lo < s_hi) {
        issue_half(gi, sli, 0, true);
        if (++sli == G16) { sli = 0; ++gi; }
        stage_i = 1;
    }

    auto load_q_half2 = [&](const int g, const int c) -> uint2 {
        const float * Qf = reinterpret_cast<const float *>(Qf_b + (size_t) (g * 8) * (size_t) nb02);
        const int ch = 16 * (CT0 + c) + 2 * (lane & 3);
        const float2 f0 = *reinterpret_cast<const float2 *>(Qf + ch);
        const float2 f1 = *reinterpret_cast<const float2 *>(Qf + ch + 8);
        return make_uint2(
            h2_as_u32(__floats2half2_rn(f0.x * scale_l2, f0.y * scale_l2)),
            h2_as_u32(__floats2half2_rn(f1.x * scale_l2, f1.y * scale_l2)));
    };

    T_CH     acc_h[NG][NTC_E]; // 32 regs total for 16 Q heads x 128 dims!
    float    kq_max[NG][2] = {{-FLT_MAX / 2, -FLT_MAX / 2}, {-FLT_MAX / 2, -FLT_MAX / 2}};
    float    kq_sum[NG][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float    pz[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    auto setup_body = [&](const char * rm) {
        const uint2 * ks2 = reinterpret_cast<const uint2 *>(rm            + 2 * (lane & 3) * (D / 4));
        const uint2 * kz2 = reinterpret_cast<const uint2 *>(rm + RMETA_KZ + 2 * (lane & 3) * (D / 4));
        const half2 mag = fattn_sj_kvarn_u32_as_half2(0x64806480U); // 1152.0f
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            half2 am = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                const uint2 q  = load_q_half2(g, c);
                const uint2 ks = ks2[CT0 + c];
                const half2 p0 = __hmul2(fattn_sj_kvarn_u32_as_half2(q.x), fattn_sj_kvarn_u32_as_half2(ks.x));
                const half2 p1 = __hmul2(fattn_sj_kvarn_u32_as_half2(q.y), fattn_sj_kvarn_u32_as_half2(ks.y));
                am = __hmax2(am, __hmax2(__habs2(p0), __habs2(p1)));
            }
            float amax = fmaxf(__low2float(am), __high2float(am));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, WARP_SIZE));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, WARP_SIZE));
            const float isq  = amax > 0.0f ? fminf(126.5f / amax, 65504.0f) : 0.0f;
            const float sq   = isq > 0.0f ? (1.0f / isq) : 0.0f;
            const half2 isq2 = __float2half2_rn(isq);
            const half2 nsq2 = __float2half2_rn(-sq);
            float cr = 0.0f;
            half2 eps2 = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int c = 0; c < NTC_E; c += 2) {
                uint32_t qpair[2];
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int cc = c + sub;
                    const uint2 q  = load_q_half2(g, cc);
                    const uint2 ks = ks2[CT0 + cc];
                    const uint2 kz = kz2[CT0 + cc];
                    const half2 q0h = fattn_sj_kvarn_u32_as_half2(q.x);
                    const half2 q1h = fattn_sj_kvarn_u32_as_half2(q.y);
                    const half2 p0  = __hmul2(q0h, fattn_sj_kvarn_u32_as_half2(ks.x));
                    const half2 p1  = __hmul2(q1h, fattn_sj_kvarn_u32_as_half2(ks.y));
                    const half2 h0  = __hfma2(p0, isq2, mag);
                    const half2 h1  = __hfma2(p1, isq2, mag);
                    qpair[sub] = __byte_perm(h2_as_u32(h0), h2_as_u32(h1), 0x6240) ^ 0x80808080U;
                    eps2 = __hadd2(eps2, __hfma2(__hsub2(h0, mag), nsq2, p0));
                    eps2 = __hadd2(eps2, __hfma2(__hsub2(h1, mag), nsq2, p1));
                    const float2 z0 = __half22float2(__hmul2(q0h, fattn_sj_kvarn_u32_as_half2(kz.x)));
                    const float2 z1 = __half22float2(__hmul2(q1h, fattn_sj_kvarn_u32_as_half2(kz.y)));
                    cr += (z0.x + z0.y) + (z1.x + z1.y);
                }
                sQi_w[(g * (NTC_E / 2) + (c >> 1)) * WARP_SIZE + lane] = make_uint2(qpair[0], qpair[1]);
            }
            cr += 7.5f * (__low2float(eps2) + __high2float(eps2));
            cr += __shfl_xor_sync(0xFFFFFFFFu, cr, 1, WARP_SIZE);
            cr += __shfl_xor_sync(0xFFFFFFFFu, cr, 2, WARP_SIZE);
            const float cr0 = __shfl_sync(0xFFFFFFFFu, cr, 8 * (lane & 3),     WARP_SIZE);
            const float cr1 = __shfl_sync(0xFFFFFFFFu, cr, 8 * (lane & 3) + 4, WARP_SIZE);
            const float sqc0 = __shfl_sync(0xFFFFFFFFu, sq, 8 * (lane & 3),     WARP_SIZE);
            const float sqc1 = __shfl_sync(0xFFFFFFFFu, sq, 8 * (lane & 3) + 4, WARP_SIZE);
            if (lane < 4) {
                const float sl0 = 0.5f * sqc0;
                const float sl1 = 0.5f * sqc1;
                const float sh0 = 0.0625f * sl0;
                const float sh1 = 0.0625f * sl1;
                sQmeta_w[lane * 4 + g * 2 + 0] = make_float4(sl0, sl1, fmaf(-sl0, KBIAS_F, cr0), fmaf(-sl1, KBIAS_F, cr1));
                sQmeta_w[lane * 4 + g * 2 + 1] = make_float4(sh0, sh1, fmaf(-sh0, KBIAS_F, cr0), fmaf(-sh1, KBIAS_F, cr1));
            }
            __syncwarp();
        }
    };

    auto record_change = [&](const char * rec_old, const char * rec_new, const bool has_new) {
        const uint32_t * vo = reinterpret_cast<const uint32_t *>(rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
        const uint32_t * vn = has_new ? reinterpret_cast<const uint32_t *>(rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
        float z0[NG], z1[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float z0s = pz[g][0], z1s = pz[g][1];
#pragma unroll
            for (int off = 4; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFFu, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFFu, z1s, off, WARP_SIZE);
            }
            z0[g] = z0s; z1[g] = z1s;
            pz[g][0] = 0.0f; pz[g][1] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[CT0 + c]));
            float rlo, rhi;
            if (has_new) {
                const float2 n = __half22float2(fattn_sj_kvarn_u32_as_half2(vn[CT0 + c]));
                rlo = __fdividef(o.x, n.x);
                rhi = __fdividef(o.y, n.y);
            } else {
                rlo = o.x;
                rhi = o.y;
            }
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const float2 f0 = __half22float2(acc_h[g][c].x[0]);
                const float2 f1 = __half22float2(acc_h[g][c].x[1]);
                acc_h[g][c].x[0] = __floats2half2_rn((f0.x + z0[g]) * rlo, (f0.y + z1[g]) * rlo);
                acc_h[g][c].x[1] = __floats2half2_rn((f1.x + z0[g]) * rhi, (f1.y + z1[g]) * rhi);
            }
        }
    };

    auto softmax_exact = [&](const int g, T_C & kq) -> T_B {
        float mx0 = fmaxf(kq.x[0], kq.x[2]);
        float mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off, WARP_SIZE));
        }
        const float nm0 = fmaxf(kq_max[g][0], mx0);
        const float nm1 = fmaxf(kq_max[g][1], mx1);
        const bool changed = nm0 != kq_max[g][0] || nm1 != kq_max[g][1];
        if (__any_sync(0xFFFFFFFFu, changed)) {
            const float sc0 = exp2f(kq_max[g][0] - nm0);
            const float sc1 = exp2f(kq_max[g][1] - nm1);
            kq_max[g][0] = nm0; kq_max[g][1] = nm1;
            kq_sum[g][0] *= sc0; kq_sum[g][1] *= sc1;
            pz[g][0]     *= sc0; pz[g][1]     *= sc1;
            const half2 sc_h = __floats2half2_rn(sc0, sc1);
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                acc_h[g][c].x[0] = __hmul2(acc_h[g][c].x[0], sc_h);
                acc_h[g][c].x[1] = __hmul2(acc_h[g][c].x[1], sc_h);
            }
        }
        kq.x[0] = exp2f(kq.x[0] - nm0);
        kq.x[1] = exp2f(kq.x[1] - nm1);
        kq.x[2] = exp2f(kq.x[2] - nm0);
        kq.x[3] = exp2f(kq.x[3] - nm1);
        kq_sum[g][0] += kq.x[0] + kq.x[2];
        kq_sum[g][1] += kq.x[1] + kq.x[3];
        return get_transposed(get_half2(kq));
    };

    auto issue_exact_half = [&](const char * rows, const size_t nb, const int type, const int buf) {
        char *         dst_ring   = ring   + (size_t) buf * EXACT_BYTES_H;
        const uint32_t dst_ring_s = ring_s + (uint32_t) (buf * EXACT_BYTES_H);
        constexpr int XCH = EXACT_ROW_BYTES_H / 16;
        if (type == GGML_TYPE_TQ6_0) {
            const float tq6_mag = TQ6_CENTROIDS[32 + lane];
            for (int q = tid_s; q < 16 * XCH; q += NTHR_S) {
                const int r  = q / XCH;
                const int jl = q % XCH;
                const int j  = half_side * XCH + jl;
                const int c8 = j & 15;
                const block_tq6_0 * b = ((const block_tq6_0 *) (rows + (size_t) r * nb)) + (j >> 4);
                const float    norm = __half2float(b->norm);
                const uint32_t qs0  = (uint32_t) (*(const uint16_t *) (b->qs + 4 * c8));
                const uint32_t qs1  = (uint32_t) (*(const uint16_t *) (b->qs + 4 * c8 + 2));
                const uint32_t qh2  = (uint32_t) (*(const uint16_t *) (b->qh + 2 * c8));
                union { uint4 u4; half2 v[4]; } pkt;
                auto dec2 = [&](const uint32_t qs_b, const uint32_t qh_4) -> half2 {
                    const int q0 = (int) ((qs_b & 0xFu) | ((qh_4 & 3u) << 4));
                    const int q1 = (int) (((qs_b >> 4) & 0xFu) | (((qh_4 >> 2) & 3u) << 4));
                    return __floats2half2_rn(
                        fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q0) * norm,
                        fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q1) * norm);
                };
                pkt.v[0] = dec2(qs0,      qh2);
                pkt.v[1] = dec2(qs0 >> 8, qh2 >> 4);
                pkt.v[2] = dec2(qs1,      qh2 >> 8);
                pkt.v[3] = dec2(qs1 >> 8, qh2 >> 12);
                *(uint4 *) (dst_ring + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7))) = pkt.u4;
            }
        } else if (type == GGML_TYPE_F16) {
            for (int q = tid_s; q < 16 * XCH; q += NTHR_S) {
                const int r  = q / XCH;
                const int jl = q % XCH;
                const int j  = half_side * XCH + jl;
                cp_async_cg_16<0>(dst_ring_s + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7)), rows + (size_t) r * nb + 16 * j);
            }
            cp_async_commit();
            cp_async_wait_all();
        } else {
            for (int q = tid_s; q < 16 * XCH; q += NTHR_S) {
                const int r  = q / XCH;
                const int jl = q % XCH;
                const int j  = half_side * XCH + jl;
                half2 * out = (half2 *) (dst_ring + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r * nb, 4 * j + i, type, 0.0f);
                }
            }
        }
    };

    auto exact_word = [&](const int r, const int cp_local, const int buf) -> uint32_t {
        return *(const uint32_t *) (ring + (size_t) buf * EXACT_BYTES_H + r * EXACT_ROW_BYTES_H +
                                    16 * ((cp_local >> 2) ^ (r & 7)) + 4 * (cp_local & 3));
    };

    int cur_id = INT_MIN;
    const char * cur_rm = nullptr;

    for (int s = s_lo; s < s_hi; ++s) {
        if (s + 1 < s_hi) {
            issue_half(gi, sli, stage_i, sli == 0);
            if (++sli == G16) { sli = 0; ++gi; }
            stage_i = stage_i + 1 == 3 ? 0 : stage_i + 1;
        } else {
            cp_async_commit();
        }
        cp_async_wait_group<1>();
        split_sync(NTHR_S);

        const char * rm = rmeta + (gc & 1) * RMETA_BYTES;
        if (gc != cur_id) {
            if (cur_id != INT_MIN) {
                record_change(cur_rm, rm, true);
            }
            setup_body(rm);
            cur_id = gc;
            cur_rm = rm;
        }

        const char * st = ring + stage_c * STAGE_BYTES_H;
        const uint32_t * kwp = reinterpret_cast<const uint32_t *>(st) + lane;
        const uint32_t * v_base = reinterpret_cast<const uint32_t *>(st + HALF_STRIP_BYTES);
        const int p0c = kv.S + gc * kv.G + slc * 16;

        // Cooperatively decode the 256 packed 4-bit V words once per CTA into sV_dec (4 KB SMEM).
        // STS.128 overlaps with K IMMA + softmax; split_sync before V HMMA guarantees visibility.
        {
            const uint32_t magic = 0x64006400U;
            if constexpr (NTHR_S >= 256) {
                if (tid_s < 256) {
                    half2 qv[4];
                    decode_pairs(v_base[tid_s], magic, qv);
                    sV_dec[tid_s] = *reinterpret_cast<const uint4 *>(qv);
                }
            } else {
#pragma unroll 1
                for (int i = tid_s; i < 256; i += NTHR_S) {
                    half2 qv[4];
                    decode_pairs(v_base[i], magic, qv);
                    sV_dec[i] = *reinterpret_cast<const uint4 *>(qv);
                }
            }
        }

        half mk0_h = __float2half(0.0f), mk1_h = __float2half(0.0f);
        if constexpr (!BODY_NOMASK) {
            mk0_h = __ldg(&mrow_h[p0c + (lane >> 2)]);
            mk1_h = __ldg(&mrow_h[p0c + (lane >> 2) + 8]);
        }

        // 1. K MMAs: 8 u8.s8 IMMAs (284 TOPS)
        int32_t k0[NG] = {KBIAS_I, KBIAS_I}, k1[NG] = {KBIAS_I, KBIAS_I};
        int32_t k2[NG] = {KBIAS_I, KBIAS_I}, k3[NG] = {KBIAS_I, KBIAS_I};
#pragma unroll
        for (int c = 0; c < NTC_E; c += 2) {
            const uint32_t x0 = kwp[c * WARP_SIZE];
            const uint32_t x1 = kwp[(c + 1) * WARP_SIZE];
            const uint32_t a0 = x0 & 0x0F0F0F0FU;
            const uint32_t a1 = x0 & 0xF0F0F0F0U;
            const uint32_t a2 = x1 & 0x0F0F0F0FU;
            const uint32_t a3 = x1 & 0xF0F0F0F0U;
            const uint2 qp0 = sQi_w[(0 * (NTC_E / 2) + (c >> 1)) * WARP_SIZE + lane];
            const uint2 qp1 = sQi_w[(1 * (NTC_E / 2) + (c >> 1)) * WARP_SIZE + lane];
            imma_u8s8(k0[0], k1[0], k2[0], k3[0], a0, a1, a2, a3, qp0.x, qp0.y);
            imma_u8s8(k0[1], k1[1], k2[1], k3[1], a0, a1, a2, a3, qp1.x, qp1.y);
        }

        const half * ktok = reinterpret_cast<const half *>(st + META_KTOK);
        const half * vsh  = reinterpret_cast<const half *>(st + META_VS);
        const half * vzh  = reinterpret_cast<const half *>(st + META_VZ);
        const float tok0  = __half2float(ktok[lane >> 2]);
        const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
        const float mk0   = BODY_NOMASK ? 0.0f : __half2float(mk0_h);
        const float mk1   = BODY_NOMASK ? 0.0f : __half2float(mk1_h);

        T_C kq[NG];
        const int qm_base = (lane & 3) * 4;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const float4 mlo = sQmeta_w[qm_base + g * 2 + 0];
            const float4 mhi = sQmeta_w[qm_base + g * 2 + 1];
            kq[g].x[0] = fmaf(tok0, fmaf(mlo.x, __int_as_float(k0[g]), mlo.z), mk0);
            kq[g].x[1] = fmaf(tok0, fmaf(mlo.y, __int_as_float(k1[g]), mlo.w), mk0);
            kq[g].x[2] = fmaf(tok1, fmaf(mhi.x, __int_as_float(k2[g]), mhi.z), mk1);
            kq[g].x[3] = fmaf(tok1, fmaf(mhi.y, __int_as_float(k3[g]), mhi.w), mk1);
        }

        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
        const half2 vs_b0 = *reinterpret_cast<const half2 *>(vsh + 2 * (lane & 3));
        const half2 vs_b1 = *reinterpret_cast<const half2 *>(vsh + 2 * (lane & 3) + 8);

        T_B P[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            P[g] = softmax_exact(g, kq[g]);
            P[g].x[0] = __hmul2(P[g].x[0], vs_b0);
            P[g].x[1] = __hmul2(P[g].x[1], vs_b1);
            pz[g][0] += kq[g].x[0] * vz_c.x + kq[g].x[2] * vz_c.y;
            pz[g][1] += kq[g].x[1] * vz_c.x + kq[g].x[3] * vz_c.y;
        }

        split_sync(NTHR_S);

        // 2. V MMAs: 16 full-rate FP16-accum HMMAs reading pre-decoded sV_dec via LDS.128!
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            T_A a;
            *reinterpret_cast<uint4 *>(a.x) = sV_dec[c * WARP_SIZE + lane];
            mma(acc_h[0][c], a, P[0]);
            mma(acc_h[1][c], a, P[1]);
        }

        if (G16 < 3) {
            split_sync(NTHR_S);
        }
        if (++slc == G16) { slc = 0; ++gc; }
        stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
    }

    if (cur_id != INT_MIN) {
        record_change(cur_rm, nullptr, false);
    }
    cp_async_wait_all();
    split_sync(NTHR_S);

    const int n_ex_sink = kv.S / 16;
    const int far_end   = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_end    = far_end > 0 ? min(n_kv_pad, max(kv.B, 16 * ((far_end + 15) / 16))) : n_kv_pad;
    const int n_ex      = n_ex_sink + (ex_end - kv.B) / 16;
    const char * Kh     = K + (size_t) z_KV * nb12;
    const char * Vh     = V + (size_t) z_KV * nb22;
    const fattn_sj_kvarn_ctx kv_ex = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);

#pragma unroll 1
    for (int e = split; e < n_ex; e += nsplit) {
        const int p0   = e < n_ex_sink ? 16 * e : kv_ex.B + 16 * (e - n_ex_sink);
        const int row0 = p0 < kv_ex.S ? p0 : kv_ex.S + (p0 - kv_ex.S) % kv_ex.cap;
        const bool f16_sink = p0 < kv_ex.S && kv_ex.sink_type == GGML_TYPE_F16;
        const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv_ex, nb11, row0, false) : Kh + (size_t) row0 * nb11;
        const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv_ex, nb21, row0, true)  : Vh + (size_t) row0 * nb21;

        issue_exact_half(Kr, f16_sink ? kv_ex.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv_ex.type_k, 0);
        split_sync(NTHR_S);

        T_C kq[NG];
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = (lane >> 2) + 8 * (l & 1);
                const int cp  = 8 * c + 4 * (l >> 1) + (lane & 3);
                a.x[l] = fattn_sj_kvarn_u32_as_half2(exact_word(row, cp, 0));
            }
            const uint2 q0u = load_q_half2(0, c);
            const uint2 q1u = load_q_half2(1, c);
            T_B b0, b1;
            b0.x[0] = fattn_sj_kvarn_u32_as_half2(q0u.x); b0.x[1] = fattn_sj_kvarn_u32_as_half2(q0u.y);
            b1.x[0] = fattn_sj_kvarn_u32_as_half2(q1u.x); b1.x[1] = fattn_sj_kvarn_u32_as_half2(q1u.y);
            mma(kq[0], a, b0);
            mma(kq[1], a, b1);
        }
        const float mk0 = __half2float(mrow_h[p0 + (lane >> 2)]);
        const float mk1 = __half2float(mrow_h[p0 + (lane >> 2) + 8]);
        T_B P[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            kq[g].x[0] += mk0; kq[g].x[1] += mk0; kq[g].x[2] += mk1; kq[g].x[3] += mk1;
            P[g] = softmax_exact(g, kq[g]);
        }

        issue_exact_half(Vr, f16_sink ? kv_ex.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv_ex.type_v, 1);
        split_sync(NTHR_S);
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = 8 * (l >> 1) + (lane >> 2);
                const int cp  = 8 * c + 4 * (l & 1) + (lane & 3);
                a.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp, 1)));
            }
            mma(acc_h[0][c], a, P[0]);
            mma(acc_h[1][c], a, P[1]);
        }
    }

#pragma unroll
    for (int g = 0; g < NG; ++g) {
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            kq_sum[g][0] += __shfl_xor_sync(0xFFFFFFFFu, kq_sum[g][0], off, WARP_SIZE);
            kq_sum[g][1] += __shfl_xor_sync(0xFFFFFFFFu, kq_sum[g][1], off, WARP_SIZE);
        }
    }

    const bool single = (gridDim.y == 1);
    if (warp < n_q_real) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int col0  = 2 * (lane & 3);
            const int col1  = col0 + 1;
            const int headA = head0 + g * 8 + col0;
            const int headB = head0 + g * 8 + col1;
            if (single) {
                const float inv0 = 1.0f / kq_sum[g][0];
                const float inv1 = 1.0f / kq_sum[g][1];
                float * out0 = dst + ((size_t) (warp * ne02 + headA)) * D;
                float * out1 = dst + ((size_t) (warp * ne02 + headB)) * D;
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    const float2 f0 = __half22float2(acc_h[g][c].x[0]);
                    const float2 f1 = __half22float2(acc_h[g][c].x[1]);
                    const int d0 = 16 * (CT0 + c) + (lane >> 2);
                    const int d1 = d0 + 8;
                    out0[d0] = f0.x * inv0;
                    out0[d1] = f1.x * inv0;
                    out1[d0] = f0.y * inv1;
                    out1[d1] = f1.y * inv1;
                }
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    const int d0 = 16 * ((NTC_E - CT0) + c) + (lane >> 2);
                    const int d1 = d0 + 8;
                    out0[d0] = 0.0f; out0[d1] = 0.0f;
                    out1[d0] = 0.0f; out1[d1] = 0.0f;
                }
            } else {
                // Packed half-D (128 floats) partial buffer; flash_attn_combine_results_half128 places it in CT0 and zeroes the opposite half.
                float * out0 = dst + ((size_t) (warp * ne02 + headA) * gridDim.y + blockIdx.y) * DH;
                float * out1 = dst + ((size_t) (warp * ne02 + headB) * gridDim.y + blockIdx.y) * DH;
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    const float2 f0 = __half22float2(acc_h[g][c].x[0]);
                    const float2 f1 = __half22float2(acc_h[g][c].x[1]);
                    const int d0 = 16 * c + (lane >> 2);
                    const int d1 = d0 + 8;
                    out0[d0] = f0.x;
                    out0[d1] = f1.x;
                    out1[d0] = f0.y;
                    out1[d1] = f1.y;
                }
            }
            if (!single && lane < 4) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2 * lane + e;
                    dst_meta[(size_t) (warp * ne02 + head0 + g * 8 + col) * gridDim.y + blockIdx.y] =
                        make_float2(kq_max[g][e] * LN2_F, kq_sum[g][e]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
                     ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif
}

template <int NT, int NR, int NSTAGE, bool BODY_NOMASK>
__launch_bounds__(WARP_SIZE * NT, 1)
static __global__ void flash_attn_ext_sj_kvarn_gqa16h_f16v_nr(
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
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne01, ne03, nb03,
                     ne10, ne12, ne13, nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    extern __shared__ __align__(16) char smem[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid_s  = warp * WARP_SIZE + lane;
    constexpr int NTHR_S = NT * WARP_SIZE;

    const int half_side = (int) (blockIdx.z & 1u);
    const int z_KV      = (int) (blockIdx.z >> 1);
    const int head0     = z_KV * 32 + half_side * 16;
    const int CT0       = half_side * NTC_E;
    const int hcol      = lane >> 2;

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
    const int n_kv_pad = ne11;
    const int G16      = kv.G / 16;

    const int nsplit = gridDim.y;
    const int split  = blockIdx.y;
    const int sb0    = kv.S / 16;
    const int sb1    = kv.B / 16;
    const int nbody  = sb1 - sb0;
    const int s_lo   = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
    const int s_hi   = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);

    int gi = 0, sli = 0;
    if (s_lo < s_hi) {
        const int off0 = 16 * s_lo - kv.S;
        gi  = off0 / kv.G;
        sli = (off0 - gi * kv.G) / 16;
    }
    int gc = gi, slc = sli;
    int stage_i = 0, stage_c = 0;

    const int n_q_real = (int) ne01.z;
    int q_row[NR];
    bool has_r[NR];
    const char * Qf_b[NR];
    const half * mrow_h[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int qr = warp + r * NT;
        has_r[r]  = (qr < n_q_real);
        q_row[r]  = has_r[r] ? qr : (n_q_real - 1);
        Qf_b[r]   = Q + (size_t) q_row[r] * nb01 + (size_t) (head0 + hcol) * nb02;
        mrow_h[r] = (const half *) (mask + (size_t) q_row[r] * nb31);
    }
    const float scale_l2 = scale * LOG2E_F;

    constexpr size_t SPLIT_B = split_bytes_h(NSTAGE);
    char * ring  = smem;
    char * rmeta = ring + NSTAGE * STAGE_BYTES_H;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE * STAGE_BYTES_H;
    uint4  * const sV_dec   = reinterpret_cast<uint4 *>(smem + SPLIT_B);
    uint2  * const sQi_base = reinterpret_cast<uint2 *>(smem + SPLIT_B + VDEC_BYTES_H);
    float4 * const sQm_base = reinterpret_cast<float4 *>(smem + SPLIT_B + VDEC_BYTES_H + (size_t) (NR * NT) * QI_WARP_BYTES_H);
    uint2  * sQi_w[NR];
    float4 * sQmeta_w[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        sQi_w[r]    = sQi_base + (size_t) (warp + r * NT) * (QI_WARP_BYTES_H / sizeof(uint2));
        sQmeta_w[r] = sQm_base + (size_t) (warp + r * NT) * (QMETA_WARP_BYTES_H / sizeof(float4));
    }

    auto issue_half = [&](const int g, const int sl, const int stage, const bool with_meta) {
        const char * rec = fattn_sj_kvarn_rec(kv, g);
        const char * ks  = rec + sl * STRIP_BYTES + CT0 * 128;
        const char * vs  = rec + sl * STRIP_BYTES + kv.v_payload + CT0 * 128;
        const uint32_t dst_s = ring_s + stage * STAGE_BYTES_H;

        if (with_meta) {
            const uint32_t dst_m = rmeta_s + (g & 1) * RMETA_BYTES;
            if (tid_s < RMETA_VCH / 16) {
                cp_async_cg_16<0>(dst_m + 16 * tid_s, rec + kv.k_scale + 16 * tid_s);
            } else if (tid_s < RMETA_BYTES / 16) {
                const int q = tid_s - RMETA_VCH / 16;
                cp_async_cg_16<0>(dst_m + RMETA_VCH + 16 * q, rec + kv.v_ch + 16 * q);
            }
        }
        if (tid_s < HCH) {
            cp_async_cg_16<0>(dst_s + 16 * tid_s, ks + 16 * tid_s);
        } else if (tid_s < 2 * HCH) {
            const int q = tid_s - HCH;
            cp_async_cg_16<0>(dst_s + HALF_STRIP_BYTES + 16 * q, vs + 16 * q);
        }
        if (tid_s < 6) {
            const int half_off = 16 * (tid_s & 1);
            const char * src = tid_s < 2 ? rec + kv.k_tok   + sl * 32 + half_off
                             : tid_s < 4 ? rec + kv.v_scale + sl * 32 + half_off
                             :             rec + kv.v_zero  + sl * 32 + half_off;
            cp_async_cg_16<0>(dst_s + 2 * HALF_STRIP_BYTES + 16 * tid_s, src);
        }
        cp_async_commit();
    };

    if (s_lo < s_hi) {
        issue_half(gi, sli, 0, true);
        if (++sli == G16) { sli = 0; ++gi; }
        stage_i = 1;
    }

    auto load_q_half2 = [&](const int r, const int g, const int c) -> uint2 {
        const float * Qf = reinterpret_cast<const float *>(Qf_b[r] + (size_t) (g * 8) * (size_t) nb02);
        const int ch = 16 * (CT0 + c) + 2 * (lane & 3);
        const float2 f0 = *reinterpret_cast<const float2 *>(Qf + ch);
        const float2 f1 = *reinterpret_cast<const float2 *>(Qf + ch + 8);
        return make_uint2(
            h2_as_u32(__floats2half2_rn(f0.x * scale_l2, f0.y * scale_l2)),
            h2_as_u32(__floats2half2_rn(f1.x * scale_l2, f1.y * scale_l2)));
    };

    T_CH  acc_h[NR][NG][NTC_E];
    float kq_max[NR][NG][2];
    float kq_sum[NR][NG][2];
    float pz[NR][NG][2];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            kq_max[r][g][0] = -FLT_MAX / 2; kq_max[r][g][1] = -FLT_MAX / 2;
            kq_sum[r][g][0] = 0.0f;         kq_sum[r][g][1] = 0.0f;
            pz[r][g][0]     = 0.0f;         pz[r][g][1]     = 0.0f;
        }
    }

    auto setup_body_r = [&](const int r, const char * rm) {
        const uint2 * ks2 = reinterpret_cast<const uint2 *>(rm            + 2 * (lane & 3) * (D / 4));
        const uint2 * kz2 = reinterpret_cast<const uint2 *>(rm + RMETA_KZ + 2 * (lane & 3) * (D / 4));
        const half2 mag = fattn_sj_kvarn_u32_as_half2(0x64806480U);
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            half2 am = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                const uint2 q  = load_q_half2(r, g, c);
                const uint2 ks = ks2[CT0 + c];
                const half2 p0 = __hmul2(fattn_sj_kvarn_u32_as_half2(q.x), fattn_sj_kvarn_u32_as_half2(ks.x));
                const half2 p1 = __hmul2(fattn_sj_kvarn_u32_as_half2(q.y), fattn_sj_kvarn_u32_as_half2(ks.y));
                am = __hmax2(am, __hmax2(__habs2(p0), __habs2(p1)));
            }
            float amax = fmaxf(__low2float(am), __high2float(am));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, WARP_SIZE));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, WARP_SIZE));
            const float isq  = amax > 0.0f ? fminf(126.5f / amax, 65504.0f) : 0.0f;
            const float sq   = isq > 0.0f ? (1.0f / isq) : 0.0f;
            const half2 isq2 = __float2half2_rn(isq);
            const half2 nsq2 = __float2half2_rn(-sq);
            float cr = 0.0f;
            half2 eps2 = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int c = 0; c < NTC_E; c += 2) {
                uint32_t qpair[2];
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int cc = c + sub;
                    const uint2 q  = load_q_half2(r, g, cc);
                    const uint2 ks = ks2[CT0 + cc];
                    const uint2 kz = kz2[CT0 + cc];
                    const half2 q0h = fattn_sj_kvarn_u32_as_half2(q.x);
                    const half2 q1h = fattn_sj_kvarn_u32_as_half2(q.y);
                    const half2 p0  = __hmul2(q0h, fattn_sj_kvarn_u32_as_half2(ks.x));
                    const half2 p1  = __hmul2(q1h, fattn_sj_kvarn_u32_as_half2(ks.y));
                    const half2 h0  = __hfma2(p0, isq2, mag);
                    const half2 h1  = __hfma2(p1, isq2, mag);
                    qpair[sub] = __byte_perm(h2_as_u32(h0), h2_as_u32(h1), 0x6240) ^ 0x80808080U;
                    eps2 = __hadd2(eps2, __hfma2(__hsub2(h0, mag), nsq2, p0));
                    eps2 = __hadd2(eps2, __hfma2(__hsub2(h1, mag), nsq2, p1));
                    const float2 z0 = __half22float2(__hmul2(q0h, fattn_sj_kvarn_u32_as_half2(kz.x)));
                    const float2 z1 = __half22float2(__hmul2(q1h, fattn_sj_kvarn_u32_as_half2(kz.y)));
                    cr += (z0.x + z0.y) + (z1.x + z1.y);
                }
                sQi_w[r][(g * (NTC_E / 2) + (c >> 1)) * WARP_SIZE + lane] = make_uint2(qpair[0], qpair[1]);
            }
            cr += 7.5f * (__low2float(eps2) + __high2float(eps2));
            cr += __shfl_xor_sync(0xFFFFFFFFu, cr, 1, WARP_SIZE);
            cr += __shfl_xor_sync(0xFFFFFFFFu, cr, 2, WARP_SIZE);
            const float cr0  = __shfl_sync(0xFFFFFFFFu, cr, 8 * (lane & 3),     WARP_SIZE);
            const float cr1  = __shfl_sync(0xFFFFFFFFu, cr, 8 * (lane & 3) + 4, WARP_SIZE);
            const float sqc0 = __shfl_sync(0xFFFFFFFFu, sq, 8 * (lane & 3),     WARP_SIZE);
            const float sqc1 = __shfl_sync(0xFFFFFFFFu, sq, 8 * (lane & 3) + 4, WARP_SIZE);
            if (lane < 4) {
                const float sl0 = 0.5f * sqc0, sl1 = 0.5f * sqc1;
                const float sh0 = 0.0625f * sl0, sh1 = 0.0625f * sl1;
                sQmeta_w[r][lane * 4 + g * 2 + 0] = make_float4(sl0, sl1, fmaf(-sl0, KBIAS_F, cr0), fmaf(-sl1, KBIAS_F, cr1));
                sQmeta_w[r][lane * 4 + g * 2 + 1] = make_float4(sh0, sh1, fmaf(-sh0, KBIAS_F, cr0), fmaf(-sh1, KBIAS_F, cr1));
            }
            __syncwarp();
        }
    };

    auto record_change_r = [&](const int r, const char * rec_old, const char * rec_new, const bool has_new) {
        const uint32_t * vo = reinterpret_cast<const uint32_t *>(rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
        const uint32_t * vn = has_new ? reinterpret_cast<const uint32_t *>(rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
        float z0[NG], z1[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float z0s = pz[r][g][0], z1s = pz[r][g][1];
#pragma unroll
            for (int off = 4; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFFu, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFFu, z1s, off, WARP_SIZE);
            }
            z0[g] = z0s; z1[g] = z1s;
            pz[r][g][0] = 0.0f; pz[r][g][1] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[CT0 + c]));
            float rlo, rhi;
            if (has_new) {
                const float2 n = __half22float2(fattn_sj_kvarn_u32_as_half2(vn[CT0 + c]));
                rlo = __fdividef(o.x, n.x);
                rhi = __fdividef(o.y, n.y);
            } else {
                rlo = o.x;
                rhi = o.y;
            }
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const float2 f0 = __half22float2(acc_h[r][g][c].x[0]);
                const float2 f1 = __half22float2(acc_h[r][g][c].x[1]);
                acc_h[r][g][c].x[0] = __floats2half2_rn((f0.x + z0[g]) * rlo, (f0.y + z1[g]) * rlo);
                acc_h[r][g][c].x[1] = __floats2half2_rn((f1.x + z0[g]) * rhi, (f1.y + z1[g]) * rhi);
            }
        }
    };

    auto softmax_exact_r = [&](const int r, const int g, T_C & kq) -> T_B {
        float mx0 = fmaxf(kq.x[0], kq.x[2]);
        float mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off, WARP_SIZE));
        }
        const float nm0 = fmaxf(kq_max[r][g][0], mx0);
        const float nm1 = fmaxf(kq_max[r][g][1], mx1);
        const bool changed = nm0 != kq_max[r][g][0] || nm1 != kq_max[r][g][1];
        if (__any_sync(0xFFFFFFFFu, changed)) {
            const float sc0 = exp2f(kq_max[r][g][0] - nm0);
            const float sc1 = exp2f(kq_max[r][g][1] - nm1);
            kq_max[r][g][0] = nm0; kq_max[r][g][1] = nm1;
            kq_sum[r][g][0] *= sc0; kq_sum[r][g][1] *= sc1;
            pz[r][g][0]     *= sc0; pz[r][g][1]     *= sc1;
            const half2 sc_h = __floats2half2_rn(sc0, sc1);
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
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

    auto issue_exact_half = [&](const char * rows, const size_t nb, const int type, const int buf) {
        char *         dst_ring   = ring   + (size_t) buf * EXACT_BYTES_H;
        const uint32_t dst_ring_s = ring_s + (uint32_t) (buf * EXACT_BYTES_H);
        constexpr int XCH = EXACT_ROW_BYTES_H / 16;
        if (type == GGML_TYPE_TQ6_0) {
            const float tq6_mag = TQ6_CENTROIDS[32 + lane];
            for (int q = tid_s; q < 16 * XCH; q += NTHR_S) {
                const int r  = q / XCH;
                const int jl = q % XCH;
                const int j  = half_side * XCH + jl;
                const int c8 = j & 15;
                const block_tq6_0 * b = ((const block_tq6_0 *) (rows + (size_t) r * nb)) + (j >> 4);
                const float    norm = __half2float(b->norm);
                const uint32_t qs0  = (uint32_t) (*(const uint16_t *) (b->qs + 4 * c8));
                const uint32_t qs1  = (uint32_t) (*(const uint16_t *) (b->qs + 4 * c8 + 2));
                const uint32_t qh2  = (uint32_t) (*(const uint16_t *) (b->qh + 2 * c8));
                union { uint4 u4; half2 v[4]; } pkt;
                auto dec2 = [&](const uint32_t qs_b, const uint32_t qh_4) -> half2 {
                    const int q0 = (int) ((qs_b & 0xFu) | ((qh_4 & 3u) << 4));
                    const int q1 = (int) (((qs_b >> 4) & 0xFu) | (((qh_4 >> 2) & 3u) << 4));
                    return __floats2half2_rn(
                        fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q0) * norm,
                        fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q1) * norm);
                };
                pkt.v[0] = dec2(qs0,      qh2);
                pkt.v[1] = dec2(qs0 >> 8, qh2 >> 4);
                pkt.v[2] = dec2(qs1,      qh2 >> 8);
                pkt.v[3] = dec2(qs1 >> 8, qh2 >> 12);
                *(uint4 *) (dst_ring + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7))) = pkt.u4;
            }
        } else if (type == GGML_TYPE_F16) {
            for (int q = tid_s; q < 16 * XCH; q += NTHR_S) {
                const int r  = q / XCH;
                const int jl = q % XCH;
                const int j  = half_side * XCH + jl;
                cp_async_cg_16<0>(dst_ring_s + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7)), rows + (size_t) r * nb + 16 * j);
            }
            cp_async_commit();
            cp_async_wait_all();
        } else {
            for (int q = tid_s; q < 16 * XCH; q += NTHR_S) {
                const int r  = q / XCH;
                const int jl = q % XCH;
                const int j  = half_side * XCH + jl;
                half2 * out = (half2 *) (dst_ring + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r * nb, 4 * j + i, type, 0.0f);
                }
            }
        }
    };

    auto exact_word = [&](const int r, const int cp_local, const int buf) -> uint32_t {
        return *(const uint32_t *) (ring + (size_t) buf * EXACT_BYTES_H + r * EXACT_ROW_BYTES_H +
                                    16 * ((cp_local >> 2) ^ (r & 7)) + 4 * (cp_local & 3));
    };

    int cur_id = INT_MIN;
    const char * cur_rm = nullptr;

    for (int s = s_lo; s < s_hi; ++s) {
        if (s + 1 < s_hi) {
            issue_half(gi, sli, stage_i, sli == 0);
            if (++sli == G16) { sli = 0; ++gi; }
            stage_i = stage_i + 1 == 3 ? 0 : stage_i + 1;
        } else {
            cp_async_commit();
        }
        cp_async_wait_group<1>();
        split_sync(NTHR_S);

        const char * rm = rmeta + (gc & 1) * RMETA_BYTES;
        if (gc != cur_id) {
            if (cur_id != INT_MIN) {
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    if (r == 0 || has_r[r]) record_change_r(r, cur_rm, rm, true);
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                if (r == 0 || has_r[r]) setup_body_r(r, rm);
            }
            cur_id = gc;
            cur_rm = rm;
        }

        const char * st = ring + stage_c * STAGE_BYTES_H;
        const uint32_t * kwp = reinterpret_cast<const uint32_t *>(st) + lane;
        const uint32_t * v_base = reinterpret_cast<const uint32_t *>(st + HALF_STRIP_BYTES);
        const int p0c = kv.S + gc * kv.G + slc * 16;

        // Cooperatively decode 4-bit V strip ONCE across all 512 threads into sV_dec (shared by all 32 query rows!)
        {
            const uint32_t magic = 0x64006400U;
            if (tid_s < 256) {
                half2 qv[4];
                decode_pairs(v_base[tid_s], magic, qv);
                sV_dec[tid_s] = *reinterpret_cast<const uint4 *>(qv);
            }
        }

        const half * ktok = reinterpret_cast<const half *>(st + META_KTOK);
        const half * vsh  = reinterpret_cast<const half *>(st + META_VS);
        const half * vzh  = reinterpret_cast<const half *>(st + META_VZ);
        const float tok0  = __half2float(ktok[lane >> 2]);
        const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
        const half2 vs_b0 = *reinterpret_cast<const half2 *>(vsh + 2 * (lane & 3));
        const half2 vs_b1 = *reinterpret_cast<const half2 *>(vsh + 2 * (lane & 3) + 8);
        const int qm_base = (lane & 3) * 4;

        // Sequential row 0 then row 1: keeps k0..k3 and P live for only 1 row at a time (-24 regs -> 0 B spills!).
        auto body_k_and_softmax = [&](const int r, T_B (&P_out)[NG]) {
            int32_t k0[NG] = {KBIAS_I, KBIAS_I}, k1[NG] = {KBIAS_I, KBIAS_I};
            int32_t k2[NG] = {KBIAS_I, KBIAS_I}, k3[NG] = {KBIAS_I, KBIAS_I};
#pragma unroll
            for (int c = 0; c < NTC_E; c += 2) {
                const uint32_t x0 = kwp[c * WARP_SIZE];
                const uint32_t x1 = kwp[(c + 1) * WARP_SIZE];
                const uint32_t a0 = x0 & 0x0F0F0F0FU;
                const uint32_t a1 = x0 & 0xF0F0F0F0U;
                const uint32_t a2 = x1 & 0x0F0F0F0FU;
                const uint32_t a3 = x1 & 0xF0F0F0F0U;
                const uint2 qp0 = sQi_w[r][(0 * (NTC_E / 2) + (c >> 1)) * WARP_SIZE + lane];
                const uint2 qp1 = sQi_w[r][(1 * (NTC_E / 2) + (c >> 1)) * WARP_SIZE + lane];
                imma_u8s8(k0[0], k1[0], k2[0], k3[0], a0, a1, a2, a3, qp0.x, qp0.y);
                imma_u8s8(k0[1], k1[1], k2[1], k3[1], a0, a1, a2, a3, qp1.x, qp1.y);
            }
            const float mk0 = BODY_NOMASK ? 0.0f : __half2float(__ldg(&mrow_h[r][p0c + (lane >> 2)]));
            const float mk1 = BODY_NOMASK ? 0.0f : __half2float(__ldg(&mrow_h[r][p0c + (lane >> 2) + 8]));
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                T_C kq;
                const float4 mlo = sQmeta_w[r][qm_base + g * 2 + 0];
                const float4 mhi = sQmeta_w[r][qm_base + g * 2 + 1];
                kq.x[0] = fmaf(tok0, fmaf(mlo.x, __int_as_float(k0[g]), mlo.z), mk0);
                kq.x[1] = fmaf(tok0, fmaf(mlo.y, __int_as_float(k1[g]), mlo.w), mk0);
                kq.x[2] = fmaf(tok1, fmaf(mhi.x, __int_as_float(k2[g]), mhi.z), mk1);
                kq.x[3] = fmaf(tok1, fmaf(mhi.y, __int_as_float(k3[g]), mhi.w), mk1);
                P_out[g] = softmax_exact_r(r, g, kq);
                P_out[g].x[0] = __hmul2(P_out[g].x[0], vs_b0);
                P_out[g].x[1] = __hmul2(P_out[g].x[1], vs_b1);
                pz[r][g][0] += kq.x[0] * vz_c.x + kq.x[2] * vz_c.y;
                pz[r][g][1] += kq.x[1] * vz_c.x + kq.x[3] * vz_c.y;
            }
        };

        {
            T_B P0[NG];
            body_k_and_softmax(0, P0);
            split_sync(NTHR_S);
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
                *reinterpret_cast<uint4 *>(a.x) = sV_dec[c * WARP_SIZE + lane];
                mma(acc_h[0][0][c], a, P0[0]);
                mma(acc_h[0][1][c], a, P0[1]);
            }
        }
#pragma unroll
        for (int r = 1; r < NR; ++r) {
            if (has_r[r]) {
                T_B Pr[NG];
                body_k_and_softmax(r, Pr);
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    T_A a;
                    *reinterpret_cast<uint4 *>(a.x) = sV_dec[c * WARP_SIZE + lane];
                    mma(acc_h[r][0][c], a, Pr[0]);
                    mma(acc_h[r][1][c], a, Pr[1]);
                }
            }
        }

        if (G16 < 3) {
            split_sync(NTHR_S);
        }
        if (++slc == G16) { slc = 0; ++gc; }
        stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
    }

    if (cur_id != INT_MIN) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r == 0 || has_r[r]) record_change_r(r, cur_rm, nullptr, false);
        }
    }
    cp_async_wait_all();
    split_sync(NTHR_S);

    const int n_ex_sink = kv.S / 16;
    const int far_end   = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_end    = far_end > 0 ? min(n_kv_pad, max(kv.B, 16 * ((far_end + 15) / 16))) : n_kv_pad;
    const int n_ex      = n_ex_sink + (ex_end - kv.B) / 16;
    const char * Kh     = K + (size_t) z_KV * nb12;
    const char * Vh     = V + (size_t) z_KV * nb22;
    const fattn_sj_kvarn_ctx kv_ex = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);

#pragma unroll 1
    for (int e = split; e < n_ex; e += nsplit) {
        const int p0   = e < n_ex_sink ? 16 * e : kv_ex.B + 16 * (e - n_ex_sink);
        const int row0 = p0 < kv_ex.S ? p0 : kv_ex.S + (p0 - kv_ex.S) % kv_ex.cap;
        const bool f16_sink = p0 < kv_ex.S && kv_ex.sink_type == GGML_TYPE_F16;
        const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv_ex, nb11, row0, false) : Kh + (size_t) row0 * nb11;
        const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv_ex, nb21, row0, true)  : Vh + (size_t) row0 * nb21;

        issue_exact_half(Kr, f16_sink ? kv_ex.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv_ex.type_k, 0);
        issue_exact_half(Vr, f16_sink ? kv_ex.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv_ex.type_v, 1);
        split_sync(NTHR_S);

        // Sequential per row so only 1 row of kq/P is live at a time (0 B spills even for NR=4).
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r > 0 && !has_r[r]) continue;
            T_C kq[NG];
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = (lane >> 2) + 8 * (l & 1);
                    const int cp  = 8 * c + 4 * (l >> 1) + (lane & 3);
                    a.x[l] = fattn_sj_kvarn_u32_as_half2(exact_word(row, cp, 0));
                }
                const uint2 q0u = load_q_half2(r, 0, c);
                const uint2 q1u = load_q_half2(r, 1, c);
                T_B b0, b1;
                b0.x[0] = fattn_sj_kvarn_u32_as_half2(q0u.x); b0.x[1] = fattn_sj_kvarn_u32_as_half2(q0u.y);
                b1.x[0] = fattn_sj_kvarn_u32_as_half2(q1u.x); b1.x[1] = fattn_sj_kvarn_u32_as_half2(q1u.y);
                mma(kq[0], a, b0);
                mma(kq[1], a, b1);
            }
            const float mk0 = __half2float(mrow_h[r][p0 + (lane >> 2)]);
            const float mk1 = __half2float(mrow_h[r][p0 + (lane >> 2) + 8]);
            T_B P[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                kq[g].x[0] += mk0; kq[g].x[1] += mk0; kq[g].x[2] += mk1; kq[g].x[3] += mk1;
                P[g] = softmax_exact_r(r, g, kq[g]);
            }
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = 8 * (l >> 1) + (lane >> 2);
                    const int cp  = 8 * c + 4 * (l & 1) + (lane & 3);
                    a.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp, 1)));
                }
                mma(acc_h[r][0][c], a, P[0]);
                mma(acc_h[r][1][c], a, P[1]);
            }
        }
        split_sync(NTHR_S);
    }

    const bool single = (gridDim.y == 1);
    auto write_row = [&](const int r, const int qr) {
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
            if (single) {
                const float inv0 = 1.0f / kq_sum[r][g][0];
                const float inv1 = 1.0f / kq_sum[r][g][1];
                float * out0 = dst + ((size_t) (qr * ne02 + headA)) * D;
                float * out1 = dst + ((size_t) (qr * ne02 + headB)) * D;
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    const float2 f0 = __half22float2(acc_h[r][g][c].x[0]);
                    const float2 f1 = __half22float2(acc_h[r][g][c].x[1]);
                    const int d0 = 16 * (CT0 + c) + (lane >> 2);
                    const int d1 = d0 + 8;
                    out0[d0] = f0.x * inv0;
                    out0[d1] = f1.x * inv0;
                    out1[d0] = f0.y * inv1;
                    out1[d1] = f1.y * inv1;
                }
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    const int d0 = 16 * ((NTC_E - CT0) + c) + (lane >> 2);
                    const int d1 = d0 + 8;
                    out0[d0] = 0.0f; out0[d1] = 0.0f;
                    out1[d0] = 0.0f; out1[d1] = 0.0f;
                }
            } else {
                // Packed half-D (128 floats) partial buffer; flash_attn_combine_results_half128 places it in CT0 and zeroes the opposite half.
                float * out0 = dst + ((size_t) (qr * ne02 + headA) * gridDim.y + blockIdx.y) * DH;
                float * out1 = dst + ((size_t) (qr * ne02 + headB) * gridDim.y + blockIdx.y) * DH;
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    const float2 f0 = __half22float2(acc_h[r][g][c].x[0]);
                    const float2 f1 = __half22float2(acc_h[r][g][c].x[1]);
                    const int d0 = 16 * c + (lane >> 2);
                    const int d1 = d0 + 8;
                    out0[d0] = f0.x;
                    out0[d1] = f1.x;
                    out1[d0] = f0.y;
                    out1[d1] = f1.y;
                }
            }
            if (!single && lane < 4) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2 * lane + e;
                    dst_meta[(size_t) (qr * ne02 + head0 + g * 8 + col) * gridDim.y + blockIdx.y] =
                        make_float2(kq_max[r][g][e] * LN2_F, kq_sum[r][g][e]);
                }
            }
        }
    };

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (has_r[r]) {
            write_row(r, warp + r * NT);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
                     ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif
}

template <int NT, int NR, bool BODY_NOMASK>
static void launch_one_nr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = flash_attn_ext_sj_kvarn_gqa16h_f16v_nr<NT, NR, 3, BODY_NOMASK>;
    const int id = ggml_cuda_get_device();
    static bool init[GGML_CUDA_MAX_DEVICES] = {false};
    if (!init[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        init[id] = true;
    }
    const size_t smem_b = shared_bytes_h(NR * NT, 3);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WARP_SIZE * NT, smem_b));
        GGML_LOG_INFO("SJKVARN GQA16H-F16V-NR ENGAGED: NT=%d NR=%d rows<=%d nomask=%d smem=%zu B -> %d CTA/SM (regs %d, local %zu B)\n",
            NT, NR, NR * NT, (int) BODY_NOMASK, smem_b, ctas, attr.numRegs, attr.localSizeBytes);
    }
    char kname[64];
    snprintf(kname, sizeof(kname), "sj_kvarn_gqa16h_f16v_nr_n%d_nm%d", NR * NT, (int) BODY_NOMASK);
    launch_fattn<D, NR * NT, 16>(
        ctx, dst, kernel, NT, smem_b, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks_override=*/0,
        /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/1,
        /*skip_dead_tiles=*/false, /*sj_fill_route=*/SJ_FILL_ROUTE_FAST, /*sj_kernel_name=*/kname,
        /*tilerot_kernel=*/nullptr, /*half128_parts=*/true);
}

template <int NT, bool BODY_NOMASK>
static void launch_one(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = flash_attn_ext_sj_kvarn_gqa16h_f16v<NT, 3, BODY_NOMASK>;
    const int id = ggml_cuda_get_device();
    static bool init[GGML_CUDA_MAX_DEVICES] = {false};
    if (!init[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        init[id] = true;
    }
    const size_t smem_b = shared_bytes_h(NT, 3);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WARP_SIZE * NT, smem_b));
        GGML_LOG_INFO("SJKVARN GQA16H-F16V ENGAGED: NT=%d nomask=%d smem=%zu B -> %d CTA/SM (regs %d, local %zu B)\n",
            NT, (int) BODY_NOMASK, smem_b, ctas, attr.numRegs, attr.localSizeBytes);
    }
    char kname[64];
    snprintf(kname, sizeof(kname), "sj_kvarn_gqa16h_f16v_n%d_nm%d", NT, (int) BODY_NOMASK);
    launch_fattn<D, 16, 16>(
        ctx, dst, kernel, NT, smem_b, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks_override=*/0,
        /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/1,
        /*skip_dead_tiles=*/false, /*sj_fill_route=*/SJ_FILL_ROUTE_FAST, /*sj_kernel_name=*/kname,
        /*tilerot_kernel=*/nullptr, /*half128_parts=*/true);
}

} // namespace fattn_sj_kvarn_gqa16h_f16v

bool ggml_cuda_fattn_sj_kvarn_gqa16h_f16v_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half) {
    static const int mode = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_F16V");
        if (!e || !*e) return ggml_defaults_legacy() ? 0 : 1; // default ON (=0 kill switch)
        return atoi(e);
    }();
    if (mode == 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !cp_async_available(cc)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !mask || Q->ne[0] != 256 || Q->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (dst->src[4] != nullptr || dst->src[7] != nullptr || dst->src[9] != nullptr) {
        return false;
    }
    if (ggml_cuda_fattn_sj_live_records != nullptr || ggml_cuda_qsa_strip_body(dst->src[5])) {
        return false;
    }
    const int body_type = ggml_get_op_params_i32(dst, 7);
    if (body_type == GGML_TYPE_I16 || body_type == GGML_TYPE_TURBO4_0) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) {
        return false;
    }
    const int gqa = (int) (Q->ne[2] / K->ne[2]);
    if (ggml_cuda_fattn_sj_kvarn_rot(dst)) {
        return false;
    }
    if (!(half < 0 && gqa == 32 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst))) {
        return false;
    }
    const int n_q = (int) Q->ne[1];
    static const bool f16v_32_on = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_F16V_32");
        if (!e || !*e) return false; // opt-in for v0.9.4.1 (=1)
        return atoi(e) != 0;
    }();
    const int max_nq = f16v_32_on ? 32 : 16;
    if (n_q < 7 || n_q > max_nq) {
        return false;
    }
    if (n_q > 8 && (dst->ne[3] != 1 || dst->ne[2] != n_q || mask->ne[1] < n_q ||
            ggml_get_op_params_i32(dst, 6) % FATTN_KQ_STRIDE != 0 || Q->nb[1] % 16 != 0)) {
        return false;
    }
    if (n_q > 16) {
        if (n_q <= 24) {
            if (fattn_sj_kvarn_gqa16h_f16v::shared_bytes_h(24, 3) > ggml_cuda_info().devices[ctx.device].smpbo) {
                return false;
            }
            fattn_sj_kvarn_gqa16h_f16v::launch_one_nr<8, 3, false>(ctx, dst);
            return true;
        }
        if (fattn_sj_kvarn_gqa16h_f16v::shared_bytes_h(32, 3) > ggml_cuda_info().devices[ctx.device].smpbo) {
            return false;
        }
        fattn_sj_kvarn_gqa16h_f16v::launch_one_nr<8, 4, false>(ctx, dst);
        return true;
    }
    const int nt = (n_q <= 7) ? 7 : (n_q <= 8) ? 8 : (n_q <= 12) ? 12 : 16;
    if (fattn_sj_kvarn_gqa16h_f16v::shared_bytes_h(nt, 3) > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    switch (nt) {
        case 7:  fattn_sj_kvarn_gqa16h_f16v::launch_one<7,  false>(ctx, dst); return true;
        case 8:  fattn_sj_kvarn_gqa16h_f16v::launch_one<8,  false>(ctx, dst); return true;
        case 12: fattn_sj_kvarn_gqa16h_f16v::launch_one<12, false>(ctx, dst); return true;
        case 16: fattn_sj_kvarn_gqa16h_f16v::launch_one<16, false>(ctx, dst); return true;
        default: return false;
    }
}
