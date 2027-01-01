// FATTN-SJKVARN-GQA16H-IMMA: Ampere INT8 IMMA single-pass GQA-16-per-half (and packed basis128 GQA-32)
// streaming reader for SJ-KVaRN 4/4 head-pair KV caches (sm_80+).
//
// Each paired KV head holds two independent 128-channel heads (channels 0..127 and 128..255).
// Each warp processes 1 query row x 2 groups of 8 query heads (16 Q heads total) against ONE
// loaded 128-channel K/V half-strip using Ampere 284 TOPS integer tensor cores directly on the
// 4-bit K/V nibbles (zero bit-shift / lop3 FP16 unpack):
//   - Q*k_scale quantized to int8 once per 128-token record with unbiased eps2 residual correction
//   - K·Q: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (exact on 4-bit K codes, 16 regs for qi)
//   - P·V: mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 (mode 1) or exact FP32 HMMA (mode 2)
//   - Scaled half2 Q cached in SMEM once at kernel entry (zero global Q loads in body/exact loops)
//   - <= 128 regs -> 2 CTAs/SM at NT=8 (16 warps/SM) and 3 CTAs/SM at NT=4.
//
// Env: GGML_SJKVARN_GQA16H_IMMA=0|1|2 (kill switch =0), GGML_SJKVARN_GQA16H_IMMA_MIN_NQ (default 3).

#include "fattn-sjkvarn-gqa16h-imma.cuh"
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

namespace fattn_sj_kvarn_gqa16h_imma {

using namespace ggml_cuda_mma;

constexpr int D                 = 256;
constexpr int DH                = 128;
constexpr int NTC               = D / 16;                  // 16 full channel tiles
constexpr int NTC_E             = DH / 16;                 // 8 channel tiles per half
constexpr int NCOLS2            = 8;                       // 8 Q heads per MMA B-tile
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
constexpr int COL_STRIDE_H      = DH + 4;
constexpr int SLOT_FLOATS_H     = NG * (NCOLS2 * COL_STRIDE_H + 2 * NCOLS2);
constexpr size_t SLOT_BYTES_H   = SLOT_FLOATS_H * sizeof(float);
constexpr size_t QI_WARP_BYTES_H = NG * (NTC_E / 2) * WARP_SIZE * sizeof(uint2); // 2048 B/warp (packed int8 qi pairs)

constexpr int32_t KBIAS_I = 0x4BC00000;   // 1.5 * 2^24 (ULP = 2.0f -> exact for |sum| < 2^22)
constexpr float   KBIAS_F = 25165824.0f;
constexpr int32_t VBIAS_I = 0x4B000000;   // 1.0 * 2^23 (ULP = 1.0f -> exact for sum < 2^23)
constexpr float   VBIAS_F = 8388608.0f;

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;

static __host__ __device__ __forceinline__ constexpr size_t split_bytes_h(const int nstage) {
    const size_t body = (size_t) nstage * STAGE_BYTES_H + 2 * RMETA_BYTES;
    return body > (size_t) (2 * EXACT_BYTES_H) ? body : (size_t) (2 * EXACT_BYTES_H);
}

static __host__ __device__ __forceinline__ size_t shared_bytes_h(const int NT, const int KW, const int nstage) {
    const size_t ring = (size_t) KW * split_bytes_h(nstage);
    const size_t comb = KW > 1 ? (size_t) NT * (KW / 2) * SLOT_BYTES_H : 0;
    const size_t base = ring > comb ? ring : comb;
    return base + (size_t) NT * KW * QI_WARP_BYTES_H;
}

static __device__ __forceinline__ uint32_t h2_as_u32(const half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ void split_sync(const int id, const int nthreads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}

static __device__ __forceinline__ float * slot_acc(float * base, const int slot, const int g) {
    return base + slot * SLOT_FLOATS_H + g * (NCOLS2 * COL_STRIDE_H + 2 * NCOLS2);
}

static __device__ __forceinline__ float * slot_meta(float * base, const int slot, const int g) {
    return slot_acc(base, slot, g) + NCOLS2 * COL_STRIDE_H;
}

static __device__ __forceinline__ uint32_t lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
}

static __device__ __forceinline__ void raw_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ r) {
    const uint32_t y = x >> 8;
    r[0] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x000F000FU, magic));
    r[1] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x00F000F0U, magic));
    r[2] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x000F000FU, magic));
    r[3] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x00F000F0U, magic));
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

static __device__ __forceinline__ void imma_u8u8_16(int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
        const uint32_t a0, const uint32_t a1, const uint32_t b0, const int32_t bias) {
#ifdef AMPERE_MMA_AVAILABLE
    asm("mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(bias));
#else
    GGML_UNUSED_VARS(c0, c1, c2, c3, a0, a1, b0, bias);
    NO_DEVICE_CODE;
#endif
}

template <int NT, int KW, int NSTAGE, bool IMMA_V, int HALF_PARAM>
__launch_bounds__(WARP_SIZE * NT * KW, (NT * KW <= 4) ? 3 : ((NT * KW <= 8) ? 2 : 1))
static __global__ void flash_attn_ext_sj_kvarn_gqa16h_imma(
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
    const int nt     = (KW == 1) ? warp : (warp % NT);
    const int kw     = (KW == 1) ? 0    : (warp / NT);
    const int tid_s  = nt * WARP_SIZE + lane;
    constexpr int NTHR_S = NT * WARP_SIZE;

    const int half_side = (HALF_PARAM < 0) ? (int) (blockIdx.z & 1u) : HALF_PARAM;
    const int z_KV      = (HALF_PARAM < 0) ? (blockIdx.z >> 1) : blockIdx.z;
    const int head0     = (HALF_PARAM < 0) ? (z_KV * 32 + half_side * 16) : (z_KV * 16);
    const int CT0       = half_side * NTC_E;
    const int hcol      = lane >> 2;

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
    const int n_kv_pad = ne11;
    const int G16      = kv.G / 16;

    const int nsplit = gridDim.y * KW;
    const int split  = blockIdx.y * KW + kw;
    const int sb0    = kv.S / 16;
    const int sb1    = kv.B / 16;
    const int nbody  = sb1 - sb0;
    const int s_lo   = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
    const int s_hi   = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);
    const int n_ex_sink = kv.S / 16;
    const int far_end   = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_end    = far_end > 0 ? min(n_kv_pad, max(kv.B, 16 * ((far_end + 15) / 16))) : n_kv_pad;
    const int n_ex      = n_ex_sink + (ex_end - kv.B) / 16;

    const int n_q_real = (int) ne01.z;
    const int q_row    = (nt < n_q_real) ? nt : (n_q_real - 1);
    const float * Qf0 = (const float *) (Q + (size_t) q_row * nb01 + (size_t) (head0 + hcol) * nb02);
    const float * Qf1 = (const float *) (Q + (size_t) q_row * nb01 + (size_t) (head0 + 8 + hcol) * nb02);
    const half  * mrow_h = (const half *) (mask + (size_t) q_row * nb31);
    const char  * Kh = K + (size_t) z_KV * nb12;
    const char  * Vh = V + (size_t) z_KV * nb22;

    constexpr size_t SPLIT_B = split_bytes_h(NSTAGE);
    char * ring  = smem + (size_t) kw * SPLIT_B;
    char * rmeta = ring + NSTAGE * STAGE_BYTES_H;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE * STAGE_BYTES_H;

    const size_t comb_b    = KW > 1 ? (size_t) NT * (KW / 2) * SLOT_BYTES_H : 0;
    const size_t sq_base_b = ((size_t) KW * SPLIT_B > comb_b) ? ((size_t) KW * SPLIT_B) : comb_b;
    uint2 * const sQi_w = reinterpret_cast<uint2 *>(smem + sq_base_b + (size_t) warp * QI_WARP_BYTES_H);

    auto load_q_half2 = [&](const int g, const int c) -> uint2 {
        const float * Qf = (g == 0) ? Qf0 : Qf1;
        const int ch = 16 * (CT0 + c) + 2 * (lane & 3);
        const float2 f0 = *reinterpret_cast<const float2 *>(Qf + ch);
        const float2 f1 = *reinterpret_cast<const float2 *>(Qf + ch + 8);
        return make_uint2(
            h2_as_u32(__floats2half2_rn(f0.x * scale, f0.y * scale)),
            h2_as_u32(__floats2half2_rn(f1.x * scale, f1.y * scale)));
    };

    auto sync_split = [&]() {
        if constexpr (NT == 1) {
            __syncwarp();
        } else {
            split_sync(1 + kw, NTHR_S);
        }
    };

    T_C      acc[NG][NTC_E];
    float    c_r[NG][2]    = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float    sq_lo[NG][2]  = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float    kq_max[NG][2] = {{-FLT_MAX / 2, -FLT_MAX / 2}, {-FLT_MAX / 2, -FLT_MAX / 2}};
    float    kq_sum[NG][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float    ps[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float    pz[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    GGML_UNUSED(ps);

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
            c_r[g][0] = __shfl_sync(0xFFFFFFFFu, cr, 8 * (lane & 3),     WARP_SIZE);
            c_r[g][1] = __shfl_sync(0xFFFFFFFFu, cr, 8 * (lane & 3) + 4, WARP_SIZE);
            const float sqc0 = __shfl_sync(0xFFFFFFFFu, sq, 8 * (lane & 3),     WARP_SIZE);
            const float sqc1 = __shfl_sync(0xFFFFFFFFu, sq, 8 * (lane & 3) + 4, WARP_SIZE);
            sq_lo[g][0] = 0.5f * sqc0;
            sq_lo[g][1] = 0.5f * sqc1;
        }
    };

    auto record_change = [&](const char * rec_old, const char * rec_new, const bool has_new) {
        const uint32_t * vo = reinterpret_cast<const uint32_t *>(rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
        const uint32_t * vn = has_new ? reinterpret_cast<const uint32_t *>(rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
        float lo0[NG], lo1[NG], hi0[NG], hi1[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float z0s = pz[g][0], z1s = pz[g][1];
#pragma unroll
            for (int off = 4; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFFu, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFFu, z1s, off, WARP_SIZE);
            }
            if constexpr (!IMMA_V) {
                float p0s = ps[g][0], p1s = ps[g][1];
#pragma unroll
                for (int off = 4; off < WARP_SIZE; off <<= 1) {
                    p0s += __shfl_xor_sync(0xFFFFFFFFu, p0s, off, WARP_SIZE);
                    p1s += __shfl_xor_sync(0xFFFFFFFFu, p1s, off, WARP_SIZE);
                }
                lo0[g] = z0s - 1024.0f * p0s;         lo1[g] = z1s - 1024.0f * p1s;
                hi0[g] = 16.0f * z0s - 1024.0f * p0s; hi1[g] = 16.0f * z1s - 1024.0f * p1s;
                ps[g][0] = 0.0f; ps[g][1] = 0.0f;
            } else {
                lo0[g] = z0s; lo1[g] = z1s;
                hi0[g] = z0s; hi1[g] = z1s;
            }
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
                rhi = IMMA_V ? o.y : 0.0625f * o.y;
            }
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                acc[g][c].x[0] = (acc[g][c].x[0] + lo0[g]) * rlo;
                acc[g][c].x[1] = (acc[g][c].x[1] + lo1[g]) * rlo;
                acc[g][c].x[2] = (acc[g][c].x[2] + hi0[g]) * rhi;
                acc[g][c].x[3] = (acc[g][c].x[3] + hi1[g]) * rhi;
            }
        }
    };

    auto softmax_max = [&](const int g, const T_C & kq, float & mx0, float & mx1, float & w0, float & w1) {
        mx0 = fmaxf(kq.x[0], kq.x[2]);
        mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off, WARP_SIZE));
        }
        mx0 = fmaxf(mx0, -FLT_MAX / 2);
        mx1 = fmaxf(mx1, -FLT_MAX / 2);
        const float nm0 = fmaxf(kq_max[g][0], mx0);
        const float nm1 = fmaxf(kq_max[g][1], mx1);
        const bool changed = nm0 != kq_max[g][0] || nm1 != kq_max[g][1];
        if (__any_sync(0xFFFFFFFFu, changed)) {
            const float sc0 = __expf(kq_max[g][0] - nm0);
            const float sc1 = __expf(kq_max[g][1] - nm1);
            kq_max[g][0] = nm0; kq_max[g][1] = nm1;
            kq_sum[g][0] *= sc0; kq_sum[g][1] *= sc1;
            if constexpr (!IMMA_V) {
                ps[g][0] *= sc0; ps[g][1] *= sc1;
            }
            pz[g][0] *= sc0; pz[g][1] *= sc1;
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                acc[g][c].x[0] *= sc0; acc[g][c].x[1] *= sc1;
                acc[g][c].x[2] *= sc0; acc[g][c].x[3] *= sc1;
            }
        }
        w0 = __expf(mx0 - nm0);
        w1 = __expf(mx1 - nm1);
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
            const float sc0 = __expf(kq_max[g][0] - nm0);
            const float sc1 = __expf(kq_max[g][1] - nm1);
            kq_max[g][0] = nm0; kq_max[g][1] = nm1;
            kq_sum[g][0] *= sc0; kq_sum[g][1] *= sc1;
            if constexpr (!IMMA_V) {
                ps[g][0] *= sc0; ps[g][1] *= sc1;
            }
            pz[g][0] *= sc0; pz[g][1] *= sc1;
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                acc[g][c].x[0] *= sc0; acc[g][c].x[1] *= sc1;
                acc[g][c].x[2] *= sc0; acc[g][c].x[3] *= sc1;
            }
        }
        kq.x[0] = __expf(kq.x[0] - nm0);
        kq.x[1] = __expf(kq.x[1] - nm1);
        kq.x[2] = __expf(kq.x[2] - nm0);
        kq.x[3] = __expf(kq.x[3] - nm1);
        kq_sum[g][0] += kq.x[0] + kq.x[2];
        kq_sum[g][1] += kq.x[1] + kq.x[3];
        return get_transposed(get_half2(kq));
    };

    auto issue_half = [&](const int g, const int sl, const int stage, const bool with_meta) {
        const char * rec = fattn_sj_kvarn_rec(kv, g);
        const char * ks  = rec + sl * STRIP_BYTES + CT0 * 128;
        const char * vs  = rec + sl * STRIP_BYTES + kv.v_payload + CT0 * 128;
        const uint32_t dst_s = ring_s + stage * STAGE_BYTES_H;

        if (with_meta) {
            const uint32_t dst_m = rmeta_s + (g & 1) * RMETA_BYTES;
            if constexpr (NTHR_S >= RMETA_BYTES / 16) {
                if (tid_s < RMETA_VCH / 16) {
                    cp_async_cg_16<0>(dst_m + 16 * tid_s, rec + kv.k_scale + 16 * tid_s);
                } else if (tid_s < RMETA_BYTES / 16) {
                    const int q = tid_s - RMETA_VCH / 16;
                    cp_async_cg_16<0>(dst_m + RMETA_VCH + 16 * q, rec + kv.v_ch + 16 * q);
                }
            } else {
                for (int q = tid_s; q < RMETA_VCH / 16; q += NTHR_S) {
                    cp_async_cg_16<0>(dst_m + 16 * q, rec + kv.k_scale + 16 * q);
                }
                for (int q = tid_s; q < (RMETA_BYTES - RMETA_VCH) / 16; q += NTHR_S) {
                    cp_async_cg_16<0>(dst_m + RMETA_VCH + 16 * q, rec + kv.v_ch + 16 * q);
                }
            }
        }

        if constexpr (NTHR_S >= 2 * HCH) {
            if (tid_s < HCH) {
                cp_async_cg_16<0>(dst_s + 16 * tid_s, ks + 16 * tid_s);
            } else if (tid_s < 2 * HCH) {
                const int q = tid_s - HCH;
                cp_async_cg_16<0>(dst_s + HALF_STRIP_BYTES + 16 * q, vs + 16 * q);
            }
        } else {
#pragma unroll
            for (int q = tid_s; q < 2 * HCH; q += NTHR_S) {
                const int which = q >= HCH;
                const int off   = q - which * HCH;
                cp_async_cg_16<0>(dst_s + which * HALF_STRIP_BYTES + 16 * off, (which ? vs : ks) + 16 * off);
            }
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

    int gi = 0, sli = 0;
    if (s_lo < s_hi) {
        const int off0 = 16 * s_lo - kv.S;
        gi  = off0 / kv.G;
        sli = (off0 - gi * kv.G) / 16;
    }
    int gc = gi, slc = sli;
    int stage_i = 0, stage_c = 0;

    constexpr bool single_bar = (NSTAGE == 3);
    if constexpr (single_bar) {
        if (s_lo < s_hi) {
            issue_half(gi, sli, 0, true);
            if (++sli == G16) { sli = 0; ++gi; }
            stage_i = 1;
        }
    } else {
#pragma unroll
        for (int i = 0; i < NSTAGE - 1; ++i) {
            if (s_lo + i < s_hi) {
                issue_half(gi, sli, stage_i, i == 0 || sli == 0);
                if (++sli == G16) { sli = 0; ++gi; }
                stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
            } else {
                cp_async_commit();
            }
        }
    }

    int cur_id = INT_MIN;
    const char * cur_rm = nullptr;

    for (int s = s_lo; s < s_hi; ++s) {
        if constexpr (single_bar) {
            if (s + 1 < s_hi) {
                issue_half(gi, sli, stage_i, sli == 0);
                if (++sli == G16) { sli = 0; ++gi; }
                stage_i = stage_i + 1 == 3 ? 0 : stage_i + 1;
            } else {
                cp_async_commit();
            }
            cp_async_wait_group<1>();
            sync_split();
        } else {
            if (s + NSTAGE - 1 < s_hi) {
                issue_half(gi, sli, stage_i, sli == 0);
                if (++sli == G16) { sli = 0; ++gi; }
                stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
            } else {
                cp_async_commit();
            }
            cp_async_wait_group<NSTAGE - 1>();
            sync_split();
        }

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
        const uint32_t * vwp = reinterpret_cast<const uint32_t *>(st + HALF_STRIP_BYTES) + lane;
        const int p0c = kv.S + gc * kv.G + slc * 16;

        // Prefetch mask before K IMMA to hide global latency.
        const half mk0_h = __ldg(&mrow_h[p0c + (lane >> 2)]);
        const half mk1_h = __ldg(&mrow_h[p0c + (lane >> 2) + 8]);

        // 1. K MMAs: 4 x 2 = 8 u8.s8 IMMAs (284 TOPS), loading packed qi pairs via lds.64 from sQi_w!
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
        const float mk0   = __half2float(mk0_h);
        const float mk1   = __half2float(mk1_h);

        T_C kq[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            kq[g].x[0] = tok0 * (sq_lo[g][0] * (__int_as_float(k0[g]) - KBIAS_F) + c_r[g][0]) + mk0;
            kq[g].x[1] = tok0 * (sq_lo[g][1] * (__int_as_float(k1[g]) - KBIAS_F) + c_r[g][1]) + mk0;
            kq[g].x[2] = tok1 * ((0.0625f * sq_lo[g][0]) * (__int_as_float(k2[g]) - KBIAS_F) + c_r[g][0]) + mk1;
            kq[g].x[3] = tok1 * ((0.0625f * sq_lo[g][1]) * (__int_as_float(k3[g]) - KBIAS_F) + c_r[g][1]) + mk1;
        }

        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));

        if constexpr (IMMA_V) {
            half2 vsm;
            {
                const uint4 va = *reinterpret_cast<const uint4 *>(vsh);
                const uint4 vb = *reinterpret_cast<const uint4 *>(vsh + 8);
                vsm = __hmax2(__hmax2(fattn_sj_kvarn_u32_as_half2(va.x), fattn_sj_kvarn_u32_as_half2(va.y)),
                              __hmax2(fattn_sj_kvarn_u32_as_half2(va.z), fattn_sj_kvarn_u32_as_half2(va.w)));
                vsm = __hmax2(vsm, __hmax2(__hmax2(fattn_sj_kvarn_u32_as_half2(vb.x), fattn_sj_kvarn_u32_as_half2(vb.y)),
                                           __hmax2(fattn_sj_kvarn_u32_as_half2(vb.z), fattn_sj_kvarn_u32_as_half2(vb.w))));
            }
            const float vsmax = fmaxf(0.0f, __half2float(__hmax(__low2half(vsm), __high2half(vsm))));
            const float rvs   = vsmax > 0.0f ? __fdividef(255.0f, vsmax) : 0.0f;
            const float vs0   = __half2float(vsh[lane >> 2]) * rvs;
            const float vs1   = __half2float(vsh[(lane >> 2) + 8]) * rvs;

            uint32_t pu[NG];
            float f0[NG], f1[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float mx0, mx1, w0, w1;
                softmax_max(g, kq[g], mx0, mx1, w0, w1);
                kq[g].x[0] = __expf(kq[g].x[0] - mx0);
                kq[g].x[1] = __expf(kq[g].x[1] - mx1);
                kq[g].x[2] = __expf(kq[g].x[2] - mx0);
                kq[g].x[3] = __expf(kq[g].x[3] - mx1);
                kq_sum[g][0] += w0 * (kq[g].x[0] + kq[g].x[2]);
                kq_sum[g][1] += w1 * (kq[g].x[1] + kq[g].x[3]);
                pz[g][0]     += w0 * (kq[g].x[0] * vz_c.x + kq[g].x[2] * vz_c.y);
                pz[g][1]     += w1 * (kq[g].x[1] * vz_c.x + kq[g].x[3] * vz_c.y);

                const uint32_t m0u = __float_as_uint(fmaf(kq[g].x[0], vs0, VBIAS_F));
                const uint32_t m1u = __float_as_uint(fmaf(kq[g].x[1], vs0, VBIAS_F));
                const uint32_t m2u = __float_as_uint(fmaf(kq[g].x[2], vs1, VBIAS_F));
                const uint32_t m3u = __float_as_uint(fmaf(kq[g].x[3], vs1, VBIAS_F));
                const uint32_t t0u = (uint32_t) ggml_cuda_movmatrix((int) __byte_perm(m0u, m1u, 0x5410));
                const uint32_t t1u = (uint32_t) ggml_cuda_movmatrix((int) __byte_perm(m2u, m3u, 0x5410));
                pu[g] = __byte_perm(t0u, t1u, 0x6240);
                f0[g] = w0 * vsmax * (1.0f / 255.0f);
                f1[g] = w1 * vsmax * (1.0f / 255.0f);
            }

            // 2. V MMAs: 8 x 2 = 16 u8.u8 IMMAs (284 TOPS), sharing each V strip read across both groups!
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                const uint32_t x  = vwp[c * WARP_SIZE];
                const uint32_t x0 = x & 0x0F0F0F0FU;
                const uint32_t x1 = x & 0xF0F0F0F0U;
                int32_t r0, r1, r2, r3;
                imma_u8u8_16(r0, r1, r2, r3, x0, x1, pu[0], VBIAS_I);
                acc[0][c].x[0] += f0[0] * (__int_as_float(r0) - VBIAS_F);
                acc[0][c].x[1] += f1[0] * (__int_as_float(r1) - VBIAS_F);
                acc[0][c].x[2] += (0.0625f * f0[0]) * (__int_as_float(r2) - VBIAS_F);
                acc[0][c].x[3] += (0.0625f * f1[0]) * (__int_as_float(r3) - VBIAS_F);

                imma_u8u8_16(r0, r1, r2, r3, x0, x1, pu[1], VBIAS_I);
                acc[1][c].x[0] += f0[1] * (__int_as_float(r0) - VBIAS_F);
                acc[1][c].x[1] += f1[1] * (__int_as_float(r1) - VBIAS_F);
                acc[1][c].x[2] += (0.0625f * f0[1]) * (__int_as_float(r2) - VBIAS_F);
                acc[1][c].x[3] += (0.0625f * f1[1]) * (__int_as_float(r3) - VBIAS_F);
            }
        } else {
            const half2 vs_b0 = *reinterpret_cast<const half2 *>(vsh + 2 * (lane & 3));
            const half2 vs_b1 = *reinterpret_cast<const half2 *>(vsh + 2 * (lane & 3) + 8);
            const half2 vs_c  = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);
            const uint32_t magic = 0x64006400U;
            T_B P[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                P[g] = softmax_exact(g, kq[g]);
                P[g].x[0] = __hmul2(P[g].x[0], vs_b0);
                P[g].x[1] = __hmul2(P[g].x[1], vs_b1);
                pz[g][0] += kq[g].x[0] * vz_c.x + kq[g].x[2] * vz_c.y;
                pz[g][1] += kq[g].x[1] * vz_c.x + kq[g].x[3] * vz_c.y;
                const float2 pe0 = __half22float2(__hmul2(make_half2(kq[g].x[0], kq[g].x[2]), vs_c));
                const float2 pe1 = __half22float2(__hmul2(make_half2(kq[g].x[1], kq[g].x[3]), vs_c));
                ps[g][0] += pe0.x + pe0.y;
                ps[g][1] += pe1.x + pe1.y;
            }
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
                raw_pairs(vwp[c * WARP_SIZE], magic, a.x);
                mma(acc[0][c], a, P[0]);
                mma(acc[1][c], a, P[1]);
            }
        }

        if constexpr (!single_bar) {
            sync_split();
        } else if (G16 < 3) {
            sync_split();
        }
        if (++slc == G16) { slc = 0; ++gc; }
        stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
    }

    if (cur_id != INT_MIN) {
        record_change(cur_rm, nullptr, false);
    }
    cp_async_wait_all();
    sync_split();

    // Exact strips (F16 sink + TQ6_0/Q8_0/F16 ring), reading cached scaled half2 Q from sQ_w!
    for (int e = split; e < n_ex; e += nsplit) {
        const int p0   = e < n_ex_sink ? 16 * e : kv.B + 16 * (e - n_ex_sink);
        const int row0 = p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap;
        const bool f16_sink = p0 < kv.S && kv.sink_type == GGML_TYPE_F16;
        const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, nb11, row0, false) : Kh + (size_t) row0 * nb11;
        const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, nb21, row0, true)  : Vh + (size_t) row0 * nb21;

        issue_exact_half(Kr, f16_sink ? kv.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv.type_k, 0);
        sync_split();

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

        issue_exact_half(Vr, f16_sink ? kv.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv.type_v, 1);
        sync_split();
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            T_A a;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int row = 8 * (l >> 1) + (lane >> 2);
                const int cp  = 8 * c + 4 * (l & 1) + (lane & 3);
                a.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp, 1)));
            }
            mma(acc[0][c], a, P[0]);
            mma(acc[1][c], a, P[1]);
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

    if constexpr (KW > 1) {
        float * smem_combine = reinterpret_cast<float *>(smem);
        __syncthreads();
        for (int hf = KW / 2; hf >= 1; hf >>= 1) {
            if (kw >= hf && kw < 2 * hf) {
                const int slot = nt * hf + (kw - hf);
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float * a = slot_acc(smem_combine, slot, g);
                    float * m = slot_meta(smem_combine, slot, g);
#pragma unroll
                    for (int c = 0; c < NTC_E; ++c) {
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const int col = 2 * (lane & 3) + (l & 1);
                            const int d   = 16 * c + (lane >> 2) + 8 * (l >> 1);
                            a[col * COL_STRIDE_H + d] = acc[g][c].x[l];
                        }
                    }
                    if (lane < 4) {
                        m[2 * (2 * lane + 0) + 0] = kq_max[g][0];
                        m[2 * (2 * lane + 0) + 1] = kq_sum[g][0];
                        m[2 * (2 * lane + 1) + 0] = kq_max[g][1];
                        m[2 * (2 * lane + 1) + 1] = kq_sum[g][1];
                    }
                }
            }
            __syncthreads();
            if (kw < hf) {
                const int slot = nt * hf + kw;
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    const float * a = slot_acc(smem_combine, slot, g);
                    const float * m = slot_meta(smem_combine, slot, g);
                    const float om0 = m[2 * (2 * (lane & 3) + 0) + 0], os0 = m[2 * (2 * (lane & 3) + 0) + 1];
                    const float om1 = m[2 * (2 * (lane & 3) + 1) + 0], os1 = m[2 * (2 * (lane & 3) + 1) + 1];
                    const float nm0 = fmaxf(kq_max[g][0], om0), nm1 = fmaxf(kq_max[g][1], om1);
                    const float sa0 = __expf(kq_max[g][0] - nm0), sb0 = __expf(om0 - nm0);
                    const float sa1 = __expf(kq_max[g][1] - nm1), sb1 = __expf(om1 - nm1);
                    kq_max[g][0] = nm0; kq_max[g][1] = nm1;
                    kq_sum[g][0] = sa0 * kq_sum[g][0] + sb0 * os0;
                    kq_sum[g][1] = sa1 * kq_sum[g][1] + sb1 * os1;
#pragma unroll
                    for (int c = 0; c < NTC_E; ++c) {
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const int col = 2 * (lane & 3) + (l & 1);
                            const int d   = 16 * c + (lane >> 2) + 8 * (l >> 1);
                            const float sa = (l & 1) ? sa1 : sa0;
                            const float sb = (l & 1) ? sb1 : sb0;
                            acc[g][c].x[l] = sa * acc[g][c].x[l] + sb * a[col * COL_STRIDE_H + d];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (kw != 0) {
            return;
        }
    }

    const bool single = (gridDim.y == 1);
    if (nt < n_q_real) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
#pragma unroll
            for (int l = 0; l < 4; l += 2) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col  = 2 * (lane & 3) + e;
                    const int head = head0 + g * 8 + col;
                    const float inv = single ? (1.0f / kq_sum[g][e]) : 1.0f;
                    float * out = dst + ((size_t) (nt * ne02 + head) * gridDim.y + blockIdx.y) * D;
#pragma unroll
                    for (int c = 0; c < NTC_E; ++c) {
                        const int d = 16 * (CT0 + c) + (lane >> 2) + 8 * (l >> 1);
                        out[d] = acc[g][c].x[l + e] * inv;
                    }
#pragma unroll
                    for (int c = 0; c < NTC_E; ++c) {
                        const int d = 16 * ((NTC_E - CT0) + c) + (lane >> 2) + 8 * (l >> 1);
                        out[d] = 0.0f;
                    }
                }
            }
            if (!single && lane < 4) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2 * lane + e;
                    dst_meta[(size_t) (nt * ne02 + head0 + g * 8 + col) * gridDim.y + blockIdx.y] =
                        make_float2(kq_max[g][e], kq_sum[g][e]);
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

template <int NT, int KW, int NSTAGE, bool IMMA_V, int HALF_PARAM>
static fattn_kernel_t get_kernel() {
    fattn_kernel_t k = flash_attn_ext_sj_kvarn_gqa16h_imma<NT, KW, NSTAGE, IMMA_V, HALF_PARAM>;
    const int id = ggml_cuda_get_device();
    static bool init[GGML_CUDA_MAX_DEVICES] = {false};
    if (!init[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(k),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        init[id] = true;
    }
    return k;
}

template <int NT, int KW, int NSTAGE, bool IMMA_V, int HALF_PARAM>
static void launch_one(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = get_kernel<NT, KW, NSTAGE, IMMA_V, HALF_PARAM>();
    const size_t smem_b = shared_bytes_h(NT, KW, NSTAGE);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WARP_SIZE * NT * KW, smem_b));
        GGML_LOG_INFO("SJKVARN GQA16H-IMMA ENGAGED: imma_v=%d NT=%d KW=%d nstage=%d half_param=%d smem=%zu B -> %d CTA/SM (regs %d, local %zu B)\n",
            (int) IMMA_V, NT, KW, NSTAGE, HALF_PARAM, smem_b, ctas, attr.numRegs, attr.localSizeBytes);
    }
    char kname[64];
    snprintf(kname, sizeof(kname), "sj_kvarn_gqa16h_imma_n%d_v%d_h%d", NT, (int) IMMA_V, HALF_PARAM);
    launch_fattn<D, 16, 16>(
        ctx, dst, kernel, NT * KW, smem_b, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks_override=*/0,
        /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/KW,
        /*skip_dead_tiles=*/false, /*sj_fill_route=*/SJ_FILL_ROUTE_FAST, /*sj_kernel_name=*/kname);
}

template <int NT, int KW, int NSTAGE, bool IMMA_V>
static void dispatch_half(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half) {
    if (half < 0) {
        GGML_ASSERT(dst->src[0]->ne[2] == 32 * dst->src[1]->ne[2]);
        launch_one<NT, KW, NSTAGE, IMMA_V, -1>(ctx, dst);
    } else if (half == 0) {
        launch_one<NT, KW, NSTAGE, IMMA_V, 0>(ctx, dst);
    } else {
        launch_one<NT, KW, NSTAGE, IMMA_V, 1>(ctx, dst);
    }
}

template <int NSTAGE, bool IMMA_V>
static bool dispatch_nt(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int n_q, const int half) {
    switch (n_q) {
        case 1: dispatch_half<1, 4, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 2: dispatch_half<2, 2, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 3: dispatch_half<3, 1, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 4: dispatch_half<4, 1, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 5: dispatch_half<5, 1, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 6: dispatch_half<6, 1, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 7: dispatch_half<7, 1, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        case 8: dispatch_half<8, 1, NSTAGE, IMMA_V>(ctx, dst, half); return true;
        default:
            if (n_q >= 9 && n_q <= 16) {
                dispatch_half<16, 1, NSTAGE, IMMA_V>(ctx, dst, half);
                return true;
            }
            return false;
    }
}

} // namespace fattn_sj_kvarn_gqa16h_imma

static bool gqa16h_imma_try_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half, const bool imma_v) {
    const int n_q = (int) dst->src[0]->ne[1];
    const int gqa = (int) (dst->src[0]->ne[2] / dst->src[1]->ne[2]);
    const bool packed32 = (half < 0 && gqa == 32 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst));
    const int KW = (n_q <= 2) ? (4 / n_q) : 1;
    const int nt_launch = (n_q > 8) ? 16 : n_q;
    if (fattn_sj_kvarn_gqa16h_imma::shared_bytes_h(nt_launch, KW, 3) >
            ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    const int h_arg = packed32 ? -1 : half;
    if (imma_v) {
        return fattn_sj_kvarn_gqa16h_imma::dispatch_nt<3, true>(ctx, dst, n_q, h_arg);
    }
    return fattn_sj_kvarn_gqa16h_imma::dispatch_nt<3, false>(ctx, dst, n_q, h_arg);
}

bool ggml_cuda_fattn_sj_kvarn_gqa16h_imma_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half) {
    static const int mode = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_IMMA");
        if (!e || !*e) return ggml_defaults_legacy() ? 0 : 2; // default ON (mode 2: IMMA K + exact FP32 HMMA V); =0 off, =1 IMMA K + IMMA V
        const int m = atoi(e);
        return (m >= 0 && m <= 2) ? m : 0;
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
    const int n_q = (int) Q->ne[1];
    static const int min_nq = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_IMMA_MIN_NQ");
        return e && *e ? std::max(1, atoi(e)) : 3;
    }();
    if (n_q < min_nq) {
        return false;
    }
    if (K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) {
        return false;
    }
    const int gqa = (int) (Q->ne[2] / K->ne[2]);
    const bool packed32 = (half < 0 && gqa == 32 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst));
    const bool split16  = (half >= 0 && gqa == 16);
    static const bool wide16_on = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_WIDE16");
        return !e || !*e || atoi(e) != 0;
    }();
    const int max_nq = wide16_on ? 32 : 8;
    if ((!packed32 && !split16) || n_q > max_nq) {
        return false;
    }
    if (n_q > 8 && (dst->ne[3] != 1 || dst->ne[2] != n_q || mask->ne[1] < n_q ||
            ggml_get_op_params_i32(dst, 6) % FATTN_KQ_STRIDE != 0 || Q->nb[1] % 16 != 0)) {
        return false;
    }

    const bool imma_v = (mode == 1);
    if (n_q <= 16) {
        return gqa16h_imma_try_single(ctx, dst, half, imma_v);
    }

    if (fattn_sj_kvarn_gqa16h_imma::shared_bytes_h(16, 1, 3) >
            ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    for (int r0 = 0; r0 < n_q; r0 += 16) {
        const int nr = std::min(16, n_q - r0);
        ggml_tensor qv = *Q;
        qv.ne[1] = nr;
        qv.data  = Q->data ? (char *) Q->data + (size_t) r0 * Q->nb[1] : nullptr;
        qv.view_src  = Q->view_src ? Q->view_src : const_cast<ggml_tensor *>(Q);
        qv.view_offs = Q->view_offs + (size_t) r0 * Q->nb[1];
        ggml_tensor mv = *mask;
        mv.ne[1] = mask->ne[1] - r0;
        mv.data  = mask->data ? (char *) mask->data + (size_t) r0 * mask->nb[1] : nullptr;
        mv.view_src  = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
        mv.view_offs = mask->view_offs + (size_t) r0 * mask->nb[1];
        ggml_tensor dv = *dst;
        dv.ne[2] = nr;
        dv.data  = dst->data ? (char *) dst->data + (size_t) r0 * dst->nb[2] : nullptr;
        dv.view_src  = dst->view_src ? dst->view_src : dst;
        dv.view_offs = dst->view_offs + (size_t) r0 * dst->nb[2];
        dv.src[0] = &qv;
        dv.src[3] = &mv;
        if (!gqa16h_imma_try_single(ctx, &dv, half, imma_v)) {
            return false;
        }
    }
    return true;
}
