// Compact GQA-6 INT8 IMMA SJ-KVaRN 4/4 stream attention (sm_86) v2:
// - Compact GQA-6 warp packing (W = ceil(6*n_q/8) warps, 3 CTAs/SM = 12 warps/SM at n_q=5)
// - NSTAGE=3 single-barrier-per-strip ring (15,648 B) + SMEM-cached half2 Q (0 global Q loads in body!)
// - Mask prefetched before K IMMA (overlapped with 8x u8.s8 IMMA)
// - Pipelined cp.async raw TQ6_0/Q8_0 staging for the 4K exact ring
// - Mode 1 = plain cp.async.cg, Mode 2 = L2::evict_first cp.async.cg (for A/B on sm_86)

#include "sjkvarn-compact-imma.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "qsa-resident.cuh"
#include "mma.cuh"
#include "ggml-inksj.h"

#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace sj_cimma {

using namespace ggml_cuda_mma;

constexpr int D            = 256;
constexpr int NTC          = D / 16;          // 16 channel tiles
constexpr int NCOLS2       = 8;
constexpr int UNIT         = 128;
constexpr int NSTAGE       = 3;
constexpr int STRIP_BYTES  = NTC * WARP_SIZE * 4;          // 2048 B
constexpr int META_BYTES   = 96;                           // ktok, vscale, vzero: 16 halves each
constexpr int META_KTOK    = 2 * STRIP_BYTES;
constexpr int META_VS      = META_KTOK + 32;
constexpr int META_VZ      = META_VS   + 32;
constexpr int STAGE_BYTES  = 2 * STRIP_BYTES + META_BYTES; // 4192 B
constexpr int STAGE_CHUNKS = STAGE_BYTES / 16;             // 262
constexpr int RMETA_KZ     = 2 * D;
constexpr int RMETA_VCH    = 4 * D;
constexpr int RMETA_BYTES  = 6 * D;                        // 1536 B
constexpr int RMETA_CHUNKS = RMETA_BYTES / 16;             // 96
constexpr int EXACT_ROW_B  = D * 2;                        // 512 B
constexpr int EXACT_BYTES  = 16 * EXACT_ROW_B;             // 8192 B
constexpr int BODY_SMEM_B  = NSTAGE * STAGE_BYTES + 2 * RMETA_BYTES; // 15648 B
constexpr int Q_WARP_BYTES = NTC * WARP_SIZE * 8;          // 4096 B per warp (uint2 = 2 half2 per tile per lane)

static_assert(NSTAGE * STAGE_BYTES >= EXACT_BYTES, "ring holds one exact strip");
static_assert(BODY_SMEM_B - EXACT_BYTES >= 2 * 16 * 196, "room for 2 pipelined raw TQ6_0 strips");

template <int W>
constexpr size_t total_smem_bytes() {
    return (size_t) BODY_SMEM_B + (size_t) W * Q_WARP_BYTES; // W=4 -> 32032 B <= 33792 B (3 CTAs/SM!)
}

constexpr int32_t KBIAS_I = 0x4BC00000;   // 1.5 * 2^24
constexpr float   KBIAS_F = 25165824.0f;
constexpr int32_t VBIAS_I = 0x4B000000;   // 2^23
constexpr float   VBIAS_F = 8388608.0f;

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;

static __device__ __forceinline__ uint32_t h2_as_u32(const half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

template <bool EVICT>
static __device__ __forceinline__ void cp_async_16(const uint32_t saddr, const void * gaddr, const uint64_t policy) {
#if defined(CP_ASYNC_AVAILABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EVICT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(saddr), "l"(gaddr) : "memory");
#else
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
            :: "r"(saddr), "l"(gaddr), "l"(policy) : "memory");
#endif
    } else {
        GGML_UNUSED(policy);
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(saddr), "l"(gaddr) : "memory");
    }
#else
    GGML_UNUSED_VARS(saddr, gaddr, policy);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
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

template <int W, bool rot, bool EVICT>
__launch_bounds__(WARP_SIZE * W, W <= 4 ? 3 : 2)
static __global__ void flash_attn_ext_sj_kvarn_compact_imma(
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
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, nb03, ne10, ne13,
                     nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    extern __shared__ __align__(16) char smem[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid    = warp * WARP_SIZE + lane;
    constexpr int NTHREADS = W * WARP_SIZE;
    const int n_q    = int(ne01.z);
    const int z_KV   = blockIdx.z;
    const int head0  = z_KV * 6;
    const int hcol   = lane >> 2;
    const int npair  = 6 * n_q;

    auto col_query = [&](const int col) -> int  { return 8 * warp + col < npair ? (8 * warp + col) / 6 : 0; };
    auto col_head  = [&](const int col) -> int  { return (8 * warp + col) % 6; };
    auto col_valid = [&](const int col) -> bool { return 8 * warp + col < npair; };
    const bool hvalid = col_valid(hcol);

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
    const int n_kv_pad = ne11;
    const int G16      = kv.G / 16;
    const int g_shift  = (G16 & (G16 - 1)) == 0 ? (__ffs(G16) - 1) : -1;
    auto div_g16 = [&](const int x) -> int { return g_shift >= 0 ? (x >> g_shift) : (x / G16); };

    const int nsplit    = gridDim.y;
    const int split     = blockIdx.y;
    const int sb0       = kv.S / 16;
    const int sb1       = kv.B / 16;
    const int nbody     = sb1 - sb0;
    const int s_lo      = sb0 + (int) (((int64_t) nbody *  split     ) / nsplit);
    const int s_hi      = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);
    const int n_ex_sink = kv.S / 16;
    const int far_end   = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_end    = far_end > 0 ? min(n_kv_pad, max(kv.B, 16 * ((far_end + 15) / 16))) : n_kv_pad;
    const int n_ex      = n_ex_sink + (ex_end - kv.B) / 16;

    const half  * mrow = (const half *) (mask + (size_t) col_query(2 * (lane & 3)) * nb31);
    const char  * Kh   = K + (size_t) z_KV * nb12;
    const char  * Vh   = V + (size_t) z_KV * nb22;

    char  * ring  = smem;
    char  * rmeta = smem + NSTAGE * STAGE_BYTES;

    // Cache scaled half2 Q in SMEM once at kernel entry (zero global Q loads in body or exact loops!)
    {
        uint2 * qsmem_init = reinterpret_cast<uint2 *>(smem + BODY_SMEM_B + warp * Q_WARP_BYTES) + lane;
        const float * Qf = reinterpret_cast<const float *>(
            Q + (size_t) col_query(hcol) * nb01 + (size_t) (head0 + (hvalid ? col_head(hcol) : 0)) * nb02);
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            if (hvalid) {
                const float2 f0 = *reinterpret_cast<const float2 *>(Qf + 16 * c + 2 * (lane & 3));
                const float2 f1 = *reinterpret_cast<const float2 *>(Qf + 16 * c + 2 * (lane & 3) + 8);
                qsmem_init[c * WARP_SIZE] = make_uint2(
                    h2_as_u32(__floats2half2_rn(f0.x * scale, f0.y * scale)),
                    h2_as_u32(__floats2half2_rn(f1.x * scale, f1.y * scale)));
            } else {
                qsmem_init[c * WARP_SIZE] = make_uint2(0u, 0u);
            }
        }
    }

    const uint32_t ring_s   = ggml_cuda_cvta_generic_to_shared(ring);

    uint32_t qi[NTC];
    float c_r[2]    = {0.0f, 0.0f};
    float sq_lo[2]  = {0.0f, 0.0f};
    T_C   acc[NTC];
    float kq_max[2] = {-FLT_MAX / 2, -FLT_MAX / 2};
    float kq_sum[2] = {0.0f, 0.0f};
    float pz[2]     = {0.0f, 0.0f};

    auto setup_body = [&](const char * rm) {
        const uint2 * qsmem = reinterpret_cast<const uint2 *>(smem + BODY_SMEM_B + warp * Q_WARP_BYTES) + lane;
        const uint2 * ks2 = reinterpret_cast<const uint2 *>(rm + 2 * (lane & 3) * (D / 4));
        const uint2 * kz2 = reinterpret_cast<const uint2 *>(rm + RMETA_KZ + 2 * (lane & 3) * (D / 4));
        half2 am = make_half2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            const uint2 q  = qsmem[c * WARP_SIZE];
            const uint2 ks = ks2[c];
            const half2 p0 = __hmul2(fattn_sj_kvarn_u32_as_half2(q.x), fattn_sj_kvarn_u32_as_half2(ks.x));
            const half2 p1 = __hmul2(fattn_sj_kvarn_u32_as_half2(q.y), fattn_sj_kvarn_u32_as_half2(ks.y));
            am = __hmax2(am, __hmax2(__habs2(p0), __habs2(p1)));
        }
        float amax = fmaxf(__low2float(am), __high2float(am));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, 1, WARP_SIZE));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, 2, WARP_SIZE));
        const float isq  = amax > 0.0f ? fminf(126.5f / amax, 65504.0f) : 0.0f;
        const float sq   = isq > 0.0f ? (1.0f / isq) : 0.0f;
        const half2 isq2 = __float2half2_rn(isq);
        const half2 nsq2 = __float2half2_rn(-sq);
        const half2 mag  = fattn_sj_kvarn_u32_as_half2(0x64806480U);
        float cr = 0.0f;
        half2 eps2 = make_half2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            const uint2 q  = qsmem[c * WARP_SIZE];
            const uint2 ks = ks2[c];
            const uint2 kz = kz2[c];
            const half2 q0h = fattn_sj_kvarn_u32_as_half2(q.x);
            const half2 q1h = fattn_sj_kvarn_u32_as_half2(q.y);
            const half2 p0 = __hmul2(q0h, fattn_sj_kvarn_u32_as_half2(ks.x));
            const half2 p1 = __hmul2(q1h, fattn_sj_kvarn_u32_as_half2(ks.y));
            const half2 h0 = __hfma2(p0, isq2, mag);
            const half2 h1 = __hfma2(p1, isq2, mag);
            qi[c] = __byte_perm(h2_as_u32(h0), h2_as_u32(h1), 0x6240) ^ 0x80808080U;
            eps2 = __hadd2(eps2, __hfma2(__hsub2(h0, mag), nsq2, p0));
            eps2 = __hadd2(eps2, __hfma2(__hsub2(h1, mag), nsq2, p1));
            const float2 z0 = __half22float2(__hmul2(q0h, fattn_sj_kvarn_u32_as_half2(kz.x)));
            const float2 z1 = __half22float2(__hmul2(q1h, fattn_sj_kvarn_u32_as_half2(kz.y)));
            cr += (z0.x + z0.y) + (z1.x + z1.y);
        }
        cr += 7.5f * (__low2float(eps2) + __high2float(eps2));
        cr += __shfl_xor_sync(0xFFFFFFFF, cr, 1, WARP_SIZE);
        cr += __shfl_xor_sync(0xFFFFFFFF, cr, 2, WARP_SIZE);
        c_r[0] = __shfl_sync(0xFFFFFFFF, cr, 8 * (lane & 3),     WARP_SIZE);
        c_r[1] = __shfl_sync(0xFFFFFFFF, cr, 8 * (lane & 3) + 4, WARP_SIZE);
        const float sqc0 = __shfl_sync(0xFFFFFFFF, sq, 8 * (lane & 3),     WARP_SIZE);
        const float sqc1 = __shfl_sync(0xFFFFFFFF, sq, 8 * (lane & 3) + 4, WARP_SIZE);
        sq_lo[0] = 0.5f * sqc0;
        sq_lo[1] = 0.5f * sqc1;
    };

    auto record_change = [&](const char * rec_old, const char * rec_new) {
        if (rec_old != nullptr) {
            float z0s = pz[0], z1s = pz[1];
#pragma unroll
            for (int off = 4; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, off, WARP_SIZE);
            }
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc[c].x[0] += z0s; acc[c].x[1] += z1s;
                acc[c].x[2] += z0s; acc[c].x[3] += z1s;
            }
            pz[0] = 0.0f; pz[1] = 0.0f;
        }
        const uint32_t * vo = rec_old ? reinterpret_cast<const uint32_t *>(rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
        const uint32_t * vn = rec_new ? reinterpret_cast<const uint32_t *>(rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            float r_lo = 1.0f, r_hi = 1.0f;
            if (vo != nullptr) {
                const float2 v = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[c]));
                r_lo = v.x; r_hi = v.y;
            }
            if (vn != nullptr) {
                const float2 v = __half22float2(fattn_sj_kvarn_u32_as_half2(vn[c]));
                r_lo = __fdividef(r_lo, v.x); r_hi = __fdividef(r_hi, v.y);
            }
            acc[c].x[0] *= r_lo; acc[c].x[1] *= r_lo;
            acc[c].x[2] *= r_hi; acc[c].x[3] *= r_hi;
        }
    };

    auto softmax_max = [&](const T_C & kq, float & mx0, float & mx1, float & w0, float & w1) {
        mx0 = fmaxf(kq.x[0], kq.x[2]);
        mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, off, WARP_SIZE));
        }
        mx0 = fmaxf(mx0, -FLT_MAX / 2);
        mx1 = fmaxf(mx1, -FLT_MAX / 2);
        const float nm0 = fmaxf(kq_max[0], mx0);
        const float nm1 = fmaxf(kq_max[1], mx1);
        const bool changed = nm0 != kq_max[0] || nm1 != kq_max[1];
        if (__any_sync(0xFFFFFFFF, changed)) {
            const float sc0 = __expf(kq_max[0] - nm0);
            const float sc1 = __expf(kq_max[1] - nm1);
            kq_max[0] = nm0; kq_max[1] = nm1;
            kq_sum[0] *= sc0; kq_sum[1] *= sc1;
            pz[0] *= sc0; pz[1] *= sc1;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                acc[c].x[0] *= sc0; acc[c].x[1] *= sc1;
                acc[c].x[2] *= sc0; acc[c].x[3] *= sc1;
            }
        }
        w0 = __expf(mx0 - nm0);
        w1 = __expf(mx1 - nm1);
    };

    auto issue_strip = [&](const int s_idx, const int stage, const bool force_meta) {
        const int off = s_idx - sb0;
        const int g   = div_g16(off);
        const int sl  = off - g * G16;
        const char * rec = fattn_sj_kvarn_rec(kv, g);
        const char * ks  = rec + sl * STRIP_BYTES;
        const uint32_t dst_s = ring_s + (uint32_t) stage * STAGE_BYTES;
        const uint64_t l2_evict = EVICT ? make_evict_first_policy() : 0ull;
        if (force_meta || sl == 0) {
            const uint32_t dst_m = ring_s + (uint32_t) (NSTAGE * STAGE_BYTES + (g & 1) * RMETA_BYTES);
            for (int q = tid; q < RMETA_CHUNKS; q += NTHREADS) {
                const char * src = q < RMETA_VCH / 16 ? rec + kv.k_scale + 16 * q
                                                      : rec + kv.v_ch + 16 * (q - RMETA_VCH / 16);
                cp_async_16<EVICT>(dst_m + 16u * q, src, l2_evict);
            }
        }
        for (int q = tid; q < STAGE_CHUNKS; q += NTHREADS) {
            const char * src;
            if (q < STRIP_BYTES / 16) {
                src = ks + 16 * q;
            } else if (q < 2 * STRIP_BYTES / 16) {
                src = ks + kv.v_payload + 16 * (q - STRIP_BYTES / 16);
            } else {
                const int m = q - 2 * STRIP_BYTES / 16;
                const int half_off = 16 * (m & 1);
                src = m < 2 ? rec + kv.k_tok   + sl * 32 + half_off
                    : m < 4 ? rec + kv.v_scale + sl * 32 + half_off
                    :         rec + kv.v_zero  + sl * 32 + half_off;
            }
            cp_async_16<EVICT>(dst_s + 16u * q, src, l2_evict);
        }
        cp_async_commit();
    };

    // Prime NSTAGE - 1 = 2 strips into stages 0, 1
#pragma unroll
    for (int i = 0; i < NSTAGE - 1; ++i) {
        if (s_lo + i < s_hi) {
            issue_strip(s_lo + i, i, i == 0);
        } else {
            cp_async_commit();
        }
    }

    int cur_id = INT_MIN;
    int stage_c = 0;

    for (int s = s_lo; s < s_hi; ++s) {
        // Wait for stage_c; single barrier per strip both publishes stage_c and frees stage_i (consumed at s-1)
        cp_async_wait<NSTAGE - 2>();
        __syncthreads();

        // Issue s + 2 into stage_i = (stage_c + 2) % 3 (overlaps with all compute of strip s!)
        if (s + NSTAGE - 1 < s_hi) {
            const int stage_i = stage_c == 0 ? 2 : stage_c - 1;
            issue_strip(s + NSTAGE - 1, stage_i, false);
        } else {
            cp_async_commit();
        }

        const int id = div_g16(s - sb0);
        if (id != cur_id) {
            const char * rm = rmeta + (id & 1) * RMETA_BYTES;
            if (cur_id != INT_MIN) {
                record_change(rmeta + (cur_id & 1) * RMETA_BYTES, rm);
            }
            setup_body(rm);
            cur_id = id;
        }

        // Prefetch mask BEFORE K IMMA so global mask latency hides behind 8x u8.s8 IMMA!
        const half mk0_h = __ldg(&mrow[16 * s + (lane >> 2)]);
        const half mk1_h = __ldg(&mrow[16 * s + (lane >> 2) + 8]);

        const char * st = ring + stage_c * STAGE_BYTES;
        const uint32_t * kwp = reinterpret_cast<const uint32_t *>(st) + lane;
        const uint32_t * vwp = reinterpret_cast<const uint32_t *>(st + STRIP_BYTES) + lane;

        // 1. K MMAs: 8 x u8.s8 IMMA
        int32_t k0 = KBIAS_I, k1 = KBIAS_I, k2 = KBIAS_I, k3 = KBIAS_I;
#pragma unroll
        for (int c = 0; c < NTC; c += 2) {
            const uint32_t x0 = kwp[c * WARP_SIZE];
            const uint32_t x1 = kwp[(c + 1) * WARP_SIZE];
            imma_u8s8(k0, k1, k2, k3, x0 & 0x0F0F0F0FU, x0 & 0xF0F0F0F0U,
                                      x1 & 0x0F0F0F0FU, x1 & 0xF0F0F0F0U, qi[c], qi[c + 1]);
        }

        const half * ktok = reinterpret_cast<const half *>(st + META_KTOK);
        const half * vsh  = reinterpret_cast<const half *>(st + META_VS);
        const half * vzh  = reinterpret_cast<const half *>(st + META_VZ);
        const float tok0  = __half2float(ktok[lane >> 2]);
        const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
        const float mk0   = __half2float(mk0_h);
        const float mk1   = __half2float(mk1_h);

        T_C kq;
        kq.x[0] = tok0 * (sq_lo[0] * (__int_as_float(k0) - KBIAS_F) + c_r[0]) + mk0;
        kq.x[1] = tok0 * (sq_lo[1] * (__int_as_float(k1) - KBIAS_F) + c_r[1]) + mk0;
        kq.x[2] = tok1 * ((0.0625f * sq_lo[0]) * (__int_as_float(k2) - KBIAS_F) + c_r[0]) + mk1;
        kq.x[3] = tok1 * ((0.0625f * sq_lo[1]) * (__int_as_float(k3) - KBIAS_F) + c_r[1]) + mk1;

        // 2. Online softmax + u8 probability quantization
        float mx0, mx1, w0, w1;
        softmax_max(kq, mx0, mx1, w0, w1);
        kq.x[0] = __expf(kq.x[0] - mx0);
        kq.x[1] = __expf(kq.x[1] - mx1);
        kq.x[2] = __expf(kq.x[2] - mx0);
        kq.x[3] = __expf(kq.x[3] - mx1);
        kq_sum[0] += w0 * (kq.x[0] + kq.x[2]);
        kq_sum[1] += w1 * (kq.x[1] + kq.x[3]);
        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
        pz[0] += w0 * (kq.x[0] * vz_c.x + kq.x[2] * vz_c.y);
        pz[1] += w1 * (kq.x[1] * vz_c.x + kq.x[3] * vz_c.y);

        half2 vsm;
        {
            const uint4 va = *reinterpret_cast<const uint4 *>(vsh);
            const uint4 vb = *reinterpret_cast<const uint4 *>(vsh + 8);
            vsm = __hmax2(__hmax2(fattn_sj_kvarn_u32_as_half2(va.x), fattn_sj_kvarn_u32_as_half2(va.y)),
                          __hmax2(fattn_sj_kvarn_u32_as_half2(va.z), fattn_sj_kvarn_u32_as_half2(va.w)));
            vsm = __hmax2(vsm, __hmax2(__hmax2(fattn_sj_kvarn_u32_as_half2(vb.x), fattn_sj_kvarn_u32_as_half2(vb.y)),
                                       __hmax2(fattn_sj_kvarn_u32_as_half2(vb.z), fattn_sj_kvarn_u32_as_half2(vb.w))));
        }
        const float vsmax = __half2float(__hmax(__low2half(vsm), __high2half(vsm)));
        const float rvs   = vsmax > 0.0f ? __fdividef(255.0f, vsmax) : 0.0f;
        const float vs0   = __half2float(vsh[lane >> 2]) * rvs;
        const float vs1   = __half2float(vsh[(lane >> 2) + 8]) * rvs;
        const uint32_t m0u = __float_as_uint(fmaf(kq.x[0], vs0, VBIAS_F));
        const uint32_t m1u = __float_as_uint(fmaf(kq.x[1], vs0, VBIAS_F));
        const uint32_t m2u = __float_as_uint(fmaf(kq.x[2], vs1, VBIAS_F));
        const uint32_t m3u = __float_as_uint(fmaf(kq.x[3], vs1, VBIAS_F));
        const uint32_t t0u = (uint32_t) ggml_cuda_movmatrix((int) __byte_perm(m0u, m1u, 0x5410));
        const uint32_t t1u = (uint32_t) ggml_cuda_movmatrix((int) __byte_perm(m2u, m3u, 0x5410));
        const uint32_t pu  = __byte_perm(t0u, t1u, 0x6240);
        const float f0 = w0 * vsmax * (1.0f / 255.0f);
        const float f1 = w1 * vsmax * (1.0f / 255.0f);
        const float f2 = f0 * (1.0f / 16.0f);
        const float f3 = f1 * (1.0f / 16.0f);

        // 3. V MMAs: 16 x u8.u8 IMMA
#pragma unroll
        for (int c = 0; c < NTC; ++c) {
            const uint32_t x = vwp[c * WARP_SIZE];
            int32_t r0, r1, r2, r3;
            imma_u8u8_16(r0, r1, r2, r3, x & 0x0F0F0F0FU, x & 0xF0F0F0F0U, pu, VBIAS_I);
            acc[c].x[0] += f0 * (__int_as_float(r0) - VBIAS_F);
            acc[c].x[1] += f1 * (__int_as_float(r1) - VBIAS_F);
            acc[c].x[2] += f2 * (__int_as_float(r2) - VBIAS_F);
            acc[c].x[3] += f3 * (__int_as_float(r3) - VBIAS_F);
        }

        stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
    }

    if (cur_id != INT_MIN) {
        record_change(rmeta + (cur_id & 1) * RMETA_BYTES, nullptr);
    }
    cp_async_wait<0>();
    __syncthreads();

    // Exact strips (F16 sink + TQ6_0/Q8_0/F16 ring), round-robin across splits
    if (split < n_ex) {
        const uint2 * qsmem = reinterpret_cast<const uint2 *>(smem + BODY_SMEM_B + warp * Q_WARP_BYTES) + lane;
        auto exact_word = [&](const int r, const int cp) -> uint32_t {
            return *reinterpret_cast<const uint32_t *>(ring + r * EXACT_ROW_B + 16 * ((cp >> 2) ^ (r & 7)) + 4 * (cp & 3));
        };
        auto stage_exact = [&](const char * rows, const size_t nb, const int type) {
            const float tq6_mag = type == GGML_TYPE_TQ6_0 ? TQ6_CENTROIDS[32 + lane] : 0.0f;
            for (int q = tid; q < EXACT_BYTES / 16; q += NTHREADS) {
                const int r = q / (EXACT_ROW_B / 16);
                const int j = q % (EXACT_ROW_B / 16);
                if (type != GGML_TYPE_F16) {
                    half2 * out = reinterpret_cast<half2 *>(ring + r * EXACT_ROW_B + 16 * (j ^ (r & 7)));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r * nb, 4 * j + i, type, tq6_mag);
                    }
                } else {
                    cp_async_cg_16<0>(ring_s + (uint32_t) (r * EXACT_ROW_B + 16 * (j ^ (r & 7))), rows + (size_t) r * nb + 16 * j);
                }
            }
            cp_async_commit();
        };

        for (int e = split; e < n_ex; e += nsplit) {
            const int p0   = e < n_ex_sink ? 16 * e : kv.B + 16 * (e - n_ex_sink);
            const int row0 = p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap;
            const bool f16_sink = p0 < kv.S && kv.sink_type == GGML_TYPE_F16;
            const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, nb11, row0, false) : Kh + (size_t) row0 * nb11;
            const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, nb21, row0, true)  : Vh + (size_t) row0 * nb21;

            stage_exact(Kr, f16_sink ? kv.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv.type_k);
            cp_async_wait<0>();
            __syncthreads();

            T_C kq;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                T_A a;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = (lane >> 2) + 8 * (l & 1);
                    const int cp  = 8 * c + 4 * (l >> 1) + (lane & 3);
                    a.x[l] = fattn_sj_kvarn_u32_as_half2(exact_word(row, cp));
                }
                const uint2 q = qsmem[c * WARP_SIZE];
                T_B qb;
                qb.x[0] = fattn_sj_kvarn_u32_as_half2(q.x);
                qb.x[1] = fattn_sj_kvarn_u32_as_half2(q.y);
                mma(kq, a, qb);
            }
            kq.x[0] += __half2float(mrow[p0 + (lane >> 2)]);
            kq.x[1] += __half2float(mrow[p0 + (lane >> 2)]);
            kq.x[2] += __half2float(mrow[p0 + (lane >> 2) + 8]);
            kq.x[3] += __half2float(mrow[p0 + (lane >> 2) + 8]);
            float mx0, mx1, w0, w1;
            softmax_max(kq, mx0, mx1, w0, w1);
            kq.x[0] = __expf(kq.x[0] - kq_max[0]);
            kq.x[1] = __expf(kq.x[1] - kq_max[1]);
            kq.x[2] = __expf(kq.x[2] - kq_max[0]);
            kq.x[3] = __expf(kq.x[3] - kq_max[1]);
            kq_sum[0] += kq.x[0] + kq.x[2];
            kq_sum[1] += kq.x[1] + kq.x[3];
            const T_B P = get_transposed(get_half2(kq));

            __syncthreads();
            stage_exact(Vr, f16_sink ? kv.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv.type_v);
            cp_async_wait<0>();
            __syncthreads();
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                T_A a;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = 8 * (l >> 1) + (lane >> 2);
                    const int cp  = 8 * c + 4 * (l & 1) + (lane & 3);
                    a.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp)));
                }
                mma(acc[c], a, P);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int off = 4; off < WARP_SIZE; off <<= 1) {
        kq_sum[0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[0], off, WARP_SIZE);
        kq_sum[1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[1], off, WARP_SIZE);
    }

    const bool single = gridDim.y == 1;
    if constexpr (rot) {
        if (single) {
            const float inv0 = 1.0f / kq_sum[0], inv1 = 1.0f / kq_sum[1];
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    acc[c].x[l] *= (l & 1) ? inv1 : inv0;
                }
            }
            sj_kvarn_rot256_frag<T_C, NTC>(acc, lane);
            kq_sum[0] = 1.0f;
            kq_sum[1] = 1.0f;
        }
    }

#pragma unroll
    for (int l = 0; l < 4; l += 2) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2 * (lane & 3) + e;
            if (!col_valid(col)) {
                continue;
            }
            const int head = head0 + col_head(col);
            const float inv = single ? (1.0f / kq_sum[e]) : 1.0f;
            float * out = dst + ((size_t) (col_query(col) * ne02 + head) * gridDim.y + blockIdx.y) * D;
#pragma unroll
            for (int c = 0; c < NTC; ++c) {
                const int d = 16 * c + (lane >> 2) + 8 * (l >> 1);
                out[d] = acc[c].x[l + e] * inv;
            }
        }
    }
    if (!single && lane < 4) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2 * lane + e;
            if (col_valid(col)) {
                dst_meta[(size_t) (col_query(col) * ne02 + head0 + col_head(col)) * gridDim.y + blockIdx.y] =
                    make_float2(kq_max[e], kq_sum[e]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2,
                     logit_softcap, ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13,
                     nb21, nb22, nb23, ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif
}

template <int W, bool rot, bool EVICT>
static void launch_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int dev = ctx.device;
    static bool init[GGML_CUDA_MAX_DEVICES] = {};
    constexpr size_t smem = total_smem_bytes<W>();
    fattn_kernel_t kernel = flash_attn_ext_sj_kvarn_compact_imma<W, rot, EVICT>;
    if (!init[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        init[dev] = true;
    }
    static const int splits_ov = [] {
        const char * e = getenv("GGML_SJKVARN_COMPACT_SPLITS");
        return e && *e ? atoi(e) : 0;
    }();
    launch_fattn<D, NCOLS2, NCOLS2>(
        ctx, dst, kernel, W, smem, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks=*/splits_ov, /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/1);
}

static int cimma_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_SJKVARN_COMPACT_IMMA");
        return e && *e ? atoi(e) : 0;
    }();
    return m;
}

} // namespace sj_cimma

bool ggml_cuda_fattn_sj_kvarn_compact_imma_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool rot) {
    const int mode = sj_cimma::cimma_mode();
    if (mode == 0) {
        return false;
    }
    static const bool stable = getenv("GGML_SJKVARN_DIRECT_STABLE") != nullptr && atoi(getenv("GGML_SJKVARN_DIRECT_STABLE")) != 0;
    if (stable) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !cp_async_available(cc)) {
        return false;
    }
    if (dst->src[5] == nullptr || dst->src[6] == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) || ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32) {
        return false;
    }
    // src[9]: only the F32 LSE output is accepted (the INKKV far node of every Inkling 100K decode/verify); launch_fattn
    // keeps >= 2 KV splits for it and its parallel-block combine writes the LSE from this kernel's dst_meta (the same
    // combine as the multi-split case). kv_rows / LSA V means in src[9] still decline.
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    const bool src9_ok = dst->src[9] == nullptr || (lse != nullptr && lse->type == GGML_TYPE_F32);
    if (ggml_get_op_params_i32(dst, 4) > 0 || ggml_flash_attn_ext_get_lsa_block(dst) > 0 ||
            dst->src[4] != nullptr || dst->src[7] != nullptr || dst->src[8] != nullptr || !src9_ok ||
            ggml_cuda_fattn_sj_live_records != nullptr) {
        return false;
    }
    if ((dst->src[5]->buffer &&
            ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(dst->src[5]->buffer))) ||
            ggml_cuda_qsa_strip_body(dst->src[5])) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (Q == nullptr || K == nullptr || V == nullptr || mask == nullptr) {
        return false;
    }
    const int64_t n_q = Q->ne[1];
    if (n_q < 4 || n_q > 8 || dst->ne[2] != n_q) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            Q->ne[0] != sj_cimma::D || K->ne[0] != sj_cimma::D || V->ne[0] != sj_cimma::D ||
            Q->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            dst->ne[0] != sj_cimma::D || dst->ne[1] != Q->ne[2] ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] <= 0 || V->ne[2] != K->ne[2] || Q->ne[2] != 6 * K->ne[2]) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[1] < n_q || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask->nb[0] != sizeof(half)) {
        return false;
    }
    const auto ring_type_ok = [](const ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_TQ6_0;
    };
    if (!ring_type_ok(K->type) || !ring_type_ok(V->type)) {
        return false;
    }
    const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    if (n_kv_pad < 1024 || n_kv_pad % FATTN_KQ_STRIDE != 0 || mask->ne[0] < n_kv_pad) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // Alignment assumptions: mask rows 16 B, Q float2 loads (base/nb[2] 8 B, nb[1] 16 B),
    // body cp.async 16 B, ring K/V contiguous blocks (F16 cp.async 16 B, quantized 4 B).
    if (((uintptr_t) mask->data) % 16 != 0 || mask->nb[1] % 16 != 0 ||
            ((uintptr_t) Q->data) % 8 != 0 || Q->nb[1] % 16 != 0 || Q->nb[2] % 8 != 0 ||
            ((uintptr_t) dst->src[5]->data) % 16 != 0 ||
            K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }
    for (const ggml_tensor * kv : {K, V}) {
        const size_t align = kv->type == GGML_TYPE_F16 ? 16 : sizeof(half2);
        if (((uintptr_t) kv->data) % align != 0 || kv->nb[1] % align != 0 || kv->nb[2] % align != 0) {
            return false;
        }
    }
    const int W = (6 * (int) n_q + 7) / 8;
    const size_t smem = (size_t) sj_cimma::BODY_SMEM_B + (size_t) W * sj_cimma::Q_WARP_BYTES;
    if (smem > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    const bool evict = (mode == 2);
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_SJKVARN_COMPACT_IMMA: flash_attn_ext_sj_kvarn_compact_imma first launch T=%d W=%d n_kv=%d lse=%d\n",
            (int) n_q, W, (int) K->ne[1], lse != nullptr ? 1 : 0);
    }
    auto dispatch = [&](auto r_tag, auto e_tag) {
        constexpr bool R = decltype(r_tag)::value;
        constexpr bool E = decltype(e_tag)::value;
        switch (W) {
            case 3:  sj_cimma::launch_w<3, R, E>(ctx, dst); break;
            case 4:  sj_cimma::launch_w<4, R, E>(ctx, dst); break;
            case 5:  sj_cimma::launch_w<5, R, E>(ctx, dst); break;
            default: sj_cimma::launch_w<6, R, E>(ctx, dst); break;
        }
    };
    if (rot) {
        evict ? dispatch(std::true_type{}, std::true_type{}) : dispatch(std::true_type{}, std::false_type{});
    } else {
        evict ? dispatch(std::false_type{}, std::true_type{}) : dispatch(std::false_type{}, std::false_type{});
    }
    return true;
}
