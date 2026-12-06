// Wide verify SJ-KVaRN 4/4 attention for 9..16 query rows (or 8..16 with GGML_SJKVARN_WIDE_VERIFY_MIN=8; D=256, GQA=6, sm_80+).
// Packs (query, head) pairs along MMA M (16 per M-tile, 3..6 M-tiles = 48..96 pairs) so one
// loader warp streams each 16-token KV strip once into an async smem ring.
// Two compute warps per M-tile split D=256 into 128-channel halves (64 acc regs/thread).
// Opt-in PV16 (GGML_SJKVARN_WIDE_VERIFY_PV16=1): body PV on HMMA.16816.F16 with centered V codes and per-row strip scaling.

#define FATTN_SJKVARN_STREAM_KERNEL_ONLY
#include "fattn-sjkvarn-wide.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "fattn-sjkvarn-stream.cuh"
#include "qsa-resident-clock.cuh"
#include "mma.cuh"
#include "fuse-kvstore.cuh"
#include "ggml-inkrel.h"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FLASH_ATTN_AVAILABLE)

namespace fattn_sj_kvarn_wide {

using namespace ggml_cuda_mma;

constexpr int D               = 256;
constexpr int NTC             = D / 16;                  // 16 channel tiles per row
constexpr int NTC_HALF        = NTC / 2;                 // 8 channel tiles per D-half warp
constexpr int NCOLS2          = 8;                       // launch_fattn head tile width
constexpr int UNIT            = 128;                     // positions per sealed record
constexpr int MIN_NQ          = 9;
constexpr int MIN_NQ_W2       = 8;
constexpr int MAX_NQ          = 16;
constexpr int GQA_FIXED       = 6;
constexpr int NH_FIXED        = 24;
constexpr int HKV_FIXED       = 4;
constexpr int WIDE_NSTAGE     = 4;
constexpr int WIDE_LEAD       = 2;
constexpr int WIDE_NSTAGE_W2  = 3;
constexpr int WIDE_LEAD_W2    = 1;

constexpr int STRIP_BYTES     = NTC * WARP_SIZE * 4;     // 2048 B per K or V strip
constexpr int META_BYTES      = 96;                      // ktok, vscale, vzero: 16 halves each
constexpr int META_KTOK       = 2 * STRIP_BYTES;
constexpr int META_VS         = META_KTOK + 32;
constexpr int META_VZ         = META_VS   + 32;
constexpr int STAGE_BYTES     = 2 * STRIP_BYTES + META_BYTES; // 4192 B (16-byte aligned)
constexpr int EXACT_ROW_BYTES = D * 2;                   // 512 B
constexpr int EXACT_BYTES     = 16 * EXACT_ROW_BYTES;    // 8192 B
constexpr int RMETA_KZ        = 2 * D;                   // 512 B
constexpr int RMETA_VCH       = 4 * D;                   // 1024 B
constexpr int RMETA_BYTES     = 6 * D;                   // 1536 B (16-byte aligned)
constexpr int FLAG_BYTES      = 16;                      // int strip_mask_flag[4]
constexpr int XCHG_BYTES_MT   = 2 * 2 * WARP_SIZE * (int) sizeof(float4); // 2048 B per M-tile
constexpr int QP_BYTES_WARP   = NTC_HALF * WARP_SIZE * (int) sizeof(uint4); // 4096 B per compute warp

// Hardware named barrier IDs (0..15): 0=__syncthreads, 1..6=D-half exchange, 7..10=full, 11..14=empty.
constexpr int BAR_XCHG  = 1;
constexpr int BAR_FULL  = 7;
constexpr int BAR_EMPTY = BAR_FULL + WIDE_NSTAGE;
static_assert(BAR_EMPTY + WIDE_NSTAGE <= 16, "named barriers must fit in 0..15");
static_assert(WIDE_NSTAGE_W2 * STAGE_BYTES >= EXACT_BYTES, "ring must hold one exact K or V strip");
static_assert(STAGE_BYTES % 16 == 0 && RMETA_BYTES % 16 == 0, "smem sections must stay 16-byte aligned");

static constexpr __host__ __device__ __forceinline__ size_t wide_shared_bytes(const int m_tiles, const int nstage) {
    return (size_t) nstage * STAGE_BYTES + (size_t) 2 * RMETA_BYTES + (size_t) FLAG_BYTES
         + (size_t) m_tiles * XCHG_BYTES_MT + (size_t) (2 * m_tiles) * QP_BYTES_WARP;
}

#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)

typedef tile<16, 8, half2>  T_AB;
typedef tile<16, 16, float> T_C16;

static __device__ __forceinline__ uint32_t half2_as_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ uint32_t lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
}

// Raw fp16 code words: r[0]=1024+q_lo, r[1]=1024+16*q_hi, r[2], r[3] likewise on x>>8.
static __device__ __forceinline__ void raw_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ r) {
    const uint32_t y = x >> 8;
    r[0] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x000F000FU, magic));
    r[1] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(x, 0x00F000F0U, magic));
    r[2] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x000F000FU, magic));
    r[3] = fattn_sj_kvarn_u32_as_half2(lop3_and_or(y, 0x00F000F0U, magic));
}

// Exact integer codes 0..15 in fp16 (K side, matching fattn-sjkvarn-stream.cuh).
static __device__ __forceinline__ void decode_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ q) {
    const half2 m1024 = make_half2(1024.0f, 1024.0f);
    const half2 c16   = make_half2(0.0625f, 0.0625f);
    const half2 m64   = make_half2(-64.0f, -64.0f);
    half2 r[4];
    raw_pairs(x, magic, r);
    q[0] = __hsub2(r[0], m1024);
    q[1] = __hfma2(r[1], c16, m64);
    q[2] = __hsub2(r[2], m1024);
    q[3] = __hfma2(r[3], c16, m64);
}

static __device__ __forceinline__ void wide_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int n>
static __device__ __forceinline__ void wide_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory");
}

static __device__ __forceinline__ void wide_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}

static __device__ __forceinline__ void bar_sync(const int id, const int nthreads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}

static __device__ __forceinline__ void bar_arrive(const int id, const int nthreads) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}

static __device__ __forceinline__ void load_q_scaled(
        const float * const __restrict__ Qf, const int ch0, const bool valid, const float scale,
        float2 & lo, float2 & hi) {
    if (valid) {
        lo = __ldg((const float2 *) (Qf + ch0));
        hi = __ldg((const float2 *) (Qf + ch0 + 8));
        lo.x *= scale; lo.y *= scale; hi.x *= scale; hi.y *= scale;
    } else {
        lo = make_float2(0.0f, 0.0f);
        hi = make_float2(0.0f, 0.0f);
    }
}

static __device__ __forceinline__ T_AB load_qp_tile(const uint4 * const __restrict__ qp_s, const int c, const int lane) {
    const uint4 qv = qp_s[c * WARP_SIZE + lane];
    T_AB a;
    a.x[0] = fattn_sj_kvarn_u32_as_half2(qv.x);
    a.x[1] = fattn_sj_kvarn_u32_as_half2(qv.y);
    a.x[2] = fattn_sj_kvarn_u32_as_half2(qv.z);
    a.x[3] = fattn_sj_kvarn_u32_as_half2(qv.w);
    return a;
}

static __device__ __forceinline__ void add_mask_tile(
        T_C16 & kq, const half * const __restrict__ mr0, const half * const __restrict__ mr1, const int tid4) {
    const float2 mk00 = __half22float2(*(const half2 *) (mr0 + 2 * tid4));
    const float2 mk01 = __half22float2(*(const half2 *) (mr0 + 2 * tid4 + 8));
    const float2 mk10 = __half22float2(*(const half2 *) (mr1 + 2 * tid4));
    const float2 mk11 = __half22float2(*(const half2 *) (mr1 + 2 * tid4 + 8));
    kq.x[0] += mk00.x; kq.x[1] += mk00.y;
    kq.x[2] += mk10.x; kq.x[3] += mk10.y;
    kq.x[4] += mk01.x; kq.x[5] += mk01.y;
    kq.x[6] += mk11.x; kq.x[7] += mk11.y;
}

// In-place plain 256-point Sylvester Hadamard H256/16 on the 2-warp D-split accumulators (single-block epilogue).
// Stages h = 1..128 run ascending with __fadd_rn/__fsub_rn then __fmul_rn(..., 0.0625f), matching k_turbo_wht_f32_plain256
// bit-for-bit. Channel d = 128*dh + 16*c + 8*(l>>2) + 2*(lane&3) + (l&1) for pair0 (l in {0,1,4,5}) and pair1 (l in {2,3,6,7}).
static __device__ __forceinline__ void rot256_acc_dsplit(
        T_C16 * const __restrict__ acc,
        float4 * const __restrict__ xchg_my,
        const float4 * const __restrict__ xchg_other,
        const int mt, const int dh, const int lane) {
#pragma unroll
    for (int c = 0; c < NTC_HALF; ++c) { // h = 1
        sj_kvarn_rot_pair(acc[c].x[0], acc[c].x[1]);
        sj_kvarn_rot_pair(acc[c].x[2], acc[c].x[3]);
        sj_kvarn_rot_pair(acc[c].x[4], acc[c].x[5]);
        sj_kvarn_rot_pair(acc[c].x[6], acc[c].x[7]);
    }
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1) { // h = 2, 4 (within each gid = lane >> 2 group)
#pragma unroll
        for (int c = 0; c < NTC_HALF; ++c) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                acc[c].x[l] = sj_kvarn_rot_xlane(acc[c].x[l], lane, m);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NTC_HALF; ++c) { // h = 8
        sj_kvarn_rot_pair(acc[c].x[0], acc[c].x[4]);
        sj_kvarn_rot_pair(acc[c].x[1], acc[c].x[5]);
        sj_kvarn_rot_pair(acc[c].x[2], acc[c].x[6]);
        sj_kvarn_rot_pair(acc[c].x[3], acc[c].x[7]);
    }
#pragma unroll
    for (int hc = 1; hc < NTC_HALF; hc <<= 1) { // h = 16, 32, 64
#pragma unroll
        for (int c = 0; c < NTC_HALF; ++c) {
            if ((c & hc) == 0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sj_kvarn_rot_pair(acc[c].x[l], acc[c + hc].x[l]);
                }
            }
        }
    }
    auto combine_128 = [&](const float a, const float b) -> float {
        return __fmul_rn(dh ? __fsub_rn(b, a) : __fadd_rn(a, b), 0.0625f);
    };
#pragma unroll
    for (int c = 0; c < NTC_HALF; ++c) { // h = 128 across paired D-half warps via kq_xchg
        xchg_my[lane]             = make_float4(acc[c].x[0], acc[c].x[1], acc[c].x[2], acc[c].x[3]);
        xchg_my[WARP_SIZE + lane] = make_float4(acc[c].x[4], acc[c].x[5], acc[c].x[6], acc[c].x[7]);
        bar_sync(BAR_XCHG + mt, 2 * WARP_SIZE);
        const float4 o0 = xchg_other[lane];
        const float4 o1 = xchg_other[WARP_SIZE + lane];
        acc[c].x[0] = combine_128(acc[c].x[0], o0.x);
        acc[c].x[1] = combine_128(acc[c].x[1], o0.y);
        acc[c].x[2] = combine_128(acc[c].x[2], o0.z);
        acc[c].x[3] = combine_128(acc[c].x[3], o0.w);
        acc[c].x[4] = combine_128(acc[c].x[4], o1.x);
        acc[c].x[5] = combine_128(acc[c].x[5], o1.y);
        acc[c].x[6] = combine_128(acc[c].x[6], o1.z);
        acc[c].x[7] = combine_128(acc[c].x[7], o1.w);
        if (c + 1 < NTC_HALF) {
            bar_sync(BAR_XCHG + mt, 2 * WARP_SIZE);
        }
    }
}

template <int PAIR, bool rot>
static __device__ __forceinline__ void store_out_pair(
        float * const __restrict__ dst, float2 * const __restrict__ dst_meta, const T_C16 * const __restrict__ acc,
        const size_t row_idx, const float kq_max_v, const float kq_sum_v,
        const int dh, const int tid4, const bool single) {
    float * out = dst + row_idx * D;
    constexpr int o = PAIR == 0 ? 0 : 2;
    if constexpr (rot) {
#pragma unroll
        for (int c = 0; c < NTC_HALF; ++c) {
            const int d0 = 16 * (dh * NTC_HALF + c) + 2 * tid4;
            *(float2 *) (out + d0)     = make_float2(acc[c].x[o + 0], acc[c].x[o + 1]);
            *(float2 *) (out + d0 + 8) = make_float2(acc[c].x[o + 4], acc[c].x[o + 5]);
        }
    } else {
        const float inv = single ? (1.0f / kq_sum_v) : 1.0f;
#pragma unroll
        for (int c = 0; c < NTC_HALF; ++c) {
            const int d0 = 16 * (dh * NTC_HALF + c) + 2 * tid4;
            *(float2 *) (out + d0)     = make_float2(acc[c].x[o + 0] * inv, acc[c].x[o + 1] * inv);
            *(float2 *) (out + d0 + 8) = make_float2(acc[c].x[o + 4] * inv, acc[c].x[o + 5] * inv);
        }
    }
    if (!single && dh == 0 && tid4 == 0) {
        dst_meta[row_idx] = make_float2(kq_max_v, kq_sum_v);
    }
}

#endif // AMPERE_MMA_AVAILABLE && CP_ASYNC_AVAILABLE

template <int M_TILES, int NSTAGE, int LEAD = WIDE_LEAD, int MIN_CTAS = 1, bool rot = false, bool pv16 = false>
__launch_bounds__(WARP_SIZE * (2 * M_TILES + 1), MIN_CTAS)
static __global__ void flash_attn_ext_sj_kvarn_wide_verify(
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
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, nb03, ne10, ne12, ne13,
                     nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    constexpr int NCOMP  = 2 * M_TILES;
    constexpr int NWARPS = NCOMP + 1;
    constexpr int NTHR   = NWARPS * WARP_SIZE;
    static_assert(NSTAGE >= WIDE_NSTAGE_W2 && NSTAGE <= WIDE_NSTAGE && LEAD >= 1 && LEAD < NSTAGE, "bad ring parameters");
    static_assert(NSTAGE * STAGE_BYTES >= EXACT_BYTES && NSTAGE <= FLAG_BYTES / (int) sizeof(int), "bad ring sizing");

    extern __shared__ __align__(16) char smem[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int n_q    = int(ne01.z);
    const int z_KV   = blockIdx.z;
    const int head0  = z_KV * GQA_FIXED;
    const int npair  = GQA_FIXED * n_q;
    const bool is_loader = (warp == NCOMP);

    char   * ring            = smem;
    char   * rmeta           = ring + NSTAGE * STAGE_BYTES;
    int    * strip_mask_flag = (int *) (rmeta + 2 * RMETA_BYTES);
    float4 * kq_xchg_all     = (float4 *) ((char *) strip_mask_flag + FLAG_BYTES);
    uint4  * qp_all          = (uint4 *) ((char *) kq_xchg_all + M_TILES * XCHG_BYTES_MT);

    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE * STAGE_BYTES;

    // Minimal body-loop bounds from descriptor so fattn_sj_kvarn_ctx stays out of compute body registers.
    const int S       = sj_kvarn_desc[GGML_SJKVARN_DESC_S];
    const int B       = sj_kvarn_desc[GGML_SJKVARN_DESC_B];
    const int G       = sj_kvarn_desc[GGML_SJKVARN_DESC_G];
    const int G16     = G / 16;
    const int nsplit  = gridDim.y;
    const int split   = blockIdx.y;
    const int sb0     = S / 16;
    const int nbody   = B / 16 - sb0;
    const int s_lo    = sb0 + (int) (((int64_t) nbody * split) / nsplit);
    const int s_hi    = sb0 + (int) (((int64_t) nbody * (split + 1)) / nsplit);
    const int nstrips = s_hi - s_lo;

    const half * mask_h   = (const half *) mask;
    const int mask_stride = (int) ((size_t) nb31 / sizeof(half));

    T_C16 acc[NTC_HALF]; // 64 fp32 regs per compute warp
    float kq_max[2] = {-FLT_MAX / 2, -FLT_MAX / 2};
    float kq_sum[2] = {0.0f, 0.0f};

    const int gid   = lane >> 2;
    const int tid4  = lane & 3;
    const int mt    = warp >> 1;
    const int dh    = warp & 1;
    const int pair0 = 16 * mt + gid;
    const int pair1 = pair0 + 8;
    const bool v0   = pair0 < npair;
    const bool v1   = pair1 < npair;
    const int q0    = v0 ? pair0 / GQA_FIXED : 0;
    const int h0    = v0 ? pair0 % GQA_FIXED : 0;
    const int q1    = v1 ? pair1 / GQA_FIXED : 0;
    const int h1    = v1 ? pair1 % GQA_FIXED : 0;
    const int m_off0 = q0 * mask_stride;
    const int m_off1 = q1 * mask_stride;

    float4 * xchg_my    = kq_xchg_all + (mt * 2 + dh) * (2 * WARP_SIZE);
    float4 * xchg_other = kq_xchg_all + (mt * 2 + (dh ^ 1)) * (2 * WARP_SIZE);
    uint4  * qp_s       = qp_all + warp * (NTC_HALF * WARP_SIZE);

    auto softmax_update = [&](T_C16 & kq, float * ps_opt, float * pz_opt) -> T_AB {
        if constexpr (pv16) { GGML_UNUSED(ps_opt); }
        float mx0 = fmaxf(fmaxf(kq.x[0], kq.x[1]), fmaxf(kq.x[4], kq.x[5]));
        float mx1 = fmaxf(fmaxf(kq.x[2], kq.x[3]), fmaxf(kq.x[6], kq.x[7]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 1, WARP_SIZE));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 1, WARP_SIZE));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 2, WARP_SIZE));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 2, WARP_SIZE));
        const float nm0 = fmaxf(kq_max[0], mx0);
        const float nm1 = fmaxf(kq_max[1], mx1);
        const bool ch0 = nm0 != kq_max[0];
        const bool ch1 = nm1 != kq_max[1];
        if (__any_sync(0xFFFFFFFF, ch0 || ch1)) {
            const float sc0 = ch0 ? expf(kq_max[0] - nm0) : 1.0f;
            const float sc1 = ch1 ? expf(kq_max[1] - nm1) : 1.0f;
            kq_max[0] = nm0; kq_max[1] = nm1;
            kq_sum[0] *= sc0; kq_sum[1] *= sc1;
            if (pz_opt != nullptr) {
                if constexpr (!pv16) {
                    ps_opt[0] *= sc0; ps_opt[1] *= sc1;
                }
                pz_opt[0] *= sc0; pz_opt[1] *= sc1;
            }
#pragma unroll
            for (int c = 0; c < NTC_HALF; ++c) {
                acc[c].x[0] *= sc0; acc[c].x[1] *= sc0; acc[c].x[2] *= sc1; acc[c].x[3] *= sc1;
                acc[c].x[4] *= sc0; acc[c].x[5] *= sc0; acc[c].x[6] *= sc1; acc[c].x[7] *= sc1;
            }
        }
        kq.x[0] = expf(kq.x[0] - nm0); kq.x[1] = expf(kq.x[1] - nm0);
        kq.x[2] = expf(kq.x[2] - nm1); kq.x[3] = expf(kq.x[3] - nm1);
        kq.x[4] = expf(kq.x[4] - nm0); kq.x[5] = expf(kq.x[5] - nm0);
        kq.x[6] = expf(kq.x[6] - nm1); kq.x[7] = expf(kq.x[7] - nm1);
        kq_sum[0] += (kq.x[0] + kq.x[1]) + (kq.x[4] + kq.x[5]);
        kq_sum[1] += (kq.x[2] + kq.x[3]) + (kq.x[6] + kq.x[7]);
        T_AB P;
        if constexpr (!pv16) {
            P.x[0] = make_half2(kq.x[0], kq.x[1]); P.x[1] = make_half2(kq.x[2], kq.x[3]);
            P.x[2] = make_half2(kq.x[4], kq.x[5]); P.x[3] = make_half2(kq.x[6], kq.x[7]);
        } else if (pz_opt == nullptr) {
            P.x[0] = make_half2(kq.x[0], kq.x[1]); P.x[1] = make_half2(kq.x[2], kq.x[3]);
            P.x[2] = make_half2(kq.x[4], kq.x[5]); P.x[3] = make_half2(kq.x[6], kq.x[7]);
        }
        return P;
    };

    auto exchange_kq = [&](T_C16 & kq) {
        xchg_my[lane]             = make_float4(kq.x[0], kq.x[1], kq.x[2], kq.x[3]);
        xchg_my[WARP_SIZE + lane] = make_float4(kq.x[4], kq.x[5], kq.x[6], kq.x[7]);
        bar_sync(BAR_XCHG + mt, 2 * WARP_SIZE);
        const float4 o0 = xchg_other[lane];
        const float4 o1 = xchg_other[WARP_SIZE + lane];
        kq.x[0] += o0.x; kq.x[1] += o0.y; kq.x[2] += o0.z; kq.x[3] += o0.w;
        kq.x[4] += o1.x; kq.x[5] += o1.y; kq.x[6] += o1.z; kq.x[7] += o1.w;
        bar_sync(BAR_XCHG + mt, 2 * WARP_SIZE);
    };

    // Phase 1: Sealed body strips (dedicated loader warp + D-split compute warps).
    if (is_loader) {
        if (nstrips > 0) {
            const fattn_sj_kvarn_ctx kv_ld = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
            int p0i = 16 * s_lo;
            int gi  = (p0i - S) / G;
            int sli = ((p0i - S) - gi * G) / 16;
            int stage_i = 0;

            auto issue_strip = [&](const int g, const int sl, const int p0_strip, const int st, const bool with_meta) -> int {
                // Classify n_q <= 16 rows x 16 positions in one LDG.128 per lane (32 lanes = 16 rows x 2 halves).
                const int mr = lane >> 1;
                const int mh = lane & 1;
                bool az = true, an = true;
                if (mr < n_q) {
                    const uint4 mv = __ldg((const uint4 *) (mask_h + (size_t) mr * mask_stride + p0_strip + 8 * mh));
                    az = (((mv.x | mv.y | mv.z | mv.w) & 0x7FFF7FFFU) == 0U);
                    an = (mv.x == 0xFC00FC00U && mv.y == 0xFC00FC00U && mv.z == 0xFC00FC00U && mv.w == 0xFC00FC00U);
                }
                const bool all_ninf = __all_sync(0xFFFFFFFF, an);
                const bool all_zero = !all_ninf && __all_sync(0xFFFFFFFF, az);
                const char * rec = fattn_sj_kvarn_rec(kv_ld, g);
                if (with_meta) {
                    const uint32_t dst_m = rmeta_s + (g & 1) * RMETA_BYTES;
                    cp_async_cg_16<128>(dst_m + 16 * (lane     ),     rec + kv_ld.k_scale + 16 * (lane     ));
                    cp_async_cg_16<128>(dst_m + 16 * (lane + 32),     rec + kv_ld.k_scale + 16 * (lane + 32));
                    cp_async_cg_16<128>(dst_m + RMETA_VCH + 16 * lane, rec + kv_ld.v_ch    + 16 * lane);
                }
                if (!all_ninf) {
                    const char * ks = rec + sl * STRIP_BYTES;
                    const char * vs = ks + kv_ld.v_payload;
                    const uint32_t dst_s = ring_s + st * STAGE_BYTES;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int q = k * WARP_SIZE + lane;
                        cp_async_cg_16<128>(dst_s               + 16 * q, ks + 16 * q);
                        cp_async_cg_16<128>(dst_s + STRIP_BYTES + 16 * q, vs + 16 * q);
                    }
                    if (lane < 6) {
                        const int half_off = 16 * (lane & 1);
                        const char * src = lane < 2 ? rec + kv_ld.k_tok   + sl * 32 + half_off
                                         : lane < 4 ? rec + kv_ld.v_scale + sl * 32 + half_off
                                         :            rec + kv_ld.v_zero  + sl * 32 + half_off;
                        cp_async_cg_16<128>(dst_s + 2 * STRIP_BYTES + 16 * lane, src);
                    }
                }
                wide_cp_async_commit();
                return all_ninf ? 2 : (all_zero ? 1 : 0);
            };

#pragma unroll
            for (int i = 0; i < LEAD; ++i) {
                if (i < nstrips) {
                    const int mf = issue_strip(gi, sli, p0i, stage_i, i == 0 || sli == 0);
                    if (lane == 0) { strip_mask_flag[stage_i] = mf; }
                    p0i += 16;
                    if (++sli == G16) { sli = 0; ++gi; }
                    stage_i = (stage_i + 1 == NSTAGE) ? 0 : (stage_i + 1);
                } else {
                    wide_cp_async_commit();
                }
            }

            int stage_p = 0;
            for (int t = 0; t < nstrips; ++t) {
                const int s_iss = t + LEAD;
                if (s_iss < nstrips) {
                    if (s_iss >= NSTAGE) { bar_sync(BAR_EMPTY + stage_i, NTHR); }
                    const int mf = issue_strip(gi, sli, p0i, stage_i, sli == 0);
                    if (lane == 0) { strip_mask_flag[stage_i] = mf; }
                    p0i += 16;
                    if (++sli == G16) { sli = 0; ++gi; }
                    stage_i = (stage_i + 1 == NSTAGE) ? 0 : (stage_i + 1);
                } else {
                    wide_cp_async_commit();
                }
                wide_cp_async_wait_group<LEAD>();
                bar_arrive(BAR_FULL + stage_p, NTHR);
                stage_p = (stage_p + 1 == NSTAGE) ? 0 : (stage_p + 1);
            }
            wide_cp_async_wait_all();
        }
    } else if (nstrips > 0) {
        const uint32_t magic = 0x64006400U;
        float c_r[2] = {0.0f, 0.0f};
        float ps[2]  = {0.0f, 0.0f};
        float pz[2]  = {0.0f, 0.0f};
        if constexpr (pv16) { GGML_UNUSED(ps); }

        auto setup_body = [&](const char * rm) {
            const uint2 * ks2 = (const uint2 *) (rm            + 2 * tid4 * (D / 4)) + dh * NTC_HALF;
            const uint2 * kz2 = (const uint2 *) (rm + RMETA_KZ + 2 * tid4 * (D / 4)) + dh * NTC_HALF;
            const float * Qf0 = (const float *) (Q + (size_t) q0 * nb01 + (size_t) (head0 + h0) * nb02);
            const float * Qf1 = (const float *) (Q + (size_t) q1 * nb01 + (size_t) (head0 + h1) * nb02);
            float cr0 = 0.0f, cr1 = 0.0f;
#pragma unroll
            for (int c = 0; c < NTC_HALF; ++c) {
                const uint2 ks = ks2[c], kz = kz2[c];
                const half2  ks0 = fattn_sj_kvarn_u32_as_half2(ks.x), ks1 = fattn_sj_kvarn_u32_as_half2(ks.y);
                const float2 kz0 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.x));
                const float2 kz1 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.y));
                const int ch0 = 16 * (dh * NTC_HALF + c) + 2 * tid4;
                float2 f00, f01, f10, f11;
                load_q_scaled(Qf0, ch0, v0, scale, f00, f01);
                load_q_scaled(Qf1, ch0, v1, scale, f10, f11);
                qp_s[c * WARP_SIZE + lane] = make_uint4(
                    half2_as_u32(__hmul2(__floats2half2_rn(f00.x, f00.y), ks0)),
                    half2_as_u32(__hmul2(__floats2half2_rn(f10.x, f10.y), ks0)),
                    half2_as_u32(__hmul2(__floats2half2_rn(f01.x, f01.y), ks1)),
                    half2_as_u32(__hmul2(__floats2half2_rn(f11.x, f11.y), ks1)));
                cr0 += f00.x * kz0.x + f00.y * kz0.y + f01.x * kz1.x + f01.y * kz1.y;
                cr1 += f10.x * kz0.x + f10.y * kz0.y + f11.x * kz1.x + f11.y * kz1.y;
            }
            cr0 += __shfl_xor_sync(0xFFFFFFFF, cr0, 1, WARP_SIZE);
            cr1 += __shfl_xor_sync(0xFFFFFFFF, cr1, 1, WARP_SIZE);
            cr0 += __shfl_xor_sync(0xFFFFFFFF, cr0, 2, WARP_SIZE);
            cr1 += __shfl_xor_sync(0xFFFFFFFF, cr1, 2, WARP_SIZE);
            float * cr_my = (float *) xchg_my, * cr_other = (float *) xchg_other;
            if (tid4 == 0) { cr_my[gid] = cr0; cr_my[gid + 8] = cr1; }
            bar_sync(BAR_XCHG + mt, 2 * WARP_SIZE);
            c_r[0] = cr0 + cr_other[gid];
            c_r[1] = cr1 + cr_other[gid + 8];
            bar_sync(BAR_XCHG + mt, 2 * WARP_SIZE);
        };

        auto record_change = [&](const char * rec_old, const char * rec_new) {
            if (rec_old != nullptr) {
                if constexpr (pv16) {
                    // Centered V codes (q - 8 in [-8, +7], uniform s = 1): no 1024*ps bias and no 16x hi-channel scale.
                    float z0s = pz[0] + __shfl_xor_sync(0xFFFFFFFF, pz[0], 1, WARP_SIZE);
                    float z1s = pz[1] + __shfl_xor_sync(0xFFFFFFFF, pz[1], 1, WARP_SIZE);
                    z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, 2, WARP_SIZE);
                    z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, 2, WARP_SIZE);
#pragma unroll
                    for (int c = 0; c < NTC_HALF; ++c) {
                        acc[c].x[0] += z0s; acc[c].x[1] += z0s; acc[c].x[2] += z1s; acc[c].x[3] += z1s;
                        acc[c].x[4] += z0s; acc[c].x[5] += z0s; acc[c].x[6] += z1s; acc[c].x[7] += z1s;
                    }
                    pz[0] = 0.0f; pz[1] = 0.0f;
                } else {
                    float p0s = ps[0] + __shfl_xor_sync(0xFFFFFFFF, ps[0], 1, WARP_SIZE);
                    float p1s = ps[1] + __shfl_xor_sync(0xFFFFFFFF, ps[1], 1, WARP_SIZE);
                    float z0s = pz[0] + __shfl_xor_sync(0xFFFFFFFF, pz[0], 1, WARP_SIZE);
                    float z1s = pz[1] + __shfl_xor_sync(0xFFFFFFFF, pz[1], 1, WARP_SIZE);
                    p0s += __shfl_xor_sync(0xFFFFFFFF, p0s, 2, WARP_SIZE);
                    p1s += __shfl_xor_sync(0xFFFFFFFF, p1s, 2, WARP_SIZE);
                    z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, 2, WARP_SIZE);
                    z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, 2, WARP_SIZE);
                    const float lo0 = z0s - 1024.0f * p0s,         lo1 = z1s - 1024.0f * p1s;
                    const float hi0 = 16.0f * z0s - 1024.0f * p0s, hi1 = 16.0f * z1s - 1024.0f * p1s;
#pragma unroll
                    for (int c = 0; c < NTC_HALF; ++c) {
                        acc[c].x[0] += lo0; acc[c].x[1] += lo0; acc[c].x[2] += lo1; acc[c].x[3] += lo1;
                        acc[c].x[4] += hi0; acc[c].x[5] += hi0; acc[c].x[6] += hi1; acc[c].x[7] += hi1;
                    }
                    ps[0] = 0.0f; ps[1] = 0.0f; pz[0] = 0.0f; pz[1] = 0.0f;
                }
            }
            const uint32_t * vo0 = rec_old ? (const uint32_t *) (rec_old + RMETA_VCH + (2 * tid4    ) * 64) + dh * NTC_HALF : nullptr;
            const uint32_t * vo1 = rec_old ? (const uint32_t *) (rec_old + RMETA_VCH + (2 * tid4 + 1) * 64) + dh * NTC_HALF : nullptr;
            const uint32_t * vn0 = rec_new ? (const uint32_t *) (rec_new + RMETA_VCH + (2 * tid4    ) * 64) + dh * NTC_HALF : nullptr;
            const uint32_t * vn1 = rec_new ? (const uint32_t *) (rec_new + RMETA_VCH + (2 * tid4 + 1) * 64) + dh * NTC_HALF : nullptr;
#pragma unroll
            for (int c = 0; c < NTC_HALF; ++c) {
                float r0_lo = 1.0f, r0_hi = 1.0f, r1_lo = 1.0f, r1_hi = 1.0f;
                if (vo0 != nullptr) {
                    const float2 v0f = __half22float2(fattn_sj_kvarn_u32_as_half2(vo0[c]));
                    const float2 v1f = __half22float2(fattn_sj_kvarn_u32_as_half2(vo1[c]));
                    if constexpr (pv16) {
                        r0_lo = v0f.x; r0_hi = v0f.y; r1_lo = v1f.x; r1_hi = v1f.y;
                    } else {
                        r0_lo = v0f.x; r0_hi = 0.0625f * v0f.y; r1_lo = v1f.x; r1_hi = 0.0625f * v1f.y;
                    }
                }
                if (vn0 != nullptr) {
                    const float2 v0f = __half22float2(fattn_sj_kvarn_u32_as_half2(vn0[c]));
                    const float2 v1f = __half22float2(fattn_sj_kvarn_u32_as_half2(vn1[c]));
                    if constexpr (pv16) {
                        r0_lo = __fdividef(r0_lo, v0f.x); r0_hi = __fdividef(r0_hi, v0f.y);
                        r1_lo = __fdividef(r1_lo, v1f.x); r1_hi = __fdividef(r1_hi, v1f.y);
                    } else {
                        r0_lo = __fdividef(r0_lo, v0f.x); r0_hi = __fdividef(r0_hi, 0.0625f * v0f.y);
                        r1_lo = __fdividef(r1_lo, v1f.x); r1_hi = __fdividef(r1_hi, 0.0625f * v1f.y);
                    }
                }
                acc[c].x[0] *= r0_lo; acc[c].x[1] *= r1_lo; acc[c].x[2] *= r0_lo; acc[c].x[3] *= r1_lo;
                acc[c].x[4] *= r0_hi; acc[c].x[5] *= r1_hi; acc[c].x[6] *= r0_hi; acc[c].x[7] *= r1_hi;
            }
        };

        int p0c = 16 * s_lo;
        int gc  = (p0c - S) / G;
        int slc = ((p0c - S) - gc * G) / 16;
        int stage_c = 0;
        // cur_id: -2 = no body strip seen, -1 = flushed to true units, >= 0 = active record.
        int cur_id = -2;

        for (int t = 0; t < nstrips; ++t) {
            bar_sync(BAR_FULL + stage_c, NTHR);
            const int mflag = strip_mask_flag[stage_c];
            const int id    = gc;
            const char * rm = rmeta + (id & 1) * RMETA_BYTES;

            if (mflag == 2) {
                if (cur_id >= 0 && id != cur_id) {
                    record_change(rmeta + (cur_id & 1) * RMETA_BYTES, nullptr);
                    cur_id = -1;
                }
            } else {
                if (id != cur_id) {
                    if (cur_id >= 0) {
                        record_change(rmeta + (cur_id & 1) * RMETA_BYTES, rm);
                    } else if (cur_id == -1) {
                        record_change(nullptr, rm);
                    }
                    setup_body(rm);
                    cur_id = id;
                }

                const char * st = ring + stage_c * STAGE_BYTES;
                const uint32_t * kwp = (const uint32_t *) st + (dh * NTC_HALF) * WARP_SIZE + lane;
                const uint32_t * vwp = (const uint32_t *) (st + STRIP_BYTES) + (dh * NTC_HALF) * WARP_SIZE + lane;

                T_C16 kq;
#pragma unroll
                for (int c = 0; c < NTC_HALF; ++c) {
                    T_AB b_k;
                    decode_pairs(kwp[c * WARP_SIZE], magic, b_k.x);
                    mma(kq, load_qp_tile(qp_s, c, lane), b_k);
                }
                exchange_kq(kq);

                const half * ktok = (const half *) (st + META_KTOK);
                const float2 kt0 = __half22float2(*(const half2 *) (ktok + 2 * tid4));
                const float2 kt1 = __half22float2(*(const half2 *) (ktok + 2 * tid4 + 8));
                kq.x[0] = kt0.x * (kq.x[0] + c_r[0]); kq.x[1] = kt0.y * (kq.x[1] + c_r[0]);
                kq.x[2] = kt0.x * (kq.x[2] + c_r[1]); kq.x[3] = kt0.y * (kq.x[3] + c_r[1]);
                kq.x[4] = kt1.x * (kq.x[4] + c_r[0]); kq.x[5] = kt1.y * (kq.x[5] + c_r[0]);
                kq.x[6] = kt1.x * (kq.x[6] + c_r[1]); kq.x[7] = kt1.y * (kq.x[7] + c_r[1]);

                if (mflag == 0) {
                    add_mask_tile(kq, mask_h + m_off0 + p0c, mask_h + m_off1 + p0c, tid4);
                }

                if constexpr (pv16) {
                    (void) softmax_update(kq, nullptr, pz);

                    const half * vsh = (const half *) (st + META_VS);
                    const half * vzh = (const half *) (st + META_VZ);
                    const float2 vs0 = __half22float2(*(const half2 *) (vsh + 2 * tid4));
                    const float2 vs1 = __half22float2(*(const half2 *) (vsh + 2 * tid4 + 8));
                    const float2 vz0 = __half22float2(*(const half2 *) (vzh + 2 * tid4));
                    const float2 vz1 = __half22float2(*(const half2 *) (vzh + 2 * tid4 + 8));

                    // Fold +8 * Vscale[t] into Vzero[t] to compensate centered V codes (q - 8 in [-8, +7]).
                    const float vz0x = fmaf(8.0f, vs0.x, vz0.x), vz0y = fmaf(8.0f, vs0.y, vz0.y);
                    const float vz1x = fmaf(8.0f, vs1.x, vz1.x), vz1y = fmaf(8.0f, vs1.y, vz1.y);
                    pz[0] += (kq.x[0] * vz0x + kq.x[1] * vz0y) + (kq.x[4] * vz1x + kq.x[5] * vz1y);
                    pz[1] += (kq.x[2] * vz0x + kq.x[3] * vz0y) + (kq.x[6] * vz1x + kq.x[7] * vz1y);

                    // Per-row dynamic strip scale: normalize P' = P * Vscale so max |P_scaled| <= 256.0h.
                    // Bound: |sum_{t=0..15} P_scaled * (q - 8)| <= 16 * 256 * 8 = 32,768 < 65,504 (fp16 max).
                    kq.x[0] *= vs0.x; kq.x[1] *= vs0.y;
                    kq.x[2] *= vs0.x; kq.x[3] *= vs0.y;
                    kq.x[4] *= vs1.x; kq.x[5] *= vs1.y;
                    kq.x[6] *= vs1.x; kq.x[7] *= vs1.y;

                    float pm0 = fmaxf(fmaxf(fabsf(kq.x[0]), fabsf(kq.x[1])), fmaxf(fabsf(kq.x[4]), fabsf(kq.x[5])));
                    float pm1 = fmaxf(fmaxf(fabsf(kq.x[2]), fabsf(kq.x[3])), fmaxf(fabsf(kq.x[6]), fabsf(kq.x[7])));
                    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFF, pm0, 1, WARP_SIZE));
                    pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFF, pm1, 1, WARP_SIZE));
                    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFF, pm0, 2, WARP_SIZE));
                    pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFF, pm1, 2, WARP_SIZE));

                    const float inv0  = pm0 > 1e-30f ? __fdividef(256.0f, pm0) : 0.0f;
                    const float inv1  = pm1 > 1e-30f ? __fdividef(256.0f, pm1) : 0.0f;
                    const float pv_s0 = pm0 > 1e-30f ? pm0 * (1.0f / 256.0f) : 0.0f;
                    const float pv_s1 = pm1 > 1e-30f ? pm1 * (1.0f / 256.0f) : 0.0f;

                    T_AB P;
                    P.x[0] = __floats2half2_rn(kq.x[0] * inv0, kq.x[1] * inv0);
                    P.x[1] = __floats2half2_rn(kq.x[2] * inv1, kq.x[3] * inv1);
                    P.x[2] = __floats2half2_rn(kq.x[4] * inv0, kq.x[5] * inv0);
                    P.x[3] = __floats2half2_rn(kq.x[6] * inv1, kq.x[7] * inv1);

#pragma unroll
                    for (int c = 0; c < NTC_HALF; ++c) {
                        T_AB b_v;
                        fattn_sj_kvarn_stream::decode_pairs_c8(vwp[c * WARP_SIZE], magic, b_v.x);
                        T_AB dv;
                        mma(dv, P, b_v);
                        const float2 d0 = __half22float2(dv.x[0]);
                        acc[c].x[0] = fmaf(d0.x, pv_s0, acc[c].x[0]); acc[c].x[1] = fmaf(d0.y, pv_s0, acc[c].x[1]);
                        const float2 d1 = __half22float2(dv.x[1]);
                        acc[c].x[2] = fmaf(d1.x, pv_s1, acc[c].x[2]); acc[c].x[3] = fmaf(d1.y, pv_s1, acc[c].x[3]);
                        const float2 d2 = __half22float2(dv.x[2]);
                        acc[c].x[4] = fmaf(d2.x, pv_s0, acc[c].x[4]); acc[c].x[5] = fmaf(d2.y, pv_s0, acc[c].x[5]);
                        const float2 d3 = __half22float2(dv.x[3]);
                        acc[c].x[6] = fmaf(d3.x, pv_s1, acc[c].x[6]); acc[c].x[7] = fmaf(d3.y, pv_s1, acc[c].x[7]);
                    }
                } else {
                    T_AB P = softmax_update(kq, ps, pz);

                    const half * vsh = (const half *) (st + META_VS);
                    const half * vzh = (const half *) (st + META_VZ);
                    const half2 vs0 = *(const half2 *) (vsh + 2 * tid4);
                    const half2 vs1 = *(const half2 *) (vsh + 2 * tid4 + 8);
                    P.x[0] = __hmul2(P.x[0], vs0); P.x[1] = __hmul2(P.x[1], vs0);
                    P.x[2] = __hmul2(P.x[2], vs1); P.x[3] = __hmul2(P.x[3], vs1);

                    const float2 p0a = __half22float2(P.x[0]), p1a = __half22float2(P.x[1]);
                    const float2 p0b = __half22float2(P.x[2]), p1b = __half22float2(P.x[3]);
                    ps[0] += (p0a.x + p0a.y) + (p0b.x + p0b.y);
                    ps[1] += (p1a.x + p1a.y) + (p1b.x + p1b.y);

                    const float2 vz0 = __half22float2(*(const half2 *) (vzh + 2 * tid4));
                    const float2 vz1 = __half22float2(*(const half2 *) (vzh + 2 * tid4 + 8));
                    pz[0] += (kq.x[0] * vz0.x + kq.x[1] * vz0.y) + (kq.x[4] * vz1.x + kq.x[5] * vz1.y);
                    pz[1] += (kq.x[2] * vz0.x + kq.x[3] * vz0.y) + (kq.x[6] * vz1.x + kq.x[7] * vz1.y);

#pragma unroll
                    for (int c = 0; c < NTC_HALF; ++c) {
                        T_AB b_v;
                        raw_pairs(vwp[c * WARP_SIZE], magic, b_v.x);
                        mma(acc[c], P, b_v);
                    }
                }
            }

            if (t + NSTAGE < nstrips) { bar_arrive(BAR_EMPTY + stage_c, NTHR); }
            p0c += 16;
            if (++slc == G16) { slc = 0; ++gc; }
            stage_c = (stage_c + 1 == NSTAGE) ? 0 : (stage_c + 1);
        }

        if (cur_id >= 0) {
            record_change(rmeta + (cur_id & 1) * RMETA_BYTES, nullptr);
        }
    }

    __syncthreads(); // Body ring is free for exact sink/ring strips.

    // Phase 2: Exact strips (f16/ring sink + tq6_0/q8_0/f16 ring), round-robin across splits.
    const int n_kv_pad  = ne11;
    const int n_ex_sink = S / 16;
    const int far_end   = sj_kvarn_desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_end    = far_end > 0 ? min(n_kv_pad, max(B, 16 * ((far_end + 15) / 16))) : n_kv_pad;
    const int n_ex      = n_ex_sink + (ex_end - B) / 16;

    if (split < n_ex) {
        const fattn_sj_kvarn_ctx kv_ex = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, D, 4, 4, nb12, nb22);
        const char * Kh = K + (size_t) z_KV * nb12;
        const char * Vh = V + (size_t) z_KV * nb22;

        if (!is_loader) {
            const float * Qf0 = (const float *) (Q + (size_t) q0 * nb01 + (size_t) (head0 + h0) * nb02);
            const float * Qf1 = (const float *) (Q + (size_t) q1 * nb01 + (size_t) (head0 + h1) * nb02);
#pragma unroll
            for (int c = 0; c < NTC_HALF; ++c) {
                const int ch0 = 16 * (dh * NTC_HALF + c) + 2 * tid4;
                float2 f00, f01, f10, f11;
                load_q_scaled(Qf0, ch0, v0, scale, f00, f01);
                load_q_scaled(Qf1, ch0, v1, scale, f10, f11);
                qp_s[c * WARP_SIZE + lane] = make_uint4(
                    half2_as_u32(__floats2half2_rn(f00.x, f00.y)),
                    half2_as_u32(__floats2half2_rn(f10.x, f10.y)),
                    half2_as_u32(__floats2half2_rn(f01.x, f01.y)),
                    half2_as_u32(__floats2half2_rn(f11.x, f11.y)));
            }
        }

        static_assert((EXACT_BYTES / 16) % WARP_SIZE == 0, "exact strip staging must step by whole warps");
        auto issue_exact = [&](const char * rows, const size_t nb, const int type) {
            const float tq6_mag = type == GGML_TYPE_TQ6_0 ? TQ6_CENTROIDS[32 + lane] : 0.0f;
            for (int q = warp * WARP_SIZE + lane; q < EXACT_BYTES / 16; q += NTHR) {
                const int r = q / (EXACT_ROW_BYTES / 16);
                const int j = q % (EXACT_ROW_BYTES / 16);
                if (type != GGML_TYPE_F16) {
                    half2 * out = (half2 *) (ring + r * EXACT_ROW_BYTES + 16 * (j ^ (r & 7)));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r * nb, 4 * j + i, type, tq6_mag);
                    }
                } else {
                    cp_async_cg_16<0>(ring_s + r * EXACT_ROW_BYTES + 16 * (j ^ (r & 7)), rows + (size_t) r * nb + 16 * j);
                }
            }
            wide_cp_async_commit();
        };

        auto exact_word = [&](const int r, const int cp) -> uint32_t {
            return *(const uint32_t *) (ring + r * EXACT_ROW_BYTES + 16 * ((cp >> 2) ^ (r & 7)) + 4 * (cp & 3));
        };

        for (int e = split; e < n_ex; e += nsplit) {
            const int p0   = e < n_ex_sink ? 16 * e : B + 16 * (e - n_ex_sink);
            const int row0 = p0 < S ? p0 : S + (p0 - S) % kv_ex.cap;
            const bool f16_sink = p0 < S && kv_ex.sink_type == GGML_TYPE_F16;
            const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv_ex, nb11, row0, false) : Kh + (size_t) row0 * nb11;
            const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv_ex, nb21, row0, true)  : Vh + (size_t) row0 * nb21;

            issue_exact(Kr, f16_sink ? kv_ex.sink_stride : nb11, f16_sink ? GGML_TYPE_F16 : kv_ex.type_k);
            wide_cp_async_wait_all();
            __syncthreads();

            T_AB P;
            if (!is_loader) {
                T_C16 kq;
#pragma unroll
                for (int c = 0; c < NTC_HALF; ++c) {
                    const int c_abs = dh * NTC_HALF + c;
                    T_AB b_k;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int row = gid + 8 * (l & 1);
                        const int cp  = 8 * c_abs + 4 * (l >> 1) + tid4;
                        b_k.x[l] = fattn_sj_kvarn_u32_as_half2(exact_word(row, cp));
                    }
                    mma(kq, load_qp_tile(qp_s, c, lane), b_k);
                }
                exchange_kq(kq);
                add_mask_tile(kq, mask_h + m_off0 + p0, mask_h + m_off1 + p0, tid4);
                P = softmax_update(kq, nullptr, nullptr);
            }

            __syncthreads();
            issue_exact(Vr, f16_sink ? kv_ex.sink_stride : nb21, f16_sink ? GGML_TYPE_F16 : kv_ex.type_v);
            wide_cp_async_wait_all();
            __syncthreads();

            if (!is_loader) {
#pragma unroll
                for (int c = 0; c < NTC_HALF; ++c) {
                    const int c_abs = dh * NTC_HALF + c;
                    T_AB b_v;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int row = 8 * (l >> 1) + gid;
                        const int cp  = 8 * c_abs + 4 * (l & 1) + tid4;
                        b_v.x[l] = ggml_cuda_movmatrix(fattn_sj_kvarn_u32_as_half2(exact_word(row, cp)));
                    }
                    mma(acc[c], P, b_v);
                }
            }
            __syncthreads();
        }
    }

    if (is_loader) { return; }

    // Phase 3: Epilogue - reduce row sums across 4 lanes and store dst / dst_meta.
    kq_sum[0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[0], 1, WARP_SIZE);
    kq_sum[1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[1], 1, WARP_SIZE);
    kq_sum[0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[0], 2, WARP_SIZE);
    kq_sum[1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[1], 2, WARP_SIZE);

    const bool single = (gridDim.y == 1);
    if constexpr (rot) {
        // Fused H256/16 output rotation: single block normalizes and rotates in-kernel; multi-split rotates in flash_attn_combine_results.
        if (single) {
            const float inv0 = 1.0f / kq_sum[0];
            const float inv1 = 1.0f / kq_sum[1];
#pragma unroll
            for (int c = 0; c < NTC_HALF; ++c) {
                acc[c].x[0] *= inv0; acc[c].x[1] *= inv0; acc[c].x[2] *= inv1; acc[c].x[3] *= inv1;
                acc[c].x[4] *= inv0; acc[c].x[5] *= inv0; acc[c].x[6] *= inv1; acc[c].x[7] *= inv1;
            }
            rot256_acc_dsplit(acc, xchg_my, xchg_other, mt, dh, lane);
        }
    }
    if (v0) {
        const size_t row0 = (size_t) (q0 * ne02 + head0 + h0) * gridDim.y + blockIdx.y;
        store_out_pair<0, rot>(dst, dst_meta, acc, row0, kq_max[0], kq_sum[0], dh, tid4, single);
    }
    if (v1) {
        const size_t row1 = (size_t) (q1 * ne02 + head0 + h1) * gridDim.y + blockIdx.y;
        store_out_pair<1, rot>(dst, dst_meta, acc, row1, kq_max[1], kq_sum[1], dh, tid4, single);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                     ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
                     ne31, ne32, ne33, nb31, nb32, nb33, sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE && CP_ASYNC_AVAILABLE
}

// Host helpers and dispatch.

static bool wide_env_bool(const char * name, const bool default_val = false) {
    const char * e = getenv(name);
    return (e == nullptr || *e == '\0') ? default_val : atoi(e) != 0;
}

static bool wide_enabled() {
    static const bool on = wide_env_bool("GGML_SJKVARN_WIDE_VERIFY", false);
    return on;
}

static bool wide_log_enabled() {
    static const bool on = wide_env_bool("GGML_SJKVARN_WIDE_VERIFY_LOG", false);
    return on;
}

static bool wide_pv16_enabled() {
    static const bool on = wide_env_bool("GGML_SJKVARN_WIDE_VERIFY_PV16", false);
    return on;
}

static bool wide_append_enabled() {
    static const bool on = wide_enabled() && wide_env_bool("GGML_SJKVARN_WIDE_VERIFY_APPEND", false);
    return on;
}

static bool wide_fused_rot_separate() {
    static const bool sep = wide_env_bool("GGML_SJKVARN_FUSED_ROT_SEPARATE", false);
    return sep;
}

static int wide_min_nq() {
    static const int v = []() -> int {
        const char * e = getenv("GGML_SJKVARN_WIDE_VERIFY_MIN");
        if (e == nullptr || *e == '\0') {
            return MIN_NQ;
        }
        char * end = nullptr;
        const long parsed = strtol(e, &end, 10);
        if (end == e || *end != '\0' || parsed < MIN_NQ_W2 || parsed > MAX_NQ) {
            GGML_LOG_WARN("GGML_SJKVARN_WIDE_VERIFY_MIN: invalid value \"%s\" (expected %d..%d); using default %d\n",
                e, MIN_NQ_W2, MAX_NQ, MIN_NQ);
            return MIN_NQ;
        }
        return (int) parsed;
    }();
    return v;
}

template <int M_TILES, int NSTAGE = WIDE_NSTAGE, int LEAD = WIDE_LEAD, int MIN_CTAS = 1, bool rot = false, bool pv16 = false>
static fattn_kernel_t wide_kernel() {
    fattn_kernel_t kernel = flash_attn_ext_sj_kvarn_wide_verify<M_TILES, NSTAGE, LEAD, MIN_CTAS, rot, pv16>;
    const int id = ggml_cuda_get_device();
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {false};
    if (!initialized[id]) {
        const size_t limit = ggml_cuda_info().devices[id].smpbo;
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) limit));
        initialized[id] = true;
    }
    return kernel;
}

template <int M_TILES, int NSTAGE = WIDE_NSTAGE, int LEAD = WIDE_LEAD, int MIN_CTAS = 1, bool rot = false, bool pv16 = false>
static int wide_ctas_per_sm() {
    const int id = ggml_cuda_get_device();
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES];
    if (id >= 0 && id < GGML_CUDA_MAX_DEVICES) {
        const int v = cached[id].load(std::memory_order_relaxed);
        if (v != 0) { return v - 1; }
    }
    constexpr int NWARPS = 2 * M_TILES + 1;
    const size_t shared  = wide_shared_bytes(M_TILES, NSTAGE);
    int blocks = 0;
    if (shared <= ggml_cuda_info().devices[id].smpbo) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, wide_kernel<M_TILES, NSTAGE, LEAD, MIN_CTAS, rot, pv16>(), WARP_SIZE * NWARPS, shared));
    }
    if (id >= 0 && id < GGML_CUDA_MAX_DEVICES) {
        cached[id].store(blocks + 1, std::memory_order_relaxed);
    }
    return blocks;
}

static int wide_choose_parallel_blocks(const ggml_tensor * dst, const int ctas_per_sm) {
    const int nsm        = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int n_kv       = ggml_get_op_params_i32(dst, 6);
    const int ntiles_KV  = std::max(1, (n_kv + UNIT - 1) / UNIT);
    const int ntiles_dst = std::max(1, (int) (dst->src[1]->ne[2] * dst->src[0]->ne[3]));
    const int blocks_per_wave = std::max(1, nsm * std::max(1, ctas_per_sm));
    return std::min(std::max(1, blocks_per_wave / ntiles_dst), ntiles_KV);
}

template <int M_TILES, int NSTAGE = WIDE_NSTAGE, int LEAD = WIDE_LEAD, int MIN_CTAS = 1, bool rot = false, bool pv16 = false>
static void wide_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int NWARPS  = 2 * M_TILES + 1;
    fattn_kernel_t kernel = wide_kernel<M_TILES, NSTAGE, LEAD, MIN_CTAS, rot, pv16>();
    const size_t shared   = wide_shared_bytes(M_TILES, NSTAGE);
    const int ctas        = wide_ctas_per_sm<M_TILES, NSTAGE, LEAD, MIN_CTAS, rot, pv16>();
    GGML_ASSERT(ctas > 0);
    // Use plain build's occupancy for KV split sizing so fused rot and unfused rot walk identical splits (rot=2 bit-exact).
    const int ctas_pb     = rot ? wide_ctas_per_sm<M_TILES, NSTAGE, LEAD, MIN_CTAS, false, pv16>() : ctas;
    const int occ_pb      = std::max(1, ctas_pb > 0 ? ctas_pb : ctas);
    int pb                = wide_choose_parallel_blocks(dst, occ_pb);
    const int n_q         = (int) dst->src[0]->ne[1];
    const int n_kv        = ggml_get_op_params_i32(dst, 6);
    if (ggml_cuda_sj_wavefill_enabled()) {
        const int id         = ctx.device;
        const int nsm        = ggml_cuda_info().devices[id].nsm;
        const int ntiles_dst = std::max(1, (int) (dst->src[1]->ne[2] * dst->src[0]->ne[3]));
        const bool has_lse   = ggml_flash_attn_ext_get_lse(dst) != nullptr;
        const int pb_before  = has_lse ? std::max(pb, 2) : pb;
        const int pb_wf      = ggml_cuda_sj_wavefill_split(
            nsm, occ_pb, ntiles_dst, n_kv, UNIT,
            (int) dst->src[1]->ne[2], D, ggml_nrows(dst), ggml_cuda_info().devices[id].smpb,
            has_lse ? 2 : 1);
        const int pb_after   = has_lse ? std::max(pb_wf, 2) : pb_wf;
        if (pb_after != pb_before) {
            char kname[64];
            snprintf(kname, sizeof(kname), "sj_kvarn_wide_m%d_n%d_r%d", M_TILES, NSTAGE, (int) rot);
            const double wave_cap = (double) (nsm * occ_pb);
            ggml_cuda_sj_wavefill_log_once(
                kname, ntiles_dst, pb_before, pb_after,
                (double) (int64_t(ntiles_dst) * pb_before) / wave_cap,
                (double) (int64_t(ntiles_dst) * pb_after) / wave_cap);
        }
        pb = pb_wf;
    }

    static std::atomic<uint32_t> logged_w{0};
    const uint32_t bit = 1u << (n_q & 31);
    if (!(logged_w.fetch_or(bit) & bit) || wide_log_enabled()) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        GGML_LOG_WARN("GGML_SJKVARN_WIDE_VERIFY=1: wide verify on (%d rows) [M_tiles=%d warps=%d ctas=%d regs=%d local=%zuB smem=%zuB nstage=%d rot=%d pv16=%d pb=%d n_kv=%d]\n",
            n_q, M_TILES, NWARPS, ctas, attr.numRegs, attr.localSizeBytes, shared, NSTAGE, (int) rot, (int) pv16, pb, n_kv);
    }

    launch_fattn<D, MAX_NQ, NCOLS2>(
        ctx, dst, kernel, NWARPS, shared, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false, WARP_SIZE,
        nullptr, nullptr, pb);
}

template <bool rot, bool pv16 = false>
static void wide_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_q     = (int) dst->src[0]->ne[1];
    const int m_tiles = (GQA_FIXED * n_q + 15) / 16;
    switch (m_tiles) {
        case 3:  wide_launch<3, WIDE_NSTAGE_W2, WIDE_LEAD_W2, 2, rot, pv16>(ctx, dst); break;
        case 4:  wide_launch<4, WIDE_NSTAGE,    WIDE_LEAD,    1, rot, pv16>(ctx, dst); break;
        case 5:  wide_launch<5, WIDE_NSTAGE,    WIDE_LEAD,    1, rot, pv16>(ctx, dst); break;
        default: wide_launch<6, WIDE_NSTAGE,    WIDE_LEAD,    1, rot, pv16>(ctx, dst); break;
    }
}

static bool wide_mask_is_packed(const ggml_tensor * dst) {
    return dst->src[3] != nullptr && dst->src[3]->type == GGML_TYPE_I32;
}

static int64_t wide_mask_packed_width(const ggml_tensor * mask) {
    const ggml_tensor * src = mask->view_src ? mask->view_src : mask;
    const int64_t n = src->type == GGML_TYPE_I32 ? src->op_params[0] : 0;
    return n > 0 && n <= mask->ne[0]*32 ? n : mask->ne[0]*32;
}

static void wide_mask_f16_desc(const ggml_tensor * mask, ggml_tensor & m2) {
    m2 = *mask;
    m2.type      = GGML_TYPE_F16;
    m2.ne[0]     = wide_mask_packed_width(mask);
    m2.nb[0]     = sizeof(half);
    m2.nb[1]     = m2.nb[0]*m2.ne[0];
    m2.nb[2]     = m2.nb[1]*m2.ne[1];
    m2.nb[3]     = m2.nb[2]*m2.ne[2];
    m2.view_src  = nullptr;
    m2.view_offs = 0;
    m2.data      = nullptr;
}

static __global__ void k_wide_mask_expand(
        const char * src, half * dst, const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t i0 = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    const uint32_t w = ((const uint32_t *) (src + i1*nb1 + i2*nb2 + i3*nb3))[i0 >> 5];
    dst[((i3*ne2 + i2)*ne1 + i1)*ne0 + i0] = ((w >> (i0 & 31)) & 1u) ? __float2half(0.0f) : __float2half(-INFINITY);
}

static bool wide_verify_applies_impl(const ggml_tensor * dst, const int device, const bool plan_mode) {
    if (!wide_enabled() || dst == nullptr || dst->src[5] == nullptr || dst->src[6] == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) || ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_flash_attn_ext_get_lsa_block(dst) > 0 || ggml_get_op_params_i32(dst, 4) > 0 ||
            dst->src[4] != nullptr || dst->src[7] != nullptr || dst->src[8] != nullptr || dst->src[9] != nullptr ||
            ggml_cuda_fattn_sj_live_records != nullptr) {
        return false;
    }
    if ((dst->src[5]->buffer != nullptr &&
            ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(dst->src[5]->buffer))) ||
            ggml_cuda_qsa_strip_body(dst->src[5])) {
        return false;
    }
    static const bool walk_flags = wide_env_bool("GGML_SJKVARN_LIVE_RECORDS") ||
                                   wide_env_bool("GGML_SJKVARN_LIVE_STRIPS") ||
                                   wide_env_bool("GGML_SJKVARN_TILE_SKIP");
    if (walk_flags) {
        return false;
    }
    static const bool mu_split = wide_env_bool("GGML_SJKVARN_MU_SPLIT");
    if (mu_split && ggml_flash_attn_ext_get_row_groups(dst) != 0) {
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
    if (n_q < wide_min_nq() || n_q > MAX_NQ) {
        return false;
    }
    if (ggml_cuda_fattn_sj_kvarn_rot(dst) && !ggml_cuda_fattn_sj_kvarn_rot_q_aligned(Q)) {
        return false;
    }
    if (Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D ||
            Q->ne[2] != NH_FIXED || K->ne[2] != HKV_FIXED || V->ne[2] != HKV_FIXED ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            dst->ne[0] != D || dst->ne[1] != NH_FIXED || dst->ne[2] != n_q) {
        return false;
    }
    const auto ring_type_ok = [](const ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_TQ6_0;
    };
    if (!ring_type_ok(K->type) || !ring_type_ok(V->type)) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) ||
            mask->ne[1] < n_q || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    if (n_kv_pad <= 0 || n_kv_pad % FATTN_KQ_STRIDE != 0 || mask->ne[0] < n_kv_pad) {
        return false;
    }
    if ((!plan_mode && (((uintptr_t) mask->data) % 16 != 0 || ((uintptr_t) Q->data) % 8 != 0 || ((uintptr_t) dst->data) % 8 != 0)) ||
            mask->nb[1] % 16 != 0 || mask->nb[1] / sizeof(half) > (size_t) (INT32_MAX / MAX_NQ) ||
            Q->nb[1] % 16 != 0 || Q->nb[2] % 8 != 0) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (plan_mode) {
        return true;
    }

    const int dev = device >= 0 ? device : ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!ampere_mma_available(cc) || !cp_async_available(cc)) {
        return false;
    }
    const int m_tiles = (GQA_FIXED * (int) n_q + 15) / 16;
    const int nstage  = m_tiles == 3 ? WIDE_NSTAGE_W2 : WIDE_NSTAGE;
    return wide_shared_bytes(m_tiles, nstage) <= ggml_cuda_info().devices[dev].smpbo;
}

} // namespace fattn_sj_kvarn_wide

#endif // !GGML_USE_HIP && !GGML_USE_MUSA && FLASH_ATTN_AVAILABLE

bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    GGML_UNUSED(dst);
    return false;
#else
    return fattn_sj_kvarn_wide::wide_verify_applies_impl(dst, ggml_cuda_get_device(), false);
#endif
}

void ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("wide verify SJ-KVaRN is CUDA Ampere+ only");
#else
    using namespace fattn_sj_kvarn_wide;
    const bool pv16 = wide_pv16_enabled();
    if (ggml_cuda_fattn_sj_kvarn_rot(dst)) {
        // Rotate Q once into contiguous pool scratch (read-only __ldg in kernel); output rotation fuses into combine or epilogue.
        ggml_cuda_pool_alloc<float> q_rot(ctx.pool(), ggml_nelements(dst->src[0]));
        ggml_tensor q2;
        ggml_cuda_sj_kvarn_rot256_q_pass(ctx, dst->src[0], q_rot.ptr, &q2);
        ggml_tensor d2 = *dst;
        d2.src[0] = &q2;
        if (pv16) {
            wide_dispatch<true, true>(ctx, &d2);
        } else {
            wide_dispatch<true, false>(ctx, &d2);
        }
        return;
    }
    if (pv16) {
        wide_dispatch<false, true>(ctx, dst);
    } else {
        wide_dispatch<false, false>(ctx, dst);
    }
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_append_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    return false;
#else
    return fattn_sj_kvarn_wide::wide_append_enabled();
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_append_applies(const ggml_tensor * dst, const int device, const bool plan_mode) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    GGML_UNUSED_VARS(dst, device, plan_mode);
    return false;
#else
    using namespace fattn_sj_kvarn_wide;
    if (!wide_append_enabled() || wide_fused_rot_separate() || dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if (ggml_flash_attn_ext_is_inkrel(dst) || ggml_flash_attn_ext_is_inksj(dst) ||
            ggml_flash_attn_ext_is_ink_sj_d128(dst)) {
        return false;
    }
    if (!ggml_cuda_fattn_sj_kvarn_rot(dst)) {
        return false;
    }
    if (dst->src[1] == nullptr || dst->src[2] == nullptr ||
            dst->src[1]->type != GGML_TYPE_TQ6_0 || dst->src[2]->type != GGML_TYPE_TQ6_0) {
        return false;
    }
    if (wide_mask_is_packed(dst)) {
        const ggml_tensor * mask = dst->src[3];
        const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
        if (mask->nb[0] != sizeof(int32_t) || (mask->nb[1] & 3) != 0 ||
                (!plan_mode && (((uintptr_t) mask->data) & 3) != 0) ||
                mask->ne[1] > 65535 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
                n_kv_pad <= 0 || mask->ne[0]*32 < n_kv_pad) {
            return false;
        }
        ggml_tensor m16;
        wide_mask_f16_desc(mask, m16);
        ggml_tensor d16 = *dst;
        d16.src[3] = &m16;
        return wide_verify_applies_impl(&d16, device, plan_mode);
    }
    return wide_verify_applies_impl(dst, device, plan_mode);
#endif
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run_append(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * sk, ggml_tensor * sv) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(FLASH_ATTN_AVAILABLE)
    GGML_UNUSED_VARS(ctx, dst, sk, sv);
    return false;
#else
    using namespace fattn_sj_kvarn_wide;
    ggml_cuda_set_device(ctx.device);

    const ggml_tensor * Q = dst->src[0];
    ggml_cuda_pool_alloc<float> q_rot(ctx.pool(), ggml_nelements(Q));
    ggml_tensor q2;
    if (!ggml_cuda_kvstore_wide_q_launch(ctx, Q, q_rot.ptr, &q2, sk, sv)) {
        return false;
    }

    ggml_tensor d2 = *dst;
    d2.src[0] = &q2;

    const bool packed_mask = wide_mask_is_packed(dst);
    ggml_cuda_pool_alloc<half> mask_f16(ctx.pool());
    ggml_tensor m2;
    if (packed_mask) {
        const ggml_tensor * mask = dst->src[3];
        wide_mask_f16_desc(mask, m2);
        GGML_ASSERT(m2.ne[1] <= 65535 && m2.ne[2]*m2.ne[3] <= 65535);
        mask_f16.alloc(ggml_nelements(&m2));
        m2.data = mask_f16.ptr;
        const dim3 blocks((unsigned) ((m2.ne[0] + 255) / 256), (unsigned) m2.ne[1], (unsigned) (m2.ne[2]*m2.ne[3]));
        k_wide_mask_expand<<<blocks, 256, 0, ctx.stream()>>>((const char *) mask->data, mask_f16.ptr,
            m2.ne[0], m2.ne[1], m2.ne[2], mask->nb[1], mask->nb[2], mask->nb[3]);
        CUDA_CHECK(cudaGetLastError());
        d2.src[3] = &m2;
    }

    const int n_q = (int) Q->ne[1];
    static std::atomic<uint32_t> logged_app{0};
    const uint32_t bit = 1u << (n_q & 31);
    if (!(logged_app.fetch_or(bit) & bit) || wide_log_enabled()) {
        GGML_LOG_WARN("GGML_SJKVARN_WIDE_VERIFY_APPEND=1: fused KV append + Q rot on (%d rows) [i64=%d sink_k=%d sink_v=%d packed_mask=%d]\n",
            n_q, (int) (sk->src[1]->type == GGML_TYPE_I64),
            ggml_get_op_params_i32(sk, 2), ggml_get_op_params_i32(sv, 2), (int) packed_mask);
    }

    if (wide_pv16_enabled()) {
        wide_dispatch<true, true>(ctx, &d2);
    } else {
        wide_dispatch<true, false>(ctx, &d2);
    }
    return true;
#endif
}
