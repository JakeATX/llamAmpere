// FATTN-SJKVARN-GQA16H (clean-room): single-pass GQA-16-per-half (and packed basis128 GQA-32)
// streaming reader for SJ-KVaRN 4/4 head-pair KV caches on Ampere (SM 8.6).
//
// Each paired KV head holds two independent 128-channel heads (channels 0..127 and 128..255).
// Each warp processes 1 query row x 2 groups of 8 query heads (16 Q heads total) against ONE
// loaded/unpacked 128-channel K/V half-strip:
//   - 1.0x GDDR6X body read (instead of 2x with GQA-8 splits or 4x with unsplit GQA-32)
//   - 0 zero-half Tensor Core FLOPs (only the 8 real channel tiles per half are loaded/multiplied)
//   - 1x decode/unpack per K/V tile reused across both 8-head MMA groups (ILP=2)

#include "fattn-sjkvarn-gqa16h.cuh"
#include "fattn-sjkvarn-fast-split.cuh"
#include "fattn-sjkvarn-gqa16h-imma.cuh"
#include "fattn-sjkvarn-gqa16h-f16v.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "mma.cuh"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace fattn_sj_kvarn_gqa16h {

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
constexpr int RMETA_BYTES       = 6 * D;                   // 1536 B (kept full: lane-permuted layout)
constexpr int COL_STRIDE_H      = DH + 4;
constexpr int SLOT_FLOATS_H     = NG * (NCOLS2 * COL_STRIDE_H + 2 * NCOLS2);
constexpr size_t SLOT_BYTES_H   = SLOT_FLOATS_H * sizeof(float);
constexpr size_t Q_WARP_BYTES_H = NG * NTC_E * WARP_SIZE * sizeof(uint2); // 4096 B/warp (optional SMEM qp cache)
static_assert(2 * STRIP_BYTES + META_BYTES == GGML_LSA_STRIP_HEAD_BYTES && RMETA_BYTES == GGML_QSA_META_HEAD_BYTES,
              "SPARSE reads resident strip slots and card meta with the stage and RMETA byte images");

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;
typedef tile<16, 4, half2> T_CH;

static __host__ __device__ __forceinline__ constexpr size_t split_bytes_h(const int nstage) {
    const size_t body = (size_t) nstage * STAGE_BYTES_H + 2 * RMETA_BYTES;
    return body > (size_t) (2 * EXACT_BYTES_H) ? body : (size_t) (2 * EXACT_BYTES_H);
}

static __host__ __device__ __forceinline__ size_t shared_bytes_h(const int NT, const int KW, const int nstage, const bool q_smem) {
    const size_t ring = (size_t) KW * split_bytes_h(nstage);
    const size_t comb = KW > 1 ? (size_t) NT * (KW / 2) * SLOT_BYTES_H : 0;
    const size_t base = ring > comb ? ring : comb;
    return q_smem ? (base + (size_t) NT * KW * Q_WARP_BYTES_H) : base;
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

// HALF_PARAM:
//   -1 = packed GQA-32 basis128 node (grid.z = ne12 * 2; blockIdx.z & 1 picks half 0 or 1)
//    0 = split GQA-16 node for half 0 (channels 0..127)
//    1 = split GQA-16 node for half 1 (channels 128..255)
// SPARSE (GGML_SJKVARN_GQA16H_SPARSE=1): KV_max carries the LSA live-record list of the stream launcher
// (sj_live_record_list: [0] = count, then g | live-strip mask << 24 per record), and the body walk visits only the live
// strips of the live records. A dead strip adds exactly zero, so the result is the dense masked one. Resident strips
// (LLAMA_LSA_RESIDENT, kv.strip_map) are read from their card slot or stage, the rest from the pinned master.
template <int NT, int KW, int NSTAGE, int fast_mode, int HALF_PARAM, bool Q_SMEM, bool SPARSE = false>
__launch_bounds__(WARP_SIZE * NT * KW, (Q_SMEM && NT <= 8) ? 2 : 1)
static __global__ void flash_attn_ext_sj_kvarn_gqa16h(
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
#if defined(FLASH_ATTN_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    GGML_UNUSED_VARS(sinks, KV_max, KV_rows, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne01, ne03, nb03,
                     ne10, ne12, ne13, nb13, nb23, ne31, ne32, ne33, nb32, nb33);

    constexpr bool use_raw_k = (fast_mode == 1 || fast_mode == 2);
    constexpr bool use_f16_k = (fast_mode == 3);
    constexpr bool use_f16_v = (fast_mode == 2 || fast_mode == 3);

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
    // SPARSE: live[-1] = stride between the KV heads' lists, list[-2..-4] = LSA selection bits (offset, log2 block, count)
    const int * live   = SPARSE ? KV_max + z_KV * KV_max[-1] : nullptr;
    const int   n_live = SPARSE ? live[0] : 0;
    const uint32_t * selb = nullptr;
    int sel_sh = 0, sel_nbs = 0;
    if constexpr (SPARSE) {
        if (KV_max[-2] > 0) {
            selb    = (const uint32_t *) (KV_max + KV_max[-2]);
            sel_sh  = KV_max[-3];
            sel_nbs = KV_max[-4];
        }
    }
    const int sb0    = SPARSE ? 0 : kv.S / 16;
    const int sb1    = SPARSE ? n_live * G16 : kv.B / 16;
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

    // SPARSE: a GGML_LSA_MASK_SEL entry is visible iff its LSA block is selected (as sj_lsa_mask_value in the stream kernel)
    auto mask_at = [&](const int p) -> float {
        const float m = __half2float(mrow_h[p]);
        if constexpr (SPARSE) {
            if (selb != nullptr && m == GGML_LSA_MASK_SEL) {
                const int b = p >> sel_sh;
                return b < sel_nbs && ((selb[b >> 5] >> (b & 31)) & 1u) ? 0.0f : -INFINITY;
            }
        }
        return m;
    };

    constexpr size_t SPLIT_B = split_bytes_h(NSTAGE);
    char * ring  = smem + (size_t) kw * SPLIT_B;
    char * rmeta = ring + NSTAGE * STAGE_BYTES_H;
    const uint32_t ring_s  = ggml_cuda_cvta_generic_to_shared(ring);
    const uint32_t rmeta_s = ring_s + NSTAGE * STAGE_BYTES_H;

    // Optional SMEM cache for scaled Q fragments (qp[g][c]) to cut register count <= 128 -> 2 CTAs/SM.
    const size_t comb_b = KW > 1 ? (size_t) NT * (KW / 2) * SLOT_BYTES_H : 0;
    const size_t sq_base_b = ((size_t) KW * SPLIT_B > comb_b) ? ((size_t) KW * SPLIT_B) : comb_b;
    uint2 * const sQ_w = Q_SMEM ? reinterpret_cast<uint2 *>(smem + sq_base_b + (size_t) warp * Q_WARP_BYTES_H) : nullptr;
    GGML_UNUSED(sQ_w);

    auto sync_split = [&]() {
        if constexpr (NT == 1) {
            __syncwarp();
        } else {
            split_sync(1 + kw, NTHR_S);
        }
    };

    const uint32_t magic = 0x64006400U;

    T_B   qp_reg[Q_SMEM ? 1 : NG][Q_SMEM ? 1 : NTC_E];
    T_C   acc[NG][NTC_E];
    float c_r[NG][2]    = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float c_r_hi[NG][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float kq_max[NG][2] = {{-FLT_MAX / 2, -FLT_MAX / 2}, {-FLT_MAX / 2, -FLT_MAX / 2}};
    float kq_sum[NG][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float ps[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float pz[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    auto get_qp = [&](const int g, const int c) -> T_B {
        if constexpr (Q_SMEM) {
            const uint2 u = sQ_w[(g * NTC_E + c) * WARP_SIZE + lane];
            T_B b;
            b.x[0] = fattn_sj_kvarn_u32_as_half2(u.x);
            b.x[1] = fattn_sj_kvarn_u32_as_half2(u.y);
            return b;
        } else {
            return qp_reg[g][c];
        }
    };

    auto store_qp = [&](const int g, const int c, const half2 qp0, const half2 qp1) {
        if constexpr (Q_SMEM) {
            sQ_w[(g * NTC_E + c) * WARP_SIZE + lane] = make_uint2(
                *reinterpret_cast<const uint32_t *>(&qp0),
                *reinterpret_cast<const uint32_t *>(&qp1));
        } else {
            qp_reg[g][c].x[0] = qp0;
            qp_reg[g][c].x[1] = qp1;
        }
    };

    auto load_q = [&](const int g, const int c, float2 & q0, float2 & q1) {
        const float * Qf = (g == 0) ? Qf0 : Qf1;
        const int ch = 16 * (CT0 + c) + 2 * (lane & 3);
        q0 = *(const float2 *) (Qf + ch);
        q1 = *(const float2 *) (Qf + ch + 8);
        q0.x *= scale; q0.y *= scale; q1.x *= scale; q1.y *= scale;
    };

    auto setup_body = [&](const char * rm) {
        const uint2 * ks2 = (const uint2 *) (rm            + 2 * (lane & 3) * (D / 4));
        const uint2 * kz2 = (const uint2 *) (rm + RMETA_KZ + 2 * (lane & 3) * (D / 4));
        float cr[NG] = {0.0f, 0.0f};
        float qs[NG] = {0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            const uint2 ks = ks2[CT0 + c];
            const uint2 kz = kz2[CT0 + c];
            const half2 ks0 = fattn_sj_kvarn_u32_as_half2(ks.x);
            const half2 ks1 = fattn_sj_kvarn_u32_as_half2(ks.y);
            const float2 kz0 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.x));
            const float2 kz1 = __half22float2(fattn_sj_kvarn_u32_as_half2(kz.y));
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float2 q0, q1;
                load_q(g, c, q0, q1);
                const half2 hq0 = __floats2half2_rn(q0.x, q0.y);
                const half2 hq1 = __floats2half2_rn(q1.x, q1.y);
                const half2 qp0 = __hmul2(hq0, ks0);
                const half2 qp1 = __hmul2(hq1, ks1);
                store_qp(g, c, qp0, qp1);
                cr[g] += q0.x * kz0.x + q0.y * kz0.y + q1.x * kz1.x + q1.y * kz1.y;
                if constexpr (use_raw_k) {
                    const float2 fq0 = __half22float2(qp0);
                    const float2 fq1 = __half22float2(qp1);
                    qs[g] += fq0.x + fq0.y + fq1.x + fq1.y;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            cr[g] += __shfl_xor_sync(0xFFFFFFFF, cr[g], 1, WARP_SIZE);
            cr[g] += __shfl_xor_sync(0xFFFFFFFF, cr[g], 2, WARP_SIZE);
            if constexpr (use_raw_k) {
                qs[g] += __shfl_xor_sync(0xFFFFFFFF, qs[g], 1, WARP_SIZE);
                qs[g] += __shfl_xor_sync(0xFFFFFFFF, qs[g], 2, WARP_SIZE);
                const float cr_lo = cr[g] - 1024.0f * qs[g];
                const float cr_hi = 16.0f * cr[g] - 1024.0f * qs[g];
                c_r[g][0]    = __shfl_sync(0xFFFFFFFF, cr_lo, 8 * (lane & 3),     WARP_SIZE);
                c_r[g][1]    = __shfl_sync(0xFFFFFFFF, cr_lo, 8 * (lane & 3) + 4, WARP_SIZE);
                c_r_hi[g][0] = __shfl_sync(0xFFFFFFFF, cr_hi, 8 * (lane & 3),     WARP_SIZE);
                c_r_hi[g][1] = __shfl_sync(0xFFFFFFFF, cr_hi, 8 * (lane & 3) + 4, WARP_SIZE);
            } else {
                c_r[g][0] = __shfl_sync(0xFFFFFFFF, cr[g], 8 * (lane & 3),     WARP_SIZE);
                c_r[g][1] = __shfl_sync(0xFFFFFFFF, cr[g], 8 * (lane & 3) + 4, WARP_SIZE);
            }
        }
    };

    auto setup_exact = [&]() {
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float2 q0, q1;
                load_q(g, c, q0, q1);
                store_qp(g, c, __floats2half2_rn(q0.x, q0.y), __floats2half2_rn(q1.x, q1.y));
            }
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            c_r[g][0] = 0.0f;
            c_r[g][1] = 0.0f;
        }
    };

    auto record_change = [&](const char * rec_old, const char * rec_new, const bool has_new) {
        const uint32_t * vo = (const uint32_t *) (rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
        const uint32_t * vn = has_new ? (const uint32_t *) (rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
        float r_lo[NTC_E], r_hi[NTC_E];
#pragma unroll
        for (int c = 0; c < NTC_E; ++c) {
            const float2 o = __half22float2(fattn_sj_kvarn_u32_as_half2(vo[CT0 + c]));
            if (has_new) {
                const float2 n = __half22float2(fattn_sj_kvarn_u32_as_half2(vn[CT0 + c]));
                r_lo[c] = __fdividef(o.x, n.x);
                r_hi[c] = __fdividef(o.y, n.y);
            } else {
                r_lo[c] = o.x;
                r_hi[c] = use_f16_v ? o.y : 0.0625f * o.y;
            }
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float z0s = pz[g][0] + __shfl_xor_sync(0xFFFFFFFF, pz[g][0], 4, WARP_SIZE);
            float z1s = pz[g][1] + __shfl_xor_sync(0xFFFFFFFF, pz[g][1], 4, WARP_SIZE);
#pragma unroll
            for (int off = 8; off < WARP_SIZE; off <<= 1) {
                z0s += __shfl_xor_sync(0xFFFFFFFF, z0s, off, WARP_SIZE);
                z1s += __shfl_xor_sync(0xFFFFFFFF, z1s, off, WARP_SIZE);
            }
            if constexpr (!use_f16_v) {
                float p0s = ps[g][0] + __shfl_xor_sync(0xFFFFFFFF, ps[g][0], 4, WARP_SIZE);
                float p1s = ps[g][1] + __shfl_xor_sync(0xFFFFFFFF, ps[g][1], 4, WARP_SIZE);
#pragma unroll
                for (int off = 8; off < WARP_SIZE; off <<= 1) {
                    p0s += __shfl_xor_sync(0xFFFFFFFF, p0s, off, WARP_SIZE);
                    p1s += __shfl_xor_sync(0xFFFFFFFF, p1s, off, WARP_SIZE);
                }
                const float lo0 = z0s - 1024.0f * p0s,        lo1 = z1s - 1024.0f * p1s;
                const float hi0 = 16.0f * z0s - 1024.0f * p0s, hi1 = 16.0f * z1s - 1024.0f * p1s;
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    acc[g][c].x[0] = (acc[g][c].x[0] + lo0) * r_lo[c];
                    acc[g][c].x[1] = (acc[g][c].x[1] + lo1) * r_lo[c];
                    acc[g][c].x[2] = (acc[g][c].x[2] + hi0) * r_hi[c];
                    acc[g][c].x[3] = (acc[g][c].x[3] + hi1) * r_hi[c];
                }
                ps[g][0] = 0.0f; ps[g][1] = 0.0f;
            } else {
#pragma unroll
                for (int c = 0; c < NTC_E; ++c) {
                    acc[g][c].x[0] = (acc[g][c].x[0] + z0s) * r_lo[c];
                    acc[g][c].x[1] = (acc[g][c].x[1] + z1s) * r_lo[c];
                    acc[g][c].x[2] = (acc[g][c].x[2] + z0s) * r_hi[c];
                    acc[g][c].x[3] = (acc[g][c].x[3] + z1s) * r_hi[c];
                }
            }
            pz[g][0] = 0.0f; pz[g][1] = 0.0f;
        }
    };

    auto softmax = [&](const int g, T_C & kq) -> T_B {
        float mx0 = fmaxf(kq.x[0], kq.x[2]);
        float mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
        for (int off = 4; off < WARP_SIZE; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, off, WARP_SIZE));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, off, WARP_SIZE));
        }
        const float nm0 = fmaxf(kq_max[g][0], mx0);
        const float nm1 = fmaxf(kq_max[g][1], mx1);
        const bool changed = nm0 != kq_max[g][0] || nm1 != kq_max[g][1];
        if (__any_sync(0xFFFFFFFF, changed)) {
            const float sc0 = __expf(kq_max[g][0] - nm0);
            const float sc1 = __expf(kq_max[g][1] - nm1);
            kq_max[g][0] = nm0;
            kq_max[g][1] = nm1;
            kq_sum[g][0] *= sc0;
            kq_sum[g][1] *= sc1;
            if constexpr (!use_f16_v) {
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
        constexpr int XCH = EXACT_ROW_BYTES_H / 16; // 16 chunks/row/half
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

    // one body strip staged at st, positions p0c .. p0c + 15: K MMA, online softmax, V MMA
    auto consume_strip = [&](const char * st, const int p0c) {
        const uint32_t * kwp = (const uint32_t *) st + lane;
        const uint32_t * vwp = (const uint32_t *) (st + HALF_STRIP_BYTES) + lane;

        // Prefetch mask before K MMA to hide global latency.
        const float mk0 = mask_at(p0c + (lane >> 2));
        const float mk1 = mask_at(p0c + (lane >> 2) + 8);

        T_C kq[NG];
        if constexpr (use_f16_k) {
            T_CH kqh[NG];
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
                decode_pairs(kwp[c * WARP_SIZE], magic, a.x);
                mma(kqh[0], a, get_qp(0, c));
                mma(kqh[1], a, get_qp(1, c));
            }
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const float2 f0 = __half22float2(kqh[g].x[0]);
                const float2 f1 = __half22float2(kqh[g].x[1]);
                kq[g].x[0] = f0.x; kq[g].x[1] = f0.y; kq[g].x[2] = f1.x; kq[g].x[3] = f1.y;
            }
        } else {
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
                raw_pairs(kwp[c * WARP_SIZE], magic, a.x);
                mma(kq[0], a, get_qp(0, c));
                mma(kq[1], a, get_qp(1, c));
            }
        }

        const half * ktok = (const half *) (st + META_KTOK);
        const half * vsh  = (const half *) (st + META_VS);
        const half * vzh  = (const half *) (st + META_VZ);
        const float tok0  = __half2float(ktok[lane >> 2]);
        const float tok1  = __half2float(ktok[(lane >> 2) + 8]);
        const float tok1_s = 0.0625f * tok1;

        const half2 vs_b0 = *(const half2 *) (vsh + 2 * (lane & 3));
        const half2 vs_b1 = *(const half2 *) (vsh + 2 * (lane & 3) + 8);
        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
        const half2 vs_c  = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);

        T_B P[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            if constexpr (use_raw_k) {
                kq[g].x[0] = tok0   * (kq[g].x[0] + c_r[g][0])    + mk0;
                kq[g].x[1] = tok0   * (kq[g].x[1] + c_r[g][1])    + mk0;
                kq[g].x[2] = tok1_s * (kq[g].x[2] + c_r_hi[g][0]) + mk1;
                kq[g].x[3] = tok1_s * (kq[g].x[3] + c_r_hi[g][1]) + mk1;
            } else {
                kq[g].x[0] = tok0 * (kq[g].x[0] + c_r[g][0]) + mk0;
                kq[g].x[1] = tok0 * (kq[g].x[1] + c_r[g][1]) + mk0;
                kq[g].x[2] = tok1 * (kq[g].x[2] + c_r[g][0]) + mk1;
                kq[g].x[3] = tok1 * (kq[g].x[3] + c_r[g][1]) + mk1;
            }
            P[g] = softmax(g, kq[g]);
            P[g].x[0] = __hmul2(P[g].x[0], vs_b0);
            P[g].x[1] = __hmul2(P[g].x[1], vs_b1);
            pz[g][0] += kq[g].x[0] * vz_c.x + kq[g].x[2] * vz_c.y;
            pz[g][1] += kq[g].x[1] * vz_c.x + kq[g].x[3] * vz_c.y;
            if constexpr (!use_f16_v) {
                const float2 pe0 = __half22float2(__hmul2(make_half2(kq[g].x[0], kq[g].x[2]), vs_c));
                const float2 pe1 = __half22float2(__hmul2(make_half2(kq[g].x[1], kq[g].x[3]), vs_c));
                ps[g][0] += pe0.x + pe0.y;
                ps[g][1] += pe1.x + pe1.y;
            }
        }

        if constexpr (!use_f16_v) {
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
                raw_pairs(vwp[c * WARP_SIZE], magic, a.x);
                mma(acc[0][c], a, P[0]);
                mma(acc[1][c], a, P[1]);
            }
        } else {
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                T_A a;
                decode_pairs(vwp[c * WARP_SIZE], magic, a.x);
                T_CH dv0, dv1;
                mma(dv0, a, P[0]);
                mma(dv1, a, P[1]);
                const float2 d00 = __half22float2(dv0.x[0]);
                const float2 d01 = __half22float2(dv0.x[1]);
                acc[0][c].x[0] += d00.x; acc[0][c].x[1] += d00.y;
                acc[0][c].x[2] += d01.x; acc[0][c].x[3] += d01.y;
                const float2 d10 = __half22float2(dv1.x[0]);
                const float2 d11 = __half22float2(dv1.x[1]);
                acc[1][c].x[0] += d10.x; acc[1][c].x[1] += d10.y;
                acc[1][c].x[2] += d11.x; acc[1][c].x[3] += d11.y;
            }
        }
    };

    if constexpr (!SPARSE) {
        int gi = 0, sli = 0;
        if (s_lo < s_hi) {
            const int off0 = 16 * s_lo - kv.S;
            gi  = off0 / kv.G;
            sli = (off0 - gi * kv.G) / 16;
        }
        int gc = gi, slc = sli;
        int stage_i = 0, stage_c = 0;

        // 1-barrier ring for NSTAGE == 3 (race-free for G >= 48 / G16 >= 3).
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

            consume_strip(ring + stage_c * STAGE_BYTES_H, kv.S + gc * kv.G + slc * 16);

            if constexpr (!single_bar) {
                sync_split();
            } else if (G16 < 3) {
                sync_split();
            }
            if (++slc == G16) { slc = 0; ++gc; }
            stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
        }
    } else {
        // Live-strip walk over the virtual strips [s_lo, s_hi) of the live list: strip s = o * G16 + sl of live record o.
        // A record's mask holds 8 strip bits, so strips 8+ of a record with G > 128 are always walked.
        auto sp_live = [&](const uint32_t e, const int sl) -> bool {
            return sl >= 8 || ((e >> (24 + sl)) & 1u);
        };
        auto sp_next = [&](int & s, int & o, int & sl, uint32_t & e) {
            do {
                ++s;
                if (++sl == G16) {
                    sl = 0;
                    ++o;
                    e = s < s_hi ? (uint32_t) live[1 + o] : 0u;
                }
            } while (s < s_hi && !sp_live(e, sl));
        };

        // Stage one half strip of record g, strip sl (and the record vectors into rmeta slot mslot when mslot >= 0), from
        // its resident slot or stage when it has one, else from the master (same byte images, see qsa-resident-clock.cuh).
        auto issue_sparse = [&](const int g, const int sl, const int stage, const int mslot) {
            const char * rec = fattn_sj_kvarn_rec(kv, g);
            const char * meta_card = nullptr;
            const char * slot_card = nullptr;
            if (kv.strip_map != nullptr) {
                const ggml_cuda_qsa_clock_map & smap = *kv.strip_map;
                const int record = kv.table ? kv.table[g] : g;
                meta_card = smap.meta + ((size_t) record * smap.heads + kv.resident_head) * GGML_QSA_META_HEAD_BYTES;
                const int slot = smap.table[record * (128 / GGML_LSA_STRIP_CELLS) + sl];
                if (slot >= 0) {
                    slot_card = smap.card + ((size_t) slot * smap.heads + kv.resident_head) * GGML_LSA_STRIP_HEAD_BYTES;
                } else if (slot <= -3 && smap.stage != nullptr) {
                    slot_card = smap.stage + ((size_t) (-3 - slot) * smap.heads + kv.resident_head) * GGML_LSA_STRIP_HEAD_BYTES;
                }
            }
            const char * ks = slot_card ? slot_card + CT0 * 128               : rec + sl * STRIP_BYTES + CT0 * 128;
            const char * vs = slot_card ? slot_card + STRIP_BYTES + CT0 * 128 : rec + sl * STRIP_BYTES + kv.v_payload + CT0 * 128;
            const uint32_t dst_s = ring_s + stage * STAGE_BYTES_H;
            if (mslot >= 0) {
                const uint32_t dst_m = rmeta_s + mslot * RMETA_BYTES;
                for (int q = tid_s; q < RMETA_BYTES / 16; q += NTHR_S) {
                    const char * src = meta_card ? meta_card + 16 * q :
                        q < RMETA_VCH / 16 ? rec + kv.k_scale + 16 * q : rec + kv.v_ch + 16 * (q - RMETA_VCH / 16);
                    cp_async_cg_16<0>(dst_m + 16 * q, src);
                }
            }
            for (int q = tid_s; q < 2 * HCH; q += NTHR_S) {
                const int which = q >= HCH;
                const int off   = q - which * HCH;
                cp_async_cg_16<0>(dst_s + which * HALF_STRIP_BYTES + 16 * off, (which ? vs : ks) + 16 * off);
            }
            if (tid_s < 6) {
                const int m        = tid_s >> 1; // ktok, vscale, vzero
                const int half_off = 16 * (tid_s & 1);
                const char * src = slot_card ? slot_card + 2 * STRIP_BYTES + 32 * m + half_off
                                 : (m == 0 ? rec + kv.k_tok : m == 1 ? rec + kv.v_scale : rec + kv.v_zero) + sl * 32 + half_off;
                cp_async_cg_16<0>(dst_s + 2 * HALF_STRIP_BYTES + 16 * tid_s, src);
            }
            cp_async_commit();
        };

        int si = s_lo, oi = 0, sli = 0;
        uint32_t ei = 0;
        if (s_lo < s_hi) {
            oi  = s_lo / G16;
            sli = s_lo - oi * G16;
            ei  = (uint32_t) live[1 + oi];
            if (!sp_live(ei, sli)) {
                sp_next(si, oi, sli, ei);
            }
        }
        int sc = si, oc = oi, slc = sli;
        uint32_t ec = ei;
        int stage_i = 0, stage_c = 0;

        // rmeta slots flip once per record in walk order on both cursors (a record may have a single live strip, so
        // the slot is never derived from g or o). One strip of issue lead: strip s + 1 is issued after the record change
        // of strip s, and a record change is followed by a barrier, so the slot the next record's vectors overwrite is
        // no longer read by any warp of the split.
        int islot = 1, iprev = -1, cslot = 1;
        auto issue_next = [&]() {
            const bool new_rec = oi != iprev;
            if (new_rec) {
                islot ^= 1;
                iprev  = oi;
            }
            issue_sparse((int) (ei & 0xFFFFFFu), sli, stage_i, new_rec ? islot : -1);
            stage_i = stage_i + 1 == NSTAGE ? 0 : stage_i + 1;
            sp_next(si, oi, sli, ei);
        };

        if (si < s_hi) {
            issue_next();
        }
        while (sc < s_hi) {
            cp_async_wait_group<0>();
            sync_split();
            if (oc != cur_id) {
                cslot ^= 1;
                const char * rm = rmeta + cslot * RMETA_BYTES;
                if (cur_id != INT_MIN) {
                    record_change(cur_rm, rm, true);
                }
                setup_body(rm);
                cur_id = oc;
                cur_rm = rm;
                sync_split();
            }
            if (si < s_hi) {
                issue_next();
            }
            consume_strip(ring + stage_c * STAGE_BYTES_H, kv.S + (int) (ec & 0xFFFFFFu) * kv.G + 16 * slc);
            stage_c = stage_c + 1 == NSTAGE ? 0 : stage_c + 1;
            sp_next(sc, oc, slc, ec);
        }
    }

    if (cur_id != INT_MIN) {
        record_change(cur_rm, nullptr, false);
    }
    cp_async_wait_all();
    sync_split();

    if (split < n_ex) {
        setup_exact();
    }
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
            mma(kq[0], a, get_qp(0, c));
            mma(kq[1], a, get_qp(1, c));
        }
        const float mk0 = mask_at(p0 + (lane >> 2));
        const float mk1 = mask_at(p0 + (lane >> 2) + 8);
        T_B P[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            kq[g].x[0] += mk0; kq[g].x[1] += mk0; kq[g].x[2] += mk1; kq[g].x[3] += mk1;
            P[g] = softmax(g, kq[g]);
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
            kq_sum[g][0] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[g][0], off, WARP_SIZE);
            kq_sum[g][1] += __shfl_xor_sync(0xFFFFFFFF, kq_sum[g][1], off, WARP_SIZE);
        }
    }

    if constexpr (KW > 1) {
        float * smem_combine = (float *) smem;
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

template <int NT, int KW, int NSTAGE, int fast_mode, int HALF_PARAM, bool Q_SMEM, bool SPARSE = false>
static fattn_kernel_t get_kernel() {
    fattn_kernel_t k = flash_attn_ext_sj_kvarn_gqa16h<NT, KW, NSTAGE, fast_mode, HALF_PARAM, Q_SMEM, SPARSE>;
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

template <int NT, int KW, int NSTAGE, int fast_mode, int HALF_PARAM, bool Q_SMEM, bool SPARSE = false>
static void launch_one(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = get_kernel<NT, KW, NSTAGE, fast_mode, HALF_PARAM, Q_SMEM, SPARSE>();
    const size_t smem_b = shared_bytes_h(NT, KW, NSTAGE, Q_SMEM);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(kernel)));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, WARP_SIZE * NT * KW, smem_b));
        GGML_LOG_INFO("SJKVARN GQA16H%s ENGAGED: mode=%d NT=%d KW=%d nstage=%d half_param=%d q_smem=%d smem=%zu B -> %d CTA/SM (regs %d, local %zu B)\n",
            SPARSE ? " SPARSE" : "", fast_mode, NT, KW, NSTAGE, HALF_PARAM, (int) Q_SMEM, smem_b, ctas, attr.numRegs, attr.localSizeBytes);
    }
    char kname[64];
    snprintf(kname, sizeof(kname), "sj_kvarn_gqa16h_n%d_m%d_h%d_q%d%s", NT, fast_mode, HALF_PARAM, (int) Q_SMEM, SPARSE ? "_sp" : "");
    launch_fattn<D, 16, 16>(
        ctx, dst, kernel, NT * KW, smem_b, UNIT,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        WARP_SIZE, nullptr, nullptr, /*parallel_blocks_override=*/0,
        /*async_kv_preload=*/false, /*sj_fill_kv_splits=*/KW,
        /*skip_dead_tiles=*/false, /*sj_fill_route=*/SJ_FILL_ROUTE_FAST, /*sj_kernel_name=*/kname);
}

template <int NT, int KW, int NSTAGE, int fast_mode, bool Q_SMEM, bool SPARSE = false>
static void dispatch_half(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half) {
    if (half < 0) {
        GGML_ASSERT(dst->src[0]->ne[2] == 32 * dst->src[1]->ne[2]);
        launch_one<NT, KW, NSTAGE, fast_mode, -1, Q_SMEM, SPARSE>(ctx, dst);
    } else if (half == 0) {
        launch_one<NT, KW, NSTAGE, fast_mode, 0, Q_SMEM, SPARSE>(ctx, dst);
    } else {
        launch_one<NT, KW, NSTAGE, fast_mode, 1, Q_SMEM, SPARSE>(ctx, dst);
    }
}

template <int NSTAGE, int fast_mode, bool Q_SMEM>
static bool dispatch_nt(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int n_q, const int half) {
    switch (n_q) {
        case 1: dispatch_half<1, 4, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 2: dispatch_half<2, 2, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 3: dispatch_half<3, 1, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 4: dispatch_half<4, 1, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 5: dispatch_half<5, 1, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 6: dispatch_half<6, 1, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 7: dispatch_half<7, 1, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        case 8: dispatch_half<8, 1, NSTAGE, fast_mode, Q_SMEM>(ctx, dst, half); return true;
        default:
            if constexpr (Q_SMEM) {
                if (n_q >= 9 && n_q <= 16) {
                    dispatch_half<16, 1, NSTAGE, fast_mode, true>(ctx, dst, half);
                    return true;
                }
            }
            return false;
    }
}

// live-strip walk: mode 1, 3-stage ring, Q fragments in registers, n_q <= 8 (KW as in dispatch_nt)
static bool dispatch_nt_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int n_q, const int half) {
    switch (n_q) {
        case 1: dispatch_half<1, 4, 3, 1, false, true>(ctx, dst, half); return true;
        case 2: dispatch_half<2, 2, 3, 1, false, true>(ctx, dst, half); return true;
        case 3: dispatch_half<3, 1, 3, 1, false, true>(ctx, dst, half); return true;
        case 4: dispatch_half<4, 1, 3, 1, false, true>(ctx, dst, half); return true;
        case 5: dispatch_half<5, 1, 3, 1, false, true>(ctx, dst, half); return true;
        case 6: dispatch_half<6, 1, 3, 1, false, true>(ctx, dst, half); return true;
        case 7: dispatch_half<7, 1, 3, 1, false, true>(ctx, dst, half); return true;
        case 8: dispatch_half<8, 1, 3, 1, false, true>(ctx, dst, half); return true;
        default: return false;
    }
}

} // namespace fattn_sj_kvarn_gqa16h

static bool gqa16h_try_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half, const int mode, const bool q_smem_cfg, const bool use4) {
    const int n_q = (int) dst->src[0]->ne[1];
    const int gqa = (int) (dst->src[0]->ne[2] / dst->src[1]->ne[2]);
    const bool packed32 = (half < 0 && gqa == 32 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst));
    const int KW = (n_q <= 4) ? (4 / n_q) : 1;
    const int nt_launch = (n_q > 8) ? 16 : n_q;
    const bool q_smem = (n_q > 8) ? true : q_smem_cfg;
    if (fattn_sj_kvarn_gqa16h::shared_bytes_h(nt_launch, KW, use4 ? 4 : 3, q_smem) >
            ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    const int h_arg = packed32 ? -1 : half;
    if (q_smem) {
        if (use4) {
            if (mode == 1) return fattn_sj_kvarn_gqa16h::dispatch_nt<4, 1, true>(ctx, dst, n_q, h_arg);
            if (mode == 2) return fattn_sj_kvarn_gqa16h::dispatch_nt<4, 2, true>(ctx, dst, n_q, h_arg);
            return fattn_sj_kvarn_gqa16h::dispatch_nt<4, 3, true>(ctx, dst, n_q, h_arg);
        }
        if (mode == 1) return fattn_sj_kvarn_gqa16h::dispatch_nt<3, 1, true>(ctx, dst, n_q, h_arg);
        if (mode == 2) return fattn_sj_kvarn_gqa16h::dispatch_nt<3, 2, true>(ctx, dst, n_q, h_arg);
        return fattn_sj_kvarn_gqa16h::dispatch_nt<3, 3, true>(ctx, dst, n_q, h_arg);
    }
    if (use4) {
        if (mode == 1) return fattn_sj_kvarn_gqa16h::dispatch_nt<4, 1, false>(ctx, dst, n_q, h_arg);
        if (mode == 2) return fattn_sj_kvarn_gqa16h::dispatch_nt<4, 2, false>(ctx, dst, n_q, h_arg);
        return fattn_sj_kvarn_gqa16h::dispatch_nt<4, 3, false>(ctx, dst, n_q, h_arg);
    }
    if (mode == 1) return fattn_sj_kvarn_gqa16h::dispatch_nt<3, 1, false>(ctx, dst, n_q, h_arg);
    if (mode == 2) return fattn_sj_kvarn_gqa16h::dispatch_nt<3, 2, false>(ctx, dst, n_q, h_arg);
    return fattn_sj_kvarn_gqa16h::dispatch_nt<3, 3, false>(ctx, dst, n_q, h_arg);
}

static int gqa16h_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H");
        if (!e || !*e) return 0;
        const int m = atoi(e);
        return (m >= 1 && m <= 3) ? m : 0;
    }();
    return mode;
}

// node shape shared by the dense and the live-strip reader: D=256, F16 mask, no bias, GQA-16 half or packed basis128 GQA-32
static bool gqa16h_node_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const int half) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !cp_async_available(cc) || !turing_mma_available(cc)) {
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
    const bool packed32 = (half < 0 && gqa == 32 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst));
    const bool split16  = (half >= 0 && gqa == 16);
    return packed32 || split16;
}

bool ggml_cuda_fattn_sj_kvarn_gqa16h_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half) {
    const int mode = gqa16h_mode();
    if (mode == 0) {
        return false;
    }
    if (mode == 1 && ggml_cuda_fattn_sj_kvarn_gqa16h_f16v_try(ctx, dst, half)) {
        return true;
    }
    if (mode == 1 && ggml_cuda_fattn_sj_kvarn_fast_split_try(ctx, dst, half)) {
        return true;
    }
    if (mode == 1 && ggml_cuda_fattn_sj_kvarn_gqa16h_imma_try(ctx, dst, half)) {
        return true;
    }
    if (!gqa16h_node_ok(ctx, dst, half)) {
        return false;
    }
    if (ggml_cuda_fattn_sj_live_records != nullptr || ggml_cuda_qsa_strip_body(dst->src[5])) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const int n_q = (int) Q->ne[1];
    static const bool wide16_on = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_WIDE16");
        return !e || !*e || atoi(e) != 0;
    }();
    const int max_nq = wide16_on ? 32 : 8;
    if (n_q < 1 || n_q > max_nq) {
        return false;
    }
    if (n_q > 8 && (dst->ne[3] != 1 || dst->ne[2] != n_q || mask->ne[1] < n_q ||
            ggml_get_op_params_i32(dst, 6) % FATTN_KQ_STRIDE != 0 || Q->nb[1] % 16 != 0)) {
        return false;
    }

    static const bool q_smem = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_QSMEM");
        return e && *e && atoi(e) != 0;
    }();
    static const int nstage_env = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_NSTAGE");
        return e && *e ? atoi(e) : 3;
    }();
    const bool use4 = nstage_env >= 4;

    if (n_q <= 16) {
        return gqa16h_try_single(ctx, dst, half, mode, q_smem, use4);
    }

    // n_q in 17..32: split into two <=16-row single-pass GQA16H launches (2x fast pass instead of slow generic tile).
    if (fattn_sj_kvarn_gqa16h::shared_bytes_h(16, 1, use4 ? 4 : 3, true) >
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
        if (!gqa16h_try_single(ctx, &dv, half, mode, q_smem, use4)) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_fattn_sj_kvarn_gqa16h_sparse_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int half) {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_SPARSE");
        return e && *e && atoi(e) != 0;
    }();
    if (!on || ggml_cuda_fattn_sj_live_records == nullptr) {
        return false;
    }
    if (gqa16h_mode() != 1) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set()) {
            GGML_LOG_WARN("%s: GGML_SJKVARN_GQA16H_SPARSE=1 needs GGML_SJKVARN_GQA16H=1: live-strip reader off\n", __func__);
        }
        return false;
    }
    if (!gqa16h_node_ok(ctx, dst, half)) {
        return false;
    }
    const int n_q = (int) dst->src[0]->ne[1];
    if (n_q < 1 || n_q > 8) {
        return false;
    }
    const int KW = n_q <= 4 ? 4 / n_q : 1;
    if (fattn_sj_kvarn_gqa16h::shared_bytes_h(n_q, KW, 3, false) > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    return fattn_sj_kvarn_gqa16h::dispatch_nt_sparse(ctx, dst, n_q, half >= 0 ? half : -1);
}
