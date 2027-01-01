// FATTN-SJKVARN-FAST-SPLIT: Fast split-KV streaming reader for SJ-KVaRN 4/4 head-pair caches (sm_80+).
//
// Design:
//   - Keeps IMMA u8.s8 K (m16n8k32) + exact FP32-accum HMMA V (m16n8k16) for quality parity.
//   - Folds kq_scale * LOG2E once into per-query scaling so all softmax exponentials use exp2f.
//   - Async producer-consumer mbarrier ring with bool bar_live + mbarrier.inval on barrier reuse
//     and __syncwarp() before every lane-0 mbarrier.arrive.
//   - Zero-barrier coalesced uint4 streaming loader (overlapped prefetch before s_empty wait).
//   - Separates 100% full-visible 128-tok sealed records (mask-free hot loop when full_end is
//     provided; prefetched mask before IMMA K on opaque ggml masks) and spreads 16-tok exact
//     sink/ring strips across all splits via HMMA tensor cores (reusing the ring SMEM).
//   - 4x split combine kernel (grid = (M, n_hkv_halves, 4), 128 threads/CTA) merges partials
//     and folds only unaligned remainders (<16 rows) or partial sealed records (using permuted
//     k_ch_idx / v_ch_idx metadata indices) with FP32 accumulation over FP16-rounded K/V tiles.
//   - Register-tailored specializations:
//       * fast4x2 (M=1..4): 4W + 2LD (192 thr), 2 CTAs/SM, target 0 B spills on sm_86.
//       * fast8   (M=5..8): 8W + 2LD (320 thr), 1 CTA/SM,  0 B spills on sm_86.
//   - Host-built 288 B sjkvarn_kv_group_table for single-launch multi-stream (2u/4u/8u) attention
//     with floor wave-split selection (min_k_split = 96 for SWA L2 fit).
//
// Kill switches:
//   GGML_SJKVARN_FAST_SPLIT=0|1 (default 0 until E21 + real-model gate passes)
//   GGML_SJKVARN_COMBINE4X=0|1  (default 1 unless LLAMA_DEFAULTS=legacy)
//   GGML_SJKVARN_KV_GRPTBL=0|1  (default 1 unless LLAMA_DEFAULTS=legacy)

#include "fattn-sjkvarn-fast-split.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "mma.cuh"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"
#include "ggml-defaults.h"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// -----------------------------------------------------------------------------
// Runtime kill switches & host helpers
// -----------------------------------------------------------------------------

bool ggml_cuda_sjkvarn_fast_split_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_FAST_SPLIT");
        if (!e || !*e) {
            // Default OFF until full E21 KLD + real-model ggml-node gates pass.
            return false;
        }
        return !ggml_defaults_legacy() && atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_sjkvarn_combine4x_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_COMBINE4X");
        if (!e || !*e) {
            return !ggml_defaults_legacy();
        }
        return atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_sjkvarn_kv_grptbl_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_KV_GRPTBL");
        if (!e || !*e) {
            return !ggml_defaults_legacy();
        }
        return atoi(e) != 0;
    }();
    return on;
}

int sjkvarn_build_kv_group_table(
        sjkvarn_kv_group_table & out,
        const int32_t * stream_ids,
        const int M,
        const int max_per_group) {
    memset(&out, 0, sizeof(out));
    out.first_dummy = M;
    // Reject M > 256 so uint8_t beg[] cannot wrap silently.
    if (!stream_ids || M <= 0 || M > 256 || max_per_group <= 0) {
        return 0;
    }
    const int cap = std::min(std::max(1, max_per_group), 8);
    int ng = 0;
    int i = 0;
    while (i < M) {
        if (stream_ids[i] < 0) {
            if (out.first_dummy == M) {
                out.first_dummy = i;
            }
            ++i;
            continue;
        }
        if (ng >= 128) {
            memset(&out, 0, sizeof(out));
            return 0;
        }
        const int sid = stream_ids[i];
        int j = i + 1;
        while (j < M && (j - i) < cap && stream_ids[j] == sid) {
            ++j;
        }
        out.beg[ng] = (uint8_t) i;
        out.cnt[ng] = (uint8_t) (j - i);
        ++ng;
        i = j;
    }
    out.n_groups = ng;
    return ng;
}

int sjkvarn_pick_splits_floor(
        const int n_sms,
        const int occ_ctas_per_sm,
        const int n_qgrps,
        const int n_hkv,
        const int eff_kv,
        const bool is_swa,
        const int max_splits) {
    if (n_sms <= 0 || occ_ctas_per_sm <= 0 || n_qgrps <= 0 || n_hkv <= 0 || eff_kv <= 0 || max_splits <= 1) {
        return 1;
    }
    const int target_ctas = n_sms * occ_ctas_per_sm;
    const int base_ctas   = n_qgrps * n_hkv;
    const int min_k_split = is_swa ? 96 : 64;
    if (eff_kv < (is_swa ? 48 : 128) || base_ctas >= target_ctas) {
        return 1;
    }
    const int want       = target_ctas / base_ctas; // floor: avoid tail-wave doubling
    const int max_useful = (eff_kv + min_k_split - 1) / min_k_split;
    int n_splits = want < max_useful ? want : max_useful;
    if (n_splits > max_splits) {
        n_splits = max_splits;
    }
    if (n_splits < 1) {
        n_splits = 1;
    }
    return n_splits;
}

namespace fattn_sj_kvarn_fast_split {

using namespace ggml_cuda_mma;

constexpr int D                 = 256;
constexpr int DH                = 128;
constexpr int NTC_E             = DH / 16;                 // 8 channel tiles per half
constexpr int NG                = 2;                       // 2 MMA head groups per half (16 Q heads)
constexpr int STRIP_BYTES       = (D / 16) * WARP_SIZE * 4;     // 2048 B full K or V strip
constexpr int HALF_STRIP_BYTES  = NTC_E * WARP_SIZE * 4;        // 1024 B half K or V strip
constexpr int HCH               = HALF_STRIP_BYTES / 16;        // 64 x 16 B chunks per half strip
constexpr int META_BYTES        = 96;                           // ktok, vscale, vzero: 16 halves each
constexpr int META_KTOK         = 2 * HALF_STRIP_BYTES;
constexpr int STAGE_BYTES_H     = 2 * HALF_STRIP_BYTES + META_BYTES; // 2144 B per half strip
constexpr int STAGE_BYTES_ALIGN = ((STAGE_BYTES_H + 127) / 128) * 128; // 2176 B (128 B aligned)
constexpr int EXACT_ROW_BYTES_H = DH * 2;                       // 256 B per half exact row
constexpr int EXACT_BYTES_H     = 16 * EXACT_ROW_BYTES_H;       // 4096 B per half exact strip
constexpr int RMETA_KZ          = 2 * D;
constexpr int RMETA_VCH         = 4 * D;
constexpr int RMETA_BYTES       = 6 * D;                        // 1536 B (128 B aligned)
constexpr int QI_WARP_BYTES_H   = NG * (NTC_E / 2) * WARP_SIZE * sizeof(uint2); // 2048 B/warp
constexpr int QMETA_WARP_BYTES  = NG * 16 * sizeof(float);      // 128 B/warp (c_r[8] + sq_lo[8] per group)

constexpr int32_t KBIAS_I       = 0x4BC00000;                   // 1.5 * 2^24
constexpr float   KBIAS_F       = 25165824.0f;
constexpr float   SJFS_LOG2E    = 1.4426950408889634f;
constexpr float   NEG_INF_F     = -FLT_MAX * 0.25f;

typedef tile<16, 8, half2> T_A;
typedef tile< 8, 8, half2> T_B;
typedef tile<16, 8, float> T_C;

template <int A_W, int A_LD, int A_S, int MAX_BLK>
struct PlanCfg {
    static constexpr int WARPS        = A_W + A_LD;
    static constexpr int THREADS      = WARPS * WARP_SIZE;
    static constexpr int OFF_RING     = 0;
    static constexpr int OFF_RMETA    = OFF_RING  + A_S * STAGE_BYTES_ALIGN;
    static constexpr int OFF_QI       = OFF_RMETA + 2 * RMETA_BYTES;
    static constexpr int OFF_QMETA    = OFF_QI    + A_W * QI_WARP_BYTES_H;
    static constexpr int OFF_BARS     = OFF_QMETA + A_W * QMETA_WARP_BYTES;
    static constexpr int OFF_HDR      = OFF_BARS  + (2 * A_S * 8 + 15) / 16 * 16;
    static constexpr int SMEM_BYTES   = ((OFF_HDR + 128 + 127) / 128) * 128;
    static_assert(A_S * STAGE_BYTES_ALIGN + 2 * RMETA_BYTES >= 2 * EXACT_BYTES_H,
                  "ring + rmeta must fit two exact half-strips for tail HMMA phase");
    static_assert(SMEM_BYTES * MAX_BLK <= 101376, "fast-split SMEM exceeds sm_86 limit");
    static_assert(A_S >= 2 && (A_S & (A_S - 1)) == 0, "A_S must be power of two >= 2");
};

// fast4x2: 4W + 2LD (192 thr), 2 CTAs/SM -> 168 regs/thr max
using Cfg4x2 = PlanCfg<4, 2, 4, 2>;
// fast8:   8W + 2LD (320 thr), 1 CTA/SM  -> 204 regs/thr max -> 0 B spills on sm_86
using Cfg8   = PlanCfg<8, 2, 4, 1>;

// -----------------------------------------------------------------------------
// Low-level PTX helpers: mbarrier lifecycle, streaming uint4, IMMA u8.s8
// -----------------------------------------------------------------------------

static __device__ __forceinline__ uint32_t sjfs_h2_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ uint32_t sjfs_smem_u32(const void * p) {
    return ggml_cuda_cvta_generic_to_shared(const_cast<void *>(p));
}

static __device__ __forceinline__ void sjfs_mbar_init(uint64_t * bar, const uint32_t expected) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = sjfs_smem_u32(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(a), "r"(expected) : "memory");
#else
    GGML_UNUSED_VARS(bar, expected);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void sjfs_mbar_inval(uint64_t * bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = sjfs_smem_u32(bar);
    asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(a) : "memory");
#else
    GGML_UNUSED(bar);
    NO_DEVICE_CODE;
#endif
}

// Always __syncwarp() before lane-0 mbarrier.arrive so all lanes' writes are visible.
static __device__ __forceinline__ void sjfs_mbar_arrive_warp(uint64_t * bar, const int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __syncwarp();
    if (lane == 0) {
        const uint32_t a = sjfs_smem_u32(bar);
        uint64_t tok;
        asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(tok) : "r"(a) : "memory");
        GGML_UNUSED(tok);
    }
#else
    GGML_UNUSED_VARS(bar, lane);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void sjfs_mbar_wait(uint64_t * bar, const uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t a = sjfs_smem_u32(bar);
    uint32_t ok;
    for (;;) {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(a), "r"(phase) : "memory");
        if (ok) {
            break;
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = sjfs_smem_u32(bar);
    uint32_t ok;
    for (;;) {
        asm volatile(
            "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(a), "r"(phase) : "memory");
        if (ok) {
            break;
        }
        asm volatile("nanosleep.u32 32;" ::: "memory");
    }
#else
    GGML_UNUSED_VARS(bar, phase);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint4 sjfs_ld_cs_u4(const void * ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint32_t sjfs_lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
}

static __device__ __forceinline__ void sjfs_raw_pairs(const uint32_t x, const uint32_t magic, half2 * const __restrict__ r) {
    const uint32_t y = x >> 8;
    r[0] = fattn_sj_kvarn_u32_as_half2(sjfs_lop3_and_or(x, 0x000F000FU, magic));
    r[1] = fattn_sj_kvarn_u32_as_half2(sjfs_lop3_and_or(x, 0x00F000F0U, magic));
    r[2] = fattn_sj_kvarn_u32_as_half2(sjfs_lop3_and_or(y, 0x000F000FU, magic));
    r[3] = fattn_sj_kvarn_u32_as_half2(sjfs_lop3_and_or(y, 0x00F000F0U, magic));
}

static __device__ __forceinline__ void sjfs_imma_u8s8(
        int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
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

// -----------------------------------------------------------------------------
// Zero-barrier coalesced uint4 streaming loader.
// Prefetches K, V, strip metadata, and record metadata into registers BEFORE
// waiting on s_empty[sl] to overlap HBM latency with consumer math.
// -----------------------------------------------------------------------------
template <int A_LD, int A_S>
static __device__ __forceinline__ void sjfs_load_strip_zero_bar(
        char * const s_stage,
        char * const s_rmeta_base,
        uint64_t * const s_empty,
        uint64_t * const s_full,
        const fattn_sj_kvarn_ctx & kv,
        const int CT0,
        const int g,
        const int sl,
        const bool with_meta,
        const int ld_tid,
        const int lane,
        const int it) {
    constexpr int NTHR_LD = A_LD * WARP_SIZE;
    const char * rec = fattn_sj_kvarn_rec(kv, g);
    const uint4 * ks_u4 = reinterpret_cast<const uint4 *>(rec + sl * STRIP_BYTES + CT0 * 128);
    const uint4 * vs_u4 = reinterpret_cast<const uint4 *>(rec + sl * STRIP_BYTES + kv.v_payload + CT0 * 128);

    uint4 k0, v0, m0, rm0, rm1;
    bool has_m0 = false, has_rm0 = false, has_rm1 = false;

    if constexpr (A_LD == 2) {
        k0 = sjfs_ld_cs_u4(ks_u4 + ld_tid);
        v0 = sjfs_ld_cs_u4(vs_u4 + ld_tid);
    } else {
        if (ld_tid < HCH) {
            k0 = sjfs_ld_cs_u4(ks_u4 + ld_tid);
        } else {
            v0 = sjfs_ld_cs_u4(vs_u4 + (ld_tid - HCH));
        }
    }

    if (ld_tid < 6) {
        const int half_off = 16 * (ld_tid & 1);
        const char * src = ld_tid < 2 ? rec + kv.k_tok   + sl * 32 + half_off
                         : ld_tid < 4 ? rec + kv.v_scale + sl * 32 + half_off
                         :              rec + kv.v_zero  + sl * 32 + half_off;
        m0 = sjfs_ld_cs_u4(src);
        has_m0 = true;
    }

    if (with_meta) {
        if (ld_tid < 96) {
            const char * src = ld_tid < 64
                ? (rec + kv.k_scale + 16 * ld_tid)
                : (rec + kv.v_ch    + 16 * (ld_tid - 64));
            rm0 = sjfs_ld_cs_u4(src);
            has_rm0 = true;
        }
        if (ld_tid + NTHR_LD < 96) {
            const int idx = ld_tid + NTHR_LD;
            const char * src = idx < 64
                ? (rec + kv.k_scale + 16 * idx)
                : (rec + kv.v_ch    + 16 * (idx - 64));
            rm1 = sjfs_ld_cs_u4(src);
            has_rm1 = true;
        }
    }

    if (it >= A_S) {
        sjfs_mbar_wait(s_empty, (uint32_t) (((it / A_S) - 1) & 1));
    }

    uint4 * dst_k = reinterpret_cast<uint4 *>(s_stage);
    uint4 * dst_v = reinterpret_cast<uint4 *>(s_stage + HALF_STRIP_BYTES);

    if constexpr (A_LD == 2) {
        dst_k[ld_tid] = k0;
        dst_v[ld_tid] = v0;
    } else {
        if (ld_tid < HCH) {
            dst_k[ld_tid] = k0;
        } else {
            dst_v[ld_tid - HCH] = v0;
        }
    }
    if (has_m0) {
        reinterpret_cast<uint4 *>(s_stage + META_KTOK)[ld_tid] = m0;
    }
    if (with_meta) {
        char * s_rm = s_rmeta_base + (g & 1) * RMETA_BYTES;
        if (has_rm0) {
            reinterpret_cast<uint4 *>(s_rm)[ld_tid] = rm0;
        }
        if (has_rm1) {
            reinterpret_cast<uint4 *>(s_rm)[ld_tid + NTHR_LD] = rm1;
        }
    }

    sjfs_mbar_arrive_warp(s_full, lane);
}

// -----------------------------------------------------------------------------
// Main split-KV kernel (IMMA K + exact FP32 HMMA V + cooperative HMMA exact strips!)
//
// Body phase:
//   - CHECK_OPAQUE_MASK=false: 100% mask-free hot loop over [S, S + full_recs * G).
//   - CHECK_OPAQUE_MASK=true:  opaque ggml mask path; prefetches mask BEFORE K IMMA.
//
// Exact phase (reuses s_ring + s_rmeta SMEM after __syncthreads()):
//   - Distributes all full 16-tok exact sink strips [0, 16*(S/16)) and ring/tree strips
//     [B, B + 16*((ex_end-B)/16)) across all n_splits CTAs using HMMA tensor cores!
//   - Leaves only <16-row remainders and optional partial sealed body records to combine.
//
// Partials layout (contiguous along split axis for combine L2 bursts):
//   part_O: [M, n_hkv_halves, 16, n_splits, DH]
//   part_L: [M, n_hkv_halves, 16, n_splits] (float2: max_log2, sum_exp2)
// -----------------------------------------------------------------------------
template <int A_W, int A_LD, int A_S, int MAX_BLK, int HALF_PARAM, bool USE_GRPTBL, bool CHECK_OPAQUE_MASK>
__launch_bounds__(PlanCfg<A_W, A_LD, A_S, MAX_BLK>::THREADS, MAX_BLK)
static __global__ void flash_attn_ext_sj_kvarn_fast_split_body(
        const float * __restrict__ Q,
        float       * __restrict__ part_O,
        float2      * __restrict__ part_L,
        const sjkvarn_split_stream_desc * __restrict__ streams,
        const sjkvarn_split_stream_desc st_single,
        const sjkvarn_kv_group_table    * __restrict__ grptbl,
        const int32_t                   * __restrict__ grp_stream,
        const float scale_log2,
        const int32_t M,
        const int32_t n_head,
        const int32_t n_hkv_halves,
        const int32_t n_splits,
        const int32_t nb01_el,
        const int32_t nb02_el) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(AMPERE_MMA_AVAILABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = PlanCfg<A_W, A_LD, A_S, MAX_BLK>;
    extern __shared__ __align__(128) char smem[];

    const int tid  = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    uint64_t * const s_full  = reinterpret_cast<uint64_t *>(smem + C::OFF_BARS);
    uint64_t * const s_empty = s_full + A_S;
    int32_t  * const s_hdr   = reinterpret_cast<int32_t *>(smem + C::OFF_HDR);
    char     * const s_ring  = smem + C::OFF_RING;
    char     * const s_rmeta = smem + C::OFF_RMETA;

    // Persistent mbarrier lifecycle tracking: invalidate before re-init on reuse.
    bool bar_live = false;

    const int n_groups  = USE_GRPTBL ? grptbl->n_groups : ((M + A_W - 1) / A_W);
    const int sp        = (int) blockIdx.y;
    const int h_idx     = (int) blockIdx.z;
    const int half_side = (HALF_PARAM < 0) ? (h_idx & 1) : HALF_PARAM;
    const int z_KV      = (HALF_PARAM < 0) ? (h_idx >> 1) : h_idx;
    const int head0     = (HALF_PARAM < 0) ? (z_KV * 32 + half_side * 16) : (z_KV * 16);
    const int CT0       = half_side * NTC_E;

    for (int grp = (int) blockIdx.x; grp < n_groups; grp += (int) gridDim.x) {
        if (tid == 0) {
            const int q_beg  = USE_GRPTBL ? (int) grptbl->beg[grp] : (grp * A_W);
            const int q_cnt  = USE_GRPTBL ? (int) grptbl->cnt[grp] : min(A_W, M - q_beg);
            const int st_idx = (USE_GRPTBL && grp_stream) ? grp_stream[grp] : 0;
            const sjkvarn_split_stream_desc st = USE_GRPTBL ? streams[st_idx] : st_single;
            const int32_t * desc = st.desc;
            const int S   = desc[GGML_SJKVARN_DESC_S];
            const int B   = desc[GGML_SJKVARN_DESC_B];
            const int G   = desc[GGML_SJKVARN_DESC_G];
            const int G16 = G / 16;

            int full_end = st.full_end >= 0 ? min(st.full_end, B) : B;
            if (full_end < S) {
                full_end = S;
            }
            const int full_recs = (G >= A_S * 16) ? ((full_end - S) / G) : 0;
            const int sb0       = S / 16;
            const int sb1       = sb0 + full_recs * G16;
            const int nbody     = sb1 - sb0;
            const int s_lo      = sb0 + (int) (((int64_t) nbody *  sp     ) / n_splits);
            const int s_hi      = sb0 + (int) (((int64_t) nbody * (sp + 1)) / n_splits);

            const int far_end   = desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
            const int ex_end    = st.ex_end >= 0
                ? min(st.ex_end, st.n_kv)
                : (far_end > 0 ? min(st.n_kv, max(B, far_end)) : st.n_kv);
            const int n_ex_sink = S / 16;
            const int n_ex_ring = (ex_end > B) ? ((ex_end - B) / 16) : 0;

            s_hdr[0] = q_beg;
            s_hdr[1] = q_cnt;
            s_hdr[2] = st_idx;
            s_hdr[3] = s_lo;
            s_hdr[4] = (s_hi > s_lo) ? (s_hi - s_lo) : 0;
            s_hdr[5] = G16;
            s_hdr[6] = n_ex_sink;
            s_hdr[7] = n_ex_sink + n_ex_ring;

            if (bar_live) {
#pragma unroll
                for (int s = 0; s < A_S; ++s) {
                    sjfs_mbar_inval(&s_full[s]);
                    sjfs_mbar_inval(&s_empty[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < A_S; ++s) {
                sjfs_mbar_init(&s_full[s], A_LD);
                sjfs_mbar_init(&s_empty[s], A_W);
            }
            bar_live = true;
        }
        __syncthreads();

        const int q_beg     = s_hdr[0];
        const int q_cnt     = s_hdr[1];
        const int st_idx    = s_hdr[2];
        const int s_lo      = s_hdr[3];
        const int n_loop    = s_hdr[4];
        const int G16       = s_hdr[5];
        const int n_ex_sink = s_hdr[6];
        const int n_ex      = s_hdr[7];

        const sjkvarn_split_stream_desc st = USE_GRPTBL ? streams[st_idx] : st_single;
        const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(st.body, st.desc, z_KV, D, 4, 4, st.nb12, st.nb22);
        const char * Kh = st.K + (size_t) z_KV * st.nb12;
        const char * Vh = st.V + (size_t) z_KV * st.nb22;

        // Per-compute-warp state kept alive across body + exact phases.
        T_C   acc[NG][NTC_E];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
#pragma unroll
            for (int c = 0; c < NTC_E; ++c) {
                acc[g][c].x[0] = 0.0f;
                acc[g][c].x[1] = 0.0f;
                acc[g][c].x[2] = 0.0f;
                acc[g][c].x[3] = 0.0f;
            }
        }
        float kq_max[NG][2] = {{NEG_INF_F, NEG_INF_F}, {NEG_INF_F, NEG_INF_F}};
        float kq_sum[NG][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        float pz[NG][2]     = {{0.0f, 0.0f}, {0.0f, 0.0f}};

        // Phase 1: Sealed body records via mbarrier async ring.
        if (n_loop > 0) {
            const int off0 = 16 * s_lo - kv.S;
            int gi  = off0 / kv.G;
            int sli = (off0 - gi * kv.G) / 16;

            if (warp >= A_W) {
                const int ld_tid = (warp - A_W) * WARP_SIZE + lane;
#pragma unroll 1
                for (int it = 0; it < n_loop; ++it) {
                    const int sl = it & (A_S - 1);
                    sjfs_load_strip_zero_bar<A_LD, A_S>(
                        s_ring + sl * STAGE_BYTES_ALIGN,
                        s_rmeta,
                        &s_empty[sl],
                        &s_full[sl],
                        kv, CT0, gi, sli,
                        (it == 0 || sli == 0),
                        ld_tid, lane, it);
                    if (++sli == G16) { sli = 0; ++gi; }
                }
            } else {
                const bool active = (warp < q_cnt);
                const int q_row   = active ? (q_beg + warp) : q_beg;
                const int hcol    = lane >> 2;
                const float * Qf0 = Q + (size_t) q_row * nb01_el + (size_t) (head0 + hcol) * nb02_el;
                const float * Qf1 = Q + (size_t) q_row * nb01_el + (size_t) (head0 + 8 + hcol) * nb02_el;
                const half * mrow_h = CHECK_OPAQUE_MASK
                    ? (st.mask + (size_t) (q_row - st.n_q_offset) * st.nb31_el)
                    : nullptr;

                uint2 * const sQi_w    = reinterpret_cast<uint2 *>(smem + C::OFF_QI    + (size_t) warp * QI_WARP_BYTES_H);
                float * const sQmeta_w = reinterpret_cast<float *>(smem + C::OFF_QMETA + (size_t) warp * QMETA_WARP_BYTES);

                auto load_q_half2_log2 = [&](const int g, const int c) -> uint2 {
                    const float * Qf = (g == 0) ? Qf0 : Qf1;
                    const int ch = 16 * (CT0 + c) + 2 * (lane & 3);
                    const float2 f0 = __ldg(reinterpret_cast<const float2 *>(Qf + ch));
                    const float2 f1 = __ldg(reinterpret_cast<const float2 *>(Qf + ch + 8));
                    return make_uint2(
                        sjfs_h2_u32(__floats2half2_rn(f0.x * scale_log2, f0.y * scale_log2)),
                        sjfs_h2_u32(__floats2half2_rn(f1.x * scale_log2, f1.y * scale_log2)));
                };

                auto setup_body = [&](const char * rm) {
                    const uint2 * ks2 = reinterpret_cast<const uint2 *>(rm            + 2 * (lane & 3) * (D / 4));
                    const uint2 * kz2 = reinterpret_cast<const uint2 *>(rm + RMETA_KZ + 2 * (lane & 3) * (D / 4));
                    const half2 mag = fattn_sj_kvarn_u32_as_half2(0x64806480U); // 1152.0f
#pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        half2 am = make_half2(0.0f, 0.0f);
#pragma unroll
                        for (int c = 0; c < NTC_E; ++c) {
                            const uint2 q  = load_q_half2_log2(g, c);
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
                                const uint2 q  = load_q_half2_log2(g, cc);
                                const uint2 ks = ks2[CT0 + cc];
                                const uint2 kz = kz2[CT0 + cc];
                                const half2 q0h = fattn_sj_kvarn_u32_as_half2(q.x);
                                const half2 q1h = fattn_sj_kvarn_u32_as_half2(q.y);
                                const half2 p0  = __hmul2(q0h, fattn_sj_kvarn_u32_as_half2(ks.x));
                                const half2 p1  = __hmul2(q1h, fattn_sj_kvarn_u32_as_half2(ks.y));
                                const half2 h0  = __hfma2(p0, isq2, mag);
                                const half2 h1  = __hfma2(p1, isq2, mag);
                                qpair[sub] = __byte_perm(sjfs_h2_u32(h0), sjfs_h2_u32(h1), 0x6240) ^ 0x80808080U;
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
                        if ((lane & 3) == 0) {
                            sQmeta_w[g * 16 + (lane >> 2)]      = cr;
                            sQmeta_w[g * 16 + 8 + (lane >> 2)]  = 0.5f * sq;
                        }
                    }
                    __syncwarp();
                };

                auto record_change = [&](const char * rec_old, const char * rec_new, const bool has_new) {
                    const uint32_t * vo = reinterpret_cast<const uint32_t *>(rec_old + RMETA_VCH + 2 * ((lane >> 2) * (D / 8)));
                    const uint32_t * vn = has_new ? reinterpret_cast<const uint32_t *>(rec_new + RMETA_VCH + 2 * ((lane >> 2) * (D / 8))) : nullptr;
                    float lo0[NG], lo1[NG], hi0[NG], hi1[NG];
#pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        float z0s = pz[g][0], z1s = pz[g][1];
                        float p0s = ps[g][0], p1s = ps[g][1];
#pragma unroll
                        for (int off = 4; off < WARP_SIZE; off <<= 1) {
                            z0s += __shfl_xor_sync(0xFFFFFFFFu, z0s, off, WARP_SIZE);
                            z1s += __shfl_xor_sync(0xFFFFFFFFu, z1s, off, WARP_SIZE);
                            p0s += __shfl_xor_sync(0xFFFFFFFFu, p0s, off, WARP_SIZE);
                            p1s += __shfl_xor_sync(0xFFFFFFFFu, p1s, off, WARP_SIZE);
                        }
                        lo0[g] = z0s - 1024.0f * p0s;         lo1[g] = z1s - 1024.0f * p1s;
                        hi0[g] = 16.0f * z0s - 1024.0f * p0s; hi1[g] = 16.0f * z1s - 1024.0f * p1s;
                        ps[g][0] = 0.0f; ps[g][1] = 0.0f;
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
                            rhi = 0.0625f * o.y;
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

                auto softmax_log2 = [&](const int g, T_C & kq) -> T_B {
                    float mx0 = fmaxf(kq.x[0], kq.x[2]);
                    float mx1 = fmaxf(kq.x[1], kq.x[3]);
#pragma unroll
                    for (int off = 4; off < WARP_SIZE; off <<= 1) {
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off, WARP_SIZE));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off, WARP_SIZE));
                    }
                    const float nm0 = (mx0 > -1e20f) ? fmaxf(kq_max[g][0], mx0) : kq_max[g][0];
                    const float nm1 = (mx1 > -1e20f) ? fmaxf(kq_max[g][1], mx1) : kq_max[g][1];
                    const bool changed = (nm0 != kq_max[g][0]) || (nm1 != kq_max[g][1]);
                    if (__any_sync(0xFFFFFFFFu, changed)) {
                        const float sc0 = (kq_max[g][0] > -1e20f) ? exp2f(kq_max[g][0] - nm0) : 0.0f;
                        const float sc1 = (kq_max[g][1] > -1e20f) ? exp2f(kq_max[g][1] - nm1) : 0.0f;
                        kq_max[g][0] = nm0; kq_max[g][1] = nm1;
                        kq_sum[g][0] *= sc0; kq_sum[g][1] *= sc1;
                        ps[g][0] *= sc0; ps[g][1] *= sc1;
                        pz[g][0] *= sc0; pz[g][1] *= sc1;
#pragma unroll
                        for (int c = 0; c < NTC_E; ++c) {
                            acc[g][c].x[0] *= sc0; acc[g][c].x[1] *= sc1;
                            acc[g][c].x[2] *= sc0; acc[g][c].x[3] *= sc1;
                        }
                    }
                    kq.x[0] = (kq.x[0] > -1e20f) ? exp2f(kq.x[0] - nm0) : 0.0f;
                    kq.x[1] = (kq.x[1] > -1e20f) ? exp2f(kq.x[1] - nm1) : 0.0f;
                    kq.x[2] = (kq.x[2] > -1e20f) ? exp2f(kq.x[2] - nm0) : 0.0f;
                    kq.x[3] = (kq.x[3] > -1e20f) ? exp2f(kq.x[3] - nm1) : 0.0f;
                    kq_sum[g][0] += kq.x[0] + kq.x[2];
                    kq_sum[g][1] += kq.x[1] + kq.x[3];
                    return get_transposed(get_half2(kq));
                };

                int cur_id = INT_MIN;
                const char * cur_rm = nullptr;
                int gc = gi, slc = sli;

#pragma unroll 1
                for (int it = 0; it < n_loop; ++it) {
                    const int sl = it & (A_S - 1);
                    // On opaque ggml masks, prefetch mask BEFORE waiting on s_full & K IMMA.
                    half mk0_h = __float2half(0.0f), mk1_h = __float2half(0.0f);
                    if constexpr (CHECK_OPAQUE_MASK) {
                        if (active) {
                            const int p0c = kv.S + gc * kv.G + slc * 16;
                            mk0_h = __ldg(&mrow_h[p0c + (lane >> 2)]);
                            mk1_h = __ldg(&mrow_h[p0c + (lane >> 2) + 8]);
                        }
                    }

                    sjfs_mbar_wait(&s_full[sl], (uint32_t) ((it / A_S) & 1));

                    if (active) {
                        const char * rm = s_rmeta + (gc & 1) * RMETA_BYTES;
                        if (gc != cur_id) {
                            if (cur_id != INT_MIN) {
                                record_change(cur_rm, rm, true);
                            }
                            setup_body(rm);
                            cur_id = gc;
                            cur_rm = rm;
                        }

                        const char * stage_p = s_ring + sl * STAGE_BYTES_ALIGN;
                        const uint32_t * kwp = reinterpret_cast<const uint32_t *>(stage_p) + lane;
                        const uint32_t * vwp = reinterpret_cast<const uint32_t *>(stage_p + HALF_STRIP_BYTES) + lane;

                        // 1. IMMA K: 4 x 2 = 8 u8.s8 mma.m16n8k32 instructions (284 TOPS).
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
                            sjfs_imma_u8s8(k0[0], k1[0], k2[0], k3[0], a0, a1, a2, a3, qp0.x, qp0.y);
                            sjfs_imma_u8s8(k0[1], k1[1], k2[1], k3[1], a0, a1, a2, a3, qp1.x, qp1.y);
                        }

                        const half * ktok = reinterpret_cast<const half *>(stage_p + META_KTOK);
                        const half * vsh  = ktok + 16;
                        const half * vzh  = vsh + 16;
                        const float tok0  = __half2float(ktok[lane >> 2]);
                        const float tok1  = __half2float(ktok[(lane >> 2) + 8]);

                        float mk0 = 0.0f, mk1 = 0.0f;
                        if constexpr (CHECK_OPAQUE_MASK) {
                            const float mk0_r = __half2float(mk0_h);
                            const float mk1_r = __half2float(mk1_h);
                            mk0 = isfinite(mk0_r) ? (mk0_r * SJFS_LOG2E) : -1e30f;
                            mk1 = isfinite(mk1_r) ? (mk1_r * SJFS_LOG2E) : -1e30f;
                        }

                        const int col_m0 = 2 * (lane & 3);
                        const int col_m1 = col_m0 + 1;
                        const float2 vz_c = make_float2(__half2float(vzh[lane >> 2]), __half2float(vzh[(lane >> 2) + 8]));
                        const half2 vs_b0 = *reinterpret_cast<const half2 *>(vsh + col_m0);
                        const half2 vs_b1 = *reinterpret_cast<const half2 *>(vsh + col_m0 + 8);
                        const half2 vs_c  = __halves2half2(vsh[lane >> 2], vsh[(lane >> 2) + 8]);

                        T_B P[NG];
#pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            const float cr0 = sQmeta_w[g * 16 + col_m0];
                            const float cr1 = sQmeta_w[g * 16 + col_m1];
                            const float sq0 = sQmeta_w[g * 16 + 8 + col_m0];
                            const float sq1 = sQmeta_w[g * 16 + 8 + col_m1];
                            T_C kq;
                            if constexpr (CHECK_OPAQUE_MASK) {
                                kq.x[0] = tok0 * (sq0 * (__int_as_float(k0[g]) - KBIAS_F) + cr0) + mk0;
                                kq.x[1] = tok0 * (sq1 * (__int_as_float(k1[g]) - KBIAS_F) + cr1) + mk0;
                                kq.x[2] = tok1 * ((0.0625f * sq0) * (__int_as_float(k2[g]) - KBIAS_F) + cr0) + mk1;
                                kq.x[3] = tok1 * ((0.0625f * sq1) * (__int_as_float(k3[g]) - KBIAS_F) + cr1) + mk1;
                            } else {
                                kq.x[0] = tok0 * (sq0 * (__int_as_float(k0[g]) - KBIAS_F) + cr0);
                                kq.x[1] = tok0 * (sq1 * (__int_as_float(k1[g]) - KBIAS_F) + cr1);
                                kq.x[2] = tok1 * ((0.0625f * sq0) * (__int_as_float(k2[g]) - KBIAS_F) + cr0);
                                kq.x[3] = tok1 * ((0.0625f * sq1) * (__int_as_float(k3[g]) - KBIAS_F) + cr1);
                            }
                            P[g] = softmax_log2(g, kq);
                            P[g].x[0] = __hmul2(P[g].x[0], vs_b0);
                            P[g].x[1] = __hmul2(P[g].x[1], vs_b1);
                            pz[g][0] += kq.x[0] * vz_c.x + kq.x[2] * vz_c.y;
                            pz[g][1] += kq.x[1] * vz_c.x + kq.x[3] * vz_c.y;
                            const float2 pe0 = __half22float2(__hmul2(make_half2(kq.x[0], kq.x[2]), vs_c));
                            const float2 pe1 = __half22float2(__hmul2(make_half2(kq.x[1], kq.x[3]), vs_c));
                            ps[g][0] += pe0.x + pe0.y;
                            ps[g][1] += pe1.x + pe1.y;
                        }

                        // 2. Exact FP32-accum HMMA V.
                        const uint32_t magic = 0x64006400U;
#pragma unroll
                        for (int c = 0; c < NTC_E; ++c) {
                            T_A a;
                            sjfs_raw_pairs(vwp[c * WARP_SIZE], magic, a.x);
                            mma(acc[0][c], a, P[0]);
                            mma(acc[1][c], a, P[1]);
                        }
                    }

                    sjfs_mbar_arrive_warp(&s_empty[sl], lane);
                    if (++slc == G16) { slc = 0; ++gc; }
                }

                if (active && cur_id != INT_MIN) {
                    record_change(cur_rm, nullptr, false);
                }
            }
        }

        // Wait for all loader & compute warps before reusing SMEM for exact 16-tok strips.
        __syncthreads();

        // Phase 2: Cooperative HMMA exact 16-tok sink + ring/tree-branch strips (distributed across all splits!).
        if (n_ex > sp) {
            constexpr int XCH = EXACT_ROW_BYTES_H / 16; // 16 x 16B chunks per 128-half row
            const float tq6_mag = TQ6_CENTROIDS[32 + lane];
            const bool active = (warp < q_cnt);
            const int q_row   = active ? (q_beg + warp) : q_beg;
            const int hcol    = lane >> 2;
            const float * Qf0 = Q + (size_t) q_row * nb01_el + (size_t) (head0 + hcol) * nb02_el;
            const float * Qf1 = Q + (size_t) q_row * nb01_el + (size_t) (head0 + 8 + hcol) * nb02_el;
            const half * mrow_h = st.mask + (size_t) (q_row - st.n_q_offset) * st.nb31_el;

            auto stage_exact_half = [&](const char * rows, const size_t nb, const int type, const int buf) {
                char * dst_ring = s_ring + (size_t) buf * EXACT_BYTES_H;
                if (type == GGML_TYPE_TQ6_0) {
                    for (int q = tid; q < 16 * XCH; q += C::THREADS) {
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
                        *reinterpret_cast<uint4 *>(dst_ring + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7))) = pkt.u4;
                    }
                } else if (type == GGML_TYPE_F16) {
                    const uint32_t dst_s = sjfs_smem_u32(dst_ring);
                    for (int q = tid; q < 16 * XCH; q += C::THREADS) {
                        const int r  = q / XCH;
                        const int jl = q % XCH;
                        const int j  = half_side * XCH + jl;
                        cp_async_cg_16<0>(dst_s + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7)), rows + (size_t) r * nb + 16 * j);
                    }
                    asm volatile("cp.async.commit_group;" ::: "memory");
                    cp_async_wait_all();
                } else {
                    for (int q = tid; q < 16 * XCH; q += C::THREADS) {
                        const int r  = q / XCH;
                        const int jl = q % XCH;
                        const int j  = half_side * XCH + jl;
                        half2 * out = reinterpret_cast<half2 *>(dst_ring + r * EXACT_ROW_BYTES_H + 16 * (jl ^ (r & 7)));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            out[i] = fattn_sj_kvarn_ring_pair_warp(rows + (size_t) r * nb, 4 * j + i, type, 0.0f);
                        }
                    }
                }
            };

            auto exact_word = [&](const int r, const int cp_local, const int buf) -> uint32_t {
                return *reinterpret_cast<const uint32_t *>(
                    s_ring + (size_t) buf * EXACT_BYTES_H + r * EXACT_ROW_BYTES_H +
                    16 * ((cp_local >> 2) ^ (r & 7)) + 4 * (cp_local & 3));
            };

            for (int e = sp; e < n_ex; e += n_splits) {
                const int p0   = (e < n_ex_sink) ? (16 * e) : (kv.B + 16 * (e - n_ex_sink));
                const int row0 = (p0 < kv.S) ? p0 : (kv.S + (p0 - kv.S) % kv.cap);
                const bool f16_sink = (p0 < kv.S && kv.sink_type == GGML_TYPE_F16);
                const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, st.nb11, row0, false) : (Kh + (size_t) row0 * st.nb11);
                const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, st.nb21, row0, true)  : (Vh + (size_t) row0 * st.nb21);

                stage_exact_half(Kr, f16_sink ? (size_t) kv.sink_stride : (size_t) st.nb11, f16_sink ? GGML_TYPE_F16 : kv.type_k, 0);
                __syncthreads();

                T_B P[NG];
                if (active) {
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
                        const int ch = 16 * (CT0 + c) + 2 * (lane & 3);
                        const float2 q0a = __ldg(reinterpret_cast<const float2 *>(Qf0 + ch));
                        const float2 q0b = __ldg(reinterpret_cast<const float2 *>(Qf0 + ch + 8));
                        const float2 q1a = __ldg(reinterpret_cast<const float2 *>(Qf1 + ch));
                        const float2 q1b = __ldg(reinterpret_cast<const float2 *>(Qf1 + ch + 8));
                        T_B b0, b1;
                        b0.x[0] = __floats2half2_rn(q0a.x * scale_log2, q0a.y * scale_log2);
                        b0.x[1] = __floats2half2_rn(q0b.x * scale_log2, q0b.y * scale_log2);
                        b1.x[0] = __floats2half2_rn(q1a.x * scale_log2, q1a.y * scale_log2);
                        b1.x[1] = __floats2half2_rn(q1b.x * scale_log2, q1b.y * scale_log2);
                        mma(kq[0], a, b0);
                        mma(kq[1], a, b1);
                    }
                    const float mk0_r = __half2float(__ldg(&mrow_h[p0 + (lane >> 2)]));
                    const float mk1_r = __half2float(__ldg(&mrow_h[p0 + (lane >> 2) + 8]));
                    const float mk0   = isfinite(mk0_r) ? (mk0_r * SJFS_LOG2E) : -1e30f;
                    const float mk1   = isfinite(mk1_r) ? (mk1_r * SJFS_LOG2E) : -1e30f;
#pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        kq[g].x[0] += mk0; kq[g].x[1] += mk0; kq[g].x[2] += mk1; kq[g].x[3] += mk1;
                        float mx0 = fmaxf(kq[g].x[0], kq[g].x[2]);
                        float mx1 = fmaxf(kq[g].x[1], kq[g].x[3]);
#pragma unroll
                        for (int off = 4; off < WARP_SIZE; off <<= 1) {
                            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off, WARP_SIZE));
                            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off, WARP_SIZE));
                        }
                        const float nm0 = (mx0 > -1e20f) ? fmaxf(kq_max[g][0], mx0) : kq_max[g][0];
                        const float nm1 = (mx1 > -1e20f) ? fmaxf(kq_max[g][1], mx1) : kq_max[g][1];
                        if (__any_sync(0xFFFFFFFFu, nm0 != kq_max[g][0] || nm1 != kq_max[g][1])) {
                            const float sc0 = (kq_max[g][0] > -1e20f) ? exp2f(kq_max[g][0] - nm0) : 0.0f;
                            const float sc1 = (kq_max[g][1] > -1e20f) ? exp2f(kq_max[g][1] - nm1) : 0.0f;
                            kq_max[g][0] = nm0; kq_max[g][1] = nm1;
                            kq_sum[g][0] *= sc0; kq_sum[g][1] *= sc1;
#pragma unroll
                            for (int c = 0; c < NTC_E; ++c) {
                                acc[g][c].x[0] *= sc0; acc[g][c].x[1] *= sc1;
                                acc[g][c].x[2] *= sc0; acc[g][c].x[3] *= sc1;
                            }
                        }
                        kq[g].x[0] = (kq[g].x[0] > -1e20f) ? exp2f(kq[g].x[0] - nm0) : 0.0f;
                        kq[g].x[1] = (kq[g].x[1] > -1e20f) ? exp2f(kq[g].x[1] - nm1) : 0.0f;
                        kq[g].x[2] = (kq[g].x[2] > -1e20f) ? exp2f(kq[g].x[2] - nm0) : 0.0f;
                        kq[g].x[3] = (kq[g].x[3] > -1e20f) ? exp2f(kq[g].x[3] - nm1) : 0.0f;
                        kq_sum[g][0] += kq[g].x[0] + kq[g].x[2];
                        kq_sum[g][1] += kq[g].x[1] + kq[g].x[3];
                        P[g] = get_transposed(get_half2(kq[g]));
                    }
                }

                stage_exact_half(Vr, f16_sink ? (size_t) kv.sink_stride : (size_t) st.nb21, f16_sink ? GGML_TYPE_F16 : kv.type_v, 1);
                __syncthreads();
                if (active) {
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
                __syncthreads();
            }
        }

        // Epilogue: store unnormalized partials (contiguous along split axis).
        if (warp < q_cnt) {
            const int q_row = q_beg + warp;
#pragma unroll
            for (int g = 0; g < NG; ++g) {
#pragma unroll
                for (int off = 4; off < WARP_SIZE; off <<= 1) {
                    kq_sum[g][0] += __shfl_xor_sync(0xFFFFFFFFu, kq_sum[g][0], off, WARP_SIZE);
                    kq_sum[g][1] += __shfl_xor_sync(0xFFFFFFFFu, kq_sum[g][1], off, WARP_SIZE);
                }
#pragma unroll
                for (int l = 0; l < 4; l += 2) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = 2 * (lane & 3) + e;
                        const size_t po_idx = (((size_t) q_row * n_hkv_halves + h_idx) * 16 + (g * 8 + col)) * n_splits + sp;
                        float * pO = part_O + po_idx * DH;
#pragma unroll
                        for (int c = 0; c < NTC_E; ++c) {
                            pO[16 * c + (lane >> 2) + 8 * (l >> 1)] = acc[g][c].x[l + e];
                        }
                    }
                }
                if (lane < 4) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = 2 * lane + e;
                        const size_t po_idx = (((size_t) q_row * n_hkv_halves + h_idx) * 16 + (g * 8 + col)) * n_splits + sp;
                        part_L[po_idx] = make_float2(kq_max[g][e], kq_sum[g][e]);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q, part_O, part_L, streams, st_single, grptbl, grp_stream, scale_log2, M, n_head, n_hkv_halves, n_splits, nb01_el, nb02_el);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Exact row & partial sealed-record helpers for combine remainders
// (Uses canonical ggml_sj_kvarn::k_ch_idx / v_ch_idx permutations!)
// -----------------------------------------------------------------------------

static __device__ __forceinline__ void sjfs_decode_exact_row_4(
        const char * const rows,
        const size_t nb,
        const int type,
        const int row_idx,
        const int half_side,
        const int ln,
        const float tq6_mag,
        float4 & out_f) {
    const int d_base = half_side * DH + ln * 4;
    if (type == GGML_TYPE_F16) {
        const half2 * h2p = reinterpret_cast<const half2 *>(rows + (size_t) row_idx * nb + d_base * 2);
        const float2 f0 = __half22float2(h2p[0]);
        const float2 f1 = __half22float2(h2p[1]);
        out_f = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (type == GGML_TYPE_TQ6_0) {
        const int blk_idx = d_base >> 7;
        const int sub = (d_base & 127) >> 2;
        const block_tq6_0 * b = reinterpret_cast<const block_tq6_0 *>(rows + (size_t) row_idx * nb) + blk_idx;
        const float norm = __half2float(b->norm);
        const uint32_t qs = (uint32_t) (*reinterpret_cast<const uint16_t *>(b->qs + 2 * sub));
        const uint32_t qh = (uint32_t) b->qh[sub];
        const int q0 = (int) ((qs & 0xFu) | ((qh & 3u) << 4));
        const int q1 = (int) (((qs >> 4) & 0xFu) | (((qh >> 2) & 3u) << 4));
        const int q2 = (int) (((qs >> 8) & 0xFu) | (((qh >> 4) & 3u) << 4));
        const int q3 = (int) (((qs >> 12) & 0xFu) | (((qh >> 6) & 3u) << 4));
        out_f = make_float4(
            fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q0) * norm,
            fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q1) * norm,
            fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q2) * norm,
            fattn_sj_kvarn_tq6_centroid_shfl(tq6_mag, q3) * norm);
    } else {
        const char * row_ptr = rows + (size_t) row_idx * nb;
        const float2 p0 = __half22float2(fattn_sj_kvarn_ring_pair_warp(row_ptr, d_base / 2 + 0, type, 0.0f));
        const float2 p1 = __half22float2(fattn_sj_kvarn_ring_pair_warp(row_ptr, d_base / 2 + 1, type, 0.0f));
        out_f = make_float4(p0.x, p0.y, p1.x, p1.y);
    }
}

static __device__ __forceinline__ void sjfs_decode_body_strip_to_smem(
        const fattn_sj_kvarn_ctx & kv,
        const int half_side,
        const int rec_g,
        const int sl,
        const int tid,
        half2 s_kc[16][64],
        half2 s_vc[16][64]) {
    const int CT0 = half_side * NTC_E;
    const char * rec = fattn_sj_kvarn_rec(kv, rec_g);
    const uint32_t * k_strip = reinterpret_cast<const uint32_t *>(rec + sl * STRIP_BYTES + CT0 * 128);
    const uint32_t * v_strip = reinterpret_cast<const uint32_t *>(rec + sl * STRIP_BYTES + kv.v_payload + CT0 * 128);
    const half * k_scale = reinterpret_cast<const half *>(rec + kv.k_scale);
    const half * k_zero  = reinterpret_cast<const half *>(rec + kv.k_zero);
    const half * k_tok   = reinterpret_cast<const half *>(rec + kv.k_tok + sl * 32);
    const half * v_ch    = reinterpret_cast<const half *>(rec + kv.v_ch);
    const half * v_scale = reinterpret_cast<const half *>(rec + kv.v_scale + sl * 32);
    const half * v_zero  = reinterpret_cast<const half *>(rec + kv.v_zero  + sl * 32);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = lane >> 2;
    const int t0   = lane & 3;
    half * vc_h = reinterpret_cast<half *>(&s_vc[0][0]);

#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int c = warp + iter * 4;
        {
            const uint32_t x = k_strip[c * WARP_SIZE + lane];
            const float kt0 = __half2float(k_tok[r0]);
            const float kt1 = __half2float(k_tok[r0 + 8]);
            const int ch0 = 16 * c + 2 * t0;
            const int ch1 = ch0 + 8;
            const int kd00 = ggml_sj_kvarn::k_ch_idx(half_side * DH + ch0 + 0, D, kv.G, 4);
            const int kd01 = ggml_sj_kvarn::k_ch_idx(half_side * DH + ch0 + 1, D, kv.G, 4);
            const int kd10 = ggml_sj_kvarn::k_ch_idx(half_side * DH + ch1 + 0, D, kv.G, 4);
            const int kd11 = ggml_sj_kvarn::k_ch_idx(half_side * DH + ch1 + 1, D, kv.G, 4);
            const float ks00 = __half2float(k_scale[kd00]), kz00 = __half2float(k_zero[kd00]);
            const float ks01 = __half2float(k_scale[kd01]), kz01 = __half2float(k_zero[kd01]);
            const float ks10 = __half2float(k_scale[kd10]), kz10 = __half2float(k_zero[kd10]);
            const float ks11 = __half2float(k_scale[kd11]), kz11 = __half2float(k_zero[kd11]);

            s_kc[r0    ][ch0 >> 1] = __floats2half2_rn(((float) (x & 0xFu) * ks00 + kz00) * kt0, ((float) ((x >> 16) & 0xFu) * ks01 + kz01) * kt0);
            s_kc[r0 + 8][ch0 >> 1] = __floats2half2_rn(((float) ((x >> 4) & 0xFu) * ks00 + kz00) * kt1, ((float) ((x >> 20) & 0xFu) * ks01 + kz01) * kt1);
            s_kc[r0    ][ch1 >> 1] = __floats2half2_rn(((float) ((x >> 8) & 0xFu) * ks10 + kz10) * kt0, ((float) ((x >> 24) & 0xFu) * ks11 + kz11) * kt0);
            s_kc[r0 + 8][ch1 >> 1] = __floats2half2_rn(((float) ((x >> 12) & 0xFu) * ks10 + kz10) * kt1, ((float) ((x >> 28) & 0xFu) * ks11 + kz11) * kt1);
        }
        {
            const uint32_t x = v_strip[c * WARP_SIZE + lane];
            const int ch_lo = 16 * c + r0;
            const int ch_hi = ch_lo + 8;
            const float vc_lo = __half2float(v_ch[ggml_sj_kvarn::v_ch_idx(half_side * DH + ch_lo, D, kv.G, 4)]);
            const float vc_hi = __half2float(v_ch[ggml_sj_kvarn::v_ch_idx(half_side * DH + ch_hi, D, kv.G, 4)]);
            const int tk0 = 2 * t0;
            const int tk1 = tk0 + 8;
            const float vs00 = __half2float(v_scale[tk0 + 0]), vz00 = __half2float(v_zero[tk0 + 0]);
            const float vs01 = __half2float(v_scale[tk0 + 1]), vz01 = __half2float(v_zero[tk0 + 1]);
            const float vs10 = __half2float(v_scale[tk1 + 0]), vz10 = __half2float(v_zero[tk1 + 0]);
            const float vs11 = __half2float(v_scale[tk1 + 1]), vz11 = __half2float(v_zero[tk1 + 1]);

            vc_h[(tk0 + 0) * DH + ch_lo] = __float2half_rn(((float) (x & 0xFu) * vs00 + vz00) * vc_lo);
            vc_h[(tk0 + 0) * DH + ch_hi] = __float2half_rn(((float) ((x >> 4) & 0xFu) * vs00 + vz00) * vc_hi);
            vc_h[(tk1 + 0) * DH + ch_lo] = __float2half_rn(((float) ((x >> 8) & 0xFu) * vs10 + vz10) * vc_lo);
            vc_h[(tk1 + 0) * DH + ch_hi] = __float2half_rn(((float) ((x >> 12) & 0xFu) * vs10 + vz10) * vc_hi);
            vc_h[(tk0 + 1) * DH + ch_lo] = __float2half_rn(((float) ((x >> 16) & 0xFu) * vs01 + vz01) * vc_lo);
            vc_h[(tk0 + 1) * DH + ch_hi] = __float2half_rn(((float) ((x >> 20) & 0xFu) * vs01 + vz01) * vc_hi);
            vc_h[(tk1 + 1) * DH + ch_lo] = __float2half_rn(((float) ((x >> 24) & 0xFu) * vs11 + vz11) * vc_lo);
            vc_h[(tk1 + 1) * DH + ch_hi] = __float2half_rn(((float) ((x >> 28) & 0xFu) * vs11 + vz11) * vc_hi);
        }
    }
}

// -----------------------------------------------------------------------------
// 4x split combine kernel (COMBINE4X=true  -> grid=(M, n_hkv_halves, 4), 1 Q head/warp)
//                          (COMBINE4X=false -> grid=(M, n_hkv_halves, 1), 4 Q heads/warp)
// Merges n_splits partials (body + 16-tok exact strips) and folds ONLY unaligned remainders
// (<16 rows at end of sink/ring) or partial sealed records (when full_end < B).
// -----------------------------------------------------------------------------
template <bool COMBINE4X, int HALF_PARAM, bool USE_GRPTBL>
__launch_bounds__(128, 4)
static __global__ void flash_attn_ext_sj_kvarn_fast_combine(
        const float * __restrict__ Q,
        const float * __restrict__ part_O,
        const float2 * __restrict__ part_L,
        float * __restrict__ dst,
        const sjkvarn_split_stream_desc * __restrict__ streams,
        const sjkvarn_split_stream_desc st_single,
        const int32_t * __restrict__ grp_stream,
        const int32_t * __restrict__ row_group,
        const float scale_log2,
        const int32_t M,
        const int32_t n_head,
        const int32_t n_hkv_halves,
        const int32_t n_splits,
        const int32_t nb01_el,
        const int32_t nb02_el) {
#if defined(FLASH_ATTN_AVAILABLE)
    const int row   = (int) blockIdx.x;
    const int h_idx = (int) blockIdx.y;
    const int hgrp  = COMBINE4X ? (int) blockIdx.z : 0;
    if (row >= M) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int half_side = (HALF_PARAM < 0) ? (h_idx & 1) : HALF_PARAM;
    const int z_KV      = (HALF_PARAM < 0) ? (h_idx >> 1) : h_idx;
    const int head0     = (HALF_PARAM < 0) ? (z_KV * 32 + half_side * 16) : (z_KV * 16);
    const int other_off = (1 - half_side) * DH;
    const int self_off  = half_side * DH;

    constexpr int HEAD_ITERS = COMBINE4X ? 1 : 4;

    int st_idx = 0;
    if constexpr (USE_GRPTBL) {
        const int rg = row_group[row];
        if (rg < 0) {
            st_idx = -1;
        } else {
            st_idx = grp_stream[rg];
        }
    }
    if (st_idx < 0) {
        // Zero-fill padding/dummy rows rather than leaving stale data.
#pragma unroll
        for (int hi = 0; hi < HEAD_ITERS; ++hi) {
            const int wh = COMBINE4X ? (hgrp * 4 + warp) : (warp + hi * 4);
            float * out = dst + (size_t) row * nb01_el + (size_t) (head0 + wh) * nb02_el;
            reinterpret_cast<float4 *>(out + self_off)[lane]  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4 *>(out + other_off)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const sjkvarn_split_stream_desc st = USE_GRPTBL ? streams[st_idx] : st_single;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(st.body, st.desc, z_KV, D, 4, 4, st.nb12, st.nb22);
    const int far_end = st.desc[GGML_INKSJ_DESC_FLAGS] >> GGML_INKSJ_FAR_END_SHIFT;
    const int ex_end  = st.ex_end >= 0
        ? min(st.ex_end, st.n_kv)
        : (far_end > 0 ? min(st.n_kv, max(kv.B, far_end)) : st.n_kv);
    int full_end = st.full_end >= 0 ? min(st.full_end, kv.B) : kv.B;
    if (full_end < kv.S) {
        full_end = kv.S;
    }
    const int full_recs     = (kv.G >= 64) ? ((full_end - kv.S) / kv.G) : 0;
    const int partial_body0 = kv.S + full_recs * kv.G;
    const int sink_aligned  = (kv.S / 16) * 16;
    const int ex_aligned    = (ex_end > kv.B) ? (kv.B + ((ex_end - kv.B) / 16) * 16) : kv.B;
    const bool has_rem      = (partial_body0 < kv.B) || (sink_aligned < kv.S) || (ex_aligned < ex_end);

    float4 acc[HEAD_ITERS];
    float  m0[HEAD_ITERS];
    float  w0[HEAD_ITERS];

#pragma unroll
    for (int hi = 0; hi < HEAD_ITERS; ++hi) {
        const int wh = COMBINE4X ? (hgrp * 4 + warp) : (warp + hi * 4);
        const size_t base_row = ((size_t) row * n_hkv_halves + h_idx) * 16 + wh;

        float mx = NEG_INF_F;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float2 ml = part_L[base_row * n_splits + sp];
            if (ml.y > 0.0f && ml.x > mx) {
                mx = ml.x;
            }
        }
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float wsum = 0.0f;
        if (mx > NEG_INF_F * 0.5f) {
            for (int sp = 0; sp < n_splits; ++sp) {
                const float2 ml = part_L[base_row * n_splits + sp];
                if (ml.y <= 0.0f) {
                    continue;
                }
                const float w = exp2f(ml.x - mx);
                const float4 v = reinterpret_cast<const float4 *>(part_O + (base_row * n_splits + sp) * DH)[lane];
                a.x = fmaf(w, v.x, a.x);
                a.y = fmaf(w, v.y, a.y);
                a.z = fmaf(w, v.z, a.z);
                a.w = fmaf(w, v.w, a.w);
                wsum += w * ml.y;
            }
        }
        acc[hi] = a;
        m0[hi]  = mx;
        w0[hi]  = wsum;
    }

    // Fast path: no unaligned remainder or partial sealed record -> write immediately!
    if (has_rem) {
        const half * mrow_h = st.mask + (size_t) (row - st.n_q_offset) * st.nb31_el;
        const float tq6_mag = TQ6_CENTROIDS[32 + lane];
        float4 q0[HEAD_ITERS];
#pragma unroll
        for (int hi = 0; hi < HEAD_ITERS; ++hi) {
            const int wh = COMBINE4X ? (hgrp * 4 + warp) : (warp + hi * 4);
            const float4 qraw = reinterpret_cast<const float4 *>(Q + (size_t) row * nb01_el + (size_t) (head0 + wh) * nb02_el + self_off)[lane];
            q0[hi] = make_float4(qraw.x * scale_log2, qraw.y * scale_log2, qraw.z * scale_log2, qraw.w * scale_log2);
        }

        __shared__ __align__(16) half2 s_kc[16][64];
        __shared__ __align__(16) half2 s_vc[16][64];
        __shared__ float s_mk[16];

        auto fold_smem_chunk = [&](const int cnt) {
            __syncthreads();
            for (int kl = 0; kl < cnt; ++kl) {
                const float mk = s_mk[kl];
                if (mk <= -1e4f) {
                    continue;
                }
                const uint2 ku = reinterpret_cast<const uint2 *>(&s_kc[kl][lane * 2])[0];
                const uint2 vu = reinterpret_cast<const uint2 *>(&s_vc[kl][lane * 2])[0];
                const float2 kf0 = __half22float2(fattn_sj_kvarn_u32_as_half2(ku.x));
                const float2 kf1 = __half22float2(fattn_sj_kvarn_u32_as_half2(ku.y));
                const float2 vf0 = __half22float2(fattn_sj_kvarn_u32_as_half2(vu.x));
                const float2 vf1 = __half22float2(fattn_sj_kvarn_u32_as_half2(vu.y));
#pragma unroll
                for (int hi = 0; hi < HEAD_ITERS; ++hi) {
                    float d = fmaf(q0[hi].x, kf0.x, fmaf(q0[hi].y, kf0.y, fmaf(q0[hi].z, kf1.x, q0[hi].w * kf1.y)));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
                    }
                    const float sc = d + mk;
                    const float nm = (w0[hi] > 0.0f) ? fmaxf(m0[hi], sc) : sc;
                    const float al = (w0[hi] > 0.0f) ? exp2f(m0[hi] - nm) : 0.0f;
                    const float p  = exp2f(sc - nm);
                    acc[hi].x = fmaf(p, vf0.x, acc[hi].x * al);
                    acc[hi].y = fmaf(p, vf0.y, acc[hi].y * al);
                    acc[hi].z = fmaf(p, vf1.x, acc[hi].z * al);
                    acc[hi].w = fmaf(p, vf1.y, acc[hi].w * al);
                    w0[hi] = fmaf(w0[hi], al, p);
                    m0[hi] = nm;
                }
            }
            __syncthreads();
        };

        const char * Kh = st.K + (size_t) z_KV * st.nb12;
        const char * Vh = st.V + (size_t) z_KV * st.nb22;

        auto fold_exact_rem = [&](const int k_lo, const int k_hi) {
            const int cnt = k_hi - k_lo;
            if (cnt <= 0) {
                return;
            }
            if (tid < cnt) {
                const float m_raw = __half2float(__ldg(&mrow_h[k_lo + tid]));
                s_mk[tid] = isfinite(m_raw) ? (m_raw * SJFS_LOG2E) : -1e30f;
            }
            __syncthreads();
            for (int kl = warp; kl < cnt; kl += 4) {
                if (s_mk[kl] <= -1e4f) {
                    continue;
                }
                const int p = k_lo + kl;
                const int row0 = (p < kv.S) ? p : (kv.S + (p - kv.S) % kv.cap);
                const bool f16_sink = (p < kv.S && kv.sink_type == GGML_TYPE_F16);
                const char * Kr = f16_sink ? fattn_sj_kvarn_sink_row(Kh, kv, st.nb11, row0, false) : Kh;
                const char * Vr = f16_sink ? fattn_sj_kvarn_sink_row(Vh, kv, st.nb21, row0, true)  : Vh;
                const size_t k_nb = f16_sink ? (size_t) kv.sink_stride : (size_t) st.nb11;
                const size_t v_nb = f16_sink ? (size_t) kv.sink_stride : (size_t) st.nb21;
                const int k_type = f16_sink ? GGML_TYPE_F16 : kv.type_k;
                const int v_type = f16_sink ? GGML_TYPE_F16 : kv.type_v;
                float4 kf, vf;
                sjfs_decode_exact_row_4(Kr, k_nb, k_type, f16_sink ? 0 : row0, half_side, lane, tq6_mag, kf);
                sjfs_decode_exact_row_4(Vr, v_nb, v_type, f16_sink ? 0 : row0, half_side, lane, tq6_mag, vf);
                s_kc[kl][lane * 2 + 0] = __floats2half2_rn(kf.x, kf.y);
                s_kc[kl][lane * 2 + 1] = __floats2half2_rn(kf.z, kf.w);
                s_vc[kl][lane * 2 + 0] = __floats2half2_rn(vf.x, vf.y);
                s_vc[kl][lane * 2 + 1] = __floats2half2_rn(vf.z, vf.w);
            }
            fold_smem_chunk(cnt);
        };

        if (sink_aligned < kv.S) {
            fold_exact_rem(sink_aligned, kv.S);
        }
        if (partial_body0 < kv.B) {
            for (int p0 = partial_body0; p0 < kv.B; p0 += 16) {
                const int cnt = min(16, kv.B - p0);
                if (tid < cnt) {
                    const float m_raw = __half2float(__ldg(&mrow_h[p0 + tid]));
                    s_mk[tid] = isfinite(m_raw) ? (m_raw * SJFS_LOG2E) : -1e30f;
                }
                __syncthreads();
                bool any_vis = false;
                for (int i = 0; i < cnt; ++i) {
                    if (s_mk[i] > -1e4f) { any_vis = true; break; }
                }
                if (any_vis) {
                    const int off = p0 - kv.S;
                    sjfs_decode_body_strip_to_smem(kv, half_side, off / kv.G, (off % kv.G) / 16, tid, s_kc, s_vc);
                }
                fold_smem_chunk(cnt);
            }
        }
        if (ex_aligned < ex_end) {
            fold_exact_rem(ex_aligned, ex_end);
        }
    }

#pragma unroll
    for (int hi = 0; hi < HEAD_ITERS; ++hi) {
        const int wh = COMBINE4X ? (hgrp * 4 + warp) : (warp + hi * 4);
        const float inv = (w0[hi] > 0.0f) ? (1.0f / w0[hi]) : 0.0f;
        float * out = dst + (size_t) row * nb01_el + (size_t) (head0 + wh) * nb02_el;
        reinterpret_cast<float4 *>(out + self_off)[lane] = make_float4(
            acc[hi].x * inv, acc[hi].y * inv, acc[hi].z * inv, acc[hi].w * inv);
        reinterpret_cast<float4 *>(out + other_off)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#else
    GGML_UNUSED_VARS(Q, part_O, part_L, dst, streams, st_single, grp_stream, row_group, scale_log2, M, n_head, n_hkv_halves, n_splits, nb01_el, nb02_el);
    NO_DEVICE_CODE;
#endif
}

// -----------------------------------------------------------------------------
// Kernel attribute configuration & launch helpers
// -----------------------------------------------------------------------------

template <int A_W, int A_LD, int A_S, int MAX_BLK, int HALF_PARAM, bool USE_GRPTBL, bool CHECK_OPAQUE_MASK>
static void ensure_body_attrs(const int dev) {
    static bool init[GGML_CUDA_MAX_DEVICES] = {false};
    if (init[dev]) {
        return;
    }
    using C = PlanCfg<A_W, A_LD, A_S, MAX_BLK>;
    auto k = flash_attn_ext_sj_kvarn_fast_split_body<A_W, A_LD, A_S, MAX_BLK, HALF_PARAM, USE_GRPTBL, CHECK_OPAQUE_MASK>;
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    init[dev] = true;
}

template <int HALF_PARAM, bool USE_GRPTBL, bool CHECK_OPAQUE_MASK>
static void launch_body_and_combine(
        const float * Q,
        float * dst,
        float * part_O,
        float2 * part_L,
        const sjkvarn_split_stream_desc * d_streams,
        const sjkvarn_split_stream_desc st_single,
        const sjkvarn_kv_group_table * d_grptbl,
        const int32_t * d_grp_stream,
        const int32_t * d_row_group,
        const int M,
        const int n_groups,
        const int max_cnt_in_grp,
        const int n_head,
        const int n_hkv_halves,
        const int n_splits,
        const float scale_log2,
        const bool use_combine4x,
        const int nb01_el,
        const int nb02_el,
        cudaStream_t stream) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const dim3 grid(n_groups, n_splits, n_hkv_halves);

    if (max_cnt_in_grp <= 4) {
        ensure_body_attrs<4, 2, 4, 2, HALF_PARAM, USE_GRPTBL, CHECK_OPAQUE_MASK>(dev);
        const dim3 bdim(WARP_SIZE, Cfg4x2::WARPS, 1);
        flash_attn_ext_sj_kvarn_fast_split_body<4, 2, 4, 2, HALF_PARAM, USE_GRPTBL, CHECK_OPAQUE_MASK>
            <<<grid, bdim, Cfg4x2::SMEM_BYTES, stream>>>(
                Q, part_O, part_L, d_streams, st_single, d_grptbl, d_grp_stream,
                scale_log2, M, n_head, n_hkv_halves, n_splits, nb01_el, nb02_el);
    } else {
        ensure_body_attrs<8, 2, 4, 1, HALF_PARAM, USE_GRPTBL, CHECK_OPAQUE_MASK>(dev);
        const dim3 bdim(WARP_SIZE, Cfg8::WARPS, 1);
        flash_attn_ext_sj_kvarn_fast_split_body<8, 2, 4, 1, HALF_PARAM, USE_GRPTBL, CHECK_OPAQUE_MASK>
            <<<grid, bdim, Cfg8::SMEM_BYTES, stream>>>(
                Q, part_O, part_L, d_streams, st_single, d_grptbl, d_grp_stream,
                scale_log2, M, n_head, n_hkv_halves, n_splits, nb01_el, nb02_el);
    }

    if (use_combine4x) {
        const dim3 cgrid(M, n_hkv_halves, 4);
        flash_attn_ext_sj_kvarn_fast_combine<true, HALF_PARAM, USE_GRPTBL><<<cgrid, 128, 0, stream>>>(
            Q, part_O, part_L, dst, d_streams, st_single, d_grp_stream, d_row_group,
            scale_log2, M, n_head, n_hkv_halves, n_splits, nb01_el, nb02_el);
    } else {
        const dim3 cgrid(M, n_hkv_halves, 1);
        flash_attn_ext_sj_kvarn_fast_combine<false, HALF_PARAM, USE_GRPTBL><<<cgrid, 128, 0, stream>>>(
            Q, part_O, part_L, dst, d_streams, st_single, d_grp_stream, d_row_group,
            scale_log2, M, n_head, n_hkv_halves, n_splits, nb01_el, nb02_el);
    }
}

} // namespace fattn_sj_kvarn_fast_split

// -----------------------------------------------------------------------------
// Public C++ API
// -----------------------------------------------------------------------------

bool ggml_cuda_sjkvarn_fast_split_launch(
        const float * Q,
        float * dst,
        float * part_O,
        const size_t part_O_cap_elems,
        float2 * part_L,
        const size_t part_L_cap_elems,
        const sjkvarn_split_stream_desc * d_streams,
        const sjkvarn_split_stream_desc * h_streams,
        const int n_streams,
        const sjkvarn_kv_group_table * d_grptbl,
        const sjkvarn_kv_group_table * h_grptbl,
        const int32_t * d_grp_stream,
        const int32_t * d_row_group,
        const int M,
        const int n_hkv,
        const int half_param,
        const float scale,
        const int n_sms,
        const bool is_swa,
        const int override_combine4x,
        const int override_n_splits,
        cudaStream_t stream) {
    if (!ggml_cuda_sjkvarn_fast_split_enabled()) {
        return false;
    }
    if (!Q || !dst || !part_O || !part_L || !h_streams || n_streams <= 0 || M <= 0 || n_hkv <= 0) {
        return false;
    }
    if ((d_grptbl != nullptr) != (h_grptbl != nullptr)) {
        return false;
    }
    const bool use_grptbl = (d_grptbl != nullptr && h_grptbl != nullptr);
    if (use_grptbl) {
        if (!ggml_cuda_sjkvarn_kv_grptbl_enabled()) {
            return false;
        }
        if (!d_streams || !d_grp_stream || !d_row_group) {
            return false;
        }
    }
    const bool use_c4x     = (override_combine4x >= 0) ? (override_combine4x != 0) : ggml_cuda_sjkvarn_combine4x_enabled();
    const int n_hkv_halves = (half_param < 0) ? (n_hkv * 2) : n_hkv;
    const int n_head       = (half_param < 0) ? (n_hkv * 32) : (n_hkv * 16);
    const int nb01_el      = n_head * fattn_sj_kvarn_fast_split::D;
    const int nb02_el      = fattn_sj_kvarn_fast_split::D;
    const float scale_log2 = scale * fattn_sj_kvarn_fast_split::SJFS_LOG2E;

    int max_cnt = 0;
    int n_groups = 1;
    if (use_grptbl) {
        n_groups = h_grptbl->n_groups;
        if (n_groups <= 0 || n_groups > 128) {
            return false;
        }
        for (int g = 0; g < n_groups; ++g) {
            if (h_grptbl->cnt[g] == 0 || h_grptbl->cnt[g] > 8) {
                return false;
            }
            if ((int) h_grptbl->beg[g] + (int) h_grptbl->cnt[g] > M) {
                return false;
            }
            if ((int) h_grptbl->cnt[g] > max_cnt) {
                max_cnt = (int) h_grptbl->cnt[g];
            }
        }
    } else {
        max_cnt = std::min(M, 8);
        n_groups = (M + max_cnt - 1) / max_cnt;
    }

    int max_kv = 0;
    for (int s = 0; s < n_streams; ++s) {
        if (h_streams[s].n_kv <= 0 || h_streams[s].mask == nullptr) {
            return false;
        }
        if (h_streams[s].n_kv > max_kv) {
            max_kv = h_streams[s].n_kv;
        }
    }
    const int occ = (max_cnt <= 4) ? 2 : 1;
    const int n_splits = (override_n_splits > 0)
        ? override_n_splits
        : sjkvarn_pick_splits_floor(n_sms > 0 ? n_sms : 82, occ, n_groups, n_hkv_halves, max_kv, is_swa, 128);

    const size_t need_pL = (size_t) M * n_hkv_halves * 16 * n_splits;
    const size_t need_pO = need_pL * fattn_sj_kvarn_fast_split::DH;
    if (part_O_cap_elems < need_pO || part_L_cap_elems < need_pL) {
        return false;
    }

    if (use_grptbl) {
        if (half_param < 0) {
            fattn_sj_kvarn_fast_split::launch_body_and_combine<-1, true, false>(
                Q, dst, part_O, part_L, d_streams, h_streams[0], d_grptbl, d_grp_stream, d_row_group,
                M, n_groups, max_cnt, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
        } else if (half_param == 0) {
            fattn_sj_kvarn_fast_split::launch_body_and_combine<0, true, false>(
                Q, dst, part_O, part_L, d_streams, h_streams[0], d_grptbl, d_grp_stream, d_row_group,
                M, n_groups, max_cnt, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
        } else {
            fattn_sj_kvarn_fast_split::launch_body_and_combine<1, true, false>(
                Q, dst, part_O, part_L, d_streams, h_streams[0], d_grptbl, d_grp_stream, d_row_group,
                M, n_groups, max_cnt, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
        }
    } else {
        if (half_param < 0) {
            fattn_sj_kvarn_fast_split::launch_body_and_combine<-1, false, false>(
                Q, dst, part_O, part_L, nullptr, h_streams[0], nullptr, nullptr, nullptr,
                M, n_groups, max_cnt, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
        } else if (half_param == 0) {
            fattn_sj_kvarn_fast_split::launch_body_and_combine<0, false, false>(
                Q, dst, part_O, part_L, nullptr, h_streams[0], nullptr, nullptr, nullptr,
                M, n_groups, max_cnt, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
        } else {
            fattn_sj_kvarn_fast_split::launch_body_and_combine<1, false, false>(
                Q, dst, part_O, part_L, nullptr, h_streams[0], nullptr, nullptr, nullptr,
                M, n_groups, max_cnt, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_fattn_sj_kvarn_fast_split_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const int half) {
    if (!ggml_cuda_sjkvarn_fast_split_enabled()) {
        return false;
    }
    // Honor baseline IMMA switches so users can still fall back cleanly.
    static const int imma_mode = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_IMMA");
        if (!e || !*e) return ggml_defaults_legacy() ? 0 : 2;
        return atoi(e);
    }();
    static const int imma_min_nq = [] {
        const char * e = getenv("GGML_SJKVARN_GQA16H_IMMA_MIN_NQ");
        return e && *e ? std::max(1, atoi(e)) : 3;
    }();
    if (imma_mode != 2) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask || Q->ne[0] != 256 || Q->ne[3] != 1) {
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
    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // Restrict ggml hook to M = max(3, imma_min_nq)..8 where fast4x2 / fast8 match or beat gqa16h-imma
    // without wasting warps (M=1..2) or re-reading the KV body twice (M=9..16).
    const int M = (int) Q->ne[1];
    if (M < std::max(3, imma_min_nq) || M > 8) {
        return false;
    }
    // Real attended KV length lives in op_params[6], NOT K->ne[1] (which is the sink+ring buffer size).
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    if (n_kv <= 0 || mask->ne[0] < n_kv) {
        return false;
    }
    if (K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) {
        return false;
    }
    const int gqa = (int) (Q->ne[2] / K->ne[2]);
    const bool packed32 = (half < 0 && gqa == 32 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst));
    const bool split16  = (half >= 0 && gqa == 16);
    if (!packed32 && !split16) {
        return false;
    }
    if (Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || (Q->nb[1] % sizeof(float)) != 0 || (Q->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (mask->nb[1] % sizeof(__half) != 0 || mask->ne[1] < M) {
        return false;
    }
    if (K->nb[1] > INT32_MAX || K->nb[2] > INT32_MAX || V->nb[1] > INT32_MAX || V->nb[2] > INT32_MAX) {
        return false;
    }
    if (Q->nb[1] > INT32_MAX || Q->nb[2] > INT32_MAX || mask->nb[1] > INT32_MAX) {
        return false;
    }
    if (dst->ne[3] != 1 || dst->ne[2] != M ||
            dst->nb[1] != (size_t) Q->ne[0] * sizeof(float) ||
            dst->nb[2] != (size_t) Q->ne[0] * Q->ne[2] * sizeof(float) ||
            Q->nb[1] != dst->nb[2] || Q->nb[2] != dst->nb[1]) {
        return false;
    }
    // Also verify Q->ne[1] matches expected strides (G < 64 is routed cleanly to combine on device).

    const int half_param   = packed32 ? -1 : half;
    const int n_hkv        = (int) K->ne[2];
    const int n_hkv_halves = packed32 ? (n_hkv * 2) : n_hkv;
    const int n_head       = (int) Q->ne[2];
    const int n_groups     = 1;
    const int occ          = (M <= 4) ? 2 : 1;
    const int n_sms        = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_splits     = sjkvarn_pick_splits_floor(n_sms, occ, n_groups, n_hkv_halves, n_kv, false, 128);

    const size_t need_smem = (M <= 4) ? fattn_sj_kvarn_fast_split::Cfg4x2::SMEM_BYTES
                                      : fattn_sj_kvarn_fast_split::Cfg8::SMEM_BYTES;
    if (need_smem > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }

    sjkvarn_split_stream_desc h_st;
    h_st.body       = ggml_cuda_qsa_resident_body(dst->src[5]);
    h_st.desc       = (const int32_t *) dst->src[6]->data;
    h_st.K          = (const char *) K->data;
    h_st.V          = (const char *) V->data;
    h_st.mask       = (const __half *) mask->data;
    h_st.n_kv       = n_kv;
    h_st.full_end   = -1; // derive from desc[B]; CHECK_OPAQUE_MASK=true prefetches mask before K IMMA
    h_st.ex_end     = -1;
    h_st.nb11       = (int32_t) K->nb[1];
    h_st.nb12       = (int32_t) K->nb[2];
    h_st.nb21       = (int32_t) V->nb[1];
    h_st.nb22       = (int32_t) V->nb[2];
    h_st.nb31_el    = (int32_t) (mask->nb[1] / sizeof(__half));
    h_st.n_q_offset = 0;

    cudaStream_t stream = ctx.stream();
    const size_t need_pL = (size_t) M * n_hkv_halves * 16 * n_splits;
    ggml_cuda_pool_alloc<float>  part_O(ctx.pool(), need_pL * fattn_sj_kvarn_fast_split::DH);
    ggml_cuda_pool_alloc<float2> part_L(ctx.pool(), need_pL);

    const bool use_c4x = ggml_cuda_sjkvarn_combine4x_enabled();
    const float scale_log2 = scale * fattn_sj_kvarn_fast_split::SJFS_LOG2E;
    const int nb01_el = (int) (Q->nb[1] / sizeof(float));
    const int nb02_el = (int) (Q->nb[2] / sizeof(float));

    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("SJKVARN FAST-SPLIT ENGAGED: M=%d n_hkv=%d n_kv=%d half=%d n_splits=%d combine4x=%d\n",
            M, n_hkv, n_kv, half_param, n_splits, (int) use_c4x);
    }

    if (half_param < 0) {
        fattn_sj_kvarn_fast_split::launch_body_and_combine<-1, false, true>(
            (const float *) Q->data, (float *) dst->data, part_O.ptr, part_L.ptr,
            nullptr, h_st, nullptr, nullptr, nullptr,
            M, n_groups, M, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
    } else if (half_param == 0) {
        fattn_sj_kvarn_fast_split::launch_body_and_combine<0, false, true>(
            (const float *) Q->data, (float *) dst->data, part_O.ptr, part_L.ptr,
            nullptr, h_st, nullptr, nullptr, nullptr,
            M, n_groups, M, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
    } else {
        fattn_sj_kvarn_fast_split::launch_body_and_combine<1, false, true>(
            (const float *) Q->data, (float *) dst->data, part_O.ptr, part_L.ptr,
            nullptr, h_st, nullptr, nullptr, nullptr,
            M, n_groups, M, n_head, n_hkv_halves, n_splits, scale_log2, use_c4x, nb01_el, nb02_el, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int ggml_cuda_sjkvarn_fast_split_get_attrs(
        const int device,
        sjkvarn_fast_split_attrs * out_attrs,
        const int max_attrs) {
    if (!out_attrs || max_attrs < 6) {
        return 0;
    }
    using namespace fattn_sj_kvarn_fast_split;
    ensure_body_attrs<4, 2, 4, 2, 0, false, false>(device);
    ensure_body_attrs<8, 2, 4, 1, 0, false, false>(device);
    ensure_body_attrs<4, 2, 4, 2, 0, true,  false>(device);
    ensure_body_attrs<4, 2, 4, 2, 0, false, true >(device);
    ensure_body_attrs<8, 2, 4, 1, 0, false, true >(device);
    auto fill = [&](const int idx, const char * name, const void * fn, const int thr, const size_t smem) {
        cudaFuncAttributes a;
        CUDA_CHECK(cudaFuncGetAttributes(&a, fn));
        int occ = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, thr, smem));
        out_attrs[idx] = { name, a.numRegs, a.localSizeBytes, smem, occ };
    };
    fill(0, "fast4x2_body",   reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_fast_split_body<4, 2, 4, 2, 0, false, false>), Cfg4x2::THREADS, Cfg4x2::SMEM_BYTES);
    fill(1, "fast8_body",     reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_fast_split_body<8, 2, 4, 1, 0, false, false>), Cfg8::THREADS,   Cfg8::SMEM_BYTES);
    fill(2, "fast4x2_grptbl", reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_fast_split_body<4, 2, 4, 2, 0, true,  false>), Cfg4x2::THREADS, Cfg4x2::SMEM_BYTES);
    fill(3, "fast4x2_opaque", reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_fast_split_body<4, 2, 4, 2, 0, false, true >), Cfg4x2::THREADS, Cfg4x2::SMEM_BYTES);
    fill(4, "fast8_opaque",   reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_fast_split_body<8, 2, 4, 1, 0, false, true >), Cfg8::THREADS,   Cfg8::SMEM_BYTES);
    fill(5, "combine4x",      reinterpret_cast<const void *>(flash_attn_ext_sj_kvarn_fast_combine<true, 0, false>), 128, 0);
    return 6;
}
