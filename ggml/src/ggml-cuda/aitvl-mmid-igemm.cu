// Batched, CUDA-graph-safe on-the-fly IGEMM prefill for MoE MUL_MAT_ID across all 8 Vernier formats:
//   AIT175V (138), AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137),
//   AIT3V2 (139), AIT35V2 (140), AIT25V2 (141) on Ampere SM 8.0 / 8.6.
//
// Pipeline (0 D2H syncs, 0 stream syncs, 100% CUDA-graph-safe):
//   1. k_aitvl_mmid_prep_x: H256-rotate and INT8-quantize X [n_x, K] -> natural Xq [n_x, K], Xd/Xs [n_x, n_h256].
//      Reuses aitvl_pc::acquire(LAYOUT_NATURAL) so sibling gate/up projections share prepped activations
//      outside CUDA graph capture (and always bypasses cache during capture).
//   2. Device-side expert grouping + tile-list builder:
//      - Fast single-CTA path for E <= 1024 && P <= 4096 (counts, prefix-scans, emits tiles, scatters pairs,
//        and tracks invalid/skipped routes ex < 0 || ex >= E in 1 kernel launch, 0 memset).
//      - General multi-CTA path for larger E or P (1 memset + count + scan + scatter).
//      Emits fixed-width expert tiles (expert, start, cnt <= BN) with max_tiles = ceil(P/BN) + min(E, P).
//   3. k_aitvl_mmid_igemm_otf<FMT, R, BN>: BM=128 x BN={64,128}, 8 warps, 3-stage cp.async X ring
//      gathered directly from Xq via pair_x_row[] (zero X compaction copy), 2-stage compressed-weight ring
//      with L2::evict_normal, 2-stage decoded A-fragment ring interleaved with MMAs, warp-uniform nt skip
//      for unused 8-token column groups inside partial tiles, and scatter-store via precomputed pair_y_off[].
//   4. k_aitvl_mmid_zero_skipped: immediate no-op when *d_num_skipped == 0; zeroes invalid routes otherwise.
//
// Zero competitor names.

#include "aitvl-mmid-igemm.cuh"
#include "aitvl-prep-cache.cuh"
#include "ggml-defaults.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace aitvl_mmid_ig {

constexpr int BM      = 128;
constexpr int SLABS   = BM / 16;   // 8
constexpr int THREADS = 256;       // 8 warps
constexpr int STAGES  = 3;
constexpr int A_BYTES = SLABS * 2048; // 16,384 B
constexpr int SC_D    = SLABS * 16 * 2; // 256 B (cached AIT25V segment FP16 scales)

enum fmt_id : int {
    FMT_175 = 0, FMT_2 = 1, FMT_25 = 2, FMT_3 = 3, FMT_35 = 4,
    FMT_3V2 = 5, FMT_35V2 = 6, FMT_25V2 = 7
};

template <int FMT>
static constexpr __host__ __device__ float neg_centre() {
    return FMT == FMT_175  ? -AIT175V_CENTRE :
           FMT == FMT_3    ? -AIT3V_CENTRE   :
           FMT == FMT_3V2  ? -AIT3V2_CENTRE  :
           FMT == FMT_35V2 ? -AIT35V2_CENTRE :
           FMT == FMT_25V2 ? -AIT25V2_CENTRE : -30.0f;
}

template <int FMT>
static constexpr __host__ __device__ int otf_w_slab_bytes() {
    return FMT == FMT_175  ?  512 :
           FMT == FMT_2    ?  576 :
           FMT == FMT_25   ?  704 :
           FMT == FMT_25V2 ?  704 :
           FMT == FMT_3    ?  832 :
                             1024;
}

template <int FMT, int BN>
static constexpr __host__ __device__ int otf_smem_bytes() {
    constexpr int X_BYTES = BN * 128;
    constexpr int SC_X    = 2 * BN * 4;
    constexpr int W_RING  = 2 * SLABS * otf_w_slab_bytes<FMT>();
    return STAGES * X_BYTES + 2 * A_BYTES + W_RING + 2 * SC_X + SC_D;
}

static_assert(otf_smem_bytes<FMT_175,  64>() <= 101376, "AIT175V MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_2,    64>() <= 101376, "AIT2V   MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_25,   64>() <= 101376, "AIT25V  MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_3,    64>() <= 101376, "AIT3V   MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_35,   64>() <= 101376, "AIT35V  MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_3V2,  64>() <= 101376, "AIT3V2  MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_35V2, 64>() <= 101376, "AIT35V2 MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_25V2, 64>() <= 101376, "AIT25V2 MMID BN=64 SMEM");
static_assert(otf_smem_bytes<FMT_175, 128>() <= 101376, "AIT175V MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_2,   128>() <= 101376, "AIT2V   MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_25,  128>() <= 101376, "AIT25V  MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_3,   128>() <= 101376, "AIT3V   MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_35,  128>() <= 101376, "AIT35V  MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_3V2, 128>() <= 101376, "AIT3V2  MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_35V2,128>() <= 101376, "AIT35V2 MMID BN=128 SMEM");
static_assert(otf_smem_bytes<FMT_25V2,128>() <= 101376, "AIT25V2 MMID BN=128 SMEM");

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__constant__ static const uint32_t c_ait3_k0[4] = { AIT3V_K0_0, AIT3V_K0_1, AIT3V_K0_2, AIT3V_K0_3 };
__constant__ static const uint32_t c_ait3_k1[4] = { AIT3V_K1_0, AIT3V_K1_1, AIT3V_K1_2, AIT3V_K1_3 };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
}

static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ uint64_t l2_pol_evict_normal() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void cp_async16(void * dst, const void * src, bool ok) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async16_pol(void * dst, const void * src, bool ok, uint64_t pol) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 16 : 0), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async8_pol(void * dst, const void * src, bool ok, uint64_t pol) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 8 : 0) : "memory");
#else
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 8 : 0), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async4_pol(void * dst, const void * src, bool ok, uint64_t pol) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 4 : 0) : "memory");
#else
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(sa), "l"(src), "r"(ok ? 4 : 0), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async4(void * dst, const void * src, bool ok) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(src), "r"(ok ? 4 : 0) : "memory");
}

static __device__ __forceinline__ float4 ld_global_cs_f4(const float4 * p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa) : "memory");
}

static __device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// H256-rotate and quantize X [n_x, K] -> natural-order Xq [n_x, K], Xd/Xs [n_x, n_h256].
template <bool EVICT_X>
static __global__ void __launch_bounds__(128) k_aitvl_mmid_prep_x(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xd,
        float       * __restrict__ Xs,
        int K) {
    __shared__ __align__(16) float sx[4][288];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_h256 = K >> 8;
    const int hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int tok = blockIdx.y;
    const int64_t row = (int64_t) tok * K + (hb << 8);
    const int64_t job = (int64_t) tok * n_h256 + hb;

    float * s = sx[warp];
    const int s_st = (lane << 2) + ((lane >> 3) << 2);
    const int s_ld = (lane << 3) + ((lane >> 2) << 2);
    const float4 * xp = reinterpret_cast<const float4 *>(X + row);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EVICT_X) {
        *reinterpret_cast<float4 *>(s + s_st) = ld_global_cs_f4(xp + lane);
        *reinterpret_cast<float4 *>(s + 144 + s_st) = ld_global_cs_f4(xp + 32 + lane);
    } else {
        *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
        *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
    }
#else
    *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
    *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
#endif
    __syncwarp();
    const float4 f0 = *reinterpret_cast<const float4 *>(s + s_ld);
    const float4 f1 = *reinterpret_cast<const float4 *>(s + s_ld + 4);
    const uint32_t sw = c_sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm),
        f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm),
        f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm),
        f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm),
        f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm),
        f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm),
        f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm),
        f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm)
    };
    float t0, t1;
    t0=v[0]+v[1];t1=v[0]-v[1];v[0]=t0;v[1]=t1; t0=v[2]+v[3];t1=v[2]-v[3];v[2]=t0;v[3]=t1;
    t0=v[4]+v[5];t1=v[4]-v[5];v[4]=t0;v[5]=t1; t0=v[6]+v[7];t1=v[6]-v[7];v[6]=t0;v[7]=t1;
    t0=v[0]+v[2];t1=v[0]-v[2];v[0]=t0;v[2]=t1; t0=v[1]+v[3];t1=v[1]-v[3];v[1]=t0;v[3]=t1;
    t0=v[4]+v[6];t1=v[4]-v[6];v[4]=t0;v[6]=t1; t0=v[5]+v[7];t1=v[5]-v[7];v[5]=t0;v[7]=t1;
    t0=v[0]+v[4];t1=v[0]-v[4];v[0]=t0;v[4]=t1; t0=v[1]+v[5];t1=v[1]-v[5];v[1]=t0;v[5]=t1;
    t0=v[2]+v[6];t1=v[2]-v[6];v[2]=t0;v[6]=t1; t0=v[3]+v[7];t1=v[3]-v[7];v[3]=t0;v[7]=t1;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float d_x   = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int sum_q = 0;
    uint32_t qv[2] = { 0u, 0u };
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += qi;
        qv[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) qi) << ((k & 3) << 3);
    }
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    *reinterpret_cast<uint2 *>(Xq + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    if (lane == 0) {
        Xd[job] = d_x;
        Xs[job] = (float) sum_q * d_x;
    }
}

static __device__ __forceinline__ int64_t mmid_x_row(int64_t tok, int64_t s, int64_t ne11) {
    const int64_t s_idx = (ne11 == 1) ? 0 : (s < ne11 ? s : (s % ne11));
    return tok * ne11 + s_idx;
}

static __device__ __forceinline__ int block_excl_scan_256(int val, int & block_total, int * s_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int v = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xFFFFFFFFu, v, d);
        if (lane >= d) v += o;
    }
    if (lane == 31) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 8) ? s_warp[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int o = __shfl_up_sync(0xFFFFFFFFu, wv, d);
            if (lane >= d) wv += o;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    block_total = s_warp[7];
    const int warp_off = (warp == 0) ? 0 : s_warp[warp - 1];
    return warp_off + (v - val);
}

// Single-CTA fast grouping + tile emission for E <= 1024 && P <= 4096 (0 memset, 0 D2H sync).
template <int BN>
static __global__ void __launch_bounds__(256) k_aitvl_mmid_build_plan(
        const uint8_t * __restrict__ ids_raw,
        int32_t * __restrict__ d_pair_x_row,
        int64_t * __restrict__ d_pair_y_off,
        int32_t * __restrict__ d_skipped,
        uint3   * __restrict__ d_tiles,
        int32_t * __restrict__ d_num_tiles,
        int32_t * __restrict__ d_num_skipped,
        int E, int P, int64_t n_used, int64_t ne11,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f) {
    __shared__ int s_cnt[1024];
    __shared__ int s_off[1024];
    __shared__ int s_warp_c[8];
    __shared__ int s_warp_t[8];
    __shared__ int s_run_off;
    __shared__ int s_run_tile;

    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        *d_num_skipped = 0;
        s_run_off = 0;
        s_run_tile = 0;
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        const int64_t tok = (int64_t) p / n_used;
        const int64_t s   = (int64_t) p - tok * n_used;
        const int32_t ex  = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
        if (ex >= 0 && ex < E) {
            atomicAdd(&s_cnt[ex], 1);
        }
    }
    __syncthreads();

    for (int e0 = 0; e0 < E; e0 += 256) {
        const int e = e0 + tid;
        const int c = (e < E) ? s_cnt[e] : 0;
        const int nt = (c > 0) ? ((c + BN - 1) / BN) : 0;
        int tot_c = 0, tot_t = 0;
        const int eo = block_excl_scan_256(c, tot_c, s_warp_c);
        const int to = block_excl_scan_256(nt, tot_t, s_warp_t);
        const int base_off  = s_run_off;
        const int base_tile = s_run_tile;
        if (e < E) {
            s_off[e] = base_off + eo;
            for (int t = 0; t < nt; ++t) {
                const int off = t * BN;
                const int cnt = min(BN, c - off);
                d_tiles[base_tile + to + t] = make_uint3((uint32_t) e, (uint32_t) (base_off + eo + off), (uint32_t) cnt);
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_run_off  = base_off  + tot_c;
            s_run_tile = base_tile + tot_t;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_num_tiles = s_run_tile;
    }

    for (int p = tid; p < P; p += 256) {
        const int64_t tok = (int64_t) p / n_used;
        const int64_t s   = (int64_t) p - tok * n_used;
        const int32_t ex  = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
        if (ex < 0 || ex >= E) {
            const int sk = atomicAdd(d_num_skipped, 1);
            d_skipped[sk] = p;
        } else {
            const int pos = atomicAdd(&s_off[ex], 1);
            d_pair_x_row[pos] = (int32_t) mmid_x_row(tok, s, ne11);
            d_pair_y_off[pos] = tok * y_nb2_f + s * y_nb1_f;
        }
    }
}

// Multi-CTA fallback grouping for large E (> 1024) or large P (> 4096).
static __global__ void __launch_bounds__(256) k_aitvl_mmid_count(
        const uint8_t * __restrict__ ids_raw,
        int32_t * __restrict__ d_cnt,
        int32_t * __restrict__ d_skipped,
        int32_t * __restrict__ d_num_skipped,
        int E, int P, int64_t n_used, int64_t ids_nb0, int64_t ids_nb1) {
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= P) return;
    const int64_t tok = (int64_t) p / n_used;
    const int64_t s   = (int64_t) p - tok * n_used;
    const int32_t ex  = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex < 0 || ex >= E) {
        const int sk = atomicAdd(d_num_skipped, 1);
        d_skipped[sk] = p;
    } else {
        atomicAdd(&d_cnt[ex], 1);
    }
}

template <int BN>
static __global__ void __launch_bounds__(256) k_aitvl_mmid_scan(
        const int32_t * __restrict__ d_cnt,
        int32_t * __restrict__ d_cur,
        uint3   * __restrict__ d_tiles,
        int32_t * __restrict__ d_num_tiles,
        int E) {
    __shared__ int s_warp_c[8];
    __shared__ int s_warp_t[8];
    __shared__ int s_run_off;
    __shared__ int s_run_tile;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_run_off = 0;
        s_run_tile = 0;
    }
    __syncthreads();
    for (int e0 = 0; e0 < E; e0 += 256) {
        const int e = e0 + tid;
        const int c = (e < E) ? d_cnt[e] : 0;
        const int nt = (c > 0) ? ((c + BN - 1) / BN) : 0;
        int tot_c = 0, tot_t = 0;
        const int eo = block_excl_scan_256(c, tot_c, s_warp_c);
        const int to = block_excl_scan_256(nt, tot_t, s_warp_t);
        const int base_off  = s_run_off;
        const int base_tile = s_run_tile;
        if (e < E) {
            d_cur[e] = base_off + eo;
            for (int t = 0; t < nt; ++t) {
                const int off = t * BN;
                const int cnt = min(BN, c - off);
                d_tiles[base_tile + to + t] = make_uint3((uint32_t) e, (uint32_t) (base_off + eo + off), (uint32_t) cnt);
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_run_off  = base_off  + tot_c;
            s_run_tile = base_tile + tot_t;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_num_tiles = s_run_tile;
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_mmid_scatter(
        const uint8_t * __restrict__ ids_raw,
        int32_t * __restrict__ d_cur,
        int32_t * __restrict__ d_pair_x_row,
        int64_t * __restrict__ d_pair_y_off,
        int E, int P, int64_t n_used, int64_t ne11,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f) {
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= P) return;
    const int64_t tok = (int64_t) p / n_used;
    const int64_t s   = (int64_t) p - tok * n_used;
    const int32_t ex  = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex >= 0 && ex < E) {
        const int pos = atomicAdd(&d_cur[ex], 1);
        d_pair_x_row[pos] = (int32_t) mmid_x_row(tok, s, ne11);
        d_pair_y_off[pos] = tok * y_nb2_f + s * y_nb1_f;
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_mmid_zero_skipped(
        const int32_t * __restrict__ d_skipped,
        const int32_t * __restrict__ d_num_skipped,
        float * __restrict__ Y,
        int M, int64_t n_used, int64_t y_nb1_f, int64_t y_nb2_f) {
    const int n_sk = *d_num_skipped;
    if (n_sk <= (int) blockIdx.y) return;
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= M) return;
    for (int i = (int) blockIdx.y; i < n_sk; i += (int) gridDim.y) {
        const int64_t p   = d_skipped[i];
        const int64_t tok = p / n_used;
        const int64_t s   = p - tok * n_used;
        Y[tok * y_nb2_f + s * y_nb1_f + r] = 0.0f;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t ih4_alt_3v2_q4(uint32_t st0, uint32_t st1) {
    const uint32_t p0 = (st0 & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = (st1 & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}

static __device__ __forceinline__ uint32_t ih4_alt_35v2_q4(uint32_t st0, uint32_t st1) {
    const uint32_t p0 = (st0 & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = (st1 & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}

static __device__ __forceinline__ uint32_t ih4_alt_25v2_q4(uint32_t st0, uint32_t st1) {
    const uint32_t p0 = (st0 & AIT25V2_MASK) * AIT25V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = (st1 & AIT25V2_MASK) * AIT25V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}

template <int FMT>
static __device__ __forceinline__ float load_row_scale(const uint8_t * W, int slab, int r_in, int K) {
    if constexpr (FMT == FMT_175) {
        const size_t pay_b = (size_t) (K >> 8) * AIT175V_BLOCK_BYTES;
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 96u) + pay_b + 64u);
        return __half2float(__ldg(d + r_in));
    } else if constexpr (FMT == FMT_2) {
        const size_t pay_b = (size_t) 16 * (K >> 2);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 96u) + pay_b + 64u);
        return __half2float(__ldg(d + r_in));
    } else if constexpr (FMT == FMT_3 || FMT == FMT_3V2) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1536u);
        const half * d = reinterpret_cast<const half *>(W + (size_t) slab * (pay_b + 32u) + pay_b);
        return __half2float(__ldg(d + r_in));
    } else if constexpr (FMT == FMT_25V2) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1280u);
        const float * d = reinterpret_cast<const float *>(W + (size_t) slab * (pay_b + 64u) + pay_b);
        return __ldg(d + r_in);
    } else {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1792u);
        const float * d = reinterpret_cast<const float *>(W + (size_t) slab * (pay_b + 64u) + pay_b);
        return __ldg(d + r_in);
    }
}

template <int FMT, int R>
static __device__ __forceinline__ void otf_load_w_slab(
        uint8_t       * w_smem,
        const uint8_t * W,
        int slab, bool ok, int kc, int nk, int K, int lane, uint64_t l2_pol) {
    if constexpr (FMT == FMT_175) {
        const int n_blk  = K >> 8;
        const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
        const size_t slab_b = pay_b + 96u;
        const int blk  = kc >> 1;
        const int half = kc & 1;
        const uint8_t * sp = ok ? (W + (size_t) slab * slab_b) : W;
        const uint8_t * bp = ok ? (sp + (size_t) blk * AIT175V_BLOCK_BYTES) : W;
        if (lane < 16) {
            const uint8_t * src = W;
            if (ok) {
                if (half == 0) {
                    src = bp + lane * 16;
                } else if (lane < 12) {
                    src = bp + 192u + lane * 16;
                } else {
                    const uint8_t * nxt = (blk + 1 < n_blk) ? (bp + AIT175V_BLOCK_BYTES) : (sp + pay_b);
                    src = nxt + (lane - 12) * 16;
                }
            }
            cp_async16_pol(w_smem + lane * 16, src, ok, l2_pol);
        } else {
            const int idx = lane - 16;
            const uint8_t * src = ok ? (bp + AIT175V_COARSE_BYTES + (size_t) half * 256u + idx * 16) : W;
            cp_async16_pol(w_smem + 256 + idx * 16, src, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_2) {
        const int n_steps = K >> 2;
        const size_t pay_b  = (size_t) 16 * n_steps;
        const size_t slab_b = pay_b + 96u;
        const uint8_t * sp = ok ? (W + (size_t) slab * slab_b) : W;
        const int r   = lane >> 1;
        const int c16 = lane & 1;
        const uint8_t * psrc = ok ? (sp + (size_t) r * n_steps + (size_t) kc * 32u + c16 * 16) : W;
        cp_async16_pol(w_smem + lane * 16, psrc, ok, l2_pol);
        if (lane < 16) {
            const uint8_t * hsrc = ok
                ? ((kc + 1 < nk) ? (sp + (size_t) lane * n_steps + (size_t) kc * 32u + 32u)
                                 : (sp + pay_b + (size_t) lane * 4u))
                : W;
            cp_async4_pol(w_smem + 512 + lane * 4, hsrc, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_25) {
        constexpr int WORDS = (R == 512) ? 40 : 20;
        const int n_blk = K / R;
        const int n_seg = (int) (((int64_t) K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
        const size_t pay_b  = (size_t) n_blk * WORDS * 64u;
        const size_t slab_b = pay_b + (size_t) 32u * n_seg;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = (sub_kc == 0) ? (WORDS - 1) : (sub_kc * 10 - 1);
        const uint8_t * wb = ok ? (W + (size_t) slab * slab_b + (size_t) blk * WORDS * 64u) : W;
        {
            const int j = lane >> 2;
            const int q = lane & 3;
            const int wi = (wi_base + j >= WORDS) ? (wi_base + j - WORDS) : (wi_base + j);
            cp_async16_pol(w_smem + lane * 16, ok ? (wb + (size_t) wi * 64u + q * 16) : W, ok, l2_pol);
        }
        if (lane < 12) {
            const int j = 8 + (lane >> 2);
            const int q = lane & 3;
            const int wi = (wi_base + j >= WORDS) ? (wi_base + j - WORDS) : (wi_base + j);
            cp_async16_pol(w_smem + (32 + lane) * 16, ok ? (wb + (size_t) wi * 64u + q * 16) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_3) {
        constexpr int CW_WORDS = R / 16;
        constexpr int FW_WORDS = R / 32;
        constexpr int CW_ROW_B = CW_WORDS * 4;
        constexpr int CW_BYTES = 16 * CW_ROW_B;
        constexpr int BLK_B    = (R / 256) * 1536;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLK_B;
        const size_t slab_b = pay_b + 32u;
        const int blk    = (kc * 128) / R;
        const int s_base = ((kc * 128) % R) >> 2;
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLK_B) : W;
        const int r   = lane >> 1;
        const int c16 = lane & 1;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) r * CW_ROW_B + s_base + c16 * 16) : W, ok, l2_pol);
        if (lane < 16) {
            const int halo_byte = (s_base - 4) & (CW_ROW_B - 1);
            cp_async4_pol(w_smem + 512 + lane * 4, ok ? (bp + (size_t) lane * CW_ROW_B + halo_byte) : W, ok, l2_pol);
        } else {
            const int idx = lane - 16;
            cp_async16_pol(w_smem + 576 + idx * 16,
                           ok ? (bp + CW_BYTES + (size_t) idx * (FW_WORDS * 4) + (s_base >> 3) * 4) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_25V2) {
        constexpr int RW = (R == 512) ? 40 : 20;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 64u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 10;
        const int halo_wi = (wi_base + 10 == RW) ? 0 : (wi_base + 10);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLKB) : W;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) wi_base * 64u + lane * 16) : W, ok, l2_pol);
        if (lane < 8) {
            cp_async16_pol(w_smem + 512 + lane * 16, ok ? (bp + (size_t) (wi_base + 8) * 64u + lane * 16) : W, ok, l2_pol);
        } else if (lane < 12) {
            cp_async16_pol(w_smem + 640 + (lane - 8) * 16, ok ? (bp + (size_t) halo_wi * 64u + (lane - 8) * 16) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_35) {
        constexpr int ROW_WORDS = (R == 512) ? 56 : 28;
        constexpr int ROW_BYTES = ROW_WORDS * 4;
        constexpr int BLK_B     = 16 * ROW_BYTES;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLK_B;
        const size_t slab_b = pay_b + 64u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 14;
        const int halo_wi = (wi_base + 14 == ROW_WORDS) ? 0 : (wi_base + 14);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLK_B) : W;
        const int r  = lane & 15;
        const int hi = lane >> 4;
        const int sw = r & 7;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int w2 = hi + 2 * s;
            cp_async8_pol(w_smem + r * 64 + (w2 ^ sw) * 8,
                          ok ? (bp + (size_t) r * ROW_BYTES + (size_t) (wi_base + 2 * w2) * 4u) : W, ok, l2_pol);
        }
        if (hi == 0) {
            cp_async8_pol(w_smem + r * 64 + (6 ^ sw) * 8,
                          ok ? (bp + (size_t) r * ROW_BYTES + (size_t) (wi_base + 12) * 4u) : W, ok, l2_pol);
        } else {
            cp_async4_pol(w_smem + r * 64 + (7 ^ sw) * 8,
                          ok ? (bp + (size_t) r * ROW_BYTES + (size_t) halo_wi * 4u) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_3V2) {
        constexpr int RW = (R == 512) ? 48 : 24;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 32u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 12;
        const int halo_wi = (wi_base + 12 == RW) ? 0 : (wi_base + 12);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLKB) : W;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) wi_base * 64u + lane * 16) : W, ok, l2_pol);
        if (lane < 16) {
            cp_async16_pol(w_smem + 512 + lane * 16, ok ? (bp + (size_t) (wi_base + 8) * 64u + lane * 16) : W, ok, l2_pol);
        } else if (lane < 20) {
            cp_async16_pol(w_smem + 768 + (lane - 16) * 16, ok ? (bp + (size_t) halo_wi * 64u + (lane - 16) * 16) : W, ok, l2_pol);
        }
    } else if constexpr (FMT == FMT_35V2) {
        constexpr int RW = (R == 512) ? 56 : 28;
        constexpr int BLKB = 16 * RW * 4;
        const int n_blk  = K / R;
        const size_t pay_b  = (size_t) n_blk * BLKB;
        const size_t slab_b = pay_b + 64u;
        const int blk    = (kc * 128) / R;
        const int sub_kc = ((kc * 128) % R) >> 7;
        const int wi_base = sub_kc * 14;
        const int halo_wi = (wi_base + 14 == RW) ? 0 : (wi_base + 14);
        const uint8_t * bp = ok ? (W + (size_t) slab * slab_b + (size_t) blk * BLKB) : W;
        cp_async16_pol(w_smem + lane * 16, ok ? (bp + (size_t) wi_base * 64u + lane * 16) : W, ok, l2_pol);
        if (lane < 24) {
            cp_async16_pol(w_smem + 512 + lane * 16, ok ? (bp + (size_t) (wi_base + 8) * 64u + lane * 16) : W, ok, l2_pol);
        } else if (lane < 28) {
            cp_async16_pol(w_smem + 896 + (lane - 24) * 16, ok ? (bp + (size_t) halo_wi * 64u + (lane - 24) * 16) : W, ok, l2_pol);
        }
    }
}

template <int FMT, int R>
static __device__ __forceinline__ void otf_decode_w_kg(
        const uint8_t * w_smem, uint4 * a_out, int kc, int kg, int lane) {
    const int g  = lane >> 2;
    const int t  = lane & 3;
    const int r0 = g;
    const int r1 = g + 8;

    if constexpr (FMT == FMT_175) {
        const uint32_t * scw = reinterpret_cast<const uint32_t *>(w_smem);
        const uint32_t * sfw = scw + 64;
        const int half   = kc & 1;
        const int ls_off = half * 32;
        const int fw_i   = kg;
        auto dec_pair_r = [&](int r, uint32_t & q_lo, uint32_t & q_hi) {
            const int s_lo = ls_off + kg * 8 + t;
            const int s_hi = s_lo + 4;
            const int bit0 = s_lo * 3;
            const int wi0  = (bit0 >> 5) - half * 3;
            const int sh0  = bit0 & 31;
            const int bit1 = s_hi * 3;
            const int wi1  = (bit1 >> 5) - half * 3;
            const int sh1  = bit1 & 31;
            const uint32_t w0 = scw[wi0 * 16 + r];
            const uint32_t w1 = scw[(wi0 + 1) * 16 + r];
            const uint32_t w2 = (wi1 == wi0) ? w1 : scw[(wi1 + 1) * 16 + r];
            const uint32_t st0 = ((sh0 == 0) ? w0 : shfr(w0, w1, (uint32_t) sh0)) & AIT175V_MASK;
            const uint32_t st1 = ((sh1 == 0) ? ((wi1 == wi0) ? w0 : w1) : shfr((wi1 == wi0) ? w0 : w1, w2, (uint32_t) sh1)) & AIT175V_MASK;
            const uint32_t fw_word = sfw[fw_i * 16 + r] >> t;
            const uint32_t a0 = st0 * AIT175V_K0;
            const uint32_t c0 = (a0 - 15u * ((a0 >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a0, AIT175V_K1) & 0x0F0F0F0Fu);
            const uint32_t a1 = st1 * AIT175V_K0;
            const uint32_t c1 = (a1 - 15u * ((a1 >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a1, AIT175V_K1) & 0x0F0F0F0Fu);
            q_lo = c0 + (fw_word & 0x01010101u) * AIT175V_DELTA;
            q_hi = c1 + ((fw_word >> 4) & 0x01010101u) * AIT175V_DELTA;
        };
        uint32_t q0l, q0h, q1l, q1h;
        dec_pair_r(r0, q0l, q0h);
        dec_pair_r(r1, q1l, q1h);
        a_out[kg * 32 + lane] = make_uint4(q0l, q1l, q0h, q1h);
    } else if constexpr (FMT == FMT_2) {
        const uint32_t * spay  = reinterpret_cast<const uint32_t *>(w_smem);
        const uint32_t * shalo = spay + 128;
        auto dec = [&](int r, int ls) -> uint32_t {
            const int wi = ls >> 2;
            const int sh = (ls & 3) * 8;
            const uint32_t lo = spay[r * 8 + wi];
            const uint32_t hi = (wi + 1 < 8) ? spay[r * 8 + wi + 1] : shalo[r];
            const uint32_t st = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t a  = st * AIT2V_K0;
            const uint32_t rr = __funnelshift_r(a, a, 16);
            const uint32_t b  = rr * AIT2V_K1;
            return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
        };
        const int s_lo = kg * 8 + t;
        const int s_hi = s_lo + 4;
        a_out[kg * 32 + lane] = make_uint4(dec(r0, s_lo), dec(r1, s_lo), dec(r0, s_hi), dec(r1, s_hi));
    } else if constexpr (FMT == FMT_25) {
        const uint32_t * sw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int rel_p0) -> uint32_t {
            const int rel_start = 21 + rel_p0 * 5;
            const int j  = rel_start >> 5;
            const int sh = rel_start & 31;
            const uint32_t lo = sw[j * 16 + r];
            const uint32_t hi = (j < 10) ? sw[(j + 1) * 16 + r] : 0u;
            const uint32_t u  = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t p0 = (u & AIT25V_MASK) * AIT25V_K_MULT;
            const uint32_t s0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t p1 = ((u >> 5) & AIT25V_MASK) * AIT25V_K_MULT;
            const uint32_t s1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
            return prmt(s0, s1, 0x6420u) + prmt(s0, s1, 0x7531u);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_3) {
        const uint32_t * cw_main = reinterpret_cast<const uint32_t *>(w_smem);
        const uint32_t * cw_halo = cw_main + 128;
        const uint32_t * sfw     = cw_halo + 16;
        auto dec = [&](int r, int ls) -> uint32_t {
            const int wi_lo = (ls + 1) >> 2;
            const int sh    = ((ls + 1) & 3) * 8;
            const uint32_t lo  = (wi_lo == 0) ? cw_halo[r] : cw_main[r * 8 + wi_lo - 1];
            const uint32_t hi  = (sh == 0) ? 0u : cw_main[r * 8 + wi_lo];
            const uint32_t raw = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t st  = prmt(raw, raw, 0x0123u);
            const int ph = ls & 3;
            const uint32_t a = st * c_ait3_k0[ph];
            const uint32_t b = st * c_ait3_k1[ph];
            const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
            const uint32_t fb = (sfw[r * 4 + (ls >> 3)] >> (ls & 7)) & 0x01010101u;
            return c + fb * (uint32_t) AIT3V_DELTA;
        };
        const int s_lo = kg * 8 + t;
        const int s_hi = s_lo + 4;
        a_out[kg * 32 + lane] = make_uint4(dec(r0, s_lo), dec(r1, s_lo), dec(r0, s_hi), dec(r1, s_hi));
    } else if constexpr (FMT == FMT_35) {
        const uint32_t * rw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_quad = [&](int r, int p0) -> uint32_t {
            const int sw  = (r & 7) << 1;
            const int bit = p0 * 7;
            const int wi  = bit >> 5;
            const int sh  = bit & 31;
            const uint32_t lo = rw[r * 16 + (wi ^ sw)];
            const uint32_t hi = (sh == 0) ? 0u : rw[r * 16 + ((wi + 1) ^ sw)];
            const uint32_t u  = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            const uint32_t s0 = u & AIT35V_MASK;
            const uint32_t s1 = (u >> 7) & AIT35V_MASK;
            const bool odd_t = (t & 1) != 0;
            const uint32_t ka0 = odd_t ? AIT35V_KA_1 : AIT35V_KA_3;
            const uint32_t kb0 = odd_t ? AIT35V_KB_1 : AIT35V_KB_3;
            const uint32_t ka1 = odd_t ? AIT35V_KA_0 : AIT35V_KA_2;
            const uint32_t kb1 = odd_t ? AIT35V_KB_0 : AIT35V_KB_2;
            const uint32_t a0 = s0 * ka0;
            const uint32_t b0 = s0 * kb0;
            const uint32_t q0 = (a0 - 15u * ((a0 >> 4) & 0x0F0F0F0Fu)) + (b0 - 15u * ((b0 >> 4) & 0x0F0F0F0Fu));
            const uint32_t a1 = s1 * ka1;
            const uint32_t b1 = s1 * kb1;
            const uint32_t q1 = (a1 - 15u * ((a1 >> 4) & 0x0F0F0F0Fu)) + (b1 - 15u * ((b1 >> 4) & 0x0F0F0F0Fu));
            return ((q0 >> 16) & 0xFFFFu) | (q1 & 0xFFFF0000u);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_quad(r0, p_lo), dec_quad(r1, p_lo), dec_quad(r0, p_hi), dec_quad(r1, p_hi));
    } else if constexpr (FMT == FMT_25V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 5, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_25v2_q4(u, u >> 5);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_3V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 6, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_3v2_q4(u, u >> 6);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    } else if constexpr (FMT == FMT_35V2) {
        const uint32_t * bw = reinterpret_cast<const uint32_t *>(w_smem);
        auto dec_pair = [&](int r, int p0) -> uint32_t {
            const int bit = p0 * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw[wi * 16 + r];
            const uint32_t hi = (sh == 0) ? 0u : bw[(wi + 1) * 16 + r];
            const uint32_t u = (sh == 0) ? lo : shfr(lo, hi, (uint32_t) sh);
            return ih4_alt_35v2_q4(u, u >> 7);
        };
        const int p_lo = kg * 16 + 2 * t;
        const int p_hi = p_lo + 8;
        a_out[kg * 32 + lane] = make_uint4(dec_pair(r0, p_lo), dec_pair(r1, p_lo), dec_pair(r0, p_hi), dec_pair(r1, p_hi));
    }
}

template <int FMT, int R>
static __device__ __forceinline__ void otf_decode_w_slab(
        const uint8_t * w_smem, uint4 * a_out, int kc, int lane) {
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        otf_decode_w_kg<FMT, R>(w_smem, a_out, kc, kg, lane);
    }
}
#endif

// Batched on-the-fly MoE MUL_MAT_ID IGEMM kernel (BM=128, BN=64 or 128, 8 warps).
// Gathers Xq/Xd/Xs directly from natural layout via pair_x_row[] and scatters Y via pair_y_off[].
template <int FMT, int R, int BN>
static __global__ void __launch_bounds__(THREADS, 1) k_aitvl_mmid_igemm_otf(
        const uint8_t * __restrict__ W_base,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        const uint3   * __restrict__ d_tiles,
        const int32_t * __restrict__ d_num_tiles,
        const int32_t * __restrict__ pair_x_row,
        const int64_t * __restrict__ pair_y_off,
        float         * __restrict__ Y,
        size_t exp_bytes, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tile_idx = (int) blockIdx.x;
    if (tile_idx >= *d_num_tiles) return;

    constexpr int   WN        = BN / 32;        // 2 (BN=64) or 4 (BN=128)
    constexpr int   WM        = 8 / WN;         // 4 (BN=64) or 2 (BN=128)
    constexpr int   MT        = SLABS / WM;     // 2 (BN=64) or 4 (BN=128)
    constexpr int   X_BYTES   = BN * 128;
    constexpr int   SC_X      = 2 * BN * 4;
    constexpr int   XR        = X_BYTES / 16 / THREADS; // 2 (BN=64) or 4 (BN=128)
    constexpr float NEG_C     = neg_centre<FMT>();
    constexpr int   W_SLAB_B  = otf_w_slab_bytes<FMT>();
    constexpr int   W_STAGE_B = SLABS * W_SLAB_B;
    constexpr int   OFF_X     = 0;
    constexpr int   OFF_A     = OFF_X + STAGES * X_BYTES;
    constexpr int   OFF_W     = OFF_A + 2 * A_BYTES;
    constexpr int   OFF_SCX   = OFF_W + 2 * W_STAGE_B;
    constexpr int   OFF_SCD   = OFF_SCX + 2 * SC_X;

    const uint3 tile = d_tiles[tile_idx];
    const uint8_t * W = W_base + (size_t) tile.x * exp_bytes;
    const int tile_start = (int) tile.y;
    const int tile_cnt   = (int) tile.z;

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int wm     = warp / WN;
    const int wn     = warp % WN;
    const int slab0  = blockIdx.y * SLABS;
    const int nslab  = M >> 4;
    const int nk     = K >> 7;
    const int n_h256 = K >> 8;

    const int rem_n     = tile_cnt - wn * 32;
    const int active_nt = (rem_n <= 0) ? 0 : min(4, (rem_n + 7) >> 3);

    const int slab_w = slab0 + warp;
    const bool w_ok  = slab_w < nslab;
    const uint64_t l2_pol = l2_pol_evict_normal();

    const int8_t * x_src[XR];
    bool           x_ok[XR];
#pragma unroll
    for (int r = 0; r < XR; ++r) {
        const int c = (tid + r * THREADS) >> 3;
        x_ok[r] = c < tile_cnt;
        const int64_t xr = x_ok[r] ? (int64_t) pair_x_row[tile_start + c] : 0;
        x_src[r] = Xq + xr * K + (tid & 7) * 16;
    }
    const int x_dst = (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) * 16);
    const int xds_c = tid & (BN - 1);
    const bool xds_ok = xds_c < tile_cnt;
    const int64_t xds_row = xds_ok ? (int64_t) pair_x_row[tile_start + xds_c] : 0;

    auto load_x_sc = [&](int kc) {
        uint8_t * sx = smem + OFF_X + (kc % STAGES) * X_BYTES;
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            cp_async16(sx + x_dst + r * THREADS * 16, x_src[r] + (int64_t) kc * 128, x_ok[r]);
        }
        if ((kc & 1) == 0) {
            const int h = kc >> 1;
            uint8_t * sc = smem + OFF_SCX + (h & 1) * SC_X;
            if (tid < BN) {
                cp_async4(sc + xds_c * 4, xds_ok ? Xd + xds_row * n_h256 + h : Xd, xds_ok);
            } else if (tid < 2 * BN) {
                cp_async4(sc + BN * 4 + xds_c * 4, xds_ok ? Xs + xds_row * n_h256 + h : Xs, xds_ok);
            }
        }
    };

    auto load_w = [&](int kc) {
        uint8_t * sw = smem + OFF_W + (kc & 1) * W_STAGE_B + warp * W_SLAB_B;
        otf_load_w_slab<FMT, R>(sw, W, slab_w, w_ok, kc, nk, K, lane, l2_pol);
    };

    int   p[MT][4][4];
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { p[mt][nt][i] = 0; acc[mt][nt][i] = 0.0f; }

    load_x_sc(0); load_w(0); cp_async_commit();
    load_x_sc(1); load_w(1); cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    if (w_ok) {
        otf_decode_w_slab<FMT, R>(
            smem + OFF_W + 0 * W_STAGE_B + warp * W_SLAB_B,
            reinterpret_cast<uint4 *>(smem + OFF_A + 0 * A_BYTES) + warp * 128,
            0, lane);
    }
    __syncthreads();

    const int lm_row = lane & 7;
    const int lm_mat = lane >> 3;

    int cached_seg = -1;
    half * s_wsc = reinterpret_cast<half *>(smem + OFF_SCD);

    for (int kc = 0; kc < nk; ++kc) {
        if (kc + 2 < nk) {
            load_x_sc(kc + 2);
            load_w(kc + 2);
        }
        cp_async_commit();

        if constexpr (FMT == FMT_25) {
            const int seg_now = kc >> 4;
            if (seg_now != cached_seg) {
                cached_seg = seg_now;
                const int n_seg = (int) (((int64_t) K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
                const int n_blk = K / R;
                const size_t pay_b = (size_t) n_blk * (size_t) ((R / 256) * 1280u);
                const size_t slab_b = pay_b + (size_t) 32u * n_seg;
                if (tid < SLABS * 16) {
                    const int sl = tid >> 4, ri = tid & 15;
                    const int slab = slab0 + sl;
                    half h = __float2half(0.0f);
                    if (slab < nslab) {
                        h = __ldg(reinterpret_cast<const half *>(W + (size_t) slab * slab_b + pay_b) + (int64_t) ri * n_seg + seg_now);
                    }
                    s_wsc[tid] = h;
                }
                __syncthreads();
            }
        }

        const uint4   * sa = reinterpret_cast<const uint4 *>(smem + OFF_A + (kc & 1) * A_BYTES) + wm * MT * 128;
        const uint8_t * sx = smem + OFF_X + (kc % STAGES) * X_BYTES;

        uint32_t xb[4][8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < active_nt) {
                const uint8_t * col = sx + (wn * 32 + nt * 8 + lm_row) * 128;
                ldmatrix_x4(xb[nt][0], xb[nt][1], xb[nt][2], xb[nt][3], col + (((lm_mat)     ^ lm_row) * 16));
                ldmatrix_x4(xb[nt][4], xb[nt][5], xb[nt][6], xb[nt][7], col + (((lm_mat + 4) ^ lm_row) * 16));
            }
        }

        cp_async_wait<1>();
        if (kc + 1 < nk) {
            __syncwarp();
        }
        const int nxt = kc + 1;
        const uint8_t * w_nxt = smem + OFF_W + (nxt & 1) * W_STAGE_B + warp * W_SLAB_B;
        uint4         * a_nxt = reinterpret_cast<uint4 *>(smem + OFF_A + (nxt & 1) * A_BYTES) + warp * 128;

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (active_nt > 0 && slab0 + wm * MT + mt < nslab) {
#pragma unroll
                for (int kg = 0; kg < 4; ++kg) {
                    const uint4 v = sa[mt * 128 + kg * 32 + lane];
                    const uint32_t a[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt < active_nt) {
                            mma_u8s8(p[mt][nt], a, xb[nt][2 * kg], xb[nt][2 * kg + 1]);
                        }
                    }
                }
            }
            if (nxt < nk && w_ok) {
                if constexpr (MT == 4) {
                    otf_decode_w_kg<FMT, R>(w_nxt, a_nxt, nxt, mt, lane);
                } else {
                    otf_decode_w_kg<FMT, R>(w_nxt, a_nxt, nxt, mt * 2, lane);
                    otf_decode_w_kg<FMT, R>(w_nxt, a_nxt, nxt, mt * 2 + 1, lane);
                }
            }
        }

        if (kc & 1) {
            const uint8_t * sc  = smem + OFF_SCX + ((kc >> 1) & 1) * SC_X;
            const float   * sxd = reinterpret_cast<const float *>(sc);
            const float   * sxs = sxd + BN;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt < active_nt) {
                    const int c = wn * 32 + nt * 8 + 2 * t;
                    const float xd0 = sxd[c];
                    const float xd1 = sxd[c + 1];
                    const float xs0 = sxs[c] * NEG_C;
                    const float xs1 = sxs[c + 1] * NEG_C;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if constexpr (FMT == FMT_25) {
                            const int sl = wm * MT + mt;
                            const float wsc0 = __half2float(s_wsc[sl * 16 + g]);
                            const float wsc1 = __half2float(s_wsc[sl * 16 + g + 8]);
                            acc[mt][nt][0] = fmaf(wsc0, fmaf((float) p[mt][nt][0], xd0, xs0), acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(wsc0, fmaf((float) p[mt][nt][1], xd1, xs1), acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(wsc1, fmaf((float) p[mt][nt][2], xd0, xs0), acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(wsc1, fmaf((float) p[mt][nt][3], xd1, xs1), acc[mt][nt][3]);
                        } else {
                            acc[mt][nt][0] += fmaf((float) p[mt][nt][0], xd0, xs0);
                            acc[mt][nt][1] += fmaf((float) p[mt][nt][1], xd1, xs1);
                            acc[mt][nt][2] += fmaf((float) p[mt][nt][2], xd0, xs0);
                            acc[mt][nt][3] += fmaf((float) p[mt][nt][3], xd1, xs1);
                        }
                        p[mt][nt][0] = p[mt][nt][1] = p[mt][nt][2] = p[mt][nt][3] = 0;
                    }
                }
            }
        }
        if (kc + 1 < nk) __syncthreads();
    }
    cp_async_wait<0>();

    if (active_nt == 0) return;

    float wsc0[MT], wsc1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int slab = slab0 + wm * MT + mt;
        if constexpr (FMT != FMT_25) {
            if (slab < nslab) {
                wsc0[mt] = load_row_scale<FMT>(W, slab, g,     K);
                wsc1[mt] = load_row_scale<FMT>(W, slab, g + 8, K);
            } else {
                wsc0[mt] = 0.0f;
                wsc1[mt] = 0.0f;
            }
        } else {
            wsc0[mt] = 1.0f;
            wsc1[mt] = 1.0f;
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < active_nt) {
            const int c = wn * 32 + nt * 8 + 2 * t;
            const bool ok0 = c < tile_cnt;
            const bool ok1 = (c + 1) < tile_cnt;
            const int64_t yo0 = ok0 ? pair_y_off[tile_start + c] : 0;
            const int64_t yo1 = ok1 ? pair_y_off[tile_start + c + 1] : 0;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int slab = slab0 + wm * MT + mt;
                if (slab < nslab) {
                    const int r = slab * 16 + g;
                    if (ok0) {
                        Y[yo0 + r]     = acc[mt][nt][0] * wsc0[mt];
                        Y[yo0 + r + 8] = acc[mt][nt][2] * wsc1[mt];
                    }
                    if (ok1) {
                        Y[yo1 + r]     = acc[mt][nt][1] * wsc0[mt];
                        Y[yo1 + r + 8] = acc[mt][nt][3] * wsc1[mt];
                    }
                }
            }
        }
    }
#else
    (void) W_base; (void) Xq; (void) Xd; (void) Xs; (void) d_tiles; (void) d_num_tiles;
    (void) pair_x_row; (void) pair_y_off; (void) Y; (void) exp_bytes; (void) M; (void) K;
#endif
}

static bool checked_align256(size_t v, size_t & out) {
    constexpr size_t M1 = size_t(255);
    if (v > SIZE_MAX - M1) return false;
    out = (v + M1) & ~M1;
    return true;
}

static bool checked_add(size_t a, size_t b, size_t & out) {
    if (a > SIZE_MAX - b) return false;
    out = a + b;
    return true;
}

static bool checked_mul(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

struct meta_layout {
    size_t prep_b    = 0;
    size_t off_xr    = 0;
    size_t off_yo    = 0;
    size_t off_skip  = 0;
    size_t off_tiles = 0;
    size_t off_nskip = 0;
    size_t off_cnt   = 0;
    size_t off_cur   = 0;
    size_t off_ntile = 0;
    size_t total_b   = 0;
    size_t max_tiles = 0;
};

static bool compute_layout(
        enum ggml_type type, int64_t n_expert, int64_t ne11, int64_t n_tok, int64_t n_used, int64_t K,
        meta_layout & out) {
    if (n_expert <= 0 || ne11 <= 0 || n_tok <= 0 || n_used <= 0 || K <= 0 || (K % 256) != 0) return false;
    const size_t uE = (size_t) n_expert;
    const size_t uT = (size_t) n_tok;
    const size_t uU = (size_t) n_used;
    const size_t uN = (size_t) ne11;
    const size_t uK = (size_t) K;
    size_t P = 0, n_x = 0;
    if (!checked_mul(uT, uU, P) || !checked_mul(uT, uN, n_x)) return false;
    if (P > (size_t) INT_MAX || n_x > (size_t) INT_MAX || uE > (size_t) INT_MAX) return false;

    const size_t n_pad = (n_x + 15u) & ~size_t(15);
    const size_t xq_mult = (type == GGML_TYPE_AIT25V || type == GGML_TYPE_AIT25V2) ? 2u : 1u;
    size_t xq_raw = 0, xd_raw = 0, xq_b = 0, xd_b = 0, xd2 = 0;
    if (!checked_mul(n_pad, uK, xq_raw) || !checked_mul(xq_raw, xq_mult, xq_raw) || !checked_align256(xq_raw, xq_b)) return false;
    if (!checked_mul(n_pad, uK >> 8, xd_raw) || !checked_mul(xd_raw, sizeof(float), xd_raw) || !checked_align256(xd_raw, xd_b)) return false;
    if (!checked_mul(xd_b, 2u, xd2) || !checked_add(xq_b, xd2, out.prep_b)) return false;

    const size_t max_tiles = (P + 63u) / 64u + std::min(uE, P);
    out.max_tiles = max_tiles;

    size_t cur = out.prep_b;
    size_t sz = 0;
    auto push = [&](size_t count, size_t elem, size_t & off_dst) -> bool {
        size_t raw = 0, al = 0;
        if (!checked_mul(count, elem, raw) || !checked_align256(raw, al)) return false;
        off_dst = cur;
        return checked_add(cur, al, cur);
    };
    if (!push(P,         sizeof(int32_t), out.off_xr))    return false;
    if (!push(P,         sizeof(int64_t), out.off_yo))    return false;
    if (!push(P,         sizeof(int32_t), out.off_skip))  return false;
    if (!push(max_tiles, sizeof(uint3),   out.off_tiles)) return false;
    // Keep d_num_skipped immediately followed by d_cnt[E] so 1 memset clears both on the large-E/P path.
    out.off_nskip = cur;
    if (!checked_add(1u, uE, sz) || !checked_mul(sz, sizeof(int32_t), sz)) return false;
    out.off_cnt = cur + sizeof(int32_t);
    size_t cnt_al = 0;
    if (!checked_align256(sz, cnt_al) || !checked_add(cur, cnt_al, cur)) return false;
    if (!push(uE, sizeof(int32_t), out.off_cur))   return false;
    if (!push(1u, sizeof(int32_t), out.off_ntile)) return false;
    out.total_b = cur;
    return true;
}

template <int FMT, int R, int BN>
static bool ensure_mmid_otf_attr(int dev, cudaStream_t stream) {
    constexpr int SMEM_OTF = otf_smem_bytes<FMT, BN>();
    static std::atomic<uint64_t> attr_mask{ 0 };
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit != 0ull && (attr_mask.load(std::memory_order_acquire) & bit) != 0ull) {
        return true;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (cudaFuncSetAttribute(k_aitvl_mmid_igemm_otf<FMT, R, BN>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_OTF) != cudaSuccess) {
        return false;
    }
    (void) cudaFuncSetAttribute(k_aitvl_mmid_igemm_otf<FMT, R, BN>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (bit != 0ull) attr_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

template <int FMT, int R, int BN>
static void launch_mmid_otf(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        const uint3 * d_tiles, const int32_t * d_num_tiles,
        const int32_t * d_xr, const int64_t * d_yo, float * Y,
        size_t exp_bytes, int max_tiles, int M, int K, cudaStream_t stream) {
    constexpr int SMEM_OTF = otf_smem_bytes<FMT, BN>();
    const dim3 grid((unsigned) max_tiles, (unsigned) (((int64_t) (M >> 4) + SLABS - 1) / SLABS));
    k_aitvl_mmid_igemm_otf<FMT, R, BN><<<grid, THREADS, SMEM_OTF, stream>>>(
        W, Xq, Xd, Xs, d_tiles, d_num_tiles, d_xr, d_yo, Y, exp_bytes, M, K);
}

static int env_bn_override() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_MMID_IGEMM_BN");
        if (e && e[0]) {
            const int x = std::atoi(e);
            if (x == 64 || x == 128) return x;
        }
        return 0;
    }();
    return v;
}

} // namespace aitvl_mmid_ig

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_aitvl_mmid_igemm_enabled() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_MMID_IGEMM");
        if (e && e[0]) return std::atoi(e) != 0 ? 1 : 0;
        return ggml_defaults_legacy() ? 0 : 1;
    }();
    return v != 0;
}

int ggml_cuda_aitvl_mmid_igemm_min_avg() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_MMID_IGEMM_MIN_AVG");
        if (e && e[0]) {
            return (int) std::max<long long>(1LL, std::min<long long>(65536LL, std::strtoll(e, nullptr, 10)));
        }
        return 6;
    }();
    return v;
}

size_t ggml_cuda_aitvl_mmid_scratch_bytes(
        enum ggml_type type, int64_t n_expert, int64_t ne11, int64_t n_tok, int64_t n_used, int64_t K) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    aitvl_mmid_ig::meta_layout ml;
    if (aitvl_mmid_ig::compute_layout(type, n_expert, ne11, n_tok, n_used, K, ml)) {
        if (ggml_cuda_aitvl_mmid_igemm_enabled() && n_tok >= 16) {
            return ml.total_b;
        }
        return ml.prep_b;
    }
#endif
    (void) n_expert; (void) ne11; (void) n_tok; (void) n_used; (void) K; (void) type;
    const int64_t n_x = ne11 * n_tok;
    const size_t n_pad = (size_t) ((n_x + 15) & ~int64_t(15));
    const size_t xq_mult = (type == GGML_TYPE_AIT25V || type == GGML_TYPE_AIT25V2) ? 2u : 1u;
    const size_t xq_b = aitvl_pc::align256(n_pad * (size_t) K * xq_mult);
    const size_t xd_b = aitvl_pc::align256(n_pad * (size_t) (K >> 8) * sizeof(float));
    return xq_b + 2u * xd_b;
}

bool ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
        enum ggml_type type,
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_aitvl_mmid_igemm_enabled()) return false;
    if (!ggml_is_aitvl(type) || !W || !X || !ids_raw || !Y || !scratch) return false;
    if (M <= 0 || K <= 0 || (M % 16) != 0 || (K % 256) != 0 || M > INT_MAX || K > INT_MAX) return false;
    if (n_expert <= 0 || ne11 <= 0 || n_tok < 16 || n_used <= 0) return false;
    if (M > (int64_t) 65535 * aitvl_mmid_ig::BM) return false;

    const int64_t P = n_tok * n_used;
    const int min_avg = ggml_cuda_aitvl_mmid_igemm_min_avg();
    if (P < (int64_t) min_avg * n_expert) return false;

    if (((reinterpret_cast<uintptr_t>(W) | exp_bytes | reinterpret_cast<uintptr_t>(X) |
          reinterpret_cast<uintptr_t>(scratch)) & 15u) != 0u) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(ids_raw) | (uintptr_t) ids_nb0 | (uintptr_t) ids_nb1) & 3u) != 0u) {
        return false;
    }

    aitvl_mmid_ig::meta_layout ml;
    if (!aitvl_mmid_ig::compute_layout(type, n_expert, ne11, n_tok, n_used, K, ml)) return false;
    if (scratch_bytes < ml.total_b || ml.max_tiles > 65535u) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;

    const int bn_ovr = aitvl_mmid_ig::env_bn_override();
    const bool use_bn128 = (bn_ovr == 128) || (bn_ovr == 0 && P >= (int64_t) 48 * n_expert);
    const bool r512 = (K % 512) == 0;

    auto chk_attr = [&](auto ftag, auto rtag, auto bntag) {
        constexpr int F  = decltype(ftag)::value;
        constexpr int R  = decltype(rtag)::value;
        constexpr int BN = decltype(bntag)::value;
        return aitvl_mmid_ig::ensure_mmid_otf_attr<F, R, BN>(dev, stream);
    };
    auto dispatch_bn = [&](auto ftag, auto rtag, auto fn) -> bool {
        if (use_bn128) return fn(ftag, rtag, std::integral_constant<int, 128>{});
        return fn(ftag, rtag, std::integral_constant<int, 64>{});
    };
    auto dispatch_fmt = [&](auto fn) -> bool {
        using std::integral_constant;
        switch (type) {
            case GGML_TYPE_AIT175V: return dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_175>{}, integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT2V:   return dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_2>{},   integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT25V:  return r512 ? dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_25>{}, integral_constant<int, 512>{}, fn)
                                                : dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_25>{}, integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT3V:   return r512 ? dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_3>{},  integral_constant<int, 512>{}, fn)
                                                : dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_3>{},  integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT35V:  return r512 ? dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_35>{}, integral_constant<int, 512>{}, fn)
                                                : dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_35>{}, integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT3V2:  return r512 ? dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_3V2>{},  integral_constant<int, 512>{}, fn)
                                                : dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_3V2>{},  integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT35V2: return r512 ? dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_35V2>{}, integral_constant<int, 512>{}, fn)
                                                : dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_35V2>{}, integral_constant<int, 256>{}, fn);
            case GGML_TYPE_AIT25V2: return r512 ? dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_25V2>{}, integral_constant<int, 512>{}, fn)
                                                : dispatch_bn(integral_constant<int, aitvl_mmid_ig::FMT_25V2>{}, integral_constant<int, 256>{}, fn);
            default: return false;
        }
    };

    if (!dispatch_fmt(chk_attr)) return false;

    const int64_t n_x    = ne11 * n_tok;
    const int64_t n_h256 = K >> 8;
    const size_t base_xq_b = aitvl_pc::align256((size_t) n_x * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256((size_t) n_x * (size_t) n_h256 * sizeof(float));

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, n_x, K, X, stream);
    uint8_t * base_scr = static_cast<uint8_t *>(scratch);
    uint8_t * xp_base  = pv.from_cache ? pv.base : base_scr;
    const size_t xq_b  = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b  = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t * Xq = reinterpret_cast<int8_t *>(xp_base);
    float  * Xd = reinterpret_cast<float  *>(xp_base + xq_b);
    float  * Xs = reinterpret_cast<float  *>(xp_base + xq_b + xd_b);

    if (!pv.hit) {
        const unsigned pgrid_x = (unsigned) (((int64_t) n_h256 + 3) / 4);
        const bool evict_x = ((size_t) n_x * (size_t) K * sizeof(float)) >= (12u << 20);
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const unsigned ny = (unsigned) std::min<int64_t>(65535, n_x - y0);
            const dim3 pg(pgrid_x, ny);
            if (evict_x) {
                aitvl_mmid_ig::k_aitvl_mmid_prep_x<true><<<pg, 128, 0, stream>>>(
                    X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
            } else {
                aitvl_mmid_ig::k_aitvl_mmid_prep_x<false><<<pg, 128, 0, stream>>>(
                    X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
            }
        }
    }

    int32_t * d_xr    = reinterpret_cast<int32_t *>(base_scr + ml.off_xr);
    int64_t * d_yo    = reinterpret_cast<int64_t *>(base_scr + ml.off_yo);
    int32_t * d_skip  = reinterpret_cast<int32_t *>(base_scr + ml.off_skip);
    uint3   * d_tiles = reinterpret_cast<uint3   *>(base_scr + ml.off_tiles);
    int32_t * d_nskip = reinterpret_cast<int32_t *>(base_scr + ml.off_nskip);
    int32_t * d_cnt   = reinterpret_cast<int32_t *>(base_scr + ml.off_cnt);
    int32_t * d_cur   = reinterpret_cast<int32_t *>(base_scr + ml.off_cur);
    int32_t * d_ntile = reinterpret_cast<int32_t *>(base_scr + ml.off_ntile);

    const int E_i = (int) n_expert;
    const int P_i = (int) P;
    if (E_i <= 1024 && P_i <= 4096) {
        if (use_bn128) {
            aitvl_mmid_ig::k_aitvl_mmid_build_plan<128><<<1, 256, 0, stream>>>(
                ids_raw, d_xr, d_yo, d_skip, d_tiles, d_ntile, d_nskip,
                E_i, P_i, n_used, ne11, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            aitvl_mmid_ig::k_aitvl_mmid_build_plan<64><<<1, 256, 0, stream>>>(
                ids_raw, d_xr, d_yo, d_skip, d_tiles, d_ntile, d_nskip,
                E_i, P_i, n_used, ne11, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    } else {
        (void) cudaMemsetAsync(d_nskip, 0, (1u + (size_t) E_i) * sizeof(int32_t), stream);
        const unsigned pg = (unsigned) ((P_i + 255) / 256);
        aitvl_mmid_ig::k_aitvl_mmid_count<<<pg, 256, 0, stream>>>(
            ids_raw, d_cnt, d_skip, d_nskip, E_i, P_i, n_used, ids_nb0, ids_nb1);
        if (use_bn128) {
            aitvl_mmid_ig::k_aitvl_mmid_scan<128><<<1, 256, 0, stream>>>(d_cnt, d_cur, d_tiles, d_ntile, E_i);
        } else {
            aitvl_mmid_ig::k_aitvl_mmid_scan<64><<<1, 256, 0, stream>>>(d_cnt, d_cur, d_tiles, d_ntile, E_i);
        }
        aitvl_mmid_ig::k_aitvl_mmid_scatter<<<pg, 256, 0, stream>>>(
            ids_raw, d_cur, d_xr, d_yo, E_i, P_i, n_used, ne11, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
    }

    const int launch_tiles = use_bn128
        ? (int) (((size_t) P + 127u) / 128u + std::min<size_t>((size_t) n_expert, (size_t) P))
        : (int) ml.max_tiles;

    auto go = [&](auto ftag, auto rtag, auto bntag) -> bool {
        constexpr int F  = decltype(ftag)::value;
        constexpr int R  = decltype(rtag)::value;
        constexpr int BN = decltype(bntag)::value;
        aitvl_mmid_ig::launch_mmid_otf<F, R, BN>(
            W, Xq, Xd, Xs, d_tiles, d_ntile, d_xr, d_yo, Y,
            exp_bytes, launch_tiles, (int) M, (int) K, stream);
        return true;
    };
    (void) dispatch_fmt(go);

    const dim3 zg((unsigned) ((M + 255) / 256), (unsigned) std::min<int64_t>(P, 64));
    aitvl_mmid_ig::k_aitvl_mmid_zero_skipped<<<zg, 256, 0, stream>>>(
        d_skip, d_nskip, Y, (int) M, n_used, y_nb1_f, y_nb2_f);

    return true;
#else
    (void) type; (void) W; (void) X; (void) ids_raw; (void) Y; (void) M; (void) K;
    (void) n_expert; (void) exp_bytes; (void) ne11; (void) n_tok; (void) n_used;
    (void) ids_nb0; (void) ids_nb1; (void) y_nb1_f; (void) y_nb2_f;
    (void) scratch; (void) scratch_bytes; (void) cache_key; (void) stream;
    return false;
#endif
}
