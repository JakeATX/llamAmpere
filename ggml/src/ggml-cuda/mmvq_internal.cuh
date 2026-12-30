#pragma once

// Internal declarations and shared device/template helpers split from mmvq.cu.
// Private to ggml-cuda: helpers in mmvq_detail use hidden visibility on ELF targets
// so they are never exported from libggml-cuda.so.

#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "mmvq.cuh"
#include "mmvq-kqrows.cuh"
#include "mmvq-q8dense.cuh"
#include "convrot.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "mmvq-lowbit-vdr2.cuh"
#include "ggml-defaults.h"
#include "q8a16.cuh"
#include "q8p.cuh"
#include "g15-q4u-s4.cuh"
#include "nk-dense-tc.cuh"
#include "q8a16moe.cuh"
#include "moeg-q4p.cuh"
#include "moe-fused-relu2-q8.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmvq-iq4xs-k4.cuh"
#include "mmvq-iq4xs-wide.cuh"
#include "vgemv-exp.cuh"
#endif

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define MMVQ_INTERNAL __attribute__((visibility("hidden")))
#else
#define MMVQ_INTERNAL
#endif

namespace mmvq_detail {

// Singleton host-side state / env-var getters (defined once in mmvq.cu).
MMVQ_INTERNAL const void * moe_bank_zero_cur();
MMVQ_INTERNAL bool sm86_iq4_reuse();
MMVQ_INTERNAL bool sm86_q5_0_reuse();
MMVQ_INTERNAL bool qc4_nw1();
MMVQ_INTERNAL int  sm86_iq3_smem_grid_max_ncols(ggml_type type);
MMVQ_INTERNAL int  sm86_iq2_smem_grid_env();
MMVQ_INTERNAL bool sm86_ptq1_reuse();
MMVQ_INTERNAL bool sm86_exact_reuse();
MMVQ_INTERNAL bool lowbit_vdr2();
MMVQ_INTERNAL int  smallm_max_rows();
MMVQ_INTERNAL int  smallm_rpb();
MMVQ_INTERNAL int  thin_max_rows();
MMVQ_INTERNAL int  thin_nwarps();
MMVQ_INTERNAL bool moe_rank_major_env();

// Type-family dispatchers (defined in mmvq_types_{legacy,k,iq}.cu).
MMVQ_INTERNAL bool switch_type_legacy(
        const void * vx, ggml_type type_x, const void * vy, const int32_t * ids,
        ggml_cuda_mm_fusion_args_device fusion, float * dst,
        int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int nsamples_x, int nsamples_dst, int stride_sample_x, int stride_sample_y, int stride_sample_dst,
        int ids_stride, cudaStream_t stream, bool allow_small_k);

MMVQ_INTERNAL bool switch_type_k(
        const void * vx, ggml_type type_x, const void * vy, const int32_t * ids,
        ggml_cuda_mm_fusion_args_device fusion, float * dst,
        int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int nsamples_x, int nsamples_dst, int stride_sample_x, int stride_sample_y, int stride_sample_dst,
        int ids_stride, cudaStream_t stream, bool allow_small_k);

MMVQ_INTERNAL bool switch_type_iq(
        const void * vx, ggml_type type_x, const void * vy, const int32_t * ids,
        ggml_cuda_mm_fusion_args_device fusion, float * dst,
        int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int nsamples_x, int nsamples_dst, int stride_sample_x, int stride_sample_y, int stride_sample_dst,
        int ids_stride, cudaStream_t stream, bool allow_small_k);

// Shared switch_type entry used by mmvq.cu and mmvq_moe.cu.
MMVQ_INTERNAL void switch_type(
        const void * vx, ggml_type type_x, const void * vy, const int32_t * ids,
        ggml_cuda_mm_fusion_args_device fusion, float * dst,
        int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int nsamples_x, int nsamples_dst, int stride_sample_x, int stride_sample_y, int stride_sample_dst,
        int ids_stride, cudaStream_t stream, bool allow_small_k = true);

} // namespace mmvq_detail

static inline const void * moe_bank_zero_cur() { return mmvq_detail::moe_bank_zero_cur(); }
static __device__ __forceinline__ const void * moe_bz(const void * z) {
    return (const void *) ((uintptr_t) z & ~(uintptr_t) 1);
}
static __device__ __forceinline__ bool moe_bz_write(const void * z) {
    return ((uintptr_t) z & 1) == 0;
}


// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

// Experimental SM86 narrow-N path. The generic MMVQ kernel invokes the full
// quantized-weight decoder once for every destination column. During MTP
// verification those columns share the same weights, so Q4_K/Q5_K weight bits
// and scales can be decoded once and applied to all columns. These helpers keep
// each column's Q8_1 activation decode and dot-product implementation unchanged.
template<int ncols_dst>
static __device__ __forceinline__ void vec_dot_q4_K_q8_1_multi(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int kby, const int kbx, const int iqs,
        float (&dots)[ncols_dst]) {
    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int v[2];
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];

    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    uint16_t aux[2];
    const int sj = bq8_offset/2;
    if (sj < 2) {
        aux[0] = scales[sj+0] & 0x3f3f;
        aux[1] = scales[sj+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[sj+2] >> 0) & 0x0f0f) | ((scales[sj-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[sj+2] >> 4) & 0x0f0f) | ((scales[sj-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        int u[2*QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1 * bq8i = y + col*stride_col_y + kby + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int * q8 = (const int *) bq8i->qs + ((iqs/2)%4);
            u[2*i+0] = q8[0];
            u[2*i+1] = q8[4];
        }
        dots[col] = vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
    }
}

template<int ncols_dst>
static __device__ __forceinline__ void vec_dot_q5_K_q8_1_multi(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int kby, const int kbx, const int iqs,
        float (&dots)[ncols_dst]) {
    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;

    int vl[2];
    int vh[2];
    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t * scales = (const uint16_t *) bq5_K->scales;
    uint16_t aux[2];
    const int sj = bq8_offset/2;
    if (sj < 2) {
        aux[0] = scales[sj+0] & 0x3f3f;
        aux[1] = scales[sj+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[sj+2] >> 0) & 0x0f0f) | ((scales[sj-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[sj+2] >> 4) & 0x0f0f) | ((scales[sj-0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        int u[2*QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1 * bq8i = y + col*stride_col_y + kby + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int * q8 = (const int *) bq8i->qs + ((iqs/2)%4);
            u[2*i+0] = q8[0];
            u[2*i+1] = q8[4];
        }
        dots[col] = vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
    }
}

// IQ4_XS: decode the eight nibbles of each 32-bit weight group once (interleaved 4-PRMT lookup)
// and dp4a them into one integer accumulator per destination column. The per-column integer
// sum, scale multiply and FP32 ops are exactly those of vec_dot_iq4_xs_q8_1, so each column's
// dot is bit-identical to the single-column path.
template<int ncols_dst>
static __device__ __forceinline__ void vec_dot_iq4_xs_q8_1_multi(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int kby, const int kbx, const int iqs,
        float (&dots)[ncols_dst]) {
    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    int sumi[ncols_dst];
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        sumi[col] = 0;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16_interleaved(aux_q4, kvalues_iq4nl);
#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            const block_q8_1 * bq8 = y + col*stride_col_y + kby + iqs/4;
            sumi[col] = ggml_cuda_dp4a(v.x, get_int_b4(bq8->qs, 2*j + 0), sumi[col]);
            sumi[col] = ggml_cuda_dp4a(v.y, get_int_b4(bq8->qs, 2*j + 1), sumi[col]);
        }
    }

    const int ls = vec_dot_iq4_xs_q8_1_scale(bq4, iqs);
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        int s = sumi[col];
        s *= ls - 32;
        const float d = __half2float(bq4->d) * __low2float((y + col*stride_col_y + kby + iqs/4)->ds);
        dots[col] = d * s;
    }
}

// QC2 — Q5_0: the 5th bit of each weight is assembled from `qh` with four shift+mask pairs per
// 32-bit group, ten integer ops per group that the generic path repeats for every destination column.
// Assemble the group once and dp4a it into one integer accumulator per column. The accumulation order
// within a column, the scale multiply and the -16 offset term are exactly those of vec_dot_q5_0_q8_1,
// so each column's dot is bit-identical to the single-column path.
template<int ncols_dst>
static __device__ __forceinline__ void vec_dot_q5_0_q8_1_multi(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int kby, const int kbx, const int iqs,
        float (&dots)[ncols_dst]) {
    const block_q5_0 * bq5_0 = (const block_q5_0 *) vbq + kbx;

    int sumi[ncols_dst];
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        sumi[col] = 0;
    }

    const int qh = get_int_b2(bq5_0->qh, 0);
#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = qh >> (4 * (iqs + i));

        int vi0 = (vl >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh << 25) & 0x10000000; // 3 -> 28

        int vi1 = (vl >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh <<  9) & 0x10000000; // 19 -> 28

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            const block_q8_1 * bq8 = y + col*stride_col_y + kby;
            sumi[col] = ggml_cuda_dp4a(vi0, get_int_b4(bq8->qs, iqs + i),          sumi[col]);
            sumi[col] = ggml_cuda_dp4a(vi1, get_int_b4(bq8->qs, iqs + i + QI5_0), sumi[col]);
        }
    }

    const float d5 = bq5_0->d;
#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        const float2 ds8f = __half22float2((y + col*stride_col_y + kby)->ds);
        // second part effectively subtracts 16 from each quant value
        dots[col] = d5 * (sumi[col] * ds8f.x - (16*VDR_Q5_0_Q8_1_MMVQ/QI5_0) * ds8f.y);
    }
}


static inline bool ggml_cuda_sm86_iq4_reuse() { return mmvq_detail::sm86_iq4_reuse(); }
static inline bool ggml_cuda_sm86_q5_0_reuse() { return mmvq_detail::sm86_q5_0_reuse(); }
static inline bool ggml_cuda_qc4_nw1() { return mmvq_detail::qc4_nw1(); }
static inline int  ggml_cuda_sm86_iq3_smem_grid_max_ncols(ggml_type type) { return mmvq_detail::sm86_iq3_smem_grid_max_ncols(type); }
static inline int  ggml_cuda_sm86_iq2_smem_grid_env() { return mmvq_detail::sm86_iq2_smem_grid_env(); }

static bool ggml_cuda_sm86_iq2_smem_grid_use(ggml_type type, int ncols_dst) {
    const int env = ggml_cuda_sm86_iq2_smem_grid_env();
    if (env >= 0) {
        return ncols_dst <= env;
    }
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:  return true;
        case GGML_TYPE_IQ2_S:   return ncols_dst >= 2 && ncols_dst <= 5;
        default:                return false;
    }
}

// A plain mat-vec of up to 8192 columns does not earn the per-block copy back. RTX 3090, 300 W, held load, us with / without the copy,
// 17408 x 5120: iq3_xxs 75.5 / 72.3, iq3_s 80.7 / 79.1, iq2_xxs 66.9 / 62.3, iq2_xs 74.6 / 67.4; with a fused gate or longer rows the copy wins.
// Same values either way. The two switches above, when set, decide alone (=4 for IQ3, =1 for IQ2: with the copy as before).
static bool ggml_cuda_sm86_smem_grid_short(ggml_type type, int ncols_dst, uint32_t ncols_x, bool gate) {
    static const bool iq3_set = getenv("GGML_CUDA_SM86_IQ3_SMEM_GRID") != nullptr;
    static const bool iq2_set = getenv("GGML_CUDA_SM86_IQ2_SMEM_GRID") != nullptr;
    const bool set = type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ? iq3_set : iq2_set;
    return !set && ncols_dst == 1 && !gate && ncols_x <= 8192;
}

static constexpr __host__ __device__ bool ggml_cuda_mmvq_smem_grid_type(ggml_type type) {
    return type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
           type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S;
}

// PTQ1_0 cross-column reuse (widths 2-8) is exact and on by default for SM86; GGML_CUDA_SM86_PTQ1_REUSE=0 disables it.
// Without it the generic path re-unpacks the 128-trit block once per column per row (4 cols x 8 rows unrolled) and
// spills 540-1260 B per thread at widths 2-4 (ptxas, 2026-09-17), which made a width-4 MTP verify cost 4.4 T=1 steps.

static inline bool ggml_cuda_sm86_ptq1_reuse() { return mmvq_detail::sm86_ptq1_reuse(); }
static inline bool ggml_cuda_sm86_exact_reuse() { return mmvq_detail::sm86_exact_reuse(); }

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_PQ2_0: return vec_dot_pq2_0_q8_1;
        case GGML_TYPE_PTQ1_0: return vec_dot_ptq1_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

// fork: Q2_K / Q3_K / Q6_K mul_mat_vec_q, also with a fused GLU gate or bias, takes upstream #30517's VDR 2 vec dots (two ints per thread and
// step; faster, last bits differ from the VDR 1 kernels). On for Ampere; GGML_CUDA_MMVQ_LOWBIT_VDR2=0 or
// LLAMA_DEFAULTS=legacy restores the VDR 1 kernels, =1 turns it on elsewhere.
static constexpr __host__ __device__ bool mmvq_lowbit_vdr2_type(ggml_type type) {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K;
}


static inline bool ggml_cuda_mmvq_lowbit_vdr2() { return mmvq_detail::lowbit_vdr2(); }

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_PQ2_0: return VDR_PQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_PTQ1_0: return VDR_PTQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    return MMVQ_PARAMETERS_GB10;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DGX_SPARK) {
        return MMVQ_PARAMETERS_GB10;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}


template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// QC4 -- MMVQ launch parameters for SM86. This build is CMAKE_CUDA_ARCHITECTURES=86 only and
// get_device_table_id() gates MMVQ_PARAMETERS_TURING on cc < AMPERE, so SM86 falls through to
// GENERIC: GENERIC *is* the Ampere table here. There is no tuned Ampere table in this fork or
// upstream. These macros exist so a sweep can retune the cells the decode path actually uses
// (ncols_dst 1..4 -- production runs --spec-draft-n-max 3, so verify width never exceeds 4)
// by editing one file, not one compile flag that rebuilds every template instance.
#ifndef QC4_NWARPS_1
#define QC4_NWARPS_1 4
#define QC4_NWARPS_2 4
#define QC4_NWARPS_3 4
#define QC4_NWARPS_4 4
#ifndef PTQ1_REUSE_ROWS_2_4
#define PTQ1_REUSE_ROWS_2_4 8
#endif
#ifndef PTQ1_REUSE_ROWS_5_8
#define PTQ1_REUSE_ROWS_5_8 8
#endif
#define QC4_ROWS_1   1
#define QC4_ROWS_2   8
#define QC4_ROWS_3   8
#define QC4_ROWS_4   8
#endif
// Verify widths 5..8 (W58, KDEV 2026-09-17, microbench m=4096 k=14336): rows 8 is the whole win, nwarps 2 beats 4
// for iq4_xs/q5_0/q6_K (width 5 = 1.03x width 4 for iq4_xs, was 1.33x; width 8 = 1.25x, was 1.94x); the Q4_K/Q5_K
// reuse kernel wants nwarps 4. PTQ1_0 keeps rows 2 (ALU-bound, see calc_rows_per_block).
#ifndef QC4_NWARPS_5
#define QC4_NWARPS_5 2
#define QC4_NWARPS_6 2
#define QC4_NWARPS_7 2
#define QC4_NWARPS_8 2
#define QC4_ROWS_5   8
#define QC4_ROWS_6   8
#define QC4_ROWS_7   8
#define QC4_ROWS_8   8
#endif
#ifndef QC4_NWARPS_58_K
#define QC4_NWARPS_58_K 4
#endif

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id,
        bool small_k = false, bool halve_iters = false, bool nw1 = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1: return QC4_NWARPS_1;
            case 2: return nw1 ? 1 : QC4_NWARPS_2;
            case 3: return nw1 ? 1 : QC4_NWARPS_3;
            case 4: return nw1 ? 1 : QC4_NWARPS_4;
            case 5: return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) ? QC4_NWARPS_58_K : QC4_NWARPS_5;
            case 6: return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) ? QC4_NWARPS_58_K : QC4_NWARPS_6;
            case 7: return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) ? QC4_NWARPS_58_K : QC4_NWARPS_7;
            case 8: return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) ? QC4_NWARPS_58_K : QC4_NWARPS_8;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            // fork: upstream #30517's GCN Q3_K/Q6_K nwarps tweaks go with its VDR 2 vec dots, which are not taken
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1,
        int rows_override = 0) {
    if (rows_override > 0) {
        return rows_override; // [SMALLM] see ggml_cuda_mmvq_smallm
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        if (type == GGML_TYPE_PTQ1_0 && ncols_dst >= 2 && ncols_dst <= 4) {
            return PTQ1_REUSE_ROWS_2_4; // y loads are shared across the rows of a block; the reuse lane kernel needs enough rows to amortize them
        }
        if (type == GGML_TYPE_PTQ1_0 && ncols_dst >= 5 && ncols_dst <= 8) {
            return PTQ1_REUSE_ROWS_5_8;
        }
        switch (ncols_dst) {
            case 1: return small_k ? nwarps : (mmvq_two_rows_ncols1(type) ? 2 : QC4_ROWS_1); // upstream #30517
            case 2: return QC4_ROWS_2;
            case 3: return QC4_ROWS_3;
            case 4: return QC4_ROWS_4;
            case 5: return QC4_ROWS_5;
            case 6: return QC4_ROWS_6;
            case 7: return QC4_ROWS_7;
            case 8: return QC4_ROWS_8;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return table_id == MMVQ_PARAMETERS_GENERIC && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false,
          bool reuse_weights = false, bool nw1 = false, bool smem_grid = false, bool check_rows = true, int rows_override = 0,
          bool lowbit_vdr2 = false>
static __device__ __forceinline__ void mul_mat_vec_q_body(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device & fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t nrows_x, const uint32_t blk_x) {
    // Indexed output columns span all routed experts. Their stride is not
    // the logical row count: tail blocks must not read or overwrite the next expert.
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    // PTQ1_0 verify widths (reuse path, ncols_dst >= 2) split each 128-weight block over 4 lanes
    // (VDR 1) so a lane unpacks a quarter block once and dots every column; width 1 keeps the
    // whole-block VDR 4 so K=5120 still takes the small-K launch shape (measured faster at T=1).
    // lowbit_vdr2 (GGML_CUDA_MMVQ_LOWBIT_VDR2): upstream #30517's VDR 2 Q2_K / Q3_K / Q6_K vec dots (mmvq-lowbit-vdr2.cuh)
    static_assert(!lowbit_vdr2 || mmvq_lowbit_vdr2_type(type), "lowbit_vdr2 is for Q2_K / Q3_K / Q6_K");
    constexpr int vdr = lowbit_vdr2 ? 2 : (type == GGML_TYPE_PTQ1_0 && reuse_weights) ? 1 : get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, nw1);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps, rows_override);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blk_x; // fork (INKGLUE): blockIdx.x, or the block within a grouped member
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    // GGML_CUDA_SM86_IQ3_SMEM_GRID: cooperative copy of the IQ3 codebook into shared memory.
    // One __syncthreads() per block, amortized over the whole K loop.
    // Table sizes in 32-bit words: iq3_xxs 256 (1 KB), iq3_s 512 (2 KB), iq2_xxs 512 (2 KB), iq2_xs 1024 (4 KB),
    // iq2_s 2048 (8 KB). All are static const __device__ tables in global memory (ggml-common.h).
    constexpr bool use_smem_grid = smem_grid && ggml_cuda_mmvq_smem_grid_type(type);
    constexpr int  smem_grid_n   = type == GGML_TYPE_IQ3_XXS ? 256 : type == GGML_TYPE_IQ3_S ? 512 :
                                   type == GGML_TYPE_IQ2_XXS ? 512 : type == GGML_TYPE_IQ2_XS ? 1024 : 2048;
    [[maybe_unused]] __shared__ uint32_t grid_s[use_smem_grid ? smem_grid_n : 1];
    if constexpr (use_smem_grid) {
        const uint32_t * grid_g = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : type == GGML_TYPE_IQ3_S ? iq3s_grid :
                                  type == GGML_TYPE_IQ2_XXS ? (const uint32_t *) iq2xxs_grid :
                                  type == GGML_TYPE_IQ2_XS  ? (const uint32_t *) iq2xs_grid : (const uint32_t *) iq2s_grid;
#pragma unroll
        for (int i = tid; i < smem_grid_n; i += nwarps*warp_size) {
            grid_s[i] = grid_g[i];
        }
        __syncthreads();
    }
    auto vec_dot = [&](const void * vbq, const block_q8_1 * bq8, const int kbx_, const int iqs_) -> float {
        if constexpr (use_smem_grid && type == GGML_TYPE_IQ3_XXS) {
            return vec_dot_iq3_xxs_q8_1_impl(grid_s, vbq, bq8, kbx_, iqs_);
        } else if constexpr (use_smem_grid && type == GGML_TYPE_IQ3_S) {
            return vec_dot_iq3_s_q8_1_impl(grid_s, vbq, bq8, kbx_, iqs_);
        } else if constexpr (use_smem_grid && type == GGML_TYPE_IQ2_XXS) {
            return vec_dot_iq2_xxs_q8_1_impl((const uint2 *) grid_s, vbq, bq8, kbx_, iqs_);
        } else if constexpr (use_smem_grid && type == GGML_TYPE_IQ2_XS) {
            return vec_dot_iq2_xs_q8_1_impl((const uint2 *) grid_s, vbq, bq8, kbx_, iqs_);
        } else if constexpr (use_smem_grid && type == GGML_TYPE_IQ2_S) {
            return vec_dot_iq2_s_q8_1_impl((const uint2 *) grid_s, vbq, bq8, kbx_, iqs_);
        } else if constexpr (lowbit_vdr2 && type == GGML_TYPE_Q2_K) {
            return vec_dot_q2_K_q8_1_vdr2(vbq, bq8, kbx_, iqs_);
        } else if constexpr (lowbit_vdr2 && type == GGML_TYPE_Q3_K) {
            return vec_dot_q3_K_q8_1_vdr2(vbq, bq8, kbx_, iqs_);
        } else if constexpr (lowbit_vdr2 && type == GGML_TYPE_Q6_K) {
            return vec_dot_q6_K_q8_1_vdr2(vbq, bq8, kbx_, iqs_);
        } else {
            return vec_dot_q_cuda(vbq, bq8, kbx_, iqs_);
        }
    };

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    // A skipped route (id < 0: [EP2C] computed on the other card; mixed IQ4_NL banks also mark zero-weight
    // filler slots with -1) reads no weights and writes exact zeros, which also overwrites reused output.
    if (!shared_expert && ncols_dst == 1 && ids && (int32_t) channel_x < 0) {
        for (int row = row0 + tid; row < row0 + rows_per_cuda_block && row < (int) nrows_x;
                row += nwarps*warp_size) {
            dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            constexpr int pf_dist = 2; // loop iterations, not blocks
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (check_rows) {
                        if (uint32_t(row0 + i) >= nrows_x) { continue; }
                    }
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (reuse_weights && type == GGML_TYPE_PTQ1_0) {
            // 4 lanes per 128-weight block (kqs = lane, VDR 1): the lane's y ints, scales and y sums are loaded
            // once per k step and shared by every row below; each lane unpacks its share once and dots every column.
            // Kept in its own branch: declaring the lane struct for the other reuse types put its 160-byte y array
            // on the stack of the iq4_xs width-5 kernel (REG 179 -> 109 + 160 B spill, 3x slower).
            ptq1_lane_y<ncols_dst> ptq1_y;
            ptq1_0_lane_load_y<ncols_dst>(y + kby, kqs, stride_col_y, ptq1_y);
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if constexpr (check_rows) {
                    if (uint32_t(row0 + i) >= nrows_x) { continue; }
                }
                float dots[ncols_dst];
                vec_dot_ptq1_0_q8_1_lane<ncols_dst>(
                    vx, kbx_offset + i*stride_row_x + kbx, kqs, ptq1_y, dots);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += dots[j];
                }
            }
        } else if constexpr (reuse_weights && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q5_0)) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if constexpr (check_rows) {
                    if (uint32_t(row0 + i) >= nrows_x) { continue; }
                }
                float dots[ncols_dst];
                if constexpr (type == GGML_TYPE_IQ4_XS) {
                    vec_dot_iq4_xs_q8_1_multi<ncols_dst>(
                        vx, y, stride_col_y, kby, kbx_offset + i*stride_row_x + kbx, kqs, dots);
                } else if constexpr (type == GGML_TYPE_Q5_0) {
                    vec_dot_q5_0_q8_1_multi<ncols_dst>(
                        vx, y, stride_col_y, kby, kbx_offset + i*stride_row_x + kbx, kqs, dots);
                } else if constexpr (type == GGML_TYPE_Q4_K) {
                    vec_dot_q4_K_q8_1_multi<ncols_dst>(
                        vx, y, stride_col_y, kby, kbx_offset + i*stride_row_x + kbx, kqs, dots);
                } else {
                    vec_dot_q5_K_q8_1_multi<ncols_dst>(
                        vx, y, stride_col_y, kby, kbx_offset + i*stride_row_x + kbx, kqs, dots);
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += dots[j];
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float gate_dots[ncols_dst];
                        if constexpr (type == GGML_TYPE_IQ4_XS) {
                            vec_dot_iq4_xs_q8_1_multi<ncols_dst>(
                                vgate, y, stride_col_y, kby, kbx_offset + i*stride_row_x + kbx, kqs, gate_dots);
                        } else {
                            static_assert(type == GGML_TYPE_Q4_K, "unsupported fused weight reuse type");
                            vec_dot_q4_K_q8_1_multi<ncols_dst>(
                                vgate, y, stride_col_y, kby, kbx_offset + i*stride_row_x + kbx, kqs, gate_dots);
                        }
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] += gate_dots[j];
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (check_rows) {
                        if (uint32_t(row0 + i) >= nrows_x) { continue; }
                    }
                    tmp[j][i] += vec_dot(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false,
          bool reuse_weights = false, bool nw1 = false, bool smem_grid = false, bool check_rows = true, int rows_override = 0,
          bool lowbit_vdr2 = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters, nw1)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t nrows_x) {
    mul_mat_vec_q_body<type, ncols_dst, has_fusion, small_k, halve_iters, reuse_weights, nw1, smem_grid, check_rows, rows_override,
        lowbit_vdr2>(
        vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
        stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x, blockIdx.x);
}

// fork (INKGLUE): several single-column products that share one activation in one launch. Block b runs member k's
// row block b - blk_begin[k] through the same body (same nwarps and K split as each member's own launch), so every
// output is bit-identical to the separate launches; only the launch count changes.
#define MMVQ_GROUP_MAX 8
struct mmvq_group_args {
    const void * vx[MMVQ_GROUP_MAX];
    const void * vy[MMVQ_GROUP_MAX];
    float      * dst[MMVQ_GROUP_MAX];
    uint32_t     blk_end[MMVQ_GROUP_MAX];
    uint32_t     nrows[MMVQ_GROUP_MAX];
    int          n;
};

template <ggml_type type, int c_rows_per_block, bool has_fusion = false, bool has_clamp = false, bool route_filter = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr,
        const int32_t * ids_ptr, const int32_t * act_ids_ptr, const int32_t * gate_ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const float up_min, const float up_max, const float gate_min, const float gate_max,
        const void * const * expert_table, const void * const * gate_table, const bool rank_major,
        const uint8_t * route_hot, const int route_want_hot, const void * bank_zero) {
    // [VFLOOR] rank_major (GGML_MOE_MMV_RANK_MAJOR=1): the grid is (ranks, row blocks) instead of (row blocks, ranks),
    // so the blocks of every rank for one row block run together and tokens that share an expert read its rows from L2.
    // Every output keeps the same arithmetic (bit-identical); only the block order changes.
    const uint32_t blk_row  = rank_major ? blockIdx.y : blockIdx.x;
    const uint32_t blk_rank = rank_major ? blockIdx.x : blockIdx.y;
    const uint32_t n_rank   = rank_major ? gridDim.x  : gridDim.y;
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT act_ids = act_ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT gate_ids = gate_ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blk_rank == n_rank - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blk_row;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blk_rank;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    // skipped route (id < 0, see mul_mat_vec_q_body): no weight reads, exact zeros
    if (!shared_expert && (int32_t) channel_x < 0) {
        if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    if constexpr (route_filter) {
        // fork (missjoin hit-first): a pass computes only the routes whose expert residency matches
        // route_want_hot; the complementary pass computes the rest. Every route runs exactly once, in
        // the same code with the same inputs, so the results are bit-identical.
        if (!shared_expert && (route_hot[channel_x] != 0) != (route_want_hot != 0)) {
            return;
        }
        if (!shared_expert && expert_table && bank_zero && expert_table[channel_x] == moe_bz(bank_zero)) {
            if (moe_bz_write(bank_zero) && threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
                dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
    }
    // the fork MoE slot cache keeps the gate weights in a separate pool with their own slot ids;
    // upstream fusion keeps the gate in the same expert layout, so fall back to channel_x there.
    const uint32_t channel_gate = shared_expert ? 0 : gate_ids ? gate_ids[channel_dst + token_idx * ids_stride] : channel_x;
    const uint32_t channel_y = act_ids && !shared_expert
        ? act_ids[channel_dst + token_idx * ids_stride]
        : fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    if (expert_table && !shared_expert) {
        vx = expert_table[channel_x];
    }
    const int kbx_offset  = (expert_table && !shared_expert ? 0 : channel_x*stride_channel_x) + row0*stride_row_x;
    if constexpr (has_fusion) {
        if (gate_table && !shared_expert) {
            vgate = gate_table[channel_gate];
        }
    }
    const int gate_kbx_offset = (gate_table && !shared_expert ? 0 : channel_gate*stride_channel_x) + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            // the fork MoE slot cache hands out a partially filled last row block, those rows
            // are not backed by memory, so they must not be read.
            if (uint32_t(row0 + i) < nrows_x) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], gate_kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                // fork: the fused MoE slot cache carries the model own up/gate clamp bounds
                if constexpr (has_clamp) {
                    result     = fmaxf(fminf(result,     up_max),   up_min);
                    gate_value = fmaxf(fminf(gate_value, gate_max), gate_min);
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_clamp) {
        GGML_UNUSED_VARS(up_min, up_max, gate_min, gate_max);
    }
    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale, gate_kbx_offset);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id,
        const bool small_k = false, const bool halve_iters = false, const bool nw1 = false, const int rows_override = 0) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, nw1);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps, rows_override);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool nw1 = false, int rows_override = 0>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t nrows_x, cudaStream_t stream) {

    auto launch = [&](auto check_rows_tag) {
        constexpr bool check_rows = decltype(check_rows_tag)::value;
        const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

        [[maybe_unused]] bool iq3_smem = false; // staged codebook grid (IQ3 and IQ2 types)
        if constexpr (ggml_cuda_mmvq_smem_grid_type(type)) {
            const int device = ggml_cuda_get_device();
            const int cc = ggml_cuda_info().devices[device].cc;
            const bool use = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S) ?
                c_ncols_dst <= ggml_cuda_sm86_iq3_smem_grid_max_ncols(type) : ggml_cuda_sm86_iq2_smem_grid_use(type, c_ncols_dst);
            iq3_smem = cc == 860 && use && !ggml_cuda_sm86_smem_grid_short(type, c_ncols_dst, ncols_x, fusion.gate != nullptr);
        }

        // [SMALLM] rows_override launches are only made without fusion (see MMVQ_SMALLM_TRY), so skip the fused kernels.
        if constexpr (rows_override == 0 && (c_ncols_dst == 1 || (c_ncols_dst <= 8 &&
                (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K)))) {
            if (has_fusion) {
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
                if constexpr (ggml_cuda_mmvq_smem_grid_type(type)) {
                    if (iq3_smem) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, false, nw1, true, check_rows, rows_override>, launch_params,
                             vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                        return;
                    }
                }
                if constexpr ((type == GGML_TYPE_IQ4_XS && c_ncols_dst >= 2 && c_ncols_dst <= 5) ||
                        (type == GGML_TYPE_Q4_K && c_ncols_dst >= 3 && c_ncols_dst <= 5)) {
                    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                    const bool reuse = type == GGML_TYPE_IQ4_XS ? ggml_cuda_sm86_iq4_reuse() : ggml_cuda_sm86_exact_reuse();
                    if (cc == 860 && reuse) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, true, nw1, false, check_rows, rows_override>, launch_params,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                        return;
                    }
                }
                if constexpr (mmvq_lowbit_vdr2_type(type)) {
                    if (ggml_cuda_mmvq_lowbit_vdr2()) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, false, nw1, false, check_rows, rows_override, true>, launch_params,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                        return;
                    }
                }
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, false, nw1, false, check_rows, rows_override>, launch_params,
                     vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                return;
            }
        }

        GGML_ASSERT(!has_fusion && "unsupported batch fusion type");

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
        if constexpr (ggml_cuda_mmvq_smem_grid_type(type)) {
            if (iq3_smem) {
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, nw1, true, check_rows, rows_override>, launch_params,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                return;
            }
        }
        if constexpr (((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && c_ncols_dst >= 3 && c_ncols_dst <= 5) ||
                      ((type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q5_0) && c_ncols_dst >= 2 && c_ncols_dst <= 5) ||
                      (type == GGML_TYPE_PTQ1_0 && c_ncols_dst >= 2 && c_ncols_dst <= 8)) {
            const int device = ggml_cuda_get_device();
            const int cc = ggml_cuda_info().devices[device].cc;
            const bool reuse = type == GGML_TYPE_PTQ1_0 ? ggml_cuda_sm86_ptq1_reuse() :
                               type == GGML_TYPE_IQ4_XS ? ggml_cuda_sm86_iq4_reuse() :
                               type == GGML_TYPE_Q5_0   ? ggml_cuda_sm86_q5_0_reuse() : ggml_cuda_sm86_exact_reuse();
            if (cc == 860 && reuse) {
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, true, nw1, false, check_rows, rows_override>, launch_params,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                return;
            }
        }
        if constexpr (mmvq_lowbit_vdr2_type(type)) {
            if (ggml_cuda_mmvq_lowbit_vdr2()) {
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, nw1, false, check_rows, rows_override, true>, launch_params,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
                return;
            }
        }
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, nw1, false, check_rows, rows_override>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x);
    };

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int rows_per_block = calc_rows_per_block(type, c_ncols_dst, get_device_table_id(cc), small_k, block_dims.y, rows_override);
    if constexpr (rows_override > 0) {
        // [SMALLM] the caller guarantees nrows_x % rows_override == 0, so only the unguarded kernel is built.
        GGML_ASSERT(nrows_x % rows_per_block == 0);
        launch(std::false_type{});
        return;
    }
    // Keep partial-row guards; specialize complete row blocks before launch.
    if (nrows_x % rows_per_block == 0) {
        launch(std::false_type{});
    } else {
        launch(std::true_type{});
    }
}


template <ggml_type type, bool has_fusion = false, bool has_clamp = false, bool route_filter = false>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const int32_t * act_ids, const int32_t * gate_ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst,
        const float up_min, const float up_max, const float gate_min,
        const float gate_max, cudaStream_t stream, const void * const * expert_table = nullptr, const void * const * gate_table = nullptr,
        const uint8_t * route_hot = nullptr, const int route_want_hot = 0) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const bool rank_major_env = mmvq_detail::moe_rank_major_env();
    const int64_t nranks = nchannels_dst + (fusion.shared_up != nullptr);
    const bool rank_major = rank_major_env && nblocks_rows <= 65535;
    const dim3 block_nums = rank_major ? dim3(nranks, nblocks_rows) : dim3(nblocks_rows, nranks);
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, has_fusion, has_clamp, route_filter>, launch_params,
        vx, vy, ids, act_ids, gate_ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        ncols_dst, ids_stride, up_min, up_max, gate_min, gate_max, expert_table, gate_table, rank_major, route_hot, route_want_hot,
        moe_bank_zero_cur());
}

static inline int ggml_cuda_mmvq_smallm_max_rows() { return mmvq_detail::smallm_max_rows(); }
static inline int ggml_cuda_mmvq_smallm_rpb() { return mmvq_detail::smallm_rpb(); }
static constexpr bool ggml_cuda_mmvq_smallm_type(ggml_type type) {
    return type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_IQ3_S  || type == GGML_TYPE_IQ4_NL;
}

// [#45] Thin launch for matrices with few rows at verify widths 2..8. The GDN gate projections ssm_alpha and
// ssm_beta are 48 rows x 5120 (Q8_0 in the ATX/RVN/Swift IQ4_XS quants, PTQ1_0 in the Swift ternary quant); the
// table launch packs 8 rows per CTA at widths >= 2, so each one fills 6 CTAs on an 84-SM card and runs
// latency-bound (9.0 us per call, 96 calls per verify round). Here each CTA owns one row and its nwarps warps split
// K, giving nrows CTAs. The cross-warp sum has a fixed order, so the result is deterministic, but it groups partial
// sums differently from the table launch: not bit-identical to it. Opt-in: GGML_CUDA_MMVQ_THIN=<max rows> (off when
// unset or 0), GGML_CUDA_MMVQ_THIN_NWARPS=4|8 (default 4).

static inline int ggml_cuda_mmvq_thin_max_rows() { return mmvq_detail::thin_max_rows(); }
static inline int ggml_cuda_mmvq_thin_nwarps() { return mmvq_detail::thin_nwarps(); }
static constexpr bool ggml_cuda_mmvq_thin_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_PTQ1_0;
}

