// Fused 2..6-way linear-attention input projection for NVIDIA Ampere+ (sm_80+).
//
// Original Ampere (sm_80+) implementation:
//   Path 1 (Standard quantized GGUF + optional Q8_0 / BF16 / F16 / F32 companions):
//     - Supports all 20 Q8_1-dot GGUF quant types (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4,
//       Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S,
//       IQ1_M, IQ4_NL, IQ4_XS) plus mixed Q8_0 and BF16/F16/F32 companion projections.
//     - Quantizes the normalized F32 input activation X[T, K] ONCE into L2-resident block_q8_1
//       via quantize_row_q8_1_cuda, then runs all projections in a single zero-barrier grid launch
//       (0 B register spills), while BF16/F16/F32 CTAs in the same launch compute exact full-precision
//       dot products directly from X in L2 using 4-warp frows reduction order.
//     - Automatically skips repacked/planar layouts (Q8P, Q4U-compact, planar NVFP4, BF16-det) and
//       defers wider verify batches (T >= 3 on Tensor-Core MMQ_FEW types, T >= 4 on Q8_0).
//
//   Path 2 (AI65NL + BF16/F16/F32 mixed groups):
//     - Executes all AI65NL slabs (DP4A at T=1, IMMA.16832.S8 at T=2..8) and all BF16/F16/F32
//       companion rows (e.g. Beta + Decay) in a single grid launch, eliminating all companion
//       launches and tail-wave underutilization.

#include "linattn-inproj-fused.cuh"
#include "ai65-verify-fast.cuh"
#include "amp-mq8.cuh"
#include "amp-mq8n.cuh"
#include "amp-mt.cuh"
#include "amp-mv.cuh"
#include "ampere-opt.cuh"
#include "bf16-det.cuh"
#include "g15-q4u-s4.cuh"
#include "ggml-defaults.h"
#include "mmvq-lowbit-vdr2.cuh"
#include "nvfp4-planar.cuh"
#include "q8a16.cuh"
#include "q8p.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "../ggml-ai65nl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static constexpr int LINATTN_MAX_PROJS = GGML_CUDA_LINATTN_FUSE6_MAX_PROJS;
static constexpr int LINATTN_MAX_T     = 8;
static constexpr int LINATTN_AMP_REACH = 16; // nodes on each side in which the products of one activation are looked for
static constexpr int LINATTN_NWARPS    = 4;
static constexpr int LINATTN_NT        = LINATTN_NWARPS * WARP_SIZE; // 128 threads

static std::atomic<int64_t> g_linattn_fuse6_dispatches{0};

enum linattn_proj_kind : int {
    LINATTN_KIND_QUANT = 0,
    LINATTN_KIND_BF16  = 1,
    LINATTN_KIND_F16   = 2,
    LINATTN_KIND_F32   = 3,
    LINATTN_KIND_Q8_0  = 4,
};

struct linattn_q8smem_desc {
    int            n_proj;
    const void   * W[LINATTN_MAX_PROJS];
    float        * Y[LINATTN_MAX_PROJS];
    int            M[LINATTN_MAX_PROJS];
    int            cta_end[LINATTN_MAX_PROJS];
    int            kind[LINATTN_MAX_PROJS];
    int64_t        row_bytes[LINATTN_MAX_PROJS];
    int64_t        dst_col_stride[LINATTN_MAX_PROJS];
};

struct linattn_ai65_mixed_desc {
    int             n_ai65;
    int             n_dense;
    int             total_slabs;
    const uint8_t * W_ai65[LINATTN_MAX_PROJS];
    float         * Y_ai65[LINATTN_MAX_PROJS];
    int             slab_end[LINATTN_MAX_PROJS];
    int             M_ai65[LINATTN_MAX_PROJS];
    int64_t         dst_stride_ai65[LINATTN_MAX_PROJS];

    const void    * W_dense[LINATTN_MAX_PROJS];
    float         * Y_dense[LINATTN_MAX_PROJS];
    int             dense_cta_end[LINATTN_MAX_PROJS];
    int             M_dense[LINATTN_MAX_PROJS];
    int             dense_kind[LINATTN_MAX_PROJS];
    int64_t         dense_row_bytes[LINATTN_MAX_PROJS];
    int64_t         dst_stride_dense[LINATTN_MAX_PROJS];
};

static bool linattn_type_is_std_quant(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static bool linattn_type_is_dense(ggml_type t) {
    return t == GGML_TYPE_BF16 || t == GGML_TYPE_F16 || t == GGML_TYPE_F32;
}

static int linattn_dense_kind(ggml_type t) {
    switch (t) {
        case GGML_TYPE_BF16: return LINATTN_KIND_BF16;
        case GGML_TYPE_F16:  return LINATTN_KIND_F16;
        case GGML_TYPE_F32:  return LINATTN_KIND_F32;
        default:             return -1;
    }
}

static bool linattn_node_eligible_structural(const ggml_tensor * n) {
    if (n == nullptr || n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr || n->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * w = n->src[0];
    const ggml_tensor * x = n->src[1];
    if (w->op != GGML_OP_NONE || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || n->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || n->ne[2] != 1 || n->ne[3] != 1) {
        return false;
    }
    if (ggml_get_op_params_i32(n, 1) != 0) {
        return false;
    }
    if (w->ne[0] <= 0 || w->ne[1] <= 0) {
        return false;
    }
    // Never read repacked / planar / batch-invariant-opted-in weights as standard block layouts.
    if (ggml_cuda_q8p_active() &&
            (ggml_cuda_q8p_touches(w) || ggml_cuda_q8p_touches(x) || ggml_cuda_q8p_touches(n))) {
        return false;
    }
    if (g15_q4u_s4_active() && g15_q4u_s4_touches(w)) {
        return false;
    }
    if (ggml_cuda_nvfp4_planar_active() &&
            (ggml_cuda_nvfp4_planar_any(w) || ggml_cuda_nvfp4_planar_any(x))) {
        return false;
    }
    if (ggml_cuda_bf16_det_takes(w)) {
        return false;
    }
    const ggml_type t = w->type;
    if (t == GGML_TYPE_AI65NL) {
        return (w->ne[0] % 128) == 0 && (w->ne[1] % 16) == 0 && w->ne[1] >= 16;
    }
    if (linattn_type_is_std_quant(t)) {
        const int64_t qk = ggml_blck_size(t);
        return qk > 0 && (w->ne[0] % qk) == 0 && (w->ne[0] % QK8_1) == 0;
    }
    if (linattn_type_is_dense(t)) {
        return (w->ne[0] % 32) == 0;
    }
    return false;
}

static bool linattn_is_pure_view(const ggml_tensor * k) {
    return k->op == GGML_OP_VIEW || k->op == GGML_OP_RESHAPE ||
           k->op == GGML_OP_PERMUTE || k->op == GGML_OP_TRANSPOSE;
}

static const ggml_tensor * linattn_view_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool linattn_is_glu_pair_start(const ggml_cgraph * g, int i, const std::vector<char> * taken) {
    if (i + 2 >= g->n_nodes) {
        return false;
    }
    if (taken != nullptr && ((*taken)[i + 1] || (*taken)[i + 2])) {
        return false;
    }
    const ggml_tensor * a   = g->nodes[i];
    const ggml_tensor * b   = g->nodes[i + 1];
    const ggml_tensor * glu = g->nodes[i + 2];
    if (b->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    return (glu->src[0] == a && glu->src[1] == b) || (glu->src[1] == a && glu->src[0] == b);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// =================================================================================================
// Device helpers for Standard GGUF Quant + Dense (BF16/F16/F32) 6-way Fused Kernel
// =================================================================================================

template <ggml_type QTYPE>
static constexpr __device__ int linattn_vdr() {
    if constexpr (QTYPE == GGML_TYPE_Q4_0)    return VDR_Q4_0_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q4_1)    return VDR_Q4_1_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q5_0)    return VDR_Q5_0_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q5_1)    return VDR_Q5_1_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q8_0)    return VDR_Q8_0_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_MXFP4)   return VDR_MXFP4_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q2_K)    return VDR_Q2_K_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q3_K)    return VDR_Q3_K_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q4_K)    return VDR_Q4_K_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q5_K)    return VDR_Q5_K_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_Q6_K)    return 2; // vec_dot_q6_K_q8_1_vdr2 (qi/vdr = 32)
    if constexpr (QTYPE == GGML_TYPE_IQ2_XXS) return VDR_IQ2_XXS_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ2_XS)  return VDR_IQ2_XS_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ2_S)   return VDR_IQ2_S_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ3_XXS) return VDR_IQ3_XXS_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ3_S)   return VDR_IQ3_S_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ1_S)   return VDR_IQ1_S_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ1_M)   return VDR_IQ1_M_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ4_NL)  return VDR_IQ4_NL_Q8_1_MMVQ;
    if constexpr (QTYPE == GGML_TYPE_IQ4_XS)  return VDR_IQ4_XS_Q8_1_MMVQ;
    return 1;
}

template <ggml_type QTYPE>
static __device__ __forceinline__ float linattn_vec_dot(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8,
        int kbx,
        int iqs) {
    if constexpr (QTYPE == GGML_TYPE_Q4_0)    return vec_dot_q4_0_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q4_1)    return vec_dot_q4_1_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q5_0)    return vec_dot_q5_0_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q5_1)    return vec_dot_q5_1_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q8_0)    return vec_dot_q8_0_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_MXFP4)   return vec_dot_mxfp4_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q2_K)    return vec_dot_q2_K_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q3_K)    return vec_dot_q3_K_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q4_K)    return vec_dot_q4_K_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q5_K)    return vec_dot_q5_K_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_Q6_K)    return vec_dot_q6_K_q8_1_vdr2(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ2_XXS) return vec_dot_iq2_xxs_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ2_XS)  return vec_dot_iq2_xs_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ2_S)   return vec_dot_iq2_s_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ3_XXS) return vec_dot_iq3_xxs_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ3_S)   return vec_dot_iq3_s_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ1_S)   return vec_dot_iq1_s_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ1_M)   return vec_dot_iq1_m_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ4_NL)  return vec_dot_iq4_nl_q8_1(vbq, bq8, kbx, iqs);
    if constexpr (QTYPE == GGML_TYPE_IQ4_XS)  return vec_dot_iq4_xs_q8_1(vbq, bq8, kbx, iqs);
    return 0.0f;
}

// 4-warp exact frows dot product for one BF16/F16/F32 output row across T tokens.
// Kept __noinline__ so dense tail helper registers never inflate the primary quantized/AI65NL hot path.
template <int T>
static __device__ __noinline__ void linattn_eval_dense_row(
        const void  * __restrict__ w_row,
        const float * __restrict__ X,
        float       * __restrict__ Y,
        float       * __restrict__ s_red, // [4 * T] floats in SMEM
        int                        kind,
        int                        row,
        int                        K,
        int64_t                    stride_x,
        int64_t                    dst_col_stride) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        acc[j] = 0.0f;
    }

    const float4 * x4 = reinterpret_cast<const float4 *>(X);
    const int64_t sx4 = stride_x >> 2;

    if (kind == LINATTN_KIND_BF16) {
        const uint4 * wv = reinterpret_cast<const uint4 *>(w_row);
        const int nchunks = K >> 3;
#pragma unroll 1
        for (int c = tid; c < nchunks; c += LINATTN_NT) {
            const uint4 w = __ldg(wv + c);
            const uint32_t wu[4] = { w.x, w.y, w.z, w.w };
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i + 0] = __uint_as_float(wu[i] << 16);
                wf[2 * i + 1] = __uint_as_float(wu[i] & 0xFFFF0000u);
            }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const int64_t b4 = (int64_t) j * sx4 + (int64_t) c * 2;
                const float4 y0 = __ldg(x4 + b4 + 0);
                const float4 y1 = __ldg(x4 + b4 + 1);
                acc[j] = fmaf(wf[0], y0.x, acc[j]);
                acc[j] = fmaf(wf[1], y0.y, acc[j]);
                acc[j] = fmaf(wf[2], y0.z, acc[j]);
                acc[j] = fmaf(wf[3], y0.w, acc[j]);
                acc[j] = fmaf(wf[4], y1.x, acc[j]);
                acc[j] = fmaf(wf[5], y1.y, acc[j]);
                acc[j] = fmaf(wf[6], y1.z, acc[j]);
                acc[j] = fmaf(wf[7], y1.w, acc[j]);
            }
        }
    } else if (kind == LINATTN_KIND_F16) {
        const uint4 * wv = reinterpret_cast<const uint4 *>(w_row);
        const int nchunks = K >> 3;
#pragma unroll 1
        for (int c = tid; c < nchunks; c += LINATTN_NT) {
            const uint4 w = __ldg(wv + c);
            const half2 h0 = *reinterpret_cast<const half2 *>(&w.x);
            const half2 h1 = *reinterpret_cast<const half2 *>(&w.y);
            const half2 h2 = *reinterpret_cast<const half2 *>(&w.z);
            const half2 h3 = *reinterpret_cast<const half2 *>(&w.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const int64_t b4 = (int64_t) j * sx4 + (int64_t) c * 2;
                const float4 y0 = __ldg(x4 + b4 + 0);
                const float4 y1 = __ldg(x4 + b4 + 1);
                acc[j] = fmaf(f0.x, y0.x, acc[j]);
                acc[j] = fmaf(f0.y, y0.y, acc[j]);
                acc[j] = fmaf(f1.x, y0.z, acc[j]);
                acc[j] = fmaf(f1.y, y0.w, acc[j]);
                acc[j] = fmaf(f2.x, y1.x, acc[j]);
                acc[j] = fmaf(f2.y, y1.y, acc[j]);
                acc[j] = fmaf(f3.x, y1.z, acc[j]);
                acc[j] = fmaf(f3.y, y1.w, acc[j]);
            }
        }
    } else {
        const float4 * wv = reinterpret_cast<const float4 *>(w_row);
        const int nchunks = K >> 2;
#pragma unroll 1
        for (int c = tid; c < nchunks; c += LINATTN_NT) {
            const float4 wf = __ldg(wv + c);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float4 yv = __ldg(x4 + (int64_t) j * sx4 + c);
                acc[j] = fmaf(wf.x, yv.x, acc[j]);
                acc[j] = fmaf(wf.y, yv.y, acc[j]);
                acc[j] = fmaf(wf.z, yv.z, acc[j]);
                acc[j] = fmaf(wf.w, yv.w, acc[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < T; ++j) {
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], off, WARP_SIZE);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            s_red[warp * T + j] = acc[j];
        }
    }
    __syncthreads();

    if (tid < T) {
        float val = s_red[0 * T + tid];
#pragma unroll
        for (int w = 1; w < LINATTN_NWARPS; ++w) {
            val += s_red[w * T + tid];
        }
        Y[(int64_t) tid * dst_col_stride + row] = val;
    }
}

// =================================================================================================
// KERNEL 1: Single-Launch 2..6-Way Fused Quantized (L2-resident Q8_1) + Optional Q8_0 / BF16/F16/F32
//   - X is quantized ONCE per group into a tiny L2-resident block_q8_1 buffer (3.5-11 KiB) via
//     quantize_row_q8_1_cuda, eliminating N-way redundant activation quantization AND per-CTA
//     SMEM quantization / __syncthreads() overhead.
//   - Quantized CTAs: 4 warps = 4 output rows/CTA, 0 barriers, reading L1/L2-cached block_q8_1.
//   - Dense (BF16/F16/F32) CTAs: 4 warps = 1 output row/CTA, exact frows_kernel order from X.
// =================================================================================================
template <ggml_type QTYPE, int T>
static __global__ void __launch_bounds__(LINATTN_NT, 4)
k_linattn_inproj_q8smem(
        linattn_q8smem_desc              desc,
        const block_q8_1 * __restrict__  Y_q8,
        const float      * __restrict__  X,
        int                              K,
        int64_t                          stride_x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int QK = ggml_cuda_type_traits<QTYPE>::qk;
    constexpr int QI = ggml_cuda_type_traits<QTYPE>::qi;
    constexpr int VDR = linattn_vdr<QTYPE>();
    constexpr int LANES_PER_BLK = QI / VDR;
    static_assert(WARP_SIZE % LANES_PER_BLK == 0, "LANES_PER_BLK must divide warp size");
    constexpr int BLKS_PER_STEP = WARP_SIZE / LANES_PER_BLK;
    constexpr int Q8_PER_BLK    = QK / QK8_1;
    constexpr bool SWIZZLE_IQ4  = (QTYPE == GGML_TYPE_IQ4_XS);

    const int gcta = (int) blockIdx.x;
    int proj     = 0;
    int prev_end = 0;
#pragma unroll
    for (int j = 0; j < LINATTN_MAX_PROJS; ++j) {
        if (j < desc.n_proj && gcta >= desc.cta_end[j]) {
            proj     = j + 1;
            prev_end = desc.cta_end[j];
        }
    }
    if (proj >= desc.n_proj) {
        return;
    }

    const int local_cta = gcta - prev_end;
    const int kind      = desc.kind[proj];

    if (kind != LINATTN_KIND_QUANT && kind != LINATTN_KIND_Q8_0) {
        __shared__ float s_red[LINATTN_NWARPS * T];
        const int row = local_cta;
        if (row < desc.M[proj]) {
            const uint8_t * w_row = reinterpret_cast<const uint8_t *>(desc.W[proj]) +
                                    (int64_t) row * desc.row_bytes[proj];
            linattn_eval_dense_row<T>(
                w_row, X, desc.Y[proj], s_red,
                kind, row, K, stride_x, desc.dst_col_stride[proj]);
        }
        return;
    }

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row = local_cta * LINATTN_NWARPS + warp;
    if (row >= desc.M[proj]) {
        return;
    }
    const uint8_t * const w_base = reinterpret_cast<const uint8_t *>(desc.W[proj]) +
                                   (int64_t) row * desc.row_bytes[proj];

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

    const int n_q8_per_tok = K / QK8_1;
    bool did_q8 = false;
    if constexpr (QTYPE != GGML_TYPE_Q8_0 && !SWIZZLE_IQ4) {
        if (kind == LINATTN_KIND_Q8_0) {
            constexpr int Q8_LANES_PER_BLK = QI8_0 / VDR_Q8_0_Q8_1_MMVQ; // 4
            constexpr int Q8_BLKS_PER_STEP = WARP_SIZE / Q8_LANES_PER_BLK; // 8
            const int q8_lblk = lane / Q8_LANES_PER_BLK;
            const int q8_kqs  = VDR_Q8_0_Q8_1_MMVQ * (lane % Q8_LANES_PER_BLK);
            for (int kbx = q8_lblk; kbx < n_q8_per_tok; kbx += Q8_BLKS_PER_STEP) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[t] += vec_dot_q8_0_q8_1(w_base, &Y_q8[t * n_q8_per_tok + kbx], kbx, q8_kqs);
                }
            }
            did_q8 = true;
        }
    }
    if (!did_q8) {
        const int n_wblks  = K / QK;
        const int lane_blk = lane / LANES_PER_BLK;
        const int kqs      = VDR * (lane % LANES_PER_BLK);
        for (int kbx = lane_blk; kbx < n_wblks; kbx += BLKS_PER_STEP) {
            const int kby = kbx * Q8_PER_BLK;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] += linattn_vec_dot<QTYPE>(w_base, &Y_q8[t * n_q8_per_tok + kby], kbx, kqs);
            }
        }
    }

    float * const Y = desc.Y[proj];
    const int64_t y_stride = desc.dst_col_stride[proj];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum<WARP_SIZE>(acc[t]);
        if (lane == 0) {
            Y[(int64_t) t * y_stride + row] = v;
        }
    }
#else
    (void) desc; (void) Y_q8; (void) X; (void) K; (void) stride_x;
#endif
}

template <ggml_type QTYPE>
static void launch_linattn_q8smem_t(
        const linattn_q8smem_desc & desc,
        int                         total_ctas,
        const block_q8_1          * Y_q8,
        const float               * X,
        int                         T,
        int                         K,
        int64_t                     stride_x,
        cudaStream_t                stream) {
    switch (T) {
        case 1: k_linattn_inproj_q8smem<QTYPE, 1><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 2: k_linattn_inproj_q8smem<QTYPE, 2><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 3: k_linattn_inproj_q8smem<QTYPE, 3><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 4: k_linattn_inproj_q8smem<QTYPE, 4><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 5: k_linattn_inproj_q8smem<QTYPE, 5><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 6: k_linattn_inproj_q8smem<QTYPE, 6><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 7: k_linattn_inproj_q8smem<QTYPE, 7><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        case 8: k_linattn_inproj_q8smem<QTYPE, 8><<<total_ctas, LINATTN_NT, 0, stream>>>(desc, Y_q8, X, K, stride_x); break;
        default: GGML_ABORT("linattn_inproj: invalid T=%d", T);
    }
}

static bool launch_linattn_q8smem_dispatch(
        ggml_type                   qtype,
        const linattn_q8smem_desc & desc,
        int                         total_ctas,
        const block_q8_1          * Y_q8,
        const float               * X,
        int                         T,
        int                         K,
        int64_t                     stride_x,
        cudaStream_t                stream) {
    switch (qtype) {
        case GGML_TYPE_Q4_0:    launch_linattn_q8smem_t<GGML_TYPE_Q4_0>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q4_1:    launch_linattn_q8smem_t<GGML_TYPE_Q4_1>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q5_0:    launch_linattn_q8smem_t<GGML_TYPE_Q5_0>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q5_1:    launch_linattn_q8smem_t<GGML_TYPE_Q5_1>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q8_0:    launch_linattn_q8smem_t<GGML_TYPE_Q8_0>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_MXFP4:   launch_linattn_q8smem_t<GGML_TYPE_MXFP4>  (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q2_K:    launch_linattn_q8smem_t<GGML_TYPE_Q2_K>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q3_K:    launch_linattn_q8smem_t<GGML_TYPE_Q3_K>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q4_K:    launch_linattn_q8smem_t<GGML_TYPE_Q4_K>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q5_K:    launch_linattn_q8smem_t<GGML_TYPE_Q5_K>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_Q6_K:    launch_linattn_q8smem_t<GGML_TYPE_Q6_K>   (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ2_XXS: launch_linattn_q8smem_t<GGML_TYPE_IQ2_XXS>(desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ2_XS:  launch_linattn_q8smem_t<GGML_TYPE_IQ2_XS> (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ2_S:   launch_linattn_q8smem_t<GGML_TYPE_IQ2_S>  (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ3_XXS: launch_linattn_q8smem_t<GGML_TYPE_IQ3_XXS>(desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ3_S:   launch_linattn_q8smem_t<GGML_TYPE_IQ3_S>  (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ1_S:   launch_linattn_q8smem_t<GGML_TYPE_IQ1_S>  (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ1_M:   launch_linattn_q8smem_t<GGML_TYPE_IQ1_M>  (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ4_NL:  launch_linattn_q8smem_t<GGML_TYPE_IQ4_NL> (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        case GGML_TYPE_IQ4_XS:  launch_linattn_q8smem_t<GGML_TYPE_IQ4_XS> (desc, total_ctas, Y_q8, X, T, K, stride_x, stream); return true;
        default:                return false;
    }
}

// =================================================================================================
// KERNEL 2: Unified AI65NL + Dense (BF16/F16/F32) 6-Way Fused Kernel (T = 1 DP4A, T = 2..8 IMMA)
//   Executes AI65NL slabs [0..total_slabs-1] and dense companion rows [total_slabs..total_ctas-1]
//   in one single grid launch (4 warps = 128 threads/CTA across the entire grid).
// =================================================================================================

static constexpr int LINATTN_AI65_UNIT_BYTES = 1696;
static constexpr int LINATTN_AI65_LUT_BYTES  = 4096;

static __device__ __align__(16) const uint16_t d_linattn_ai65_lut[2048] = AI65NL_PAIR_LUT_U16_INIT;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t linattn_l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ uint16_t linattn_ld_na_ef_u16(const uint16_t * p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint32_t linattn_ld_na_ef_u32(const uint32_t * p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ void linattn_cp_async16_ef(void * smem, const void * gmem, uint64_t pol) {
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(dst), "l"(gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(gmem), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ uint32_t linattn_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4   = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4 = (s4 * 0x00204081u) & 0x01010101u;
    return (p0123 ^ (add4 * 255u)) + add4;
}

template <int Q>
static __device__ __forceinline__ uint32_t linattn_extract_reg26(const uint32_t (&w)[13]) {
    constexpr int bit = Q * 26;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    if constexpr (bo == 0) {
        return w[wi];
    } else if constexpr (bo <= 6) {
        return w[wi] >> bo;
    } else {
        return __funnelshift_r(w[wi], w[wi + 1], bo);
    }
}

template <int Q>
static __device__ __forceinline__ void linattn_dp4a_step(
        const uint32_t (&w)[13], const uint16_t * __restrict__ s_lut, const uint32_t (&xq)[16], int & acc_i) {
    const uint32_t bits26 = linattn_extract_reg26<Q>(w);
    const uint32_t p01    = (uint32_t) s_lut[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    const uint32_t w0123  = linattn_apply_sign_4x_s8(p0123, bits26);
    acc_i = __dp4a((int) w0123, (int) xq[Q], acc_i);
}

template <size_t... Qs>
static __device__ __forceinline__ void linattn_dp4a_quads(
        const uint32_t (&w)[13], const uint16_t * __restrict__ s_lut, const uint32_t (&xq)[16], int & acc_i,
        std::index_sequence<Qs...>) {
    (linattn_dp4a_step<(int) Qs>(w, s_lut, xq, acc_i), ...);
}

static __device__ __forceinline__ void linattn_load_xq_perm64(
        const int8_t * __restrict__ Xq_u, int h, uint32_t (&xq)[16]) {
    const uint4 * const p = reinterpret_cast<const uint4 *>(Xq_u) + h;
    const uint4 v0 = __ldg(p + 0);
    const uint4 v1 = __ldg(p + 2);
    const uint4 v2 = __ldg(p + 4);
    const uint4 v3 = __ldg(p + 6);
    xq[ 0] = v0.x; xq[ 1] = v1.x; xq[ 2] = v2.x; xq[ 3] = v3.x;
    xq[ 4] = v0.y; xq[ 5] = v1.y; xq[ 6] = v2.y; xq[ 7] = v3.y;
    xq[ 8] = v0.z; xq[ 9] = v1.z; xq[10] = v2.z; xq[11] = v3.z;
    xq[12] = v0.w; xq[13] = v1.w; xq[14] = v2.w; xq[15] = v3.w;
}

struct linattn_ai65_joffs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ linattn_ai65_joffs linattn_make_joffs(int jh, int g, int t) {
    const int p0   = jh * 16 + 2 * t;
    const int p2   = p0 + 8;
    const int bit0 = p0 * 13;
    const int wi0  = bit0 >> 5;
    const int bo0  = bit0 & 31;
    const int wi1  = (wi0 < 12) ? (wi0 + 1) : 12;
    const int bit2 = p2 * 13;
    const int wi2  = bit2 >> 5;
    const int bo2  = bit2 & 31;
    const int wi3  = (wi2 < 12) ? (wi2 + 1) : 12;
    return { wi0 * 16 + g, wi1 * 16 + g, bo0, wi2 * 16 + g, wi3 * 16 + g, bo2 };
}

static __device__ __forceinline__ uint32_t linattn_decode_2pairs_smem(
        const uint32_t * __restrict__ sw, const uint16_t * __restrict__ s_lut, int i0, int i1, int bo) {
    const uint32_t bits26 = __funnelshift_r(sw[i0], sw[i1], bo);
    const uint32_t p01    = (uint32_t) s_lut[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    return linattn_apply_sign_4x_s8(p0123, bits26);
}

static __device__ __forceinline__ void linattn_decode_a_frag(
        const uint32_t * __restrict__ sw_half, const uint16_t * __restrict__ s_lut,
        const linattn_ai65_joffs & jo, uint32_t (&a)[4]) {
    a[0] = linattn_decode_2pairs_smem(sw_half, s_lut, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = linattn_decode_2pairs_smem(sw_half, s_lut, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = linattn_decode_2pairs_smem(sw_half, s_lut, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = linattn_decode_2pairs_smem(sw_half, s_lut, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

static __device__ __forceinline__ void linattn_mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
}

static __device__ __forceinline__ void linattn_mma_s8_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#endif // __CUDA_ARCH__ >= 800

// T=1 AI65NL (DP4A) + Dense (BF16/F16/F32) unified 6-way launch
template <bool S256>
static __global__ void __launch_bounds__(LINATTN_NT, 4)
k_linattn_inproj_ai65_t1(
        linattn_ai65_mixed_desc    desc,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        const float  * __restrict__ X,
        int                         K,
        int64_t                     stride_x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];

    const int gcta = (int) blockIdx.x;
    if (gcta >= desc.total_slabs) {
        const int dcta = gcta - desc.total_slabs;
        int dp = 0, prev_end = 0;
#pragma unroll
        for (int j = 0; j < LINATTN_MAX_PROJS; ++j) {
            if (j < desc.n_dense && dcta >= desc.dense_cta_end[j]) {
                dp       = j + 1;
                prev_end = desc.dense_cta_end[j];
            }
        }
        if (dp < desc.n_dense) {
            const int row = dcta - prev_end;
            if (row < desc.M_dense[dp]) {
                const uint8_t * w_row = reinterpret_cast<const uint8_t *>(desc.W_dense[dp]) +
                                        (int64_t) row * desc.dense_row_bytes[dp];
                linattn_eval_dense_row<1>(
                    w_row, X, desc.Y_dense[dp], reinterpret_cast<float *>(smem),
                    desc.dense_kind[dp], row, K, stride_x, desc.dst_stride_dense[dp]);
            }
        }
        return;
    }

    uint16_t * const s_lut = reinterpret_cast<uint16_t *>(smem);
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += LINATTN_NT) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_linattn_ai65_lut)[i];
    }
    __syncthreads();

    int proj = 0, prev_end = 0;
#pragma unroll
    for (int j = 0; j < LINATTN_MAX_PROJS; ++j) {
        if (j < desc.n_ai65 && gcta >= desc.slab_end[j]) {
            proj     = j + 1;
            prev_end = desc.slab_end[j];
        }
    }
    if (proj >= desc.n_ai65) {
        return;
    }
    const int slab = gcta - prev_end;
    const int nk   = K >> 7;
    const uint8_t * const W_slab = desc.W_ai65[proj] + (int64_t) slab * nk * LINATTN_AI65_UNIT_BYTES;
    float         * const Y      = desc.Y_ai65[proj];

    const uint64_t pol = linattn_l2_evict_first();
    float total = 0.0f;
    for (int u = warp; u < nk; u += LINATTN_NWARPS) {
        uint32_t xq[16];
        linattn_load_xq_perm64(Xq + (int64_t) u * 128, h, xq);
        const float dx = __ldg(Xs + (S256 ? (u >> 1) : u));

        const uint8_t * const up = W_slab + (int64_t) u * LINATTN_AI65_UNIT_BYTES;
        const int u_odd = u & 1;
        const size_t d_off = u_odd ? 0u : 1664u;
        const size_t w_off = u_odd ? 32u : 0u;

        const uint16_t d_bits = linattn_ld_na_ef_u16(reinterpret_cast<const uint16_t *>(up + d_off) + m, pol);
        const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(up + w_off) + h * (13 * 16) + m;

        uint32_t w[13];
#pragma unroll
        for (int i = 0; i < 13; ++i) {
            w[i] = linattn_ld_na_ef_u32(words_hm + i * 16, pol);
        }
        int acc_i = 0;
        linattn_dp4a_quads(w, s_lut, xq, acc_i, std::make_index_sequence<16>{});
        total += __int2float_rn(acc_i) * (__half2float(__ushort_as_half(d_bits)) * dx);
    }

    total += __shfl_xor_sync(0xFFFFFFFFu, total, 16);
    __syncthreads();

    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
        s_red[warp * 16 + m] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = s_red[lane];
#pragma unroll
        for (int w = 1; w < LINATTN_NWARPS; ++w) {
            sum += s_red[w * 16 + lane];
        }
        Y[slab * 16 + lane] = sum;
    }
#else
    (void) desc; (void) Xq; (void) Xs; (void) X; (void) K; (void) stride_x;
#endif
}

// T=2..8 AI65NL (IMMA.16832.S8) + Dense (BF16/F16/F32) unified 6-way launch
template <int T, bool S256>
static __global__ void __launch_bounds__(LINATTN_NT, 3)
k_linattn_inproj_ai65_imma(
        linattn_ai65_mixed_desc     desc,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        const float  * __restrict__ X,
        int                         K,
        int64_t                     stride_x,
        bool                        ef256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];

    const int gcta = (int) blockIdx.x;
    if (gcta >= desc.total_slabs) {
        const int dcta = gcta - desc.total_slabs;
        int dp = 0, prev_end = 0;
#pragma unroll
        for (int j = 0; j < LINATTN_MAX_PROJS; ++j) {
            if (j < desc.n_dense && dcta >= desc.dense_cta_end[j]) {
                dp       = j + 1;
                prev_end = desc.dense_cta_end[j];
            }
        }
        if (dp < desc.n_dense) {
            const int row = dcta - prev_end;
            if (row < desc.M_dense[dp]) {
                const uint8_t * w_row = reinterpret_cast<const uint8_t *>(desc.W_dense[dp]) +
                                        (int64_t) row * desc.dense_row_bytes[dp];
                linattn_eval_dense_row<T>(
                    w_row, X, desc.Y_dense[dp], reinterpret_cast<float *>(smem),
                    desc.dense_kind[dp], row, K, stride_x, desc.dst_stride_dense[dp]);
            }
        }
        return;
    }

    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring_base = smem + LINATTN_AI65_LUT_BYTES;

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < 256; i += LINATTN_NT) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_linattn_ai65_lut)[i];
    }
    __syncthreads();

    int proj = 0, prev_end = 0;
#pragma unroll
    for (int j = 0; j < LINATTN_MAX_PROJS; ++j) {
        if (j < desc.n_ai65 && gcta >= desc.slab_end[j]) {
            proj     = j + 1;
            prev_end = desc.slab_end[j];
        }
    }
    if (proj >= desc.n_ai65) {
        return;
    }
    const int slab        = gcta - prev_end;
    const int64_t y_str   = desc.dst_stride_ai65[proj];
    const uint8_t * const W = desc.W_ai65[proj];
    float         * const Y = desc.Y_ai65[proj];

    const int nk   = K >> 7;
    const int nk_s = S256 ? (K >> 8) : nk;
    const uint8_t * const W_slab = W + (int64_t) slab * nk * LINATTN_AI65_UNIT_BYTES;

    const bool has_n  = (g < T);
    const int8_t * xr = Xq + (has_n ? (int64_t) g : 0) * K + t * 32;
    const int c0      = 2 * t;
    const int c1      = c0 + 1;
    const float * xs0 = (c0 < T) ? (Xs + (int64_t) c0 * nk_s) : nullptr;
    const float * xs1 = (c1 < T) ? (Xs + (int64_t) c1 * nk_s) : nullptr;

    const linattn_ai65_joffs jo0 = linattn_make_joffs(0, g, t);
    const linattn_ai65_joffs jo1 = linattn_make_joffs(1, g, t);

    uint8_t * const warp_ring = ring_base + warp * (2 * LINATTN_AI65_UNIT_BYTES);
    auto load_unit = [&](int u, int stage) {
        const uint64_t pol = linattn_l2_evict_first();
        uint8_t       * dst = warp_ring + stage * LINATTN_AI65_UNIT_BYTES;
        const uint8_t * src = W_slab + (int64_t) u * LINATTN_AI65_UNIT_BYTES;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            if (idx < 106) {
                if (i < 3 && ef256) {
                    amp_cp_async_cg16_ef256(dst + idx * 16, src + idx * 16, pol);
                } else {
                    linattn_cp_async16_ef(dst + idx * 16, src + idx * 16, pol);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    const int u0 = warp;
    if (u0 < nk) {
        load_unit(u0, 0);
    }

    auto ldx_u = [&](int u, uint4 & v0, uint4 & v1) {
        if (has_n && u < nk) {
            const uint4 * src = reinterpret_cast<const uint4 *>(xr + (int64_t) u * 128);
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0u, 0u, 0u, 0u);
            v1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    uint4 nx0, nx1;
    ldx_u(u0, nx0, nx1);

    int stage = 0;
    for (int u = u0; u < nk; u += LINATTN_NWARPS) {
        const int u_next = u + LINATTN_NWARPS;
        if (u_next < nk) {
            load_unit(u_next, stage ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp();

        const uint8_t  * unit_s = warp_ring + stage * LINATTN_AI65_UNIT_BYTES;
        const int        u_odd  = u & 1;
        const half     * sd     = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
        const uint32_t * sw_h0  = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
        const uint32_t * sw_h1  = sw_h0 + 13 * 16;

        const float d0 = __half2float(sd[g]);
        const float d1 = __half2float(sd[g + 8]);

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        ldx_u(u_next, nx0, nx1);

        int p[4];
        uint32_t a[4];
        linattn_decode_a_frag(sw_h0, s_lut, jo0, a);
        linattn_mma_s8_magic(p, a, x0.x, x0.y, MAGIC_I2F);
        linattn_decode_a_frag(sw_h0, s_lut, jo1, a);
        linattn_mma_s8_acc(p, a, x0.z, x0.w);
        linattn_decode_a_frag(sw_h1, s_lut, jo0, a);
        linattn_mma_s8_acc(p, a, x1.x, x1.y);
        linattn_decode_a_frag(sw_h1, s_lut, jo1, a);
        linattn_mma_s8_acc(p, a, x1.z, x1.w);

        const int us = S256 ? (u >> 1) : u;
        const float dx0 = xs0 ? __ldg(xs0 + us) : 0.0f;
        const float dx1 = xs1 ? __ldg(xs1 + us) : 0.0f;
        acc[0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, d0 * dx0, acc[0]);
        acc[1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, d0 * dx1, acc[1]);
        acc[2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, d1 * dx0, acc[2]);
        acc[3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, d1 * dx1, acc[3]);

        stage ^= 1;
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float * const red = reinterpret_cast<float *>(ring_base);
    if (warp > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < LINATTN_NWARPS - 1; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[k] += red[(w * 4 + k) * 32 + lane];
            }
        }
        const int r0 = slab * 16 + g;
        const int r1 = r0 + 8;
        if (c0 < T) {
            Y[(int64_t) c0 * y_str + r0] = acc[0];
            Y[(int64_t) c0 * y_str + r1] = acc[2];
        }
        if (c1 < T) {
            Y[(int64_t) c1 * y_str + r0] = acc[1];
            Y[(int64_t) c1 * y_str + r1] = acc[3];
        }
    }
#else
    (void) desc; (void) Xq; (void) Xs; (void) X; (void) K; (void) stride_x; (void) ef256;
#endif
}

static void linattn_set_carveout_once(std::atomic<uint32_t> & done_mask, int dev, const void * fn, int carveout) {
    if (dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t bit = 1u << dev;
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    (void) cudaGetLastError();
    done_mask.fetch_or(bit, std::memory_order_relaxed);
}

template <bool S256>
static void launch_linattn_ai65_imma_t(
        const linattn_ai65_mixed_desc & desc,
        int                             total_ctas,
        const int8_t                  * Xq,
        const float                   * Xs,
        const float                   * X,
        int                             T,
        int                             K,
        int64_t                         stride_x,
        int                             device,
        cudaStream_t                    stream) {
    constexpr int smem_bytes = LINATTN_AI65_LUT_BYTES + LINATTN_NWARPS * 2 * LINATTN_AI65_UNIT_BYTES;
    const bool ef256 = (ggml_cuda_amp_evict_first_mode() == 1);
    auto go = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        static std::atomic<uint32_t> done{0};
        linattn_set_carveout_once(done, device,
            reinterpret_cast<const void *>(k_linattn_inproj_ai65_imma<TT, S256>), 50);
        k_linattn_inproj_ai65_imma<TT, S256><<<total_ctas, LINATTN_NT, smem_bytes, stream>>>(
            desc, Xq, Xs, X, K, stride_x, ef256);
    };
    switch (T) {
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        case 8: go(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("linattn_ai65_imma: invalid T=%d", T);
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

static void linattn_log_once(const char * path, ggml_type qtype, int n_proj, int n_dense, int T, int K) {
    static struct { std::atomic<int> v{-1}; } logged[GGML_TYPE_COUNT][3]; // once per weight type for 1, 2 and more rows
    if (ggml_log_once(logged[qtype][std::min(T, 3) - 1].v)) {
        GGML_LOG_WARN("[LINATTN-FUSE6] ENGAGED (%s): %d-way fused input projection (%s + %d dense, T=%d, K=%d; GGML_CUDA_LINATTN_FUSE6=0 disables)\n",
                      path, n_proj, ggml_type_name(qtype), n_dense, T, K);
    }
}

} // namespace

// 0: off, 1: on, without the products the one-launch kernels of amp-mv.cuh and amp-mt.cuh take, 2: on for every type
static int linattn_fuse6_mode() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 0;
#else
    static const int mode = [] {
        const char * e = std::getenv("GGML_CUDA_LINATTN_FUSE6");
        if (e != nullptr && e[0] != '\0') {
            if (std::strcmp(e, "on") == 0 || std::strcmp(e, "true") == 0 || std::strcmp(e, "yes") == 0) {
                return 1;
            }
            const int v = std::atoi(e);
            return v == 2 ? 2 : v != 0 ? 1 : 0;
        }
        return ggml_defaults_legacy() ? 0 : 1;
    }();
    return mode;
#endif
}

bool ggml_cuda_linattn_fuse6_enabled() {
    return linattn_fuse6_mode() != 0;
}

// Products of two to this many rows stay in the fused launch, unless their weights are Q8_0: a step of a few users was 0.5 %
// faster that way on 7B Q4_K_M and Nemotron 3.5 E4B, four users. 0 (default until measured by itself): none
static int64_t linattn_few_rows() {
    static const int64_t rows = [] {
        const char * e = std::getenv("GGML_CUDA_LINATTN_FEW");
        return e != nullptr ? (int64_t) std::atoi(e) : (int64_t) 0;
    }();
    return rows;
}

// Whether the product of weight w with x belongs to a launch that does more than the products. Q, K and V of one token
// bring their norms, the rotation and the cache writes along there, and Q4_K, Q5_K and Q6_K have tensor-core kernels
// from two rows. A launch of the products alone, tried before those, cost Qwen3-30B-A3B Q4_K_M 9 % of its reply speed.
static bool linattn_leaves_to_amp(const int device, const ggml_tensor * w, const ggml_tensor * x) {
    if (linattn_fuse6_mode() == 2 || !linattn_type_is_std_quant(w->type) || !ggml_cuda_amp_mv_on(device)) {
        return false;
    }
    if (x->ne[1] > 1) {
        if (x->ne[1] <= linattn_few_rows() && w->type != GGML_TYPE_Q8_0) {
            return false;
        }
        return (ggml_cuda_amp_mt_group_on() && ggml_cuda_amp_mt_can(device, w, x)) ||
            (ggml_cuda_amp_mq8_group_on() && ggml_cuda_amp_mq8_can(device, w, x, false)) || // Q8_0, 3 rows and more
            ggml_cuda_amp_mq8n_can(device, w, x, true); // off by default
    }
    return ggml_cuda_amp_mv_fmt(w->type, w->ne[0]) != GGML_CUDA_AMP_FMT_NONE &&
        w->ne[0] % ggml_cuda_amp_mv_unit(w->type) == 0 &&
        !(w->type == GGML_TYPE_Q8_0 && ggml_cuda_q8a16_enabled()); // amp-mv does not take these without a bias
}

// The launch with Q, K and V of one token needs two of its products side by side. A product that finds no second one stays here:
// Nemotron 3.5 E4B has Q in Q5_K beside K and V in Q8_0, three launches' work in one here and in two without it.
// GGML_CUDA_LINATTN_LONE=1 (off until measured): this rule; 0: every product the other launches can take is left to them
static bool linattn_lone_on() {
    static const bool on = [] { const char * e = std::getenv("GGML_CUDA_LINATTN_LONE"); return e && *e && std::atoi(e) != 0; }();
    return on;
}

static bool linattn_leaves_to_amp_at(const int device, const ggml_cgraph * g, const int i, const ggml_tensor * x) {
    const ggml_tensor * w = g->nodes[i]->src[0];
    if (!linattn_leaves_to_amp(device, w, x)) {
        return false;
    }
    if (x->ne[1] > 1 || !linattn_lone_on()) {
        return true;
    }
    int n = 0, n_q8 = 0;
    for (int j = std::max(0, i - LINATTN_AMP_REACH); j < std::min(g->n_nodes, i + LINATTN_AMP_REACH + 1); ++j) {
        const ggml_tensor * b = g->nodes[j];
        if (b == nullptr || b->op != GGML_OP_MUL_MAT || b->src[1] != x || b->src[0]->ne[0] != w->ne[0]) {
            continue;
        }
        n    += linattn_leaves_to_amp(device, b->src[0], x);
        n_q8 += b->src[0]->type == GGML_TYPE_Q8_0;
    }
    return n > 1 || n_q8 == 0;
}

int ggml_cuda_linattn_inproj_optimize(
        ggml_cgraph * g,
        ggml_cuda_linattn_barrier_fn_t is_barrier,
        void * barrier_ud) {
    if (!ggml_cuda_linattn_fuse6_enabled() || g == nullptr || g->n_nodes < 2) {
        return 0;
    }
    const int n      = g->n_nodes;
    const int device = ggml_cuda_get_device(); // for the generation of the card; the launch asks for its own
    // Protect ALL {gate, up, GLU} inputs (both gate and up, regardless of order) AND all GDN/shexp gate
    // projections (ssm_beta -> SIGMOID, ssm_alpha -> ADD -> SOFT_PLUS, ffn_gate_shexp -> SIGMOID) so we
    // never pull them away from fused GLU, GDN-gate, or GDN-side chains on non-Nano models.
    std::vector<char> protected_node(n, 0);
    {
        std::unordered_map<const ggml_tensor *, int> node_idx;
        node_idx.reserve((size_t) n);
        for (int k = 0; k < n; ++k) {
            node_idx[g->nodes[k]] = k;
        }
        auto trace_mm_source = [&](const ggml_tensor * t) -> int {
            for (int hop = 0; hop < 3 && t != nullptr; ++hop) {
                if (t->op == GGML_OP_MUL_MAT) {
                    auto it = node_idx.find(t);
                    return (it != node_idx.end()) ? it->second : -1;
                }
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                    t = t->src[0];
                    continue;
                }
                break;
            }
            return -1;
        };
        for (int k = 0; k < n; ++k) {
            const ggml_tensor * t = g->nodes[k];
            if (t == nullptr) {
                continue;
            }
            if (t->op == GGML_OP_MUL_MAT) {
                if (std::strncmp(t->name, "ssm_beta", 8) == 0 ||
                        std::strncmp(t->name, "ssm_alpha", 9) == 0 ||
                        std::strncmp(t->name, "ffn_gate_shexp", 14) == 0) {
                    protected_node[k] = 1;
                }
                continue;
            }
            if (t->op == GGML_OP_GLU) {
                for (int s = 0; s < 2; ++s) {
                    const int mi = trace_mm_source(t->src[s]);
                    if (mi >= 0) {
                        protected_node[mi] = 1;
                    }
                }
            } else if (t->op == GGML_OP_UNARY) {
                const enum ggml_unary_op uop = ggml_get_unary_op(t);
                if (uop == GGML_UNARY_OP_SIGMOID) {
                    const int mi = trace_mm_source(t->src[0]);
                    if (mi >= 0) {
                        protected_node[mi] = 1;
                    }
                } else if (uop == GGML_UNARY_OP_SOFTPLUS) {
                    const ggml_tensor * s0 = t->src[0];
                    int mi = trace_mm_source(s0);
                    if (mi >= 0) {
                        protected_node[mi] = 1;
                    } else if (s0 != nullptr && s0->op == GGML_OP_ADD) {
                        for (int s = 0; s < 2; ++s) {
                            const int ami = trace_mm_source(s0->src[s]);
                            if (ami >= 0) {
                                protected_node[ami] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    std::vector<char> taken(n, 0);
    std::vector<ggml_tensor *> order;
    order.reserve(n);
    int moved = 0;

    for (int i = 0; i < n; ++i) {
        if (taken[i]) {
            continue;
        }
        ggml_tensor * a = g->nodes[i];
        order.push_back(a);
        if (protected_node[i] || !linattn_node_eligible_structural(a) ||
                (is_barrier != nullptr && is_barrier(a, barrier_ud))) {
            continue;
        }
        // Only anchor groups on a quantized projection (never group pure F32/BF16 pairs like router+latent_down).
        const ggml_type qtype = a->src[0]->type;
        if (qtype != GGML_TYPE_AI65NL &&
                (!linattn_type_is_std_quant(qtype) || linattn_leaves_to_amp_at(device, g, i, a->src[1]))) {
            continue;
        }
        // Preserve {gate, up, GLU} adjacency so fused dense GLU kernels are never broken.
        if (linattn_is_glu_pair_start(g, i, &taken)) {
            continue;
        }

        const ggml_tensor * act  = a->src[1];
        const ggml_tensor * base = linattn_view_root(act);
        const int64_t K          = a->src[0]->ne[0];

        // Scan forward for up to LINATTN_MAX_PROJS - 1 partners sharing exact same src[1] and K,
        // with weight type compatible with the group's primary quant type (same quant, Q8_0 companion
        // for non-AI65NL/non-IQ4_XS standard quants, or dense BF16/F16/F32). Stop on barriers,
        // GLU consumer of `a`, or any in-place write to `act`'s backing buffer.
        ggml_type group_qtype = qtype;
        std::vector<int> partners;
        partners.reserve(LINATTN_MAX_PROJS - 1);
        for (int j = i + 1; j < n && (int) partners.size() < LINATTN_MAX_PROJS - 1; ++j) {
            if (taken[j]) {
                continue;
            }
            const ggml_tensor * k = g->nodes[j];
            if (is_barrier != nullptr && is_barrier(k, barrier_ud)) {
                break;
            }
            if (!linattn_is_pure_view(k) && linattn_view_root(k) == base) {
                break;
            }
            if (k->op == GGML_OP_GLU && (k->src[0] == a || k->src[1] == a)) {
                break;
            }
            if (!protected_node[j] && linattn_node_eligible_structural(k) && k->src[1] == act && k->src[0]->ne[0] == K &&
                    !linattn_leaves_to_amp_at(device, g, j, act)) {
                const ggml_type kt = k->src[0]->type;
                bool ok_type = (kt == group_qtype || linattn_type_is_dense(kt));
                if (!ok_type && group_qtype != GGML_TYPE_AI65NL && kt != GGML_TYPE_AI65NL) {
                    if (group_qtype == GGML_TYPE_Q8_0 && linattn_type_is_std_quant(kt) && kt != GGML_TYPE_IQ4_XS) {
                        group_qtype = kt;
                        ok_type = true;
                    } else if (kt == GGML_TYPE_Q8_0 && linattn_type_is_std_quant(group_qtype) && group_qtype != GGML_TYPE_IQ4_XS) {
                        ok_type = true;
                    }
                }
                if (ok_type) {
                    // Do not pull a GLU member out of an adjacent {gate, up, GLU} triple.
                    if (linattn_is_glu_pair_start(g, j, &taken)) {
                        continue;
                    }
                    partners.push_back(j);
                }
            }
        }

        // For AI65NL, only pull dense companions (Beta/Decay) when we actually have a dense companion;
        // pure AI65NL groups stay on ai_mmv_group_optimize untouched (identical behavior).
        bool has_dense = false;
        for (int j : partners) {
            if (linattn_type_is_dense(g->nodes[j]->src[0]->type)) {
                has_dense = true;
                break;
            }
        }
        if (qtype == GGML_TYPE_AI65NL && !has_dense) {
            continue;
        }
        if (partners.empty()) {
            continue;
        }

        int cnt = 1;
        for (int j : partners) {
            taken[j] = 1;
            order.push_back(g->nodes[j]);
            moved += (j != i + cnt);
            ++cnt;
        }
    }

    GGML_ASSERT((int) order.size() == n);
    if (moved > 0) {
        std::copy(order.begin(), order.end(), g->nodes);
    }
    return moved;
}

bool ggml_cuda_linattn_inproj_launch(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n_proj) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx; (void) dsts; (void) n_proj;
    return false;
#else
    if (!ggml_cuda_linattn_fuse6_enabled() || dsts == nullptr || n_proj < 2 || n_proj > LINATTN_MAX_PROJS ||
            dsts[0] == nullptr || dsts[0]->src[1] == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * x = dsts[0]->src[1];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->data == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x->data) & 15u) != 0u) {
        return false;
    }
    const int64_t T64 = x->ne[1];
    if (T64 < 1 || T64 > LINATTN_MAX_T || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const int T = (int) T64;
    const int64_t K64 = x->ne[0];
    if (K64 <= 0 || K64 > INT32_MAX || (K64 % QK8_1) != 0) {
        return false;
    }
    const int K = (int) K64;
    const int64_t stride_x = (int64_t) (x->nb[1] / sizeof(float));
    if ((x->nb[1] % 16u) != 0u) {
        return false;
    }

    const ggml_backend_buffer_type_t cuda_buft = ggml_backend_cuda_buffer_type(ctx.device);
    auto is_local = [&](const ggml_tensor * t) -> bool {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const ggml_tensor * root = linattn_view_root(t);
        return root != nullptr && root->buffer != nullptr &&
               ggml_backend_buffer_get_type(root->buffer) == cuda_buft;
    };
    if (!is_local(x)) {
        return false;
    }

    // Identify primary quantized type and validate every projection.
    ggml_type qtype = GGML_TYPE_COUNT;
    int n_quant = 0;
    int n_dense = 0;
    for (int j = 0; j < n_proj; ++j) {
        const ggml_tensor * d = dsts[j];
        if (!linattn_node_eligible_structural(d) || d->src[1] != x || !ggml_is_contiguous(d)) {
            return false;
        }
        const ggml_tensor * w = d->src[0];
        if (!ggml_is_contiguous(w) || w->ne[0] != K64 || d->ne[0] != w->ne[1] || d->ne[1] != T64) {
            return false;
        }
        if (!is_local(w) || !is_local(d) || (d->nb[1] % sizeof(float)) != 0u) {
            return false;
        }
        const ggml_type wt = w->type;
        if (linattn_type_is_dense(wt)) {
            if ((reinterpret_cast<uintptr_t>(w->data) & 15u) != 0u || (w->nb[1] % 16u) != 0u) {
                return false;
            }
            ++n_dense;
        } else if (wt == GGML_TYPE_AI65NL || linattn_type_is_std_quant(wt)) {
            if (qtype == GGML_TYPE_COUNT) {
                qtype = wt;
            } else if (qtype != wt) {
                if (qtype == GGML_TYPE_Q8_0 && linattn_type_is_std_quant(wt) && wt != GGML_TYPE_IQ4_XS) {
                    qtype = wt;
                } else if (wt == GGML_TYPE_Q8_0 && linattn_type_is_std_quant(qtype) && qtype != GGML_TYPE_IQ4_XS) {
                    // Q8_0 companion shares the same unswizzled SMEM block_q8_1 tile.
                } else {
                    return false;
                }
            }
            ++n_quant;
        } else {
            return false;
        }
    }
    if (n_quant == 0 || qtype == GGML_TYPE_COUNT) {
        return false;
    }
    // Strict pairwise byte-range non-overlap: no output may alias x or another output in the fused launch.
    auto ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t a1 = a0 + ggml_nbytes(a);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
        const uintptr_t b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    for (int j = 0; j < n_proj; ++j) {
        if (ranges_overlap(dsts[j], x)) {
            return false;
        }
        for (int k = j + 1; k < n_proj; ++k) {
            if (ranges_overlap(dsts[j], dsts[k])) {
                return false;
            }
        }
    }

    // Path 2: AI65NL + dense (BF16/F16/F32) mixed group (e.g. Mistral 5 Nano Q/K/V/Gate + Beta/Decay).
    if (qtype == GGML_TYPE_AI65NL) {
        if (n_dense == 0 || (K & 127) != 0) {
            return false; // pure AI65NL stays on ai65-verify-fast
        }
        // Respect AI65NL kill switches.
        const char * e_ai65 = std::getenv("GGML_CUDA_AI65NL");
        if (e_ai65 != nullptr && std::atoi(e_ai65) == 0) {
            return false;
        }
        linattn_ai65_mixed_desc desc{};
        int total_slabs = 0;
        int dense_ctas  = 0;
        for (int j = 0; j < n_proj; ++j) {
            const ggml_tensor * w = dsts[j]->src[0];
            const ggml_tensor * d = dsts[j];
            if (w->type == GGML_TYPE_AI65NL) {
                if ((w->ne[1] & 15) != 0) {
                    return false;
                }
                const int idx = desc.n_ai65++;
                total_slabs += (int) (w->ne[1] >> 4);
                desc.W_ai65[idx]          = reinterpret_cast<const uint8_t *>(w->data);
                desc.Y_ai65[idx]          = reinterpret_cast<float *>(d->data);
                desc.slab_end[idx]        = total_slabs;
                desc.M_ai65[idx]          = (int) w->ne[1];
                desc.dst_stride_ai65[idx] = (int64_t) (d->nb[1] / sizeof(float));
            } else {
                const int idx = desc.n_dense++;
                dense_ctas += (int) w->ne[1];
                desc.W_dense[idx]          = w->data;
                desc.Y_dense[idx]          = reinterpret_cast<float *>(d->data);
                desc.dense_cta_end[idx]    = dense_ctas;
                desc.M_dense[idx]          = (int) w->ne[1];
                desc.dense_kind[idx]       = linattn_dense_kind(w->type);
                desc.dense_row_bytes[idx]  = (int64_t) w->nb[1];
                desc.dst_stride_dense[idx] = (int64_t) (d->nb[1] / sizeof(float));
            }
        }
        desc.total_slabs = total_slabs;
        const int total_ctas = total_slabs + dense_ctas;
        if (total_slabs <= 0 || dense_ctas <= 0) {
            return false;
        }

        ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
        ggml_cuda_pool_alloc<float>  sa(ctx.pool());
        int8_t * q_ptr = nullptr;
        float  * s_ptr = nullptr;
        bool is_s256   = false;
        ggml_cuda_ai65nl_verify_prep_s128(ctx, x, reinterpret_cast<const float *>(x->data), T, K,
                                          qa, sa, q_ptr, s_ptr, is_s256);

        cudaStream_t stream = ctx.stream();
        if (T == 1) {
            if (is_s256) {
                static std::atomic<uint32_t> done{0};
                linattn_set_carveout_once(done, ctx.device,
                    reinterpret_cast<const void *>(k_linattn_inproj_ai65_t1<true>), 50);
                k_linattn_inproj_ai65_t1<true><<<total_ctas, LINATTN_NT, LINATTN_AI65_LUT_BYTES, stream>>>(
                    desc, q_ptr, s_ptr, reinterpret_cast<const float *>(x->data), K, stride_x);
            } else {
                static std::atomic<uint32_t> done{0};
                linattn_set_carveout_once(done, ctx.device,
                    reinterpret_cast<const void *>(k_linattn_inproj_ai65_t1<false>), 50);
                k_linattn_inproj_ai65_t1<false><<<total_ctas, LINATTN_NT, LINATTN_AI65_LUT_BYTES, stream>>>(
                    desc, q_ptr, s_ptr, reinterpret_cast<const float *>(x->data), K, stride_x);
            }
        } else {
            if (is_s256) {
                launch_linattn_ai65_imma_t<true>(desc, total_ctas, q_ptr, s_ptr,
                    reinterpret_cast<const float *>(x->data), T, K, stride_x, ctx.device, stream);
            } else {
                launch_linattn_ai65_imma_t<false>(desc, total_ctas, q_ptr, s_ptr,
                    reinterpret_cast<const float *>(x->data), T, K, stride_x, ctx.device, stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        g_linattn_fuse6_dispatches.fetch_add(1, std::memory_order_relaxed);
        linattn_log_once("ai65nl+dense", qtype, n_proj, n_dense, T, K);
        return true;
    }

    // Path 1: Standard GGUF quant + optional Q8_0 / dense (BF16/F16/F32) via 1x L2 Q8_1 quantization
    // + 1 fused multi-matrix launch. Defer widths >= 3 on Tensor-Core MMQ_FEW types and >= 4 on Q8_0
    // (where Q8A16 / MMQ_FEW Tensor Core paths win) so we never regress wider verify batches.
    if (qtype == GGML_TYPE_Q8_0) {
        if (T > 3) {
            return false;
        }
    } else if (qtype == GGML_TYPE_Q3_K || qtype == GGML_TYPE_Q4_K || qtype == GGML_TYPE_Q5_K ||
               qtype == GGML_TYPE_Q6_K || qtype == GGML_TYPE_IQ3_S || qtype == GGML_TYPE_IQ4_NL ||
               qtype == GGML_TYPE_IQ4_XS) {
        if (T > 2) {
            return false;
        }
    }

    const int64_t qk = ggml_blck_size(qtype);
    if (qk <= 0 || (K64 % qk) != 0) {
        return false;
    }

    linattn_q8smem_desc desc{};
    desc.n_proj = n_proj;
    int total_ctas = 0;
    for (int j = 0; j < n_proj; ++j) {
        const ggml_tensor * w = dsts[j]->src[0];
        const ggml_tensor * d = dsts[j];
        const bool is_d = linattn_type_is_dense(w->type);
        const int M_j = (int) w->ne[1];
        const int ctas_j = is_d ? M_j : ((M_j + LINATTN_NWARPS - 1) / LINATTN_NWARPS);
        total_ctas += ctas_j;
        desc.W[j]              = w->data;
        desc.Y[j]              = reinterpret_cast<float *>(d->data);
        desc.M[j]              = M_j;
        desc.cta_end[j]        = total_ctas;
        desc.kind[j]           = is_d ? linattn_dense_kind(w->type)
                                      : ((w->type == GGML_TYPE_Q8_0 && qtype != GGML_TYPE_Q8_0) ? LINATTN_KIND_Q8_0 : LINATTN_KIND_QUANT);
        desc.row_bytes[j]      = (int64_t) w->nb[1];
        desc.dst_col_stride[j] = (int64_t) (d->nb[1] / sizeof(float));
    }
    if (total_ctas <= 0) {
        return false;
    }

    const int64_t n_q8_blocks = (int64_t) T * (K64 / QK8_1);
    ggml_cuda_pool_alloc<block_q8_1> y_q8(ctx.pool(), (size_t) n_q8_blocks);
    quantize_row_q8_1_cuda(
        reinterpret_cast<const float *>(x->data), nullptr, y_q8.get(),
        qtype, K64, stride_x, 0, 0, K64, T, 1, 1, ctx.stream());

    if (!launch_linattn_q8smem_dispatch(qtype, desc, total_ctas, y_q8.get(),
            reinterpret_cast<const float *>(x->data), T, K, stride_x, ctx.stream())) {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    g_linattn_fuse6_dispatches.fetch_add(1, std::memory_order_relaxed);
    linattn_log_once("q8l2", qtype, n_proj, n_dense, T, K);
    return true;
#endif
}

int ggml_cuda_try_linattn_inproj_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int node_idx) {
    if (!ggml_cuda_linattn_fuse6_enabled() || cgraph == nullptr ||
            !ctx.stream_context().concurrent_events.empty() ||
            node_idx < 0 || node_idx + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * a = cgraph->nodes[node_idx];
    if (!linattn_node_eligible_structural(a)) {
        return 0;
    }
    const ggml_type qtype = a->src[0]->type;
    const ggml_tensor * x = a->src[1];
    if (qtype != GGML_TYPE_AI65NL &&
            (!linattn_type_is_std_quant(qtype) || linattn_leaves_to_amp_at(ctx.device, cgraph, node_idx, x))) {
        return 0;
    }
    if (x->ne[1] < 1 || x->ne[1] > LINATTN_MAX_T) {
        return 0;
    }
    // Never steal a {gate, up, GLU} pair from fused GLU kernels.
    if (linattn_is_glu_pair_start(cgraph, node_idx, nullptr)) {
        return 0;
    }

    ggml_type group_qtype = qtype;
    ggml_tensor * dsts[LINATTN_MAX_PROJS] = { a };
    int n = 1;
    int n_dense = 0;
    while (node_idx + n < cgraph->n_nodes && n < LINATTN_MAX_PROJS) {
        if (linattn_is_glu_pair_start(cgraph, node_idx + n, nullptr)) {
            break;
        }
        ggml_tensor * b = cgraph->nodes[node_idx + n];
        if ((b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !linattn_node_eligible_structural(b) ||
                b->src[1] != x ||
                b->src[0]->ne[0] != a->src[0]->ne[0] ||
                linattn_leaves_to_amp_at(ctx.device, cgraph, node_idx + n, x)) {
            break;
        }
        const ggml_type bt = b->src[0]->type;
        bool ok_type = (bt == group_qtype || linattn_type_is_dense(bt));
        if (!ok_type && group_qtype != GGML_TYPE_AI65NL && bt != GGML_TYPE_AI65NL) {
            if (group_qtype == GGML_TYPE_Q8_0 && linattn_type_is_std_quant(bt) && bt != GGML_TYPE_IQ4_XS) {
                group_qtype = bt;
                ok_type = true;
            } else if (bt == GGML_TYPE_Q8_0 && linattn_type_is_std_quant(group_qtype) && group_qtype != GGML_TYPE_IQ4_XS) {
                ok_type = true;
            }
        }
        if (!ok_type) {
            break;
        }
        if (linattn_type_is_dense(bt)) {
            ++n_dense;
        }
        dsts[n++] = b;
    }
    if (n < 2) {
        return 0;
    }
    // For n == 2, make sure the pair is not immediately consumed by GGML_OP_GLU.
    if (n == 2 && node_idx + 2 < cgraph->n_nodes && cgraph->nodes[node_idx + 2]->op == GGML_OP_GLU) {
        const ggml_tensor * glu = cgraph->nodes[node_idx + 2];
        if ((glu->src[0] == dsts[0] && glu->src[1] == dsts[1]) ||
            (glu->src[0] == dsts[1] && glu->src[1] == dsts[0])) {
            return 0;
        }
    }
    // Pure AI65NL without dense companions defers cleanly to ai65-verify-fast group path.
    if (qtype == GGML_TYPE_AI65NL && n_dense == 0) {
        return 0;
    }
    return ggml_cuda_linattn_inproj_launch(ctx, dsts, n) ? (n - 1) : 0;
}

int64_t ggml_cuda_linattn_fuse6_dispatch_count() {
    return g_linattn_fuse6_dispatches.load(std::memory_order_relaxed);
}

void ggml_cuda_linattn_fuse6_reset_count() {
    g_linattn_fuse6_dispatches.store(0, std::memory_order_relaxed);
}
