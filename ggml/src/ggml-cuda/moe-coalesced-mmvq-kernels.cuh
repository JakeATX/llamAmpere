#pragma once

// Grouped routed-expert matvec over the expert groups built by k_moe_compact_groups (moe-smem-compact.cuh).
// One warp per (weight row, group): the warp walks the expert row once per chunk of up to MOE_COAL_CHUNK routes and
// applies every weight block it reads to all routes of the chunk (MXFP4 and Q8_0 load and decode the block once per
// chunk). Per route the lane split, the dot products, their order and the warp reduction are the ones
// mul_mat_vec_q_moe uses, so each output is bit-identical to the per-route kernel.

#include "common.cuh"
#include "vecdotq.cuh"
#include "moe-smem-compact.cuh"
#include "mxfp4-ampere.cuh"

#include <cstddef>

#define MOE_COAL_WARPS 4
#define MOE_COAL_CHUNK 4

typedef float (*moe_coal_vec_dot_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

struct moe_coal_args {
    const char            * vx;                 // expert weights
    const block_q8_1      * vy;                 // activations, quantize_row_q8_1_cuda layout
    const int             * hdr;                // hdr[0] = number of groups
    const moe_route_group * groups;
    float                 * dst;
    int64_t                 expert_bytes;       // src0->nb[2]
    int                     ncols_x;
    int                     nrows_x;
    int                     stride_row_x;       // in weight blocks
    int                     stride_col_y;       // token stride in q8_1 blocks
    int                     stride_channel_y;   // rank stride in q8_1 blocks
    int                     nchannels_y;        // src1->ne[1]: n_ids, or 1 for a broadcast activation
    int64_t                 stride_col_dst;     // token stride in floats
    int64_t                 stride_channel_dst; // rank stride in floats
};

static constexpr __device__ moe_coal_vec_dot_t moe_coal_vec_dot(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int moe_coal_vdr(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        default:                return 1;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define MOE_COAL_HOIST 1
#else
#define MOE_COAL_HOIST 0
#endif

// The 8 qs bytes at p as two little-endian words, from three aligned 32-bit loads (the last one holds byte p + 7).
static __device__ __forceinline__ uint2 moe_coal_load_qs8(const uint8_t * p) {
    const uintptr_t  a  = (uintptr_t) p;
    const uint32_t * w  = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t   sh = (uint32_t) (a & 3) * 8;
    const uint32_t   u0 = __ldg(w);
    const uint32_t   u1 = __ldg(w + 1);
    const uint32_t   u2 = __ldg((const uint32_t *) ((a + 7) & ~(uintptr_t) 3));
    return make_uint2(__funnelshift_r(u0, u1, sh), __funnelshift_r(u1, u2, sh));
}

// vec_dot_mxfp4_q8_1 (sm_80+ path) with the weight block loaded and decoded once for all NR routes.
template <int NR>
static __device__ __forceinline__ void moe_coal_dot_mxfp4(
        const moe_coal_args & a, const char * vx, const int row_off, const int (&y_off)[NR], const int lane, float (&acc)[NR]) {
#if MOE_COAL_HOIST
    constexpr int qi  = QI_MXFP4;
    constexpr int vdr = VDR_MXFP4_Q8_1_MMVQ;
    static_assert(vdr == 2 && QK_MXFP4 == QK8_1, "mxfp4 lane split");

    const block_mxfp4 * bx  = (const block_mxfp4 *) vx + row_off;
    const int           kqs = vdr * (lane % (qi / vdr));
    const int blocks_per_row = a.ncols_x / QK_MXFP4;

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += vdr * WARP_SIZE / qi) {
        const block_mxfp4 * b  = bx + kbx;
        const uint2         q4 = moe_coal_load_qs8(b->qs + 4 * kqs);
        const int2          v0 = mxfp4_decode_planar_pair(q4.x);
        const int2          v1 = mxfp4_decode_planar_pair(q4.y);
        const float         de = ggml_cuda_e8m0_to_fp32(__ldg(&b->e)) * 0.5f;
#pragma unroll
        for (int j = 0; j < NR; ++j) {
            const block_q8_1 * y  = a.vy + y_off[j] + kbx;
            const int        * q8 = (const int *) y->qs + kqs;
            int sumi = ggml_cuda_dp4a(v0.x, q8[0], MXFP4_ZERO_I2F_BIAS_I32);
            sumi     = ggml_cuda_dp4a(v0.y, q8[4], sumi);
            sumi     = ggml_cuda_dp4a(v1.x, q8[1], sumi);
            sumi     = ggml_cuda_dp4a(v1.y, q8[5], sumi);
            const float d = de * __low2float(y->ds);
            acc[j] += d * mxfp4_zero_i2f(sumi);
        }
    }
#else
    GGML_UNUSED_VARS(a, vx, row_off, y_off, lane, acc);
    NO_DEVICE_CODE;
#endif
}

// vec_dot_q8_0_q8_1 with the weight quants and scale loaded once for all NR routes.
template <int NR>
static __device__ __forceinline__ void moe_coal_dot_q8_0(
        const moe_coal_args & a, const char * vx, const int row_off, const int (&y_off)[NR], const int lane, float (&acc)[NR]) {
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    static_assert(QK8_0 == QK8_1, "q8_0 lane split");

    const block_q8_0 * bx  = (const block_q8_0 *) vx + row_off;
    const int          kqs = vdr * (lane % (qi / vdr));
    const int blocks_per_row = a.ncols_x / QK8_0;

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += vdr * WARP_SIZE / qi) {
        const block_q8_0 * b = bx + kbx;
        int v[vdr];
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            v[i] = get_int_b2(b->qs, kqs + i);
        }
        const float d8_0 = b->d;
#pragma unroll
        for (int j = 0; j < NR; ++j) {
            const block_q8_1 * y = a.vy + y_off[j] + kbx;
            int u[vdr];
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                u[i] = get_int_b4(y->qs, kqs + i);
            }
            acc[j] += vec_dot_q8_0_q8_1_impl<float, vdr>(v, u, d8_0, __low2float(y->ds));
        }
    }
}

template <ggml_type type, int NR>
static __device__ __forceinline__ void moe_coal_dot_generic(
        const moe_coal_args & a, const char * vx, const int row_off, const int (&y_off)[NR], const int lane, float (&acc)[NR]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = moe_coal_vdr(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    constexpr moe_coal_vec_dot_t vec_dot = moe_coal_vec_dot(type);

    const int blocks_per_row = a.ncols_x / qk;

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        const int kb  = row_off + kbx;
#pragma unroll
        for (int j = 0; j < NR; ++j) {
            acc[j] += vec_dot(vx, a.vy + y_off[j] + kby, kb, kqs);
        }
    }
}

// Byte j of the packed per-route tok/rank arrays of a group (j a compile-time index).
static __device__ __forceinline__ int moe_coal_byte(const uint32_t w, const int j) {
    return (int) ((w >> (8 * j)) & 0xFFu);
}

// NR routes of expert e: tok4 / rank4 hold their tokens and ranks, one byte each.
template <ggml_type type, int NR>
static __device__ __forceinline__ void moe_coal_eval(
        const moe_coal_args & a, const int e, const uint32_t tok4, const uint32_t rank4, const int row, const int lane) {
    const char * vx      = a.vx + (int64_t) e * a.expert_bytes;
    const int    row_off = row * a.stride_row_x;

    int y_off[NR];
#pragma unroll
    for (int j = 0; j < NR; ++j) {
        y_off[j] = (moe_coal_byte(rank4, j) % a.nchannels_y) * a.stride_channel_y + moe_coal_byte(tok4, j) * a.stride_col_y;
    }

    float acc[NR];
#pragma unroll
    for (int j = 0; j < NR; ++j) {
        acc[j] = 0.0f;
    }

    if constexpr (type == GGML_TYPE_MXFP4 && MOE_COAL_HOIST) {
        moe_coal_dot_mxfp4<NR>(a, vx, row_off, y_off, lane, acc);
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        moe_coal_dot_q8_0<NR>(a, vx, row_off, y_off, lane, acc);
    } else {
        moe_coal_dot_generic<type, NR>(a, vx, row_off, y_off, lane, acc);
    }

#pragma unroll
    for (int j = 0; j < NR; ++j) {
        acc[j] = warp_reduce_sum<WARP_SIZE>(acc[j]);
    }
#pragma unroll
    for (int j = 0; j < NR; ++j) {
        if (lane == j) {
            a.dst[moe_coal_byte(rank4, j) * a.stride_channel_dst + moe_coal_byte(tok4, j) * a.stride_col_dst + row] = acc[j];
        }
    }
}

// Routes per pass over the weight row: Q5_K (2) and IQ4_NL (3) take fewer to stay within 64 registers without spills.
static constexpr __host__ __device__ int moe_coal_chunk(ggml_type type) {
    return type == GGML_TYPE_Q5_K ? 2 : type == GGML_TYPE_IQ4_NL ? 3 : MOE_COAL_CHUNK;
}

static_assert(MOE_GROUP_MAX_ROUTES == 8 && offsetof(moe_route_group, tok) == 8 && offsetof(moe_route_group, rank) == 16,
              "packed moe_route_group reads");

// Grid: (ceil(nrows_x / MOE_COAL_WARPS), max_groups), block: (WARP_SIZE, MOE_COAL_WARPS).
// 8 CTAs/SM (32 warps) caps the registers at 64 per thread.
template <ggml_type type>
static __global__ void __launch_bounds__(WARP_SIZE * MOE_COAL_WARPS, 8)
k_moe_coalesced_mmvq(const moe_coal_args a) {
    constexpr int chunk = moe_coal_chunk(type);
    static_assert(chunk >= 1 && chunk <= 4, "route chunk");

    if ((int) blockIdx.y >= __ldg(a.hdr)) {
        return;
    }
    const int row  = blockIdx.x * MOE_COAL_WARPS + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= a.nrows_x) {
        return;
    }
    // the group as words, so the per-route bytes stay in registers: {expert, n_routes}, tok[0..7], rank[0..7]
    const uint2 * gw   = (const uint2 *) (a.groups + blockIdx.y);
    const uint2   head = gw[0];
    const uint2   tw   = gw[1];
    const uint2   rw   = gw[2];
    const uint64_t tok8  = ((uint64_t) tw.y << 32) | tw.x;
    const uint64_t rank8 = ((uint64_t) rw.y << 32) | rw.x;
    const int expert   = (int) head.x;
    const int n_routes = (int) head.y;
    if (expert < 0) {
        // masked routes (id < 0): exact zeros, as the per-route kernel writes
#pragma unroll
        for (int j = 0; j < MOE_GROUP_MAX_ROUTES; ++j) {
            if (lane == j && j < n_routes) {
                const int t = (int) ((tok8  >> (8 * j)) & 0xFFu);
                const int r = (int) ((rank8 >> (8 * j)) & 0xFFu);
                a.dst[r * a.stride_channel_dst + t * a.stride_col_dst + row] = 0.0f;
            }
        }
        return;
    }
    for (int base = 0; base < n_routes; base += chunk) {
        const uint32_t t = (uint32_t) (tok8  >> (8 * base));
        const uint32_t r = (uint32_t) (rank8 >> (8 * base));
        const int      n = min(n_routes - base, chunk);
        if (n == 1) {
            moe_coal_eval<type, 1>(a, expert, t, r, row, lane);
        } else if constexpr (chunk >= 2) {
            if (n == 2) {
                moe_coal_eval<type, 2>(a, expert, t, r, row, lane);
            } else if constexpr (chunk >= 3) {
                if (n == 3) {
                    moe_coal_eval<type, 3>(a, expert, t, r, row, lane);
                } else if constexpr (chunk >= 4) {
                    moe_coal_eval<type, 4>(a, expert, t, r, row, lane);
                }
            }
        }
    }
}

template <ggml_type type>
static void moe_coalesced_mmvq_launch(const moe_coal_args & a, int max_groups, cudaStream_t stream) {
    const dim3 grid((unsigned) ((a.nrows_x + MOE_COAL_WARPS - 1) / MOE_COAL_WARPS), (unsigned) max_groups);
    const dim3 block(WARP_SIZE, MOE_COAL_WARPS);
    k_moe_coalesced_mmvq<type><<<grid, block, 0, stream>>>(a);
}

static void moe_compact_groups_launch(const int32_t * ids, int n_ids, int n_tok, int ids_stride, int n_exp,
                                      int * hdr, moe_route_group * groups, int max_groups, cudaStream_t stream) {
    switch (moe_compact_threads(n_ids * n_tok)) {
        case 32:  k_moe_compact_groups<32> <<<1, 32,  0, stream>>>(ids, n_ids, n_tok, ids_stride, n_exp, hdr, groups, max_groups); break;
        case 64:  k_moe_compact_groups<64> <<<1, 64,  0, stream>>>(ids, n_ids, n_tok, ids_stride, n_exp, hdr, groups, max_groups); break;
        case 128: k_moe_compact_groups<128><<<1, 128, 0, stream>>>(ids, n_ids, n_tok, ids_stride, n_exp, hdr, groups, max_groups); break;
        case 256: k_moe_compact_groups<256><<<1, 256, 0, stream>>>(ids, n_ids, n_tok, ids_stride, n_exp, hdr, groups, max_groups); break;
        default:  GGML_ABORT("moe compact: n_pairs %d out of range", n_ids * n_tok);
    }
}
