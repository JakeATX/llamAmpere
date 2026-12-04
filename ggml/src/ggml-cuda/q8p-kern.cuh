#pragma once
// [Q8P] Device kernels and row-local plane index bijections for bit-identical planar Q8_0.
// Included by q8p.cu and mmq-load-tiles.cuh (only the index helpers are needed by mmq-load-tiles.cuh).

#include "common.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "q8a16-kern.cuh"
#include "q8p-layout.cuh"
#include "unary.cuh"

#include <cstdint>
#include <type_traits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// In-place row pack through shared memory (+0 extra VRAM): 1 CTA per row, 256 threads.
// Requires row_bytes = 34 * nb <= max dynamic SMEM and nb % 8 == 0 (row_bytes % 16 == 0).
static __global__ void __launch_bounds__(256) k_q8p_pack_rows_smem(
        char * __restrict__ base, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    extern __shared__ uint4 s_row[];
    char * rptr = base + row * row_bytes;
    const int n16 = (int) (row_bytes >> 4);
    const uint4 * g_in = (const uint4 *) rptr;
    for (int i = (int) threadIdx.x; i < n16; i += 256) {
        s_row[i] = g_in[i];
    }
    __syncthreads();

    const block_q8_0 * s_blk = (const block_q8_0 *) s_row;
    int32_t * g_qs = (int32_t *) rptr;
    half    * g_d  = (half *) (rptr + (size_t) nb * QK8_0);
    const int ni = nb >> 3;
    const int n_words = nb << 3;
    for (int idx = (int) threadIdx.x; idx < n_words; idx += 256) {
        const int ib  = idx >> 3;
        const int kqs = idx & 7;
        g_qs[q8p_qs_word_idx(ib, kqs, ni)] = get_int_b2(s_blk[ib].qs, kqs);
    }
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        g_d[q8p_d_idx(ib, ni)] = s_blk[ib].d;
    }
}

// In-place row unpack through shared memory (+0 extra VRAM): exact inverse of k_q8p_pack_rows_smem.
static __global__ void __launch_bounds__(256) k_q8p_unpack_rows_smem(
        char * __restrict__ base, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    extern __shared__ uint4 s_row[];
    char * rptr = base + row * row_bytes;
    const int n16 = (int) (row_bytes >> 4);
    const uint4 * g_in = (const uint4 *) rptr;
    for (int i = (int) threadIdx.x; i < n16; i += 256) {
        s_row[i] = g_in[i];
    }
    __syncthreads();

    const int32_t * s_qs = (const int32_t *) s_row;
    const half    * s_d  = (const half *) ((const char *) s_row + (size_t) nb * QK8_0);
    const int ni = nb >> 3;
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        uint16_t * dst16 = (uint16_t *) (rptr + (size_t) ib * sizeof(block_q8_0));
        dst16[0] = __half_as_ushort(s_d[q8p_d_idx(ib, ni)]);
#pragma unroll
        for (int kqs = 0; kqs < 8; ++kqs) {
            const uint32_t v = (uint32_t) s_qs[q8p_qs_word_idx(ib, kqs, ni)];
            dst16[1 + 2 * kqs] = (uint16_t) (v & 0xFFFFu);
            dst16[2 + 2 * kqs] = (uint16_t) (v >> 16);
        }
    }
}

// Out-of-place fallback pack/unpack for giant rows exceeding 48 KB SMEM (scratch allocated and freed immediately).
static __global__ void __launch_bounds__(256) k_q8p_pack_rows_oop(
        const char * __restrict__ src, char * __restrict__ dst, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    const block_q8_0 * s_blk = (const block_q8_0 *) (src + row * row_bytes);
    char * d_row = dst + row * row_bytes;
    int32_t * g_qs = (int32_t *) d_row;
    half    * g_d  = (half *) (d_row + (size_t) nb * QK8_0);
    const int ni = nb >> 3;
    const int n_words = nb << 3;
    for (int idx = (int) threadIdx.x; idx < n_words; idx += 256) {
        const int ib  = idx >> 3;
        const int kqs = idx & 7;
        g_qs[q8p_qs_word_idx(ib, kqs, ni)] = get_int_b2(s_blk[ib].qs, kqs);
    }
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        g_d[q8p_d_idx(ib, ni)] = s_blk[ib].d;
    }
}

static __global__ void __launch_bounds__(256) k_q8p_unpack_rows_oop(
        const char * __restrict__ src, char * __restrict__ dst, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    const char * s_row = src + row * row_bytes;
    const int32_t * s_qs = (const int32_t *) s_row;
    const half    * s_d  = (const half *) (s_row + (size_t) nb * QK8_0);
    char * d_row = dst + row * row_bytes;
    const int ni = nb >> 3;
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        uint16_t * dst16 = (uint16_t *) (d_row + (size_t) ib * sizeof(block_q8_0));
        dst16[0] = __half_as_ushort(s_d[q8p_d_idx(ib, ni)]);
#pragma unroll
        for (int kqs = 0; kqs < 8; ++kqs) {
            const uint32_t v = (uint32_t) s_qs[q8p_qs_word_idx(ib, kqs, ni)];
            dst16[1 + 2 * kqs] = (uint16_t) (v & 0xFFFFu);
            dst16[2 + 2 * kqs] = (uint16_t) (v >> 16);
        }
    }
}

// Single k_q8a16 iteration (exact same q8a16_cvt4, fmul, 7x fmaf, and acc = fmaf(d, p, acc) as k_q8a16).
template <int T>
static __device__ __forceinline__ void q8p_step_iter(
        const uint32_t q0, const uint32_t q1, const float d,
        const float * __restrict__ x, const int64_t sx, const int ib, const int iq,
        float (&acc)[T]) {
    float f[8];
    q8a16_cvt4((int) q0, f + 0);
    q8a16_cvt4((int) q1, f + 4);
    const int64_t x_off = (int64_t) ib * QK8_0 + iq * 8;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 * xp = (const float4 *) (x + (int64_t) t * sx + x_off);
        const float4 x0 = __ldg(xp + 0);
        const float4 x1 = __ldg(xp + 1);
        float p = f[0] * x0.x;
        p = fmaf(f[1], x0.y, p);
        p = fmaf(f[2], x0.z, p);
        p = fmaf(f[3], x0.w, p);
        p = fmaf(f[4], x1.x, p);
        p = fmaf(f[5], x1.y, p);
        p = fmaf(f[6], x1.z, p);
        p = fmaf(f[7], x1.w, p);
        acc[t] = fmaf(d, p, acc[t]);
    }
}

static __device__ __forceinline__ float q8p_lo_half_to_float(const uint32_t u) {
    return __half2float(__ushort_as_half((uint16_t) (u & 0xFFFFu)));
}

static __device__ __forceinline__ float q8p_hi_half_to_float(const uint32_t u) {
    return __half2float(__ushort_as_half((uint16_t) (u >> 16)));
}

template <int T>
static __device__ __forceinline__ void q8p_step_pair(
        const uint4 wv, const uint32_t dp,
        const float * __restrict__ x, const int64_t sx, const int ib0, const int iq,
        float (&acc)[T]) {
    q8p_step_iter<T>(wv.x, wv.y, q8p_lo_half_to_float(dp), x, sx, ib0,     iq, acc);
    q8p_step_iter<T>(wv.z, wv.w, q8p_hi_half_to_float(dp), x, sx, ib0 + 8, iq, acc);
}

// Planar Q8_0 decode GEMV: RW = 1 row per warp, NW warps per CTA, NI = nb / 8 (0 = generic fallback).
// Issues all weight/scale loads for the lane before the serial FMA chain for constant-trip-count NI in {2, 4, 8, 16, 32}.
// Supports single MUL_MAT, INKGLUE grouped launches (a.n > 1), and MUL_MAT_ID (a.ids != nullptr).
template <int T, int NW, int NI>
__launch_bounds__(32 * NW)
static __global__ void k_q8p_mmv(const q8a16_args a, const int nb) {
    static_assert(T >= 1 && T <= Q8A16_MAX_COLS, "columns");
    const uint32_t b = blockIdx.x;
    int      k  = 0;
    uint32_t b0_blk = 0;
    while (k < a.n - 1 && b >= a.blk_end[k]) {
        b0_blk = a.blk_end[k];
        ++k;
    }
    const int warp  = (int) (threadIdx.x >> 5);
    const int lane  = (int) (threadIdx.x & 31);
    const int nrows = a.nrows[k];
    const int row   = (int) (b - b0_blk) * NW + warp;
    if (row >= nrows) {
        return;
    }

    const char * vxk  = a.ids ? a.vx[0] + (int64_t) a.ids[k] * a.sexp : a.vx[k];
    const char * rptr = vxk + (int64_t) row * a.srow[k];
    const uint4 * q16 = (const uint4 *) rptr;
    const char  * dp  = rptr + (size_t) nb * QK8_0;
    const float * x   = a.x[k];
    const int64_t sx  = a.sx[k];

    const int b0 = lane >> 2;
    const int iq = lane & 3;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

    if constexpr (NI == 2) {
        // K = 512 (nb = 16, 1 pair): issue all weight + scale loads before FMA chain.
        const uint4    w0 = __ldcs(q16 + lane);
        const uint32_t d0 = __ldcs((const uint32_t *) dp + b0);
        q8p_step_pair<T>(w0, d0, x, sx, b0, iq, acc);
    } else if constexpr (NI == 4) {
        // K = 1024 (nb = 32, 2 pairs): issue all weight + scale loads before FMA chain.
        const uint4    w0 = __ldcs(q16 + lane);
        const uint4    w1 = __ldcs(q16 + 32 + lane);
        const uint32_t d0 = __ldcs((const uint32_t *) dp + b0);
        const uint32_t d1 = __ldcs((const uint32_t *) dp + 8 + b0);
        q8p_step_pair<T>(w0, d0, x, sx, b0,      iq, acc);
        q8p_step_pair<T>(w1, d1, x, sx, b0 + 16, iq, acc);
    } else if constexpr (NI == 8 || NI == 16 || NI == 32) {
        // K = 2048, 4096, 8192: constant trip count, issue the lane's entire slice of 16B loads before the FMA chain.
        constexpr int NP = NI / 2;
        constexpr int NG = NI / 8;
        uint4 w[NP];
        uint4 ds[NG];
        const uint4 * d16 = (const uint4 *) dp;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            w[p] = __ldcs(q16 + p * 32 + lane);
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            ds[g] = __ldcs(d16 + g * 8 + b0);
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int p0  = g * 4;
            const int ib0 = b0 + g * 64;
            q8p_step_pair<T>(w[p0 + 0], ds[g].x, x, sx, ib0 +  0, iq, acc);
            q8p_step_pair<T>(w[p0 + 1], ds[g].y, x, sx, ib0 + 16, iq, acc);
            q8p_step_pair<T>(w[p0 + 2], ds[g].z, x, sx, ib0 + 32, iq, acc);
            q8p_step_pair<T>(w[p0 + 3], ds[g].w, x, sx, ib0 + 48, iq, acc);
        }
    } else {
        // Generic fallback for any nb % 8 == 0 (e.g. K = 256, 768, 1536, 2304, 3072, 6144, 16384).
        const int ni = nb >> 3;
        const int n8 = ni & ~7;
        const uint4 * d16 = (const uint4 *) dp;
        for (int g = 0; g < (n8 >> 3); ++g) {
            const int p0 = g * 4;
            uint4 w[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                w[u] = __ldcs(q16 + (p0 + u) * 32 + lane);
            }
            const uint4 dsv = __ldcs(d16 + g * 8 + b0);
            const int ib0 = b0 + g * 64;
            q8p_step_pair<T>(w[0], dsv.x, x, sx, ib0 +  0, iq, acc);
            q8p_step_pair<T>(w[1], dsv.y, x, sx, ib0 + 16, iq, acc);
            q8p_step_pair<T>(w[2], dsv.z, x, sx, ib0 + 32, iq, acc);
            q8p_step_pair<T>(w[3], dsv.w, x, sx, ib0 + 48, iq, acc);
        }
        const int n2 = ni & ~1;
        const uint32_t * d_pairs = (const uint32_t *) ((const half *) dp + (n8 << 3));
        for (int i = n8; i < n2; i += 2) {
            const int p = i >> 1;
            const int rp = (i - n8) >> 1;
            const uint4    wv = __ldcs(q16 + p * 32 + lane);
            const uint32_t dv = __ldcs(d_pairs + rp * 8 + b0);
            q8p_step_pair<T>(wv, dv, x, sx, b0 + i * 8, iq, acc);
        }
        if (ni & 1) {
            const uint2 * q8_tail = (const uint2 *) (q16 + (n2 >> 1) * 32);
            const uint2    wt = __ldcs(q8_tail + lane);
            const uint16_t dt = __ldcs((const uint16_t *) ((const half *) dp + (n2 << 3)) + b0);
            q8p_step_iter<T>(wt.x, wt.y, __half2float(__ushort_as_half(dt)), x, sx, b0 + n2 * 8, iq, acc);
        }
    }

    float out = 0.0f;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_reduce_sum<32>(acc[t]);
        out = (lane == t) ? s : out;
    }
    if (lane < T) {
        a.dst[k][row + (int64_t) lane * a.sd[k]] = out;
    }
}

// Planar Q8_0 dot product helper for fused T=1 MMVQ (0 ULP identical to vec_dot_q8_0_q8_1).
template <bool PLANAR>
static __device__ __forceinline__ float q8p_dot_q8_1_row(
        const char * __restrict__ row_ptr, const block_q8_1 * __restrict__ bq8_1,
        const int kbx, const int kqs, const int nb, const int ni) {
    if constexpr (PLANAR) {
        const int idx0 = q8p_qs_word_idx(kbx, kqs, ni);
        const uint2 v2 = __ldcs((const uint2 *) ((const int *) row_ptr + idx0));
        int v[2];
        v[0] = (int) v2.x;
        v[1] = (int) v2.y;
        int u[2];
        u[0] = get_int_b4(bq8_1->qs, kqs + 0);
        u[1] = get_int_b4(bq8_1->qs, kqs + 1);
        const half d8_0 = ((const half *) (row_ptr + (size_t) nb * QK8_0))[q8p_d_idx(kbx, ni)];
        return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, d8_0, __low2half(bq8_1->ds));
    } else {
        return vec_dot_q8_0_q8_1(row_ptr, bq8_1, kbx, kqs);
    }
}

// Fused T=1 MMVQ for planar Q8_0 (GLU gate+up and/or bias ADD).
// Matches mul_mat_vec_q<GGML_TYPE_Q8_0, 1> (nwarps=4, 1 row/CTA, kbx=tid/4 stride 32, tmp_shared[3][32], warp_reduce_sum<32>)
// to 0 ULP. Supports both-planar and mixed planar/GGUF up+gate pairs.
template <bool UP_PLANAR, bool HAS_GATE, bool GATE_PLANAR>
__launch_bounds__(128)
static __global__ void k_q8p_mmvq_fused_t1(
        const char * __restrict__ vx, const char * __restrict__ vgate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const int nb, const int64_t srow_x, const int64_t srow_gate, const int nrows) {
    const int row = (int) blockIdx.x;
    if (row >= nrows) {
        return;
    }
    constexpr int nwarps = 4;
    const int tid = 32 * (int) threadIdx.y + (int) threadIdx.x;
    const int kqs = 2 * (tid & 3);
    const int ni  = nb >> 3;

    const char * x_row = vx + (int64_t) row * srow_x;
    const char * g_row = HAS_GATE ? (vgate + (int64_t) row * srow_gate) : nullptr;

    float x_b = 0.0f;
    float g_b = 0.0f;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        if (x_bias != nullptr) {
            x_b = x_bias[row];
        }
        if constexpr (HAS_GATE) {
            if (gate_bias != nullptr) {
                g_b = gate_bias[row];
            }
        }
    }

    float tmp = 0.0f;
    float tmp_gate = 0.0f;
    for (int kbx = tid >> 2; kbx < nb; kbx += 32) {
        const block_q8_1 * by = vy + kbx;
        tmp += q8p_dot_q8_1_row<UP_PLANAR>(x_row, by, kbx, kqs, nb, ni);
        if constexpr (HAS_GATE) {
            tmp_gate += q8p_dot_q8_1_row<GATE_PLANAR>(g_row, by, kbx, kqs, nb, ni);
        }
    }

    __shared__ float tmp_shared[nwarps - 1][32];
    __shared__ float tmp_shared_gate[HAS_GATE ? (nwarps - 1) : 1][32];

    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
        if constexpr (HAS_GATE) {
            tmp_shared_gate[threadIdx.y - 1][threadIdx.x] = tmp_gate;
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int l = 0; l < nwarps - 1; ++l) {
        tmp += tmp_shared[l][threadIdx.x];
        if constexpr (HAS_GATE) {
            tmp_gate += tmp_shared_gate[l][threadIdx.x];
        }
    }
    tmp = warp_reduce_sum<32>(tmp);
    if constexpr (HAS_GATE) {
        tmp_gate = warp_reduce_sum<32>(tmp_gate);
    }

    if (threadIdx.x == 0) {
        float result = tmp + x_b;
        if constexpr (HAS_GATE) {
            const float gate_value = tmp_gate + g_b;
            switch (glu_op) {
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
        dst[row] = result;
    }
}

// Planar Q8_0 dequantization to F16, BF16, or F32 for cuBLAS fallback (0 ULP vs convert.cu).
template <typename dst_t>
__launch_bounds__(256)
static __global__ void k_q8p_dequant(
        const char * __restrict__ src, dst_t * __restrict__ dst,
        const int nb, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t nb01, const int64_t nb02, const int64_t nb03) {
    const int64_t total_rows = ne01 * ne02 * ne03;
    const int64_t row_linear = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row_linear >= total_rows) {
        return;
    }
    const int64_t i1  = row_linear % ne01;
    const int64_t rem = row_linear / ne01;
    const int64_t i2  = rem % ne02;
    const int64_t i3  = rem / ne02;

    const char * rptr = src + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const int32_t * rqs = (const int32_t *) rptr;
    const half    * rd  = (const half *) (rptr + (size_t) nb * QK8_0);
    dst_t * out_row = dst + row_linear * ((int64_t) nb * QK8_0);

    const int ni = nb >> 3;
    const int n_words = nb << 3;
    for (int idx = (int) threadIdx.x; idx < n_words; idx += 256) {
        const int ib  = idx >> 3;
        const int kqs = idx & 7;
        const uint32_t q = (uint32_t) rqs[q8p_qs_word_idx(ib, kqs, ni)];
        const half dh = rd[q8p_d_idx(ib, ni)];
        const int8_t c0 = (int8_t) (q & 0xFFu);
        const int8_t c1 = (int8_t) ((q >> 8) & 0xFFu);
        const int8_t c2 = (int8_t) ((q >> 16) & 0xFFu);
        const int8_t c3 = (int8_t) (q >> 24);
        if constexpr (std::is_same_v<dst_t, half>) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
            half2 * out2 = (half2 *) (out_row + (size_t) idx * 4);
            const half2 d2 = __half2half2(dh);
            out2[0] = __hmul2(__floats2half2_rn((float) c0, (float) c1), d2);
            out2[1] = __hmul2(__floats2half2_rn((float) c2, (float) c3), d2);
#else
            const float df = __half2float(dh);
            out_row[(size_t) idx * 4 + 0] = __float2half((float) c0 * df);
            out_row[(size_t) idx * 4 + 1] = __float2half((float) c1 * df);
            out_row[(size_t) idx * 4 + 2] = __float2half((float) c2 * df);
            out_row[(size_t) idx * 4 + 3] = __float2half((float) c3 * df);
#endif
        } else {
            const float df = __half2float(dh);
            out_row[(size_t) idx * 4 + 0] = ggml_cuda_cast<dst_t>((float) c0 * df);
            out_row[(size_t) idx * 4 + 1] = ggml_cuda_cast<dst_t>((float) c1 * df);
            out_row[(size_t) idx * 4 + 2] = ggml_cuda_cast<dst_t>((float) c2 * df);
            out_row[(size_t) idx * 4 + 3] = ggml_cuda_cast<dst_t>((float) c3 * df);
        }
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
