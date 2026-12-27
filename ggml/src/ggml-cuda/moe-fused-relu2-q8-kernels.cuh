#pragma once

// Fused [softcap ->] relu^2 -> q8_1 producer for routed-expert down projections.
// One warp per 32-element block. The values are quantized in registers into the layout the MUL_MAT_ID consumer reads:
//   MOE_FUSED_LAYOUT_SOA     - planar int8 rows (pair-interleaved: element k at 2*(k%16) + k/16) + one half scale per block
//   MOE_FUSED_LAYOUT_AOS     - block_q8_1 rows padded to MATRIX_ROW_PADDING (as quantize_row_q8_1_cuda)
//   MOE_FUSED_LAYOUT_AOS_IQ4 - same, with the IQ4_XS pair-interleaved qs order
// write_y also stores the f32 relu^2 output; without it the MUL_MAT_ID consumer must be its only reader.
// With ids set, rows of masked routes (expert < 0 or >= n_exp) are not quantized: no consumer reads them.
// All arithmetic uses the same expressions as softcap_f32, op_relu_sqr and quantize_q8_1_elem, so the
// outputs are bit-identical to the unfused chain.

#include "moe-fused-relu2-q8.cuh"

#define MOE_FUSED_Q8_WARPS 8

struct moe_fused_q8_args {
    const float   * x;          // softcap input (or relu input when !softcap), contiguous, n_rows x ne0
    float         * y;          // relu^2 output, contiguous, n_rows x ne0; nullptr: not written
    void          * q;          // quantized output
    half          * q_d;        // SoA scale plane (SoA only)
    const int32_t * ids;        // optional: route ids of the consumer, row r = token r / n_ids, rank r % n_ids
    int64_t         ne0;        // valid elements per row
    int64_t         ne0_q;      // quantized elements per row (padded for AoS, == ne0 for SoA)
    float           scale;      // softcap pre-scale
    float           cap;        // softcap post-scale
    int             n_exp;
    int             n_ids;
    int             ids_stride; // token stride of ids, in elements
};

static __device__ __forceinline__ float moe_fused_relu2_value(float x, float scale, float cap, bool softcap) {
    float v = x;
    if (softcap) {
        v = tanhf(scale * v) * cap;
    }
    const float r = fmaxf(v, 0.0f);
    return r * r;
}

// Block max of |v|. Ampere: one redux.sync on the float bits, exact for every non-negative float up to +Inf
// (v is relu^2, so never negative); a NaN lane falls back to the shuffle reduction.
static __device__ __forceinline__ float moe_fused_amax(float v) {
    const float av = fabsf(v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const uint32_t m = __reduce_max_sync(0xffffffffu, __float_as_uint(av));
    return m <= 0x7F800000u ? __uint_as_float(m) : warp_reduce_max<QK8_1>(av);
#else
    return warp_reduce_max<QK8_1>(av);
#endif
}

// Grid: (ceil(ne0_q / 32 / MOE_FUSED_Q8_WARPS), n_rows) or, with ids, (.., n_ids, n_tok); block: 32 * MOE_FUSED_Q8_WARPS.
template <bool softcap, int layout, bool write_y, bool has_ids>
static __global__ void __launch_bounds__(32 * MOE_FUSED_Q8_WARPS)
k_moe_fused_relu2_q8(const moe_fused_q8_args a) {
    const int     lane = threadIdx.x & 31;
    const int64_t blk  = (int64_t) blockIdx.x * MOE_FUSED_Q8_WARPS + (threadIdx.x >> 5);
    const int64_t i0   = blk * QK8_1 + lane;
    if (blk * QK8_1 >= a.ne0_q) {
        return;
    }

    const int row = has_ids ? (int) blockIdx.z * a.n_ids + (int) blockIdx.y : (int) blockIdx.y;

    // the input is loaded before the route check so the two loads overlap
    const float xv = i0 < a.ne0 ? __ldg(a.x + row * a.ne0 + i0) : 0.0f;

    bool live = true;
    if constexpr (has_ids) {
        const int32_t eid = __ldg(a.ids + (int64_t) blockIdx.z * a.ids_stride + blockIdx.y);
        live = eid >= 0 && eid < a.n_exp;
        if (!write_y && !live) {
            return;
        }
    }

    float v = 0.0f;
    if (i0 < a.ne0) {
        v = moe_fused_relu2_value(xv, a.scale, a.cap, softcap);
        if constexpr (write_y) {
            a.y[row * a.ne0 + i0] = v;
        }
    }
    if (!live) {
        return;
    }

    const float  amax = moe_fused_amax(v);
    const float  d    = amax / 127.0f;
    const int8_t q    = amax == 0.0f ? 0 : roundf(v / d);

    const int64_t ib      = row * (a.ne0_q / QK8_1) + blk;
    const int     pairpos = 2 * (lane % 16) + lane / 16;

    if constexpr (layout == MOE_FUSED_LAYOUT_SOA) {
        int8_t * qs = (int8_t *) a.q;
        qs[ib * QK8_1 + pairpos] = q;
        if (lane == 0) {
            a.q_d[ib] = __float2half_rn(d);
        }
    } else {
        block_q8_1 * yq = (block_q8_1 *) a.q;
        yq[ib].qs[layout == MOE_FUSED_LAYOUT_AOS_IQ4 ? pairpos : lane] = q;
        const float sum = warp_reduce_sum<QK8_1>((float) q);
        if (lane == 0) {
            yq[ib].ds = make_half2(d, d * sum);
        }
    }
}

static dim3 moe_fused_relu2_q8_grid(const moe_fused_q8_args & a, int64_t n_rows) {
    const unsigned bx = (unsigned) ((a.ne0_q / QK8_1 + MOE_FUSED_Q8_WARPS - 1) / MOE_FUSED_Q8_WARPS);
    if (a.ids != nullptr) {
        return dim3(bx, (unsigned) a.n_ids, (unsigned) (n_rows / a.n_ids));
    }
    return dim3(bx, (unsigned) n_rows);
}

template <bool softcap, bool write_y, bool has_ids>
static void moe_fused_relu2_q8_launch_y(const moe_fused_q8_args & a, int layout, const dim3 & grid, const dim3 & block, cudaStream_t stream) {
    switch (layout) {
        case MOE_FUSED_LAYOUT_SOA:
            k_moe_fused_relu2_q8<softcap, MOE_FUSED_LAYOUT_SOA, write_y, has_ids><<<grid, block, 0, stream>>>(a);
            break;
        case MOE_FUSED_LAYOUT_AOS:
            k_moe_fused_relu2_q8<softcap, MOE_FUSED_LAYOUT_AOS, write_y, has_ids><<<grid, block, 0, stream>>>(a);
            break;
        case MOE_FUSED_LAYOUT_AOS_IQ4:
            k_moe_fused_relu2_q8<softcap, MOE_FUSED_LAYOUT_AOS_IQ4, write_y, has_ids><<<grid, block, 0, stream>>>(a);
            break;
        default:
            GGML_ABORT("moe fused relu2 q8: bad layout %d", layout);
    }
}

// With a.ids set, n_rows must be a.n_ids * the token count (row r = token r / n_ids, rank r % n_ids).
template <bool softcap>
static void moe_fused_relu2_q8_launch(const moe_fused_q8_args & a, int layout, int64_t n_rows, cudaStream_t stream) {
    const dim3 grid = moe_fused_relu2_q8_grid(a, n_rows);
    const dim3 block(32 * MOE_FUSED_Q8_WARPS);
    if (a.y != nullptr) {
        if (a.ids != nullptr) {
            moe_fused_relu2_q8_launch_y<softcap, true, true>(a, layout, grid, block, stream);
        } else {
            moe_fused_relu2_q8_launch_y<softcap, true, false>(a, layout, grid, block, stream);
        }
    } else {
        if (a.ids != nullptr) {
            moe_fused_relu2_q8_launch_y<softcap, false, true>(a, layout, grid, block, stream);
        } else {
            moe_fused_relu2_q8_launch_y<softcap, false, false>(a, layout, grid, block, stream);
        }
    }
}
