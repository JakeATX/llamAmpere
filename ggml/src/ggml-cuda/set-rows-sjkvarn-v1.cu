// SJ-KVaRN v1 fused write rotation & 3-tier mixed Q8_0 / F16 store kernel.
//
// New .cu file (zero edits to common.cuh / ai4.cu). Supports:
//  1. Fused WHT (GROUP=256 plain orthonormal Sylvester H_256, or GROUP=128 signed turbo WHT)
//     followed by either:
//       - Direct F16 store into appended F16 hot ring (local_row >= h_base_row) or pure F16 dst
//       - Direct Q8_0 warp-quantized store into Tier 2 warm ring (matching set-rows-q8-fast.cu),
//         plus F16 sink mirror when sink_rows > 0 && local_row < sink_rows
//  2. Unrotated (ROT_GROUP=0) mixed Q8_0 / appended-F16 store so GGML_SJKVARN_FUSED_ROT=0 and
//     LLAMA_INKKV_KUNROT share the exact same 3-tier physical storage contract.

#include "set-rows-sjkvarn-v1.cuh"
#include "turbo-quant.cuh"

namespace {

template <typename idx_t, int GROUP, bool DST_IS_F16>
__launch_bounds__(GROUP == 0 ? 256 : GROUP)
static __global__ void k_set_rows_sjkvarn_v1(
        const float * __restrict__ src0,
        const idx_t * __restrict__ src1,
        char        * __restrict__ dst,
        const int     sink_rows,
        const int64_t sink_base_row,        // S + cap (in nb1 units)
        const int     hot_cap,
        const int64_t hot_base_row,         // aligned start of F16 hot ring (in nb1 units)
        const int64_t sink_rows_per_stream, // 2D multi-stream rows per stream (0 = single stream)
        const size_t  stream_bytes,         // byte stride between streams
        const int64_t rows_per_stream,      // 3D padded multi-stream rows per stream (0 = 2D)
        const int64_t ne00,
        const int64_t ne01,
        const int64_t ne02,
        const int64_t ne11,
        const int64_t ne12,
        const int64_t s01,
        const int64_t s02,
        const int64_t s03,
        const int64_t s10,
        const int64_t s11,
        const int64_t s12,
        const int64_t nb1,
        const int64_t nb2,
        const int64_t nb3) {
    constexpr int SLICE = (GROUP == 0) ? 256 : GROUP;
    static_assert(SLICE == 128 || SLICE == 256, "SLICE must be 128 or 256");

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    const int64_t n_grp_per_row = (ne00 + SLICE - 1) / SLICE;
    const int64_t g     = blockIdx.x;
    const int64_t i_grp = g % n_grp_per_row;
    int64_t       tmp   = g / n_grp_per_row;
    const int64_t i01   = tmp % ne01;
    tmp                 = tmp / ne01;
    const int64_t i02   = tmp % ne02;
    const int64_t i03   = tmp / ne02;

    const int64_t col = i_grp * SLICE + t;
    if constexpr (GROUP == 0) {
        if (col >= ne00) {
            return;
        }
    }

    const int64_t i10 = i01;
    const int64_t i11 = i02 % ne11;
    const int64_t i12 = i03 % ne12;

    const int64_t dst_row = *(src1 + i10 * s10 + i11 * s11 + i12 * s12);
    // Strict negative-index guard BEFORE any division, modulo, or pointer arithmetic.
    if (dst_row < 0) {
        return;
    }

    const float * src_row = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i_grp * SLICE;
    float r = src_row[t];

    if constexpr (GROUP > 0) {
        __shared__ float x[SLICE];
        float val = r;
        if constexpr (GROUP == 128) {
            val *= TURBO_WHT_SIGNS1[t];
        }
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFF, val, h, WARP_SIZE);
            val = (lane & h) ? (o - val) : (val + o);
        }
        x[t] = val;
        __syncthreads();

#pragma unroll
        for (int h = 32; h < SLICE; h <<= 1) {
            if (t % (2 * h) < h) {
                const float a = x[t], c = x[t + h];
                x[t]     = a + c;
                x[t + h] = a - c;
            }
            __syncthreads();
        }

        if constexpr (GROUP == 256) {
            r = x[t] * 0.0625f;
        } else {
            r = x[t] * 0.08838834764831845f * TURBO_WHT_SIGNS2[t];
        }
    }

    // Pure F16 destination tensor (no mixed Q8/F16 layout)
    if constexpr (DST_IS_F16) {
        const int64_t stream = rows_per_stream > 0 ? dst_row / rows_per_stream : i02;
        const int64_t row    = rows_per_stream > 0 ? dst_row % rows_per_stream : dst_row;
        half * out = (half *) (dst + row * nb1 + stream * nb2 + i03 * nb3);
        out[col] = __float2half(r);
        return;
    }

    // Mixed Q8_0 warm ring + appended F16 sink + appended F16 hot ring
    const int64_t stride_rows = rows_per_stream > 0 ? rows_per_stream : sink_rows_per_stream;
    const int64_t stream      = stride_rows > 0 ? dst_row / stride_rows : 0;
    const int64_t local_row   = stride_rows > 0 ? dst_row % stride_rows : dst_row;
    char * stream_base = dst + (rows_per_stream > 0 ? (size_t) stream * nb2
                                                    : (size_t) stream * stream_bytes) + i03 * nb3;

    // Tier 1 F16 hot direct write: local_row >= hot_base_row encodes hot_idx = local_row - hot_base_row
    if (hot_cap > 0 && local_row >= hot_base_row) {
        const int64_t hot_idx = local_row - hot_base_row;
        if (hot_idx < hot_cap) {
            half * hot_dst = (half *) (stream_base + (size_t) hot_base_row * nb1) + hot_idx * ne00;
            hot_dst[col] = __float2half(r);
        }
        return;
    }

    // Tier 0 F16 sink mirror when writing a sink position [0, sink_rows)
    if (sink_rows > 0 && local_row < sink_rows) {
        half * sink_dst = (half *) (stream_base + (size_t) sink_base_row * nb1) + local_row * ne00;
        sink_dst[col] = __float2half(r);
    }

    // Tier 2 Q8_0 warm ring (and Q8 sink copy for full-state/legacy consistency):
    // Warp-32 quantization matching set-rows-q8-fast.cu (quantize_f32_q8_0_block).
    const unsigned active_mask = __activemask();
    float amax = fabsf(r);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(active_mask, amax, off, WARP_SIZE));
    }
    const float d  = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;

    const int64_t q8_blk_idx = i_grp * (SLICE / QK8_0) + warp;
    block_q8_0 * blk = (block_q8_0 *) (stream_base + (size_t) local_row * nb1) + q8_blk_idx;
    if (lane == 0) {
        blk->d = __float2half(d);
    }
    blk->qs[lane] = (int8_t) roundf(r * id);
}

template <typename idx_t, bool DST_IS_F16>
static void launch_set_rows_v1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        int group) {
    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(group == 0 || (ne00 % group == 0));
    GGML_ASSERT(DST_IS_F16 || (ne00 % QK8_0 == 0));

    const int     sink_rows            = ggml_get_op_params_i32(dst, 2);
    const int64_t sink_base_row        = ggml_get_op_params_i32(dst, 3);
    const int64_t sink_rows_per_stream = ggml_get_op_params_i32(dst, 4);
    const int64_t rows_per_stream      = ggml_get_op_params_i32(dst, 5);
    const int     hot_cap              = ggml_get_op_params_i32(dst, 6);
    const int64_t hot_base_row         = ggml_get_op_params_i32(dst, 7);

    if (!DST_IS_F16) {
        if (sink_rows > 0) {
            GGML_ASSERT(ne02 == 1 && ne03 == 1);
            const size_t offset = (size_t) sink_base_row * nb1;
            const size_t bytes  = offset + (size_t) sink_rows * ne00 * sizeof(half);
            GGML_ASSERT(bytes <= ggml_nbytes(dst));
            GGML_ASSERT(sink_rows_per_stream == 0 || (bytes <= (size_t) sink_rows_per_stream * nb1 && ((size_t) sink_rows_per_stream * nb1) % sizeof(half) == 0));
        }
        if (hot_cap > 0) {
            GGML_ASSERT(ne02 == 1 && ne03 == 1);
            const size_t offset = (size_t) hot_base_row * nb1;
            const size_t bytes  = offset + (size_t) hot_cap * ne00 * sizeof(half);
            GGML_ASSERT(bytes <= ggml_nbytes(dst));
            GGML_ASSERT(sink_rows_per_stream == 0 || (bytes <= (size_t) sink_rows_per_stream * nb1 && ((size_t) sink_rows_per_stream * nb1) % sizeof(half) == 0));
        }
    }

    const size_t stream_bytes = rows_per_stream > 0 ? nb2 : (size_t) sink_rows_per_stream * nb1;
    const int slice = (group == 0) ? 256 : group;
    const int64_t n_grp_per_row = (ne00 + slice - 1) / slice;
    const int64_t n_slices = n_grp_per_row * ne01 * ne02 * ne03;
    if (n_slices == 0) {
        return;
    }

    const float * src0_d = (const float *) src0->data;
    const idx_t * src1_d = (const idx_t *) src1->data;
    cudaStream_t stream = ctx.stream();

    const int64_t s01 = nb01 / sizeof(float);
    const int64_t s02 = nb02 / sizeof(float);
    const int64_t s03 = nb03 / sizeof(float);
    const int64_t s10 = nb10 / sizeof(idx_t);
    const int64_t s11 = nb11 / sizeof(idx_t);
    const int64_t s12 = nb12 / sizeof(idx_t);

    if (group == 256) {
        k_set_rows_sjkvarn_v1<idx_t, 256, DST_IS_F16><<<(int) n_slices, 256, 0, stream>>>(
            src0_d, src1_d, (char *) dst->data,
            sink_rows, sink_base_row, hot_cap, hot_base_row,
            sink_rows_per_stream, stream_bytes, rows_per_stream,
            ne00, ne01, ne02, ne11, ne12,
            s01, s02, s03, s10, s11, s12, nb1, nb2, nb3);
    } else if (group == 128) {
        k_set_rows_sjkvarn_v1<idx_t, 128, DST_IS_F16><<<(int) n_slices, 128, 0, stream>>>(
            src0_d, src1_d, (char *) dst->data,
            sink_rows, sink_base_row, hot_cap, hot_base_row,
            sink_rows_per_stream, stream_bytes, rows_per_stream,
            ne00, ne01, ne02, ne11, ne12,
            s01, s02, s03, s10, s11, s12, nb1, nb2, nb3);
    } else {
        k_set_rows_sjkvarn_v1<idx_t, 0, DST_IS_F16><<<(int) n_slices, 256, 0, stream>>>(
            src0_d, src1_d, (char *) dst->data,
            sink_rows, sink_base_row, hot_cap, hot_base_row,
            sink_rows_per_stream, stream_bytes, rows_per_stream,
            ne00, ne01, ne02, ne11, ne12,
            s01, s02, s03, s10, s11, s12, nb1, nb2, nb3);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void ggml_cuda_set_rows_sj_kvarn_v1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    const int32_t mode = ggml_get_op_params_i32(dst, 1);
    const int group = mode == GGML_SET_ROWS_SJKVARN_ROT256 ? 256
                    : mode == GGML_SET_ROWS_SJKVARN_ROT128 ? 128 : 0;

    if (dst->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            launch_set_rows_v1<int64_t, true>(ctx, src0, src1, dst, group);
        } else {
            launch_set_rows_v1<int32_t, true>(ctx, src0, src1, dst, group);
        }
    } else {
        if (src1->type == GGML_TYPE_I64) {
            launch_set_rows_v1<int64_t, false>(ctx, src0, src1, dst, group);
        } else {
            launch_set_rows_v1<int32_t, false>(ctx, src0, src1, dst, group);
        }
    }
}
