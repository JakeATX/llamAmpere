// Fast warp-per-block Q8_0 SET_ROWS for small decode batches (e.g. DSpark KV cache writes).
// Stock k_set_rows_quant uses 1 thread per 32-float block -> grid=(1,1,1) for <=256 blocks!
// Launching 1 warp (32 lanes) per Q8_0 block spreads 256 blocks across 64 CTAs (64/82 SMs) with
// coalesced 32-lane loads and 5-shuffle warp-max quantization (bit-identical to quantize_f32_q8_0_block).

#include "set-rows-q8-fast.cuh"

#include <cstdlib>

namespace {

constexpr int SRQ8_WARPS = 4;

template <typename idx_t, bool DstRowBase>
static __global__ void __launch_bounds__(SRQ8_WARPS * WARP_SIZE, 4)
k_set_rows_q8_0_warp(const float * __restrict__ src0,
                     const idx_t * __restrict__ src1,
                     block_q8_0 * __restrict__ dst,
                     const int64_t ne_total,
                     const int64_t s01, const int64_t s02, const int64_t s03,
                     const int64_t s10, const int64_t s11, const int64_t s12,
                     const int64_t s1,  const int64_t s2,  const int64_t s3,
                     const uint3 ne00_fd, const uint3 ne01_fd, const uint3 ne02_fd,
                     const uint3 ne11_fd, const uint3 ne12_fd,
                     const int64_t dst_row_base) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * SRQ8_WARPS + warp;
    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * QK8_0;
    uint32_t tmp = (uint32_t) i_base;
    uint2 div_mod;

    div_mod = fast_div_modulo(tmp, ne00_fd);
    const int64_t i00 = div_mod.y;
    tmp = div_mod.x;

    div_mod = fast_div_modulo(tmp, ne01_fd);
    const int64_t i01 = div_mod.y;
    tmp = div_mod.x;

    div_mod = fast_div_modulo(tmp, ne02_fd);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t src1_row = *(src1 + i10 * s10 + i11 * s11 + i12 * s12);
    const int64_t dst_row  = DstRowBase ? src1_row - dst_row_base : src1_row;

    const float * src_block = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    block_q8_0 * dst_block  = dst + (dst_row * s1 + i02 * s2 + i03 * s3) / sizeof(block_q8_0) + i00 / QK8_0;

    const float v = src_block[lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off));
    }

    const float d  = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    if (lane == 0) {
        dst_block->d = d;
    }
    dst_block->qs[lane] = (int8_t) roundf(v * id);
}

static bool srq8_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_SET_ROWS_Q8_FAST");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

template <typename idx_t, bool DstRowBase>
static void srq8_launch(
        const float * src0_d, const idx_t * src1_d, block_q8_0 * dst_d,
        const int64_t ne_total,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t ne11, const int64_t ne12,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream, const int64_t dst_row_base) {
    const int nblocks = (int) ((ne_total + SRQ8_WARPS - 1) / SRQ8_WARPS);
    const dim3 grid(nblocks, 1, 1);
    const dim3 block(SRQ8_WARPS * WARP_SIZE, 1, 1);

    const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
    const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
    const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
    const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
    const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

    k_set_rows_q8_0_warp<idx_t, DstRowBase><<<grid, block, 0, stream>>>(
        src0_d, src1_d, dst_d, ne_total,
        (int64_t) (nb01 / sizeof(float)), (int64_t) (nb02 / sizeof(float)), (int64_t) (nb03 / sizeof(float)),
        (int64_t) (nb10 / sizeof(idx_t)), (int64_t) (nb11 / sizeof(idx_t)), (int64_t) (nb12 / sizeof(idx_t)),
        (int64_t) nb1, (int64_t) nb2, (int64_t) nb3,
        ne00_fd, ne01_fd, ne02_fd, ne11_fd, ne12_fd, dst_row_base);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_set_rows_q8_fast_try(
        const float * src0_d, const void * src1_d, const bool idx_is_i64, void * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream,
        const int64_t dst_row_base, const bool has_dst_row_base) {
    GGML_UNUSED_VARS(ne10, ne13);
    if (!srq8_enabled()) {
        return false;
    }
    if (ne00 <= 0 || (ne00 % QK8_0) != 0 || ne01 <= 0 || ne02 <= 0 || ne03 <= 0 || ne11 <= 0 || ne12 <= 0) {
        return false;
    }
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / QK8_0;
    if (ne_total <= 0 || ne_total > 4096 || (ne_total * QK8_0) > (int64_t) UINT32_MAX) {
        return false;
    }
    auto * dst_q = (block_q8_0 *) dst_d;
    if (idx_is_i64) {
        if (has_dst_row_base) {
            srq8_launch<int64_t, true>(src0_d, (const int64_t *) src1_d, dst_q, ne_total,
                ne00, ne01, ne02, ne11, ne12, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream, dst_row_base);
        } else {
            srq8_launch<int64_t, false>(src0_d, (const int64_t *) src1_d, dst_q, ne_total,
                ne00, ne01, ne02, ne11, ne12, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream, dst_row_base);
        }
    } else {
        if (has_dst_row_base) {
            srq8_launch<int32_t, true>(src0_d, (const int32_t *) src1_d, dst_q, ne_total,
                ne00, ne01, ne02, ne11, ne12, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream, dst_row_base);
        } else {
            srq8_launch<int32_t, false>(src0_d, (const int32_t *) src1_d, dst_q, ne_total,
                ne00, ne01, ne02, ne11, ne12, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream, dst_row_base);
        }
    }
    return true;
}
