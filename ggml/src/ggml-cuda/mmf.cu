#include "ggml.h"
#include "mmf.cuh"
#include "mmid.cuh"

static __forceinline__ int mmf_get_rows_per_block(const int cc) {
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMF_ROWS_PER_BLOCK_CDNA;
    } else {
        return MMF_ROWS_PER_BLOCK;
    }
}

// Experimental, off by default. Mode 2 also computes the original MMF result
// and asserts bitwise identity on device, including during CUDA graph replay.
static int mmf_split_k_mode() {
    static const int mode = [] {
        const char * value = getenv("GGML_CUDA_MMF_SPLIT_K");
        return value && strcmp(value, "1") == 0 ? 1 : value && strcmp(value, "2") == 0 ? 2 : 0;
    }();
    return mode;
}

template <int cols_per_block>
static __global__ void mul_mat_f_merge_warps(
        const float * partial, const float * reference, float * dst,
        const int nrows, const int64_t stride_col_dst) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= nrows) {
        return;
    }

    // Identical to mul_mat_f's shared-memory reduction: +0, then warp 0..7.
    // There is no product here to contract, no atomic, and no reduction tree.
    float sum = 0.0f;
#pragma unroll
    for (int warp = 0; warp < 8; ++warp) {
        sum += partial[(j*8 + warp)*nrows + i];
    }
    if (reference != nullptr && __float_as_uint(sum) != __float_as_uint(reference[j*nrows + i])) {
        // This validation must remain active in Release builds with NDEBUG.
        // Dispatch is NVIDIA-only; the other device compilers never run it.
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        asm volatile("trap;");
#endif
    }
    dst[j*stride_col_dst + i] = sum;
}

template <typename T, int cols_per_block>
static void mul_mat_f_split_warps(
        ggml_backend_cuda_context & ctx, const T * x, const float * y, float * dst,
        const int ncols, const int nrows, const int stride_row, const int stride_col_y,
        const int64_t stride_col_dst, const bool check) {
    static_assert(cols_per_block >= 1 && cols_per_block <= 8, "split MMF is only for narrow batches");
    constexpr int rows_per_block = 32;
    constexpr int nwarps = 8;
    constexpr int warp_size = 32;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    GGML_ASSERT(mmf_get_nwarps_best(ncols, cc, warp_size) == nwarps);
    GGML_ASSERT(ncols % 2 == 0 && stride_row % 2 == 0 && stride_col_y % 2 == 0);
    GGML_ASSERT(nrows % rows_per_block == 0);

    // The normal backend pool owns the allocation. Like the existing MMQ and
    // attention scratch buffers, it is reused in stream order and retained by
    // the pool after this scope; no cudaMalloc/free or host wait is introduced.
    ggml_cuda_pool_alloc<float> partial(ctx.pool(), size_t(nrows)*cols_per_block*nwarps);
    ggml_cuda_pool_alloc<float> reference(ctx.pool());
    if (check) {
        reference.alloc(size_t(nrows)*cols_per_block);
        const int shared_iter = nwarps*16*(warp_size + mmf_get_padding(cc))*sizeof(T);
        const int shared_combine = 8*(nwarps*rows_per_block + mmf_get_padding(cc))*sizeof(float);
        mul_mat_f<T, rows_per_block, cols_per_block, nwarps, false>
            <<<dim3(nrows/rows_per_block), dim3(warp_size, nwarps),
               std::max(shared_iter, shared_combine), ctx.stream()>>>
            (x, y, nullptr, reference.get(), ncols, cols_per_block, 1, stride_row, stride_col_y, nrows,
             0, 0, 1, 0, 0, 0, 1, 0, 0, 0);
    }

    const int shared_split = 16*(warp_size + mmf_get_padding(cc))*sizeof(T);
    mul_mat_f<T, rows_per_block, cols_per_block, nwarps, false, true>
        <<<dim3(nrows/rows_per_block, nwarps), dim3(warp_size), shared_split, ctx.stream()>>>
        (x, y, nullptr, partial.get(), ncols, cols_per_block, 1, stride_row, stride_col_y, nrows,
         0, 0, 1, 0, 0, 0, 1, 0, 0, 0);
    mul_mat_f_merge_warps<cols_per_block>
        <<<dim3((nrows + 255)/256, cols_per_block), 256, 0, ctx.stream()>>>
        (partial.get(), reference.get(), dst, nrows, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
static void mul_mat_f_split_warps_cols(
        ggml_backend_cuda_context & ctx, const T * x, const float * y, float * dst,
        const int ncols, const int nrows, const int ncols_dst, const int stride_row,
        const int stride_col_y, const int64_t stride_col_dst, const bool check) {
#define MMF_SPLIT_WARPS_CASE(N) \
    case N: mul_mat_f_split_warps<T, N>(ctx, x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, check); break
    switch (ncols_dst) {
        MMF_SPLIT_WARPS_CASE(1);
        MMF_SPLIT_WARPS_CASE(2);
        MMF_SPLIT_WARPS_CASE(3);
        MMF_SPLIT_WARPS_CASE(4);
        MMF_SPLIT_WARPS_CASE(5);
        MMF_SPLIT_WARPS_CASE(6);
        MMF_SPLIT_WARPS_CASE(7);
        MMF_SPLIT_WARPS_CASE(8);
        default: GGML_ABORT("unsupported split MMF width: %d", ncols_dst);
    }
#undef MMF_SPLIT_WARPS_CASE
}

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);


    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t ids_s0 = ids ? ids->nb[0] / ggml_type_size(ids->type) : 0;
    const int64_t ids_s1 = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mmf_ids_data ids_info{};
    mmf_ids_data * ids_info_ptr = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_src_compact_dev;
    ggml_cuda_pool_alloc<int32_t> ids_dst_compact_dev;

    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_dev;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_dst      = ids ? ne1 : ne2;

    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1 : s2;

    int64_t stride_channel_y         = ids ? s11  : s12;
    int64_t nchannels_y              = ids ? ne11 : ne12;

    //mul_mat_id: handle broadcast
    if (ids && nchannels_y == 1) {
        stride_channel_y = 0;
        nchannels_y      = ids->ne[0];
    }

    if (ids && ncols_dst > 16) {
        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_experts     = ne02;
        const int64_t n_tokens      = ne12;
        const int64_t ne_get_rows   = n_tokens * n_expert_used;
        const int64_t max_tiles     = (ne_get_rows + 16 - 1) / 16 + ne02;

        ids_src_compact_dev.alloc(ctx.pool(), ne_get_rows);
        ids_dst_compact_dev.alloc(ctx.pool(), ne_get_rows);
        tile_spec_dev.alloc(ctx.pool(), max_tiles);

        const int si1  = static_cast<int>(ids_s1);
        const int sis1 = static_cast<int>(src1->nb[2] / src1->nb[1]);

        GGML_ASSERT(sis1 > 0);

        ggml_cuda_launch_mm_ids_helper(ids_d, ids_src_compact_dev.get(), ids_dst_compact_dev.get(), tile_spec_dev.get(),
            static_cast<int>(n_experts), static_cast<int>(n_tokens), static_cast<int>(n_expert_used), static_cast<int>(ne11), 16,
            si1, sis1, /*write_inverse =*/ false, ctx.stream());
        CUDA_CHECK(cudaGetLastError());

        ids_info.ids_src_compact = ids_src_compact_dev.get();
        ids_info.ids_dst_compact = ids_dst_compact_dev.get();
        ids_info.tile_spec_dev   = tile_spec_dev.get();
        ids_info.n_experts       = static_cast<int>(n_experts);
        ids_info.max_tiles       = static_cast<int>(max_tiles);
        ids_info.sis1            = sis1;
        ids_info_ptr = &ids_info;
    }

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int rows_per_block = mmf_get_rows_per_block(cc);

    const int split_mode = mmf_split_k_mode();
    const int vals_per_T = src0->type == GGML_TYPE_BF16 ? 2 : 1;
    if (split_mode != 0 && !ids && GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) &&
            (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) &&
            rows_per_block == 32 && ne00 >= 2048 && ne00 <= 32768 &&
            ne01 >= 32 && ne01 <= 512 && ne01 % 32 == 0 &&
            ncols_dst >= 1 && ncols_dst <= 8 && ne02 == 1 && ne03 == 1 &&
            nchannels_dst == 1 && ne3 == 1 &&
            mmf_get_nwarps_best(ne00/vals_per_T, cc, 32) == 8) {
        if (src0->type == GGML_TYPE_F32) {
            mul_mat_f_split_warps_cols<float>(ctx, (const float *) src0->data, src1_d, dst_d,
                ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst, split_mode == 2);
        } else {
            mul_mat_f_split_warps_cols<nv_bfloat162>(ctx, (const nv_bfloat162 *) src0->data, src1_d, dst_d,
                ne00/2, ne01, ncols_dst, s01/2, stride_col_y/2, stride_col_dst, split_mode == 2);
        }
        ++ctx.fusion_stats.mmf_split;
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            constexpr int vals_per_T = 1;
            mul_mat_f_switch_rows_per_block<float>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_F16: {
            const half2 * src0_d = (const half2 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<half2>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat162 * src0_d = (const nv_bfloat162 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<nv_bfloat162>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    // [EP2C] routes with id < 0 match no expert block, so nothing wrote their dst slots: zero them.
    if (ids) {
        ggml_cuda_mm_ids_zero_skipped(ids_d, (int) ids_s1, (int) ne12, (int) ids->ne[0], dst_d, ne0, s1, s2, ctx.stream());
    }
}

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne,
        const size_t * src0_nb, const int src1_ncols, bool mul_mat_id) {
    if (ggml_is_quantized(type)) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_ne[0] % (warp_size * (4/ts)) != 0) {
        return false;
    }

    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }
    if (src0_ne[1] % mmf_get_rows_per_block(cc) != 0) {
        return false;
    }

    if (GGML_CUDA_CC_IS_CDNA3(cc) && type == GGML_TYPE_BF16) {
        return false;
    }

    if (mul_mat_id) {
        if (src0_ne[1] <= 1024 && src1_ncols > 512) {
            return false;
        } else if(src0_ne[1] > 1024 && src1_ncols > 128) {
            return false;
        }
    } else {
        if (GGML_CUDA_CC_IS_RDNA3_0(cc) && src1_ncols > 8) {
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA2(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            //TODO: truse CDNA2 as CDNA1, tune the perf when CDNA2 is available.
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA1(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            return false;
        } else if (src1_ncols > 16) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            return ampere_mma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_F16:
            return volta_mma_available(cc) || turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_BF16:
            return ampere_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        default:
            return false;
    }
}
