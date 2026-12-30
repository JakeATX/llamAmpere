#pragma once

// Template implementation of mul_mat_vec_q_switch_ncols_dst and its type-specific
// helper kernels. Included ONLY by mmvq_types_{legacy,k,iq}.cu so the 25 quant
// types compile in parallel translation units.

#include "mmvq_internal.cuh"


// Indexed vocabulary rows share one activation vector and never read padded rows.
// [PARW] ncols > 1: several activation columns (one per drafting slot) share one id list (ids broadcast, stride 0),
// so each weight row is read once for all columns. Each column's sum keeps the single-column order (bit-identical).
template <ggml_type type, int ncols>
static __global__ void mul_mat_vec_q_indexed_rows(
        const void * vx, const block_q8_1 * y, const int32_t * ids, float * dst,
        const int ncols_x, const int count, const int64_t row_bytes, const int dst_stride,
        const int stride_col_y, const int stride_col_dst) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr auto vec_dot = get_vec_dot_q_cuda(type);
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    ggml_cuda_pdl_sync();
    if (row >= count) { return; }
    const int lane = threadIdx.x;
    if (ids[row] < 0) { // [EP2C] skipped route: no weight reads, exact zeros
        if (lane < ncols) {
            dst[lane * stride_col_dst + row * dst_stride] = 0.0f;
        }
        return;
    }
    const void * weights = (const char *) vx + (int64_t) ids[row] * row_bytes;
    float sum[ncols] = {0.0f};
    for (int k = lane / (qi / vdr); k < ncols_x / qk; k += vdr * warp_size / qi) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sum[j] += vec_dot(weights, y + j * stride_col_y + k * (qk / QK8_1), k, vdr * (lane % (qi / vdr)));
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sum[j] = warp_reduce_sum<warp_size>(sum[j]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            dst[j * stride_col_dst + row * dst_stride] = sum[j];
        }
    }
}

// [SMALLM] Matrices with few rows at verify widths 4..6 (Flash-Next shared expert gate/up 640 x 2560 and down
// 2560 x 640, GDN/QSA small projections): the table packs 8 rows per CTA, so a 640-row matrix fills only 80 CTAs


template <ggml_type type, int ncols_dst, int nwarps>
__launch_bounds__(nwarps*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_thin(
        const void * vx_ptr, const block_q8_1 * vy_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const void       * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const block_q8_1 * GGML_CUDA_RESTRICT vy  = vy_ptr;
    float            * GGML_CUDA_RESTRICT dst = dst_ptr;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr*nwarps*warp_size/qi;

    const int      tid         = warp_size*threadIdx.y + threadIdx.x;
    const uint32_t row         = blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const int      blocks_per_row_x = ncols_x / qk;

    ggml_cuda_pdl_sync();
    const block_q8_1 * y = vy + sample_dst*stride_sample_y + channel_dst*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;

    float tmp[ncols_dst] = {0.0f};
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmp[j] += vec_dot(vx, &y[j*stride_col_y + kby], kbx_offset + kbx, kqs);
        }
    }

    __shared__ float tmp_shared[nwarps][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j] = warp_reduce_sum<warp_size>(tmp[j]);
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmp_shared[threadIdx.y][j] = tmp[j];
        }
    }
    __syncthreads();
    if (tid < ncols_dst) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            sum += tmp_shared[w][tid];
        }
        dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + tid*stride_col_dst + row] = sum;
    }
}

template <ggml_type type, int nwarps>
static void mul_mat_vec_q_thin_launch(
        const void * vx, const void * vy, float * dst, const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst, const uint3 channel_ratio,
        const int nchannels_dst, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y,
        const int stride_sample_dst, const int warp_size, cudaStream_t stream) {
    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    const block_q8_1 * y = (const block_q8_1 *) vy;
#define MMVQ_THIN_CASE(n) \
        case n: ggml_cuda_kernel_launch(mul_mat_vec_q_thin<type, n, nwarps>, launch_params, vx, y, dst, \
            ncols_x, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, \
            stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst); break;
    switch (ncols_dst) {
        MMVQ_THIN_CASE(2)
        MMVQ_THIN_CASE(3)
        MMVQ_THIN_CASE(4)
        MMVQ_THIN_CASE(5)
        MMVQ_THIN_CASE(6)
        MMVQ_THIN_CASE(7)
        MMVQ_THIN_CASE(8)
        default: GGML_ABORT("fatal error");
    }
#undef MMVQ_THIN_CASE
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// fork: retain the four-warp sum tree while each physical warp computes one head row.
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q5_K_head(
        const void * vx, const block_q8_1 * y, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int qi = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qi;
    constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr * 4*warp_size / qi;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if (row >= (uint32_t) nrows_x) {
        return;
    }

    const block_q5_K * weights = (const block_q5_K *) vx + (int64_t) row * stride_row_x;
    const int kqs = vdr * (lane % (qi / vdr));
    float sums[4] = { 0.0f };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        for (int k = (w*warp_size + lane) / (qi / vdr); k < ncols_x / QK_K; k += blocks_per_iter) {
            sums[w] += vec_dot_q5_K_q8_1(weights, y + k * (QK_K / QK8_1), k, kqs);
        }
    }

    // The reference stores these partials in shared memory before the additions.
    float sum = __fadd_rn(sums[0], sums[1]);
    sum = __fadd_rn(sum, sums[2]);
    sum = __fadd_rn(sum, sums[3]);
    sum = warp_reduce_sum<warp_size>(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
}
#endif

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, bool allow_small_k) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    if (has_ids && nrows_x == 1 && (ncols_dst == 1 || ids_stride == 0) && nchannels_y == 1 &&
            nsamples_x == 1 && nsamples_dst == 1 && !fusion.gate && !fusion.x_bias &&
            !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale) {
        const dim3 blocks((nchannels_dst + 3) / 4);
        const dim3 threads(warp_size, 4);
        const ggml_cuda_kernel_launch_params launch(blocks, threads, 0, stream);
        const int64_t row_bytes = (int64_t) stride_channel_x * ggml_type_size(type);
#define MMVQ_INDEXED_CASE(n) \
        case n: ggml_cuda_kernel_launch(mul_mat_vec_q_indexed_rows<type, n>, launch, \
                vx, (const block_q8_1 *) vy, ids, dst, ncols_x, nchannels_dst, row_bytes, stride_channel_dst, \
                stride_col_y, stride_col_dst); return;
        switch (ncols_dst) {
            MMVQ_INDEXED_CASE(1)
            MMVQ_INDEXED_CASE(2)
            MMVQ_INDEXED_CASE(3)
            MMVQ_INDEXED_CASE(4)
            MMVQ_INDEXED_CASE(5)
            MMVQ_INDEXED_CASE(6)
            MMVQ_INDEXED_CASE(7)
            MMVQ_INDEXED_CASE(8)
            default: GGML_ABORT("fatal error");
        }
#undef MMVQ_INDEXED_CASE
    }

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        const bool moe_has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                    fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
        if (moe_has_fusion) {
            mul_mat_vec_q_moe_launch<type, true, false>(
                vx, vy, ids, nullptr, nullptr, fusion, dst,
                ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst,
                0.0f, 0.0f, 0.0f, 0.0f, stream);
            return;
        }
        mul_mat_vec_q_moe_launch<type, false, false>(
            vx, vy, ids, nullptr, nullptr, fusion, dst,
            ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst,
            0.0f, 0.0f, 0.0f, 0.0f, stream);
        return;
    }

    if constexpr (ggml_cuda_mmvq_thin_type(type)) {
        const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
        if (!has_ids && !has_fusion && ncols_dst >= 2 && nrows_x <= ggml_cuda_mmvq_thin_max_rows() &&
                table_id == MMVQ_PARAMETERS_GENERIC) {
            if (ggml_cuda_mmvq_thin_nwarps() == 8) {
                mul_mat_vec_q_thin_launch<type, 8>(vx, vy, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y,
                    stride_col_dst, channel_ratio_fd, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, warp_size, stream);
            } else {
                mul_mat_vec_q_thin_launch<type, 4>(vx, vy, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y,
                    stride_col_dst, channel_ratio_fd, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, warp_size, stream);
            }
            return;
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (type == GGML_TYPE_Q5_K &&
                  calc_nwarps(type, 1, MMVQ_PARAMETERS_GENERIC) == 4 &&
                  calc_rows_per_block(type, 1, MMVQ_PARAMETERS_GENERIC) == 1) {
        const char * env = getenv("GGML_CUDA_MTP_Q5_HEAD");
        if (env && strcmp(env, "1") == 0 && cc == 860 && !has_ids && ncols_x == 2560 &&
                ncols_dst == 1 && nrows_x >= 65536 && stride_row_x == ncols_x / QK_K &&
                stride_col_y == ncols_x / QK8_1 && stride_col_dst == nrows_x &&
                nchannels_x == 1 && nchannels_y == 1 && nchannels_dst == 1 &&
                nsamples_x == 1 && nsamples_dst == 1 &&
                !fusion.gate && !fusion.x_bias && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale &&
                !fusion.shared_up && !fusion.shared_gate && !fusion.shared_dst) {
            const dim3 blocks(((uint32_t) nrows_x + 3) / 4);
            const dim3 threads(warp_size, 4);
            const ggml_cuda_kernel_launch_params launch(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q5_K_head, launch,
                    vx, (const block_q8_1 *) vy, dst, ncols_x, nrows_x, stride_row_x);
            return;
        }
    }
#endif


// [SMALLM] inside the ncols switch: launch with fewer rows per CTA (bit-identical, see ggml_cuda_mmvq_smallm_max_rows)
#define MMVQ_SMALLM_TRY(NC)                                                                                              \
    if constexpr (ggml_cuda_mmvq_smallm_type(type)) {                                                                   \
        const int smallm_r = ggml_cuda_mmvq_smallm_rpb();                                                              \
        const bool smallm_fused = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||   \
                                  fusion.x_scale != nullptr || fusion.gate_scale != nullptr;                             \
        if (table_id == MMVQ_PARAMETERS_GENERIC && nrows_x <= ggml_cuda_mmvq_smallm_max_rows() && !smallm_fused &&     \
                nrows_x % smallm_r == 0) {                                                                             \
            auto smallm_launch = [&](auto r_tag) {                                                                     \
                constexpr int c_r = decltype(r_tag)::value;                                                            \
                std::pair<dim3, dim3> dims = calc_launch_params<type>(NC, nrows_x, nchannels_dst, nsamples_dst,          \
                    warp_size, table_id, false, false, false, c_r);                                                    \
                mul_mat_vec_q_switch_fusion<type, NC, false, false, false, c_r>(vx, vy, ids, fusion, dst, ncols_x,       \
                    nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x,     \
                    stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,            \
                    stride_sample_dst, dims.first, dims.second, 0, nrows_x, stream);                                   \
            };                                                                                                         \
            if (smallm_r == 1) { smallm_launch(std::integral_constant<int, 1>{}); }                                    \
            else { smallm_launch(std::integral_constant<int, 2>{}); }                                                  \
            break;                                                                                                     \
        }                                                                                                              \
    }
    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, nrows_x,
                    stream);
            };

            if (allow_small_k && should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            // QC5: nwarps=1 is the measured-faster launch shape for the speculative-verify
            // widths. Default on, NOT bit-exact vs nwarps=4; GGML_CUDA_QC4_NW1=0 opts out.
            if (table_id == MMVQ_PARAMETERS_GENERIC && ggml_cuda_qc4_nw1()) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
                break;
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            // QC5: nwarps=1 is the measured-faster launch shape for the speculative-verify
            // widths. Default on, NOT bit-exact vs nwarps=4; GGML_CUDA_QC4_NW1=0 opts out.
            if (table_id == MMVQ_PARAMETERS_GENERIC && ggml_cuda_qc4_nw1()) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
                break;
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            // QC5: nwarps=1 is the measured-faster launch shape for the speculative-verify
            // widths. Default on, NOT bit-exact vs nwarps=4; GGML_CUDA_QC4_NW1=0 opts out.
            if (table_id == MMVQ_PARAMETERS_GENERIC && ggml_cuda_qc4_nw1()) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
                break;
            }
            MMVQ_SMALLM_TRY(4)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            MMVQ_SMALLM_TRY(5)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, nrows_x, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
#undef MMVQ_SMALLM_TRY

