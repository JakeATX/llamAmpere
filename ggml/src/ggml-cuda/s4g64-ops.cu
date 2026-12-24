#include "s4g64.cuh"
#include "common.cuh"
#include "ggml-s4g64-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace {

static std::atomic<uint64_t> g_s4g64_fire[3] = { {0}, {0}, {0} }; // 0=dense_w4a8, 1=moe_w4a8, 2=dense_w4a16

static inline bool s4g64_env_on(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (!v || !*v) return default_on;
    return std::atoi(v) != 0;
}

static inline int s4g64_env_int(const char * name, int def) {
    const char * v = std::getenv(name);
    if (!v || !*v) return def;
    return std::atoi(v);
}

} // namespace

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_s4g64_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_op_mul_mat_s4g64(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_S4G64 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_id_s4g64(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_S4G64 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_s4g64_id_needs_sync(int, enum ggml_type) {
    return false;
}

bool ggml_cuda_s4g64_glu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

#else // NVIDIA CUDA

#include "s4g64-prefill.cuh"
#include "s4g64-writer.cuh"
#include "s4g64-verify-ldg.cuh"

namespace {

template <bool USE_ID>
static inline void s4g64_launch_gemv_t1_inline(
        const void *  w_data,
        const float * src1,
        float *       y_out,
        int           M,
        int           K,
        int           ne11,
        int           n_exp,
        int64_t       s11,
        int64_t       exp_w_stride_bytes,
        const char *  ids_data,
        int64_t       ids_nb0,
        int64_t       y_nb1_f32,
        int           n_slabs_m,
        int           grid_y,
        int           nw,
        bool          l2_ef,
        cudaStream_t  stream) {
    const size_t smem = s4g64_inline_smem_bytes(nw, K);
    const dim3   grid(n_slabs_m, grid_y);
    if (nw == 8) {
        if (l2_ef) {
            k_s4g64_gemv_t1_inline<8, USE_ID, true><<<grid, 256, smem, stream>>>(
                w_data, src1, y_out, M, K, ne11, n_exp, s11, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, 0ULL, 0, 1.0f);
        } else {
            k_s4g64_gemv_t1_inline<8, USE_ID, false><<<grid, 256, smem, stream>>>(
                w_data, src1, y_out, M, K, ne11, n_exp, s11, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, 0ULL, 0, 1.0f);
        }
    } else {
        if (l2_ef) {
            k_s4g64_gemv_t1_inline<4, USE_ID, true><<<grid, 128, smem, stream>>>(
                w_data, src1, y_out, M, K, ne11, n_exp, s11, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, 0ULL, 0, 1.0f);
        } else {
            k_s4g64_gemv_t1_inline<4, USE_ID, false><<<grid, 128, smem, stream>>>(
                w_data, src1, y_out, M, K, ne11, n_exp, s11, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, 0ULL, 0, 1.0f);
        }
    }
}

template <int NT, int MODE>
static inline void s4g64_launch_gemv_dp4a(
        const void *   w_data,
        const int8_t * x_q,
        const float *  xs,
        float *        y_out,
        int            M,
        int            K,
        int            ne11,
        int            n_exp,
        int            xs_stride,
        int64_t        exp_w_stride_bytes,
        const char *   ids_data,
        int64_t        ids_nb0,
        int64_t        y_nb1_f32,
        S4g64IdMap     idmap,
        int            n_slabs_m,
        int            grid_y,
        int            nw,
        bool           l2_ef,
        cudaStream_t   stream) {
    const dim3 grid(n_slabs_m, grid_y);
    if (nw == 8) {
        if (l2_ef) {
            k_s4g64_gemv_dp4a<8, NT, MODE, true><<<grid, 256, 0, stream>>>(
                w_data, x_q, xs, y_out, M, K, ne11, n_exp, xs_stride, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, idmap, 1.0f);
        } else {
            k_s4g64_gemv_dp4a<8, NT, MODE, false><<<grid, 256, 0, stream>>>(
                w_data, x_q, xs, y_out, M, K, ne11, n_exp, xs_stride, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, idmap, 1.0f);
        }
    } else {
        if (l2_ef) {
            k_s4g64_gemv_dp4a<4, NT, MODE, true><<<grid, 128, 0, stream>>>(
                w_data, x_q, xs, y_out, M, K, ne11, n_exp, xs_stride, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, idmap, 1.0f);
        } else {
            k_s4g64_gemv_dp4a<4, NT, MODE, false><<<grid, 128, 0, stream>>>(
                w_data, x_q, xs, y_out, M, K, ne11, n_exp, xs_stride, exp_w_stride_bytes,
                ids_data, ids_nb0, y_nb1_f32, idmap, 1.0f);
        }
    }
}

template <int BM, int WT, bool USE_ID>
static inline void s4g64_launch_w4a8_decode(
        dim3           grid,
        const void *   w_data,
        const int8_t * x_q,
        const float *  xs,
        float *        y_out,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int            split_k,
        int64_t        exp_w_stride_bytes,
        int64_t        y_part_stride,
        S4g64IdMap     idmap,
        bool           l2_ef,
        cudaStream_t   stream) {
    constexpr int BLOCK = 32 * (BM / 16);
    if (l2_ef) {
        k_s4g64_w4a8_decode<BM, WT, USE_ID, true><<<grid, BLOCK, 0, stream>>>(
            w_data, x_q, xs, y_out, M, K, N, xs_stride, split_k, exp_w_stride_bytes, y_part_stride, idmap, 1.0f);
    } else {
        k_s4g64_w4a8_decode<BM, WT, USE_ID, false><<<grid, BLOCK, 0, stream>>>(
            w_data, x_q, xs, y_out, M, K, N, xs_stride, split_k, exp_w_stride_bytes, y_part_stride, idmap, 1.0f);
    }
}

template <int BN, int STAGES, bool USE_ID, bool DEEP = false>
static inline void s4g64_launch_w4a8_prefill(
        dim3           grid,
        const void *   w_data,
        const int8_t * x_q,
        const float *  xs,
        float *        y_out,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int64_t        exp_w_stride_bytes,
        S4g64IdMap     idmap,
        int            swizzle_group_m,
        bool           l2_ef,
        cudaStream_t   stream) {
    if (l2_ef) {
        k_s4g64_w4a8_prefill<BN, STAGES, USE_ID, true, DEEP><<<grid, 256, 0, stream>>>(
            w_data, x_q, xs, y_out, M, K, N, xs_stride, exp_w_stride_bytes, idmap, 1.0f, swizzle_group_m);
    } else {
        k_s4g64_w4a8_prefill<BN, STAGES, USE_ID, false, DEEP><<<grid, 256, 0, stream>>>(
            w_data, x_q, xs, y_out, M, K, N, xs_stride, exp_w_stride_bytes, idmap, 1.0f, swizzle_group_m);
    }
}

} // namespace

bool ggml_cuda_s4g64_supported(const ggml_tensor * op, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a->type != GGML_TYPE_S4G64 || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->nb[0] != ggml_element_size(a) || b->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    if (a->ne[0] <= 0 || (a->ne[0] % S4G64_SPAN) != 0 ||
        a->ne[1] <= 0 || (a->ne[1] % S4G64_SLAB_ROWS) != 0 ||
        a->ne[3] != 1) {
        return false;
    }
    if (a->nb[1] != ggml_row_size(GGML_TYPE_S4G64, a->ne[0])) {
        return false;
    }
    if (b->ne[0] != a->ne[0] || op->ne[0] != a->ne[1]) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return a->ne[2] == 1 && b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        const bool a_rows_dense = a->ne[3] == 1 &&
            a->nb[2] >= a->nb[1] * (size_t) a->ne[1] && (a->nb[2] % 16) == 0 &&
            a->nb[3] == a->nb[2] * (size_t) a->ne[2];
        return op->src[3] == nullptr && a_rows_dense && ids != nullptr && ids->type == GGML_TYPE_I32 &&
               a->ne[2] <= 4096 && b->ne[3] == 1 && b->ne[2] == ids->ne[1] &&
               (b->ne[1] >= 1 && (ids->ne[0] % b->ne[1]) == 0) &&
               op->ne[1] == ids->ne[0] && op->ne[2] == ids->ne[1];
    }
    return false;
}

bool ggml_cuda_s4g64_id_needs_sync(int cc, enum ggml_type type) {
    (void) cc;
    (void) type;
    return false;
}

void ggml_cuda_op_mul_mat_s4g64(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    const int N = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const int nu = K >> 6;
    const int xs_stride = (N + 3) & ~3;
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);
    const int n_slabs_m = (M + 15) >> 4;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    const bool evict_first_on = s4g64_env_on("GGML_CUDA_S4G64_EVICT_FIRST", true);
    const bool gemv_dp4a_on   = s4g64_env_on("GGML_CUDA_S4G64_GEMV_DP4A", true);
    const int  inline_t1_mode = s4g64_env_int("GGML_CUDA_S4G64_INLINE_T1", 1);
    const bool pf_deep_on     = s4g64_env_on("GGML_CUDA_S4G64_PF_DEEP", true);
    const bool l2_swizzle_on  = s4g64_env_on("GGML_CUDA_S4G64_L2_SWIZZLE", true);
    const int  sk_ov          = s4g64_env_int("GGML_CUDA_S4G64_SPLITK", -1);

    if (s4g64_env_on("GGML_CUDA_S4G64_A16", false)) {
        ggml_cuda_pool_alloc<__half> xf16_buf(ctx.pool(), (size_t) N * K);
        ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) nu * xs_stride);
        s4g64_launch_write_f16(
            (const float *) src1->data, xf16_buf.get(), xs_buf.get(),
            K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, 0ULL, 0, stream);

        const int grid_m = (n_slabs_m + 3) / 4;
        const int wt = (N <= 8) ? 1 : (N <= 16) ? 2 : (N <= 24) ? 3 : 4;
        const int grid_n = (N + wt * 8 - 1) / (wt * 8);
        const bool a16_ef = evict_first_on && (grid_n == 1);
        if (a16_ef) {
            if (wt == 1)      k_s4g64_w4a16_dense<1, true><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
            else if (wt == 2) k_s4g64_w4a16_dense<2, true><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
            else if (wt == 3) k_s4g64_w4a16_dense<3, true><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
            else              k_s4g64_w4a16_dense<4, true><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
        } else {
            if (wt == 1)      k_s4g64_w4a16_dense<1, false><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
            else if (wt == 2) k_s4g64_w4a16_dense<2, false><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
            else if (wt == 3) k_s4g64_w4a16_dense<3, false><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
            else              k_s4g64_w4a16_dense<4, false><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
        }

        g_s4g64_fire[2].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    S4g64IdMap dummy_id = {};

    // Fast direct dp4a GEMV for T = 1..4 (eliminates 50..87.5% IMMA BN=8 waste & 2-kernel Split-K)
    if (N <= 4 && gemv_dp4a_on && sk_ov <= 1) {
        const int nw = (nu >= 16 && n_slabs_m < 8 * nsm) ? 8 : 4;
        const bool use_inline = (N == 1) && (K <= S4G64_INLINE_MAX_K) &&
            (inline_t1_mode >= 2 || (inline_t1_mode == 1 && (int64_t) n_slabs_m * (int64_t) nu <= 8192));
        if (use_inline) {
            s4g64_launch_gemv_t1_inline<false>(
                src0->data, (const float *) src1->data, (float *) dst->data,
                M, K, 1, 1, s11, 0, nullptr, 0, 0, n_slabs_m, 1, nw, evict_first_on, stream);
            g_s4g64_fire[0].fetch_add(1, std::memory_order_relaxed);
            return;
        }

        ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), (size_t) N * K);
        ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) nu * xs_stride);
        s4g64_launch_write_a8(
            (const float *) src1->data, xq_buf.get(), xs_buf.get(),
            K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, 0ULL, 0, stream);

        if (N == 1) {
            s4g64_launch_gemv_dp4a<1, 0>(src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy_id, n_slabs_m, 1, nw, evict_first_on, stream);
        } else if (N == 2) {
            s4g64_launch_gemv_dp4a<2, 0>(src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy_id, n_slabs_m, 1, nw, evict_first_on, stream);
        } else if (N == 3) {
            s4g64_launch_gemv_dp4a<3, 0>(src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy_id, n_slabs_m, 1, nw, evict_first_on, stream);
        } else {
            s4g64_launch_gemv_dp4a<4, 0>(src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, 1, 1, xs_stride, 0, nullptr, 0, 0, dummy_id, n_slabs_m, 1, nw, evict_first_on, stream);
        }

        g_s4g64_fire[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    int8_t * xq_ptr = nullptr;
    float  * xs_ptr = nullptr;
    bool     shared_hit = false;
    if (N <= 64) {
        const size_t xs_off = GGML_PAD((size_t) N * K, 256);
        char * sh = ggml_cuda_s4g64_act_share(ctx, src1, K, N, xs_off + (size_t) nu * xs_stride * sizeof(float), shared_hit);
        if (sh != nullptr) {
            xq_ptr = (int8_t *) sh;
            xs_ptr = (float *) (sh + xs_off);
        }
    }
    ggml_cuda_pool_alloc<int8_t> xq_buf;
    ggml_cuda_pool_alloc<float>  xs_buf;
    if (xq_ptr == nullptr) {
        xq_ptr = xq_buf.alloc(ctx.pool(), (size_t) N * K);
        xs_ptr = xs_buf.alloc(ctx.pool(), (size_t) nu * xs_stride);
    }
    if (!shared_hit) {
        s4g64_launch_write_a8(
            (const float *) src1->data, xq_ptr, xs_ptr,
            K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, 0ULL, 0, stream);
    }

    // Speculative verify widths: LDG-streaming warp-split-K kernel (no SMEM ring, no split-K launch).
    if (N <= 16 && sk_ov <= 0 && ggml_cuda_s4g64_vldg_enabled() &&
            ggml_cuda_s4g64_vldg_try(src0->data, xq_ptr, xs_ptr, (float *) dst->data,
                                     M, K, N, xs_stride, nsm, stream)) {
        g_s4g64_fire[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (N <= 64) {
        const int grid_m  = (n_slabs_m + 3) / 4;
        const int split_k = s4g64_choose_split_k(nu, grid_m, nsm, sk_ov);

        ggml_cuda_pool_alloc<float> y_part;
        float * y_target = (float *) dst->data;
        const int64_t y_part_stride = (int64_t) N * M;
        if (split_k > 1) {
            y_part.alloc(ctx.pool(), (size_t) split_k * (size_t) y_part_stride);
            y_target = y_part.get();
        }

        if (N <= 8) {
            s4g64_launch_w4a8_decode<64, 1, false>(dim3(grid_m, split_k), src0->data, xq_ptr, xs_ptr, y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, evict_first_on, stream);
        } else if (N <= 16) {
            s4g64_launch_w4a8_decode<64, 2, false>(dim3(grid_m, split_k), src0->data, xq_ptr, xs_ptr, y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, evict_first_on, stream);
        } else if (N <= 24) {
            s4g64_launch_w4a8_decode<64, 3, false>(dim3(grid_m, split_k), src0->data, xq_ptr, xs_ptr, y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, evict_first_on, stream);
        } else if (N <= 32) {
            s4g64_launch_w4a8_decode<64, 4, false>(dim3(grid_m, split_k), src0->data, xq_ptr, xs_ptr, y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, evict_first_on, stream);
        } else {
            if (evict_first_on) {
                k_s4g64_w4a8_decode_64x64<false, true><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                    src0->data, xq_ptr, xs_ptr, y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
            } else {
                k_s4g64_w4a8_decode_64x64<false, false><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                    src0->data, xq_ptr, xs_ptr, y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
            }
        }

        if (split_k > 1) {
            const size_t total_f4 = ((size_t) N * M) >> 2; // M % 16 == 0 -> exact multiple of 4
            k_s4g64_splitk_reduce<<<(unsigned) ((total_f4 + 255) / 256), 256, 0, stream>>>(
                y_part.get(), (float *) dst->data, total_f4, split_k);
        }
    } else if (N < 128) {
        const int grid_m = (n_slabs_m + 7) / 8;
        const int grid_n = (N + 63) / 64;
        const int swizzle_gm = l2_swizzle_on
            ? s4g64_l2_swizzle_group_m(grid_m, grid_n, 8LL * nu * S4G64_UNIT_BYTES, 64LL * K + 64LL * nu * 4LL, nsm)
            : 0;
        const bool pf_ef = evict_first_on && (grid_n == 1);
        if (pf_deep_on) {
            s4g64_launch_w4a8_prefill<64, 5, false, true>(
                dim3(grid_m, grid_n), src0->data, xq_ptr, xs_ptr, (float *) dst->data,
                M, K, N, xs_stride, 0, dummy_id, swizzle_gm, pf_ef, stream);
        } else {
            s4g64_launch_w4a8_prefill<64, 3, false, false>(
                dim3(grid_m, grid_n), src0->data, xq_ptr, xs_ptr, (float *) dst->data,
                M, K, N, xs_stride, 0, dummy_id, swizzle_gm, pf_ef, stream);
        }
    } else {
        const int grid_m = (n_slabs_m + 7) / 8;
        const int grid_n = (N + 127) / 128;
        const int swizzle_gm = l2_swizzle_on
            ? s4g64_l2_swizzle_group_m(grid_m, grid_n, 8LL * nu * S4G64_UNIT_BYTES, 128LL * K + 128LL * nu * 4LL, nsm)
            : 0;
        const bool pf_ef = evict_first_on && (grid_n == 1);
        if (pf_deep_on) {
            s4g64_launch_w4a8_prefill<128, 3, false, true>(
                dim3(grid_m, grid_n), src0->data, xq_ptr, xs_ptr, (float *) dst->data,
                M, K, N, xs_stride, 0, dummy_id, swizzle_gm, pf_ef, stream);
        } else {
            s4g64_launch_w4a8_prefill<128, 2, false, false>(
                dim3(grid_m, grid_n), src0->data, xq_ptr, xs_ptr, (float *) dst->data,
                M, K, N, xs_stride, 0, dummy_id, swizzle_gm, pf_ef, stream);
        }
    }

    g_s4g64_fire[0].fetch_add(1, std::memory_order_relaxed);
}

// [W3-S4GLU] gate = MUL_MAT(w_gate, x), up = MUL_MAT(w_up, x), glu = silu(gate) * up, all dense S4G64 on the VLDG path.
// Same A8 writer / ACT_SHARE handling as ggml_cuda_op_mul_mat_s4g64, then one fused launch writes glu (gate/up never land).
bool ggml_cuda_s4g64_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * src1 = gate->src[1];
    if (wg->type != GGML_TYPE_S4G64 || wu->type != GGML_TYPE_S4G64 || up->src[1] != src1 || src1->type != GGML_TYPE_F32 ||
            glu->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            wg->ne[0] != wu->ne[0] || wg->ne[1] != wu->ne[1] || wg->ne[2] != 1 || wg->ne[3] != 1 || wu->ne[2] != 1 || wu->ne[3] != 1 ||
            !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(glu) || src1->nb[0] != sizeof(float)) {
        return false;
    }
    const int M = (int) wg->ne[1];
    const int K = (int) wg->ne[0];
    const int N = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    // only the widths the unfused products would also run on VLDG (N <= 4 takes the dp4a GEMV)
    if (N < 5 || N > 16 || glu->ne[0] != M || ggml_nrows(glu) != N || (M & 15) != 0 || (K & 63) != 0 ||
            s4g64_env_int("GGML_CUDA_S4G64_SPLITK", -1) > 0 || s4g64_env_on("GGML_CUDA_S4G64_A16", false) ||
            !ggml_cuda_s4g64_vldg_enabled() || !ggml_cuda_s4g64_vldg_glu_covered(M, K, N, ggml_cuda_info().devices[ctx.device].nsm)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int nu        = K >> 6;
    const int xs_stride = (N + 3) & ~3;
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    int8_t * xq_ptr = nullptr;
    float  * xs_ptr = nullptr;
    bool shared_hit = false;
    const size_t xs_off = GGML_PAD((size_t) N * K, 256);
    ggml_cuda_s4g64_act_share_allow(src1);
    char * sh = ggml_cuda_s4g64_act_share(ctx, src1, K, N, xs_off + (size_t) nu * xs_stride * sizeof(float), shared_hit);
    ggml_cuda_s4g64_act_share_allow(nullptr);
    if (sh != nullptr) {
        xq_ptr = (int8_t *) sh;
        xs_ptr = (float *) (sh + xs_off);
    }
    ggml_cuda_pool_alloc<int8_t> xq_buf;
    ggml_cuda_pool_alloc<float>  xs_buf;
    if (xq_ptr == nullptr) {
        xq_ptr = xq_buf.alloc(ctx.pool(), (size_t) N * K);
        xs_ptr = xs_buf.alloc(ctx.pool(), (size_t) nu * xs_stride);
    }
    if (!shared_hit) {
        s4g64_launch_write_a8(
            (const float *) src1->data, xq_ptr, xs_ptr,
            K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, 0ULL, 0, stream);
    }
    const int64_t y_stride = glu->nb[1] / (int64_t) sizeof(float);
    if (!ggml_cuda_s4g64_vldg_glu_try(wg->data, wu->data, xq_ptr, xs_ptr, (float *) glu->data, y_stride,
                                      M, K, N, xs_stride, nsm, stream)) {
        GGML_ABORT("s4g64 GLU: launch shape not covered after ggml_cuda_s4g64_vldg_glu_covered");
    }
    g_s4g64_fire[0].fetch_add(2, std::memory_order_relaxed);
    return true;
}

void ggml_cuda_op_mul_mat_id_s4g64(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int K     = (int) src0->ne[0];
    const int M     = (int) src0->ne[1];
    const int n_exp = (int) src0->ne[2];
    const int n_ids = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int ne11  = (int) src1->ne[1];
    if (K <= 0 || M <= 0 || n_exp <= 0 || n_ids <= 0 || n_tok <= 0 || ne11 <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const int n_routes  = n_ids * n_tok;
    const int act_cols  = ne11 * n_tok;
    const int nu        = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int xs_stride = (act_cols + 3) & ~3;
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;

    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);
    const int64_t y_nb1_f32 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_nb2_f32 = (int64_t) (dst->nb[2] / sizeof(float));

    const bool evict_first_on = s4g64_env_on("GGML_CUDA_S4G64_EVICT_FIRST", true);
    const bool gemv_dp4a_on   = s4g64_env_on("GGML_CUDA_S4G64_GEMV_DP4A", true);
    const int  inline_t1_mode = s4g64_env_int("GGML_CUDA_S4G64_INLINE_T1", 1);
    const bool pf_deep_on     = s4g64_env_on("GGML_CUDA_S4G64_PF_DEEP", true);

    // T=1 MoE fast path: skip k_s4g64_ids_helper completely (direct ids[blockIdx.y]),
    // direct dp4a GEMV with 4/8-warp in-CTA K-split, and single-launch inline D*H64 for small/mid slabs*nu.
    if (n_tok == 1 && gemv_dp4a_on) {
        const int total_ctas = n_slabs_m * n_ids;
        const int nw = (nu >= 16 && total_ctas < 8 * nsm) ? 8 : 4;
        const bool use_inline = (K <= S4G64_INLINE_MAX_K) &&
            (inline_t1_mode >= 2 || (inline_t1_mode == 1 && (int64_t) n_slabs_m * (int64_t) nu <= 8192));
        if (use_inline) {
            s4g64_launch_gemv_t1_inline<true>(
                src0->data, (const float *) src1->data, (float *) dst->data,
                M, K, ne11, n_exp, s11, (int64_t) src0->nb[2],
                (const char *) ids->data, (int64_t) ids->nb[0], y_nb1_f32,
                n_slabs_m, n_ids, nw, evict_first_on, stream);
        } else {
            S4g64IdMap dummy_id = {};
            ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), (size_t) act_cols * K);
            ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) nu * xs_stride);
            s4g64_launch_write_a8(
                (const float *) src1->data, xq_buf.get(), xs_buf.get(),
                K, ne11, n_tok, act_cols, xs_stride, s11, s12, s13, 0ULL, 0, stream);
            s4g64_launch_gemv_dp4a<1, 1>(
                src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, ne11, n_exp, xs_stride, (int64_t) src0->nb[2],
                (const char *) ids->data, (int64_t) ids->nb[0], y_nb1_f32,
                dummy_id, n_slabs_m, n_ids, nw, evict_first_on, stream);
        }
        g_s4g64_fire[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int avg_per_exp = std::max(1, n_routes / std::max(1, n_exp));
    const int bn = (gemv_dp4a_on && n_tok <= 4 && avg_per_exp <= 4)
        ? 4
        : (avg_per_exp <= 8) ? 8 : (avg_per_exp <= 16) ? 16 : (avg_per_exp <= 32) ? 32 : (avg_per_exp < 96) ? 64 : 128;
    const int max_tiles = std::min(n_routes, n_exp + 2 + n_routes / bn);

    ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), (size_t) act_cols * K);
    ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) nu * xs_stride);
    ggml_cuda_pool_alloc<int>    id_buf(ctx.pool(), s4g64_idmap_ints(max_tiles, n_routes));

    S4g64IdMap idmap;
    int * p = id_buf.get();
    idmap.hdr      = p; p += 2;
    idmap.tile_exp = p; p += max_tiles;
    idmap.tile_off = p; p += max_tiles;
    idmap.tile_cnt = p; p += max_tiles;
    idmap.pair_act = p; p += n_routes;
    uintptr_t p_addr = (uintptr_t) p;
    p_addr = (p_addr + 7u) & ~((uintptr_t) 7u);
    idmap.pair_y   = (int64_t *) p_addr;

    s4g64_launch_write_a8(
        (const float *) src1->data, xq_buf.get(), xs_buf.get(),
        K, ne11, n_tok, act_cols, xs_stride, s11, s12, s13, 0ULL, 0, stream);

    if (n_routes <= 256) {
        k_s4g64_ids_helper_small<<<1, 256, 0, stream>>>(
            (const char *) ids->data, ids->nb[0], ids->nb[1],
            n_ids, n_tok, ne11, n_exp, bn, y_nb1_f32, y_nb2_f32, idmap);
    } else {
        const size_t id_smem = (size_t) (2 * n_exp + 2) * sizeof(int);
        k_s4g64_ids_helper<<<1, 256, id_smem, stream>>>(
            (const char *) ids->data, ids->nb[0], ids->nb[1],
            n_ids, n_tok, ne11, n_exp, bn, y_nb1_f32, y_nb2_f32, idmap);
    }

    if (bn == 4) {
        const int nw = (nu >= 16 && n_slabs_m * max_tiles < 8 * nsm) ? 8 : 4;
        s4g64_launch_gemv_dp4a<4, 2>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, ne11, n_exp, xs_stride, (int64_t) src0->nb[2],
            nullptr, 0, y_nb1_f32, idmap, n_slabs_m, max_tiles, nw, evict_first_on, stream);
    } else if (bn == 8) {
        if (M <= 1024) {
            s4g64_launch_w4a8_decode<16, 1, true>(
                dim3(n_slabs_m, max_tiles, 1), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, evict_first_on, stream);
        } else {
            s4g64_launch_w4a8_decode<32, 1, true>(
                dim3((n_slabs_m + 1) / 2, max_tiles, 1), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, evict_first_on, stream);
        }
    } else if (bn == 16) {
        s4g64_launch_w4a8_decode<32, 2, true>(
            dim3((n_slabs_m + 1) / 2, max_tiles, 1), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, evict_first_on, stream);
    } else if (bn == 32) {
        s4g64_launch_w4a8_decode<32, 4, true>(
            dim3((n_slabs_m + 1) / 2, max_tiles, 1), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, evict_first_on, stream);
    } else if (bn == 64) {
        const bool pf_ef = evict_first_on && (avg_per_exp <= 64);
        if (pf_deep_on) {
            s4g64_launch_w4a8_prefill<64, 5, true, true>(
                dim3((n_slabs_m + 7) / 8, max_tiles), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, (int64_t) src0->nb[2], idmap, 0, pf_ef, stream);
        } else {
            s4g64_launch_w4a8_prefill<64, 3, true, false>(
                dim3((n_slabs_m + 7) / 8, max_tiles), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, (int64_t) src0->nb[2], idmap, 0, pf_ef, stream);
        }
    } else {
        const bool pf_ef = evict_first_on && (avg_per_exp <= 128);
        if (pf_deep_on) {
            s4g64_launch_w4a8_prefill<128, 3, true, true>(
                dim3((n_slabs_m + 7) / 8, max_tiles), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, (int64_t) src0->nb[2], idmap, 0, pf_ef, stream);
        } else {
            s4g64_launch_w4a8_prefill<128, 2, true, false>(
                dim3((n_slabs_m + 7) / 8, max_tiles), src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, (int64_t) src0->nb[2], idmap, 0, pf_ef, stream);
        }
    }

    g_s4g64_fire[1].fetch_add(1, std::memory_order_relaxed);
}

#endif // NVIDIA CUDA

uint64_t ggml_cuda_s4g64_fire_count(int which) {
    if (which < 0 || which >= 3) return 0;
    return g_s4g64_fire[which].load(std::memory_order_relaxed);
}

void ggml_cuda_s4g64_reset_fire_count(void) {
    for (int i = 0; i < 3; ++i) {
        g_s4g64_fire[i].store(0, std::memory_order_relaxed);
    }
}
