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

#else // NVIDIA CUDA

#include "s4g64-prefill.cuh"
#include "s4g64-writer.cuh"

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

    if (s4g64_env_on("GGML_CUDA_S4G64_A16", false)) {
        ggml_cuda_pool_alloc<__half> xf16_buf(ctx.pool(), (size_t) N * K);
        ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) nu * xs_stride);
        s4g64_launch_write_f16(
            (const float *) src1->data, xf16_buf.get(), xs_buf.get(),
            K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, 0ULL, 0, stream);

        const int grid_m = (n_slabs_m + 3) / 4;
        const int wt = (N <= 8) ? 1 : (N <= 16) ? 2 : (N <= 24) ? 3 : 4;
        const int grid_n = (N + wt * 8 - 1) / (wt * 8);
        if (wt == 1)      k_s4g64_w4a16_dense<1><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
        else if (wt == 2) k_s4g64_w4a16_dense<2><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
        else if (wt == 3) k_s4g64_w4a16_dense<3><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);
        else              k_s4g64_w4a16_dense<4><<<dim3(grid_m, grid_n), 128, 0, stream>>>(src0->data, xf16_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 1.0f);

        g_s4g64_fire[2].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), (size_t) N * K);
    ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) nu * xs_stride);
    s4g64_launch_write_a8(
        (const float *) src1->data, xq_buf.get(), xs_buf.get(),
        K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, 0ULL, 0, stream);

    S4g64IdMap dummy_id = {};
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    if (N <= 64) {
        const int grid_m = (n_slabs_m + 3) / 4;
        int split_k = 1;
        const int sk_ov = s4g64_env_int("GGML_CUDA_S4G64_SPLITK", -1);
        if (sk_ov >= 1) {
            split_k = std::min(std::min(sk_ov, 8), std::max(1, nu));
        } else if (sk_ov != 0 && nu >= 8 && grid_m < 2 * nsm) {
            const int target = 2 * nsm;
            split_k = (target + grid_m - 1) / grid_m;
            split_k = std::min(split_k, std::min(8, std::max(1, nu / 4)));
            if (split_k < 1) split_k = 1;
        }
        if (split_k > nu) split_k = std::max(1, nu);

        ggml_cuda_pool_alloc<float> y_part;
        float * y_target = (float *) dst->data;
        const int64_t y_part_stride = (int64_t) N * M;
        if (split_k > 1) {
            y_part.alloc(ctx.pool(), (size_t) split_k * (size_t) y_part_stride);
            y_target = y_part.get();
        }

        if (N <= 8) {
            k_s4g64_w4a8_decode<64, 1, false><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
        } else if (N <= 16) {
            k_s4g64_w4a8_decode<64, 2, false><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
        } else if (N <= 24) {
            k_s4g64_w4a8_decode<64, 3, false><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
        } else if (N <= 32) {
            k_s4g64_w4a8_decode<64, 4, false><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
        } else {
            k_s4g64_w4a8_decode_64x64<false><<<dim3(grid_m, split_k), 128, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), y_target, M, K, N, xs_stride, split_k, 0, y_part_stride, dummy_id, 1.0f);
        }

        if (split_k > 1) {
            const size_t total_f4 = ((size_t) N * M) >> 2; // M % 16 == 0 -> exact multiple of 4
            k_s4g64_splitk_reduce<<<(unsigned) ((total_f4 + 255) / 256), 256, 0, stream>>>(
                y_part.get(), (float *) dst->data, total_f4, split_k);
        }
    } else if (N < 128) {
        const int grid_m = (n_slabs_m + 7) / 8;
        const int grid_n = (N + 63) / 64;
        k_s4g64_w4a8_prefill<64, 3, false><<<dim3(grid_m, grid_n), 256, 0, stream>>>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 0, dummy_id, 1.0f);
    } else {
        const int grid_m = (n_slabs_m + 7) / 8;
        const int grid_n = (N + 127) / 128;
        k_s4g64_w4a8_prefill<128, 2, false><<<dim3(grid_m, grid_n), 256, 0, stream>>>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, N, xs_stride, 0, dummy_id, 1.0f);
    }

    g_s4g64_fire[0].fetch_add(1, std::memory_order_relaxed);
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

    const int n_routes  = n_ids * n_tok;
    const int act_cols  = ne11 * n_tok;
    const int nu        = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int xs_stride = (act_cols + 3) & ~3;

    const int avg_per_exp = std::max(1, n_routes / std::max(1, n_exp));
    const int bn = (avg_per_exp <= 8) ? 8 : (avg_per_exp <= 16) ? 16 : (avg_per_exp <= 32) ? 32 : (avg_per_exp < 96) ? 64 : 128;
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

    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    s4g64_launch_write_a8(
        (const float *) src1->data, xq_buf.get(), xs_buf.get(),
        K, ne11, n_tok, act_cols, xs_stride, s11, s12, s13, 0ULL, 0, stream);

    const int64_t y_nb1_f32 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_nb2_f32 = (int64_t) (dst->nb[2] / sizeof(float));
    const size_t  id_smem   = (size_t) (2 * n_exp + 3) * sizeof(int);
    k_s4g64_ids_helper<<<1, 256, id_smem, stream>>>(
        (const char *) ids->data, ids->nb[0], ids->nb[1],
        n_ids, n_tok, ne11, n_exp, bn, y_nb1_f32, y_nb2_f32, idmap);

    if (bn == 8) {
        if (M <= 1024) {
            k_s4g64_w4a8_decode<16, 1, true><<<dim3(n_slabs_m, max_tiles, 1), 32, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, 1.0f);
        } else {
            k_s4g64_w4a8_decode<32, 1, true><<<dim3((n_slabs_m + 1) / 2, max_tiles, 1), 64, 0, stream>>>(
                src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
                M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, 1.0f);
        }
    } else if (bn == 16) {
        k_s4g64_w4a8_decode<32, 2, true><<<dim3((n_slabs_m + 1) / 2, max_tiles, 1), 64, 0, stream>>>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, 1.0f);
    } else if (bn == 32) {
        k_s4g64_w4a8_decode<32, 4, true><<<dim3((n_slabs_m + 1) / 2, max_tiles, 1), 64, 0, stream>>>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, 1, (int64_t) src0->nb[2], 0, idmap, 1.0f);
    } else if (bn == 64) {
        k_s4g64_w4a8_prefill<64, 3, true><<<dim3((n_slabs_m + 7) / 8, max_tiles), 256, 0, stream>>>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, (int64_t) src0->nb[2], idmap, 1.0f);
    } else {
        k_s4g64_w4a8_prefill<128, 2, true><<<dim3((n_slabs_m + 7) / 8, max_tiles), 256, 0, stream>>>(
            src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, (int64_t) src0->nb[2], idmap, 1.0f);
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
