// =================================================================================================
// Dispatch for GGML_TYPE_AIT175V (138), AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137)
//   - Dense MUL_MAT (any N >= 1, chunked by 16 for prefill / KLD scoring)
//   - Fused, CUDA-graph-safe 3D MoE MUL_MAT_ID (0 D2H syncs, 0 stream syncs)
//   - Ampere+ (SM >= 8.0) check; zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-igemm.cuh"
#include "aitvl-mmid-igemm.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"
#include "aitvl-verify-3stage.cuh"

#include <cstdint>

bool ggml_cuda_aitvl_supported(const ggml_tensor * op, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!op || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (!src0 || !src1 || !ggml_is_aitvl(src0->type)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    if (K <= 0 || M <= 0 || (K % 256) != 0 || (M % AITVL_SLAB_ROWS) != 0) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[0] == K;
    }
    const ggml_tensor * ids = op->src[2];
    return ids != nullptr && ids->type == GGML_TYPE_I32 && src0->ne[3] == 1 && src1->ne[0] == K;
}

bool ggml_cuda_aitvl_id_needs_sync(int cc, enum ggml_type type) {
    (void) cc;
    (void) type;
    return false; // Fused device-ID MUL_MAT_ID kernels are 100% CUDA-graph-safe (0 D2H syncs).
}

size_t ggml_cuda_aitvl_scratch_bytes(enum ggml_type type, int64_t N, int64_t K) {
    const int64_t n_h256 = K >> 8;
    const size_t n_pad = (size_t) ((N + 15) & ~int64_t(15));
    const size_t xq_mult = (type == GGML_TYPE_AIT25V || type == GGML_TYPE_AIT25V2) ? 2u : 1u;
    const size_t xq_b = aitvl_pc::align256(n_pad * (size_t) K * xq_mult);
    const size_t xd_b = aitvl_pc::align256(n_pad * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(xq_b > 0 && xd_b > 0);
    return xq_b + 2u * xd_b;
}

size_t ggml_cuda_aitvl_mm_scratch_bytes(enum ggml_type type, int64_t M, int64_t N, int64_t K) {
    const size_t base = ggml_cuda_aitvl_scratch_bytes(type, N, K) + aitvl_sk::partials_reserve_bytes(M, N, K);
    if (ggml_cuda_aitvl_igemm_enabled() && N >= ggml_cuda_aitvl_igemm_min_n()) {
        const size_t ig = ggml_cuda_aitvl_igemm_scratch_bytes(M, N, K);
        return ig > base ? ig : base;
    }
    return base;
}

void ggml_cuda_aitvl_mul_mat_f32_ex(
        enum ggml_type type,
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    if (ggml_cuda_aitvl_igemm_mul_mat_f32(type, W, X, Y, M, N, K, ldy, scratch, scratch_bytes, /*respect_env=*/true, stream)) {
        return;
    }
    if (ggml_cuda_aitvl_v3s_try_mul_mat_f32(type, W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream)) {
        return;
    }
    switch (type) {
        case GGML_TYPE_AIT175V: ggml_cuda_ait175v_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT2V:   ggml_cuda_ait2v_mul_mat_f32_ex  (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT25V:  ggml_cuda_ait25v_mul_mat_f32_ex (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT3V:   ggml_cuda_ait3v_mul_mat_f32_ex  (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT35V:  ggml_cuda_ait35v_mul_mat_f32_ex (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT3V2:  ggml_cuda_ait3v2_mul_mat_f32_ex (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT35V2: ggml_cuda_ait35v2_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT25V2: ggml_cuda_ait25v2_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT1V_T2B: ggml_cuda_ait1v_t2b_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, cache_key, stream); break;
        case GGML_TYPE_AIT1V:     GGML_ABORT("legacy AIT1V (type 144) layout is incompatible with v0.9.6.5+ TRI-2B; re-encode this file as AIT1V_T2B (type 145)");
        default: GGML_ABORT("unsupported AITVL type");
    }
}

void ggml_cuda_aitvl_mul_mat_f32(
        enum ggml_type type,
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_aitvl_mul_mat_f32_ex(type, W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_aitvl_mul_mat_id_f32_ex(
        enum ggml_type type,
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    if (ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
            type, W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
            ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream)) {
        return;
    }
    switch (type) {
        case GGML_TYPE_AIT175V:
            ggml_cuda_ait175v_mul_mat_id_f32_ex(W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT2V:
            ggml_cuda_ait2v_mul_mat_id_f32_ex  (W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT25V:
            ggml_cuda_ait25v_mul_mat_id_f32_ex (W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT3V:
            ggml_cuda_ait3v_mul_mat_id_f32_ex  (W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT35V:
            ggml_cuda_ait35v_mul_mat_id_f32_ex (W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT3V2:
            ggml_cuda_ait3v2_mul_mat_id_f32_ex (W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT35V2:
            ggml_cuda_ait35v2_mul_mat_id_f32_ex(W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT25V2:
            ggml_cuda_ait25v2_mul_mat_id_f32_ex(W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT1V_T2B:
            ggml_cuda_ait1v_t2b_mul_mat_id_f32_ex(W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, cache_key, stream);
            break;
        case GGML_TYPE_AIT1V:
            GGML_ABORT("legacy AIT1V (type 144) layout is incompatible with v0.9.6.5+ TRI-2B; re-encode this file as AIT1V_T2B (type 145)");
        default: GGML_ABORT("unsupported AITVL type");
    }
}

void ggml_cuda_aitvl_mul_mat_id_f32(
        enum ggml_type type,
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_aitvl_mul_mat_id_f32_ex(
        type, W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_op_mul_mat_aitvl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(ggml_is_aitvl(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const int64_t K   = src0->ne[0];
    const int64_t M   = src0->ne[1];
    const int64_t N   = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const int64_t ldy = dst->nb[1] / sizeof(float);
    const size_t sb   = ggml_cuda_aitvl_mm_scratch_bytes(src0->type, M, N, K);
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), sb);
    aitvl_pc::cache_key key;
    key.dev       = ctx.device;
    key.ctx_id    = ctx.ctx_id;
    key.stream    = ctx.stream();
    key.epoch     = ctx.graph_epoch;
    key.src1      = src1;
    key.data      = static_cast<const float *>(src1->data);
    key.N         = N;
    key.K         = K;
    key.sign_hash = aitvl_pc::default_sign_hash();
    key.valid     = (!ctx.scratch_borrowed && ctx.curr_stream_no == 0 && dst->data != src1->data);
    ggml_cuda_aitvl_mul_mat_f32_ex(
        src0->type,
        static_cast<const uint8_t *>(src0->data),
        static_cast<const float *>(src1->data),
        static_cast<float *>(dst->data),
        M, N, K, ldy, tmp.get(), sb, &key, ctx.stream());
}

void ggml_cuda_op_mul_mat_id_aitvl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(ggml_is_aitvl(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int64_t K       = src0->ne[0];
    const int64_t M       = src0->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int64_t n_tok   = src1->ne[2];
    const int64_t n_used  = ids->ne[0];
    const int64_t n_x     = ne11 * n_tok;
    const size_t sb = ggml_cuda_aitvl_mmid_scratch_bytes(src0->type, src0->ne[2], ne11, n_tok, n_used, K);
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), sb);
    aitvl_pc::cache_key key;
    key.dev       = ctx.device;
    key.ctx_id    = ctx.ctx_id;
    key.stream    = ctx.stream();
    key.epoch     = ctx.graph_epoch;
    key.src1      = src1;
    key.data      = static_cast<const float *>(src1->data);
    key.N         = n_x;
    key.K         = K;
    key.sign_hash = aitvl_pc::default_sign_hash();
    key.valid     = (!ctx.scratch_borrowed && ctx.curr_stream_no == 0 && dst->data != src1->data);
    ggml_cuda_aitvl_mul_mat_id_f32_ex(
        src0->type,
        static_cast<const uint8_t *>(src0->data),
        static_cast<const float   *>(src1->data),
        static_cast<const uint8_t *>(ids->data),
        static_cast<float         *>(dst->data),
        M, K, src0->ne[2], src0->nb[2],
        ne11, n_tok, n_used,
        (int64_t) ids->nb[0], (int64_t) ids->nb[1],
        (int64_t) (dst->nb[1] / sizeof(float)), (int64_t) (dst->nb[2] / sizeof(float)),
        tmp.get(), sb, &key, ctx.stream());
}
