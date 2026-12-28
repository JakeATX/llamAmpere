// =================================================================================================
// Dispatch for GGML_TYPE_AIT2V (134), AIT25V (135), AIT3V (136), AIT35V (137)
//   - Dense MUL_MAT (any N >= 1, chunked by 16 for prefill / KLD scoring)
//   - 3D MoE MUL_MAT_ID (per-expert launch over N=1 slots)
//   - Ampere+ (SM >= 8.0) check; zero competitor names.
// =================================================================================================

#include "aitvl.cuh"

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
    return ggml_is_aitvl(type);
}

size_t ggml_cuda_aitvl_scratch_bytes(enum ggml_type type, int64_t N, int64_t K) {
    const int64_t n_h256 = K >> 8;
    const size_t xq_mult = (type == GGML_TYPE_AIT25V) ? 2u : 1u;
    const size_t xq_b = ((size_t) N * (size_t) K * xq_mult + 255u) & ~255u;
    const size_t xd_b = ((size_t) N * (size_t) n_h256 * sizeof(float) + 255u) & ~255u;
    return xq_b + 2u * xd_b;
}

static void launch_aitvl_raw(
        enum ggml_type type, const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_AIT2V:  ggml_cuda_ait2v_mul_mat_f32 (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, stream); break;
        case GGML_TYPE_AIT25V: ggml_cuda_ait25v_mul_mat_f32(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, stream); break;
        case GGML_TYPE_AIT3V:  ggml_cuda_ait3v_mul_mat_f32 (W, X, Y, M, N, K, ldy, scratch, scratch_bytes, stream); break;
        case GGML_TYPE_AIT35V: ggml_cuda_ait35v_mul_mat_f32(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, stream); break;
        default: GGML_ABORT("unsupported AITVL type");
    }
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
    const size_t sb   = ggml_cuda_aitvl_scratch_bytes(src0->type, N, K);
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), sb);
    launch_aitvl_raw(
        src0->type,
        static_cast<const uint8_t *>(src0->data),
        static_cast<const float *>(src1->data),
        static_cast<float *>(dst->data),
        M, N, K, ldy, tmp.get(), sb, ctx.stream());
}

void ggml_cuda_op_mul_mat_id_aitvl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(ggml_is_aitvl(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int64_t K      = src0->ne[0];
    const int64_t M      = src0->ne[1];
    const int64_t ne11   = src1->ne[1];
    const int64_t n_tok  = src1->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t ldy    = dst->nb[1] / sizeof(float);
    const size_t exp_b   = src0->nb[2];

    const size_t sb = ggml_cuda_aitvl_scratch_bytes(src0->type, 1, K);
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), sb);
    cudaStream_t stream = ctx.stream();

    std::vector<uint8_t> h_ids((size_t) (ids->nb[1] * n_tok));
    CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), ids->data, h_ids.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint8_t * W_base = static_cast<const uint8_t *>(src0->data);
    const float   * X_base = static_cast<const float   *>(src1->data);
    float         * Y_base = static_cast<float         *>(dst->data);

    for (int64_t tok = 0; tok < n_tok; ++tok) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t ex = *reinterpret_cast<const int32_t *>(h_ids.data() + tok * ids->nb[1] + s * ids->nb[0]);
            if (ex < 0 || ex >= src0->ne[2]) continue;
            const int64_t x_slot = (ne11 == 1) ? 0 : s;
            const uint8_t * W_ex = W_base + (size_t) ex * exp_b;
            const float   * X_in = X_base + (tok * ne11 + x_slot) * K;
            float         * Y_out = Y_base + tok * (dst->nb[2] / sizeof(float)) + s * ldy;
            launch_aitvl_raw(src0->type, W_ex, X_in, Y_out, M, 1, K, ldy, tmp.get(), sb, stream);
        }
    }
}
