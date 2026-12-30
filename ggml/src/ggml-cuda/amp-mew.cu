// See amp-mew.cuh.
#include "amp-mew.cuh"
#include "amp-me.cuh"
#include "amp-mew-kernel.cuh"
#include "prefill-glue.cuh"

#include <atomic>
#include <cstdlib>

int ggml_cuda_amp_mew() {
    static const int bits = [] {
        const char * e = getenv("GGML_CUDA_AMP_MEW");
        return e ? atoi(e) : 0; // off until measured
    }();
    return bits;
}

template <typename C, int P, int R> // amp-mew-*.cu
void amp_mew_glu(const amp_me_args & a, const amp_mew_tile * tiles, uint32_t tokens, ggml_glu_op op, float limit, cudaStream_t stream);

using amp_mew_fn = void (*)(const amp_me_args & a, const amp_mew_tile * tiles, uint32_t tokens, ggml_glu_op op, float limit, cudaStream_t stream);

// Warps and rows per block: fastest forms on the experts of real check passes of four users with 14 and 24 tokens (RTX 3090, 300 W), measured for IQ3_S,
// IQ4_XS, Q4_K, Q5_K and Q8_0; the others take the form of most
static amp_mew_fn amp_mew_get(const ggml_tensor * w) {
    switch (w->type) {
        case GGML_TYPE_IQ3_XXS: return amp_mew_glu<amp_iq3_xxs, 1, 2>;
        case GGML_TYPE_IQ3_S:   return amp_mew_glu<amp_iq3_s, 1, 4>;
        case GGML_TYPE_IQ4_XS:  return amp_mew_glu<amp_iq4_xs, 1, 2>;
        case GGML_TYPE_IQ4_NL:  return amp_mew_glu<amp_iq4_nl, 1, 2>;
        case GGML_TYPE_Q3_K:    return amp_mew_glu<amp_q3_k, 1, 2>;
        case GGML_TYPE_Q4_K:    return amp_mew_glu<amp_q4_k, 1, 2>;
        case GGML_TYPE_Q5_K:    return amp_mew_glu<amp_q5_k, 1, 2>;
        case GGML_TYPE_Q6_K:    return amp_mew_glu<amp_q6_k, 1, 2>;
        case GGML_TYPE_Q8_0:    return w->ne[0] % 256 == 0 ? amp_mew_glu<amp_q8_0, 1, 2> : nullptr;
        default:                return nullptr;
    }
}

static bool amp_mew_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static bool amp_mew_product(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm, amp_mx_is_local_fn is_local) {
    return mm->op == GGML_OP_MUL_MAT_ID && mm->src[3] == nullptr && mm->type == GGML_TYPE_F32 && is_local(ctx, mm) && is_local(ctx, mm->src[0]) && is_local(ctx, mm->src[1]) &&
        is_local(ctx, mm->src[2]) && ggml_cuda_amp_me_can(ctx, mm->src[0], mm->src[1], mm->src[2], GGML_CUDA_AMP_MEW_TOKENS);
}

int ggml_cuda_try_fuse_amp_mew(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_cuda_amp_mx_sum & sum, amp_mx_is_local_fn is_local) {
    const int bits = ggml_cuda_amp_mew();
    if ((bits & 1) == 0 || i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT_ID ||
            cgraph->nodes[i + 2]->op != GGML_OP_GLU || ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * n0  = cgraph->nodes[i];
    const ggml_tensor * n1  = cgraph->nodes[i + 1];
    ggml_tensor *       glu = cgraph->nodes[i + 2];
    const ggml_tensor * ids = n0->src[2];
    const int64_t used = ids->ne[0], tokens = ids->ne[1];
    if (tokens <= GGML_CUDA_AMP_ME_TOKENS || tokens > GGML_CUDA_AMP_MEW_TOKENS || used*tokens > AMP_MEW_ROUTES || ggml_get_op_params_i32(glu, 1) != 0 ||
            !((glu->src[0] == n0 && glu->src[1] == n1) || (glu->src[0] == n1 && glu->src[1] == n0))) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * x    = gate->src[1];
    const amp_mew_fn    run  = amp_mew_get(wu);
    if (run == nullptr || up->src[1] != x || up->src[2] != ids || wg->type != wu->type || !ggml_are_same_shape(wg, wu) || !amp_mew_product(ctx, gate, is_local) ||
            !amp_mew_product(ctx, up, is_local) || ((n0->flags | n1->flags) & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1 ||
            ggml_node_get_use_count(cgraph, i + 1) != 1 || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_are_same_shape(glu, gate) || glu->ne[0] != wu->ne[1] ||
            glu->ne[1] != used || glu->ne[2] != tokens || glu->ne[3] != 1 || !is_local(ctx, glu) || amp_mew_overlap(glu, ids) || amp_mew_overlap(glu, wg) || amp_mew_overlap(glu, wu)) {
        return 0;
    }
    ggml_cuda_prefill_assert_not_skipped(ctx, x);
    {
        ggml_cuda_pool_alloc<char>         local(ctx.pool());
        ggml_cuda_pool_alloc<amp_mew_tile> tiles(ctx.pool(), used*tokens);
        const amp_me_args a = ggml_cuda_amp_me_args(wu, wg, x, ids, ggml_cuda_amp_act(ctx, x, ggml_cuda_amp_mv_fmt(wu->type, wu->ne[0]), local), glu); // x may lie where glu will
        const int routes = (int) (used*tokens);
        const ggml_cuda_kernel_launch_params lp(dim3(1), dim3((routes + 31)/32*32), 0, ctx.stream());
        ggml_cuda_kernel_launch(amp_mew_tiles_kernel, lp, a.ids, a.ids_stride, a.n_used, routes, AMP_MEW_COLS, tiles.get());
        CUDA_CHECK(cudaGetLastError());
        run(a, tiles.get(), (uint32_t) tokens, ggml_get_glu_op(glu), ggml_get_op_params_f32(glu, 3), ctx.stream());
    }
    // the caller has checked that the sum is the only reader of the down projection
    const ggml_tensor * down = (bits & 2) != 0 && sum.dst != nullptr ? cgraph->nodes[i + 3] : nullptr;
    const bool with_sum = down != nullptr && down->src[1] == glu && down->src[2] == ids && amp_mew_product(ctx, down, is_local) && is_local(ctx, sum.weights) && is_local(ctx, sum.dst) &&
        !amp_mew_overlap(sum.dst, sum.weights) && !amp_mew_overlap(sum.dst, ids) && !amp_mew_overlap(sum.dst, down->src[0]) &&
        ggml_cuda_amp_me_sum_try(ctx, down->src[0], glu, ids, nullptr, sum.weights, nullptr, sum.dst, GGML_CUDA_AMP_MEW_TOKENS);
    static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[with_sum].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MEW] gate, up and GLU%s of the experts of a few tokens with their weights read once (first: %s, K %d, %d rows, %d tokens); GGML_CUDA_AMP_MEW=0 turns it off\n",
                with_sum ? ", then down and weighted sum," : "", ggml_type_name(wu->type), (int) wu->ne[0], (int) wu->ne[1], (int) tokens);
    }
    return with_sum ? 3 + sum.nodes : 2;
}
