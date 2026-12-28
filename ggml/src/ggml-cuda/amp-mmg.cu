// Gate and up weights of a feed-forward net in one prompt launch, see ggml_cuda_amp_mm_pair_try in amp-mm.cuh. The kernel is amp-mm2-kernel.cuh with
// pair_args and, for the experts of amp-mx.cu, pair_experts, instantiated here only.
#include "amp-mm.cuh"
#include "amp-mm2-kernel.cuh"
#include "amp-mm2.cuh"
#include "amp-hold.cuh"
#include "mmq.cuh"
#include "pf-q8-emit.cuh"
#include "prefill-glue.cuh"
#include "quantize.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <climits>
#include <cstdlib>

template <typename T, typename E>
static void amp_mm_pair_launch(const amp_mm_args & a, const E & e, const uint32_t blocks, cudaStream_t stream) {
    static constexpr auto kernel = amp_mm2::kernel<T, E>;
    constexpr int smem = amp_mm2::smem_bytes<T, E>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem); // per device
    amp_mm2::kernel<T, E><<<dim3(blocks, 1, 1), dim3(amp_mm2::NT, 1, 1), smem, stream>>>(a, e);
    CUDA_CHECK(cudaGetLastError());
}

template <typename E>
static void amp_mm_pair_run(const ggml_type type, const amp_mm_args & a, const E & e, const uint32_t blocks, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K: amp_mm_pair_launch<amp_mm_q4_k>(a, e, blocks, stream); break;
        case GGML_TYPE_Q5_K: amp_mm_pair_launch<amp_mm_q5_k>(a, e, blocks, stream); break;
        case GGML_TYPE_Q6_K: amp_mm_pair_launch<amp_mm2::q6_k>(a, e, blocks, stream); break;
        case GGML_TYPE_Q8_0: amp_mm_pair_launch<amp_mm2::q8_0>(a, e, blocks, stream); break;
        case GGML_TYPE_IQ4_XS: amp_mm_pair_launch<amp_mm2::iq4_xs>(a, e, blocks, stream); break;
        case GGML_TYPE_IQ4_NL: amp_mm_pair_launch<amp_mm2::iq4_nl>(a, e, blocks, stream); break;
        case GGML_TYPE_Q4_0: amp_mm_pair_launch<amp_mm2::q4_0>(a, e, blocks, stream); break; // experts only
        default: GGML_ABORT("amp-mmg: weight type"); // the callers have checked it
    }
}

int ggml_cuda_amp_mm_pair() {
    static const int bits = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM_PAIR");
        return e && e[0] ? atoi(e) : ggml_defaults_legacy() ? 0 : 1;
    }();
    return g_cuda_amp_held ? 0 : bits;
}

void ggml_cuda_amp_mm_pair_experts(const ggml_type type, const amp_mm_args & a, const amp_mm2::pair_experts & e, const uint32_t blocks, cudaStream_t stream) {
    amp_mm_pair_run(type, a, e, blocks, stream);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MX_PAIR] prompt: gate and up weights of the experts side by side in a tile (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM_PAIR=0 turns it off\n",
                ggml_type_name(type), a.m, a.n, a.K);
    }
}

bool ggml_cuda_amp_mm_pair_try(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, const ggml_tensor * down) {
    const ggml_tensor * xg = gate->src[0];
    const ggml_tensor * xu = up->src[0];
    const ggml_tensor * y  = up->src[1];
    const ggml_type  type = xu->type;
    const int64_t K = xu->ne[0], m = xu->ne[1], n = y->ne[1];
    const int64_t blocks = (m/(amp_mm2::ROWS/2))*((n + amp_mm2::COLS - 1)/amp_mm2::COLS);
    if (!(ggml_cuda_amp_mm_pair() & 1) || ctx.scratch_borrowed || !ggml_cuda_mmq_qsum() || ggml_cuda_amp_mm_min_cols(ctx.device) == 0 || n < ggml_cuda_amp_mm_min_cols(ctx.device) ||
            !ggml_cuda_amp_mm2_takes(ctx.device, type, m, n, xu->nb[1], blocks)) {
        return false;
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    if (op != GGML_GLU_OP_REGLU && op != GGML_GLU_OP_GEGLU && op != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    static_assert(GGML_GLU_OP_REGLU == 0 && GGML_GLU_OP_GEGLU == 1 && GGML_GLU_OP_SWIGLU == 2, "pair_act");
    const bool conv = ggml_cuda_amp_mm_conv(type);
    const auto want = conv ? MMQ_Q8_1_DS_LAYOUT_D4 : MMQ_Q8_1_DS_LAYOUT_DS4;
    if (xg->type != type || !ggml_are_same_shape(xg, xu) || xg->nb[1] != xu->nb[1] || mmq_get_q8_1_ds_layout(type) != want || K % 256 != 0 || m % 256 != 0 ||
            K > INT_MAX/2 || m > INT_MAX/2 || n > INT_MAX/2 || y->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) || y->ne[2] != 1 || y->ne[3] != 1 ||
            glu->ne[0] != m || glu->ne[1] != n || ggml_nrows(glu) != n) {
        return false;
    }
    for (const ggml_tensor * w : { xg, xu }) {
        if (w->ne[2] != 1 || w->ne[3] != 1 || (uintptr_t) w->data % (type == GGML_TYPE_IQ4_XS ? 8 : conv ? 2 : 16) != 0) {
            return false;
        }
    }
    // the entry of the result first: the activation may lie in one, whose buffer must not be handed out while this launch reads it
    amp_fa_act act = {};
    if (!ggml_cuda_prefill_reserve_mmq(ctx, down, act)) {
        return false;
    }
    if (act.swizzle || act.layout == PF_Q8_D2S6) {
        ggml_cuda_prefill_invalidate_ptr(ctx, glu->data, ggml_nbytes(glu));
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const char * q8 = nullptr;
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    if (!ggml_cuda_prefill_mmq_take(ctx, y, n, (int) K, K, want, false, q8, /*consume_uses =*/ 2)) {
        quantize_mmq_q8_1_cuda((const float *) y->data, nullptr, buf.alloc((size_t) (K/QK8_1_MMQ)*n*sizeof(block_q8_1_mmq)), type, K, K, 0, 0, K, n, 1, 1, stream, false);
        q8 = buf.get();
    }
    amp_mm_args a{};
    a.x     = (const char *) xg->data;
    a.nbx   = xu->nb[1];
    a.y     = q8;
    a.ld    = m;
    a.m     = (int) m;
    a.n     = (int) n;
    a.K     = (int) K;
    a.panel = 4;
    amp_mm2::pair_args e{};
    e.x2  = (const char *) xu->data;
    e.act = (char *) act.y;
    e.op  = (int) op;
    e.d4  = act.layout == PF_Q8_D4;
    amp_mm_pair_run(type, a, e, (uint32_t) blocks, stream);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM_PAIR] prompt: gate and up weights in one launch, which writes the 8-bit activation of the mat-mul behind it (first: %s, %d rows, %d columns, "
                "K %d); GGML_CUDA_AMP_MM_PAIR=0 turns it off\n", ggml_type_name(type), a.m, a.n, a.K);
    }
    return true;
}
