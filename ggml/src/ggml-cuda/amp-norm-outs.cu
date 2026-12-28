// see amp-norm.cuh: the end of a layer and two or three norms of it
#include "amp-norm.cuh"
#include "amp-attn.cuh"
#include "amp-norm-kernel.cuh"
#include "ggml-impl.h"

#include <atomic>

template <int V, bool PRE>
static void amp_norm_outs_launch(const amp_norm_outs_args & p, const int n_outs, const ggml_cuda_kernel_launch_params & lp) {
    if (n_outs == 2) {
        ggml_cuda_kernel_launch(amp_norm_outs_kernel<V, PRE, 2>, lp, p);
    } else {
        ggml_cuda_kernel_launch(amp_norm_outs_kernel<V, PRE, 3>, lp, p);
    }
}

void ggml_cuda_amp_norm_outs(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_norm_post & post, const ggml_cuda_amp_norm_out * outs, const int n_outs, const int64_t K, const int64_t n) {
    GGML_ASSERT(post.o && (n_outs == 2 || n_outs == 3) && K <= (post.o1 ? GGML_CUDA_AMP_NORM_PRE_MAX : 8*1024));
    constexpr int NT = AMP_NORM_NT;
    amp_norm_outs_args p = {};
    p.a = { post.o, post.gamma, post.eps, post.res, post.scale, post.h, nullptr, nullptr, 0.0f, nullptr, nullptr, 0,
        post.meet ? ggml_cuda_amp_attn_counters(ctx) : nullptr, (int) K, (int) ((K/4 + NT - 1)/NT), ggml_cuda_amp_pf_take(),
        post.o1, post.o1_gamma, post.o2, post.o2_gamma, post.o1_eps, post.o2_eps, 1.0f };
    for (int j = 0; j < n_outs; ++j) {
        GGML_ASSERT(ggml_cuda_amp_norm_takes(outs[j].fmt, K, n));
        p.out[j] = { outs[j].gamma, outs[j].dst, outs[j].act, outs[j].fmt == GGML_CUDA_AMP_FMT_NONE ? 0 : ggml_cuda_amp_act_bytes(outs[j].fmt, K), outs[j].eps, outs[j].factor, (int) outs[j].fmt };
    }
    const ggml_cuda_kernel_launch_params lp(dim3(p.a.nb + (uint32_t) ((p.a.pf.lines + NT*n - 1)/(NT*n)), n, 1), dim3(NT, 1, 1), 0, ctx.stream());
    if (post.o1) {
        if (p.a.nb <= 2) {
            amp_norm_outs_launch<2, true>(p, n_outs, lp);
        } else {
            amp_norm_outs_launch<4, true>(p, n_outs, lp);
        }
    } else if (p.a.nb <= 2) {
        amp_norm_outs_launch<2, false>(p, n_outs, lp);
    } else if (p.a.nb <= 4) {
        amp_norm_outs_launch<4, false>(p, n_outs, lp);
    } else {
        amp_norm_outs_launch<8, false>(p, n_outs, lp);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_NORM] %d norms of one row share a launch with the end of the layer (first: %d values, %d row(s)); GGML_CUDA_AMP_NORM=0 turns it off\n", n_outs, (int) K, (int) n);
    }
}
