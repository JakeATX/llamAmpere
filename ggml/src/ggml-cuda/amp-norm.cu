// see amp-norm.cuh
#include "amp-norm.cuh"
#include "amp-attn.cuh"
#include "amp-norm-kernel.cuh"
#include "ggml-defaults.h"
#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>

int ggml_cuda_amp_norm_mode(const int device) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_NORM");
        const char * f = getenv("LLAMA_NORMS_FIRST"); // read by the graph as well
        return e && e[0] ? atoi(e) : ggml_defaults_legacy() ? 0 : 30 | (f && atoi(f) != 0 ? 32 : 0);
    }();
    return ggml_cuda_amp_mv_on(device) ? mode : 0;
}

bool ggml_cuda_amp_norm_takes(const ggml_cuda_amp_fmt fmt, const int64_t K, const int64_t n) {
    return n >= 1 && n <= 8 && K >= 1024 && K <= 8*1024 && (fmt != GGML_CUDA_AMP_FMT_F16 || K % 256 == 0) && ggml_cuda_amp_norm_fits(K, fmt);
}

template <int fmt, bool POST, bool PRE>
static void amp_norm_launch(const amp_norm_args & a, const int64_t n, cudaStream_t stream) {
    constexpr int NT = AMP_NORM_NT;
    const ggml_cuda_kernel_launch_params lp(dim3(a.nb + (uint32_t) ((a.pf.lines + NT*n - 1)/(NT*n)), n, 1), dim3(NT, 1, 1), 0, stream);
    switch ((a.nb + 1)/2) {
        case 1:  ggml_cuda_kernel_launch(amp_norm_kernel<2, fmt, POST, PRE>, lp, a); break;
        case 2:  ggml_cuda_kernel_launch(amp_norm_kernel<4, fmt, POST, PRE>, lp, a); break;
        default:
            if constexpr (PRE) {
                GGML_ABORT("amp-norm: row too long");
            } else if (a.nb <= 6) {
                ggml_cuda_kernel_launch(amp_norm_kernel<6, fmt, POST, false>, lp, a);
            } else {
                ggml_cuda_kernel_launch(amp_norm_kernel<8, fmt, POST, false>, lp, a);
            }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool POST, bool PRE>
static void amp_norm_fmt(const ggml_cuda_amp_fmt fmt, const amp_norm_args & a, const int64_t n, cudaStream_t stream) {
    switch (fmt) {
        case GGML_CUDA_AMP_FMT_K64:    amp_norm_launch<GGML_CUDA_AMP_FMT_K64,    POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_B34:    amp_norm_launch<GGML_CUDA_AMP_FMT_B34,    POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_IQ32:   amp_norm_launch<GGML_CUDA_AMP_FMT_IQ32,   POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_LH: amp_norm_launch<GGML_CUDA_AMP_FMT_N18_LH, POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_N18_IL: amp_norm_launch<GGML_CUDA_AMP_FMT_N18_IL, POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_K128:   amp_norm_launch<GGML_CUDA_AMP_FMT_K128,   POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_B32:    amp_norm_launch<GGML_CUDA_AMP_FMT_B32,    POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_F32:    amp_norm_launch<GGML_CUDA_AMP_FMT_F32,    POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_F16:    amp_norm_launch<GGML_CUDA_AMP_FMT_F16,    POST, PRE>(a, n, stream); break;
        case GGML_CUDA_AMP_FMT_NONE:   amp_norm_launch<GGML_CUDA_AMP_FMT_NONE,   POST, PRE>(a, n, stream); break;
        default: GGML_ABORT("amp-norm: no layout");
    }
}

void ggml_cuda_amp_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_norm_post & post, const float * x, const float * gamma, const float eps, float * dst, char * act,
        const ggml_cuda_amp_fmt fmt, const int64_t K, const int64_t n, const bool meet) {
    GGML_ASSERT(ggml_cuda_amp_norm_takes(fmt, K, n));
    const amp_norm_args a = { post.o, post.gamma, post.eps, post.res, post.scale, post.h, x, gamma, eps, dst, act, ggml_cuda_amp_act_bytes(fmt, K),
        meet ? ggml_cuda_amp_attn_counters(ctx) : nullptr, (int) K, (int) ((K/4 + AMP_NORM_NT - 1)/AMP_NORM_NT), ggml_cuda_amp_pf_take(),
        post.o1, post.o1_gamma, post.o2, post.o2_gamma, post.o1_eps, post.o2_eps, post.factor };
    if (post.o1) {
        GGML_ASSERT(K <= GGML_CUDA_AMP_NORM_PRE_MAX);
        amp_norm_fmt<true, true>(fmt, a, n, ctx.stream());
    } else if (post.o) {
        amp_norm_fmt<true, false>(fmt, a, n, ctx.stream());
    } else {
        amp_norm_fmt<false, false>(fmt, a, n, ctx.stream());
    }
    static std::atomic_flag logged[8] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[post.o1 ? 4 + (fmt == GGML_CUDA_AMP_FMT_F16) : post.factor != 1.0f ? 6 : (post.o != nullptr) + 2*(fmt == GGML_CUDA_AMP_FMT_F16)].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_NORM] %snorm and %sactivation of a row spread over %d blocks (first: %d values, %d row(s)%s); GGML_CUDA_AMP_NORM=0 turns it off\n",
                post.o1 ? "norms of the two halves of a layer, their sum, its norm, residual, " : post.factor != 1.0f ? "norm behind a layer, residual, factor, " : post.o ? "norm behind a layer, residual, " : "", fmt == GGML_CUDA_AMP_FMT_F16 ? "F16 " : "", a.nb, (int) K, (int) n, meet ? ", blocks meet before they store" : "");
    }
}
