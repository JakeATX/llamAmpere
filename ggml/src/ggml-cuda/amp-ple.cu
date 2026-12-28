// see amp-ple.cuh
#include "amp-ple.cuh"
#include "amp-mv.cuh"
#include "amp-attn.cuh"
#include "ggml-defaults.h"
#include "amp-ple-kernel.cuh"

#include <atomic>
#include <cstdlib>

int ggml_cuda_amp_ple_mode(const int device) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_PLE"); // off until measured
        return e && *e ? atoi(e) : 0;
    }();
    return ggml_cuda_amp_mv_on(device) ? mode : 0;
}

bool ggml_cuda_amp_ple_fits(const ggml_tensor * w, const int64_t n_tokens) {
    const int64_t K = w->ne[0], nrows = w->ne[1];
    return w->type == GGML_TYPE_Q8_0 && K % 256 == 0 && K >= 1024 && K <= 4096 && nrows >= 64 && nrows <= 512 && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(block_q8_0) && w->nb[1] == (size_t) (K/QK8_0)*sizeof(block_q8_0) && (uintptr_t) w->data % 2 == 0 && n_tokens >= 1 && n_tokens <= 8;
}

template <bool NORM>
static void amp_ple_launch(const amp_ple_args & a, const int64_t n_tokens, cudaStream_t stream) {
    const uint32_t npf = a.pf.lines ? (a.pf.lines + AMP_PLE_NT*n_tokens - 1)/(AMP_PLE_NT*n_tokens) : 0;
    const ggml_cuda_kernel_launch_params lp(dim3(a.nb + npf, n_tokens, 1), dim3(AMP_PLE_NT, 1, 1), 0, stream);
    switch ((a.K + 1023)/1024) {
        case 1:  ggml_cuda_kernel_launch(amp_ple_kernel<1, NORM>, lp, a); break;
        case 2:  ggml_cuda_kernel_launch(amp_ple_kernel<2, NORM>, lp, a); break;
        case 3:  ggml_cuda_kernel_launch(amp_ple_kernel<3, NORM>, lp, a); break;
        default: ggml_cuda_kernel_launch(amp_ple_kernel<4, NORM>, lp, a); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_ple(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_ple_norm & norm, float * h, const ggml_tensor * w, const float * v, const int64_t sv, float * dst,
        const int64_t n_tokens, const bool late) {
    GGML_ASSERT(ggml_cuda_amp_ple_fits(w, n_tokens) && n_tokens*w->ne[1] <= GGML_CUDA_AMP_QK_ROWS && n_tokens <= AMP_ATTN_COUNTERS);
    const int nrows = (int) w->ne[1];
    const amp_ple_args a = { norm.o ? norm.o : h, norm.gamma, norm.res, h, (const char *) w->data, v, dst, late ? ggml_cuda_amp_qk_buffers(ctx).raw : nullptr,
        late ? ggml_cuda_amp_attn_counters(ctx) : nullptr, sv, norm.eps, (int) w->ne[0], nrows, (nrows + AMP_PLE_NW - 1)/AMP_PLE_NW, ggml_cuda_amp_pf_take() };
    if (norm.o) {
        amp_ple_launch<true>(a, n_tokens, ctx.stream());
    } else {
        amp_ple_launch<false>(a, n_tokens, ctx.stream());
    }
    static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[norm.o != nullptr].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_PLE] %sgate of the per-layer embedding, GELU and its product in one launch (first: %s, %d token(s)%s); GGML_CUDA_AMP_PLE=0 turns it off\n",
                norm.o ? "norm, residual, " : "", w->name, (int) n_tokens, late ? ", the last block writes" : "");
    }
}
