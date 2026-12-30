// see amp-ple.cuh
#include "amp-ple.cuh"
#include "amp-mv.cuh"
#include "amp-attn.cuh"
#include "mmvf.cuh"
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
    if (K < 1024 || K > 4096 || nrows < 64 || nrows > 512 || w->ne[2] != 1 || w->ne[3] != 1 || n_tokens < 1 || n_tokens > 8) {
        return false;
    }
    if (w->type == GGML_TYPE_F32) { // whole 512 values: the shape for which mul_mat_vec_f takes 256 threads for a row
        const int  device = ggml_cuda_get_device(), mode = ggml_cuda_amp_ple_mode(device);
        const auto & info = ggml_cuda_info().devices[device];
        return (mode & 4) != 0 && K % 512 == 0 && w->nb[0] == sizeof(float) && w->nb[1] == (size_t) K*sizeof(float) && (uintptr_t) w->data % sizeof(float4) == 0 &&
            ((mode & 8) != 0 || ggml_cuda_should_use_mmvf(GGML_TYPE_F32, info.cc, info.warp_size, w->ne, w->nb, n_tokens));
    }
    return w->type == GGML_TYPE_Q8_0 && K % 256 == 0 && w->nb[0] == sizeof(block_q8_0) && w->nb[1] == (size_t) (K/QK8_0)*sizeof(block_q8_0) && (uintptr_t) w->data % 2 == 0;
}

template <bool NORM, typename T>
static void amp_ple_launch(const amp_ple_args & a, const int64_t n_tokens, cudaStream_t stream) {
    const uint32_t npf = a.pf.lines ? (a.pf.lines + AMP_PLE_NT*n_tokens - 1)/(AMP_PLE_NT*n_tokens) : 0;
    const ggml_cuda_kernel_launch_params lp(dim3(a.nb + npf, n_tokens, 1), dim3(AMP_PLE_NT, 1, 1), 0, stream);
    switch ((a.K + 1023)/1024) {
        case 1:  ggml_cuda_kernel_launch(amp_ple_kernel<1, NORM, T>, lp, a); break;
        case 2:  ggml_cuda_kernel_launch(amp_ple_kernel<2, NORM, T>, lp, a); break;
        case 3:  ggml_cuda_kernel_launch(amp_ple_kernel<3, NORM, T>, lp, a); break;
        default: ggml_cuda_kernel_launch(amp_ple_kernel<4, NORM, T>, lp, a); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_ple(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_ple_norm & norm, float * h, const ggml_tensor * w, const float * v, const int64_t sv, float * dst,
        const int64_t n_tokens, const bool late) {
    GGML_ASSERT(ggml_cuda_amp_ple_fits(w, n_tokens) && n_tokens*w->ne[1] <= GGML_CUDA_AMP_QK_ROWS && n_tokens <= AMP_ATTN_COUNTERS);
    const int nrows = (int) w->ne[1];
    const amp_ple_args a = { norm.o ? norm.o : h, norm.gamma, norm.res, h, (const char *) w->data, v, dst, late ? ggml_cuda_amp_qk_buffers(ctx).raw : nullptr,
        late ? ggml_cuda_amp_attn_counters(ctx) : nullptr, sv, norm.eps, (int) w->ne[0], nrows, (nrows + AMP_PLE_NW - 1)/AMP_PLE_NW, ggml_cuda_amp_pf_take() };
    const bool f32 = w->type == GGML_TYPE_F32;
    if (norm.o) {
        f32 ? amp_ple_launch<true,  float>(a, n_tokens, ctx.stream()) : amp_ple_launch<true,  block_q8_0>(a, n_tokens, ctx.stream());
    } else {
        f32 ? amp_ple_launch<false, float>(a, n_tokens, ctx.stream()) : amp_ple_launch<false, block_q8_0>(a, n_tokens, ctx.stream());
    }
    static std::atomic_flag logged[4] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[2*f32 + (norm.o != nullptr)].test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_PLE] %sgate of the per-layer embedding, GELU and its product in one launch (first: %s, %s, %d token(s)%s); GGML_CUDA_AMP_PLE=0 turns it off\n",
                norm.o ? "norm, residual, " : "", w->name, ggml_type_name(w->type), (int) n_tokens, late ? ", the last block writes" : "");
    }
}
