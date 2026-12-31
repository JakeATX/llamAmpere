// See amp-q8s.cuh and amp-q8s-kernel.cuh.
#include "amp-q8s.cuh"
#include "amp-q8s-kernel.cuh"
#include "ggml-defaults.h"
#include "q8p.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_amp_q8s_on() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_Q8S");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return mode != 0 && ampere_mma_available(cc) && cc >= 800 && cc < 890;
}

template <int T>
static void amp_q8s_run(const q8a16_args & a, const int nb, const uint32_t blocks, cudaStream_t stream) {
    amp_q8s_kernel<T, 8><<<blocks, 256, 0, stream>>>(a, nb);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_q8s_launch(const int T, q8a16_args & a, const int nb, const int64_t rows, cudaStream_t stream) {
    if (rows > 160 || nb < 64 || nb % 8 != 0 || a.ids != nullptr || T < 1 || T > 8 || !ggml_cuda_amp_q8s_on()) {
        return false;
    }
    uint32_t blocks = 0;
    for (int k = 0; k < a.n; ++k) {
        blocks += (uint32_t) a.nrows[k];
        a.blk_end[k] = blocks;
    }
    switch (T) {
        case 1: amp_q8s_run<1>(a, nb, blocks, stream); break;
        case 2: amp_q8s_run<2>(a, nb, blocks, stream); break;
        case 3: amp_q8s_run<3>(a, nb, blocks, stream); break;
        case 4: amp_q8s_run<4>(a, nb, blocks, stream); break;
        case 5: amp_q8s_run<5>(a, nb, blocks, stream); break;
        case 6: amp_q8s_run<6>(a, nb, blocks, stream); break;
        case 7: amp_q8s_run<7>(a, nb, blocks, stream); break;
        case 8: amp_q8s_run<8>(a, nb, blocks, stream); break;
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_Q8S] Q8_0 mat-vecs with few rows, 8 warps per row (first: %d rows, K %d, %d columns); GGML_CUDA_AMP_Q8S=0 turns it off\n", (int) rows, nb*32, T);
    }
    return true;
}

bool ggml_cuda_amp_q8s_gates_can(const int device, const ggml_tensor * w, const int64_t rows) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_AMP_Q8S_GATES"); return e == nullptr || !e[0] || atoi(e) != 0; }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return on && ggml_cuda_amp_q8s_on() && ampere_mma_available(cc) && cc >= 800 && cc < 890 && rows <= 80 && w->ne[0] >= 64*QK8_0 &&
        w->ne[0] % (8*QK8_0) == 0 && ggml_cuda_q8p_is_planar(w);
}

template <int T>
static void amp_q8s_gates_run(const amp_q8s_gates_args & a, cudaStream_t stream) {
    amp_q8s_gates_kernel<T, 8><<<2*a.rows, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_amp_q8s_gates(ggml_backend_cuda_context & ctx, const ggml_tensor * w_alpha, const int64_t row_alpha, const ggml_tensor * w_beta,
                             const int64_t row_beta, const int64_t rows, const ggml_tensor * y, const ggml_tensor * dt, const ggml_tensor * a,
                             float * gate, float * beta) {
    amp_q8s_gates_args g{};
    g.w[0]    = (const char *) w_alpha->data + row_alpha*w_alpha->nb[1];
    g.w[1]    = (const char *) w_beta->data + row_beta*w_beta->nb[1];
    g.srow[0] = w_alpha->nb[1];
    g.srow[1] = w_beta->nb[1];
    g.x       = (const float *) y->data;
    g.sx      = y->nb[1]/sizeof(float);
    g.dt      = (const float *) dt->data;
    g.a       = (const float *) a->data;
    g.dst[0]  = gate;
    g.dst[1]  = beta;
    g.rows    = (int) rows;
    g.nb      = (int) (w_alpha->ne[0]/QK8_0);
    if (y->ne[1] > 8) {
        ggml_cuda_amp_q8s_gates_wide(g, (int) y->ne[1], ctx.stream());
        return;
    }
    switch (y->ne[1]) {
        case 1: amp_q8s_gates_run<1>(g, ctx.stream()); break;
        case 2: amp_q8s_gates_run<2>(g, ctx.stream()); break;
        case 3: amp_q8s_gates_run<3>(g, ctx.stream()); break;
        case 4: amp_q8s_gates_run<4>(g, ctx.stream()); break;
        case 5: amp_q8s_gates_run<5>(g, ctx.stream()); break;
        case 6: amp_q8s_gates_run<6>(g, ctx.stream()); break;
        case 7: amp_q8s_gates_run<7>(g, ctx.stream()); break;
        case 8: amp_q8s_gates_run<8>(g, ctx.stream()); break;
        default: GGML_ABORT("amp-q8s: gates with %d columns", (int) y->ne[1]);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_Q8S] gated delta net gates in one launch (first: 2 x %d rows, K %d, %d columns); GGML_CUDA_AMP_Q8S_GATES=0 turns it off\n",
                (int) rows, (int) w_alpha->ne[0], (int) y->ne[1]);
    }
}
