#include "ai65-verify-ldg.cuh"
#include "common.cuh"

#include <atomic>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ai65-verify-ldg-kern.cuh"
#endif

static int ai65nl_vldg_env_int(const char * name, int def) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

bool ggml_cuda_ai65nl_vldg_enabled() {
    static const bool on = ai65nl_vldg_env_int("GGML_CUDA_AI65NL_VLDG", 0) != 0;
    return on;
}

bool ggml_cuda_ai65nl_vldg_try(
        const void * w_data, const int8_t * x_q, const float * xs, float * y,
        int M, int K, int N, bool s256, int nsm, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) w_data; (void) x_q; (void) xs; (void) y; (void) M; (void) K; (void) N; (void) s256; (void) nsm; (void) stream;
    return false;
#else
    static const int cfg = ai65nl_vldg_env_int("GGML_CUDA_AI65NL_VLDG_CFG", 0);
    static std::atomic<bool> logged{false};
    const bool ok = ai65nl_vldg_launch(cfg, nsm, s256, w_data, x_q, xs, y, M, K, N, stream);
    if (ok && !logged.exchange(true)) {
        GGML_LOG_INFO("ai65nl: VLDG verify GEMM ENGAGED (GGML_CUDA_AI65NL_VLDG=1, cfg=%d, first M=%d K=%d N=%d s256=%d)\n",
                      cfg, M, K, N, (int) s256);
    }
    return ok;
#endif
}
