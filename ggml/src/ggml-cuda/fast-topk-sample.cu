#include "fast-topk-sample.cuh"
#include "fast-topk-kernels.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_fast_topk_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FAST_TOPK");
        return (e == nullptr || *e == '\0') ? !ggml_defaults_legacy() : atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_fast_topk_try(ggml_cuda_pool & pool, const float * src, int * dst, const int64_t ncols, const int64_t nrows,
                             const int64_t k, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    // the gather step assumes 32-lane warps
    GGML_UNUSED_VARS(pool, src, dst, ncols, nrows, k, stream);
    return false;
#else
    if (!ggml_cuda_fast_topk_enabled() || !ftk_fits(ncols, nrows, k)) {
        return false;
    }
    const int ntiles = ftk_ntiles(ncols);
    ggml_cuda_pool_alloc<uint64_t> cand(pool, (size_t) nrows * ntiles * k);
    ftk_launch(src, cand.get(), dst, nullptr, (int) ncols, (int) nrows, (int) k, stream);
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[FTK] fast exact top-k engaged (first shape: %lld rows x %lld columns, k %lld; GGML_CUDA_FAST_TOPK=0 disables)\n",
                (long long) nrows, (long long) ncols, (long long) k);
    }
    return true;
#endif
}
