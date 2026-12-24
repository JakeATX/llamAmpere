// See amp-q8s.cuh and amp-q8s-kernel.cuh.
#include "amp-q8s.cuh"
#include "amp-q8s-kernel.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_amp_q8s_on() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_Q8S");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return mode != 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 900;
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
