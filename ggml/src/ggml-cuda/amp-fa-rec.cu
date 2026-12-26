// See amp-fa.cuh: prompt attention on an SJ-KVaRN 4/4 cache of paired 128-wide heads, key tiles of the sealed cells straight from the records
#include "amp-fa.cuh"
#include "amp-fa-kernel.cuh"

#include <atomic>

using namespace amp_fa;

template <int SUMS, int FEW, int REC>
static void launch_as(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(amp_fa_prompt<128, SUMS, true, FEW, REC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem<128>::bytes));
        raised[ctx.device] = true;
    }
    amp_fa_prompt<128, SUMS, true, FEW, REC><<<grid, NT, smem<128>::bytes, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int SUMS, int FEW>
static void launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    a.raw ? launch_as<SUMS, FEW, 2>(ctx, a, grid) : launch_as<SUMS, FEW, 1>(ctx, a, grid);
}

void ggml_cuda_amp_fa_rec_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const int sums, const dim3 grid) {
    const int few = a.few_tiles == 0 ? 0 : a.few_rows % 16 != 0 ? 2 : 1;
    switch (2*few + (sums != 0)) {
        case 0:  launch<0, 0>(ctx, a, grid); break;
        case 1:  launch<1, 0>(ctx, a, grid); break;
        case 2:  launch<0, 1>(ctx, a, grid); break;
        case 3:  launch<1, 1>(ctx, a, grid); break;
        case 4:  launch<0, 2>(ctx, a, grid); break;
        default: launch<1, 2>(ctx, a, grid); break;
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_FA_REC] prompt attention reads the records%s of an SJ-KVaRN 4/4 cache itself (%d tokens, %d cells); GGML_CUDA_AMP_FA_REC=0 turns it off\n", a.raw ? " and rows" : "", a.n_q, a.n_kv);
    }
}
