// See amp-fa.cuh: prompt attention of a few tokens (up to 512), the tiles of amp-fa-kernel.cuh hold the rows of several heads
#include "amp-fa.cuh"
#include "amp-fa-kernel.cuh"
#include "amp-hold.cuh"
#include "ggml-defaults.h"

#include <cstdlib>

using namespace amp_fa;

int ggml_cuda_amp_fa_few(const int64_t n_kv) {
    static const int set = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_FEW");
        const int n = e && *e ? atoi(e) : -1;
        return ggml_defaults_legacy() ? 0 : n > 0 ? std::max(n, 4) : n;
    }();
    return g_cuda_amp_held ? 0 : set >= 0 ? set : n_kv <= 8192 ? 4 : 9;
}

template <int D, int SUMS, bool SJ, int FEW>
static void launch_few(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(amp_fa_prompt<D, SUMS, SJ, FEW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem<D>::bytes));
        raised[ctx.device] = true;
    }
    amp_fa_prompt<D, SUMS, SJ, FEW><<<grid, NT, smem<D>::bytes, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int D, int SUMS, bool SJ>
static void launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    a.few_rows % 16 != 0 ? launch_few<D, SUMS, SJ, 2>(ctx, a, grid) : launch_few<D, SUMS, SJ, 1>(ctx, a, grid);
}

void ggml_cuda_amp_fa_few_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const int D, const int sums, const dim3 grid) {
    switch (D + (sums != 0) + 2*a.sj) {
        case 64:  launch<64,  0, false>(ctx, a, grid); break;
        case 65:  launch<64,  1, false>(ctx, a, grid); break;
        case 128: launch<128, 0, false>(ctx, a, grid); break;
        case 129: launch<128, 1, false>(ctx, a, grid); break;
        case 130: launch<128, 0, true >(ctx, a, grid); break;
        case 131: launch<128, 1, true >(ctx, a, grid); break;
        case 256: launch<256, 0, false>(ctx, a, grid); break;
        case 257: launch<256, 1, false>(ctx, a, grid); break;
        default:  GGML_ABORT("amp-fa-few: head size %d", D);
    }
}
