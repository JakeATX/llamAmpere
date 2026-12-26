// See amp-mm.cuh. amp-mm-kernel.cuh is instantiated here only.
#include "amp-mm.cuh"
#include "amp-mm-kernel.cuh"
#include "amp-mm2.cuh"
#include "amp-mtn.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>

static int amp_mm_min_cols() {
    static const int value = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM");
        if (e && e[0]) {
            const int v = atoi(e);
            return v == 1 ? 64 : v; // 0: off, larger: the fewest columns that take this path
        }
        return ggml_defaults_legacy() ? 0 : 64;
    }();
    return value;
}

int ggml_cuda_amp_mm_min_cols(const int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890 ? amp_mm_min_cols() : 0;
}

// One tile of 128 rows x 64 columns keeps an SM busy for all of K, so a launch of few tiles leaves SMs idle, or its last round is nearly empty: 64 columns on 4096
// rows are 32 tiles. The generic kernels share out their work by keys as well. Times in us of both on an RTX 3090 Ti (84 SMs) within 6% of the measured ones for
// 64 to 256 columns, 4096 or 12288 rows and columns of weights, Q4_K and Q5_K; both follow the clock and the number of SMs
static bool amp_mm_pays(const int device, const int64_t m, const int64_t n, const int64_t K) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM_PAYS"); // off until measured
        return e && atoi(e) != 0;
    }();
    if (!on) {
        return true;
    }
    const int64_t nsm   = std::max(1, ggml_cuda_info().devices[device].nsm);
    const int64_t tiles = ((m + AMP_MM_ROWS - 1)/AMP_MM_ROWS)*((n + AMP_MM_COLS - 1)/AMP_MM_COLS);
    const int64_t most  = (tiles + nsm - 1)/nsm; // tiles of the busiest SM
    const double  here  = 6.0 + (double) K/4096*(most == 1 ? 57.0 : 44.0*(double) most);
    const double  other = 36.0 + (double) m*(double) n*(double) K/53e6*84.0/(double) nsm;
    return here < other;
}

template <typename T>
static void amp_mm_launch(const amp_mm_args & a, cudaStream_t stream) {
    const size_t smem = sizeof(amp_mm_shared<T>) + amp_mm_shared<T>::extra;
    static constexpr auto kernel = amp_mm_kernel<T, amp_mm_all>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, (int) smem); // per device
    const int64_t blocks = (int64_t) ((a.m + AMP_MM_ROWS - 1)/AMP_MM_ROWS)*((a.n + AMP_MM_COLS - 1)/AMP_MM_COLS);
    amp_mm_kernel<T, amp_mm_all><<<dim3((uint32_t) blocks, 1, 1), dim3(AMP_MM_THREADS, 1, 1), smem, stream>>>(a, amp_mm_all{});
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_mm_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_mm & p, cudaStream_t stream) {
    const int min_cols = ggml_cuda_amp_mm_min_cols(ctx.device);
    if (min_cols == 0) {
        return false;
    }
    if (p.n < min_cols && ggml_cuda_amp_mtn_try(ctx, p, stream)) {
        return true;
    }
    const bool conv = ggml_cuda_amp_mm_conv(p.type); // blocks of an even number of bytes, only the two-group kernel reads them
    if (!conv && p.type != GGML_TYPE_Q4_K && p.type != GGML_TYPE_Q5_K) {
        return false;
    }
    if (p.n < min_cols || p.n > INT_MAX/2 || p.m < AMP_MM_ROWS || p.m > INT_MAX/2 || p.K > INT_MAX/2 || p.K % 256 != 0 ||
            (uintptr_t) p.y % 16 != 0 || (uintptr_t) p.x % (p.type == GGML_TYPE_IQ4_XS ? 8 : conv ? 2 : 16) != 0) {
        return false;
    }
    static_assert(sizeof(block_q4_K) == amp_mm_q4_k::block && sizeof(block_q5_K) == amp_mm_q5_k::block, "weight blocks");
    amp_mm_args a{};
    a.x     = p.x;
    a.nbx   = p.nbx;
    a.y     = p.y;
    a.dst   = p.dst;
    a.ld    = p.ld;
    a.m     = (int) p.m;
    a.n     = (int) p.n;
    a.K     = (int) p.K;
    a.panel = 8;
    if (ggml_cuda_amp_mm2_launch(ctx.device, p.type, a, stream)) {
        // done
    } else if (conv || !amp_mm_pays(ctx.device, p.m, p.n, p.K)) {
        return false;
    } else if (p.type == GGML_TYPE_Q4_K) {
        amp_mm_launch<amp_mm_q4_k>(a, stream);
    } else {
        amp_mm_launch<amp_mm_q5_k>(a, stream);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM] tensor-core prompt mat-mul (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM=0 turns it off\n",
                ggml_type_name(p.type), a.m, a.n, a.K);
    }
    return true;
}
