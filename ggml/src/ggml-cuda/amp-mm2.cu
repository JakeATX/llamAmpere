// The two-group kernel of amp-mm.cu, see amp-mm2-kernel.cuh. Instantiated here only.
#include "amp-mm2.cuh"
#include "amp-mm2-kernel.cuh"
#include "common.cuh"

#include <atomic>
#include <cstdlib>

template <typename T>
static void amp_mm2_run(amp_mm_args a, const uint32_t blocks, cudaStream_t stream) {
    static constexpr auto kernel = amp_mm2::kernel<T, amp_mm_all>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, (int) sizeof(amp_mm2::smem<T>)); // per device
    a.panel = 4;
    amp_mm2::kernel<T, amp_mm_all><<<dim3(blocks, 1, 1), dim3(amp_mm2::NT, 1, 1), sizeof(amp_mm2::smem<T>), stream>>>(a, amp_mm_all{});
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_amp_mm2_launch(const int device, const ggml_type type, amp_mm_args a, cudaStream_t stream) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM2");
        return e == nullptr || atoi(e) != 0;
    }();
    // Q8_0 and Q6_K: GGML_CUDA_AMP_MM8 = 0 off, 1 only Q8_0 (default), 2 only Q6_K, 3 both. Q8_0 is exact. Q6_K is not: one scale per 32 values, which
    // adds about 4% to the noise of the format
    static const int conv = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM8");
        return e && e[0] ? atoi(e) : 1;
    }();
    if ((type == GGML_TYPE_Q8_0 && !(conv & 1)) || (type == GGML_TYPE_Q6_K && !(conv & 2))) {
        return false;
    }
    // one block per SM: with less than four rounds over the card the last, partly filled one costs more than the larger block saves
    const int64_t blocks = (int64_t) ((a.m + amp_mm2::ROWS - 1)/amp_mm2::ROWS)*((a.n + amp_mm2::COLS - 1)/amp_mm2::COLS);
    if (!on || a.m < amp_mm2::ROWS || a.n < amp_mm2::COLS || a.nbx > UINT32_MAX || blocks < 4*(int64_t) ggml_cuda_info().devices[device].nsm) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_K: amp_mm2_run<amp_mm_q4_k>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_Q5_K: amp_mm2_run<amp_mm_q5_k>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_Q6_K: amp_mm2_run<amp_mm2::q6_k>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_Q8_0: amp_mm2_run<amp_mm2::q8_0>(a, (uint32_t) blocks, stream); break;
        default: return false;
    }
    static std::atomic_flag logged8 = ATOMIC_FLAG_INIT;
    if ((type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) && !logged8.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM8] prompt mat-mul of Q6_K and Q8_0 as 8-bit values (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM8: 0 off, 1 Q8_0, 2 Q6_K, 3 both\n",
                ggml_type_name(type), a.m, a.n, a.K);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM2] prompt mat-mul with two groups of warps (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM2=0 turns it off\n",
                ggml_type_name(type), a.m, a.n, a.K);
    }
    return true;
}
