// The two-group kernel of amp-mm.cu, see amp-mm2-kernel.cuh. Instantiated here only.
#include "amp-mm2.cuh"
#include "amp-mm2-kernel.cuh"
#include "common.cuh"
#include "ggml-defaults.h"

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

bool ggml_cuda_amp_mm8(const ggml_type type) {
    static const int on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM8");
        return e && e[0] ? atoi(e) : ggml_defaults_legacy() ? 0 : 3;
    }();
    return (type == GGML_TYPE_Q8_0 && (on & 1)) || (type == GGML_TYPE_Q6_K && (on & 2));
}

bool ggml_cuda_amp_mm_iq4(const ggml_type type) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM_IQ4"); // off until measured
        return e && atoi(e) != 0;
    }();
    return on && (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL);
}

bool ggml_cuda_amp_mm2_takes(const int device, const ggml_type type, const int64_t m, const int64_t n, const size_t nbx, const int64_t blocks) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_MM2");
        return e == nullptr || atoi(e) != 0;
    }();
    if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && !ggml_cuda_amp_mm8(type) && !ggml_cuda_amp_mm_iq4(type)) {
        return false;
    }
    // one block per SM: with less than four rounds over the card the last, partly filled one costs more than the larger block saves
    return on && m >= amp_mm2::ROWS && n >= amp_mm2::COLS && nbx <= UINT32_MAX && blocks >= 4*(int64_t) ggml_cuda_info().devices[device].nsm && blocks <= INT32_MAX;
}

bool ggml_cuda_amp_mm2_launch(const int device, const ggml_type type, amp_mm_args a, cudaStream_t stream) {
    const int64_t blocks = (int64_t) ((a.m + amp_mm2::ROWS - 1)/amp_mm2::ROWS)*((a.n + amp_mm2::COLS - 1)/amp_mm2::COLS);
    if (!ggml_cuda_amp_mm2_takes(device, type, a.m, a.n, a.nbx, blocks)) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_K: amp_mm2_run<amp_mm_q4_k>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_Q5_K: amp_mm2_run<amp_mm_q5_k>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_Q6_K: amp_mm2_run<amp_mm2::q6_k>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_Q8_0: amp_mm2_run<amp_mm2::q8_0>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_IQ4_XS: amp_mm2_run<amp_mm2::iq4_xs>(a, (uint32_t) blocks, stream); break;
        case GGML_TYPE_IQ4_NL: amp_mm2_run<amp_mm2::iq4_nl>(a, (uint32_t) blocks, stream); break;
        default: return false;
    }
    static std::atomic_flag logged4 = ATOMIC_FLAG_INIT;
    if (ggml_cuda_amp_mm_iq4(type) && !logged4.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM_IQ4] prompt mat-mul of IQ4_XS and IQ4_NL (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM_IQ4=0 turns it off\n", ggml_type_name(type), a.m, a.n, a.K);
    }
    static std::atomic_flag logged8 = ATOMIC_FLAG_INIT;
    if ((type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) && !logged8.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM8] prompt mat-mul of Q6_K and Q8_0 as 8-bit values (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM8: 0 off, 1 Q8_0, 2 Q6_K, 3 both (default)\n",
                ggml_type_name(type), a.m, a.n, a.K);
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_MM2] prompt mat-mul with two groups of warps (first: %s, %d rows, %d columns, K %d); GGML_CUDA_AMP_MM2=0 turns it off\n",
                ggml_type_name(type), a.m, a.n, a.K);
    }
    return true;
}
