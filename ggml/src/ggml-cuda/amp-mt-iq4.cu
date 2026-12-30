// See amp-mt.cuh.
#include "amp-mt-iq4.cuh"

#include <atomic>

static void amp_mt_iq4_log(const char * what, const int m, const int K, const int n) {
    GGML_LOG_WARN("[AMP_MT_IQ4] tensor-core %s of IQ4_XS weights for 2 to 8 rows (first: %d rows, K %d, %d columns); GGML_CUDA_AMP_MT_IQ4=0 turns it off\n", what, m, K, n);
}

// long_rows: one block on every SM, else two, so the end of one is covered by the middle of the other. Long rows without a GLU: four warps with 32 rows a block, two blocks
// on every SM (21504 x 5376, RTX 3090: 104 to 109 us for 2 to 8 columns, 105 to 130 us with eight warps and 16 rows)
void ggml_cuda_amp_mt_launch_iq4_xs(const amp_mt_args & a, const bool long_rows, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((a.m + 15)/16, 1, 1), dim3(32, 8, 1), 0, stream);
    if (long_rows && !a.gate) {
        ggml_cuda_kernel_launch(amp_mt_kernel<amp_mt_iq4_xs, 4, false, 2, 2>, ggml_cuda_kernel_launch_params(dim3((a.m + 31)/32, 1, 1), dim3(32, 4, 1), 0, stream), a);
    } else if (a.gate) {
        long_rows ? ggml_cuda_kernel_launch(amp_mt_kernel<amp_mt_iq4_xs, 8, true,  1, 1>, lp, a) : ggml_cuda_kernel_launch(amp_mt_kernel<amp_mt_iq4_xs, 8, true,  1, 2>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_mt_kernel<amp_mt_iq4_xs, 8, false, 1, 2>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (!logged[a.gate != nullptr].test_and_set(std::memory_order_relaxed)) {
        amp_mt_iq4_log(a.gate ? "gate, up and GLU" : "mat-mul", a.m, a.K, a.n);
    }
}

void ggml_cuda_amp_mt_group_launch_iq4_xs(const amp_mt_group_args & s, const int blocks, cudaStream_t stream) {
    ggml_cuda_kernel_launch(amp_mt_group_kernel<amp_mt_iq4_xs, amp_mt_iq4_xs, 8, 2>, ggml_cuda_kernel_launch_params(dim3(blocks, 1, 1), dim3(32, 8, 1), 0, stream), s);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        amp_mt_iq4_log("group of mat-muls", s.it[0].m, s.a.K, s.a.n);
    }
}
