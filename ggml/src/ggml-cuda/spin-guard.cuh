#pragma once

#include "common.cuh"

// Bound for a spin-wait on another block of the same kernel. A peer that never signals (two overlapping launches on
// one counter, a wedged block) would otherwise hang the card until the driver resets the channel (Xid 109). A trap
// surfaces as a launch failure; leaving the loop instead would continue with partial results.
// %globaltimer_hi ticks every 2^32 ns, so the wait is bounded to 4.3 - 8.6 s and the start time costs one register.
static __device__ __forceinline__ uint32_t ggml_cuda_spin_start() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    uint32_t t;
    asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(t));
    return t;
#else
    return 0;
#endif
}

static __device__ __forceinline__ void ggml_cuda_spin_check(const uint32_t start) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    if (ggml_cuda_spin_start() - start >= 2u) {
        __trap();
    }
#else
    (void) start;
#endif
}
