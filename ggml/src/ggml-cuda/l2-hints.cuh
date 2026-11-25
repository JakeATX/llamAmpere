#pragma once

// [L2HINT] GGML_CUDA_L2_HINTS=<mask> (default 0 = off), sm_80+ L2 cache hints in existing kernels. They change where
// lines live in L2, never what a kernel reads or writes, so outputs are the same with the flag on or off.
//   1: discard (no write-back) the L2 lines of split partials once their last reader has read them: the flash-attention
//      combine (VKQ parts + meta) and the AI+ split-K reduce. Only whole 128 B lines inside the reader's own range are
//      discarded; the buffers are pool scratch that is always written before it is read again.
//   2: evict-first on the AI+ decode weight tiles (mmv), which are streamed once per token.
// No ggml dependencies (ai4-kern.cuh includes it for the standalone bench too).

#include <cstdint>
#include <cstdio>
#include <cstdlib>

static inline int ggml_cuda_l2_hints() {
    static const int v = [] {
        const char * s = getenv("GGML_CUDA_L2_HINTS");
        const int m = s ? (atoi(s) & 3) : 0;
        if (m != 0) {
            fprintf(stderr, "[L2HINT] GGML_CUDA_L2_HINTS=%d: discard dead split partials %s, AI+ decode weights evict-first %s\n",
                    m, (m & 1) ? "on" : "off", (m & 2) ? "on" : "off");
        }
        return m;
    }();
    return v;
}

static inline bool ggml_cuda_l2_discard_on()     { return (ggml_cuda_l2_hints() & 1) != 0; }
static inline bool ggml_cuda_l2_weight_ef_on()   { return (ggml_cuda_l2_hints() & 2) != 0; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_L2_HINTS_DEVICE 1
#endif

// Discard the whole 128 B lines inside [p, p + nbytes); threads tid = 0..nthreads-1 split the lines. The caller makes
// sure every read of the range is done first (a __syncthreads() / __syncwarp() after the last use).
static __device__ __forceinline__ void ggml_cuda_l2_discard_range(const void * p, int64_t nbytes, int tid, int nthreads) {
#ifdef GGML_CUDA_L2_HINTS_DEVICE
    const uintptr_t b = (uintptr_t) p;
    const uintptr_t first = (b + 127) & ~(uintptr_t) 127;
    const uintptr_t end   = (b + (uintptr_t) nbytes) & ~(uintptr_t) 127;
    for (uintptr_t a = first + (uintptr_t) tid*128; a < end; a += (uintptr_t) nthreads*128) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
    }
#else
    (void) p; (void) nbytes; (void) tid; (void) nthreads;
#endif
}

static __device__ __forceinline__ uint64_t ggml_cuda_l2_policy_evict_first() {
    uint64_t pol = 0;
#ifdef GGML_CUDA_L2_HINTS_DEVICE
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

// cp.async of 16 B with an L2 cache policy (the plain cp.async16 of the caller otherwise)
static __device__ __forceinline__ void ggml_cuda_cp_async16_policy(void * smem, const void * gmem, uint64_t pol) {
#ifdef GGML_CUDA_L2_HINTS_DEVICE
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(gmem), "l"(pol));
#else
    (void) smem; (void) gmem; (void) pol;
#endif
}
