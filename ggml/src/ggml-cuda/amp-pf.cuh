#pragma once
// The card's memory is idle from the last loads of one launch to the first of the next: about 1.7 us at a launch boundary, 5 us behind an attention launch
// that merges its partial sums, 3 us in a launch that only norms and quantizes. Threads that are done use it to bring the first MiB the next launch reads
// into the L2 cache (6 MiB on GA102; more than 1.5 MiB pushes out what the current launch still needs). A prefetch changes no value.
// The matchers in ggml-cuda.cu set what is next right before a launch; GGML_CUDA_AMP_PF=<KiB>, 0 = no prefetch.
#include "common.cuh"

struct ggml_cuda_amp_pf {
    const char * base0;     // lines of 128 bytes from here, and from base1 if that is set:
    const char * base1;
    uint32_t     lines;     // in total, 0 = nothing
    uint32_t     split;     // so many lines from base0, then base1; 0: in turn
    uint32_t     seg_lines; // not 0: every base is read in segments of so many lines ...
    size_t       stride;    // ... that start so many bytes apart
};

void ggml_cuda_amp_pf_set(const ggml_cuda_amp_pf & pf); // for the next launch of this thread that takes it
ggml_cuda_amp_pf ggml_cuda_amp_pf_take();               // and forget it
size_t ggml_cuda_amp_pf_bytes(int device);
ggml_cuda_amp_pf ggml_cuda_amp_pf_rows(int device, const ggml_tensor * w, const ggml_tensor * w2 = nullptr); // the first rows of w, or of both in turn

#ifdef __CUDACC__
static __device__ __forceinline__ void amp_pf_line(const ggml_cuda_amp_pf & f, const uint32_t j) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (j >= f.lines) {
        return;
    }
    const bool     turn = f.base1 != nullptr && f.split == 0;
    const bool     one  = turn ? (j & 1) : (f.base1 != nullptr && j >= f.split);
    const uint32_t u    = turn ? j >> 1 : (one ? j - f.split : j);
    size_t off = (size_t) u*128;
    if (f.seg_lines) {
        const uint32_t s = u / f.seg_lines;
        off = s*f.stride + (size_t) (u - s*f.seg_lines)*128;
    }
    asm volatile("prefetch.global.L2 [%0];" :: "l"((one ? f.base1 : f.base0) + off));
#endif
}
#endif
