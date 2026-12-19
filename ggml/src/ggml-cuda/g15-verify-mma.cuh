#pragma once
// [G15 VERIFY-MMA] Opt-in routing of the target verify matmuls (Q4_K and IQ4_XS weights, 2..16 columns, plain 2D,
// sm_80..sm_89) onto the int8 mma.sync few-row MMQ kernel (mmq-few.cu). That kernel reads every weight once for all
// columns, quantizes the activations to the m16n8k32 fragment layout with the per-32 sums Q4_K needs for its mins and keeps
// a cp.async ring of raw blocks: the same structure as the multi-row int8 tensor-core verify kernel of the Muse Glimmer
// 1.5 sm_86 engine (technique credit: alesha-pro, MIT), without its weight repack. No code is copied.
// Default OFF: LLAMA_G15_VERIFY_MMA=1 enables. LLAMA_G15_VERIFY_MMA_MIN=<n> moves the first column count that takes the
// kernel (default: 4 for Q4_K, 6 for IQ4_XS, the upstream tuning); values 2..8 allowed, for the screen sweep.
// Scope: target (non-draft) graphs, 2..16 columns; explicit GGML_CUDA_MMQ_FEW / GGML_CUDA_MMQ_EXACT settings win.
// Off: every route is identical to before.
// Numerics: NOT bit-identical to MMVQ/MMQ (summation order, FP32 activation scales, 127/amax rounding, FP16 sums): needs
// its own KLD / acceptance gate before any default.
#include "common.cuh"
#include <cstdlib>
#include <cstring>

static inline bool g15_verify_mma_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_G15_VERIFY_MMA");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

// 0 = no override (use the type table), else the minimum column count.
static inline int g15_verify_mma_min_override() {
    static const int v = [] {
        const char * e = getenv("LLAMA_G15_VERIFY_MMA_MIN");
        const int n = e ? atoi(e) : 0;
        return n >= 2 && n <= 8 ? n : 0;
    }();
    return v;
}

// sm_80..sm_89 (incl. Ada) and the two 4-bit types only; other architectures keep the existing routes
static inline bool g15_verify_mma_applies(const ggml_type type, const int cc) {
    return g15_verify_mma_on() && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER &&
           (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS);
}
