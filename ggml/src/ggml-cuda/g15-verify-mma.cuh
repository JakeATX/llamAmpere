#pragma once
// [G15 VERIFY-MMA] Routing of the target verify matmuls (Q4_K, IQ4_XS, Q3_K, Q5_K, Q6_K, IQ3_S, IQ4_NL weights, per-type minimum 3..6 up to 16 columns, plain 2D,
// sm_80..sm_89) onto the int8 mma.sync few-row MMQ kernel (mmq-few.cu). That kernel reads every weight once for all
// columns, quantizes the activations to the m16n8k32 fragment layout with the per-32 sums Q4_K needs for its mins and keeps
// a cp.async ring of raw blocks: the same structure as a multi-row int8 tensor-core verify kernel
// (technique credit: alesha-pro, MIT), without a weight repack. No code is copied.
// Engine default OFF; the muse-glimmer arch-defaults row sets LLAMA_G15_VERIFY_MMA=1 on sm_80..sm_88 (P0-Q4K, v0.9.3.1: the upstream default
// route for these widths). LLAMA_G15_VERIFY_MMA=0 (or LLAMA_ARCH_DEFAULTS=0) turns it off; LLAMA_G15_VERIFY_MMA=1 enables it
// elsewhere. LLAMA_G15_VERIFY_MMA_MIN=<n> moves the first column count that takes the kernel (default: 4 for Q4_K, 6 for IQ4_XS, the upstream tuning); values 2..8 allowed, for the screen sweep.
// Scope: UNTAGGED small matmuls, i.e. any non-draft-tagged 2D projection of 2..16 columns (verify rows, but also prompt tails
// and small multi-sequence batches; draft splits without a tagged node can leak): verify route counts per arm are required. Target (non-draft) graphs, 2..16 columns; explicit GGML_CUDA_MMQ_FEW / GGML_CUDA_MMQ_EXACT settings win.
// Off: every route is identical to before.
// Numerics: NOT bit-identical to MMVQ/MMQ (summation order, FP32 activation scales, 127/amax rounding, FP16 sums). P0-Q4K
// gate (Meta INT4 Q4_K, N=8, vs an F32 dense-dequant reference): 0.001073 vs tiled MMQ 0.001005 and 512-token prefill
// 0.001076, i.e. rounding-level (+0.000068); the 0.0016 pairwise KLD vs MMQ is two equally distant paths. Also shares the few-row quantizer with modes 1/2/draft: the DS4 sum is
// stored x2^-4 there too (tiny-sum underflow differs from before; those modes are non-default). Screen with
// GGML_CUDA_MMQ_FEW=0 GGML_CUDA_MMQ_EXACT=0 GGML_CUDA_MMVQ_BATCH_GLU=0 GGML_CUDA_KQ_ROWS=0 for a clean comparison.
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

// sm_80..sm_89 (incl. Ada) and the K-quant / IQ types upstream sends to the few-row kernel (UD files mix Q5_K, Q6_K and IQ3_S
// into Q4_K / IQ4_XS bodies); Q8_0 keeps its own verify routes. Other architectures keep the existing routes.
static inline bool g15_verify_mma_applies(const ggml_type type, const int cc) {
    return g15_verify_mma_on() && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER &&
           (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q5_K ||
            type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL);
}
