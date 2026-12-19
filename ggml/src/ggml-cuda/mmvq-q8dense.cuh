#pragma once

// NANO-CLIMB unit A: batch-1 (single-token) Q8_0 x F32 dense mat-vec for Ampere (sm_86+).
// Gated behind LLAMA_NANO_Q8MV=1 (default OFF).

#include "common.cuh"
#include "ggml-nano-q8mv.h"

#include <cstdint>

#define Q8DENSE_MAX_GROUP 8

bool ggml_cuda_q8dense_enabled();
GGML_BACKEND_API bool ggml_cuda_q8dense_splitk_enabled();
bool ggml_cuda_q8dense_device_ok_id(int device);
bool ggml_cuda_q8dense_weight_ok(const ggml_tensor * w, const ggml_tensor * mm = nullptr);

// Single batch-1 MUL_MAT: dst = src0 (Q8_0, [K, M]) x src1 (F32, [K, 1]).
// Returns false (launching nothing) when disabled or ineligible.
bool ggml_cuda_q8dense_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor       * dst,
    bool                force_enable = false);

// Grouped batch-1 MUL_MAT: dsts[k] = src0_k (Q8_0) x src1_k (F32, [K, 1]), 1 <= n <= Q8DENSE_MAX_GROUP.
// check_only = true only checks eligibility without launching.
bool ggml_cuda_q8dense_group(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * const       * dsts,
    int                         n,
    bool                        check_only,
    bool                        force_enable = false);

// Fused 3-way sibling projection + dim-0 concat:
//   dst[0 .. M0) = w0 x src1, dst[M0 .. M0+M1) = w1 x src1, dst[M0+M1 .. M0+M1+M2) = w2 x src1
// Matches NemoChonk linear-attention concat(concat(wq(x), wk(x), 0), wv(x), 0) in one launch.
bool ggml_cuda_q8dense_concat3(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * w0,
    const ggml_tensor * w1,
    const ggml_tensor * w2,
    const ggml_tensor * src1,
    ggml_tensor       * dst,
    bool                force_enable = false);

// Direct raw-buffer launch helpers for standalone micro-benchmarks (tests/bench-nano-q8mv.cu).
// Pointer alignment contract (enforced at entry; returns false without launching if violated):
//   - vx / vx[k]: 16-byte aligned Q8_0 weights (K >= 256, K % 256 == 0 -> 272 B row multiple)
//   - x:          16-byte aligned F32 activation
//   - dst/dst[k]: natural F32 alignment (alignof(float) == 4; odd-row concat offsets remain legal)
//   - partials:   when non-null, natural F32 alignment (alignof(float) == 4)
GGML_BACKEND_API bool ggml_cuda_q8dense_launch_raw(
    const void  * vx,
    const float * x,
    float       * dst,
    float       * partials,
    size_t        partials_floats,
    int64_t       K,
    int64_t       M,
    int           device,
    bool          allow_split_k,
    cudaStream_t  stream);

GGML_BACKEND_API bool ggml_cuda_q8dense_launch_group_raw(
    const void * const * vx,
    const float        * x,
    float * const      * dst,
    const int64_t      * nrows,
    int                  n,
    int64_t              K,
    int                  device,
    cudaStream_t         stream);

// Test-only qualification helper: verifies raw unaligned rejection (without launching when run_launches==false)
// and, when run_launches==true, verifies odd-row (+4 B) aligned raw launch (boundary sentinels + byte identity
// vs aligned M=17 launch, copying the 17 results into out_odd_17 if non-null), cold CUDA-graph capture persistent
// launch (cache cleared -> 8 CTA/SM fallback, cache remains 0 during capture) into dst_cold, and eager warmed
// occupancy persistent launch into dst_warm (requiring a genuine cudaOccupancyMaxActiveBlocksPerMultiprocessor
// measurement rather than a cached fallback; reports blocks/SM in *out_warm_blks and *out_occ_measured).
bool ggml_cuda_q8dense_test_cold_vs_warm_and_align(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w,
    const ggml_tensor         * x,
    ggml_tensor               * dst_cold,
    ggml_tensor               * dst_warm,
    bool                        run_launches,
    int                       * out_warm_blks,
    bool                      * out_occ_measured,
    float                     * out_odd_17);
