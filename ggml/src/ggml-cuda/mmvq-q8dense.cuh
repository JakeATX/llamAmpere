#pragma once

// NANO-CLIMB unit A: batch-1 (single-token) Q8_0 x q8_1 dense mat-vec for Ampere (sm_86+).
// Gated behind LLAMA_NANO_Q8MV=1 (default OFF).

#include "common.cuh"
#include "ggml-nano-q8mv.h"

#include <cstdint>

#define Q8DENSE_MAX_GROUP 8

bool ggml_cuda_q8dense_enabled();
bool ggml_cuda_q8dense_splitk_enabled();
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

// Fire counters for test/gate verification.
void    ggml_cuda_q8dense_note_normq();
int64_t ggml_cuda_q8dense_single_count();
int64_t ggml_cuda_q8dense_group_count();
int64_t ggml_cuda_q8dense_concat3_count();
int64_t ggml_cuda_q8dense_cta_sk_count();
int64_t ggml_cuda_q8dense_splitk_count();
int64_t ggml_cuda_q8dense_persistent_count();
int64_t ggml_cuda_q8dense_normq_count();
int64_t ggml_cuda_q8dense_any_count();

// Direct raw-buffer launch helpers for standalone micro-benchmarks (tests/bench-nano-q8mv.cu).
bool ggml_cuda_q8dense_launch_raw(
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

bool ggml_cuda_q8dense_launch_group_raw(
    const void * const * vx,
    const float        * x,
    float * const      * dst,
    const int64_t      * nrows,
    int                  n,
    int64_t              K,
    int                  device,
    cudaStream_t         stream);
