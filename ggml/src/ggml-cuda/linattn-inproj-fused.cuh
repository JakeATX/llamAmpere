#pragma once

// Fused multi-projection linear-attention input projection for Ampere+ CUDA (sm_80+).
// Executes 2..6 projections sharing a contiguous F32 activation [K, T] (1 <= T <= 8)
// in a single kernel launch:
//   - Standard quantized codecs (Q4_0..Q8_0, MXFP4, Q2_K..Q6_K, IQ1_S..IQ4_XS) with
//     optional BF16/F16/F32 companion projections (e.g. Decay, Beta): quantizes X to Q8_1
//     once per K-tile directly in shared memory (zero global Q8_1 scratch, zero extra launch).
//   - AI65NL + BF16/F16/F32 mixed groups: executes all AI65NL slabs (DP4A at T=1, IMMA at
//     T=2..8) and all BF16/F16/F32 rows in one unified grid launch.
//
// Controlled by GGML_CUDA_LINATTN_FUSE6 (default ON on sm_80+; =0 or LLAMA_DEFAULTS=legacy off).

#include "common.cuh"
#include "ggml.h"

#include <cstdint>

static constexpr int GGML_CUDA_LINATTN_FUSE6_MAX_PROJS = 6;

bool ggml_cuda_linattn_fuse6_enabled();

// Graph-optimize pass: group up to 6 eligible MUL_MAT projections sharing the same
// contiguous F32 activation [K, T] contiguously (respecting GLU adjacency, in-place
// write hazards, and optional multi-GPU barriers). Returns count of moved nodes.
typedef bool (*ggml_cuda_linattn_barrier_fn_t)(const ggml_tensor * node, void * user_data);

int ggml_cuda_linattn_inproj_optimize(
        ggml_cgraph * cgraph,
        ggml_cuda_linattn_barrier_fn_t is_barrier = nullptr,
        void * barrier_ud = nullptr);

// Eval-time dispatcher: attempts to fuse a contiguous run of 2..6 MUL_MAT nodes starting
// at cgraph->nodes[node_idx] into a single launch. Returns (n_fused - 1) nodes to skip,
// or 0 if declined.
int ggml_cuda_try_linattn_inproj_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int node_idx);

// Direct launch entry point for unit tests and microbenchmarks (2..6 MUL_MAT dst tensors
// sharing the same src[1] activation). Returns true if launched.
bool ggml_cuda_linattn_inproj_launch(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n_proj);

// Telemetry counter for tests/logging.
int64_t ggml_cuda_linattn_fuse6_dispatch_count();
void    ggml_cuda_linattn_fuse6_reset_count();
