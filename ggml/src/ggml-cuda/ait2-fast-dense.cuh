#pragma once

#include "common.cuh"

// [AIT2_FAST_DENSE] Register-streaming exact 2-bit trellis dense GEMV for AIT2_U2_512 (N == 1).
// Eliminates the shared-memory weight ring, cp.async, per-chunk scale reloads, and IMMA
// overhead by streaming 16-byte coalesced uint4 tile slices directly into registers and
// accumulating exact int8 dots with dp4a.s32.s32 (one fp16 scale load per 512-K block).
//
// GGML_CUDA_AIT2_FAST_DENSE=1 turns it on (off by default).

bool ggml_cuda_ait2_fast_dense_enabled();

bool ggml_cuda_ait2_fast_dense_try(
        ggml_backend_cuda_context & ctx,
        ggml_type t,
        const uint8_t * W,
        const int8_t  * xq,
        const float   * xs,
        float         * y_out,
        int M, int N, int K,
        int xsh);
