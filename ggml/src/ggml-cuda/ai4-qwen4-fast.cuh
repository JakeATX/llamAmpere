#pragma once

#include "common.cuh"
#include "ai4-kern.cuh"

// [Q4_AI4_FAST] Native AmpInt+ sm_86 decode fast paths for Qwen4-35B-A3B (4.25 bpw / 3.73 bpw):
//   - AIT4_U2_512 / AIT3_U2_512 / AIT2_U2_512 dense decode (N = 1..8, WARPS = 4 = 1:1 block chunks,
//     2-stage cp.async.ca.16 warp ring, hoisted SMEM pointers, KT = 512/1024/2048/4096 specializations).
//   - Enables direct-grouped MoE dedup (exp_turbo_dgroup_s8) for Qwen4 routed experts (T = 2..8).
// Switch: GGML_CUDA_Q4_AI4_FAST=1 (default OFF; bit-identical to baseline when OFF).

bool ggml_cuda_q4_ai4_fast_enabled();

bool ggml_cuda_ai4_qwen4_fast_try(
        ggml_backend_cuda_context & ctx,
        ggml_type t,
        const uint8_t * W,
        const int8_t  * xq,
        const float   * xs,
        float         * y_out,
        int M, int N, int K,
        int xsh);
