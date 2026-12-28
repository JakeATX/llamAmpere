#pragma once

#include "common.cuh"
#include "ai4-kern.cuh"

#include <cstdint>

// [MOEGROUP] SM 8.0+ (Ampere RTX 3090/Ti) direct-grouped MoE expert kernel for verify widths 2..8
// (n_pairs = n_used * n_tok <= 64), selected by GGML_CUDA_AI4_EXP_TURBO_GROUP_SMALL=2.
// Bit-identical to exp_turbo_direct_s8 across AIT4_U, AIT3_U, AIT2_U and all direct_cfg modes.
void ggml_cuda_ai4_exp_dgroup_dispatch(
        ggml_type t,
        int xsh,
        int direct_cfg,
        const uint8_t * W,
        const int8_t * xq,
        const float * xs,
        float * Y,
        int M,
        int K,
        int n_used,
        int n_tok,
        const ai4k::idmap & idm,
        cudaStream_t stream);

bool ggml_cuda_ai4_exp_dgroup_nosplit_try(
        ggml_type t,
        int xsh,
        int direct_cfg,
        const uint8_t * W,
        const int8_t * xq,
        const float * xs,
        float * Y,
        int M,
        int K,
        int n_used,
        int n_tok,
        const ai4k::idmap & idm,
        cudaStream_t stream);
