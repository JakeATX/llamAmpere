#pragma once

// Residual-corrected 2-pass INT8 high-precision activation path (~15-16-bit effective
// precision: x_rot ~= s_hi * q_hi + s_lo * q_lo) for output head (output.weight) and
// high-bit dense projections (GGML_TYPE_AI8H / GGML_TYPE_AI65NL) on Ampere SM 8.0+.
//
// Fuses both quantization passes into a single weight-load / single weight-decode pass
// by interleaving [q_hi, q_lo] as adjacent B-columns in mma.sync.aligned.m16n8k32.s8:
// each thread receives dot(w, q_hi) and dot(w, q_lo) for the same (row, token) in
// adjacent accumulator lanes with zero shuffles and half the FP32 accumulator registers.
//
// Kill switches (respect LLAMA_DEFAULTS=legacy when unset):
//   GGML_CUDA_HIGHPREC_HEAD_ACT=0|1   (default 1, or 0 under LLAMA_DEFAULTS=legacy)
//   GGML_CUDA_HIGHPREC_HEAD_MAX_N=N   (default 16; 0 = uncapped; caps head high-prec to decode/verify widths)
//   GGML_CUDA_HIGHPREC_DENSE_ACT=0|1  (default 0)

#include "common.cuh"

#include <cstdint>

bool ggml_cuda_highprec_act_head_on();
bool ggml_cuda_highprec_act_dense_on();
int64_t ggml_cuda_highprec_act_head_max_n();

// True if `src0` is a dense (ne[2]==1, ne[3]==1) AI8H or AI65NL matrix targeted by
// the current GGML_CUDA_HIGHPREC_{HEAD,DENSE}_ACT policy and batch width `n_tok`
// (n_tok <= 0 ignores the head batch-width cap). Never matches routed MoE
// (MUL_MAT_ID / ne[2]>1) or <= 5-bit formats.
bool ggml_cuda_highprec_act_handles(const ggml_tensor * src0, int64_t n_tok = 0);

// Attempts to run dense MUL_MAT (AI8H or AI65NL) via the residual-corrected INT8
// IMMA path. Returns false if disabled by policy, unsupported CC/shape, or (for AI8H
// at N==1) when the existing exact-FP32 inline-WHT path should run instead.
bool ggml_cuda_highprec_act_mul_mat_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Attempts to run a group of 2..8 dense AI8H or AI65NL MUL_MAT nodes sharing src1
// with a single shared 2-pass residual activation quantization launch.
bool ggml_cuda_highprec_act_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n);

// Diagnostics: 0 = AI8H fires, 1 = AI65NL fires, 2 = total fires.
uint64_t ggml_cuda_highprec_act_fire_count(int which);
void     ggml_cuda_highprec_act_fire_reset();
