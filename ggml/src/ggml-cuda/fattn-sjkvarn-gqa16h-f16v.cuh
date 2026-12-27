#pragma once

#include "common.cuh"

// Fast Ampere sm_86 single-pass GQA-16-per-half (packed basis128 GQA-32) SJ-KVaRN 4/4 verify reader:
//   - K: 284 TOPS INT8 IMMA (mma.m16n8k32.s32.u8.s8.s32) directly on 4-bit K codes
//   - V: 142 TFLOPS full-rate FP16-accum HMMA (mma.m16n8k16.f16.f16.f16.f16) into T_CH acc_h[2][8] (32 regs, 0 B spills)
// Env: GGML_SJKVARN_GQA16H_F16V=1 (default on; =0 kill switch -> FP32 HMMA V)
bool ggml_cuda_fattn_sj_kvarn_gqa16h_f16v_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int half);
