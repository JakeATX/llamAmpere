#pragma once

#include "common.cuh"

// Fast 2-tile N=9..16 IMMA kernels for AIT4V_U2_512 (F_BITS=2) and AIT5V_U2_512 (F_BITS=3).
// Decodes each 16x512 weight block once to feed two full mma.sync.aligned.m16n8k32.u8.s8.s32
// N-tiles with hoisted uint4 Xq loads, L2::evict_first weight streaming, and wave/L1-aware
// occupancy selection:
//   - AIT4V: min_ctas=4 (79 regs, 6 CTAs/SM, 58% SMEM carveout -> 64 KiB L1 cache)
//   - AIT5V: min_ctas=5 when n_slabs > 5*n_sms (75 regs, 6 CTAs/SM, 1 wave on 6656x19968),
//            min_ctas=4 when n_slabs <= 5*n_sms (84 regs, 5 CTAs/SM, 58% SMEM -> 64 KiB L1)
//
// Kill switch: GGML_CUDA_AIT45_N16_2TILE=0 (default ON; respects LLAMA_DEFAULTS=legacy).

bool ggml_cuda_ait45_n16_2tile_enabled();

void ggml_cuda_ait45_n16_2tile_launch(
        int f_bits,
        const uint8_t * W,
        float * Y,
        int64_t ldy,
        int64_t M,
        int64_t N,
        int64_t K,
        const int8_t * Xq,
        const float * Xd,
        const float * Xs,
        cudaStream_t stream);
