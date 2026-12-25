#pragma once

#include "common.cuh"

// [NANO-AIF25-FAST] Dedicated sm_80+ routed-expert AIF25_V3 kernels for Mistral 5 Nano:
//   1. GGML_CUDA_NANO_AIF25_W8 (default ON, =0 kill switch):
//      8-warp IMMA.16832.S8 ballot-dedup down-projection (K >= 2048, K % 1024 == 0, T = 1..8,
//      n_routes <= 64, SPAN = 256). Cuts K=4096 serial chunks/warp from 11 (3-warp) to 4 (8-warp)
//      with constant-stride SpanStepper and 100% SM warp occupancy.
//   2. GGML_CUDA_NANO_AIF25_UP_PREQ (default ON, =0 kill switch):
//      Pre-quantized WHT256+Q8_1 up-projection for K = 768, M % 32 == 0, T = 2..8, n_routes <= 64,
//      SPAN = 256. Quantizes the <= 8 input latent rows once per layer (~1 us) instead of repeating
//      inline WHT + 2*cnt barriers inside every CTA, and preserves exact 3-chain FFMA reduction
//      order (0-ULP bit-exact to k_nano_aif25_small_tn).

bool ggml_cuda_nano_aif25_down_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const int8_t              * x_q8,
        const float2              * x_ds,
        const ggml_tensor         * ids,
        ggml_tensor               * dst,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11);

bool ggml_cuda_nano_aif25_up_preq_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * ids,
        ggml_tensor               * dst);
