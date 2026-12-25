#pragma once

#include "common.cuh"

// Cooperative SMEM KV tile-sharing kernels for GGML_OP_SPARSE_MQA on Ampere+ (sm_80+).
//
// For decode and speculative verify (1 <= T <= 8, 1u/2u/4u multi-stream):
//   - 8 warps cooperatively load & dequantize 8 KV rows into 16 KB lane-major,
//     bank-conflict-free SMEM (less than half the 34 KB SMEM of the scalar kernel).
//   - Each warp holds 2 MQA query heads (Q, softmax state, and FP32 output accumulator)
//     permanently in registers (16 heads total, zero qs/Sc/Pm SMEM, only 2 barriers/tile),
//     sharing every decoded KV row across all 16 MQA heads with zero register spill.
//   - Splits lying entirely inside the SJ-KVaRN 4/4 sealed body run a branchless
//     sealed-only fast path with per-record metadata caching.
//   - Across T=2..8 verify tokens on the same stream, sorted ascending picks hit the
//     6 MB L2 cache on Ampere without any union-merge synchronization overhead.
//
// Toggle: GGML_CUDA_NANO_SMQA_COOP (default ON on sm_80+; =0 disables and falls back).

bool ggml_cuda_nano_smqa_coop_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
