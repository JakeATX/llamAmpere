#pragma once

#include "common.cuh"
#include "q8a16-kern.cuh"

// Single-stage SM 8.6 Q8_0 Tensor Core matvec with L2::evict_first weight streaming (T = MINT..8, K multiple of 256):
//   - Matches k_q8tc3 shared-memory footprint and CTA occupancy (3 warps / 4 CTAs/SM or 6 warps / 2 CTAs/SM)
//   - L2::evict_first cache policy on streaming Q8_0 weight chunks
//   - Bit-identical mode 1 / mode 2 (HILO) math to k_q8tc3; optional IA variant via GGML_CUDA_Q8TC_DB_IA=1
//   - Optional wide-M head support via GGML_CUDA_Q8TC_DB_HEAD=1
// Opt-in via GGML_CUDA_Q8TC_DB=1 (default off until verified).
bool ggml_cuda_q8tc_db_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, int tc_mode);
