#pragma once

#include "common.cuh"
#include "q8a16-kern.cuh"

// Double-buffered SM 8.6 Q8_0 Tensor Core matmul (T=4..8, K multiple of 256):
//   - 2-stage cp.async pipeline (overlaps next chunk fetch with all 32 HMMA.16816.F32)
//   - L2::evict_first cache policy on streaming Q8_0 weight chunks
//   - Bit-identical HILO FP32-precision math to k_q8tc3
//   - Optional wide-M head support via GGML_CUDA_Q8TC_DB_HEAD=1
// Opt-in via GGML_CUDA_Q8TC_DB=1 (default off until verified).
bool ggml_cuda_q8tc_db_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, int tc_mode);
