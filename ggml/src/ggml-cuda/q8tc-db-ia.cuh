#pragma once

#include "common.cuh"
#include "q8a16-kern.cuh"

// Independent-accumulator (IA) variant of the SM 8.6 L2::evict_first Q8_0 Tensor Core matvec (mode 2 HILO only).
// Uses the exact stock IA sum order (q8tc-kern.cuh) with L2::evict_first streaming weight loads.
// Opt-in via GGML_CUDA_Q8TC_DB_IA=1 (default off; active only with GGML_CUDA_Q8TC_DB=1 and GGML_CUDA_Q8TC_IA=1).
bool ggml_cuda_q8tc_db_ia_enabled();
void ggml_cuda_q8tc_db_ia_launch(const q8a16_args & a, int T, int nb, cudaStream_t st);
