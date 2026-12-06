#pragma once

#include "common.cuh"

// GGML_OP_LSA_R2_MASS SJ-KVaRN 4/4 K-only scorer (opt-in LLAMA_LSA_R2_SJ=1, needs LLAMA_LSA_R2_FUSED=1).
bool ggml_cuda_lsa_r2_sj_supported(const ggml_tensor * op, int device);
void ggml_cuda_lsa_r2_sj(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
