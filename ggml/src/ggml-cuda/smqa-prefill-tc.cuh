#pragma once

#include "common.cuh"

// Ampere (sm_80+) FP16 Tensor-Core Sparse-MQA prefill path (T > 8).
// Dispatched from ggml_cuda_sparse_mqa in sparse-mqa.cu.
// Controlled by GGML_CUDA_SMQA_PREFILL_TC (default ON on sm_80+; =0 disables).

bool ggml_cuda_smqa_prefill_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
