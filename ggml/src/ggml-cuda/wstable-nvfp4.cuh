#pragma once
// Width-stable verify bit 2 (GGML_CUDA_WSTABLE & 2): routed NVFP4 experts (T = 9..64).

#include "common.cuh"
#include "nvfp4moe.cuh"

bool ggml_cuda_wstable_nvfp4_moe_accepts(int cc, int64_t K, int64_t F, int64_t n_used, int64_t T);
bool ggml_cuda_wstable_nvfp4_moe_launch(const nvfp4moe_params & P, cudaStream_t stream);
bool ggml_cuda_wstable_nvfp4_mmid_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
