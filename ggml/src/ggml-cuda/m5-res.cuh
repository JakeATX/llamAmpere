#pragma once

#include "common.cuh"

// [M5-RES] fused Mistral 5 Nano residual: write of one sublayer + read(s) + RMS norm of the next (GGML_OP_M5_RES)
bool     ggml_cuda_m5_res_supported(const ggml_tensor * op);
void     ggml_cuda_m5_res(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
uint64_t ggml_cuda_m5_res_launch_count(int device);
