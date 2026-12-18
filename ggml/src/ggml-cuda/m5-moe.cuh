#pragma once

#include "common.cuh"

// GGML_OP_M5_MOE (Mistral 5 Nano routed experts: up, tanh-clamped squared ReLU, down; no gate matrix). Contract in ggml.h
// (ggml_m5_moe_experts / ggml_m5_moe_act / ggml_m5_moe_reduce), design and switches in m5-moe.cu.
//
// EXPERTS runs one ticketed kernel (up + activation + down for all routes of up to 8 tokens, hot and cold group in the
// same launch) for MXFP4 weights (NVFP4 behind LLAMA_M5_MOE_NVFP4=1); other formats and larger batches use the plain
// mul_mat_id kernels with the ACT and REDUCE modes between them (graph level, see llama-m5-moe.h).
bool ggml_cuda_m5_moe_supported(const ggml_tensor * op, int cc);
void ggml_cuda_m5_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// launches enqueued on a device, by mode (GGML_M5_MOE_EXPERTS / ACT / REDUCE); the EXPERTS count is per kernel launch
// (1 per op in the default single-launch mode, 2 with LLAMA_M5_MOE_SPLIT=1). Test hook.
uint64_t ggml_cuda_m5_moe_dispatch_count(int device, int mode);
