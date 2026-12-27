#pragma once

#include "common.cuh"

// Clean-room 2-stage Chunk-Parallel Householder WY prefill path for GGML_OP_GDP_NET (D=128, DV=64, R=3).
// Dispatched from ggml_cuda_gdp_net in gdp-net.cu for T >= 16 (lens == nullptr, sequential arithmetic mode); the
// split-BF16 path (GGML_CUDA_GDP_WY_BF16) takes T >= 16, the TF32/FP32 path needs T >= 32.
// Controlled by GGML_CUDA_GDP_WY_PREFILL (default ON unless LLAMA_DEFAULTS=legacy; =0 disables).

bool ggml_cuda_gdp_prefill_wy_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Sequential continuation from token t_start to the end of every sequence (D=128, DV=64): writes attn rows
// t >= t_start and the snapshot slots in that range, reading the state at t_start from state_in.
void ggml_cuda_gdp_wy_launch_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * state_in, int64_t t_start);

// Test hook: a value >= 0 overrides GGML_CUDA_GDP_WY_PREFILL / GGML_CUDA_GDP_WY_TF32 / GGML_CUDA_GDP_WY_BF16 for later
// launches, -1 restores the environment value. Graphs captured earlier keep the kernels they captured.
void ggml_cuda_gdp_wy_set_override(int prefill, int tf32, int bf16);

// Eager launches since process start (all devices): path 0 = TF32/FP32 WY, 1 = split-BF16 WY. Graph replays do not count.
int64_t ggml_cuda_gdp_wy_launches(int path);
