#pragma once
// Width-stable verify (GGML_CUDA_WSTABLE bit 32): slices 9..64-column output head (Q8_0, rows > 16384),
// fused BF16 MoE router, plain 2D BF16 controller/gate matmuls, and GGML_OP_LOOP_GATE into width-5 launches.

#include "common.cuh"
#include "topk-moe.cuh"

// Q8_0 output head (rows >= 16385, T in 9..64) sliced into width 4..8 nk-dense-tc (or q8a16) launches.
bool ggml_cuda_wstable_head_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor       * dst);

// Plain 2D BF16 MUL_MAT (T in 9..64, MMF route) sliced into width 4..8 mmvf launches (keeps F32 activations).
bool ggml_cuda_wstable_bf16_mm_try(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor       * dst);

// Fused Inkling BF16 router (n_rows in 9..64) sliced into width 4..8 routert launches.
bool ggml_cuda_wstable_router_on();
bool ggml_cuda_wstable_router_try(
    ggml_backend_cuda_context &     ctx,
    const ggml_tensor *             w,
    const ggml_tensor *             y,
    ggml_tensor *                   logits,
    ggml_tensor *                   weights,
    ggml_tensor *                   ids,
    const ggml_tensor *             clamp,
    const ggml_tensor *             scale,
    const ggml_tensor *             bias,
    const ggml_cuda_topk_moe_args & args);

// Max width for GGML_OP_LOOP_GATE split when bit 32 is enabled (0 when off).
int ggml_cuda_wstable_loop_gate_max_t();
