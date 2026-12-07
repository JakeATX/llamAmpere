#pragma once

#include "ggml.h"
#include "ggml-backend-impl.h"

#include <cstdint>

struct ggml_backend_cuda_context;

// Opt-in / default-ON CUDA graph fusions for Qwen4 DFlash2 draft LM head + top-k + selector packing:
//   Stage A (GGML_CUDA_DFLASH2_HEAD_TOPK, default 0): batched T=1..16 Q4_0/Q6_K/Q8_0 LM head
//     + optional positive scale + exact top-k (k <= 32) + unary gather + optional shortlist id remap.
//   Stage B (GGML_CUDA_DFLASH2_SEL_FAST,  default 1): fused DFlash2 selector scoring & lattice packing
//     (FILL -> anchor/candidate GET_ROWS(Q8_0/F32) -> gate MUL -> MUL_MAT -> ADD -> CAST -> CONCAT -> PAD -> CONCAT).

bool ggml_cuda_dflash2_head_topk_enabled();
bool ggml_cuda_dflash2_sel_fast_enabled();

uint64_t ggml_cuda_dflash2_head_fire_count();
uint64_t ggml_cuda_dflash2_sel_fire_count();

void ggml_cuda_dflash2_sel_optimize(
        ggml_cgraph *                        cgraph,
        ggml_backend_graph_optimize_params * params);

int ggml_cuda_try_fuse_dflash2_sel(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i);
