#pragma once

#include "common.cuh"

// [Q4_AI4_MOE_GLU] Opt-in (GGML_CUDA_Q4_AI4_MOE_GLU=1, default off): fuses separate AI+ routed-expert
// MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GGML_OP_GLU(SWIGLU) into a single direct-grouped kernel
// (AIT4_U / AIT3_U / AIT2_U, T = 1..8, n_used * n_tok <= 64) with optional fused H256 int8 epilogue
// written straight into ctx.ai_prep_cache for the downstream down_exps MUL_MAT_ID.
bool ggml_cuda_q4_ai4_moeglu_enabled();

using q4_ai4_moeglu_is_local_fn = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);

// Returns node skip count (2 when [i..i+2] matched) if fused; 0 if declined.
// When ctx == nullptr, performs structural matching only (used by graph_optimize for alloc deps).
int ggml_cuda_try_fuse_q4_ai4_moeglu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph * cgraph,
        int i,
        q4_ai4_moeglu_is_local_fn is_local = nullptr);
