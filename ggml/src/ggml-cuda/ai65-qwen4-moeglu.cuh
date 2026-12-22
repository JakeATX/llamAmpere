#pragma once

#include "common.cuh"

// Fused AI65NL (type 131) MoE gate + up + SwiGLU for Qwen 4 and arbitrary shapes:
//   MUL_MAT_ID(w_gate [K, M, E], x, ids)
//   MUL_MAT_ID(w_up   [K, M, E], x, ids)
//   GGML_OP_GLU(SWIGLU, gate, up) -> [M, n_used, n_tok]
//
// Shapes: K % 128 == 0, M % 16 == 0, n_used * n_tok <= 64, T = 1..8, ne11 in {1, n_used}.
// Features:
//   - Single shared WHT256 (or WHT128) + per-128 INT8 activation quantize launch.
//   - 3-stage private per-warp cp.async.cg + L2::evict_first ring (D=3).
//   - Warp-ballot routing (zero ids_helper, zero zero_skipped launch, OOB/skip zeroing).
//   - 2 warps/CTA default on small/medium grids (eliminates M=512 wave cliff).
//   - LUT mode auto-selected by K (1 = __ldg zero-SMEM-LUT + zero-CTA-barrier for K <= 1024;
//     2 = 4 KB SMEM LUT for K > 1024; 3 = 64 B register fold via env override).
//   - Kill switch: GGML_CUDA_AI65NL_MOE_GLU=0 (also gated by GGML_CUDA_AI65NL=0).
//   - Tuning knobs: GGML_CUDA_AI65NL_MOE_GLU_LUT=0|1|2|3, _NW=0|1|2|4, _L2=0|1.
bool ggml_cuda_ai65_qwen4_moeglu_enabled();

using ai65_qwen4_moeglu_is_local_fn = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);

// Returns node skip count (2 when [i..i+2] matched) if fused; 0 if declined.
// When ctx == nullptr, performs structural matching only (used by graph_optimize for alloc deps).
int ggml_cuda_try_fuse_ai65_qwen4_moeglu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph * cgraph,
        int i,
        ai65_qwen4_moeglu_is_local_fn is_local = nullptr);

int64_t ggml_cuda_ai65_qwen4_moeglu_count();
