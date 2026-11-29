#pragma once
// NEONKERN-AI65: sm_80/sm_86 int8 tensor-core AI65NL (6.625 bpw, type 131) MoE decode/verify kernels.
//
// Two paths, both gated by GGML_CUDA_AI65NL_MOE_TC (default ON = 1; =0 disables and restores baseline)
// and master kill switch GGML_CUDA_AI65NL (default ON = 1; =0 disables all AI65NL kernels):
//   1. Fused Inkling MoE (T = 1..8, K = 2304, F = 1152, n_used = 8):
//      gate_up + optional s_gu + SITU + inline FWHT128/INT8 act quant + down + optional s_dn -> P.e_out.
//      Zero ids_helper, zero intermediate gu_out/act DRAM traffic, zero extra VRAM (reuses act scratch).
//   2. Generalized standalone MUL_MAT_ID (n_used * n_tok <= 64, any K % 128 == 0, M % 16 == 0):
//      In-CTA warp-ballot routing, multi-slab per-warp 3-stage cp.async.cg + L2::evict_first ring,
//      zero ids_helper, zero zero_skipped launch, full dup/skip/stride/ne11 parity.

#include "nvfp4moe.cuh"

struct ggml_backend_cuda_context;
struct ggml_tensor;

bool    ggml_cuda_nk_ai65_tc_enabled();
bool    ggml_cuda_nk_ai65_tc_supported(int cc, int64_t K, int64_t F, int64_t n_used);
bool    ggml_cuda_nk_ai65_tc_accepts(const nvfp4moe_params & P);
bool    ggml_cuda_nk_ai65_tc_launch(const nvfp4moe_params & P, cudaStream_t stream);
int64_t ggml_cuda_nk_ai65_tc_count();

bool    ggml_cuda_nk_ai65_id_tc_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * y_into);
int64_t ggml_cuda_nk_ai65_id_tc_count();
