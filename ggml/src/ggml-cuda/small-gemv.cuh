#pragma once

#include "common.cuh"

// [SMALLGEMV] Constant-trip-count K=2048 small GEMVs for T <= 4 (GGML_CUDA_SMALLGEMV=1, default off).
// Bit-identical (0 ULP) replacements for:
//   - mul_mat_vec_f (T = 1..4, BF16 / F32 weights, K = 2048, nrows <= 512)
//   - frows_kernel  (T = 2..4, BF16 F32-order / F32 weights, K = 2048, nrows <= 512, NT = 128)
//   - shexp_gate_kernel (T = 1..4, F32 gate row K = 2048, fused sigmoid + mul + add)

bool ggml_cuda_small_gemv_try_frows(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_small_gemv_try_mmvf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_small_gemv_try_shexp_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * y,
        const ggml_tensor * x, const ggml_tensor * other, ggml_tensor * dst);

int64_t ggml_cuda_small_gemv_count();
int64_t ggml_cuda_small_gemv_router_count();
int64_t ggml_cuda_small_gemv_shexp_count();

// [ROUTERGATE] Router GEMV + shared-expert gate row in one launch (GGML_CUDA_ROUTERGATE=1, default off).
// Extends small-gemv.cu at K = 2048, T = 1..4 with 0-ULP bit-identity vs switch off:
//   - Fused shexp_gate mode (GGML_CUDA_SHEXP_GATE=1): block nrows computes the gate dot + sigmoid in exact
//     shexp_gate_kernel order into a persistent device slot; ggml_cuda_try_fuse_shexp_gate consumes it later
//     with a pure elementwise apply kernel (no w_gate/cur reload, no dot product, no barrier, no expf).
//   - Standalone mode (GGML_CUDA_SHEXP_GATE=0 or standalone MUL_MAT): block nrows computes the F32 gate row
//     in exact mmvf / frows order directly into gate_mm->data (when memory-safe), skipping gate_mm when reached.

enum ggml_cuda_rg_route {
    GGML_CUDA_RG_ROUTE_MMVF  = 0,
    GGML_CUDA_RG_ROUTE_FROWS = 1,
};

bool ggml_cuda_routergate_enabled();
bool ggml_cuda_frows_bf16_native_128(int prec);
void ggml_cuda_routergate_eval_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_routergate_eval_end(ggml_backend_cuda_context & ctx, bool graph_failed);
void ggml_cuda_routergate_ctx_free(const ggml_backend_cuda_context * ctx);

bool ggml_cuda_routergate_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * router_w, const ggml_tensor * y, ggml_tensor * router_dst,
        const ggml_tensor * gate_w, ggml_tensor * gate_mm,
        ggml_cuda_rg_route route, bool use_shexp_mode);

bool ggml_cuda_routergate_is_pending(const ggml_tensor * gate_mm);
bool ggml_cuda_routergate_try_skip(ggml_backend_cuda_context & ctx, const ggml_tensor * node);
bool ggml_cuda_routergate_try_consume_shexp(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate_mm,
        const ggml_tensor * x, const ggml_tensor * other, ggml_tensor * dst);

int64_t ggml_cuda_routergate_count();
int64_t ggml_cuda_routergate_shexp_count();
int64_t ggml_cuda_routergate_skip_count();
