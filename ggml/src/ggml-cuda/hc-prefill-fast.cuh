#pragma once

#include "common.cuh"

// Lossless Ampere prefill fusion for Qwen4 Hyper-Connections:
//   [DSV4_HC_POST ->] RMS_NORM -> MUL(gamma) -> RESHAPE -> MUL_MAT(Q8_0 down[_inject]) ->
//   SCALE -> [VIEW] -> SILU -> MUL_MAT(Q8_0|Q6_K up) -> RESHAPE -> DSV4_HC_PRE(gated)
//
// Eliminates the 128 MB FP32 xn write + read-back, quantize_mmq_q8_1 launches,
// 128 MB FP32 gate write + read-back, and dsv4_hc_pre_f32 launch using exact block-32
// Q8_1 activations and Ampere IMMA (magic-float bias, zero I2F).
//
// Kill switch: GGML_CUDA_HC_PREFILL_FAST=0 (default ON).
// Returns the number of extra cgraph nodes consumed (>= 0), or -1 if declined.
using ggml_cuda_hc_pf_is_local_fn = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);

int ggml_cuda_try_fuse_hc_prefill(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        ggml_cuda_hc_pf_is_local_fn is_local);

// Fusions launched so far; fine = only those with at least one 15-bit input (GGML_CUDA_HC_PREFILL_BITS != 8).
int64_t ggml_cuda_hc_prefill_count(bool fine);

// Pool bytes of the fusion that ends at this DSV4_HC_PRE node, in allocation order, for the borrowed scratch plan. Returns the
// number of sizes: 0 at the default 8 bits (that plan stays as it was) and for other nodes.
int ggml_cuda_hc_prefill_fine_scratch(const ggml_tensor * hc_pre, size_t (&bytes)[3]);
