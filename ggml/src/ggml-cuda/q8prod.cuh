#pragma once

#include "common.cuh"

// [Q8PROD] Producer-side q8_1 activation quantization into ctx.q8_cache.
// Opt-in via GGML_CUDA_Q8PROD=1 (or =check for GPU bit-exactness trap against reference + quantize_row_q8_1_cuda).
// Default OFF: base graph, kernels, and q8_cache behavior remain byte-identical.

enum ggml_cuda_q8prod_want {
    GGML_CUDA_Q8PROD_WANT_NONE    = 0,
    GGML_CUDA_Q8PROD_WANT_PLAIN   = 1,
    GGML_CUDA_Q8PROD_WANT_SWIZZLE = 2,
};

using ggml_cuda_q8prod_classify_fn = ggml_cuda_q8prod_want (*)(
        const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);

// 0 = off (default), 1 = on, 2 = check (bit-compare trap on GPU)
int ggml_cuda_q8prod_mode();

// Returns the CUDA device index of a CUDA backend buffer, or -1 for null / non-CUDA buffers (defined in ggml-cuda.cu).
int ggml_cuda_buffer_device(ggml_backend_buffer_t buffer);

void ggml_cuda_q8prod_eval_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_q8prod_eval_end(ggml_backend_cuda_context & ctx);
void ggml_cuda_q8prod_unpin_side(ggml_backend_cuda_context & ctx);

// Handles standalone producer nodes (GGML_OP_DSV4_HC_PRE, GGML_OP_UNARY SILU, GGML_OP_SCALE).
// side_begin..side_end is the next upcoming side-stream run (or -1 if none); side_limit is the start
// of the following side-stream run (or cgraph->n_nodes).
bool ggml_cuda_q8prod_try_node(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        int side_begin, int side_end, int side_limit,
        ggml_cuda_q8prod_classify_fn classify);

// Handles fused [GATEDNORM] (RMS_NORM -> MUL -> SIGMOID|SILU -> MUL) when its downstream consumer wants q8_1.
bool ggml_cuda_q8prod_try_gated_norm(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * norm, const ggml_tensor * weight, const ggml_tensor * gate,
        ggml_tensor * out, bool is_silu, ggml_cuda_q8prod_classify_fn classify);
