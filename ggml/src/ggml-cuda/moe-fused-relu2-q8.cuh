#pragma once

// Fused [softcap ->] relu^2 -> q8_1 for routed-expert down projections (GGML_CUDA_FUSED_RELU2_Q8, default on;
// =0 or LLAMA_DEFAULTS=legacy disables). The producer writes a quantized copy of the relu^2 output into a persistent
// per-context buffer; the MUL_MAT_ID consumer that runs right after it picks the copy up through
// ggml_cuda_moe_fused_act_lookup and skips its own activation quantization. The f32 relu^2 output is written too
// unless the MUL_MAT_ID is its only reader.

#include "common.cuh"

#define MOE_FUSED_LAYOUT_NONE    0
#define MOE_FUSED_LAYOUT_SOA     1
#define MOE_FUSED_LAYOUT_AOS     2
#define MOE_FUSED_LAYOUT_AOS_IQ4 3

// Structural match at node i: SCALE, TANH, SCALE, RELU, SQR, MUL_MAT_ID (returns 6) or RELU, SQR, MUL_MAT_ID
// (returns 3); 0 otherwise. The caller still has to check that the intermediates can be elided.
int ggml_cuda_moe_fused_relu2_q8_match(const ggml_cgraph * cgraph, int i);

// Runs the fused producer for a chain of n_chain nodes matched at node i. Returns false (nothing launched) when the
// path is off, not on stream 0, or no consumer would read the quantized copy. write_y = false skips the f32 output;
// the caller then has to run the MUL_MAT_ID itself and check ggml_cuda_moe_fused_act_unclaimed afterwards.
bool ggml_cuda_moe_fused_relu2_q8_run(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_chain, bool write_y);

// Whether the f32 output may be skipped at all (off after a consumer once missed the quantized copy, and while
// GGML_CUDA_NEMOTRON_MOE takes the MUL_MAT_ID with its f32 activation).
bool ggml_cuda_moe_fused_relu2_q8_elide_ok();

// After the MUL_MAT_ID ran: true when it did not pick up the quantized copy recorded for it (the record is dropped,
// and skipping the f32 output is turned off from then on).
bool ggml_cuda_moe_fused_act_unclaimed(ggml_backend_cuda_context & ctx, const ggml_tensor * mmid);

// Device pointer to the quantized activation of mmid->src[1] when it was produced in this graph eval with the
// given layout (MOE_FUSED_LAYOUT_*) and size; nullptr otherwise. Stream 0 only; the record is consumed.
char * ggml_cuda_moe_fused_act_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * mmid, int layout, size_t bytes);

// Grows the persistent buffers (fused activations and coalesced route maps) for cgraph; call outside stream capture.
void ggml_cuda_moe_fused_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// Releases every per-context buffer owned by the fused relu^2 and coalesced MMVQ paths.
void ggml_cuda_moe_fused_on_ctx_free(ggml_backend_cuda_context * ctx);
