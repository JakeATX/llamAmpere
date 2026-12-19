#pragma once

#include "common.cuh"
#include "ggml-moe-onegraph.h"

// Exact router-first overlapped MoE miss copy for ONEGRAPH (LLAMA_NANO_EXACT_PF=1, default off).
// Replaces separate speculative prefetch + synchronous demand copies with one unified two-phase
// mechanism on a dedicated high-priority non-blocking copy stream, fully CUDA-graph capturable:
//   - op_mode == 2 (BEGIN): forks exact copy stream after router top-k, runs host LRU plan +
//     vectorized 16-byte PCIe miss copy concurrently with mixer + shared expert, records ev_done.
//   - op_mode == 3 (WAIT):  joins ev_done on compute stream immediately before routed MUL_MAT_ID,
//     verifies all slots < n_slots, copies final slot vector, and updates exact-PF counters.

void ggml_cuda_moe_og_exact_begin(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_moe_og_exact_wait(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_moe_og_exact_wait_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_moe_og_exact_wait_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_moe_og_exact_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// B4 + S4: scan cgraph for EXACT_BEGIN nodes; if present, pre-create per-context high-priority copy stream
// and events BEFORE cudaStreamBeginCapture and mark this context's active graph as exact-PF (false otherwise).
void ggml_cuda_moe_og_exact_prepare_capture(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// S4: true iff THIS context's current graph contains exact-PF nodes (never process-wide).
bool ggml_cuda_moe_og_exact_ctx_has_graph(const ggml_backend_cuda_context * ctx);

// Should-Fix #3: remember per-graph-key node-priority requirement across graph sharing & executable recreation.
void ggml_cuda_moe_og_exact_mark_graph_key(const ggml_backend_cuda_context * ctx, uint64_t graph_key, bool has_exact);
bool ggml_cuda_moe_og_exact_graph_key_has_prio(const ggml_backend_cuda_context * ctx, uint64_t graph_key);

// B4: true iff THIS context currently has an unjoined exact-PF copy stream (never device-global).
bool ggml_cuda_moe_og_exact_pending(const ggml_backend_cuda_context & ctx);

// B4: join any unjoined exact-PF copy stream owned by THIS context before cudaStreamEndCapture.
void ggml_cuda_moe_og_exact_graph_end(ggml_backend_cuda_context & ctx);

// B4: synchronize and destroy exact-PF stream/events owned by `ctx` (called from ~ggml_backend_cuda_context).
void ggml_cuda_moe_og_exact_free(const ggml_backend_cuda_context * ctx);

// Synchronize the exact-PF copy stream owned by `backend` (for teardown / tests).
void ggml_backend_cuda_moe_og_exact_sync(ggml_backend_t backend);
