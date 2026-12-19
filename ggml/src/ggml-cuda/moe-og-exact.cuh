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

// Pre-create per-device high-priority copy stream and fork/done events BEFORE cudaStreamBeginCapture.
void ggml_cuda_moe_og_exact_reserve(int device);

// Safety join before cudaStreamEndCapture in case a partial/truncated graph emitted BEGIN without WAIT.
void ggml_cuda_moe_og_exact_graph_end(ggml_backend_cuda_context & ctx);

// True once any device has reserved/activated exact-PF (used to preserve node priorities in CUDA graphs).
bool ggml_cuda_moe_og_exact_active_device();

// True if `device` currently has an unjoined BEGIN waiting for its matching WAIT.
bool ggml_cuda_moe_og_exact_pending(int device);

// Synchronize the exact copy stream for a backend before teardown or cache suspend/resize.
void ggml_backend_cuda_moe_og_exact_sync(ggml_backend_t backend);
