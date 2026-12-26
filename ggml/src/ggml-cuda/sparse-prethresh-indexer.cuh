#pragma once

#include "common.cuh"

// (fork) LIGHTNING_INDEXER -> TOP_K in one pipeline that never writes the [n_kv, n_tokens] score matrix.
// A sampled threshold keeps a short candidate list per row, the top-k is selected exactly from it, and rows whose
// list overflows or underflows are redone by an exact multi-pass histogram select. Ampere / Ada only.
//
// GGML_CUDA_SPARSE_PRETHRESH: unset or 1 = on (LLAMA_DEFAULTS=legacy: off), 0 = off,
// 2 = on and every fused call is checked against the exact path outside CUDA graph capture.
// Only fuses at n_tokens >= 16 / 8 / 4 for 4 / 16 / 32+ heads (decode keeps the streaming scorers);
// GGML_CUDA_SPARSE_PRETHRESH_MIN_TOK=<n> overrides that floor for every head count.
// Only fuses at n_kv >= max(floor, 8 k). The floor is 16384, except 4 heads with int8-scored keys: 32768 / 65536 / 131072
// at n_tokens <= 64 / <= 256 / above, 4 heads with other keys: 65536 at n_tokens <= 64 and never above, 64 heads below
// 128 tokens: 32768. GGML_CUDA_SPARSE_PRETHRESH_MIN_KV=<n> replaces the floor for every shape.
// Q8_0 / Q4_0 keys at head dim 128 are scored on the int8 tensor cores with the arithmetic of the unfused 4-head
// int8 prefill scorer; GGML_CUDA_SPARSE_PRETHRESH_INT8=0 uses the f16-split scorer for them instead.

// 0 = off, 1 = on, 2 = on + runtime check
int ggml_cuda_sparse_prethresh_mode();

// The TOP_K node index that node i_lid (a LIGHTNING_INDEXER) can be fused into, or -1. Stateless: graph_optimize and
// the graph evaluator get the same answer for the same graph.
int ggml_cuda_sparse_prethresh_match(const ggml_cgraph * cgraph, int i_lid, int device);

// Graph evaluator hook. True when node i was handled here (an indexer computed later by its top-k, or the top-k that
// ran the fused pipeline) and must be skipped. allow_unplanned = false limits it to indexers graph_optimize elided.
bool ggml_cuda_sparse_prethresh_eval(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool allow_unplanned);

// Runs the fused pipeline for a TOP_K whose indexer was elided. Aborts if it cannot.
void ggml_cuda_sparse_prethresh_run_elided(ggml_backend_cuda_context & ctx, ggml_tensor * topk);

// Test hooks, exposed through ggml_backend_reg_get_proc_address.
//   mode: -1 = follow the env, 0/1/2 as GGML_CUDA_SPARSE_PRETHRESH
//   bias: -1 = follow GGML_CUDA_SPARSE_PRETHRESH_TEST_BIAS, 0 = none, 1 = force every row to underflow, 2 = to overflow
//   dump: 1 = also write the fused scorer's dense scores into the indexer tensor when it is allocated
void ggml_backend_cuda_sparse_prethresh_set_test(int mode, int bias, int dump);
// the smallest n_tokens fused for this head count (GGML_CUDA_SPARSE_PRETHRESH_MIN_TOK or the per-head default)
int ggml_backend_cuda_sparse_prethresh_min_tok(int n_head);
// the smallest n_kv fused for this shape (GGML_CUDA_SPARSE_PRETHRESH_MIN_KV or the measured per-shape floor, at least 8 k;
// INT_MAX = never); type is the key ggml_type
int ggml_backend_cuda_sparse_prethresh_min_kv(int n_head, int n_tok, int k, int d, int type);
// 1 when the fused pipeline can run on this device (NVIDIA sm_80..sm_89 with sm_80+ device code)
int ggml_backend_cuda_sparse_prethresh_device_ok(int device);
// stats[0] rows, [1] candidates kept, [2] rows that took the exact fallback, [3] fused calls; reset = 1 zeroes them after reading
void ggml_backend_cuda_sparse_prethresh_get_stats(int device, uint64_t * stats, int reset);
// Captures one fused run of topk (inputs already computed) into a CUDA graph and replays it: 0 or the CUDA error.
int ggml_backend_cuda_sparse_prethresh_capture_test(ggml_backend_t backend, ggml_tensor * topk, int replays);
