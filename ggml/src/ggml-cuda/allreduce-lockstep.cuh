#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

// Lockstep capture-safe chunked AllReduce (GGML_CUDA_AR_LOCKSTEP=1).
// Uses a 3-slot staging/arrival ring and per-(slot, rank, block) monotonic
// device counters so consecutive ARs never share a slot, eliminating host
// cudaEventSynchronize and enabling whole-chain CUDA graph capture.
static constexpr int    GGML_CUDA_AR_LOCKSTEP_POOL_SIZE      = 3;
static constexpr size_t GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE = 64;
static constexpr int    GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS     = 8;

// Canonical 3-slot schedule for capturing n_ar >= 2 ARs into a CUDA graph:
//   ar_idx < n_ar - 1 : alternates 0, 1, 0, 1, ...
//   ar_idx == n_ar - 1: 1 (even n_ar) or 2 (odd n_ar >= 3).
// Guarantees first_slot (0) != last_slot (1 or 2) and no consecutive slot
// reuse inside a graph or across any graph-to-graph replay boundary.
static inline int ggml_cuda_ar_lockstep_graph_slot(int ar_idx, int n_ar) {
    if (n_ar >= 3 && (n_ar & 1) && ar_idx == n_ar - 1) {
        return 2;
    }
    return ar_idx & 1;
}

// Compute lean block and thread counts from payload wire size.
// Both GPUs derive identical geometry purely from (chunk_elems, wire_elem_bytes)
// so per-block arrival slots stay aligned.
void ggml_cuda_ar_lockstep_grid(
    size_t chunk_elems,
    size_t wire_elem_bytes,
    int  * n_blocks_out,
    int  * block_threads_out);

// Launch one lockstep chunked AllReduce kernel on `stream`.
// Arithmetic matches ggml_cuda_ar_kernel bit-for-bit; requires no host sync.
void ggml_cuda_ar_lockstep_launch(
    ggml_type        input_type,
    bool             use_bf16,
    const void     * sendbuf,
    void           * recvbuf,
    void           * host_mine,
    const void     * host_other,
    int              count,
    uint32_t       * dev_counter_mine,
    uint32_t       * arrival_mine,
    const uint32_t * arrival_other,
    cudaStream_t     stream);
