#pragma once

#include "ggml.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
typedef struct      ggml_backend_buffer * ggml_backend_buffer_t;
typedef struct             ggml_backend * ggml_backend_t;

// Tensor allocator
struct ggml_tallocr {
    ggml_backend_buffer_t buffer;
    void * base;
    size_t alignment;
    size_t offset;
};

GGML_API struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer);
GGML_API enum ggml_status    ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor);

// Graph allocator
/*
  Example usage:
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());

    // optional: create a worst-case graph and reserve the buffers to avoid reallocations
    ggml_gallocr_reserve(galloc, build_graph(max_batch));

    // allocate the graph
    struct ggml_cgraph * graph = build_graph(batch);
    ggml_gallocr_alloc_graph(galloc, graph);

    printf("compute buffer size: %zu bytes\n", ggml_gallocr_get_buffer_size(galloc, 0));

    // evaluate the graph
    ggml_backend_graph_compute(backend, graph);
*/

// special tensor flags for use with the graph allocator:
//   ggml_set_input(): all input tensors are allocated at the beginning of the graph in non-overlapping addresses
//   ggml_set_output(): output tensors are never freed and never overwritten

typedef struct ggml_gallocr * ggml_gallocr_t;

GGML_API ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft);
GGML_API ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs);
GGML_API void           ggml_gallocr_free(ggml_gallocr_t galloc);

// pre-allocate buffers from a measure graph - does not allocate or modify the graph
// call with a worst-case graph to avoid buffer reallocations
// not strictly required for single buffer usage: ggml_gallocr_alloc_graph will reallocate the buffers automatically if needed
// returns false if the buffer allocation failed
// ggml_gallocr_resrve_n_size writes the buffer sizes per galloc buffer that would be allocated by ggml_gallocr_reserve_n to sizes
GGML_API bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph * graph);
GGML_API void ggml_gallocr_reserve_n_size(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
GGML_API bool ggml_gallocr_reserve_n(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

// automatic reallocation if the topology changes when using a single buffer
// returns false if using multiple buffers and a re-allocation is needed (call ggml_gallocr_reserve_n first to set the node buffers)
GGML_API bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph);

GGML_API size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id);

// Plan the graph without touching any buffer: true when the plan fits the current private buffers, so backing it
// frees and grows nothing. ggml_gallocr_reserve_planned then backs the plan (same result as ggml_gallocr_reserve_n,
// without planning the graph a second time).
GGML_API bool ggml_gallocr_plan_fits(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids);
// Dry-run plan for buffer_id under hypothetical external chunk capacities without binding or allocating buffers.
// Restores the allocator's chunk limits afterwards. Returns true when every tensor fits in <= n_chunks chunks within chunk_limits.
GGML_API bool ggml_gallocr_plan_fits_limits(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    int buffer_id,
    const size_t * chunk_limits,
    int n_chunks,
    size_t * chunk_used,
    int * n_chunks_used);
GGML_API bool ggml_gallocr_reserve_planned(ggml_gallocr_t galloc);

// Let galloc adopt the donor's compute buffers when they are large enough instead of allocating its own.
// Only valid when the two allocators' graphs never execute concurrently (the caller must synchronize).
GGML_API void ggml_gallocr_set_donor(ggml_gallocr_t galloc, ggml_gallocr_t donor);
// Keep host compute buffers private when sharing a donor (device buffers stay shared; host inputs can be
// written on CPU without racing an in-flight donor graph on another stream). Applies on subsequent reserves.
GGML_API void ggml_gallocr_set_donor_skip_host(ggml_gallocr_t galloc, bool skip_host);
GGML_API bool ggml_gallocr_shares_buffer(ggml_gallocr_t galloc, int buffer_id);
// Bind caller-owned compute storage. Discard prior graph tensors and synchronize their work before changing the binding.
// Oversized graphs fail; NULL restores normal allocation. The buffer must outlive the binding.
GGML_API bool ggml_gallocr_set_buffer(ggml_gallocr_t galloc, int buffer_id, ggml_backend_buffer_t buffer);
GGML_API bool ggml_gallocr_set_buffers(ggml_gallocr_t galloc, int buffer_id, ggml_backend_buffer_t * buffers, int n_buffers);
// Incremented when a recipient grows this (donor) allocator's buffers: graphs it allocated before are stale and must be
// allocated again (ggml_gallocr_alloc_graph) before they are computed.
GGML_API uint64_t ggml_gallocr_get_epoch(ggml_gallocr_t galloc);
// fork ROUNDPREP: also increment the epoch whenever the allocator replaces one of its own buffers (default off)
GGML_API void ggml_gallocr_set_epoch_on_realloc(ggml_gallocr_t galloc, bool enable);

// Utils
// Create a buffer and allocate all the tensors in a ggml_context

// returns the size of the buffer that would be allocated by ggml_backend_alloc_ctx_tensors_from_buft. returns 0 on failure
GGML_API size_t                       ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
// returns NULL on failure or if all tensors in ctx are already allocated or zero-sized
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend);

#ifdef  __cplusplus
}
#endif
