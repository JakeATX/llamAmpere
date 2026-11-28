#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
GGML_BACKEND_API ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
GGML_BACKEND_API void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
GGML_BACKEND_API bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// Lockstep capture-safe mode helpers (GGML_CUDA_AR_LOCKSTEP=1).
// Capture schedule requires n_ar >= 2 chunked ARs per graph so first_slot (0)
// never equals last_slot (1 or 2). If transitioning from eager to graph replay
// without an intervening sync, ensure the preceding eager AR did not end on
// slot 0. No-ops when lockstep mode is off.
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_lockstep(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_capture_begin(ggml_cuda_ar_pipeline * pipeline, int n_ar);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_capture_end(ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_note_graph_replay(ggml_cuda_ar_pipeline * pipeline, int n_ar);


