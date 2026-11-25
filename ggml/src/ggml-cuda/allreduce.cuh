#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// Execute a fused AllReduce (sum) + replicated residual ADD epilogue across 2 devices:
//   dsts[i] = fl(residuals[i] + fl(partials[0] + partials[1]))
// Active only when GGML_CUDA_AR_FUSE_ADD=1; returns false to decline so the caller
// runs the stock allreduce + separate ADD.
// Caller precondition: partials[i] has no consumer other than this ADD.
// Aliasing: dsts[i] may alias partials[i] or residuals[i] (exact base match) or be disjoint;
// partial overlap and partials[i] == residuals[i] are declined.
bool ggml_cuda_ar_allreduce_add(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** partials,
    ggml_tensor           ** residuals,
    ggml_tensor           ** dsts);

