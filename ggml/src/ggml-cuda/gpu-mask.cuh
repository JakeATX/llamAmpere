#pragma once

#include "ggml-backend.h"
#include "ggml-gpu-mask.h"

#include <cstdint>

// Vectorized multi-CTA GPU-side causal and sliding-window attention mask generation
// (LLAMA_NANO_GPU_MASK=1 / GGML_CUDA_GPU_MASK=1). Supports F16 and F32 contiguous masks,
// by-value inline row descriptors for T <= 32 (zero host sync, graph-capture safe),
// mapped ring fallback for T > 32, and device-counter mode for CUDA graph replay.

bool ggml_backend_cuda_gpu_mask_fill_rows(
        ggml_backend_t            backend,
        ggml_tensor *             dst,
        const ggml_gpu_mask_row * rows,
        int64_t                   n_rows,
        int64_t                   n_kv);

bool ggml_backend_cuda_gpu_mask_fill_counter(
        ggml_backend_t                backend,
        ggml_tensor *                 dst,
        const ggml_gpu_mask_counter * d_ctr,
        int64_t                       n_rows,
        int64_t                       n_kv);

int64_t ggml_cuda_gpu_mask_launch_count();
