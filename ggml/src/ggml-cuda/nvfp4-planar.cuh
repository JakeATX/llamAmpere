#pragma once
// Opt-in (GGML_CUDA_NVFP4_PLANAR=1, default OFF) runtime planar 16B-aligned NVFP4 MoE decode.
// Device kernels live in nvfp4-planar-kern.cuh and are compiled only in nvfp4-planar.cu.

#include "common.cuh"
#include "nvfp4moe.cuh"

#include <cstdint>

bool     ggml_cuda_nvfp4_planar_enabled();
uint64_t ggml_cuda_nvfp4_planar_generation();
int64_t  ggml_cuda_nvfp4_planar_launch_count();
bool     ggml_cuda_nvfp4_planar_active();

// True if tensor itself is currently stored in planar layout.
bool ggml_cuda_nvfp4_planar_is(const ggml_tensor * tensor);
// True if tensor or its view_src root base is currently stored in planar layout.
bool ggml_cuda_nvfp4_planar_any(const ggml_tensor * tensor);

// Shape/stride eligibility for lazy graph-time in-place repack (Inkling 3D NVFP4 expert shapes only).
bool ggml_cuda_nvfp4_planar_shape_ok(const ggml_tensor * tensor);

// Lifecycle and buffer coherence hooks (all O(1) no-ops when flag is OFF).
void ggml_cuda_nvfp4_planar_on_view(const ggml_tensor * view_tensor);
void ggml_cuda_nvfp4_planar_ensure_blocks(const ggml_tensor * tensor);
void ggml_cuda_nvfp4_planar_on_buffer_clear(ggml_backend_buffer_t buffer);
void ggml_cuda_nvfp4_planar_on_buffer_free(ggml_backend_buffer_t buffer);
void ggml_cuda_nvfp4_planar_on_ctx_free(const ggml_backend_cuda_context * ctx);

// Synchronous in-place conversions (caller ensures tensor is in a plain CUDA buffer on device).
// pack_inplace returns true if tensor is now planar (false if denied, ineligible, or OOM).
bool ggml_cuda_nvfp4_planar_pack_inplace(const ggml_tensor * tensor, int device, cudaStream_t stream);
void ggml_cuda_nvfp4_planar_unpack_inplace(const ggml_tensor * tensor, cudaStream_t stream);

// Low-level out-of-place repack/unpack helpers.
void ggml_cuda_nvfp4_repack_planar(const void * src, void * dst, int64_t K, int64_t R, int64_t E, cudaStream_t stream);
void ggml_cuda_nvfp4_unpack_planar(const void * src, void * dst, int64_t K, int64_t R, int64_t E, cudaStream_t stream);

// Fused planar MoE decode launch (T = 1..32, K = 2304, F = 1152, n_used = 8).
void ggml_cuda_nvfp4_planar_moe_launch(ggml_backend_cuda_context & ctx, const nvfp4moe_params & P);
