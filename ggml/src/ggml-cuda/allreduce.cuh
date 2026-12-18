#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>
#include <cstdint>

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

// Same as ggml_cuda_ar_allreduce, with optional per-device next MUL_MAT node hints
// (next_mm[0..1], may be nullptr or contain nullptr entries) for extra-CTA L2 weight
// pre-warming when GGML_CUDA_AR_L2PF=1 (default off).
GGML_BACKEND_API bool ggml_cuda_ar_allreduce_l2pf(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors,
    ggml_tensor           ** next_mm);

// Lockstep capture-safe mode helpers (GGML_CUDA_AR_LOCKSTEP=1).
// Capture schedule requires n_ar >= 2 chunked ARs per graph so first_slot (0)
// never equals last_slot (1 or 2). Eager lockstep ARs stay in slots {1, 2}, so
// eager <-> graph replay transitions need no host sync. No-ops when lockstep is off.
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_lockstep(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_p2p(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_q8(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_q8_rot_enabled(); // GGML_CUDA_AR_Q8_ROT=1: rotated Q8 wire (allreduce-wire-q8.cu)
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_mapped(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API size_t ggml_cuda_ar_pipeline_p2p_vram_bytes(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_l2pf(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_fuse_norm(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_fuse_add(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_p2p_sized(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API size_t ggml_cuda_ar_pipeline_p2p_min_bytes(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API bool ggml_cuda_ar_pipeline_is_tag3(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API size_t ggml_cuda_ar_pipeline_buf_bytes(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API size_t ggml_cuda_ar_pipeline_copy_threshold(const ggml_cuda_ar_pipeline * pipeline);
// [TSP35-POOL8] slot ring size: > 0 = event-wait pool (cudaStreamWaitEvent), < 0 = host-sync ring of -n slots, 0 = no pipeline
GGML_BACKEND_API int  ggml_cuda_ar_pipeline_pool_size(const ggml_cuda_ar_pipeline * pipeline);

// Launch & epoch-reset counters for test engagement verification.
GGML_BACKEND_API uint64_t ggml_cuda_ar_fuse_norm_launch_count();
GGML_BACKEND_API void     ggml_cuda_ar_fuse_norm_reset_launch_count();
GGML_BACKEND_API uint64_t ggml_cuda_ar_tag3_ar_launch_count();
GGML_BACKEND_API void     ggml_cuda_ar_tag3_ar_reset_launch_count();
GGML_BACKEND_API uint64_t ggml_cuda_ar_tag3_fn_launch_count();
GGML_BACKEND_API void     ggml_cuda_ar_tag3_fn_reset_launch_count();
GGML_BACKEND_API uint64_t ggml_cuda_ar_tag3_epoch_reset_count();
GGML_BACKEND_API void     ggml_cuda_ar_tag3_epoch_reset_reset_count();

// Test-only helper to prime tag3 device counters and host epoch-use counts near 65535
// so 16-bit tag wrap (both eager epoch reset and in-kernel graph wrap) can be verified
// deterministically without running 65,535 iterations.
GGML_BACKEND_API void ggml_cuda_ar_tag3_set_wrap_test_state(
    ggml_cuda_ar_pipeline * pipeline,
    uint32_t                counter_val,
    uint64_t                host_epoch_uses,
    bool                    clear_stage);
// Calls that took the P2P path / the host-staged path so far (GGML_CUDA_AR_P2P=3 size gate test hook).
GGML_BACKEND_API void ggml_cuda_ar_pipeline_path_counts(const ggml_cuda_ar_pipeline * pipeline, uint64_t * n_p2p, uint64_t * n_host);

// Bounded peer wait (GGML_CUDA_AR_TIMEOUT_MS=<ms>, default off): bitmask of ranks
// whose AR kernel gave up waiting for the peer (bits 0-7 chunked kernel, 8-15
// lockstep kernel).  0 when no timeout fired or the bound is off.  The next
// ggml_cuda_ar_allreduce() aborts with a named message when it is nonzero.
GGML_BACKEND_API uint32_t ggml_cuda_ar_pipeline_error(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_capture_begin(ggml_cuda_ar_pipeline * pipeline, int n_ar);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_capture_end(ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_capture_abort(ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API int  ggml_cuda_ar_lockstep_capture_idx(const ggml_cuda_ar_pipeline * pipeline);
GGML_BACKEND_API void ggml_cuda_ar_lockstep_note_graph_replay(ggml_cuda_ar_pipeline * pipeline, int n_ar);

// Return the compute stream owned by a CUDA/HIP backend without accessing internal
// ggml_backend_cuda_context methods from external test binaries.
GGML_BACKEND_API cudaStream_t ggml_cuda_ar_backend_stream(ggml_backend_t backend);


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

// Check whether the 2-GPU fused BF16-wire AllReduce + Residual ADD + RMSNorm * gamma
// kernel (GGML_CUDA_AR_FUSE_NORM=1) can run on this boundary.
GGML_BACKEND_API bool ggml_cuda_ar_fuse_norm_fits(
    const ggml_cuda_ar_pipeline * pipeline,
    ggml_tensor * const         * partials,
    ggml_tensor * const         * residuals,
    ggml_tensor * const         * res_dsts,
    ggml_tensor * const         * rms_norms,
    ggml_tensor * const         * gammas,
    ggml_tensor * const         * norm_dsts);

// Execute fused 2-GPU BF16-wire AllReduce + Residual ADD + RMSNorm * gamma:
//   res_dsts[i]  = fl(residuals[i] + fl(bf16(partials[0]) + bf16(partials[1])))
//   norm_dsts[i] = rsqrtf(mean(res_dsts[i]^2) + eps) * res_dsts[i] * gammas[i]
// Active only when GGML_CUDA_AR_FUSE_NORM=1 (uses compact tag3 1-way push when
// GGML_CUDA_AR_TAG3=1 is also enabled, otherwise untagged 3-slot device-counter ring).
// Returns false to decline so the caller runs unfused allreduce + ADD + RMS_NORM + MUL.
GGML_BACKEND_API bool ggml_cuda_ar_allreduce_add_rms_norm(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** partials,
    ggml_tensor           ** residuals,
    ggml_tensor           ** res_dsts,
    ggml_tensor           ** rms_norms,
    ggml_tensor           ** gammas,
    ggml_tensor           ** norm_dsts);

// GGML_CUDA_AR_FUSE_SANDWICH=1: fused 2-GPU BF16-wire AllReduce for sandwich-norm blocks (Gemma):
//   R = (rms_norm(P0 + P1) * gamma_post + X) [* out_scale],  M = rms_norm(R) * gamma_pre
// Writes R (res_dsts) and M (norm_dsts) only; out_scales entries may be nullptr (no multiplier).
// Returns false to decline so the caller runs the unfused allreduce and graph nodes.
GGML_BACKEND_API bool ggml_cuda_ar_sandwich_norm_fits(
    const ggml_cuda_ar_pipeline * pipeline,
    ggml_tensor * const         * partials,
    ggml_tensor * const         * gammas_post,
    ggml_tensor * const         * residuals,
    ggml_tensor * const         * out_scales,
    ggml_tensor * const         * res_dsts,
    ggml_tensor * const         * rms_posts,
    ggml_tensor * const         * rms_pres,
    ggml_tensor * const         * gammas_pre,
    ggml_tensor * const         * norm_dsts);

GGML_BACKEND_API bool ggml_cuda_ar_allreduce_sandwich_norm(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** partials,
    ggml_tensor           ** gammas_post,
    ggml_tensor           ** residuals,
    ggml_tensor           ** out_scales,
    ggml_tensor           ** res_dsts,
    ggml_tensor           ** rms_posts,
    ggml_tensor           ** rms_pres,
    ggml_tensor           ** gammas_pre,
    ggml_tensor           ** norm_dsts);

