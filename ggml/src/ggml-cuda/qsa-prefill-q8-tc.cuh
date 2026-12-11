#pragma once

#include "common.cuh"

// Clean-room Ampere (sm_86) INT8 Tensor-Core (m16n8k32.s8) prefill & DP4A decode
// QSA sparse attention indexer for Q8_0 block-32 pooled keys (d=128, 4 blocks/key),
// with optional orthogonal 128-point Walsh-Hadamard transform (WHT-128).
// Kill switch: GGML_CUDA_QSA_Q8_TC=0 (default ON).
// Optional 1-pass Q8 ablation knob: GGML_CUDA_QSA_Q8_TC_SINGLE=1 (default 0 = split-INT8 Q, ~2e-11 NMSE).

bool ggml_cuda_qsa_q8_tc_enabled();

// Returns true iff the CUDA Q8_0 TC/DP4A path can safely execute a WHT-128 rotated LIGHTNING_INDEXER op (op_params[0] & 1).
bool ggml_cuda_qsa_q8_tc_supports_rot(int device, const ggml_tensor * dst);

// Ampere m16n8k32.s8 Tensor-Core prefill indexer for (n_embd=128, n_head=4, k->type=Q8_0, n_batch>=8).
// Returns true if handled; false falls through to existing lightning-indexer dispatch untouched.
bool ggml_cuda_qsa_prefill_q8_tc_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst);

// Streaming DP4A decode indexer for (n_embd=128, n_head=4, eff_k_type=Q8_0, 1<=n_batch<=8).
// Supports both direct-gather (krows != nullptr) and contiguous Q8_0 K tensors (krows == nullptr).
// Returns true if handled; false falls through to existing lightning-indexer dispatch untouched.
bool ggml_cuda_qsa_decode_q8_dp4a_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst,
        const char                * kp,
        size_t                      kstride,
        size_t                      kstream,
        const int32_t             * krows,
        bool                        rows_skip_dead);

// Write a WHT-128 rotated copy of the lightning-indexer query rows (n_embd == 128): out has q's layout
// (same nb1/nb2/nb3) and each 128-float row is transformed with the same orthonormal Walsh-Hadamard used by
// the rotated Q8_0 pool (q8tc_wht128_warp). A rotated pool stores H*k, and (H*q).(H*k) == q.k, so any indexer
// kernel scores rotated keys correctly from the rotated copy. Returns false where the transform is unavailable.
bool ggml_cuda_qsa_wht128_rotate_q(
        ggml_backend_cuda_context & ctx,
        const float               * q,
        float                     * out,
        size_t                      nb1,
        size_t                      nb2,
        size_t                      nb3,
        int                         n_head,
        int                         n_batch,
        int                         n_stream);

// True when ggml_cuda_qsa_wht128_rotate_q can serve a rotated lightning indexer node on this device
// (NVIDIA, 128-wide query rows): any indexer path then scores the rotated keys from the rotated query.
bool ggml_cuda_qsa_wht128_rotate_supported(int device, const ggml_tensor * dst);
