#pragma once

#include "common.cuh"

// Clean-room Ampere (sm_86) INT8 Tensor-Core (m16n8k32.s8) prefill & DP4A decode
// QSA sparse attention indexer for Q8_0 and Q4_0 block-32 keys (d=128, 4 blocks/key),
// with optional orthogonal 128-point Walsh-Hadamard transform (WHT-128).
// Kill switches: GGML_CUDA_QSA_Q8_TC=0 (disables both Q8_0 and Q4_0), GGML_CUDA_QSA_Q4_TC=0 (Q4_0 only).
// Optional 1-pass Q8 ablation knob: GGML_CUDA_QSA_Q8_TC_SINGLE=1 (default 0 = split-INT8 Q, ~2e-11 NMSE).

bool ggml_cuda_qsa_q8_tc_enabled();
bool ggml_cuda_qsa_q4_tc_enabled();

// Returns true iff the CUDA Q8_0/Q4_0 TC/DP4A path can safely execute a WHT-128 rotated LIGHTNING_INDEXER op (op_params[0] & 1).
bool ggml_cuda_qsa_q8_tc_supports_rot(int device, const ggml_tensor * dst);

// Ampere m16n8k32.s8 Tensor-Core prefill indexer for (n_embd=128, n_head=4, k->type=Q8_0|Q4_0, n_batch>=8).
// Returns true if handled; false falls through to existing lightning-indexer dispatch untouched.
bool ggml_cuda_qsa_prefill_q8_tc_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst);

// Streaming DP4A decode indexer for (n_embd=128, n_head=4, eff_k_type=Q8_0|Q4_0, 1<=n_batch<=8).
// Supports direct-gather Q8_0 (krows != nullptr) and contiguous Q8_0/Q4_0 K tensors (krows == nullptr).
// Returns true if handled; false falls through to existing lightning-indexer dispatch untouched.
bool ggml_cuda_qsa_decode_q8_dp4a_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst,
        ggml_type                   eff_k_type,
        const char                * kp,
        size_t                      kstride,
        size_t                      kstream,
        const int32_t             * krows,
        bool                        rows_skip_dead);

// True when the WHT-128 query rotation path can serve a rotated lightning indexer node on this device
// (NVIDIA, 128-wide query rows): any indexer path then scores the rotated keys from the rotated query.
bool ggml_cuda_qsa_wht128_rotate_supported(int device, const ggml_tensor * dst);
