#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// Opt-in batched recurrent commit and zero-snapshot verify replay helpers for Qwen4 GDN layers.
// Default OFF; GGML_CUDA_Q4_GDN_FAST_COMMIT=1 enables batched commits and ping-pong zero-snapshot verify.
bool ggml_cuda_q4_gdn_fast_commit_enabled();
void ggml_cuda_q4_gdn_fast_commit_log_engaged(const char * detail);

// Proc-address exposed wrapper for external callers (libllama) via ggml_backend_reg_get_proc_address.
bool ggml_backend_cuda_q4_gdn_fast_commit_enabled();

// 1-launch all-layer batched copy across recurrent state / conv / checkpoint / ingredient tensors.
// Each op runs on 1 CTA with uint4/uint32/uint8 transfer and overlap-safe ordering.
bool ggml_backend_cuda_q4_gdn_fast_commit_copies(
        ggml_backend_t        backend,
        ggml_tensor * const * dst_tensors,
        const size_t        * dst_offs,
        const size_t        * dst_strides,
        ggml_tensor * const * src_tensors,
        const size_t        * src_offs,
        const size_t        * src_strides,
        const size_t        * bytes_per_row,
        const uint32_t      * n_rows,
        int                   n_ops);

// 1-launch all-layer conv-window extract + commit for TREE1SEQ across r_l and p_l layers.
bool ggml_backend_cuda_q4_gdn_fast_commit_conv(
        ggml_backend_t        backend,
        ggml_tensor * const * dst_tensors,
        ggml_tensor * const * src_tensors,
        const uint32_t      * conv_ch,
        const uint32_t      * n_keep,
        const uint8_t       * is_ple,
        int                   n_layers,
        const uint32_t      * dst_rows,
        int                   n_snap,
        const int32_t       * r_conv_idxs,
        int                   n_r_idxs,
        const int32_t       * p_conv_idxs,
        int                   n_p_idxs);

// 1-launch all-layer F32 GDN state replay & commit (S_v = 128, non-KDA) across all active GDN layers.
// Supports:
//   - multi-plane snapshot output (n_snap > 1, k_ckpt_step == -1, ingr_dst == nullptr)
//   - single final-state output (n_snap == 1) with optional gdn_replay checkpoint & ingr copy
bool ggml_backend_cuda_q4_gdn_fast_commit_ssm(
        ggml_backend_t        backend,
        ggml_tensor * const * s_in_tensors,
        const size_t        * s_in_offs,
        ggml_tensor * const * ingr_tensors,
        const size_t        * ingr_offs,
        ggml_tensor * const * s_out_tensors,
        ggml_tensor * const * s_ckpt_tensors,
        const size_t        * s_ckpt_offs,
        ggml_tensor * const * ingr_dst_tensors,
        const size_t        * ingr_dst_offs,
        const uint32_t      * hv_per_layer,
        const uint32_t      * ingr_w_per_layer,
        int                   n_layers,
        const int32_t       * step_rows,
        int                   n_steps,
        const uint32_t      * snap_rows,
        int                   n_snap,
        int                   k_ckpt_step,
        int                   k_emit_ingr,
        int                   ingr_off_b);
