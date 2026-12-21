#pragma once

#include "ggml-backend.h"
#include "ggml-mtp-draft-ahead.h"

#include <cstddef>
#include <cstdint>

// Host embedding mapping modes returned by ggml_backend_cuda_mtp_draft_ahead_map_host():
enum ggml_mtp_ahead_host_map_mode : int32_t {
    GGML_MTP_AHEAD_HOST_MAP_NONE       = 0, // already pinned & mapped (e.g. CUDA_Host or existing pin); no cleanup
    GGML_MTP_AHEAD_HOST_MAP_REGISTERED = 1, // page-aligned ggml_cuda_host_register(); cleanup via ggml_cuda_host_unregister
    GGML_MTP_AHEAD_HOST_MAP_COPY       = 2, // pinned mapped host copy via cudaHostAlloc(); cleanup via cudaFreeHost
};

// Map a host-resident weight tensor (e.g. token_embd) for zero-VRAM GPU gather in k_mtp_ahead_prep.
bool ggml_backend_cuda_mtp_draft_ahead_map_host(
        ggml_backend_t  backend_dft,
        const void *    host_ptr,
        size_t          size,
        bool            known_pinned_buf,
        const void **   out_dev_ptr,
        void **         out_cleanup_ptr,
        int32_t *       out_cleanup_mode);

void ggml_backend_cuda_mtp_draft_ahead_unmap_host(
        void *          cleanup_ptr,
        int32_t         cleanup_mode);

// GPU Tail Speculative Draft-Ahead preparation kernels (LLAMA_MTP_DRAFT_AHEAD=1):
//   - k_mtp_ahead_prep (1 CTA): reads device verify token IDs + draft IDs + base_pos,
//     computes exact accepted_count, next_anchor_token, draft_pos = base_pos + accepted_count + 1,
//     populates private scratch tokens/embeddings/hidden states, and mirrors metadata to pinned host.
//   - k_mtp_ahead_fill_mask (multi-CTA vectorized uint4): fills the exact F16 attention mask
//     directly on device using the device-computed accepted_count (zero host sync).

bool ggml_backend_cuda_mtp_draft_ahead_prep(
        ggml_backend_t                    backend_dft,
        const ggml_mtp_ahead_params *     params,
        const int32_t *                   d_verify_ids,
        const float *                     d_verify_h,
        const float *                     d_carry_h,
        const void *                      tok_embd_ptr,
        bool                              tok_embd_is_host,
        ggml_tensor *                     t_dst_tokens,
        ggml_tensor *                     t_dst_embd,
        ggml_tensor *                     t_dst_h,
        ggml_tensor *                     t_dst_mask,
        ggml_mtp_ahead_meta *             d_meta,
        ggml_mtp_ahead_meta *             h_meta_pinned,
        const float *                     d_verify_p_probs,
        const int32_t *                   d_verify_p_cands,
        const ggml_mtp_ahead_pq_input *   d_pq);

int64_t ggml_cuda_mtp_draft_ahead_launch_count();
