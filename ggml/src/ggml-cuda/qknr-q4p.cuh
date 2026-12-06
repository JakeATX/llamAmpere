#pragma once

#include "common.cuh"

#include <cstdint>
#include <unordered_map>
#include <vector>

// [Q4P-QKNR] Opt-in fused Q/K per-head RMS-norm + RoPE (+ KV cache store) for Qwen4 full-attention
// (QSA) layers, indexer Q, and MTP layer at T = 1..8 tokens (GGML_CUDA_Q4P_QKNR=1|check, default off).
//
// Combines up to four regions into a single 256-thread/CTA kernel launch (1 CTA per head/token slice):
//   1. Q: RMS_NORM + MUL(attn_q_norm) + ROPE (IMRoPE/MRoPE/NeoX/Norm, strided input from Qcur_full)
//   2. K: RMS_NORM + MUL(attn_k_norm) + ROPE (same modes, optional F32 Kcur output elision when dead)
//   3. cpy_k: SET_ROWS into F16/F32 cache or SJ-KVaRN ROT256 TQ6_0 (+ F16 sink mirror) directly from K
//   4. cpy_v: SET_ROWS into F16/F32 cache or SJ-KVaRN ROT256 TQ6_0 (+ F16 sink mirror)
// Also handles standalone RMS_NORM + MUL + ROPE (e.g. indexer_q [128, 4, T]), K + cpy_k [+ cpy_v]
// (MTP catch-up), and standalone cpy_k + cpy_v pairs.
//
// Uses exact block_reduce<SUM, 256> norm order, exact rope_yarn/rope_multi float math, and exact
// SJ-KVaRN 256-pt WHT + TQ6_0 pack -> bit-identical (0 ULP) to the unfused CUDA ops.

using q4p_qknr_tensor_pred_t   = bool (*)(const ggml_tensor *);
using q4p_qknr_add_alloc_dep_t = void (*)(void *, ggml_tensor *, ggml_tensor *);

int     ggml_cuda_q4p_qknr_mode();
int64_t ggml_cuda_q4p_qknr_count();

// Fusion matcher + dispatch (returns nodes to skip >= 0 on match, or -1 if declined).
int ggml_cuda_try_fuse_q4p_qknr(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i,
        const ggml_cgraph *         full_g,
        q4p_qknr_tensor_pred_t      is_view_or_noop,
        q4p_qknr_tensor_pred_t      is_kv_stream);

// graph_optimize hook: keep inputs and earlier outputs live until the last fused node (any_width=true).
void ggml_cuda_q4p_qknr_add_alloc_deps(
        const ggml_cgraph *      cgraph,
        void *                   user_data,
        q4p_qknr_add_alloc_dep_t add_alloc_dep,
        q4p_qknr_tensor_pred_t   is_view_or_noop,
        q4p_qknr_tensor_pred_t   is_kv_stream);

// [QKVSIDE] hook: when GGML_CUDA_Q4P_QKNR!=0 and T<=8, extend a Q/K/V side group with immediately
// following cpy_k + cpy_v so Q + K + cpy_k + cpy_v fuse into one launch on the side stream.
void ggml_cuda_q4p_qknr_extend_qkv_side(
        const ggml_cgraph *                                  g,
        const std::unordered_map<const ggml_tensor *, int> & idx,
        const std::unordered_map<const ggml_tensor *, int> & n_use,
        int                                                  q_seed,
        int                                                  k_seed,
        int                                                  v_seed,
        int                                                  gate_seed,
        std::vector<int> &                                   nodes,
        std::vector<const ggml_tensor *> &                   ext,
        int &                                                insert_at,
        int &                                                first_use,
        q4p_qknr_tensor_pred_t                               is_view_or_noop,
        q4p_qknr_tensor_pred_t                               is_kv_stream,
        q4p_qknr_tensor_pred_t                               side_input_needs_keep);
