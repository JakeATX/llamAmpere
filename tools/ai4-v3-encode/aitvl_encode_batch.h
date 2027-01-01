#pragma once

#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "ggml-aitvl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Batched multi-expert CUDA encoding interface (S7).
// Stacks B matching experts as [B * br, K] so beam, refine, scale fit, and feedback
// kernels fill Ampere RTX 30-series (sm_86) SMs instead of launching 16 CTAs per round.
//
// Kill switch:
//   AMP_ENC_BATCH=1  -> disable batching (effective B = 1).
//   AMP_ENC_BATCH=N  -> cap batch size at N (default 32 for AIT2V..AIT35V2, 16 for AIT4V/AIT5V).

struct AitvlEncCtx;

static constexpr int AITVL_BATCH_DEFAULT_B       = 32; // AIT2V..AIT35V2: 512 refine CTAs at br=16
static constexpr int AITVL_BATCH_AIT5V_DEFAULT_B = 16; // AIT4V/AIT5V: 28.6 KiB SMEM -> 3 CTAs/SM -> 256 CTAs

struct AitvlBatchExpert {
    const float * W_host                    = nullptr; // [M, K] row-major FP32
    const float * pis_host                  = nullptr; // optional [K] column pre-scaling (match presence across batch)
    const ai4_v3_hess_plan * col_plan       = nullptr; // column Hessian plan (matching mode across batch)
    const ai4_v3_row_hess_plan * row_plan   = nullptr; // optional row Hessian plan U_O (matching br across batch)
    ai4_v3_encode_opts opts{};                         // opts (use_ldlq, sink_cap must match across batch)
    uint8_t * dst_host                      = nullptr; // output slabs [(M/16) * sb]
    size_t dst_nbytes                       = 0;       // exact expected byte size
    int rc                                  = 0;       // per-expert result code (0 = ok)
    bool needs_retry                        = false;   // true if excluded from batch (mismatch / OOM / error)
};

struct AitvlBatchStats {
    int effective_B      = 0;
    int num_batches      = 0;
    int num_retries      = 0;
    int B_blk            = 0;
    int n_blk_h          = 0;
    int active_blks      = 0;
    bool has_full_U      = false;
    bool has_h_ldlq      = false;
    bool shared_col_plan = false;
    bool shared_row_plan = false;
    bool has_row_plan    = false;
    int beam_grid        = 0;
    int refine_grid      = 0;
    int scale_acc_grid   = 0;
    int decode_grid      = 0;
    int row_fb_grid_x    = 0;
    int row_fb_grid_y    = 0;
    int row_fb_grid_z    = 0;
    float gpu_ms         = 0.0f;
};

static inline bool aitvl_batch_is_ait5v_type(ggml_type type) {
    return type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512;
}

static inline int aitvl_enc_batch_size(ggml_type type, int requested_B = 0) {
    const int def_b = aitvl_batch_is_ait5v_type(type)
                    ? AITVL_BATCH_AIT5V_DEFAULT_B
                    : AITVL_BATCH_DEFAULT_B;
    int cap_b = (requested_B > 0) ? requested_B : def_b;
    if (const char * env = std::getenv("AMP_ENC_BATCH")) {
        if (env[0] != '\0') {
            const int v = std::atoi(env);
            if (v <= 1) return 1;
            cap_b = (requested_B > 0) ? std::min(requested_B, v) : v;
        }
    }
    return std::max(1, cap_b);
}

static inline int64_t aitvl_batch_effective_br(const ai4_v3_row_hess_plan * row_plan, int64_t M) {
    if (!row_plan || row_plan->U_O.empty() || row_plan->M != M) return 0;
    const int64_t plan_br = std::max<int64_t>(AITVL_SLAB_ROWS, (row_plan->br / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS);
    int64_t max_br = plan_br;
    if (const char * eb = std::getenv("AMP_AITVL_MAX_BR")) {
        const int64_t v = std::atoll(eb);
        if (v >= AITVL_SLAB_ROWS) max_br = (std::min<int64_t>(256, v) / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS;
    }
    max_br = std::max<int64_t>(AITVL_SLAB_ROWS, std::min<int64_t>(256, std::min<int64_t>(max_br, M)));
    return (max_br / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS;
}

// Check whether candidate expert matches anchor's batching key (format, rung/opts, col_plan mode, row_plan mode/br, pis).
static inline bool aitvl_batch_can_group(
        const AitvlBatchExpert & anchor,
        const AitvlBatchExpert & cand,
        ggml_type type,
        int64_t M,
        int64_t K) {
    if (!cand.W_host || !cand.dst_host) return false;
    if (cand.dst_nbytes != anchor.dst_nbytes) return false;
    if ((cand.pis_host != nullptr) != (anchor.pis_host != nullptr)) return false;
    if (cand.opts.use_ldlq != anchor.opts.use_ldlq) return false;
    if (cand.opts.sink_cap != anchor.opts.sink_cap) return false;
    if (cand.opts.sink_min_obs != anchor.opts.sink_min_obs) return false;

    const bool a_has_col = (anchor.col_plan != nullptr);
    const bool c_has_col = (cand.col_plan != nullptr);
    if (a_has_col != c_has_col) return false;
    if (a_has_col) {
        if (cand.col_plan->K != K || anchor.col_plan->K != K) return false;
        if (cand.col_plan->S_ch.empty() != anchor.col_plan->S_ch.empty()) return false;
        if (cand.col_plan->is_diag_only != anchor.col_plan->is_diag_only) return false;
        const bool a_full = (!anchor.col_plan->is_diag_only && (int64_t) anchor.col_plan->U_rot.size() == K * K);
        const bool c_full = (!cand.col_plan->is_diag_only && (int64_t) cand.col_plan->U_rot.size() == K * K);
        if (a_full != c_full) return false;
        if (cand.col_plan->rb != anchor.col_plan->rb) return false;
        if (cand.col_plan->G01_diag.empty() != anchor.col_plan->G01_diag.empty()) return false;
    }

    const int64_t a_br = aitvl_batch_effective_br(anchor.row_plan, M);
    const int64_t c_br = aitvl_batch_effective_br(cand.row_plan, M);
    if (a_br != c_br) return false;
    if (a_br > 0) {
        if (!anchor.row_plan || anchor.row_plan->U_O.size() < (size_t) M * (size_t) M) return false;
        if (!cand.row_plan || cand.row_plan->U_O.size() < (size_t) M * (size_t) M) return false;
        if (cand.row_plan->br != anchor.row_plan->br) return false;
    }
    (void) type;
    return true;
}

#ifdef GGML_USE_CUDA
// Batched CUDA encoder for AIT2V..AIT35V2 (and AIT175V).
// Stacks up to B (default 32, kill switch AMP_ENC_BATCH=1) matching experts sharing format,
// rung/opts, column-plan mode, and row-plan mode. Experts with mismatched metadata or failing
// a batch attempt after halve-and-retry are flagged with needs_retry = true and exit cleanly.
// Note: may return 0 when valid experts succeed while mismatched experts are flagged needs_retry=true;
// callers MUST inspect experts[i].needs_retry and experts[i].rc for every item.
int aitvl_cuda_encode_batch(
        AitvlEncCtx * ctx,
        int B,
        ggml_type type,
        int64_t M, int64_t K,
        AitvlBatchExpert * experts,
        int n_experts,
        AitvlBatchStats * stats_out);

// Separate B=16 batching entry point for AIT4V / AIT5V (28.6 KiB SMEM -> 3 CTAs/SM -> 256 CTAs fills GPU).
// NOTE: ait5v_encode.cu is outside S7's exclusive file scope, so this entry point enforces B=16
// grouping, AMP_ENC_BATCH=1 kill switch, mismatch exclusion (needs_retry=true), and hoists
// inter-512 U_512 panels once per distinct shared col_plan across the batch, dispatching through
// ait5v_cuda_encode_tensor_ex / ait4v_cuda_encode_tensor_ex until ait5v_encode.cu adds stacked kernels.
static inline int ait5v_cuda_encode_batch_b16(
        int B,
        ggml_type type,
        int64_t M, int64_t K,
        AitvlBatchExpert * experts,
        int n_experts,
        int keep = 1024, int starts = 1,
        AitvlBatchStats * stats_out = nullptr) {
    if (stats_out) *stats_out = AitvlBatchStats{};
    if (!aitvl_batch_is_ait5v_type(type)) return -1;
    if (!experts || n_experts <= 0 || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) return 1;

    const int eff_b = aitvl_enc_batch_size(type, (B > 0) ? std::min(B, AITVL_BATCH_AIT5V_DEFAULT_B) : AITVL_BATCH_AIT5V_DEFAULT_B);
    const size_t sb = (type == GGML_TYPE_AIT5V_U2_512) ? ggml_ait5v_slab_nbytes(K) : ggml_ait4v_slab_nbytes(K);
    const size_t expected_b = (size_t) (M / AIT5V_SLAB_ROWS) * sb;
    int anchor_idx = -1;
    for (int i = 0; i < n_experts; ++i) {
        experts[i].rc = 0;
        experts[i].needs_retry = false;
        if (!experts[i].W_host || !experts[i].dst_host || experts[i].dst_nbytes == 0 ||
            (expected_b > 0 && experts[i].dst_nbytes != expected_b)) {
            experts[i].rc = 1;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        // ait5v_encode.cu (outside S7 scope) does not accept a row_plan through ait5v/ait4v_cuda_encode_tensor_ex.
        // Reject two-sided experts cleanly instead of silently dropping row_plan / U_O.
        if (aitvl_batch_effective_br(experts[i].row_plan, M) > 0) {
            experts[i].rc = -31;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        if (anchor_idx < 0) anchor_idx = i;
    }
    if (anchor_idx < 0) return 1;

    std::vector<int> group;
    group.reserve((size_t) n_experts);
    for (int i = anchor_idx; i < n_experts; ++i) {
        if (experts[i].needs_retry) continue;
        if (i != anchor_idx && !aitvl_batch_can_group(experts[anchor_idx], experts[i], type, M, K)) {
            experts[i].needs_retry = true;
            experts[i].rc = -31;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        group.push_back(i);
    }

    const ai4_v3_hess_plan * last_plan = nullptr;
    std::vector<std::vector<float>> cached_panels;
    bool all_shared_plan = (group.size() > 1);
    const ai4_v3_hess_plan * first_plan = experts[group[0]].col_plan;
    for (int idx : group) {
        if (experts[idx].col_plan != first_plan) all_shared_plan = false;
    }

    int first_err = 0;
    float total_ms = 0.0f;
    int n_batches = 0;
    for (size_t off = 0; off < group.size(); off += (size_t) eff_b) {
        const size_t end = std::min(group.size(), off + (size_t) eff_b);
        n_batches++;
        for (size_t g = off; g < end; ++g) {
            AitvlBatchExpert & ex = experts[group[g]];
            const std::vector<std::vector<float>> * panels_ptr = nullptr;
            if (ex.col_plan && ex.opts.use_ldlq && !ex.col_plan->is_diag_only) {
                if (ex.col_plan != last_plan) {
                    cached_panels.clear();
                    ait5v_build_all_u512_panels(ex.col_plan, K, cached_panels);
                    last_plan = ex.col_plan;
                }
                if (!cached_panels.empty()) panels_ptr = &cached_panels;
            }
            float ms = 0.0f;
            const int rc = (type == GGML_TYPE_AIT5V_U2_512)
                ? ait5v_cuda_encode_tensor_ex(ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes, &ms, keep, starts, panels_ptr)
                : ait4v_cuda_encode_tensor_ex(ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes, &ms, keep, starts, panels_ptr);
            ex.rc = rc;
            if (rc != 0) {
                ex.needs_retry = true;
                if (stats_out) stats_out->num_retries++;
                if (first_err == 0) first_err = rc;
            }
            total_ms += ms;
        }
    }
    if (stats_out) {
        stats_out->effective_B = eff_b;
        stats_out->num_batches = n_batches;
        stats_out->B_blk = AIT5V_BLOCK_K;
        stats_out->n_blk_h = (int) (K / AIT5V_BLOCK_K);
        stats_out->active_blks = 1;
        stats_out->shared_col_plan = all_shared_plan;
        stats_out->refine_grid = (int) M;
        stats_out->gpu_ms = total_ms;
    }
    return first_err;
}
#endif
