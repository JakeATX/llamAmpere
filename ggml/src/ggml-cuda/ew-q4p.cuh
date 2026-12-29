#pragma once

#include "common.cuh"

#include <cstdint>
#include <memory>
#include <vector>

// [Q4P-EW] Opt-in launch-count cuts for remaining small elementwise / copy / norm / scatter ops
// in Qwen4-35B-A3B decode/verify (GGML_CUDA_Q4P_EW=1|check, default off; 0-ULP bit-identical).
//
// Sub-lever A (Q4P-EW-GDNC, 30 GDN layers/step):
//   - Accepts strided-transposed xnew (Qwen4 merged wqkv_z [12288, T] viewed as [8192, T]), which
//     the stock conv_ring matcher refused at all T = 1..8.
//   - Also skips GET_ROWS(conv_states_all, s_copy_conv) when n_seqs == 1 (direct cache read).
//   - Fuses GET_ROWS + CONCAT + n_written rollback CPY/SET_ROWS + SSM_CONV + SILU + q/k L2 norms
//     (6..9 launches/layer -> 1 launch/layer, removing 150..240 launches/round).
//
// Sub-lever B (Q4P-EW-QSAS, 10 trunk + 1..3 MTP = 11..13 QSA layers/round):
//   - Half 1 (QSA_SEL_IDX): fuses build_qsa_sel index/liveness/dump chain (15 launches -> 1 launch).
//   - Half 2 (QSA_SEL_MASK): fuses mask_all/zeros FILL+REPEAT+SET_ROWS (5 launches -> 2 launches:
//     vectorized uint4 fill -INF + scatter 0.0).
//   - Removes 17 launches/QSA layer = 187..221 launches/round.

using q4p_ew_tensor_pred_t   = bool (*)(const ggml_tensor *);
using q4p_ew_tensor_local_t  = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);
using q4p_ew_add_alloc_dep_t = void (*)(void *, ggml_tensor *, ggml_tensor *);
using q4p_ew_compute_fn_t    = bool (*)(ggml_backend_cuda_context &, ggml_tensor *);

int     ggml_cuda_q4p_ew_mode();
int64_t ggml_cuda_q4p_ew_conv_count();
int64_t ggml_cuda_q4p_ew_qsa_idx_count();
int64_t ggml_cuda_q4p_ew_qsa_mask_count();
int64_t ggml_cuda_q4p_ew_count();

static constexpr int Q4P_EW_CONV_MAX_WIN = 8;

struct q4p_ew_conv_win_arg {
    float *         dst        = nullptr;
    const int32_t * rows       = nullptr;
    int64_t         row_stride = 0; // in floats
    int             s_idx      = 0;
};

// Outputs of the check mode. They live from one node to a later one, so they cannot come from the pool, which takes memory back only in reverse order.
struct ggml_cuda_q4p_ew_device_free {
    void operator()(float * p) const { cudaFree(p); }
};
using ggml_cuda_q4p_ew_check_mem = std::unique_ptr<float, ggml_cuda_q4p_ew_device_free>;

struct q4p_ew_conv_entry {
    // Kernel parameters
    bool                direct_state     = false;
    bool                apply_silu       = false;
    bool                has_qk_norm      = false;
    const float *       state_ptr        = nullptr; // keep->data (if !direct_state) or conv_states_all->data
    const int32_t *     state_rows       = nullptr; // s_copy_conv->data (if direct_state)
    int64_t             state_nb1        = 0;       // channel stride in bytes (or row stride in bytes if direct_state)
    int64_t             state_nb2        = 0;       // seq stride in bytes (unused if direct_state)
    const float *       x_ptr            = nullptr;
    int64_t             x_nb0            = 0;
    int64_t             x_nb1            = 0;
    int64_t             x_nb2            = 0;
    const float *       w_ptr            = nullptr;
    int                 w_nb1            = 0;
    float *             mixed_ptr        = nullptr;
    float *             q_ptr            = nullptr;
    float *             k_ptr            = nullptr;
    int                 channels         = 0;
    int                 n_t              = 0;
    int                 n_s              = 0;
    int                 heads            = 0;
    float               eps              = 0.0f;
    float               factor           = 0.0f;
    int                 n_win            = 0;
    q4p_ew_conv_win_arg win[Q4P_EW_CONV_MAX_WIN];

    // Check-mode metadata (unused in mode 1)
    int  concat_idx    = -1;
    int  last_idx      = -1;
    bool check_started = false;
    bool check_done    = false;
    bool check_wins_ok = false;
    ggml_cuda_q4p_ew_check_mem chk_mixed;
    ggml_cuda_q4p_ew_check_mem chk_q;
    ggml_cuda_q4p_ew_check_mem chk_k;
    ggml_cuda_q4p_ew_check_mem chk_win[Q4P_EW_CONV_MAX_WIN];
};

struct ggml_cuda_q4p_ew_conv_plan {
    bool                           active     = false;
    bool                           has_checks = false;
    std::vector<uint8_t>           skip;         // mode 1: nodes skipped by fused execution
    std::vector<uint8_t>           conv_owned;   // mode 1 & 2: nodes owned by Q4P-EW-GDNC (blocks legacy conv_ring)
    std::vector<int>               launch_at;    // mode 1: entry index at conv_idx, else -1
    std::vector<int>               check_pre_at; // mode 2: entry index at concat_idx, else -1
    std::vector<q4p_ew_conv_entry> entries;
};

void ggml_cuda_q4p_ew_conv_plan_build(
        ggml_backend_cuda_context *  cuda_ctx,
        const ggml_cgraph *          cgraph,
        ggml_cuda_q4p_ew_conv_plan & plan,
        const std::vector<uint8_t> & gdn_state_skip,
        const std::vector<uint8_t> & gdn_direct_skip,
        const std::vector<uint8_t> * external_skip,
        q4p_ew_tensor_pred_t         is_view_or_noop,
        q4p_ew_tensor_local_t        is_local);

void ggml_cuda_q4p_ew_conv_execute(
        ggml_backend_cuda_context &        ctx,
        const ggml_cuda_q4p_ew_conv_plan & plan,
        int                                entry_idx);

void ggml_cuda_q4p_ew_conv_check_pre(
        ggml_backend_cuda_context &  ctx,
        ggml_cuda_q4p_ew_conv_plan & plan,
        int                          entry_idx);

void ggml_cuda_q4p_ew_conv_check_ready(
        ggml_backend_cuda_context &  ctx,
        ggml_cuda_q4p_ew_conv_plan & plan,
        int                          done_idx);

// Sub-lever B (QSA selection index + mask construction) fusion hook for ggml_cuda_try_fuse.
// Returns extra nodes to skip >= 0 on match, or -1 if declined.
int ggml_cuda_try_fuse_q4p_ew(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i,
        q4p_ew_compute_fn_t         compute_forward,
        q4p_ew_tensor_local_t       is_local);

// graph_optimize hook: keep inputs live until the last fused node for T = 1..8 only
// (leaves prefill graphs T > 8 completely untouched so dynamic-ub sizing and allocations
// stay identical to base), and mark ew_conv_owned[conv_idx] = 1 so legacy conv_ring does
// not add duplicate alloc deps at T = 1..8.
void ggml_cuda_q4p_ew_add_alloc_deps(
        const ggml_cgraph *      cgraph,
        void *                   user_data,
        q4p_ew_add_alloc_dep_t   add_alloc_dep,
        std::vector<uint8_t> &   ew_conv_owned,
        q4p_ew_tensor_pred_t     is_view_or_noop);
