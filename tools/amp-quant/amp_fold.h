#pragma once

#include "amp_cal_format.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

class AmpYaqaReader;

struct AmpFoldPlan {
    // Modified 1D norm weights in FP32 (written directly into the output GGUF in source dtype).
    std::unordered_map<std::string, std::vector<float>> norm_overrides_f32;

    // On-the-fly column divisor vectors applied to consumer weights before encoding:
    // W_folded[r, c] = W[r, c] / p_col[c],  H_folded[r, c] = H[r, c] * p_col[r] * p_col[c].
    // For 3D MoE tensors with per-expert SwiGLU folding, size is E * K; for shared/2D, size is K.
    std::unordered_map<std::string, std::vector<float>> col_div_by_tensor;

    // On-the-fly row multiplier vectors applied to SwiGLU ffn_up weights before encoding:
    // W_folded[r, c] = W[r, c] * p_row[r].
    // For 3D MoE tensors, size is E * M; for 2D, size is M.
    std::unordered_map<std::string, std::vector<float>> row_mul_by_tensor;

    uint32_t n_pis_folded       = 0;
    uint32_t n_swiglu_folded    = 0;
    uint32_t n_head_norm_folded = 0;
    double   max_invariance_err = 0.0;
};

struct AmpFoldOptions {
    bool fold_pis       = true; // Shared RMSNorm -> consumer linears
    bool fold_swiglu    = true; // Unbiased SwiGLU ffn_up -> ffn_down
    bool fold_head_norm = true; // Per-head norm (e.g. GDN ssm_norm -> ssm_out)
    bool verify_invar   = true; // Run algebraic invariance self-check on every folded group
    std::map<int, std::vector<int64_t>> expert_id_maps; // local slice -> calibration expert, by layer (-1 is the default)
};

// Pure-math helper: compute block-geometric-mean normalized channel balancing vector p[dim].
std::vector<float> amp_compute_balanced_pis(
        const std::vector<double> & col_sq,
        const std::vector<double> * h_diag_opt,
        int64_t dim,
        int64_t block_size = 0,
        double clip_min = 0.1,
        double clip_max = 10.0);

// Tensor location map for native multi-shard split GGUF reading (no --merge required).
struct AmpGgufTensorLoc {
    int32_t  shard_idx = 0;
    uint64_t file_off  = 0;
};

struct AmpGgufShardMap {
    std::vector<std::string> shard_paths;
    std::unordered_map<std::string, AmpGgufTensorLoc> tensor_loc;
    uint64_t total_file_bytes = 0;
};

// Compute complete on-the-fly algebraic fold plan directly from input GGUF + AmpCalReader.
// Zero duplicate GGUF or Hessian files written to disk!
// `quantized_tensors` is the set of tensor names scheduled for quantization (only groups with >=1 quantized consumer fold).
bool amp_compute_fold_plan(
        const std::string & in_gguf_path,
        struct gguf_context * gf_in,
        struct ggml_context * ggml_in,
        const AmpCalReader * cal_reader,
        const AmpTopology & topology,
        const std::unordered_map<std::string, ggml_type> & target_types,
        const AmpFoldOptions & opts,
        AmpFoldPlan & out,
        std::string * err = nullptr,
        const AmpYaqaReader * yaqa_reader_opt = nullptr,
        const AmpGgufShardMap * shard_map_opt = nullptr);

// Convex shrink of the YAQA output factor toward identity: A_rho = (1 - rho) I + rho A_hat, A_hat = A / mean(diag A).
// rho is chosen so the participation ratio PR = tr(A)^2 / ||A||_F^2 reaches pr_target * M, capped at rho_max.
struct AmpOutputShrinkCfg {
    bool   on           = true;  // AMP_YAQA_CONVEX_SHRINK (default 1)
    double rho_max      = 0.50;  // AMP_YAQA_RHO_MAX [0, 1]
    double rho_override = -1.0;  // AMP_YAQA_RHO [0, 1]; < 0 = solve from the PR target
    double pr_target    = 0.15;  // AMP_YAQA_PR_TARGET [0.01, 0.95], as a fraction of M
    double diag_cap     = 16.0;  // AMP_YAQA_DIAG_CAP [1.5, 1000], cap on mean-1 diagonal weights before mixing
};

AmpOutputShrinkCfg amp_output_shrink_cfg_from_env();

// Stable tag of the resolved shrink config, for cache and shard config hashes.
std::string amp_output_shrink_tag();

// PR = tr(A)^2 / ||A||_F^2 of a symmetric row-major [D, D] matrix, clamped to [1, D].
double amp_matrix_participation_ratio(const double * A, int64_t D);

// rho for a factor with participation ratio pr over M rows: 1 when off, the override when set, else the PR-target rho.
double amp_compute_convex_rho(double pr, int64_t M, const AmpOutputShrinkCfg & cfg);

// In place on a row-major [M, M] FP64 output factor: symmetrize, normalize to mean diagonal 1, mix toward I.
// Returns rho (-1 if A is degenerate and left untouched). PR before and after are optional outputs.
double amp_shrink_output_hessian_full(
        double * A,
        int64_t M,
        const AmpOutputShrinkCfg & cfg,
        double * pr_raw_out = nullptr,
        double * pr_shrunk_out = nullptr);

// Diagonal row weights fis [M] (in place): normalize mean 1, cap at diag_cap, mix toward 1 with rho from the diagonal PR,
// then apply the SwiGLU fold factor 1 / p_r^2 from row_mul_opt (if given) and renormalize to mean 1.
// Returns false (fis untouched) if fis is degenerate.
bool amp_shrink_output_diag_weights(
        double * fis,
        int64_t M,
        const float * row_mul_opt,
        const AmpOutputShrinkCfg & cfg,
        double * rho_out = nullptr,
        double * pr_out = nullptr);

// Fold-only row weights: 1 / p_r^2 from a SwiGLU row multiplier, normalized to mean 1 (all ones if row_mul is null).
// Apply on-the-fly fold transforms to a single [M, K] slice W (and optional H_full [K*K] / h_diag [K]).
void amp_apply_fold_to_slice(
        const AmpFoldPlan & plan,
        const std::string & tensor_name,
        int64_t expert_idx,
        int64_t M,
        int64_t K,
        float * W_f32,
        double * H_full_f64_opt,
        double * h_diag_f64_opt);

// Row weights that undo a row fold for an encoder that minimizes absolute row error: row r of a folded tensor was
// multiplied by p[r] and its consumer column divided by p[r], so its output error weight is 1 / p[r]^2. Returned
// mean-normalized to 1 and clamped to [1e-3, 1000] (same scheme as the YAQA diag row weights). Non-finite or ~0 p
// entries count as 1.
std::vector<float> amp_fold_row_weights(const float * p, int64_t M);

// Bounded sqrt-compressed diagonal Fisher row-weight shrinkage (applies to Fisher ratios ONLY while keeping
// exact SwiGLU fold compensation 1 / p[r]^2, then mean-normalizes to 1.0). Prevents 16-row coupled trellis
// cold-row starvation from noisy/low-rank diagonal output Fisher estimates.
// Kill switch: AMP_RW_SHRINK=0. Knobs: AMP_RW_ALPHA (default 0.5), AMP_RW_LO (default 0.5), AMP_RW_HI (default 2.0).
struct AmpRowWShrink {
    bool   on    = true;
    double alpha = 0.5;
    double lo    = 0.5;
    double hi    = 2.0;
};
AmpRowWShrink amp_row_w_shrink_cfg();
std::string   amp_row_w_shrink_tag(const AmpRowWShrink & cfg);

// Compute mean-normalized per-row weights combining Fisher diagonal `fisher_diag[M]` (either bounded via `cfg`
// or legacy [1e-3, 1000] when !cfg.on) with optional exact SwiGLU fold factor `row_mul[M]` (1 / p[r]^2).
std::vector<float> amp_row_weights_shrunk(
        const double * fisher_diag,
        int64_t M,
        const float * row_mul_opt,
        const AmpRowWShrink & cfg);

// Participation-ratio-based output damping for full output Fisher A [M x M]:
// when PR(A) < pr_frac * M, raises damp_out toward [damp_lo, 0.50] to prevent low-rank output-Hessian overfit.
// Kill switch: AMP_YAQA_PR_DAMP=0. Knobs: AMP_YAQA_PR_FRAC (default 0.10), AMP_YAQA_PR_LO (default 0.35).
double amp_pr_damp_out(double pr, int64_t M, double base_damp_out);
std::string amp_pr_damp_tag();

} // namespace amp
