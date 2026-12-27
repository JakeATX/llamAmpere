#pragma once

#include "amp_cal_format.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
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
};

// Pure-math helper: compute block-geometric-mean normalized channel balancing vector p[dim].
std::vector<float> amp_compute_balanced_pis(
        const std::vector<double> & col_sq,
        const std::vector<double> * h_diag_opt,
        int64_t dim,
        int64_t block_size = 0,
        double clip_min = 0.1,
        double clip_max = 10.0);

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
        const AmpYaqaReader * yaqa_reader_opt = nullptr);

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
std::vector<float> amp_fold_row_weights(const float * row_mul, int64_t M);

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

} // namespace amp
