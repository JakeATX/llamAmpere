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
    //   W_folded[r, c] = W[r, c] / p_col[c],  H_folded[r, c] = H[r, c] * p_col[r] * p_col[c].
    // For 3D MoE tensors with per-expert SwiGLU folding, size is E * K; for shared/2D, size is K.
    std::unordered_map<std::string, std::vector<float>> col_div_by_tensor;

    // On-the-fly row multiplier vectors applied to SwiGLU ffn_up weights before encoding:
    //   W_folded[r, c] = W[r, c] * p_row[r].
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
