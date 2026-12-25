#pragma once

#include "ggml.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

// =================================================================================================
// Global Cross-Layer + Per-Expert Depth-Rebalanced Lagrangian Bit Allocator
//   - Multi-domain outlier capping (Winsorized at cap_mult * median, default 2.5x across >= 3 domains)
//   - Routed-expert depth rebalancing (cubic log-detrend + exp(beta * (d - 0.5)), exact mass preservation,
//     leaves dense/attention/head/shared-expert units completely untouched)
//   - Joint Lagrangian bisection + greedy marginal-gain fill + 1-for-1 boundary swap polish
//   - Native runtime-executable MoE constraints (max_expert_codes_per_layer: 1=uniform, 2=B2 hot/cold, 0=free)
//   - First-class GGML_TYPE_AIT5V_U2_512 (5.03125 bpw) rung integration
// =================================================================================================

struct AmpGlobalRung {
    ggml_type type    = GGML_TYPE_COUNT;
    double    bpw     = 0.0;
    double    rel_mse = 0.0; // Unweighted Gaussian relative MSE (e.g. 0.0010883 for AIT5V_U2_512)
};

// Default Ampere-native qualified ladder (strictly increasing bpw, strictly decreasing rel_mse).
std::vector<AmpGlobalRung> amp_global_default_rungs(bool allow_ait5v = true, bool allow_sub4 = true, bool allow_ai8h = true);

// Single allocatable dense unit (e.g. attn_q, ffn_down, output.weight) or one routed expert inside a MoE layer.
struct AmpGlobalUnit {
    std::string         name;
    int32_t             layer_idx     = -1;
    int32_t             expert_idx    = -1;   // -1 for dense / whole-tensor units; >= 0 for per-expert MoE
    bool                is_routed_moe = false;
    int64_t             K             = 0;
    int64_t             M             = 0;
    uint64_t            n_params      = 0;
    double              sens          = 1.0;  // Effective per-parameter or total sensitivity mass (positive)
    // Optional raw per-domain sensitivity scores (if populated, winsorized before allocation).
    std::vector<double> domain_scores;
    // Allowed candidate rungs for this unit (if empty, derived from default rungs & shape compatibility).
    std::vector<AmpGlobalRung> allowed_rungs;
    // Optional exact byte counts parallel to allowed_rungs (if empty, computed from n_params * bpw / 8).
    std::vector<uint64_t>      rung_bytes;
};

struct AmpGlobalAllocOptions {
    uint64_t budget_bytes               = 0;     // Hard byte budget across all supplied units (strict: used <= budget)
    double   domain_outlier_cap         = 2.5;   // Multi-domain Winsorization cap (applied when >= 3 domains; <= 0 disables)
    double   depth_rebalance_beta       = 1.2;   // Routed-expert late-layer emphasis (0.0 disables depth rebalance)
    int32_t  min_moe_layers_for_rebal   = 8;     // Minimum distinct routed MoE layers to activate depth rebalancing
    int32_t  max_expert_codes_per_layer = 2;     // 1=uniform per layer, 2=B2 hot/cold split (default), 0=unconstrained
    int32_t  b2_grid_steps              = 32;    // Max split granularity per MoE layer when max_expert_codes == 2 (0=exact all E)
    bool     allow_ait5v                = true;  // Include GGML_TYPE_AIT5V_U2_512 (5.03125 bpw) rung
    bool     allow_sub4                 = true;  // Allow <4-bit rungs (AIT2/AIF25/AIT3/AIF35)
    bool     allow_ai8h                 = true;  // Allow AI8H (8.25 bpw) top rung
};

struct AmpGlobalDomainAudit {
    uint64_t n_units_capped  = 0;
    uint64_t n_values_capped = 0;
    double   max_raw_ratio   = 1.0;
};

struct AmpDepthRebalAudit {
    bool                       applied               = false;
    int32_t                    n_moe_layers          = 0;
    double                     routed_mass_before    = 0.0;
    double                     routed_mass_after     = 0.0;
    double                     dense_mass_before     = 0.0;
    double                     dense_mass_after      = 0.0;
    std::vector<int32_t>       layer_ids;
    std::vector<double>        layer_mult;           // Effective multiplier applied to each routed MoE layer
};

struct AmpGlobalChoice {
    std::string name;
    int32_t     layer_idx  = -1;
    int32_t     expert_idx = -1;
    ggml_type   type       = GGML_TYPE_COUNT;
    uint64_t    bytes      = 0;
    double      bpw        = 0.0;
    double      distortion = 0.0;
};

struct AmpGlobalAllocResult {
    bool                         ok                = false;
    uint64_t                     budget_bytes      = 0;
    uint64_t                     used_bytes        = 0;
    uint64_t                     total_params      = 0;
    double                       avg_bpw           = 0.0;
    double                       total_distortion  = 0.0;
    double                       lambda_star       = 0.0;
    AmpGlobalDomainAudit         domain_audit;
    AmpDepthRebalAudit           depth_audit;
    std::vector<AmpGlobalChoice> choices;          // 1:1 parallel with input units
    std::string                  error_msg;
};

// 1. Multi-domain sensitivity outlier capping (2.5x median across >= 3 domains; preserves raw scores in units).
AmpGlobalDomainAudit amp_winsorize_domain_sensitivities(
        std::vector<AmpGlobalUnit> & units,
        double cap_mult = 2.5,
        const std::vector<double> * domain_weights = nullptr);

// 2. Routed-expert depth rebalancing (cubic polynomial log-detrend + exp(beta * (d - 0.5)), exact mass conservation,
//    dense / non-routed units strictly untouched).
AmpDepthRebalAudit amp_apply_moe_depth_rebalance(
        std::vector<AmpGlobalUnit> & units,
        double beta = 1.2,
        int32_t min_moe_layers = 8);

// 3. Joint global Lagrangian bit allocator (dense + per-expert MoE layers honoring max_expert_codes_per_layer).
AmpGlobalAllocResult amp_solve_global_lagrangian(
        const std::vector<AmpGlobalUnit> & units_in,
        const AmpGlobalAllocOptions & opts);

// 4. Sensitivity TSV I/O for Stage-1 / --scalar-sketch / fused Fisher workflow:
//    Format per line: <tensor_name>\t<expert_idx>\t<domain_name>\t<sensitivity>
//    (expert_idx = -1 for 2D/whole tensor; domain_name = "*" for single-domain aggregate).
struct AmpSensRecord {
    std::string tensor_name;
    int32_t     expert_idx = -1;
    std::string domain;
    double      sensitivity = 0.0;
};

bool amp_save_sens_file(const std::string & path, const std::vector<AmpSensRecord> & recs, std::string * err = nullptr);
bool amp_load_sens_file(const std::string & path, std::vector<AmpSensRecord> & out, std::string * err = nullptr);

} // namespace amp
