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
std::vector<AmpGlobalRung> amp_global_default_rungs(bool allow_ait5v = true, bool allow_sub4 = true, bool allow_ai8h = true, bool allow_ait4v = true, bool allow_fp16 = false);

// Formats the CUDA HiLo kernels run (ampint-hilo.cu hilo_fmt). A split into any other type falls back to the CPU.
bool amp_hilo_gpu_supported(ggml_type t);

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
    // Optional per-row sensitivity for within-tensor HiLo splits: length M (2D / shared 3D map) or M * E expert-major
    // ([e * M + r], whole-3D unit). Empty or any other length: uniform rows.
    std::vector<double>        row_sens;
    bool                       allow_hilo = true;
    // Units sharing a non-empty tie_key take the same rung index (e.g. a SwiGLU gate/up pair that must match); their
    // allowed_rungs must be index-aligned. A HiLo split is shared too (same rung pair and m_hi, one row map each).
    std::string                tie_key;
    // Per-expert units (expert_idx >= 0) sharing a non-empty bucket_key form one runtime hot/cold layer split when
    // max_expert_codes_per_layer == 2: one expert order and one hot count for every tensor of the layer, each tensor
    // with its own (cold, hot) rung pair. All units of one tensor share K, M and allowed_rungs.
    std::string                bucket_key;
    // Bytes the split adds once per layer (expert map tensor and alignment); counted on split choices only.
    uint64_t                   bucket_overhead_bytes = 0;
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
    bool     allow_fp16                 = false; // Allow 16-bit F16 literal top rung above AI8H for standalone callers
    // Within-tensor HiLo row splits (<base>.hi / <base>.lo / <base>.row_perm): top rows in the higher rung, the rest in the
    // lower one, so any fractional rate between two rungs is reachable.
    bool     enable_hilo                = true;
    int32_t  hilo_grid_steps            = 8;     // split fractions s / steps; <= 0: every 16-row boundary
    int32_t  hilo_min_rows              = 32;    // smallest M eligible for a split
    bool     hilo_per_expert_perm       = false; // 3D tensors: one row map per expert instead of one shared map
    bool     hilo_non_adjacent_pairs    = false; // also pair rungs that are not neighbours in the ladder
    bool     allow_ait4v                = true;  // Add GGML_TYPE_AIT4V_U2_512 (4.03125 bpw); wins over AIT4_U2_512 at equal bytes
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
    // HiLo split (is_hilo): type == type_hi; otherwise type_hi == type_lo == type, m_hi = M, m_lo = 0.
    bool        is_hilo         = false;
    ggml_type   type_hi         = GGML_TYPE_COUNT;
    ggml_type   type_lo         = GGML_TYPE_COUNT;
    int64_t     m_hi            = 0;
    int64_t     m_lo            = 0;     // packed rows of .lo (padding rows included)
    bool        per_expert_perm = false;
    double      hi_sens_share   = 0.0;   // S_hi: row-sensitivity share of the .hi rows
    // Layer split of a bucket_key group: n_hot experts of every tensor in the layer are hot. type is this expert's own
    // bank type; bucket_t_hot / bucket_t_cold are the two bank types of its tensor.
    bool        bucket_split    = false;
    bool        bucket_is_hot   = false;
    int64_t     bucket_n_hot    = 0;
    ggml_type   bucket_t_hot    = GGML_TYPE_COUNT;
    ggml_type   bucket_t_cold   = GGML_TYPE_COUNT;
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

// HiLo helpers. M_packed = M_logical rounded up to the 16-row slab.
int64_t amp_hilo_packed_rows(int64_t M_logical);
// Exact bytes of .hi + .lo + .row_perm (I32 [M_packed] or [M_packed, E]); 0 when a part is incompatible or the split
// breaks the contract (m_hi, m_lo multiples of 16 and >= 16).
uint64_t amp_hilo_exact_bytes(ggml_type type_hi, ggml_type type_lo, int64_t K, int64_t M_logical, int64_t m_hi, int64_t E,
                              bool per_expert_perm);
// Share of the total row sensitivity held by the top m_hi rows (uniform m_hi / M when row_sens is unusable).
double amp_hilo_sens_share(const std::vector<double> & row_sens, int64_t M, int64_t m_hi);
// "hilo:<type_hi>:<m_hi>:<type_lo>" for a HiLo choice, else the type name.
std::string amp_hilo_choice_str(const AmpGlobalChoice & c);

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
