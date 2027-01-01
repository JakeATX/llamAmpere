#pragma once

// Clean-room Degrade-One Delta-KL (dKL / dBytes) bit-allocator for AI+ quantization.
//
// Starts every allocatable unit (2D non-expert tensor, dense FFN weight, MoE expert pair, or
// per-matrix expert slice) at its highest allowed format, then greedily downgrades the unpinned
// unit step with the smallest marginal cost per byte saved:
//
//     score(u, k -> k+1) = sum_d (w_d * layer_w(u) * dkl_d(u, k -> k+1)) / (bytes_cur - bytes_next)
//
// until total_bytes <= target_bytes (or an optional iterative refresh checkpoint is reached).
//
// Reusable across all AI+ ladders (16-bit dense/MoE, Nano native-FP4 2-way and 3-way experts,
// and non-expert BF16/Q8_0/AI8H/AI65NL/AIT5_U/AIT4_U2_512/AIF35_V3 ladders) with BOTH:
//   - Mode A (end_to_end_dkl):   measured Forward-KL probe tables (preferred, true objective)
//   - Mode B (hess_surrogate):   local Hessian / activation distortion tables (loudly labeled surrogate)

#include "ggml.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

enum AmpDklSourceMode : uint8_t {
    AMP_DKL_MODE_END_TO_END_KL  = 0, // Mode A: measured end-to-end output-logit Forward-KL deltas
    AMP_DKL_MODE_HESS_SURROGATE = 1, // Mode B: local Hessian/activation distortion surrogate (NOT end-to-end KL)
};

enum AmpDklNonMonoPolicy : uint8_t {
    AMP_DKL_NONMONO_CLAMP_ZERO   = 0, // Default: clamp negative dKL to 0 and count/warn
    AMP_DKL_NONMONO_STRICT_FAIL  = 1, // Fail closed when any step has dKL < -neg_tol
    AMP_DKL_NONMONO_ALLOW_SIGNED = 2, // Keep negative dKL untouched (experts/tensors that look better lower degrade first)
};

enum AmpDklLadderPreset : uint8_t {
    AMP_DKL_LADDER_CUSTOM        = 0,
    AMP_DKL_LADDER_FP16_STANDARD = 1, // AI8H -> AI65NL -> S4G64 (optional) -> AIF35_V3 -> AIF25_V3 (+ optional Q8_0/Q6_K/IQ3_*)
    AMP_DKL_LADDER_NANO_2WAY     = 2, // Experts: MXFP4 -> AIF25_V3; non-experts: BF16 -> Q8_0 -> AI8H -> AI65NL -> AIT4_U2_512
    AMP_DKL_LADDER_NANO_3WAY     = 3, // Experts: MXFP4 -> AIF35_V3 -> AIF25_V3; non-experts: BF16 -> Q8_0 -> AI8H -> AI65NL -> AIT4_U2_512
    AMP_DKL_LADDER_QWEN4_VERNIER = 4, // Experts: AI65NL -> AIT5V -> AIT4V -> AIT35V2 -> AIT3V2 -> AIT25V2 -> AIT2V; non-experts: BF16 -> AI8H -> AI65NL -> AIT5V -> AIT4V
};

// One directed downgrade transition along a unit's descending format ladder.
struct AmpDklEdge {
    std::string unit_id;            // e.g. "blk.12.attn_k.weight", "exp:12:347", or "exp:12:347:down"
    std::string format_cur;         // canonical or parsed format label (e.g. "mxfp4", "ai65nl", "aif35_v3")
    std::string format_next;        // strictly smaller next format label
    uint64_t    bytes_cur   = 0;
    uint64_t    bytes_next  = 0;
    // Domain -> delta KL (or local distortion surrogate in Mode B). Empty key "" means single default domain.
    std::map<std::string, double> delta_kl_by_domain;
    int32_t     layer_idx   = -1;   // optional metadata (-1 if unknown)
    int32_t     expert_idx  = -1;   // optional metadata (-1 if non-expert)
    std::string matrix_kind;        // optional: "pair", "up", "down", or "tensor"
    std::string role;               // optional: "expert", "attn", "dense_ffn", "shexp", "latent", "output", "embed", "router", "mtp"
    bool        pinned      = false;// if true, unit is locked at format_cur (edge is never taken)
};

// Optional pre-built ladder unit descriptor (shape-checked against ggml/amp policy when exact dims are supplied).
struct AmpDklFormatSpec {
    std::string name;
    ggml_type   type   = GGML_TYPE_COUNT; // GGML_TYPE_COUNT for symbolic/custom labels (e.g. future "s4g64")
    bool        custom = false;
};

struct AmpDklOptions {
    AmpDklSourceMode    mode             = AMP_DKL_MODE_END_TO_END_KL;
    AmpDklNonMonoPolicy non_mono_policy  = AMP_DKL_NONMONO_CLAMP_ZERO;
    double              neg_tol          = 1e-12; // tolerance below zero before non-monotonic policy triggers
    double              neg_noise_floor  = 1e-9;  // floor used in CLAMP_ZERO mode so noisy negative edges are not treated as free
    uint64_t            target_bytes     = 0;     // exact byte cap (must be > 0 unless max_steps/stop_at_bytes drives a batch)
    uint64_t            stop_at_bytes    = 0;     // >0: iterative refresh pause threshold (stops once total_bytes <= stop_at_bytes)
    uint64_t            max_steps        = 0;     // >0: iterative refresh step cap (0 = unlimited)
    bool                normalize_domain_weights = true;
    bool                allow_partial_domains    = false; // if false (default), fail closed when any edge omits a global domain
    bool                convexify_hull   = false; // optional lower convex hull across multi-step curves (handles non-convex slopes)
    bool                fill_slack       = false; // optional post-pass upgrading highest dKL/dBytes units that fit remaining slack
    bool                allow_custom_formats = false; // allow non-ggml symbolic names like "s4g64" when explicit bytes are supplied
    bool                allow_exp_formats    = false; // forwarded to amp_fmt_is_allowed() when strict policy checking is enabled
    bool                check_fmt_policy     = false; // verify all ggml_type formats against amp_fmt_is_allowed()
    std::string         arch;                         // e.g. "nemochonk" (used when check_fmt_policy is true)
    std::string         ladder_name      = "custom";
    std::map<std::string, double> domain_weights;     // empty => equal weight across all observed domains
    std::map<int32_t, double>     layer_weights;      // optional per-layer multiplier (default 1.0)
    std::unordered_map<std::string, bool>        pinned_units; // force specific unit_ids pinned at their starting format
    std::unordered_map<std::string, std::string> start_state;  // optional resume state (unit_id -> current format) for iterative refresh
    std::unordered_map<std::string, std::string> baseline_fmt; // optional baseline (e.g. S4a/U2) for swap-diff summary
    // Per-expert joint (up/gate, down) mixed-precision allocation & anti-starvation floor:
    //   - Locks gate_proj == up_proj per expert while allowing down_proj independently +min..+max bpw higher.
    //   - Hard minimum expert bit-rate floor per VRAM tier (or explicit format/bpw override) prevents starving rare/OOD experts.
    bool        joint_expert_up_down     = false;
    double      min_down_delta_bpw       = 0.0;   // min bpw(down) - bpw(gate_up) (default 0.0 => down >= gate_up)
    double      max_down_delta_bpw       = 1.0;   // max bpw(down) - bpw(gate_up) (<=0: unlimited)
    uint32_t    vram_tier_gib            = 0;     // >0: default hard min expert floor (10->ait2v, 12->ait25v2, 16->ait3v2, 24->ait35v2)
    std::string min_expert_format;                // explicit min expert format (overrides vram_tier_gib default when set)
    double      min_expert_bpw           = 0.0;   // explicit min nominal bpw floor (combined with format/tier floor via max)
    // Optional metadata recorded in M5PLAN 2 output when --emit-m5plan is requested
    std::string         ev_model;
    std::string         ev_cal;
    std::string         ev_counts;
    std::string         ev_err;
    std::string         ev_policy;
    int64_t             m5_latent   = 768;
    int64_t             m5_ff       = 4096;
    int64_t             m5_n_expert = 512;
};

struct AmpDklUnitPlan {
    std::string unit_id;
    std::string format;
    std::string start_format;
    std::string base_format;        // from baseline_fmt if provided, else empty
    uint64_t    bytes           = 0;
    uint64_t    start_bytes     = 0;
    uint64_t    base_bytes      = 0;
    int32_t     step_idx        = 0;
    int32_t     n_formats       = 1;
    int32_t     layer_idx       = -1;
    int32_t     expert_idx      = -1;
    std::string matrix_kind;
    std::string role;
    bool        pinned          = false;
    double      cum_dkl         = 0.0; // effective cumulative dKL from start_format to format
    double      cum_dkl_raw     = 0.0; // raw (unclamped) cumulative dKL from start_format to format
    double      last_ratio      = 0.0; // marginal dKL / dBytes of the step taken into this state
};

struct AmpDklDiffSummary {
    bool     has_baseline     = false;
    uint64_t n_matched        = 0;
    uint64_t n_upgraded       = 0;
    uint64_t n_downgraded     = 0;
    uint64_t n_unchanged      = 0;
    uint64_t n_missing_in_base = 0;
    int64_t  delta_bytes_vs_base = 0;
};

struct AmpDklResult {
    bool                                ok                      = false;
    bool                                met_target              = false;
    bool                                stopped_early           = false; // true when max_steps or stop_at_bytes stopped loop
    std::string                         stop_reason;
    AmpDklSourceMode                    mode                    = AMP_DKL_MODE_END_TO_END_KL;
    std::string                         ladder_name;
    uint64_t                            target_bytes            = 0;
    uint64_t                            all_max_bytes           = 0;
    uint64_t                            all_min_bytes           = 0;
    uint64_t                            start_bytes             = 0;
    uint64_t                            total_bytes             = 0;
    uint64_t                            slack_bytes             = 0;
    uint64_t                            steps_applied           = 0;
    uint64_t                            slack_upgrades_applied  = 0;
    uint64_t                            non_monotonic_edges     = 0;
    uint64_t                            negative_edges_clamped  = 0;
    uint64_t                            hull_skipped_edges      = 0;
    uint64_t                            n_pinned                = 0;
    double                              total_delta_kl          = 0.0; // effective sum of dKL across applied transitions
    double                              total_delta_kl_raw      = 0.0; // unclamped raw sum of dKL
    std::map<std::string, uint64_t>     per_format_counts;
    std::map<std::string, uint64_t>     per_format_bytes;
    AmpDklDiffSummary                   baseline_diff;
    std::vector<AmpDklUnitPlan>         units;
    std::string                         error_msg;
};

const char * amp_dkl_mode_name(AmpDklSourceMode mode);
const char * amp_dkl_ladder_name(AmpDklLadderPreset preset);
bool amp_dkl_parse_ladder(const std::string & name, AmpDklLadderPreset & out);

// Canonical lowercase format normalization + ggml_type lookup (handles short aliases like mx4, aif35, ai65).
std::string amp_dkl_norm_format(const std::string & raw);
bool amp_dkl_lookup_ggml_type(const std::string & fmt_name, ggml_type & out);

// Nominal bit-rate lookup for consistent cross-format delta & anti-starvation floor checks
// (e.g. ait2v=2.0, ait25v2=2.5, ait3v2=3.0, ait35v2=3.5, ait4v_u2_512=4.0, ait5v_u2_512=5.0, ai65nl=6.5, ai8h=8.0).
bool amp_dkl_format_nominal_bpw(const std::string & fmt_name, double & out_bpw);

// Default hard minimum expert format for a target VRAM tier in GiB (0 => unset, <=10 => ait2v, <=12 => ait25v2, <=16 => ait3v2, >16 => ait35v2).
std::string amp_dkl_default_min_expert_format_for_vram_gib(uint32_t vram_gib);

// Return canonical descending format ladders for supported AI+ presets.
//   is_expert: true for routed MoE expert units, false for 2D non-expert units.
//   include_ggml_fallbacks: appends q6_k/iq3_s/iq3_xxs (fp16_standard) where useful.
//   allow_exp_formats: opts into the optional ait5_u rung for these presets.
std::vector<AmpDklFormatSpec> amp_dkl_preset_ladder(
        AmpDklLadderPreset preset,
        bool is_expert,
        bool include_ggml_fallbacks = false,
        bool allow_exp_formats = false);

// Filter a format ladder to formats compatible with (K, M, E) and optionally policy-checked.
std::vector<AmpDklFormatSpec> amp_dkl_filter_ladder_for_shape(
        const std::vector<AmpDklFormatSpec> & ladder,
        int64_t K,
        int64_t M,
        int64_t E,
        const std::string & arch = "",
        bool check_fmt_policy = false,
        bool allow_exp_formats = false);

// Parse probe TSV (supports both Mode A end-to-end dKL and Mode B Hessian distortion rows).
// Required columns:
//   unit_id  format_cur  format_next  bytes_cur  bytes_next  delta_kl
// Optional trailing columns (named in # header or positional):
//   domain  layer  expert  matrix  role  pinned
// Multiple rows with the same (unit_id, format_cur, format_next) and different `domain` values are merged.
bool amp_dkl_read_edges_tsv(const std::string & path, std::vector<AmpDklEdge> & out, std::string * err = nullptr);

// Parse optional TSV baseline or start state (two columns: unit_id  format; comments starting with '#' ignored).
bool amp_dkl_read_state_tsv(const std::string & path, std::unordered_map<std::string, std::string> & out, std::string * err = nullptr);

struct AmpDklLayerCal {
    int32_t     layer_idx           = -1;
    uint64_t    n_mode_b_edges      = 0;      // non-pinned Mode-B edges in this layer
    uint64_t    n_matched           = 0;      // matched finite/compatible Mode-A/Mode-B edge pairs
    uint64_t    n_valid_ratios      = 0;      // matched pairs with finite dKL_A > 0, surr_B > 0, and finite ratio > 0
    uint64_t    n_skipped_degen     = 0;      // matched pairs excluded from alpha ratio (non-finite or non-positive)
    double      alpha               = 1.0;    // calibrated scale multiplier applied to Mode-B scores: dKL_est = alpha * surr_B
    bool        used_fallback       = false;
    std::string fallback_reason     = "none"; // "none" | "global_median" | "unit_default"
    bool        rho_valid           = false;
    double      spearman_rho        = 0.0;    // tie-corrected Spearman rank correlation (valid iff rho_valid)
    bool        low_rho_warning     = false;  // true iff rho_valid && spearman_rho < rho_warn_threshold
    bool        degenerate_rank     = false;  // true iff >=2 finite matched pairs exist but variance is zero
};

struct AmpDklCalOptions {
    uint32_t                      min_probes_per_layer = 3;    // fewer valid positive ratios -> fall back to global median / 1.0
    double                        rho_warn_threshold   = 0.85; // emit low-rho warning when rho_valid && rho < threshold
    std::map<std::string, double> domain_weights;              // optional domain weights when combining multi-domain matches
};

struct AmpDklSurrogateCal {
    bool                        ok                    = false;
    bool                        has_global_alpha      = false;
    double                      global_alpha          = 1.0;
    double                      rho_warn_threshold    = 0.85;
    uint32_t                    min_probes_per_layer  = 3;
    uint64_t                    n_mode_a_edges        = 0;
    uint64_t                    n_mode_b_edges        = 0;
    uint64_t                    n_matched_total       = 0;
    uint64_t                    n_valid_ratios_total  = 0;
    uint64_t                    n_skipped_degen_total = 0;
    uint64_t                    n_mode_a_unmatched    = 0;
    uint64_t                    n_fallback_layers     = 0;
    uint64_t                    n_low_rho_layers      = 0;
    std::vector<AmpDklLayerCal> layers;               // sorted ascending by layer_idx
    std::vector<std::string>    warnings;
    std::string                 error_msg;
};

// Calibrate Mode-B surrogate edge scores per layer using matched Mode-A end-to-end dKL probes.
// Handles both Dense 2D ("blk.<L>.<name>") and MoE ("exp:<L>:<E>[:<up|down|pair>]") unit keys,
// plus explicit edge.layer_idx metadata. On success, writes a scaled copy of mode_b_edges to
// calibrated_out where each non-pinned finite delta_kl entry is multiplied by its layer's robust
// median alpha_L = median(dKL_A / surr_B). Layers with fewer than opts.min_probes_per_layer valid
// positive ratios fall back to the global median ratio (or 1.0 if none exist) with explicit flags.
// Tie-corrected Spearman rank correlation rho_L is computed per layer; layers with rho_L < threshold
// (default 0.85) set low_rho_warning and append a diagnostic entry to warnings.
AmpDklSurrogateCal amp_dkl_calibrate_surrogate_from_mode_a(
        const std::vector<AmpDklEdge> & mode_a_edges,
        const std::vector<AmpDklEdge> & mode_b_edges,
        std::vector<AmpDklEdge>       & calibrated_out,
        const AmpDklCalOptions        & opts = AmpDklCalOptions());

// Core greedy Degrade-One dKL/dBytes allocator.
AmpDklResult amp_dkl_allocate(const std::vector<AmpDklEdge> & edges, const AmpDklOptions & opts);

struct AmpDklLayerBucketPlan;

// Writers (atomic temp-file + rename via amp_portability.h).
// When surr_cal is non-null, writes the additive "surrogate_calibration" diagnostics block to JSON.
// When moe_buckets is non-null, writes the additive "moe_buckets" per-layer bucket + perm block to JSON.
bool amp_dkl_write_json(const std::string & path, const AmpDklResult & res, const AmpDklOptions & opts, std::string * err = nullptr, const AmpDklSurrogateCal * surr_cal = nullptr, const std::vector<AmpDklLayerBucketPlan> * moe_buckets = nullptr);
bool amp_dkl_write_tsv(const std::string & path, const AmpDklResult & res, std::string * err = nullptr);

// Emit a llama-amp-quantize --plan-file compatible "<tensor_name> <ggml_type>" table for 2D non-expert units
// (and uniform 3D expert tensors if present). Restricts target types to formats accepted by llama-amp-quantize
// (plus unchanged source passthrough) and skips per-expert ("exp:...") units.
bool amp_dkl_write_plan_file(const std::string & path, const AmpDklResult & res, uint64_t * n_written, std::string * err = nullptr, bool allow_exp_formats = false, const std::string & arch = "");

// Emit an M5PLAN file when trunk expert pair units ("exp:<layer>:<expert>") use at most 2 distinct tiers
// recognized by amp_m5_find_tier(). Fails loudly on 3-tier plans or per-matrix ("up"/"down") splits.
bool amp_dkl_write_m5plan(const std::string & path, const AmpDklResult & res, const AmpDklOptions & opts, std::string * err = nullptr);

// Per-layer N-bucket packing for static fixed-stride mixed-precision MoE dispatch (llama-moe-bucket.h, up to 8 buckets).
// Each bucket shares an identical (format_gate_up, format_down) pair with gate_proj == up_proj and down_proj >= gate_proj.
struct AmpDklBucketGroup {
    std::string          format_gate_up;
    std::string          format_down;
    ggml_type            type_gate_up = GGML_TYPE_COUNT;
    ggml_type            type_down    = GGML_TYPE_COUNT;
    std::vector<int32_t> expert_ids;
};

struct AmpDklLayerBucketPlan {
    int32_t                        layer_idx        = -1;
    int64_t                        n_expert         = 0;
    int                            n_buckets        = 0; // 1 = uniform (no split needed), 2..8 = N-bucket split
    uint64_t                       bytes_before     = 0; // exact layer expert bytes before packing/merging
    uint64_t                       bytes_after      = 0; // exact layer expert bytes after packing/merging
    int64_t                        delta_bytes      = 0; // signed bytes_after - bytes_before
    uint64_t                       n_merged_groups  = 0;
    uint64_t                       n_merged_experts = 0;
    std::vector<AmpDklBucketGroup> buckets;              // sorted descending by (bpw_gu + bpw_dn, bpw_dn)
    std::vector<uint16_t>          perm;                 // size n_expert when n_buckets >= 2 (3-bit bucket + 13-bit slot)
};

struct AmpDklPackOptions {
    bool     enforce_budget   = true;  // if true and target_bytes > 0, never exceed target_bytes_cap
    uint64_t target_bytes_cap = 0;     // 0 => default to res.target_bytes when enforce_budget is true
    bool     allow_custom     = false; // allow symbolic formats without ggml_type
};

// Group per-expert allocation results into at most max_buckets (2..8) buckets per MoE layer.
// Validates gate == up on every expert, preserves pinned experts, enforces budget cap when requested,
// reports exact bytes_before/bytes_after/delta_bytes, and emits a verified bijective N-bucket permutation table.
bool amp_dkl_pack_moe_buckets(
        const AmpDklResult & res,
        int max_buckets,
        std::vector<AmpDklLayerBucketPlan> & out_layers,
        std::string * err = nullptr,
        const AmpDklPackOptions * pack_opts = nullptr);

// Apply packed N-bucket formats back onto an AmpDklResult (updating unit formats/bytes,
// total_bytes, slack_bytes, met_target, per_format_counts, and per_format_bytes) so JSON/TSV
// outputs match the exact packed <=8-bucket runtime plan.
bool amp_dkl_apply_moe_buckets(
        AmpDklResult & res,
        const std::vector<AmpDklLayerBucketPlan> & layers,
        std::string * err = nullptr);

// ---- Corrected per-expert cost formula & non-circular layer-band guard ----
//
// For expert e in (layer l, role r) and format f:
//   cost(l, r, e, f) = 0.5 * raw_trace[l, r] * s[e] * ||W_e||_F^2 * d[f]
//   s[e] = (hits_eff[e] * Tr(A_e) * Tr(H_e)) / mean_over_experts_in_(l, r)(hits_eff * Tr(A) * Tr(H))
//
// Both Tr(A_e) and Tr(H_e) are per-hit averages; NO cross-layer Tr(H) factor, NO per-role median
// normalization, and NO unmeasured down_boost multiplier.
struct AmpDklExpertRoleInput {
    int32_t             layer_idx      = -1;
    std::string         role;                 // "up" or "down"
    double              raw_trace      = 0.0; // <= 0 => missing (for "up", falls back to 1.0 up/down ratio with warning)
    double              fallback_rt    = 0.0; // paired role's raw_trace (e.g. down raw_trace for missing up)
    std::vector<double> hits;                 // routing hit counts per expert (size E)
    std::vector<double> tr_a;                 // per-hit average output-gradient trace Tr(A_e) (size E; empty => all 1.0)
    std::vector<double> tr_h;                 // per-hit average input Hessian trace Tr(H_e) (size E)
    std::vector<double> frob_norm_sq;         // ||W_e||_F^2 per expert (size E; empty => flat 1.0)
    // Optional Draw-1 flip-aware risk term: adds lambda_90 * raw_flip_trace * s_flip[e] linearly to raw_trace * s[e].
    // Default lambda_90 == 0.0 leaves weights bit-identical to KL-only allocation.
    double              raw_flip_trace           = 0.0;
    double              lambda_90                = 0.0;
    std::vector<double> tr_flip;                 // EB ratio-shrunk per-expert margin trace [E] (includes ||x||^2; empty => all 1.0)
    bool                has_mode_a_flip_spearman = false;
    double              mode_a_flip_spearman     = 1.0; // If measured and < 0.6, auto-zeros lambda_90 on this layer
};

struct AmpDklExpertRoleCost {
    bool                ok                  = false;
    bool                used_up_rt_fallback = false;
    uint64_t            n_zero_hit_floored  = 0;
    uint64_t            n_tr_a_imputed      = 0;
    uint64_t            n_tr_h_imputed      = 0;
    uint64_t            n_tr_flip_imputed   = 0;
    double              effective_raw_trace = 0.0;
    double              effective_lambda_90 = 0.0;
    bool                flip_zeroed_by_rho  = false;
    std::vector<double> s;                  // normalized within-(l, r) KL shares (mean == 1.0)
    std::vector<double> s_flip;             // normalized within-(l, r) flip shares (mean == 1.0 when active)
    std::vector<double> weights;            // w[e] = 0.5 * (eff_rt * s[e] + eff_lam * raw_flip_trace * s_flip[e]) * ||W_e||_F^2
    std::string         warning;
    std::string         error_msg;
};

AmpDklExpertRoleCost amp_dkl_compute_expert_role_costs(const AmpDklExpertRoleInput & in);

// Per-layer Mode-A Q_flip vs Mode-B flip-score Spearman rank correlation safety gate:
// sets effective lambda_90 = 0.0 on any layer where Spearman rho < rho_threshold (default 0.6) or rank is degenerate.
// When a single layer has fewer than min_pairs matched tensors (e.g. 6-7 trunk matrices/layer), automatically pools
// matched pairs across its local `band_size`-layer depth band (default 4 layers) so dense & MoE trunk layers verify cleanly.
struct AmpDklFlipGuardResult {
    bool                      ok              = false;
    double                    rho_threshold   = 0.6;
    std::map<int32_t, double> layer_spearman;    // layer_idx -> Spearman rho (NaN if undefined)
    std::map<int32_t, double> layer_lambda_eff;  // layer_idx -> base_lambda_90 if rho >= threshold, else 0.0
    std::map<int32_t, bool>   layer_band_pooled; // layer_idx -> true when pooled across a local depth band
    uint64_t                  n_layers_zeroed = 0;
    std::vector<std::string>  warnings;
    std::string               error_msg;
};

AmpDklFlipGuardResult amp_dkl_gate_flip_lambda_by_mode_a(
        const std::vector<AmpDklEdge> & mode_a_qflip_edges,
        const std::vector<AmpDklEdge> & mode_b_flip_edges,
        double base_lambda_90,
        double rho_threshold = 0.6,
        const std::map<std::string, double> & domain_weights = {},
        size_t min_pairs = 8,
        int32_t band_size = 4);

struct AmpDklLayerBandGuard {
    bool        ok              = false;
    bool        inverted        = false;
    bool        passed          = false;
    double      band_a_mean_bpw = 0.0; // default L12..L20
    double      band_b_mean_bpw = 0.0; // default L32..L37
    double      diff_bpw        = 0.0; // band_a - band_b
    std::string message;
};

// Non-circular layer-inversion guard: fails if mean bpw in [band_a_lo, band_a_hi] < [band_b_lo, band_b_hi]
// unless a non-empty override_reason is provided.
AmpDklLayerBandGuard amp_dkl_check_layer_band_guard(
        const AmpDklResult & res,
        const std::unordered_map<std::string, double> & bpw_by_format,
        int32_t band_a_lo = 12,
        int32_t band_a_hi = 20,
        int32_t band_b_lo = 32,
        int32_t band_b_hi = 37,
        const std::string & override_reason = "");

} // namespace amp
