#pragma once

// Per-expert hot/cold tier allocator for NemoChonk (every layer keeps BOTH groups).
//
// One global byte budget for all routed experts of the file. For every MoE layer the experts are split
// into a hot group (higher-bit tier, e.g. native MXFP4) and a cold group (lower-bit tier, e.g. AIF25_V3).
// The hot COUNT differs from layer to layer; the choice is made per expert, by measured benefit per byte:
//
// gain(l, e) = usage(l, e) * sens(l) * (err_cold(l, e) - err_hot(l, e))     (SIGNED: negative when the hot tier is worse)
// loss(plan) = sum over l, e of usage * sens * err_{tier of e}
//
// Slots inside a group are equal-sized (every expert of a tier has the same bytes), which is what the
// expert cache needs. Hot counts move in multiples of `hot_step` so layers share a few cache groups
// (llama_moe_cache_same_layout needs identical shape + type + stride; an arbitrary hot count per layer
// would make one cache group per layer, each paying its own zero/stage slots).
//
// Optimality:
// - In static equal-cost mode (pcie_cost_weight == 0, max_pcie_growth == 0, min_gain_per_cost == 0),
// every extra step costs the same bytes and inside one layer step gains are non-increasing, so taking
// the globally largest positive steps is the exact optimum of the step-quantised problem. Ties break
// by layer_idx ascending, then expert index ascending.
// - In PCIe-aware mode (pcie_cost_weight > 0 or max_pcie_growth > 0 or min_gain_per_cost > 0), each
// unconstrained per-layer batch step optimizes gain/cost via Dinkelbach iteration against a global-cache
// Che-LRU miss-traffic proxy; steps exceeding max_pcie_growth fall back to bounded feasible low-PCIe
// search verified against exact proxy recomputation. Cross-step allocation is greedy and models a single
// fungible byte cache across layers rather than per-layout runtime cache groups.
// Steps beyond the mandatory min_hot are taken only while their gain is > 0, so the plan never pays
// bytes for a tier that is worse (a lossy repack can be worse than staying in the cold tier).

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace amp {

struct AmpM5LayerInput {
    int32_t             layer_idx = -1;
    std::vector<double> usage;         // [E] raw routing counts (NOT Kish n_eff), >= 0
    double              sens = 1.0;    // layer sensitivity from the calibration probe, > 0
    std::vector<double> err_hot;       // [E] relative quantisation error in the hot tier; empty = all err_hot_default
    std::vector<double> err_cold;      // [E] relative quantisation error in the cold tier; empty = all err_cold_default
    // Optional richer signals (empty = unused / backward-compatible):
    std::vector<double> gate_sq;       // [E] sum of squared router gate weights per expert (AMPCAL v4)
    std::vector<double> err_hot_up;    // [E] separate up-projection error in hot tier
    std::vector<double> err_hot_down;  // [E] separate down-projection error in hot tier
    std::vector<double> err_cold_up;   // [E] separate up-projection error in cold tier
    std::vector<double> err_cold_down; // [E] separate down-projection error in cold tier
    std::vector<double> energy;        // [E] diagonal-weighted output energy per expert (layer-normalized when layer_norm_ranking=true)
};

struct AmpM5AllocOptions {
    uint64_t budget_bytes  = 0;   // expert payload of the whole file, hot + cold
    uint64_t bytes_hot     = 0;   // per expert (up + down) in the hot tier
    uint64_t bytes_cold    = 0;   // per expert (up + down) in the cold tier; must be < bytes_hot
    int32_t  hot_step      = 32;  // hot count granularity (and the minimum unit of change)
    int32_t  min_hot       = 32;  // every layer keeps at least this many hot experts (rounded up to a step)
    int32_t  min_cold      = 32;  // every layer keeps at least this many cold experts
    double   err_hot_default  = 0.0; // used when a layer has no err_hot vector (0 = exact native bytes)
    double   err_cold_default = 1.0; // used when a layer has no err_cold vector
    // Runtime global-cache Che-LRU miss / PCIe transfer cost proxy:
    // step_score = marginal_dKLD / (resident_bytes + pcie_cost_weight * est_delta_pcie_bytes)
    // Exact legacy parity requires: layer_norm_ranking == false, pcie_cost_weight == 0,
    // max_pcie_growth == 0, min_gain_per_cost == 0, gate_sq_blend == 0, and empty energy/up/down vectors.
    double   pcie_cost_weight = 0.0;   // >0 enables global-cache Che-LRU miss & eviction-externality cost denominator (CLI defaults to 0.0; opt-in via --experimental-pcie)
    uint64_t cache_bytes      = 0;     // GPU global expert cache proxy capacity in bytes (required >0 when pcie_cost_weight > 0 or max_pcie_growth > 0)
    double   topk_per_token   = 10.0;  // experts activated per token per layer (for access frequency f(L,e))
    double   max_pcie_growth  = 0.0;   // >0: hard cap on fractional global-cache proxy miss-byte growth over baseline (0 baseline -> 0 cap)
    double   min_gain_per_cost = 0.0;  // >0: stop promoting when marginal_dKLD / effective_cost falls below hurdle
    // Optional gate^2 weighting & separate up/down error weights:
    double   gate_sq_blend    = 0.0;   // [0,1]: 0 = raw usage only, 1 = pure gate^2 mass (scaled to layer usage), (0,1) = blend
    double   up_err_weight    = 0.5;   // weight on up-projection error when err_*_up/down are supplied
    double   down_err_weight  = 0.5;   // weight on down-projection error when err_*_up/down are supplied
    // Optional layer-normalized ranking:
    bool     layer_norm_ranking = false; // true normalizes per-layer raw score before applying L.sens (CLI defaults to false / --rank-raw)
};

// ---- ranking evidence  ------------------------------------------------------------
// Tracks whether an equal-score tie population straddles the ACTUAL hot/cold membership boundary so that
// expert ID alone decides which tied experts go hot vs cold.
struct AmpRankEvidence {
    int64_t n_expert    = 0;
    int64_t n_hot       = 0;     // experts on the hot side of the cutoff
    int64_t n_zero      = 0;     // experts with zero hits
    double  events      = 0.0;   // sum of the scores (routed events when the scores are raw counts)
    int64_t tie_size    = 0;     // size of the equal-score population that has members on BOTH sides of the cutoff (0 = none)
    int64_t tie_in_hot  = 0;     // of those, how many land hot
    int64_t tie_in_cold = 0;     // ... and cold, chosen by expert ID alone
    double  tie_score   = 0.0;
};

// Check an already-populated AmpRankEvidence record against the zero-evidence and max_tie limits.
inline bool amp_rank_evidence_check(const AmpRankEvidence & ev, std::string * why = nullptr, int64_t max_tie = 8) {
    auto fail = [&](const std::string & m) { if (why) *why = m; return false; };
    if (ev.tie_size <= 0 || ev.tie_in_hot <= 0 || ev.tie_in_cold <= 0) return true;
    if (ev.tie_score == 0.0) {
        return fail(std::to_string((long long) ev.tie_size) + " experts have zero hits/gain and straddle the hot/cold cutoff (" +
                    std::to_string((long long) ev.tie_in_hot) + " would go hot, " + std::to_string((long long) ev.tie_in_cold) +
                    " cold) purely by expert ID: no evidence ranks them");
    }
    if (ev.tie_size > max_tie) {
        return fail(std::to_string((long long) ev.tie_size) + " experts tie at " + std::to_string(ev.tie_score) +
                    " across the hot/cold cutoff (" + std::to_string((long long) ev.tie_in_hot) +
                    " hot / " + std::to_string((long long) ev.tie_in_cold) + " cold by expert ID); limit " +
                    std::to_string((long long) max_tie));
    }
    return true;
}

struct AmpM5LayerPlan {
    int32_t               layer_idx = -1;
    int64_t               n_expert  = 0;
    int64_t               n_hot     = 0;
    int64_t               n_cold    = 0;
    std::vector<uint8_t>  is_hot;   // [E] 1 = hot
    std::vector<uint16_t> perm;     // B2 perm: bit15 = cold, bits 0..14 = slot (ascending expert order per group)
    double                loss      = 0.0;
    // Effective selection-score cutoff tie evidence evaluated against actual final is_hot membership.
    AmpRankEvidence       cutoff_evidence;
    bool                  has_cutoff_evidence = false;
};

struct AmpM5Plan {
    std::string                 tier_hot;   // names from amp_m5_find_tier(); empty tier_cold = uniform plan
    std::string                 tier_cold;
    std::vector<AmpM5LayerPlan> layers;
    uint64_t                    bytes     = 0;  // sum of hot + cold expert bytes
    uint64_t                    budget    = 0;
    double                      loss      = 0.0;
    int64_t                     n_hot_total = 0;
    int64_t                     n_cold_total = 0;
    // Estimated global-cache Che-LRU proxy miss bytes/token at the min_hot baseline and final plan.
    double                      est_pcie_miss_bytes_base = 0.0;
    double                      est_pcie_miss_bytes_plan = 0.0;
    // Exact reason the planner stopped promoting optional steps ("budget", "no_positive_gain", "max_pcie_growth", "min_gain_per_cost", "all_hot").
    std::string                 stop_reason;
    // evidence the plan was made from (M5PLAN 2). Empty strings = an old unbound plan (version 1).
    int                         version     = 0;
    std::string                 ev_model;    // model fingerprint (hex) the calibration was taken from
    std::string                 ev_cal;      // .ampcal metadata+TOC sha256 (hex): binds every Hessian group checksum
    std::string                 ev_counts;   // usage counts file sha256 ("none" when the counts came from the .ampcal)
    std::string                 ev_err;      // error table sha256 ("none" = synthetic power law, only with the explicit fallback flag)
    std::string                 ev_policy;   // free text: hot step, min hot/cold, budget source (covered by the body checksum)
    bool                        body_checked = false; // the body checksum line was present and matched
};

// Per-layer normalization denominator (sum of positive unnormalized gains in layer L) and per-expert gain.
double amp_m5_layer_norm_denom(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt);
double amp_m5_expert_gain(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e,
                          double layer_norm_denom = -1.0);

// Ranked expert entry produced by amp_m5_rank_experts() (layer-normalized when opt.layer_norm_ranking=true).
struct AmpM5RankedExpert {
    int32_t layer_idx  = -1;
    int64_t expert_idx = -1;
    double  raw_score  = 0.0;
    double  score      = 0.0;
};
std::vector<AmpM5RankedExpert> amp_m5_rank_experts(const std::vector<AmpM5LayerInput> & layers,
                                                   const AmpM5AllocOptions & opt,
                                                   const AmpM5Plan * cold_only_plan = nullptr);

// The planner. Returns false with a plain message if inputs are invalid, intermediate gains/losses or
// byte totals overflow, Che-LRU fails to converge, or budget cannot hold the mandatory minimum groups.
bool amp_m5_plan_experts(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                         AmpM5Plan & out, std::string * err);

// Baseline for comparison only: each whole layer is hot or cold (the thing the owner forbids shipping).
bool amp_m5_plan_whole_layer(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                             AmpM5Plan & out, std::string * err);

// Objective of an arbitrary plan against the same inputs (used by tests and by --m5-report).
double amp_m5_plan_loss(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                        const AmpM5Plan & plan);

// Plan file: one text file, versioned, diffable.
// M5PLAN 1
// tiers <hot> <cold>
// shape <latent> <ff> <n_expert>
// layer <idx> <n_expert> <n_hot>
// H/C string of length n_expert
// Version 2 adds: model / cal / counts / err / policy lines and a final "check <sha256 of every line before it>" line, so a hand-edited plan
// (swapped tier names, flipped H/C) is refused. Version 1 files still read (version = 1, no evidence).
bool amp_m5_write_plan(const std::string & path, const AmpM5Plan & plan, int64_t latent, int64_t ff, std::string * err);
bool amp_m5_read_plan(const std::string & path, AmpM5Plan & plan, int64_t * latent, int64_t * ff, std::string * err);

// Recompute the byte total of a plan from the per-expert tier bytes and check the tier order (hot must be larger than cold) and that the
// recorded payload matches. Returns false with the numbers when the recorded fields do not agree with the layers.
bool amp_m5_plan_verify_bytes(const AmpM5Plan & plan, uint64_t bytes_hot, uint64_t bytes_cold, std::string * err);

// Build the B2 perm from an is_hot vector (ascending expert order inside each group).
bool amp_m5_build_perm(const std::vector<uint8_t> & is_hot, std::vector<uint16_t> & perm,
                       int64_t * n_hot, int64_t * n_cold, std::string * err);


// Per-expert usage / score vectors must RANK the experts. Missing (wrong size), non-finite, negative, all-zero or all-equal vectors
// cannot, and a planner that gets one silently falls back to expert-ID order (the DeepSeek B2 cold bucket = experts 307..383 bug).
// Returns true when the vector can rank; otherwise false and *why says how. Shared by the B2 preflight and llama-m5-plan.
inline bool amp_expert_scores_rank(const std::vector<double> & v, int64_t n_expert, std::string * why = nullptr) {
    auto fail = [&](const char * m) { if (why) *why = m; return false; };
    if (n_expert < 2 || (int64_t) v.size() != n_expert) return fail("missing (no per-expert scores of the right length)");
    double mn = v[0], mx = v[0];
    for (double x : v) {
        if (!std::isfinite(x) || x < 0.0) return fail("non-finite or negative");
        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }
    if (mx <= 0.0) return fail("all zero");
    if (mx == mn) return fail("flat (all experts equal)");
    return true;
}

// Hot = the n_hot highest scores, ties broken by lower expert ID (the order every split in this tree uses).
// Returns false when the evidence is insufficient: the tied population across the cutoff has zero score (no evidence at all about
// those experts) or is larger than max_tie. ev is always filled when the vector is well formed (right size, finite, non-negative).
inline bool amp_expert_ranking_evidence(const std::vector<double> & v, int64_t n_hot, AmpRankEvidence & ev, std::string * why = nullptr, int64_t max_tie = 8) {
    ev = AmpRankEvidence{};
    auto fail = [&](const std::string & m) { if (why) *why = m; return false; };
    const int64_t E = (int64_t) v.size();
    ev.n_expert = E; ev.n_hot = n_hot;
    for (double x : v) {
        if (!std::isfinite(x) || x < 0.0) return fail("non-finite or negative score");
        ev.events += x;
        if (x == 0.0) ++ev.n_zero;
    }
    if (n_hot <= 0 || n_hot >= E) return true; // everything on one side: nothing to rank
    std::vector<int64_t> idx((size_t) E);
    for (int64_t i = 0; i < E; ++i) idx[(size_t) i] = i;
    // stable by (score desc, id asc)
    for (int64_t i = 1; i < E; ++i) {
        const int64_t k = idx[(size_t) i]; int64_t j = i - 1;
        while (j >= 0 && (v[(size_t) idx[(size_t) j]] < v[(size_t) k])) { idx[(size_t) (j + 1)] = idx[(size_t) j]; --j; }
        idx[(size_t) (j + 1)] = k;
    }
    const double s_last_hot = v[(size_t) idx[(size_t) (n_hot - 1)]], s_first_cold = v[(size_t) idx[(size_t) n_hot]];
    if (s_last_hot != s_first_cold) return true;
    ev.tie_score = s_last_hot;
    for (int64_t r = 0; r < E; ++r) {
        if (v[(size_t) idx[(size_t) r]] != ev.tie_score) continue;
        ++ev.tie_size;
        if (r < n_hot) ++ev.tie_in_hot; else ++ev.tie_in_cold;
    }
    if (ev.tie_score == 0.0)
        return fail(std::to_string((long long) ev.tie_size) + " experts have zero hits and straddle the hot/cold cutoff (" + std::to_string((long long) ev.tie_in_hot) +
                    " would go hot, " + std::to_string((long long) ev.tie_in_cold) + " cold) purely by expert ID: no evidence ranks them");
    if (ev.tie_size > max_tie)
        return fail(std::to_string((long long) ev.tie_size) + " experts tie at " + std::to_string(ev.tie_score) + " hits across the hot/cold cutoff (" + std::to_string((long long) ev.tie_in_hot) +
                    " hot / " + std::to_string((long long) ev.tie_in_cold) + " cold by expert ID); limit " + std::to_string((long long) max_tie));
    return true;
}

// Total routed events must be tokens x top-k (within tol, a fraction). expected <= 0 means "not known" and is itself a failure.
inline bool amp_routed_events_match(double events, double expected, double tol, std::string * why = nullptr) {
    if (!(expected > 0.0)) { if (why) *why = "expected routed events (tokens x top-k) not known"; return false; }
    if (std::fabs(events - expected) > tol * expected) {
        if (why) *why = "routed events " + std::to_string((long long) events) + " vs tokens x top-k " + std::to_string((long long) expected) + " (tolerance " + std::to_string(tol) + ")";
        return false;
    }
    return true;
}

} // namespace amp
