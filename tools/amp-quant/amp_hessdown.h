#pragma once

// HESSDOWN: full per-expert input Hessians for a SELECTED set of routed ffn_down_exps experts.
//
// The main calibration keeps only DIAGONAL Hessians for ffn_down_exps (K = 4096: full ones for every expert would be ~17 GB per layer).
// This module holds the pieces that let a targeted calibration pass capture FULL X^T X for a few hundred chosen (layer, expert) pairs and
// the encoder use them:
//   * the selection file (ranked (layer, expert) list, bound to the model and the main calibration it was ranked from),
//   * a buffered fp32 rank-k Gram update (the accumulator of the targeted pass),
//   * the ranking score helpers used by llama-hessdown-rank,
//   * an overlay reader that looks a (tensor, expert) up in one or more subset .ampcal files (MOE_SUBSET_FULL groups).
// Nothing here changes any default path: every piece is reached only through the new --hessdown-* / --hess-down-full flags.

#include "amp_cal_format.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace amp {

// ---- selection file ---------------------------------------------------------------------------------------------------------------
//   HESSDOWN-SEL 1
//   model <hex model fingerprint of the .ampcal the ranking used>
//   cal <hex meta+TOC sha256 of that .ampcal>
//   tensor ffn_down_exps
//   K <K>
//   n <number of entries>
//   <rank> <layer> <expert> <score>        (one line per entry, rank order, rank 0 first)
//   end
struct HdSelEntry {
    int32_t layer  = -1;
    int32_t expert = -1;
    double  score  = 0.0;
};

struct HdSelection {
    std::string             model_hex;
    std::string             cal_hex;
    int64_t                 K = 0;
    std::vector<HdSelEntry> entries;   // rank order
};

bool        hd_write_selection(const std::string & path, const HdSelection & sel, std::string * err);
bool        hd_read_selection(const std::string & path, HdSelection & sel, std::string * err);
// Shard i of n (0 <= i < n): entries whose rank r satisfies r % n == i (every shard gets a similar share of high- and low-ranked experts).
HdSelection hd_shard(const HdSelection & sel, int i, int n);
// Canonical digest of the selected (layer, expert) set (order-independent): part of the checkpoint config, so a resume with another
// selection is refused.
std::string hd_selection_digest(const HdSelection & sel);
// Per layer: strictly ascending expert ids. False (with err) on a duplicate pair or a negative id.
bool        hd_by_layer(const HdSelection & sel, std::map<int32_t, std::vector<int32_t>> & out, std::string * err);

// ---- accumulator --------------------------------------------------------------------------------------------------------------------
// triu (packed upper triangle, row-major, K*(K+1)/2 floats) += sum over the n_rows rows x (K floats each, row stride K) of x^T x.
// Two-level fp32: each call first sums its rows into a per-row temporary, then adds that once into the accumulator, so an accumulator
// entry receives one rounding per call (callers pass blocks of ~128 rows). Zero activations are skipped (squared-ReLU inputs are sparse).
// Threads split the output rows (interleaved, balanced triangular work). Returns false on bad arguments.
bool hd_rank_update_f32(float * triu, int64_t K, const float * rows, int64_t n_rows, int n_threads);

inline uint64_t hd_bytes_per_expert(int64_t K) { return (uint64_t) K * (uint64_t) (K + 1) / 2u * 4u; }

// ---- ranking --------------------------------------------------------------------------------------------------------------------------
// score = routing hits x (diagonal-weighted absolute reconstruction error of the cold encode)
//       = raw_count x rel_err x energy,   energy = sum_{rows, cols} d_c W_rc^2  (d = the expert's calibration diagonal, a per-hit mean)
// i.e. the expert's total diagonal-weighted output error over the calibration tokens.
struct HdRankRow {
    int32_t  layer   = -1;
    int32_t  expert  = -1;
    uint64_t raw     = 0;     // raw routing hits in the calibration
    uint64_t n_eff   = 0;     // Kish effective count (shrinkage)
    double   rel_err = 0.0;   // diagonal-weighted relative error of the cold tier (error table)
    double   energy  = 0.0;   // diagonal-weighted output energy of the expert
    double   abs_err = 0.0;   // rel_err x energy
    double   score   = 0.0;   // raw x abs_err
};
double hd_energy_diag(const float * W, int64_t M, int64_t K, const double * d);
// Sort by score (descending), ties by (layer, expert) ascending: deterministic.
void   hd_rank(std::vector<HdRankRow> & rows);
// How many of the ranked rows fit: stops at top_n (> 0) or when the next expert would push the full-Hessian bytes over budget_bytes (> 0).
size_t hd_select_count(const std::vector<HdRankRow> & ranked, int64_t K, uint64_t budget_bytes, int64_t top_n);

// ---- encoder overlay ------------------------------------------------------------------------------------------------------------------
// One or more subset .ampcal files (outputs of llama-amp-cal --hessdown-select, possibly one per --hessdown-shard). lookup() returns the
// shrunk full Hessian of (tensor, ORIGINAL expert id) when exactly one file holds it, false when none does (the caller keeps its own
// diagonal path). Two files holding the same pair is an error (a double-counted shard), never a silent pick.
bool hd_parse_paths(const std::string & list, std::vector<std::string> & paths);
bool hd_parse_shrink(const std::string & value, double & alpha);

inline bool hd_is_down_weight(const std::string & name) {
    if (name.compare(0, 4, "blk.") != 0) return false;
    const size_t end = name.find_first_not_of("0123456789", 4);
    return end != std::string::npos && end > 4 && name.compare(end, std::string::npos, ".ffn_down_exps.weight") == 0;
}

class HdOverlay {
public:
    // expect_model: the main calibration's model fingerprint; every overlay file must carry the same one.
    // allow_degraded: explicit opt-in (--allow-degraded-cal) to accept overlays carrying AMPCAL_HDR_DEGRADED (never waives fingerprint/size/shape/NaN).
    // expect_model_size: if non-zero, every overlay file's model_file_size must also equal this value (never waived by allow_degraded).
    bool open(const std::vector<std::string> & paths, const std::array<uint8_t, 32> & expect_model, std::string * err,
              bool allow_degraded = false, uint64_t expect_model_size = 0);
    bool empty() const { return readers_.empty(); }
    bool any_degraded() const { return any_degraded_; }
    // Collect all requested (tensor_name, original_expert_id) pairs across opened overlay files (detects cross-file duplicates).
    bool expected_targets(std::set<std::pair<std::string, int32_t>> & out, std::string * err = nullptr) const;
    // 1 = found (H_full, h_diag filled), 0 = not in any overlay, -1 = error (err set).
    // main_raw_counts: optional raw routing counts from the main calibration's group for cross-checking (warns on mismatch).
    // overlay_eff_count: optional out-param receiving the overlay's own Kish effective count n_eff for the matched expert.
    int  lookup(const std::string & tensor_name, int64_t K, int64_t n_experts, int64_t expert, double shrink_alpha,
                std::vector<double> & H_full, std::vector<double> & h_diag, std::string * err,
                const std::vector<uint64_t> * main_raw_counts = nullptr,
                uint64_t * overlay_eff_count = nullptr);
    uint64_t n_hits() const { return n_hits_; }
    uint64_t n_count_mismatches() const { return n_count_mismatches_; }
    // meta+TOC sha256 of every file, in order (binds every group checksum): for the encoder's shard config hash
    std::string identity() const;
private:
    struct Cand { size_t reader; uint32_t gid; };
    std::vector<std::unique_ptr<AmpCalReader>>   readers_;
    std::vector<std::string>                     paths_;
    std::map<std::string, std::vector<Cand>>     by_name_;
    std::string                                  cached_name_;
    std::vector<AmpHessGroupData>                cached_;     // one per candidate of cached_name_
    uint64_t                                     n_hits_ = 0;
    uint64_t                                     n_count_mismatches_ = 0;
    bool                                         any_degraded_ = false;
};

} // namespace amp
