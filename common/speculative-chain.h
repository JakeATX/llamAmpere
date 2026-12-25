#pragma once

// T=8 verify window, MTP-to-suffix-lookup tail chaining, and online cost-aware draft policy.
//
// Pipeline per single-slot MTP draft round (when enabled via LLAMA_SPEC_MTP_LOOKUP_CHAIN=1,
// default ON for Mistral 5 Nano unless LLAMA_SPEC_MTP_LOOKUP_CHAIN=0 or LLAMA_DEFAULTS=legacy):
//
//   1. Pre-MTP suffix lookup:
//      Query the slot's isolated 4-gram suffix index on (hist ++ id_last) with a low match
//      floor (default >= 4 tokens, not gated at a static deep-context cold_min=16 cliff).
//      Short 4..5-token matches cap at 4 drafts; >= 6-token matches may fill up to T=8 (7 drafts).
//      Selected only when predicted E[tok]/verify_ms(k+1) beats EMA MTP throughput by a margin
//      (or probes unmeasured strong matches), keeping prose drag-free.
//
//   2. Cost-aware MTP drafting:
//      When pre-MTP lookup does not fire, choose an online MTP depth cap in [n_min, hard_max]
//      maximizing E[tok(k)] / (est_draft_ms(k) + est_verify_ms(k + 1)) from decayed conditional
//      per-position acceptance and context-banded verify latency EMAs. Automatically shrinks on
//      low-acceptance prose or high-row-cost deep context (100K) and ramps up to T=8 on bursts.
//
//   3. MTP -> suffix-lookup tail chaining:
//      After MTP proposes m tokens (1 <= m < hard_max), query the suffix index on the virtual
//      extended stream (hist ++ id_last ++ mtp_block[0..m-1]). On a >= 4-token suffix match
//      whose marginal gain E[ext]/cost_ext beats MTP alone, append zero-cost continuation tokens
//      up to hard_max (default 7 -> T=8 verify rows) on the SAME single verify pass.
//      Tail positions carry empty draft distributions (exact id-match / point-mass verify),
//      preserving 100% lossless target distribution invariance at any temperature.

#include "llama.h"
#include "speculative-hybrid-ngram.h"

#include <cstdint>
#include <string>
#include <vector>

struct common_spec_chain_config {
    static constexpr int32_t DEFAULT_MAX_DRAFTS = 7;  // 7 drafts -> T=8 verify rows
    static constexpr int32_t MAX_COST_ROWS      = 16; // latency table covers T in [1..16]
    static constexpr int32_t MAX_DRAFTS_LIMIT   = 15; // T <= 16
    static constexpr int32_t N_CTX_BANDS        = 3;  // <8K, 8K..64K, >=64K
    static constexpr int32_t N_MATCH_BUCKETS    = 4;  // [4..5], [6..11], [12..23], [>=24]
    static constexpr int32_t MAX_SUFFIX_LEN     = 64;

    bool    enabled            = false;
    bool    cost_ctrl          = true;  // LLAMA_SPEC_MTP_COST_CTRL=0 disables online MTP cap shrink
    int32_t max_total_drafts   = DEFAULT_MAX_DRAFTS; // LLAMA_SPEC_MTP_LOOKUP_CHAIN_MAX (default 7 -> T=8)
    int32_t pre_min_match      = 4;     // LLAMA_SPEC_MTP_LOOKUP_PRE_MIN   (>= 4)
    int32_t pre_full_match     = 6;     // LLAMA_SPEC_MTP_LOOKUP_FULL_MIN  (>= pre_min_match)
    int32_t short_match_cap    = 4;     // max lookup drafts for [pre_min_match .. pre_full_match-1]
    int32_t tail_min_match     = 4;     // LLAMA_SPEC_MTP_LOOKUP_TAIL_MIN  (>= 4)
    int32_t scan_max           = 0;     // LLAMA_SPEC_MTP_LOOKUP_SCAN      (0 = full history)
    double  lookup_gain_margin = 0.05;  // pre-MTP lookup must beat EMA MTP tok/ms by this fraction

    static bool is_explicitly_disabled();
    static bool is_explicitly_enabled();
    static bool default_enabled_for_arch(const std::string & arch);
    static common_spec_chain_config from_env(bool default_on = false);
};

struct common_spec_chain_match {
    int32_t next_idx  = -1; // index into virtual stream (hist ++ id_last ++ mtp_block) after matched occurrence
    int32_t match_len = 0;  // matched suffix length in tokens ([4..MAX_SUFFIX_LEN] when valid)
    int32_t period    = 0;  // distance from matched end to virtual stream end (>= 1 when valid)
};

// Query `index` for the longest suffix match of the virtual stream:
//   V = hist[0..n_hist-1] ++ id_last ++ mtp_block[0..n_mtp-1]
// Newest occurrence breaks ties. Requires `index` to cover hist[0..n_hist-1].
common_spec_chain_match common_spec_chain_find_virtual(
        const common_spec_hybrid_ngram_index & index,
        const llama_token * hist, int32_t n_hist, llama_token id_last,
        const llama_token * mtp_block, int32_t n_mtp,
        int32_t min_len, int32_t scan_max = 0);

// Extract `count` continuation tokens from virtual stream V starting at `m.next_idx`,
// wrapping periodically by `m.period` so self-overlapping repeats extend cleanly.
std::vector<llama_token> common_spec_chain_extract_span(
        const common_spec_chain_match & m,
        const llama_token * hist, int32_t n_hist, llama_token id_last,
        const llama_token * mtp_block, int32_t n_mtp,
        int32_t count);

// Append lookup continuation tokens onto an MTP draft sequence.
// When `result_q` is non-empty, appends empty candidate rows for each tail token so verification
// applies exact id-match (point-mass target law, zero mode-bias distortion) on every tail position.
void common_spec_chain_append_tail(
        std::vector<llama_token> & result,
        std::vector<std::vector<llama_token_data>> * result_q,
        const std::vector<llama_token> & tail);

enum common_spec_chain_round_kind {
    COMMON_SPEC_CHAIN_ROUND_NONE       = 0,
    COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP = 1,
    COMMON_SPEC_CHAIN_ROUND_MTP_ONLY   = 2,
    COMMON_SPEC_CHAIN_ROUND_MTP_TAIL   = 3,
};

// Per-slot online cost-aware draft depth and MTP-to-lookup chain controller.
struct common_spec_chain_controller {
    static constexpr int32_t MAX_ROWS    = common_spec_chain_config::MAX_COST_ROWS;
    static constexpr int32_t MAX_DRAFTS  = common_spec_chain_config::MAX_DRAFTS_LIMIT;
    static constexpr int32_t N_BANDS     = common_spec_chain_config::N_CTX_BANDS;
    static constexpr int32_t N_BUCKETS   = common_spec_chain_config::N_MATCH_BUCKETS;

    // Context-banded verify latency EMAs: verify_ms[band][T] for T in [1..MAX_ROWS]
    double verify_ms[N_BANDS][MAX_ROWS + 1]     = {};
    double verify_n[N_BANDS][MAX_ROWS + 1]      = {};
    double verify_last[N_BANDS][MAX_ROWS + 1]   = {};
    int32_t active_band                         = 0;
    double  total_rounds                        = 0.0;

    // MTP draft latency EMAs by step count k in [1..MAX_DRAFTS] and per-step fallback
    double draft_ms[MAX_DRAFTS + 1]             = {};
    double draft_n[MAX_DRAFTS + 1]              = {};
    double draft_step_ema                       = 0.0;
    double draft_step_n                         = 0.0;

    // Conditional per-position MTP acceptance: pos_acc[i] / pos_reach[i] for i in [0..MAX_DRAFTS-1]
    double pos_acc[MAX_DRAFTS]                  = {};
    double pos_reach[MAX_DRAFTS]                = {};

    // Rolling MTP throughput EMA (tokens committed / total ms on MTP rounds)
    double mtp_tok_ema                          = 0.0;
    double mtp_ms_ema                           = 0.0;
    double mtp_rounds_ema                       = 0.0;

    // 4-bucket empirical per-token lookup continuation rates
    double lk_ok[N_BUCKETS]                     = {};
    double lk_fail[N_BUCKETS]                   = {};
    double lk_rounds[N_BUCKETS]                 = {};

    // In-flight round tracking (set during draft(), consumed on accept(), timed on observe_timing())
    common_spec_chain_round_kind active_kind    = COMMON_SPEC_CHAIN_ROUND_NONE;
    int32_t active_mtp_k                        = 0;
    int32_t active_tail_k                       = 0;
    int32_t active_pre_k                        = 0;
    int32_t active_match_len                    = 0;
    int32_t active_ctx_len                      = 0;

    // Last accepted round awaiting observe_timing() callback
    common_spec_chain_round_kind pending_timing_kind = COMMON_SPEC_CHAIN_ROUND_NONE;
    int32_t pending_timing_mtp_k                = 0;
    int32_t pending_timing_accepted             = 0;
    int32_t pending_timing_ctx_len              = 0;

    // Per-request telemetry
    uint64_t n_pre_rounds                       = 0;
    uint64_t n_pre_gen                          = 0;
    uint64_t n_pre_acc                          = 0;
    uint64_t n_mtp_rounds                       = 0;
    uint64_t n_tail_rounds                      = 0;
    uint64_t n_tail_gen                         = 0;
    uint64_t n_tail_acc                         = 0;
    uint64_t n_tail_reached                     = 0;
    uint64_t n_cost_shrinks                     = 0;
    int32_t  max_total_draft                    = 0;

    static int32_t match_bucket(int32_t match_len);
    static int32_t ctx_band(int32_t ctx_len);

    // Clear all learned timing, acceptance, and telemetry state.
    void reset_all();

    // Start a new request on this slot: preserve learned hardware verify/draft timing curves,
    // carry 25% of prior acceptance evidence so new workloads adapt fast, reset request counters.
    void begin_request();

    // Switch active context band, seeding unmeasured bands from the nearest measured band.
    void set_context(int32_t ctx_len);

    bool   verify_stale(int32_t rows) const;
    bool   verify_uncertain(int32_t rows) const;
    double est_verify_ms(int32_t rows) const;
    double est_draft_step_ms() const;
    double est_mtp_draft_ms(int32_t k) const;
    double est_mtp_pos_accept(int32_t pos) const;
    double est_mtp_expected_tokens(int32_t k) const;
    double est_mtp_reach_prob(int32_t k) const;
    double est_mtp_tps() const;
    double est_lookup_rate(int32_t match_len) const;

    // Choose cost-optimal MTP depth cap in [n_min, hard_max] for the upcoming round.
    int32_t plan_mtp_cap(const common_spec_chain_config & cfg, int32_t hard_max, int32_t n_min, int32_t ctx_len);

    // Choose optimal pre-MTP lookup span in [0, max_k] (0 = run MTP instead).
    int32_t choose_pre_lookup_len(const common_spec_chain_config & cfg, int32_t max_k, int32_t match_len, int32_t ctx_len);

    // Choose optimal post-MTP tail extension in [0, rem_k] (0 = no tail extension).
    int32_t choose_tail_lookup_len(const common_spec_chain_config & cfg, int32_t rem_k, int32_t mtp_k, int32_t match_len, int32_t ctx_len);

    // Stage 1: update index and attempt pre-MTP suffix lookup. Empty return means proceed to MTP.
    std::vector<llama_token> try_pre_lookup(
            const common_spec_chain_config & cfg,
            common_spec_hybrid_ngram_index & index,
            const llama_token * hist, int32_t n_hist, llama_token id_last,
            int32_t hard_max);

    // Stage 2: mark that neural MTP produced `n_mtp` tokens this round.
    void note_mtp_draft(int32_t n_mtp, int32_t ctx_len);

    // Stage 3: query `index` on virtual stream (hist ++ id_last ++ mtp_block) and return zero-cost
    // tail continuation tokens up to `hard_max - n_mtp`. Empty if no profitable match.
    std::vector<llama_token> try_tail_chain(
            const common_spec_chain_config & cfg,
            const common_spec_hybrid_ngram_index & index,
            const llama_token * hist, int32_t n_hist, llama_token id_last,
            const llama_token * mtp_block, int32_t n_mtp,
            int32_t hard_max);

    // Feedback on verification completion.
    // Returns the round kind that just completed. For MTP_TAIL rounds, populates out_mtp_block
    // and out_mtp_accepted so the neural drafter's adaptive controller scores only its own block.
    common_spec_chain_round_kind on_accept(
            int32_t n_accepted, int32_t n_drafted,
            int32_t * out_mtp_block = nullptr,
            int32_t * out_mtp_accepted = nullptr);

    // Record measured verify and draft wall times (ms) for the most recently accepted round.
    void observe_timing(int32_t verify_rows, double verify_ms_val, double draft_ms_val = -1.0);

    bool has_activity() const {
        return n_pre_rounds > 0 || n_mtp_rounds > 0 || n_tail_rounds > 0;
    }

    std::string stats_summary(size_t seq_id) const;
};
