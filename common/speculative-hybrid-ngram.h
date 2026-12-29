#pragma once

// Hybrid 4-gram prompt-lookup + neural drafter (DFlash2 / built-in MTP / DSpark) relay
// (--spec-hybrid-ngram / --no-spec-hybrid-ngram, LLAMA_SPEC_HYBRID_NGRAM=0/1).
//
// Each slot maintains an isolated, O(1)-amortized 4-gram suffix hash index over its own
// history (prompt + generated tokens so far), guaranteeing zero cross-user leakage under
// multi-user serving (-np > 1).
//
// On every draft round:
//   1. Look up the last 4 tokens ending at id_last in the slot's 4-gram index (newest-first,
//      bounded probe chain, choosing the longest suffix overlap up to 16 tokens; newest on tie).
//   2. If a match meets the active confidence threshold (cold_min while cold, hot_min=4 once a
//      copy streak is confirmed) and the slot is not in cooldown:
//        - Propose K tokens straight from the slot's history (virtual stream hist ++ id_last ++ span).
//        - K is sized by AIMD: starts at k_start (default 7 => verify batch T=8, matching the
//          <=8-row MMVQ sweet spot, capped at in-place rollback capacity on recurrent targets),
//          steps up additively (+8: 7 -> 15 -> 23 -> 31, i.e., T=8 -> 16 -> 24 -> 32) on
//          consecutive full-accept streaks, and immediately steps back down to k_start on any
//          partial accept.
//        - Poor acceptance (< 50%) drops hot mode and triggers exponential cooldown
//          (cool_base * 2^(fail-1), capped at COOL_MAX) so non-copy prose/coding incurs zero drag.
//        - Point-mass verify (empty result_q): target verifies every token with exact rejection
//          sampling / greedy argmax -> 100% mathematically exact output parity at any temperature.
//        - Skips the neural drafter GPU forward pass on hit rounds; the drafter still observes
//          verified target batches via process() and accept(..., is_other=true) to stay synced.
//   3. On miss or cooldown: falls through to the neural drafter with sub-microsecond overhead.

#include "llama.h"
#include "speculative-cinf.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

struct common_spec_hybrid_ngram_params {
    static constexpr int32_t NGRAM_LEN = 4;
    static constexpr int32_t SPAN_MAX  = 63; // max verify batch T = 64 rows
    static constexpr int32_t COOL_MAX  = 64;

    bool    enabled          = false;
    int32_t cold_min         = 8;     // LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN: min suffix match when cold (>= 4)
    int32_t deep_cold_ctx    = 32768; // LLAMA_SPEC_HYBRID_NGRAM_DEEP_CTX: depth >= which deep_cold_min applies (0 = off)
    int32_t deep_cold_min    = 0;     // LLAMA_SPEC_HYBRID_NGRAM_DEEP_COLD_MIN: min cold match at >= deep_cold_ctx (0 = cold_min; 16 on DFlash/MTP)
    int32_t hot_min          = 4;     // LLAMA_SPEC_HYBRID_NGRAM_HOT_MIN:  min suffix match when hot  (>= 4)
    int32_t k_start          = 7;  // LLAMA_SPEC_HYBRID_NGRAM_START:    initial span width (7 -> T=8 MMVQ sweet spot)
    int32_t k_max            = 31; // LLAMA_SPEC_HYBRID_NGRAM_MAX:      max AIMD span width (31 -> T=32)
    int32_t k_step           = 8;  // LLAMA_SPEC_HYBRID_NGRAM_STEP:     AIMD additive increase (+8: 7->15->23->31)
    int32_t rs_step_streak   = 2;  // LLAMA_SPEC_HYBRID_NGRAM_STREAK:   min full-accept rounds before crossing rs_cap
    int32_t rs_wide_min_toks = 21;    // LLAMA_SPEC_HYBRID_NGRAM_WIDE_MIN_TOKS: consecutive accepted tokens before crossing rs_cap
    int32_t rs_wide_max_ctx_w8 = 32768; // LLAMA_SPEC_HYBRID_NGRAM_WIDE_MAX_CTX_W8: max depth for crossing rs_cap when rs_cap >= 7 (0 = no limit)
    int32_t rs_wide_entry    = 15;    // LLAMA_SPEC_HYBRID_NGRAM_WIDE_ENTRY: first width past rs_cap (31 = no steps in between, each new width costs a graph)
    int32_t wide_cool_base   = 8;     // LLAMA_SPEC_HYBRID_NGRAM_WIDE_COOL: base cooldown rounds after a wide-RS partial accept
    int32_t edit_run         = 0;  // LLAMA_SPEC_HYBRID_NGRAM_EDIT_RUN: a reject after this many copied tokens in a row is an edit in a copied text, not a wrong source: no pause (0 = off)
    int32_t cool_base        = 4;  // LLAMA_SPEC_HYBRID_NGRAM_COOL:     base cooldown rounds after <50% acceptance
    int32_t scan_max         = 0;  // LLAMA_SPEC_HYBRID_NGRAM_SCAN:     max trailing tokens searched (0 = all)
    bool    rs_wide          = true; // LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE: allow wide streak past n_rs_seq on 1u RS targets

    static int32_t env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
        const char * s = std::getenv(name);
        if (s == nullptr || s[0] == '\0') {
            return def;
        }
        char * end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end != '\0') {
            return def;
        }
        return (int32_t) std::max<long>(lo, std::min<long>(hi, v));
    }

    static bool env_bool(const char * name, bool def) {
        const char * e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') {
            return def;
        }
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
                std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0 ||
                std::strcmp(e, "no") == 0 || std::strcmp(e, "NO") == 0) {
            return false;
        }
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "ON") == 0 ||
                std::strcmp(e, "true") == 0 || std::strcmp(e, "TRUE") == 0 ||
                std::strcmp(e, "yes") == 0 || std::strcmp(e, "YES") == 0) {
            return true;
        }
        return std::atoi(e) != 0;
    }

    // Resolve enabled state: explicit CLI (-1 = auto, 0 = off, 1 = on) wins over env; env wins over default.
    static bool resolve_enabled(int32_t cli_setting, bool default_on = true) {
        if (cli_setting >= 0) {
            return cli_setting != 0;
        }
        return env_bool("LLAMA_SPEC_HYBRID_NGRAM", default_on);
    }

    static int32_t resolve_k_max() {
        return env_int("LLAMA_SPEC_HYBRID_NGRAM_MAX", 31, 1, SPAN_MAX);
    }

    // Longest span of a server whose slots are deeper than DEEP_CAP_CTX tokens on a card of up to DEEP_CAP_MIB: 15, a verify batch of 16 rows.
    // LLAMA_SPEC_HYBRID_NGRAM_DEEP_CAP=1 (default 0). Reported once, near 750K tokens on a 24 GB card under Windows. Measured on an RTX 3090 under Linux behind
    // 743K tokens (Muse Glimmer 5 bpw, SJ-KVaRN 4/4): rounds of 24 and 32 rows raise the memory peak no more than rounds of 16, and take less time a row.
    // Not for recurrent targets (they have limits of their own) and not when LLAMA_SPEC_HYBRID_NGRAM_MAX is set.
    static constexpr int32_t DEEP_CAP_CTX  = 524288;
    static constexpr size_t  DEEP_CAP_MIB  = 24576;
    static constexpr int32_t DEEP_CAP_SPAN = 15;
    static int32_t deep_cap(int32_t k_max, bool on, bool max_is_set, bool recurrent, int32_t n_ctx_slot, size_t card_mib) {
        const bool cap = on && !max_is_set && !recurrent && n_ctx_slot > DEEP_CAP_CTX && card_mib > 0 && card_mib <= DEEP_CAP_MIB;
        return cap ? std::min(k_max, DEEP_CAP_SPAN) : k_max;
    }
    static bool deep_cap_enabled() {
        return env_bool("LLAMA_SPEC_HYBRID_NGRAM_DEEP_CAP", false);
    }

    static bool rs_wide_enabled() {
        return env_bool("LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE", true);
    }

    static bool env_is_set(const char * name) {
        const char * s = std::getenv(name);
        return s != nullptr && s[0] != '\0';
    }

    int32_t effective_cold_min(int32_t n_hist) const {
        if (deep_cold_ctx > 0 && deep_cold_min > cold_min && n_hist >= deep_cold_ctx) {
            return deep_cold_min;
        }
        return cold_min;
    }

    static common_spec_hybrid_ngram_params from_env(int32_t cli_setting, bool default_on = true, bool deep_cold_16 = false) {
        common_spec_hybrid_ngram_params p;
        p.enabled        = resolve_enabled(cli_setting, default_on);
        p.hot_min        = env_int("LLAMA_SPEC_HYBRID_NGRAM_HOT_MIN",  p.hot_min,        NGRAM_LEN, 32);
        p.cold_min       = env_int("LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN", p.cold_min,       p.hot_min, 32);
        p.deep_cold_ctx  = env_int("LLAMA_SPEC_HYBRID_NGRAM_DEEP_CTX", p.deep_cold_ctx,  0, INT32_MAX);
        const int32_t default_deep_cold_min = (deep_cold_16 && !env_is_set("LLAMA_SPEC_HYBRID_NGRAM_COLD_MIN")) ? 16 : 0;
        p.deep_cold_min  = env_int("LLAMA_SPEC_HYBRID_NGRAM_DEEP_COLD_MIN", default_deep_cold_min, 0, 32);
        p.k_max          = env_int("LLAMA_SPEC_HYBRID_NGRAM_MAX",      p.k_max,          1, SPAN_MAX);
        p.k_start        = env_int("LLAMA_SPEC_HYBRID_NGRAM_START",    p.k_start,        1, p.k_max);
        p.k_step           = env_int("LLAMA_SPEC_HYBRID_NGRAM_STEP",          p.k_step,           1, 32);
        p.rs_step_streak   = env_int("LLAMA_SPEC_HYBRID_NGRAM_STREAK",        p.rs_step_streak,   1, 16);
        p.rs_wide_min_toks   = env_int("LLAMA_SPEC_HYBRID_NGRAM_WIDE_MIN_TOKS",   p.rs_wide_min_toks,   1, 128);
        p.rs_wide_max_ctx_w8 = env_int("LLAMA_SPEC_HYBRID_NGRAM_WIDE_MAX_CTX_W8", p.rs_wide_max_ctx_w8, 0, INT32_MAX);
        p.rs_wide_entry      = env_int("LLAMA_SPEC_HYBRID_NGRAM_WIDE_ENTRY",      p.rs_wide_entry,      1, SPAN_MAX);
        p.wide_cool_base     = env_int("LLAMA_SPEC_HYBRID_NGRAM_WIDE_COOL",       p.wide_cool_base,     0, COOL_MAX);
        p.edit_run         = env_int("LLAMA_SPEC_HYBRID_NGRAM_EDIT_RUN",      p.edit_run,         0, 4096);
        p.cool_base        = env_int("LLAMA_SPEC_HYBRID_NGRAM_COOL",          p.cool_base,        0, COOL_MAX);
        p.scan_max       = env_int("LLAMA_SPEC_HYBRID_NGRAM_SCAN",     p.scan_max,       0, INT32_MAX);
        p.rs_wide        = rs_wide_enabled();
        return p;
    }
};

struct common_spec_hybrid_ngram_match {
    int32_t next = -1; // index of the token following the matched occurrence (-1 = no match)
    int32_t len  = 0;  // suffix match length in tokens (in [4, MAX_LEN] when valid)
};

// Per-slot O(1)-amortized 4-gram suffix hash index.
// Flat open-chained bucket table (1 MiB per active slot, lazily allocated) with bounded
// newest-first hop and match budgets for guaranteed sub-microsecond lookup even at 500K-1M+ context.
struct common_spec_hybrid_ngram_index {
    static constexpr uint32_t K_BUCKETS   = 1u << 18; // 262,144 buckets (1 MiB/slot; ~1.9 mean occupancy at 500K)
    static constexpr uint32_t K_MASK      = K_BUCKETS - 1u;
    static constexpr int32_t  MAX_HOPS    = 64;       // max bucket chain hops (tolerates hash collisions & frequent 4-grams at 100K-1M+)
    static constexpr int32_t  MAX_MATCHES = 32;       // max exact 4-gram suffix extensions evaluated per lookup
    static constexpr int32_t  MAX_LEN     = 32;       // max backward extension check (matches [4, 32] config range)

    std::vector<int32_t> head;       // newest position p >= 3 in each 4-gram bucket (-1 = none)
    std::vector<int32_t> prev;       // previous position < p in same bucket (-1 = none)
    int32_t     n           = 0;     // indexed prefix length: 4-grams ending at p in [3, n) are indexed
    int32_t     n_hist_last = 0;     // history length at last update (drop => context shift => rebuild)
    int32_t     idx_mid     = 0;     // O(1) prefix integrity sentinel index
    llama_token tok_first   = 0;
    llama_token tok_mid     = 0;
    llama_token tok_last    = 0;

    static inline uint32_t ngram4_bucket(llama_token t0, llama_token t1, llama_token t2, llama_token t3) {
        const uint64_t h1 = (uint64_t(uint32_t(t0)) << 32) | uint64_t(uint32_t(t1));
        const uint64_t h2 = (uint64_t(uint32_t(t2)) << 32) | uint64_t(uint32_t(t3));
        uint64_t x = h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL + (h1 << 6) + (h1 >> 2));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return uint32_t(x) & K_MASK;
    }

    void clear() {
        if (!head.empty()) {
            std::fill(head.begin(), head.end(), -1);
        }
        prev.clear();
        n           = 0;
        n_hist_last = 0;
        idx_mid     = 0;
        tok_first   = 0;
        tok_mid     = 0;
        tok_last    = 0;
    }

    // Incrementally index hist[0, n_hist). Rebuilds cleanly on shrink, context shift, or prefix mutation.
    void update(const llama_token * hist, int32_t n_hist) {
        if (hist == nullptr || n_hist < 0) {
            return;
        }
        if (n_hist < n || n_hist < n_hist_last ||
                (n > 0 && (hist[0] != tok_first || hist[idx_mid] != tok_mid || hist[n - 1] != tok_last))) {
            clear();
        }
        n_hist_last = n_hist;
        if (n_hist < 4) {
            n = n_hist;
            if (n > 0) {
                tok_first = hist[0];
                idx_mid   = n / 2;
                tok_mid   = hist[idx_mid];
                tok_last  = hist[n - 1];
            }
            return;
        }
        if (head.empty()) {
            head.assign(K_BUCKETS, -1);
        }
        if ((int32_t) prev.size() < n_hist) {
            prev.resize((size_t) n_hist, -1);
        }
        const int32_t start = std::max<int32_t>(3, n);
        for (int32_t p = start; p < n_hist; ++p) {
            const uint32_t b = ngram4_bucket(hist[p - 3], hist[p - 2], hist[p - 1], hist[p]);
            prev[(size_t) p] = head[b];
            head[b] = p;
        }
        n         = n_hist;
        tok_first = hist[0];
        idx_mid   = n / 2;
        tok_mid   = hist[idx_mid];
        tok_last  = hist[n - 1];
    }

    // Find the best earlier occurrence of the 4-gram ending at (hist[n_hist-3..n_hist-1], id_last).
    // Scans up to MAX_HOPS bucket entries (up to MAX_MATCHES exact 4-gram matches) newest-first
    // and picks the longest suffix match (newest wins ties), stopping early at MAX_LEN.
    common_spec_hybrid_ngram_match find(
            const llama_token * hist, int32_t n_hist, llama_token id_last,
            int32_t min_len, int32_t scan_max = 0) const {
        common_spec_hybrid_ngram_match best;
        if (hist == nullptr || n_hist < 3 || n < 4 || head.empty()) {
            return best;
        }
        const int32_t req = std::max<int32_t>(4, min_len);
        const llama_token t0 = hist[n_hist - 3];
        const llama_token t1 = hist[n_hist - 2];
        const llama_token t2 = hist[n_hist - 1];
        const llama_token t3 = id_last;

        const int32_t p_lo = std::max<int32_t>(3, scan_max > 0 ? n_hist - scan_max : 3);
        const int32_t p_hi = std::min(n, n_hist);
        const uint32_t b = ngram4_bucket(t0, t1, t2, t3);

        int32_t hops    = 0;
        int32_t matches = 0;
        for (int32_t p = head[b]; p >= p_lo && hops < MAX_HOPS && matches < MAX_MATCHES; p = prev[(size_t) p]) {
            if (p >= p_hi) {
                continue;
            }
            ++hops;
            if (hist[p] != t3 || hist[p - 1] != t2 || hist[p - 2] != t1 || hist[p - 3] != t0) {
                continue;
            }
            ++matches;
            int32_t len = 4;
            while (len < MAX_LEN && p - len >= 0 && n_hist - len >= 0 && hist[p - len] == hist[n_hist - len]) {
                ++len;
            }
            if (len > best.len) {
                best.next = p + 1;
                best.len  = len;
                if (best.len >= MAX_LEN) {
                    break;
                }
            }
        }
        if (best.len < req) {
            return {};
        }
        return best;
    }
};

// Per-slot AIMD span controller, cooldown state, 4-gram index, and telemetry.
struct common_spec_hybrid_ngram_state {
    common_spec_hybrid_ngram_index index;
    common_spec_cinf_state         cinf; // LLAMA_SPEC_CINF / LLAMA_SPEC_SUFFIX (speculative-cinf.h); unused when both are off

    // AIMD + cooldown runtime state (cleared on reset())
    int32_t k_cur       = 0;     // current AIMD span target (0 = start at k_start)
    int32_t streak      = 0;     // consecutive full-accept hybrid rounds
    int32_t streak_toks = 0;     // consecutive accepted tokens in current full-accept streak
    int32_t cool        = 0;     // remaining cooldown rounds before next lookup attempt
    int32_t n_fail      = 0;     // consecutive poor (<50% accept) spans
    int32_t wide_cool   = 0;     // remaining rounds capped at rs_cap after a wide-RS partial accept
    int32_t wide_fail   = 0;     // consecutive wide-RS partial accepts (drives exponential wide_cool)
    bool    hot         = false; // true after a strong hybrid accept (unlocks hot_min=4 matching)
    int32_t hot_ttl     = 0;     // consecutive miss rounds before hot decays back to cold
    bool    cooled_last = false; // true if the last propose() skipped lookup due to active cooldown
    int32_t active_n    = 0;     // tokens proposed by hybrid ngram on the in-flight round (0 = neural drafter)
    int32_t last_rs_cap = -1;    // in-place rollback cap for the in-flight round (-1 = non-RS)
    int32_t last_n_hist = 0;     // history length at the in-flight round (for depth-aware RS wide gating)

    static constexpr int32_t HOT_TTL_INIT = 8;

    // Per-request telemetry
    uint64_t n_lookups = 0;
    uint64_t n_hits    = 0;
    uint64_t n_rounds  = 0;
    uint64_t n_gen     = 0;
    uint64_t n_acc     = 0;
    uint64_t n_full    = 0;
    uint64_t n_poor    = 0;
    uint64_t n_cooled  = 0;
    int32_t  max_k     = 0;

    void reset() {
        index.clear();
        cinf.reset_request(); // the calibrated rates stay
        k_cur       = 0;
        streak      = 0;
        streak_toks = 0;
        cool        = 0;
        n_fail      = 0;
        wide_cool   = 0;
        wide_fail   = 0;
        hot         = false;
        hot_ttl     = 0;
        cooled_last = false;
        active_n    = 0;
        last_rs_cap = -1;
        last_n_hist = 0;
        n_lookups   = 0;
        n_hits      = 0;
        n_rounds    = 0;
        n_gen       = 0;
        n_acc       = 0;
        n_full      = 0;
        n_poor      = 0;
        n_cooled    = 0;
        max_k       = 0;
    }

    static int32_t base_span(const common_spec_hybrid_ngram_params & cfg, int32_t cap, int32_t rs_cap) {
        int32_t s = std::min(cfg.k_start, cap);
        if (rs_cap > 0) {
            s = std::min(s, rs_cap);
        }
        return std::max<int32_t>(1, s);
    }

    // Determine how many tokens to propose this round (0 if in cooldown or cap <= 0).
    int32_t want(const common_spec_hybrid_ngram_params & cfg, int32_t cap, int32_t rs_cap) {
        const int32_t eff_cap = std::min(cap, cfg.k_max);
        if (!cfg.enabled || eff_cap <= 0) {
            return 0;
        }
        if (cool > 0) {
            cool--;
            n_cooled++;
            cooled_last = true;
            if (wide_cool > 0) {
                wide_cool--;
            }
            return 0;
        }
        const int32_t k0 = base_span(cfg, eff_cap, rs_cap);
        int32_t k = k_cur > 0 ? std::min(eff_cap, std::max(k0, k_cur)) : k0;
        if (rs_cap > 0 && wide_cool > 0 && k > rs_cap) {
            k = std::min(eff_cap, rs_cap);
        }
        return std::max<int32_t>(1, k);
    }

    // Attempt to propose a hybrid 4-gram draft span for this slot.
    // Returns empty vector on miss/cooldown (caller falls through to neural drafter).
    std::vector<llama_token> propose(
            const common_spec_hybrid_ngram_params & cfg,
            const llama_token * hist, int32_t n_hist, llama_token id_last,
            int32_t cap, int32_t rs_cap = -1, const common_spec_cinf_params * cx = nullptr) {
        std::vector<llama_token> span;
        active_n    = 0;
        cooled_last = false;
        last_rs_cap = rs_cap;
        last_n_hist = n_hist;

        int32_t eff_cap = std::min(cap, cfg.k_max);
        // At deep context (> 32K) on RS targets whose in-place cap already hits the T=8 MMVQ sweet spot (rs_cap >= 7,
        // e.g. DFlash2 or 24 GB 1u Qwen4 MTP), stay in-place so we avoid 7 ms GDN checkpoint saves + wide 100K KV reads.
        // Narrow RS targets (rs_cap <= 4, e.g. small-card/multi-slot MTP) still benefit from wide AIMD at 100K.
        if (rs_cap >= 7 && cfg.rs_wide_max_ctx_w8 > 0 && n_hist > cfg.rs_wide_max_ctx_w8) {
            eff_cap = std::min(eff_cap, rs_cap);
        }
        if (!cfg.enabled || eff_cap <= 0 || hist == nullptr || n_hist < 4) {
            return span;
        }
        if (cx != nullptr && (cx->on || cx->suffix)) {
            return propose_x(cfg, *cx, hist, n_hist, id_last, eff_cap, rs_cap);
        }

        // Keep index incrementally updated in O(1) per new token even during cooldown so
        // the first round after cooldown does not pay a bulk catch-up scan.
        index.update(hist, n_hist);

        const int32_t k_want = want(cfg, eff_cap, rs_cap);
        if (k_want <= 0) {
            return span;
        }

        n_lookups++;
        const int32_t req_min = hot ? cfg.hot_min : cfg.effective_cold_min(n_hist);
        const auto m = index.find(hist, n_hist, id_last, req_min, cfg.scan_max);
        if (m.next < 0 || m.len < req_min) {
            // Miss: step AIMD target back down to base width for next hit and decay hot mode
            k_cur       = 0;
            streak      = 0;
            streak_toks = 0;
            if (wide_cool > 0) {
                wide_cool--;
            }
            if (hot) {
                if (hot_ttl > 0) {
                    hot_ttl--;
                }
                if (hot_ttl <= 0) {
                    hot = false;
                }
            }
            return span;
        }

        n_hits++;
        span.reserve((size_t) k_want);
        for (int32_t i = 0; i < k_want; ++i) {
            const int32_t k = m.next + i;
            span.push_back(k < n_hist ? hist[k] : (k == n_hist ? id_last : span[(size_t) (k - n_hist - 1)]));
        }
        return span;
    }

    // the 4-gram index miss: AIMD target back to base width, hot mode decays
    void on_miss() {
        k_cur       = 0;
        streak      = 0;
        streak_toks = 0;
        if (wide_cool > 0) {
            wide_cool--;
        }
        if (hot) {
            if (hot_ttl > 0) {
                hot_ttl--;
            }
            if (hot_ttl <= 0) {
                hot = false;
            }
        }
    }

    // propose() with the suffix automaton as the match finder (cx.suffix) and/or the calibrated copy gate (cx.on).
    // With cx.on the gate sizes the span and decides copy vs drafter; the AIMD width and cooldown are not used.
    std::vector<llama_token> propose_x(
            const common_spec_hybrid_ngram_params & cfg, const common_spec_cinf_params & cx,
            const llama_token * hist, int32_t n_hist, llama_token id_last, int32_t eff_cap, int32_t rs_cap) {
        std::vector<llama_token> span;
        const bool sam_ok = cx.suffix && cinf.sam.update(hist, n_hist, cx.max_tokens);
        if (!sam_ok) {
            index.update(hist, n_hist);
        }
        if (cx.on) {
            cinf.score(cx, hist, n_hist, id_last);
        }
        const int32_t k_want = cx.on ? eff_cap : want(cfg, eff_cap, rs_cap);
        if (k_want <= 0) {
            return span;
        }

        n_lookups++;
        const int32_t req_min = cx.on ? cx.min_len : (hot ? cfg.hot_min : cfg.effective_cold_min(n_hist));
        int32_t next = -1;
        int32_t len  = 0;
        if (sam_ok) {
            len = cinf.sam.match(id_last, &next);
        } else {
            const auto m = index.find(hist, n_hist, id_last, req_min, cfg.scan_max);
            next = m.next;
            len  = m.len;
        }
        if (next < 0 || len < req_min) {
            on_miss();
            cinf.run = false; // the copy run ended: the next match starts cold
            return span;
        }
        if (sam_ok) {
            cinf.n_sam++;
        }
        cinf.max_len = std::max(cinf.max_len, len);

        const int32_t n_chain = cx.on ? std::max(k_want, common_spec_cinf_params::CHAIN_MAX) : k_want;
        std::vector<llama_token> chain;
        chain.reserve((size_t) n_chain);
        for (int32_t i = 0; i < n_chain; ++i) {
            const int32_t k = next + i;
            chain.push_back(k < n_hist ? hist[k] : (k == n_hist ? id_last : chain[(size_t) (k - n_hist - 1)]));
        }
        if (!cx.on) {
            n_hits++;
            return chain;
        }

        const int32_t bucket = cinf.bucket_of(len);
        cinf.n_match++;
        const int32_t W = cinf.width(cx, bucket, n_chain, k_want, rs_cap);
        if (W > 0) {
            n_hits++;
            cinf.n_copy++;
            span.assign(chain.begin(), chain.begin() + W);
        }
        cinf.set_pending(n_hist, id_last, bucket, std::move(chain));
        return span;
    }

    void on_draft(int32_t n) {
        active_n = n;
        if (n > 0) {
            n_rounds++;
            n_gen += (uint64_t) n;
            if (n > max_k) {
                max_k = n;
            }
        }
    }

    // Feedback after target verification of a hybrid 4-gram round.
    void on_accept(const common_spec_hybrid_ngram_params & cfg, int32_t n_accepted, int32_t n_drafted = -1) {
        const int32_t n_prop = active_n;
        active_n = 0;
        if (n_prop <= 0) {
            return;
        }
        const int32_t n   = (n_drafted > 0 && n_drafted < n_prop) ? n_drafted : n_prop;
        const int32_t acc = std::max<int32_t>(0, std::min(n_accepted, n));
        n_acc += (uint64_t) acc;

        const int32_t k0 = base_span(cfg, cfg.k_max, last_rs_cap);
        const bool was_wide_rs = last_rs_cap > 0 && n > last_rs_cap;

        if (acc >= n) {
            // Full acceptance: confirm hot mode, clear failure streak, AIMD step-up
            const bool deep_active = cfg.effective_cold_min(last_n_hist) > cfg.cold_min;
            n_full++;
            n_fail = 0;
            streak++;
            streak_toks += acc;
            hot     = true;
            hot_ttl = deep_active ? 1 : HOT_TTL_INIT;
            if (was_wide_rs) {
                wide_fail = 0;
                wide_cool = 0;
            } else if (wide_cool > 0) {
                wide_cool--;
            }

            const int32_t cur = std::max(k0, n);
            const bool crossing_rs = last_rs_cap > 0 && cur <= last_rs_cap && (cur + cfg.k_step) > last_rs_cap;
            const bool depth_ok = !(last_rs_cap >= 7 && cfg.rs_wide_max_ctx_w8 > 0 && last_n_hist > cfg.rs_wide_max_ctx_w8);
            if (!crossing_rs) {
                k_cur = std::min(cfg.k_max, cur + cfg.k_step);
            } else if (cfg.rs_wide && depth_ok && wide_cool == 0 && streak >= cfg.rs_step_streak && streak_toks >= cfg.rs_wide_min_toks) {
                // Amortize the RS checkpoint save over at least rs_wide_entry tokens (15: T=16) on entry into wide mode
                const int32_t wide_entry = std::max<int32_t>(cfg.rs_wide_entry, cur + cfg.k_step);
                k_cur = std::min(cfg.k_max, wide_entry);
            } else {
                k_cur = std::min(cfg.k_max, last_rs_cap);
            }
            return;
        }

        // Partial acceptance: immediate multiplicative drop back to base width
        const bool edit = cfg.edit_run > 0 && streak_toks + acc >= cfg.edit_run;
        streak      = 0;
        streak_toks = 0;
        k_cur       = k0;
        if (was_wide_rs && cfg.wide_cool_base > 0) {
            wide_fail = std::min(wide_fail + 1, 6);
            wide_cool = std::min(common_spec_hybrid_ngram_params::COOL_MAX, cfg.wide_cool_base << (wide_fail - 1));
        } else if (wide_cool > 0) {
            wide_cool--;
        }

        if (edit) {
            // the text was copied up to here: look for the place after the edit at once, with the short match
            n_fail  = 0;
            hot     = true;
            hot_ttl = HOT_TTL_INIT;
        } else if (acc * 2 < n) {
            // Poor acceptance (< 50%): drop hot mode and apply exponential cooldown
            n_poor++;
            hot     = false;
            hot_ttl = 0;
            if (cfg.cool_base > 0) {
                n_fail = std::min(n_fail + 1, 8);
                cool   = std::min(common_spec_hybrid_ngram_params::COOL_MAX, cfg.cool_base << (n_fail - 1));
            }
        } else {
            // Decent partial acceptance (>= 50%, e.g., end of copied block): no cooldown.
            // At deep context (tightened cold_min), drop hot so the end of a copied block does not
            // immediately fish for random 4-gram collisions across 100K+ tokens of prompt history.
            const bool deep_active = cfg.effective_cold_min(last_n_hist) > cfg.cold_min;
            n_fail  = 0;
            hot     = !deep_active;
            hot_ttl = deep_active ? 0 : HOT_TTL_INIT;
        }
    }
};
