#pragma once

// Copy mode (--spec-copy-tail N, default 0 = off): a context-lookup tail fused onto the model drafter's block.
//
// When the text being generated repeats an earlier stretch of the request (quoting, applying an edit to a file,
// reproducing code), the tokens after the drafter's block can be read from the earlier occurrence at no drafter
// cost. The tail is appended after the block and verified in the same target pass. Tail positions carry no draft
// distribution: the target samples its own token and the tail token is kept only if it is the same one
// (point mass), so the output law is the target's at any temperature.
//
// Gating (a wide verify costs rows, see the 8 -> 9 row step on the dense 27B):
//   - match:   the most recent earlier occurrence of the last tokens; >= long_min tokens is used on its own,
//              a shorter one (>= short_min) only when the drafter's block repeats it for >= agree tokens;
//   - block:   a block that departs from the copy anywhere drops the tail (the tail could not be reached, or the
//              copy has ended);
//   - trigger: the tail is scheduled only after full-accept rounds, counted by the adaptive depth controller
//              (narrow = depth 1, wide = depth 2); any miss inside the block leaves wide at once.
// A match may overlap its own suffix, which makes a periodic repeat continue.
//
// Copy-first (--spec-copy-first N, LLAMA_SPEC_COPY_FIRST=N; 0 = off): a lookup span INSTEAD of the drafter's block.
// When the last first_min tokens (id_last included) repeat an earlier stretch of the request prompt (by default only
// the prompt: LLAMA_SPEC_COPY_FIRST_SRC=all also searches the reply so far), the round verifies up to
// N tokens read from that stretch and the model drafter does not run; otherwise the drafter drafts as usual. Same
// point-mass verify as the tail. The span starts at first_start tokens and doubles after every full accept (up to N);
// a partial accept drops it back to first_start, and an accept of less than half starts a cool-down (first_cool
// rounds, doubling per poor span in a row). Only for drafters whose state follows the target batches and whose
// accept() keeps no per-draft state (DFlash, DSpark); the server sets the cap (context, request, shared budgets).
//
//   - credit:  a tail of which less than half was accepted starts a cool-down (no tail for cool, 2x cool, ...
//              rounds, doubling per poor tail in a row, up to COOL_MAX); a tail accepted for at least half clears it.
//
// Rollback on a recurrent/hybrid target (the server side, see server-context.cpp): the recurrent state can be
// rolled back in place by up to n_rs_seq tokens from the end of the verify batch. The server caps the tail at
// n_rs_seq, so a miss inside the tail always rolls back in place; only a miss inside the block of a wide round
// is deeper, and that one restores a checkpoint and replays. The checkpoint is not taken every wide round: one
// taken at most LLAMA_SPEC_COPY_CKPT_STALE tokens ago is reused, and the replay then re-decodes from it.
// --spec-copy-rs sizes the snapshots for block + tail instead (more VRAM).

#include "llama.h"
#include "speculative-adaptive.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct common_speculative_copy_params {
    int32_t tail      = 0;  // lookup tokens appended per round (0 = off)
    int32_t long_min  = 8;  // LLAMA_SPEC_COPY_LONG:  match length that needs no agreement
    int32_t short_min = 8;  // LLAMA_SPEC_COPY_SHORT: shortest match considered at all (= long_min: no short rule)
    int32_t agree     = 2;  // LLAMA_SPEC_COPY_AGREE: block tokens that must repeat a short match
    int32_t scan_max  = 0;  // LLAMA_SPEC_COPY_SCAN:  history tokens searched, newest first (0 = all)
    int32_t cool      = 4;  // LLAMA_SPEC_COPY_COOL:  rounds without a tail after a poor tail (0 = no cool-down)

    // copy-first (see the header): 0 = off
    int32_t first       = 0;  // longest lookup span verified instead of the drafter's block
    int32_t first_min   = 16; // LLAMA_SPEC_COPY_FIRST_MIN:   match length (id_last included) that triggers a span
    bool    first_src_all = false; // LLAMA_SPEC_COPY_FIRST_SRC=all: matches may start in the reply (default: prompt only)
    int32_t first_start = 4;  // LLAMA_SPEC_COPY_FIRST_START: first span of a run (doubles per full accept)
    int32_t first_cool  = 4;  // LLAMA_SPEC_COPY_FIRST_COOL:  rounds without a span after a poor one (0 = none)
    int32_t first_hot_min = 0; // adaptive hot-copy match length once a full copy span hits (0 = off)
    static constexpr int32_t FIRST_MAX = 128;

    static constexpr int32_t TAIL_MAX = 16;
    static constexpr int32_t COOL_MAX = 64;

    static int32_t env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
        const char * s = std::getenv(name);
        return s && s[0] ? std::max(lo, std::min(hi, (int32_t) std::atoi(s))) : def;
    }

    static int32_t resolve_tail(int32_t requested, bool eligible, const char * env) {
        if (requested >= 0) {
            return requested;
        }
        if (!eligible || env == nullptr || env[0] == '\0') {
            return 0;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        // Keep the old boolean opt-in at tail 8.
        if (value == "1" || value == "on" || value == "true" || value == "yes") {
            return 8;
        }
        char * end = nullptr;
        const long tail = std::strtol(value.c_str(), &end, 10);
        return end != value.c_str() && *end == '\0' && tail > 0 ? (int32_t) std::min(tail, (long) TAIL_MAX) : 0;
    }

    static common_speculative_copy_params from_env(int32_t tail) {
        common_speculative_copy_params p;
        p.tail      = std::max(0, std::min(tail, TAIL_MAX));
        p.long_min  = env_int("LLAMA_SPEC_COPY_LONG",  p.long_min,  2, 64);
        p.short_min = env_int("LLAMA_SPEC_COPY_SHORT", p.short_min, 1, p.long_min);
        p.agree     = env_int("LLAMA_SPEC_COPY_AGREE", p.agree,     1, 16);
        p.scan_max  = env_int("LLAMA_SPEC_COPY_SCAN",  p.scan_max,  0, INT32_MAX);
        p.cool      = env_int("LLAMA_SPEC_COPY_COOL",  p.cool,      0, COOL_MAX);
        return p;
    }

    // copy-first knobs; `first` is the resolved span cap (0 = off)
    void set_first(int32_t n, int32_t min_override = 0, int32_t start_override = 0, int32_t hot_min = 0) {
        first       = std::max(0, std::min(n, FIRST_MAX));
        first_min   = min_override > 0
            ? std::max(2, std::min(64, min_override))
            : env_int("LLAMA_SPEC_COPY_FIRST_MIN", first_min, 2, 64);
        first_start = start_override > 0
            ? std::max(1, std::min(FIRST_MAX, start_override))
            : env_int("LLAMA_SPEC_COPY_FIRST_START", first_start, 1, FIRST_MAX);
        first_cool  = env_int("LLAMA_SPEC_COPY_FIRST_COOL",  first_cool,  0, COOL_MAX);
        const char * adapt_env = std::getenv("LLAMA_SPEC_COPY_FIRST_ADAPT");
        const bool adapt_off = adapt_env && (std::strcmp(adapt_env, "0") == 0 || std::strcmp(adapt_env, "off") == 0 || std::strcmp(adapt_env, "false") == 0);
        first_hot_min = (!adapt_off && hot_min > 0 && hot_min < first_min) ? std::max(2, hot_min) : 0;
        const char * src = std::getenv("LLAMA_SPEC_COPY_FIRST_SRC");
        first_src_all = src != nullptr && std::strcmp(src, "all") == 0;
    }

    // --spec-copy-first: requested >= 0 wins; -1 = auto: LLAMA_SPEC_COPY_FIRST=N if set (0 = kill switch), else
    // def when the configuration is eligible (a DFlash/DSpark drafter, one slot), else 0
    static int32_t resolve_first(int32_t requested, bool eligible, int32_t def) {
        if (requested >= 0) {
            return std::min(requested, FIRST_MAX);
        }
        const char * env = std::getenv("LLAMA_SPEC_COPY_FIRST");
        if (env != nullptr && env[0] != '\0') {
            if (std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "no") == 0) {
                return 0;
            }
            char * end = nullptr;
            const long v = std::strtol(env, &end, 10);
            if (end != env && *end == '\0') {
                return eligible ? (int32_t) std::max(0L, std::min(v, (long) FIRST_MAX)) : 0;
            }
        }
        return eligible ? def : 0;
    }
};

struct common_speculative_copy_match {
    int32_t next = -1; // index of the token that followed the earlier occurrence (-1 = no match)
    int32_t len  = 0;  // matched tokens, counted back from the end of the history, capped at long_min
};

// History = hist[0, n) followed by id_last. Finds an earlier occurrence of its suffix: the most recent one of
// at least long_min tokens, else the longest one of at least short_min tokens (the most recent on a tie).
inline common_speculative_copy_match common_speculative_copy_find(
        const common_speculative_copy_params & cp, const llama_token * hist, int32_t n, llama_token id_last,
        int32_t n_src = -1) {
    common_speculative_copy_match best;
    const int32_t stop = cp.scan_max > 0 ? std::max(0, n - cp.scan_max) : 0;
    // n_src >= 0: only occurrences ending before hist[n_src] (e.g. inside the request prompt)
    const int32_t p_hi = n_src >= 0 ? std::min(n, n_src) : n;
    for (int32_t p = p_hi - 1; p >= stop; --p) {
        if (hist[p] != id_last) {
            continue;
        }
        int32_t len = 1;
        while (len < cp.long_min && p - len >= 0 && hist[p - len] == hist[n - len]) {
            len++;
        }
        if (len > best.len) {
            best.next = p + 1;
            best.len  = len;
            if (len >= cp.long_min) {
                break;
            }
        }
    }
    if (best.len < cp.short_min) {
        return {};
    }
    return best;
}

// The tail to append after `draft` (the model drafter's block), at most n_tail tokens; empty when the gate fails.
// verify-row cap of a copy round: rows = drafted tokens (block + tail) + the sampled token. Returns the most
// tokens the round may draft; n_rows <= 0 means no cap.
inline int32_t common_speculative_copy_total_cap(int32_t n_draft_max, int32_t n_rows) {
    if (n_rows <= 0) {
        return n_draft_max;
    }
    return n_draft_max < n_rows - 1 ? n_draft_max : n_rows - 1;
}

// The continuation is read from the virtual stream hist ++ id_last ++ draft ++ tail, so a match that runs into
// the tokens being proposed keeps repeating.
inline std::vector<llama_token> common_speculative_copy_propose(
        const common_speculative_copy_params & cp, const llama_token * hist, int32_t n, llama_token id_last,
        const std::vector<llama_token> & draft, int32_t n_tail) {
    std::vector<llama_token> tail;
    if (n_tail <= 0 || n <= 0 || draft.empty()) {
        return tail;
    }
    const auto m = common_speculative_copy_find(cp, hist, n, id_last);
    if (m.next < 0) {
        return tail;
    }
    const int32_t n_block = (int32_t) draft.size();
    if (m.len < cp.long_min && n_block < cp.agree) {
        return tail;
    }
    const auto at = [&](int32_t i) -> llama_token {
        if (i < n) {
            return hist[i];
        }
        if (i == n) {
            return id_last;
        }
        const int32_t j = i - n - 1;
        return j < n_block ? draft[j] : tail[j - n_block];
    };
    // the block must repeat the copy; with full agreement required, a short match is backed by >= agree tokens
    for (int32_t i = 0; i < n_block; ++i) {
        if (at(m.next + i) != draft[i]) {
            return tail;
        }
    }
    tail.reserve(n_tail);
    for (int32_t i = 0; i < n_tail; ++i) {
        tail.push_back(at(m.next + n_block + i));
    }
    return tail;
}

// Appends the tail. Tail positions get an empty candidate row = id match (point mass) in the exact p/q verify;
// a drafter that recorded no rows keeps none (the whole draft is then verified by id match).
inline void common_speculative_copy_append(
        std::vector<llama_token> & result, std::vector<std::vector<llama_token_data>> * result_q,
        const std::vector<llama_token> & tail) {
    result.insert(result.end(), tail.begin(), tail.end());
    if (result_q && !result_q->empty()) {
        result_q->resize(result.size());
    }
}

// Copy-first span: up to n_span tokens that followed the most recent earlier occurrence of the last first_min tokens
// (history hist[0, n) followed by id_last), read from the virtual stream hist ++ id_last ++ span so that a match
// overlapping its own suffix keeps repeating. The occurrence must end before hist[n_src] (n_src < 0: anywhere).
// Empty when there is no such occurrence.
// Flat 2-token bigram hash index for copy-first (both prompt-only and src=all).
// Replaces O(n_hist) linear scans (e.g. 100K tokens/round on src=all) with O(1) incremental updates
// and sub-microsecond newest-first chain lookups. 100% bit-identical to common_speculative_copy_find.
struct common_speculative_copy_first_index {
    static constexpr uint32_t K_BUCKETS = 1u << 18; // 262,144 buckets (1 MiB flat array, zero per-token mallocs)
    static constexpr uint32_t K_MASK    = K_BUCKETS - 1u;

    std::vector<int32_t> head;       // newest position p >= 1 in each bigram bucket (-1 = none)
    std::vector<int32_t> prev;       // previous position < p in the same bucket (-1 = none)
    int32_t n = 0;                   // indexed prefix length (positions [1, n) are indexed)
    int32_t n_hist_last = 0;         // history length at the last lookup (a drop = context shift)
    int32_t idx_mid = 0;             // O(1) integrity sentinel index
    llama_token tok_first = 0;
    llama_token tok_mid   = 0;
    llama_token tok_last  = 0;

    static inline uint32_t bigram_bucket(llama_token a, llama_token b) {
        uint64_t x = (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return uint32_t(x) & K_MASK;
    }

    static bool enabled() {
        static const bool on = [] {
            const char * e = std::getenv("LLAMA_SPEC_COPY_FIRST_INDEX");
            return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
        }();
        return on;
    }

    void clear() {
        if (!head.empty()) {
            std::fill(head.begin(), head.end(), -1);
        }
        prev.clear();
        n = 0;
        n_hist_last = 0;
        idx_mid = 0;
        tok_first = 0;
        tok_mid   = 0;
        tok_last  = 0;
    }

    // extend to hist[0, p_hi); a shorter source or mutated prefix sentinel rebuilds cleanly
    void update(const llama_token * hist, int32_t p_hi) {
        if (p_hi < 0) {
            return;
        }
        if (p_hi < n || (n > 0 && (hist[0] != tok_first || hist[idx_mid] != tok_mid || hist[n - 1] != tok_last))) {
            clear();
        }
        if (p_hi < 2) {
            n = p_hi;
            if (n == 1) {
                tok_first = tok_mid = tok_last = hist[0];
                idx_mid = 0;
            }
            return;
        }
        if (head.empty()) {
            head.assign(K_BUCKETS, -1);
        }
        if ((int32_t) prev.size() < p_hi) {
            prev.resize(p_hi, -1);
        }
        const int32_t start = std::max<int32_t>(1, n);
        for (int32_t p = start; p < p_hi; ++p) {
            const uint32_t b = bigram_bucket(hist[p - 1], hist[p]);
            prev[p] = head[b];
            head[b] = p;
        }
        n = p_hi;
        tok_first = hist[0];
        idx_mid   = n / 2;
        tok_mid   = hist[idx_mid];
        tok_last  = hist[n - 1];
    }

    // most recent p in [max(stop, len_min - 1), p_hi) with hist[p] == id_last and
    // hist[p - i] == hist[n_hist - i] for 1 <= i < len_min; returns next = p + 1
    common_speculative_copy_match find(const llama_token * hist, int32_t n_hist, llama_token id_last, int32_t len_min,
            int32_t stop = 0, int32_t p_hi = -1) const {
        common_speculative_copy_match m;
        const int32_t hi = p_hi >= 0 ? std::min(p_hi, n) : n;
        if (len_min < 2 || n_hist < len_min - 1 || hi < len_min || head.empty()) {
            return m;
        }
        const llama_token prev_tok = hist[n_hist - 1];
        const int32_t p_lo = std::max<int32_t>(stop, len_min - 1);
        const uint32_t b = bigram_bucket(prev_tok, id_last);
        for (int32_t p = head[b]; p >= p_lo; p = prev[p]) {
            if (p >= hi) {
                continue;
            }
            if (hist[p] != id_last || hist[p - 1] != prev_tok) {
                continue;
            }
            int32_t len = 2;
            while (len < len_min && hist[p - len] == hist[n_hist - len]) {
                len++;
            }
            if (len >= len_min) {
                m.next = p + 1;
                m.len  = len;
                return m;
            }
        }
        return m;
    }
};

inline std::vector<llama_token> common_speculative_copy_first_propose(
        const common_speculative_copy_params & cp, const llama_token * hist, int32_t n, llama_token id_last, int32_t n_span,
        int32_t n_src = -1, common_speculative_copy_first_index * index = nullptr, int32_t min_match_override = 0) {
    std::vector<llama_token> span;
    if (n_span <= 0 || n <= 0 || cp.first <= 0) {
        return span;
    }
    const int32_t req_min = min_match_override > 0 ? min_match_override : cp.first_min;
    common_speculative_copy_match m;
    const int32_t p_hi = (cp.first_src_all || n_src < 0) ? n : std::min(n, n_src);
    if (index != nullptr && req_min >= 2 && common_speculative_copy_first_index::enabled()) {
        if (n < index->n_hist_last) {
            index->clear(); // the history shrank (context shift): the indexed prefix may have moved
        }
        index->update(hist, p_hi);
        index->n_hist_last = n;
        m = index->find(hist, n, id_last, req_min, cp.scan_max > 0 ? std::max(0, n - cp.scan_max) : 0, p_hi);
    } else {
        common_speculative_copy_params fp = cp;
        fp.long_min  = req_min;
        fp.short_min = req_min;
        m = common_speculative_copy_find(fp, hist, n, id_last, cp.first_src_all ? -1 : n_src);
    }
    if (m.next < 0 || m.len < req_min) {
        return span;
    }
    span.reserve(n_span);
    for (int32_t i = 0; i < n_span; ++i) {
        const int32_t k = m.next + i;
        span.push_back(k < n ? hist[k] : (k == n ? id_last : span[k - n - 1]));
    }
    return span;
}

// Per-sequence wide trigger and round bookkeeping. The streak rule is the adaptive depth controller on a
// two-step range: depth 1 = narrow, depth 2 = wide (two full-accept rounds in a row climb, see climb_threshold(1)).
struct common_speculative_copy_state {
    common_speculative_adaptive ctrl;
    int32_t n_block = 0; // model drafter tokens in the current draft
    int32_t n_tail  = 0; // lookup tokens appended to the current draft

    uint64_t n_rounds   = 0; // rounds that carried a tail
    uint64_t n_gen      = 0; // tail tokens proposed
    uint64_t n_acc      = 0; // tail tokens accepted
    uint64_t n_miss_blk = 0; // wide rounds that missed inside the block
    uint64_t n_poor     = 0; // tails accepted for less than half (each starts a cool-down)
    uint64_t n_cooled   = 0; // rounds on a full-accept streak that carried no tail because of a cool-down

    // tail credit: cool-down after a poor tail (cool_base is configuration, it survives reset())
    int32_t cool_base = 0; // 0 = no cool-down
    int32_t cool      = 0; // rounds left without a tail
    int32_t n_fail    = 0; // poor tails in a row

    // copy-first (first_* configuration survives reset())
    int32_t first_max   = 0; // span cap (0 = off)
    int32_t first_start = 4;
    int32_t first_cool_base = 0;
    int32_t first_span  = 0; // span of the next run round (0 = first_start)
    int32_t first_cool  = 0; // rounds left without a span
    int32_t first_fail  = 0; // poor spans in a row
    int32_t first_n     = 0; // span verified this round (0 = the drafter drafted)
    bool    first_json  = false; // true when this round's span came from copy-json
    bool    first_hot   = false; // adaptive hot-copy mode: lowers match threshold after a full copy accept
    common_speculative_copy_first_index first_index; // per request (the prompt source is fixed per request)

    uint64_t n_first_rounds = 0; // rounds that verified a span
    uint64_t n_first_gen    = 0; // span tokens proposed
    uint64_t n_first_acc    = 0; // span tokens accepted
    uint64_t n_first_full   = 0; // spans accepted whole
    uint64_t n_first_poor   = 0; // spans accepted for less than half

    // per request (common_speculative_begin): the statistics line printed at the end of a request covers that request
    void reset() {
        ctrl.reset(2, 1);
        n_block    = 0;
        n_tail     = 0;
        n_rounds   = 0;
        n_gen      = 0;
        n_acc      = 0;
        n_miss_blk = 0;
        n_poor     = 0;
        n_cooled   = 0;
        cool       = 0;
        n_fail     = 0;
        first_span = 0;
        first_cool = 0;
        first_fail = 0;
        first_n    = 0;
        first_json = false;
        first_hot  = false;
        first_index.clear();
        n_first_rounds = 0;
        n_first_gen    = 0;
        n_first_acc    = 0;
        n_first_full   = 0;
        n_first_poor   = 0;
    }

    // copy-first: the span to try this round (0 = none, the drafter drafts); counts down a cool-down
    int32_t first_want() {
        if (first_max <= 0) {
            return 0;
        }
        if (first_cool > 0) {
            first_cool--;
            return 0;
        }
        if (first_hot) {
            return first_max;
        }
        return std::min(first_max, first_span > 0 ? first_span : first_start);
    }

    void on_first_draft(int32_t n) {
        first_n    = n;
        first_json = false;
        if (n > 0) {
            n_first_rounds++;
            n_first_gen += n;
        }
    }

    // Record summary counters for a round whose copy span was owned by copy-json (no change to exact copy-first span/cool).
    void on_first_accept_external(int32_t n_accepted) {
        const int32_t n   = first_n;
        const int32_t acc = std::max(0, std::min(n_accepted, n));
        first_n    = 0;
        first_json = false;
        n_first_acc += acc;
        if (n <= 0) {
            return;
        }
        if (acc >= n) {
            n_first_full++;
            if (n >= 4) {
                first_hot = true;
            }
        } else if (acc * 2 < n) {
            n_first_poor++;
            first_hot = false;
        }
    }

    // feed one verified copy-first round (first_n > 0)
    void on_first_accept(int32_t n_accepted) {
        const int32_t n   = first_n;
        const int32_t acc = std::max(0, std::min(n_accepted, n));
        first_n = 0;
        n_first_acc += acc;
        const int32_t cur = first_span > 0 ? first_span : first_start;
        if (acc >= n) {
            n_first_full++;
            first_fail = 0;
            if (n >= 4) {
                first_hot = true;
            }
            first_span = std::min(first_max, std::max(cur, n) * 2);
            return;
        }
        first_span = first_start;
        if (acc * 2 < n) {
            n_first_poor++;
            first_hot = false;
            if (first_cool_base > 0) {
                first_fail = std::min(first_fail + 1, 8);
                first_cool = std::min(common_speculative_copy_params::COOL_MAX, first_cool_base << (first_fail - 1));
            }
        } else {
            first_fail = 0;
        }
    }

    bool wide() const {
        return ctrl.n_cur >= 2 && cool <= 0;
    }

    void on_draft(int32_t block, int32_t tail) {
        n_block = block;
        n_tail  = tail;
        if (tail > 0) {
            n_rounds++;
            n_gen += tail;
        } else if (cool > 0 && ctrl.n_cur >= 2) {
            n_cooled++;
        }
    }

    // feed one verified round; returns the accepted count that belongs to the model drafter's block
    int32_t on_accept(int32_t n_accepted) {
        if (n_block <= 0) {
            return n_accepted;
        }
        const int32_t acc_block = std::min(n_accepted, n_block);
        if (n_tail > 0) {
            const int32_t acc_tail = std::max(0, std::min(n_accepted - n_block, n_tail));
            n_acc += acc_tail;
            if (acc_tail * 2 >= n_tail) {
                n_fail = 0;
            } else {
                n_poor++;
                if (cool_base > 0) {
                    n_fail = std::min(n_fail + 1, 8);
                    cool   = std::min(common_speculative_copy_params::COOL_MAX, cool_base << (n_fail - 1));
                }
            }
        } else if (cool > 0) {
            cool--;
        }
        if (acc_block < n_block) {
            // a miss inside the block ends the full-accept streak at once, with or without a tail this round
            // (without this a wide round whose lookup found nothing would only add drop pressure on a block miss)
            if (n_tail > 0) {
                n_miss_blk++;
            }
            ctrl.reset(2, 1);
        } else {
            ctrl.update(n_block + n_tail, std::min(n_accepted, n_block + n_tail), 2, 1);
        }
        return acc_block;
    }
};
