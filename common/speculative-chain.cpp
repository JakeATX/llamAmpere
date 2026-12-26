#include "speculative-chain.h"

#include "ggml-defaults.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

// Relative verify-batch latency prior by row count T in [1..16].
// Replaced smoothly as each T is measured in the active context band.
constexpr double kVerifyShape[common_spec_chain_config::MAX_COST_ROWS + 1] = {
    0.0,
    1.00, 1.14, 1.30, 1.48, 1.68, 1.90, 2.14, 2.40,
    2.66, 2.92, 3.18, 3.44, 3.70, 3.96, 4.22, 4.48,
};

constexpr int32_t kCtxBandEdges[common_spec_chain_config::N_CTX_BANDS - 1] = {
    8192, 65536,
};

// Prior per-token continuation rates for match buckets: [4..5], [6..11], [12..23], [>=24].
constexpr double kLookupPriorRate[common_spec_chain_config::N_MATCH_BUCKETS] = {
    0.62, 0.82, 0.91, 0.96,
};

constexpr double kPriorWeight        = 4.0;
constexpr double kMtpPosPriorBase    = 0.72;
constexpr double kMtpPosPriorStep    = 0.92;
constexpr double kVerifyEmaAlpha     = 0.10;
constexpr double kDraftEmaAlpha      = 0.12;
constexpr double kMtpTpsEmaAlpha     = 0.06;
constexpr double kPosDecay           = 0.96;
constexpr double kLookupDecay        = 0.97;
constexpr double kOutlierMult        = 2.0;
constexpr double kOutlierWeight      = 0.25;
constexpr double kStaleRounds        = 256.0;
constexpr double kProbeMinReach      = 0.45;
constexpr double kMinProbeCount      = 3.0;

bool parse_env_off(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    return std::strcmp(val, "0") == 0 ||
           std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0 ||
           std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
           std::strcmp(val, "no") == 0 || std::strcmp(val, "NO") == 0;
}

bool parse_env_on(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    if (parse_env_off(val)) {
        return false;
    }
    return std::strcmp(val, "1") == 0 ||
           std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0 ||
           std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0 ||
           std::strcmp(val, "yes") == 0 || std::strcmp(val, "YES") == 0 ||
           std::atoi(val) != 0;
}

int32_t parse_env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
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

double parse_env_double(const char * name, double def, double lo, double hi) {
    const char * s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return def;
    }
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v)) {
        return def;
    }
    return std::max(lo, std::min(hi, v));
}

} // namespace

bool common_spec_chain_config::is_explicitly_disabled() {
    return parse_env_off(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN"));
}

bool common_spec_chain_config::is_explicitly_enabled() {
    return parse_env_on(std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN"));
}

bool common_spec_chain_config::default_enabled_for_arch(const std::string & arch) {
    if (is_explicitly_disabled()) {
        return false;
    }
    if (is_explicitly_enabled()) {
        return true;
    }
    if (ggml_defaults_legacy()) {
        return false;
    }
    return arch == "nemochonk";
}

common_spec_chain_config common_spec_chain_config::from_env(bool default_on) {
    common_spec_chain_config cfg;
    const char * raw = std::getenv("LLAMA_SPEC_MTP_LOOKUP_CHAIN");
    if (raw != nullptr && raw[0] != '\0') {
        cfg.enabled = parse_env_on(raw);
    } else {
        cfg.enabled = default_on && !ggml_defaults_legacy();
    }
    cfg.cost_ctrl          = !parse_env_off(std::getenv("LLAMA_SPEC_MTP_COST_CTRL"));
    cfg.max_total_drafts   = parse_env_int("LLAMA_SPEC_MTP_LOOKUP_CHAIN_MAX", DEFAULT_MAX_DRAFTS, 1, MAX_DRAFTS_LIMIT);
    cfg.pre_min_match      = parse_env_int("LLAMA_SPEC_MTP_LOOKUP_PRE_MIN",   4, 4, 32);
    cfg.pre_full_match     = parse_env_int("LLAMA_SPEC_MTP_LOOKUP_FULL_MIN",  std::max<int32_t>(6, cfg.pre_min_match), cfg.pre_min_match, 32);
    cfg.short_match_cap    = parse_env_int("LLAMA_SPEC_MTP_LOOKUP_SHORT_CAP", 4, 1, cfg.max_total_drafts);
    cfg.tail_min_match     = parse_env_int("LLAMA_SPEC_MTP_LOOKUP_TAIL_MIN",  4, 4, 32);
    cfg.scan_max           = parse_env_int("LLAMA_SPEC_MTP_LOOKUP_SCAN",      0, 0, INT32_MAX);
    cfg.lookup_gain_margin = parse_env_double("LLAMA_SPEC_MTP_LOOKUP_MARGIN", 0.05, 0.0, 1.0);
    return cfg;
}

common_spec_chain_match common_spec_chain_find_virtual(
        const common_spec_hybrid_ngram_index & index,
        const llama_token * hist, int32_t n_hist, llama_token id_last,
        const llama_token * mtp_block, int32_t n_mtp,
        int32_t min_len, int32_t scan_max) {
    common_spec_chain_match best;
    if (hist == nullptr || n_hist < 3 || index.n < 4 || index.head.empty() || n_mtp < 0) {
        return best;
    }
    if (n_mtp > 0 && mtp_block == nullptr) {
        return best;
    }

    const int32_t vlen = n_hist + 1 + n_mtp;
    if (vlen < 4) {
        return best;
    }

    auto vtok = [&](int32_t idx) -> llama_token {
        if (idx < n_hist) {
            return hist[idx];
        }
        if (idx == n_hist) {
            return id_last;
        }
        return mtp_block[idx - n_hist - 1];
    };

    const int32_t req = std::max<int32_t>(4, min_len);
    const llama_token t0 = vtok(vlen - 4);
    const llama_token t1 = vtok(vlen - 3);
    const llama_token t2 = vtok(vlen - 2);
    const llama_token t3 = vtok(vlen - 1);

    const int32_t p_lo = std::max<int32_t>(3, scan_max > 0 ? n_hist - scan_max : 3);
    const int32_t p_hi = std::min(index.n, n_hist);
    const uint32_t bucket = common_spec_hybrid_ngram_index::ngram4_bucket(t0, t1, t2, t3);

    int32_t hops    = 0;
    int32_t matches = 0;
    for (int32_t p = index.head[bucket];
            p >= p_lo && hops < common_spec_hybrid_ngram_index::MAX_HOPS && matches < common_spec_hybrid_ngram_index::MAX_MATCHES;
            p = index.prev[(size_t) p]) {
        if (p >= p_hi) {
            continue;
        }
        ++hops;
        if (hist[p] != t3 || hist[p - 1] != t2 || hist[p - 2] != t1 || hist[p - 3] != t0) {
            continue;
        }
        ++matches;

        int32_t len = 4;
        while (len < common_spec_chain_config::MAX_SUFFIX_LEN &&
                p - len >= 0 && vlen - 1 - len >= 0 &&
                hist[p - len] == vtok(vlen - 1 - len)) {
            ++len;
        }
        if (len > best.match_len) {
            best.next_idx  = p + 1;
            best.match_len = len;
            best.period    = (vlen - 1) - p;
            if (best.match_len >= common_spec_chain_config::MAX_SUFFIX_LEN) {
                break;
            }
        }
    }

    if (best.match_len < req || best.period <= 0) {
        return {};
    }
    return best;
}

std::vector<llama_token> common_spec_chain_extract_span(
        const common_spec_chain_match & m,
        const llama_token * hist, int32_t n_hist, llama_token id_last,
        const llama_token * mtp_block, int32_t n_mtp,
        int32_t count) {
    std::vector<llama_token> out;
    if (count <= 0 || m.next_idx < 0 || m.period <= 0 || hist == nullptr || n_hist <= 0 || n_mtp < 0) {
        return out;
    }
    if (n_mtp > 0 && mtp_block == nullptr) {
        return out;
    }

    const int32_t vlen = n_hist + 1 + n_mtp;
    auto vtok = [&](int32_t idx) -> llama_token {
        if (idx < n_hist) {
            return hist[idx];
        }
        if (idx == n_hist) {
            return id_last;
        }
        return mtp_block[idx - n_hist - 1];
    };

    out.reserve((size_t) count);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t src = m.next_idx + (i % m.period);
        if (src < 0 || src >= vlen) {
            break;
        }
        out.push_back(vtok(src));
    }
    return out;
}

void common_spec_chain_append_tail(
        std::vector<llama_token> & result,
        std::vector<std::vector<llama_token_data>> * result_q,
        const std::vector<llama_token> & tail) {
    if (tail.empty()) {
        return;
    }
    result.insert(result.end(), tail.begin(), tail.end());
    if (result_q != nullptr && !result_q->empty()) {
        // Empty candidate vectors signal exact id-match (point-mass target verification)
        // in common_sampler_sample_and_accept_n_pq, common_sampler_dev_accept_batch_pq,
        // common_sampler_sample_and_accept_n_rejection, and GPU draft-ahead exact p/q.
        result_q->resize(result.size());
    }
}

int32_t common_spec_chain_controller::match_bucket(int32_t match_len) {
    if (match_len < 6) {
        return 0;
    }
    if (match_len < 12) {
        return 1;
    }
    if (match_len < 24) {
        return 2;
    }
    return 3;
}

int32_t common_spec_chain_controller::ctx_band(int32_t ctx_len) {
    int32_t b = 0;
    while (b < N_BANDS - 1 && ctx_len >= kCtxBandEdges[b]) {
        ++b;
    }
    return b;
}

void common_spec_chain_controller::reset_all() {
    *this = common_spec_chain_controller();
}

void common_spec_chain_controller::begin_request() {
    // Preserve learned verify_ms and draft_ms hardware latency profiles across requests on the slot,
    // while scaling acceptance counts down to 25% so a new request's content takes over quickly.
    constexpr double kCarry = 0.25;
    for (int32_t i = 0; i < MAX_DRAFTS; ++i) {
        pos_acc[i]   *= kCarry;
        pos_reach[i] *= kCarry;
    }
    for (int32_t b = 0; b < N_BUCKETS; ++b) {
        lk_ok[b]     *= kCarry;
        lk_fail[b]   *= kCarry;
        lk_rounds[b] *= kCarry;
    }
    active_kind         = COMMON_SPEC_CHAIN_ROUND_NONE;
    active_mtp_k        = 0;
    active_tail_k       = 0;
    active_pre_k        = 0;
    active_match_len    = 0;
    active_ctx_len      = 0;
    pending_timing_kind = COMMON_SPEC_CHAIN_ROUND_NONE;
    pending_timing_mtp_k    = 0;
    pending_timing_accepted = 0;
    pending_timing_ctx_len  = 0;

    n_pre_rounds   = 0;
    n_pre_gen      = 0;
    n_pre_acc      = 0;
    n_mtp_rounds   = 0;
    n_tail_rounds  = 0;
    n_tail_gen     = 0;
    n_tail_acc     = 0;
    n_tail_reached = 0;
    n_cost_shrinks = 0;
    max_total_draft = 0;
}

void common_spec_chain_controller::set_context(int32_t ctx_len) {
    const int32_t b = ctx_band(ctx_len);
    if (b == active_band) {
        return;
    }
    auto band_measured = [&](int32_t k) {
        for (int32_t t = 1; t <= MAX_ROWS; ++t) {
            if (verify_n[k][t] > 0.0) {
                return true;
            }
        }
        return false;
    };
    if (!band_measured(b)) {
        for (int32_t d = 1; d < N_BANDS; ++d) {
            const int32_t src = (b - d >= 0 && band_measured(b - d))      ? (b - d)
                              : (b + d < N_BANDS && band_measured(b + d)) ? (b + d)
                                                                          : -1;
            if (src < 0) {
                continue;
            }
            for (int32_t t = 1; t <= MAX_ROWS; ++t) {
                if (verify_n[src][t] > 0.0) {
                    verify_ms[b][t]   = verify_ms[src][t];
                    verify_n[b][t]    = 1.0;
                    verify_last[b][t] = total_rounds;
                }
            }
            break;
        }
    }
    active_band = b;
}

bool common_spec_chain_controller::verify_stale(int32_t rows) const {
    const int32_t r = std::max<int32_t>(1, std::min<int32_t>(MAX_ROWS, rows));
    return verify_n[active_band][r] > 0.0 && (total_rounds - verify_last[active_band][r]) > kStaleRounds;
}

bool common_spec_chain_controller::verify_uncertain(int32_t rows) const {
    const int32_t r = std::max<int32_t>(1, std::min<int32_t>(MAX_ROWS, rows));
    return verify_n[active_band][r] < kMinProbeCount || verify_stale(r);
}

double common_spec_chain_controller::est_verify_ms(int32_t rows) const {
    const int32_t r = std::max<int32_t>(1, std::min<int32_t>(MAX_ROWS, rows));
    const double * c  = verify_ms[active_band];
    const double * cn = verify_n[active_band];

    double base = 0.0;
    if (cn[r] > 0.0) {
        base = c[r];
    } else {
        double num = 0.0;
        double den = 0.0;
        for (int32_t u = 1; u <= MAX_ROWS; ++u) {
            if (cn[u] > 0.0) {
                const double w = std::min(cn[u], 20.0);
                num += w * c[u] * (kVerifyShape[r] / kVerifyShape[u]);
                den += w;
            }
        }
        base = den > 0.0 ? (num / den) : kVerifyShape[r];
    }

    // Monotonicity guard: never estimate a narrower verify pass slower than a fresh measured wider pass.
    for (int32_t u = r + 1; u <= MAX_ROWS; ++u) {
        if (cn[u] > 0.0 && !verify_stale(u)) {
            base = std::min(base, c[u]);
        }
    }
    return std::max(base, 1e-4);
}

double common_spec_chain_controller::est_draft_step_ms() const {
    int32_t lo = 0;
    int32_t hi = 0;
    for (int32_t k = 1; k <= MAX_DRAFTS; ++k) {
        if (draft_n[k] >= 2.0) {
            if (lo == 0) {
                lo = k;
            }
            hi = k;
        }
    }
    if (lo > 0 && hi > lo) {
        const double slope = (draft_ms[hi] - draft_ms[lo]) / (double) (hi - lo);
        if (slope > 0.0) {
            return slope;
        }
    }
    if (draft_step_n > 0.0) {
        return draft_step_ema;
    }
    return 0.15 * est_verify_ms(1);
}

double common_spec_chain_controller::est_mtp_draft_ms(int32_t k) const {
    if (k <= 0) {
        return 0.0;
    }
    const int32_t kk = std::max<int32_t>(1, std::min<int32_t>(MAX_DRAFTS, k));
    if (draft_n[kk] > 0.0) {
        return draft_ms[kk];
    }
    const double step = est_draft_step_ms();
    int32_t near = 0;
    for (int32_t d = 1; d < MAX_DRAFTS; ++d) {
        if (kk - d >= 1 && draft_n[kk - d] > 0.0) {
            near = kk - d;
            break;
        }
        if (kk + d <= MAX_DRAFTS && draft_n[kk + d] > 0.0) {
            near = kk + d;
            break;
        }
    }
    if (near > 0) {
        return std::max(0.0, draft_ms[near] + (double) (kk - near) * step);
    }
    return (double) kk * step;
}

double common_spec_chain_controller::est_mtp_pos_accept(int32_t pos) const {
    const int32_t p = std::max<int32_t>(0, std::min<int32_t>(MAX_DRAFTS - 1, pos));
    double prior = kMtpPosPriorBase;
    for (int32_t j = 1; j <= p; ++j) {
        const double prev = (pos_acc[j - 1] + kPriorWeight * prior) / (pos_reach[j - 1] + kPriorWeight);
        prior = std::min(kMtpPosPriorBase, kMtpPosPriorStep * prev);
    }
    return (pos_acc[p] + kPriorWeight * prior) / (pos_reach[p] + kPriorWeight);
}

double common_spec_chain_controller::est_mtp_expected_tokens(int32_t k) const {
    const int32_t lim = std::max<int32_t>(0, std::min<int32_t>(MAX_DRAFTS, k));
    double exp_tok = 1.0;
    double prod    = 1.0;
    for (int32_t i = 0; i < lim; ++i) {
        prod    *= est_mtp_pos_accept(i);
        exp_tok += prod;
    }
    return exp_tok;
}

double common_spec_chain_controller::est_mtp_reach_prob(int32_t k) const {
    const int32_t lim = std::max<int32_t>(0, std::min<int32_t>(MAX_DRAFTS, k));
    double prod = 1.0;
    for (int32_t i = 0; i < lim; ++i) {
        prod *= est_mtp_pos_accept(i);
    }
    return prod;
}

double common_spec_chain_controller::est_mtp_tps() const {
    if (mtp_rounds_ema > 0.0 && mtp_ms_ema > 0.0) {
        return mtp_tok_ema / mtp_ms_ema;
    }
    return est_mtp_expected_tokens(3) / (est_mtp_draft_ms(3) + est_verify_ms(4));
}

double common_spec_chain_controller::est_lookup_rate(int32_t match_len) const {
    const int32_t b = match_bucket(match_len);
    return (lk_ok[b] + kPriorWeight * kLookupPriorRate[b]) / (lk_ok[b] + lk_fail[b] + kPriorWeight);
}

int32_t common_spec_chain_controller::plan_mtp_cap(
        const common_spec_chain_config & cfg, int32_t hard_max, int32_t n_min, int32_t ctx_len) {
    if (hard_max <= 0) {
        return 0;
    }
    set_context(ctx_len);
    const int32_t cap = std::min<int32_t>(hard_max, std::min<int32_t>(cfg.max_total_drafts, MAX_DRAFTS));
    const int32_t lo  = std::max<int32_t>(1, std::min<int32_t>(n_min, cap));
    if (!cfg.cost_ctrl) {
        return cap;
    }

    int32_t best_k   = lo;
    double  best_tps = -1.0;
    double  exp_tok  = 1.0;
    double  reach    = 1.0;
    double  reach_at[MAX_DRAFTS + 1] = {};
    reach_at[0] = 1.0;

    for (int32_t k = 1; k <= cap; ++k) {
        reach      *= est_mtp_pos_accept(k - 1);
        reach_at[k] = reach;
        exp_tok    += reach;
        if (k < lo) {
            continue;
        }
        const double t_ms = est_mtp_draft_ms(k) + est_verify_ms(k + 1);
        const double tps  = exp_tok / std::max(t_ms, 1e-4);
        if (tps > best_tps) {
            best_tps = tps;
            best_k   = k;
        }
    }

    // Exploration: probe one step deeper when that verify width is unmeasured/stale and reach probability is strong.
    if (best_k < cap && reach_at[best_k] >= kProbeMinReach && verify_uncertain(best_k + 2)) {
        best_k += 1;
    }

    if (best_k < cap) {
        n_cost_shrinks++;
    }
    return std::max<int32_t>(lo, std::min<int32_t>(best_k, cap));
}

int32_t common_spec_chain_controller::choose_pre_lookup_len(
        const common_spec_chain_config & cfg, int32_t max_k, int32_t match_len, int32_t ctx_len) {
    if (max_k <= 0 || match_len < cfg.pre_min_match) {
        return 0;
    }
    int32_t cap = std::min<int32_t>(max_k, std::min<int32_t>(cfg.max_total_drafts, MAX_DRAFTS));
    if (match_len < cfg.pre_full_match) {
        cap = std::min<int32_t>(cap, cfg.short_match_cap);
    }
    if (cap <= 0) {
        return 0;
    }

    if (ctx_len >= 0) {
        set_context(ctx_len);
    }

    const double base_tps = est_mtp_tps();
    const double q        = est_lookup_rate(match_len);

    double exp_tok = 1.0;
    double q_pow   = 1.0;
    double best_r  = 0.0;
    int32_t best_k = 0;

    for (int32_t k = 1; k <= cap; ++k) {
        q_pow   *= q;
        exp_tok += q_pow;
        const double r = exp_tok / est_verify_ms(k + 1);
        if (r > best_r) {
            best_r = r;
            best_k = k;
        }
    }

    if (best_k > 0 && best_r > base_tps * (1.0 + cfg.lookup_gain_margin)) {
        return best_k;
    }

    // Probe strong matches (>= pre_full_match) while bucket or verify width lacks measurement samples.
    if (match_len >= cfg.pre_full_match && q >= 0.80) {
        const int32_t probe_k = best_k > 0 ? best_k : std::min<int32_t>(cap, 4);
        const int32_t b       = match_bucket(match_len);
        if (lk_rounds[b] < kMinProbeCount || verify_uncertain(probe_k + 1)) {
            return probe_k;
        }
    }

    return 0;
}

int32_t common_spec_chain_controller::choose_tail_lookup_len(
        const common_spec_chain_config & cfg, int32_t rem_k, int32_t mtp_k, int32_t match_len, int32_t ctx_len) {
    if (rem_k <= 0 || mtp_k <= 0 || match_len < cfg.tail_min_match) {
        return 0;
    }
    if (ctx_len >= 0) {
        set_context(ctx_len);
    }

    const int32_t total_lim = std::min<int32_t>(cfg.max_total_drafts, MAX_DRAFTS);
    int32_t cap = std::min<int32_t>(rem_k, total_lim - mtp_k);
    if (match_len < cfg.pre_full_match) {
        cap = std::min<int32_t>(cap, cfg.short_match_cap);
    }
    if (cap <= 0) {
        return 0;
    }

    const double draft_cost = est_mtp_draft_ms(mtp_k);
    const double base_exp   = est_mtp_expected_tokens(mtp_k);
    const double base_cost  = draft_cost + est_verify_ms(mtp_k + 1);
    const double base_tps   = base_exp / std::max(base_cost, 1e-4);

    // Probability that verification reaches the lookup tail (all mtp_k tokens accepted).
    const double p_reach = est_mtp_reach_prob(mtp_k);
    const double q       = est_lookup_rate(match_len);

    double extra_exp = 0.0;
    double q_pow     = 1.0;
    double best_tps  = base_tps;
    int32_t best_k   = 0;

    for (int32_t k = 1; k <= cap; ++k) {
        q_pow     *= q;
        extra_exp += p_reach * q_pow;
        const double ext_cost = draft_cost + est_verify_ms(mtp_k + k + 1);
        const double ext_tps  = (base_exp + extra_exp) / std::max(ext_cost, 1e-4);
        if (ext_tps > best_tps) {
            best_tps = ext_tps;
            best_k   = k;
        }
    }

    if (best_k > 0) {
        return best_k;
    }

    // Probe strong matches (>= pre_full_match) when MTP reach probability is healthy and tail bucket/width is unmeasured.
    if (match_len >= cfg.pre_full_match && q >= 0.80 && p_reach >= 0.25) {
        const int32_t probe_k = std::min<int32_t>(cap, 4);
        const int32_t b       = match_bucket(match_len);
        if (lk_rounds[b] < kMinProbeCount || verify_uncertain(mtp_k + probe_k + 1)) {
            return probe_k;
        }
    }

    return 0;
}

std::vector<llama_token> common_spec_chain_controller::try_pre_lookup(
        const common_spec_chain_config & cfg,
        common_spec_hybrid_ngram_index & index,
        const llama_token * hist, int32_t n_hist, llama_token id_last,
        int32_t hard_max) {
    active_kind      = COMMON_SPEC_CHAIN_ROUND_NONE;
    active_mtp_k     = 0;
    active_tail_k    = 0;
    active_pre_k     = 0;
    active_match_len = 0;
    active_ctx_len   = n_hist;

    if (!cfg.enabled || hist == nullptr || n_hist < 4 || hard_max <= 0) {
        return {};
    }

    set_context(n_hist);
    index.update(hist, n_hist);

    const common_spec_chain_match m = common_spec_chain_find_virtual(
            index, hist, n_hist, id_last, nullptr, 0, cfg.pre_min_match, cfg.scan_max);
    if (m.next_idx < 0 || m.match_len < cfg.pre_min_match) {
        return {};
    }

    const int32_t take = choose_pre_lookup_len(cfg, hard_max, m.match_len, n_hist);
    if (take <= 0) {
        return {};
    }

    std::vector<llama_token> span = common_spec_chain_extract_span(m, hist, n_hist, id_last, nullptr, 0, take);
    if (span.empty()) {
        return {};
    }

    active_kind      = COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP;
    active_pre_k     = (int32_t) span.size();
    active_match_len = m.match_len;
    n_pre_rounds++;
    n_pre_gen += (uint64_t) span.size();
    max_total_draft = std::max<int32_t>(max_total_draft, active_pre_k);
    return span;
}

void common_spec_chain_controller::note_mtp_draft(int32_t n_mtp, int32_t ctx_len) {
    active_kind      = n_mtp > 0 ? COMMON_SPEC_CHAIN_ROUND_MTP_ONLY : COMMON_SPEC_CHAIN_ROUND_NONE;
    active_mtp_k     = std::max<int32_t>(0, n_mtp);
    active_tail_k    = 0;
    active_pre_k     = 0;
    active_match_len = 0;
    active_ctx_len   = ctx_len;
    if (n_mtp > 0) {
        set_context(ctx_len);
        n_mtp_rounds++;
        max_total_draft = std::max<int32_t>(max_total_draft, n_mtp);
    }
}

std::vector<llama_token> common_spec_chain_controller::try_tail_chain(
        const common_spec_chain_config & cfg,
        const common_spec_hybrid_ngram_index & index,
        const llama_token * hist, int32_t n_hist, llama_token id_last,
        const llama_token * mtp_block, int32_t n_mtp,
        int32_t hard_max) {
    if (!cfg.enabled || hist == nullptr || n_hist < 3 || mtp_block == nullptr || n_mtp <= 0) {
        return {};
    }
    const int32_t cap = std::min<int32_t>(hard_max, std::min<int32_t>(cfg.max_total_drafts, MAX_DRAFTS));
    const int32_t rem = cap - n_mtp;
    if (rem <= 0) {
        return {};
    }

    set_context(n_hist);
    const common_spec_chain_match m = common_spec_chain_find_virtual(
            index, hist, n_hist, id_last, mtp_block, n_mtp, cfg.tail_min_match, cfg.scan_max);
    if (m.next_idx < 0 || m.match_len < cfg.tail_min_match) {
        return {};
    }

    const int32_t take = choose_tail_lookup_len(cfg, rem, n_mtp, m.match_len, n_hist);
    if (take <= 0) {
        return {};
    }

    std::vector<llama_token> tail = common_spec_chain_extract_span(m, hist, n_hist, id_last, mtp_block, n_mtp, take);
    if (tail.empty()) {
        return {};
    }

    active_kind      = COMMON_SPEC_CHAIN_ROUND_MTP_TAIL;
    active_mtp_k     = n_mtp;
    active_tail_k    = (int32_t) tail.size();
    active_match_len = m.match_len;
    active_ctx_len   = n_hist;

    n_tail_rounds++;
    n_tail_gen += (uint64_t) tail.size();
    max_total_draft = std::max<int32_t>(max_total_draft, n_mtp + active_tail_k);
    return tail;
}

common_spec_chain_round_kind common_spec_chain_controller::on_accept(
        int32_t n_accepted, int32_t n_drafted,
        int32_t * out_mtp_block, int32_t * out_mtp_accepted) {
    const common_spec_chain_round_kind kind = active_kind;
    const int32_t mtp_k     = active_mtp_k;
    const int32_t tail_k    = active_tail_k;
    const int32_t pre_k     = active_pre_k;
    const int32_t match_len = active_match_len;
    const int32_t ctx_len   = active_ctx_len;

    active_kind      = COMMON_SPEC_CHAIN_ROUND_NONE;
    active_mtp_k     = 0;
    active_tail_k    = 0;
    active_pre_k     = 0;
    active_match_len = 0;

    if (kind == COMMON_SPEC_CHAIN_ROUND_NONE) {
        pending_timing_kind = COMMON_SPEC_CHAIN_ROUND_NONE;
        return COMMON_SPEC_CHAIN_ROUND_NONE;
    }

    set_context(ctx_len);

    if (kind == COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP) {
        const int32_t offered = (n_drafted > 0 && n_drafted < pre_k) ? n_drafted : pre_k;
        const int32_t acc     = std::max<int32_t>(0, std::min<int32_t>(n_accepted, offered));
        n_pre_acc += (uint64_t) acc;

        const int32_t b = match_bucket(match_len);
        lk_ok[b]     = kLookupDecay * lk_ok[b]     + (double) acc;
        lk_fail[b]   = kLookupDecay * lk_fail[b]   + (acc < offered ? 1.0 : 0.0);
        lk_rounds[b] = kLookupDecay * lk_rounds[b] + 1.0;

        pending_timing_kind     = COMMON_SPEC_CHAIN_ROUND_PRE_LOOKUP;
        pending_timing_mtp_k    = 0;
        pending_timing_accepted = acc;
        pending_timing_ctx_len  = ctx_len;
        return kind;
    }

    // MTP_ONLY or MTP_TAIL
    const int32_t eff_mtp  = (n_drafted > 0 && n_drafted < mtp_k) ? n_drafted : mtp_k;
    const int32_t acc_mtp  = std::max<int32_t>(0, std::min<int32_t>(n_accepted, eff_mtp));

    // Update conditional per-position MTP acceptance: position i is reached iff positions 0..i-1 held.
    for (int32_t i = 0; i < eff_mtp && i <= acc_mtp && i < MAX_DRAFTS; ++i) {
        pos_acc[i]   = kPosDecay * pos_acc[i]   + (i < acc_mtp ? 1.0 : 0.0);
        pos_reach[i] = kPosDecay * pos_reach[i] + 1.0;
    }

    if (out_mtp_block != nullptr) {
        *out_mtp_block = eff_mtp;
    }
    if (out_mtp_accepted != nullptr) {
        *out_mtp_accepted = acc_mtp;
    }

    if (kind == COMMON_SPEC_CHAIN_ROUND_MTP_TAIL && tail_k > 0) {
        const int32_t eff_tail = (n_drafted > 0) ? std::max<int32_t>(0, std::min<int32_t>(tail_k, n_drafted - eff_mtp)) : tail_k;
        if (eff_tail > 0 && acc_mtp == eff_mtp) {
            // Verification actually reached the lookup tail -> score the lookup bucket fairly.
            const int32_t acc_tail = std::max<int32_t>(0, std::min<int32_t>(n_accepted - eff_mtp, eff_tail));
            n_tail_reached++;
            n_tail_acc += (uint64_t) acc_tail;
            const int32_t b = match_bucket(match_len);
            lk_ok[b]     = kLookupDecay * lk_ok[b]     + (double) acc_tail;
            lk_fail[b]   = kLookupDecay * lk_fail[b]   + (acc_tail < eff_tail ? 1.0 : 0.0);
            lk_rounds[b] = kLookupDecay * lk_rounds[b] + 1.0;
        }
    }

    pending_timing_kind     = kind;
    pending_timing_mtp_k    = eff_mtp;
    pending_timing_accepted = acc_mtp;
    pending_timing_ctx_len  = ctx_len;
    return kind;
}

void common_spec_chain_controller::observe_timing(int32_t verify_rows, double verify_ms_val, double draft_ms_val) {
    const common_spec_chain_round_kind kind = pending_timing_kind;
    const int32_t mtp_k   = pending_timing_mtp_k;
    const int32_t acc_mtp = pending_timing_accepted;
    const int32_t ctx_len = pending_timing_ctx_len;
    pending_timing_kind   = COMMON_SPEC_CHAIN_ROUND_NONE;

    if (verify_rows < 1 || verify_rows > MAX_ROWS) {
        return;
    }
    if (kind != COMMON_SPEC_CHAIN_ROUND_NONE) {
        set_context(ctx_len);
    }
    total_rounds += 1.0;

    if (verify_ms_val > 0.0 && std::isfinite(verify_ms_val)) {
        double & c  = verify_ms[active_band][verify_rows];
        double & cn = verify_n[active_band][verify_rows];

        // Compute outlier cap from current row or nearest measured neighbor
        double cap = std::numeric_limits<double>::infinity();
        if (cn > 0.0) {
            cap = kOutlierMult * c;
        } else {
            for (int32_t u = verify_rows + 1; u <= MAX_ROWS; ++u) {
                if (verify_n[active_band][u] > 0.0) {
                    cap = kOutlierMult * verify_ms[active_band][u];
                    break;
                }
            }
            if (!std::isfinite(cap)) {
                for (int32_t u = verify_rows - 1; u >= 1; --u) {
                    if (verify_n[active_band][u] > 0.0) {
                        cap = kOutlierMult * verify_ms[active_band][u] * (kVerifyShape[verify_rows] / kVerifyShape[u]);
                        break;
                    }
                }
            }
        }

        const double w  = verify_ms_val > cap ? kOutlierWeight : 1.0;
        const double ms = std::min(verify_ms_val, cap);
        if (verify_stale(verify_rows)) {
            c  = ms;
            cn = kMinProbeCount;
        } else {
            const double a = w * std::max(kVerifyEmaAlpha, 1.0 / (cn + w));
            c              = cn > 0.0 ? (1.0 - a) * c + a * ms : ms;
            cn            += w;
        }
        verify_last[active_band][verify_rows] = total_rounds;
    }

    if ((kind == COMMON_SPEC_CHAIN_ROUND_MTP_ONLY || kind == COMMON_SPEC_CHAIN_ROUND_MTP_TAIL) &&
            mtp_k >= 1 && mtp_k <= MAX_DRAFTS && draft_ms_val > 0.0 && std::isfinite(draft_ms_val)) {
        double & dc  = draft_ms[mtp_k];
        double & dcn = draft_n[mtp_k];
        const double dcap = dcn > 0.0 ? kOutlierMult * dc : std::numeric_limits<double>::infinity();
        const double dw   = draft_ms_val > dcap ? kOutlierWeight : 1.0;
        const double dms  = std::min(draft_ms_val, dcap);
        const double da   = dw * std::max(kDraftEmaAlpha, 1.0 / (dcn + dw));
        dc                = dcn > 0.0 ? (1.0 - da) * dc + da * dms : dms;
        dcn              += dw;

        const double per  = dms / (double) mtp_k;
        const double scap = draft_step_n > 0.0 ? kOutlierMult * draft_step_ema : std::numeric_limits<double>::infinity();
        const double sw   = per > scap ? kOutlierWeight : 1.0;
        const double sa   = sw * std::max(kDraftEmaAlpha, 1.0 / (draft_step_n + sw));
        draft_step_ema    = draft_step_n > 0.0 ? (1.0 - sa) * draft_step_ema + sa * std::min(per, scap) : per;
        draft_step_n     += sw;

        // Update overall MTP throughput EMA on pure MTP rounds (so pre-MTP lookup competes fairly against MTP)
        if (kind == COMMON_SPEC_CHAIN_ROUND_MTP_ONLY && verify_ms_val > 0.0 && std::isfinite(verify_ms_val)) {
            const double got   = (double) acc_mtp + 1.0;
            const double total = dms + verify_ms_val;
            const double ma    = std::max(kMtpTpsEmaAlpha, 1.0 / (mtp_rounds_ema + 1.0));
            mtp_tok_ema        = mtp_rounds_ema > 0.0 ? (1.0 - ma) * mtp_tok_ema + ma * got   : got;
            mtp_ms_ema         = mtp_rounds_ema > 0.0 ? (1.0 - ma) * mtp_ms_ema  + ma * total : total;
            mtp_rounds_ema    += 1.0;
        }
    }
}

std::string common_spec_chain_controller::stats_summary(size_t seq_id) const {
    char buf[512];
    const double pre_pct  = n_pre_gen  > 0 ? 100.0 * (double) n_pre_acc  / (double) n_pre_gen  : 0.0;
    const double tail_pct = n_tail_gen > 0 ? 100.0 * (double) n_tail_acc / (double) n_tail_gen : 0.0;
    std::snprintf(buf, sizeof(buf),
            "seq = %zu, pre-lookup = %llu rds (%llu/%llu = %.1f%%), mtp = %llu rds, "
            "mtp->tail = %llu rds (reached %llu, %llu/%llu = %.1f%%), cost-shrinks = %llu, max draft = %d",
            seq_id,
            (unsigned long long) n_pre_rounds,
            (unsigned long long) n_pre_acc, (unsigned long long) n_pre_gen, pre_pct,
            (unsigned long long) n_mtp_rounds,
            (unsigned long long) n_tail_rounds,
            (unsigned long long) n_tail_reached,
            (unsigned long long) n_tail_acc, (unsigned long long) n_tail_gen, tail_pct,
            (unsigned long long) n_cost_shrinks,
            max_total_draft);
    return std::string(buf);
}
