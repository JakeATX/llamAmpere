#pragma once

// Calibrated draft stop (LLAMA_SPEC_CONF_CAL, default unset = off).
//
// The uniform confidence stop (LLAMA_SPEC_CONF_STOP) and the per-depth gates (LLAMA_SPEC_DGATE) need a hand-tuned
// threshold on x_j = prod_{i<j} q_i(d_i) * max_x q_j(x). Here the threshold is derived online from two measured
// quantities instead of being typed in:
//   1. keep rate: p(x) = P(draft slot j is accepted | x_j = x), counted per log2 bin of x over verified rounds,
//      shrunk toward the identity p(x) = x (a calibrated drafter) with n0 pseudo-observations, then made
//      non-decreasing (pool adjacent violators);
//   2. round cost: T(n) = wall time of a round that drafted n tokens (EMA per n); the marginal cost of one more
//      draft slot is the least-squares slope dc of T over n; c = dc / mean(T). When fewer than two depths have data
//      the fixed fallback c (option c=) is used.
// Keeping slot j adds p(x_j) committed tokens in expectation and dc to the round, so it raises tokens/second iff
//   p(x_j) > c * E[tokens per round]   (E = mean n_accepted + 1, measured).
// p is monotone in x, so the rule is a threshold x* on x_j; the draft loop reads x* through the same gate hook as
// LLAMA_SPEC_CONF_STOP.
//
// Exactness: the gate for slot j >= 2 reads only x_j (earlier kept q_i(d_i) and slot j's max q_j, all known before
// d_j is drawn) and x*, which is a function of PAST verified rounds only. Given that history the draft length is a
// stopping time of the drafter's own draws, so p/q verification keeps the target distribution (same argument as
// speculative-dgate.h). Not same-seed identical to CONF_CAL off (fewer verify positions).
//
// Exploration: every `explore`-th observed round the threshold is halved so bins below x* keep getting data
// (they would otherwise never be drafted and never recalibrate). The schedule is a plain counter, independent of
// the draws.
//
// Known limit: with LLAMA_Q4S_TREE=1 a side leaf can win after a rejected trunk slot; the round is then credited as if the trunk
// slots were accepted (calibration only, never exactness). Do not combine the two opt-in flags for a gate.
// Options: LLAMA_SPEC_CONF_CAL=1 | "c=0.05,n0=8,explore=32,refresh=32". Needs the draft log hook (qmax, qkept per slot).
// With LLAMA_SPEC_DGATE on, the two compose (order inside a round, per slot K):
//   1. drop gate before keeping K >= 2: threshold = max(DGATE sK / droplast, x*)  (the stricter wins);
//   2. keep K; 3. DGATE stopK (CONF_CAL has no stop gate); then slot K + 1.
// x* is then calibrated on the DGATE running-product mode (kept or top1) so it is compared with the same quantity.
// Rounds that DGATE cuts are censored for CONF_CAL too: it only learns from slots DGATE lets through, and exploring
// rounds lower x* only (DGATE's own gates stay). A malformed LLAMA_SPEC_DGATE disables all gates, CONF_CAL included.
// LLAMA_SPEC_CONF_CAL replaces LLAMA_SPEC_CONF_STOP (a warning is logged when both are set).

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

struct common_spec_confcal_opts {
    bool  enabled = false;
    float c_fallback = 0.05f; // marginal slot cost / round cost when the cost slope is not measured yet
    float n0         = 8.0f;  // pseudo-observations of the identity prior per bin
    int   explore    = 32;    // every explore-th round halves x* (0 = never)
    int   refresh    = 32;    // recompute x* every this many observed rounds
    bool  timed      = false; // fit the round-cost slope from round wall times (timed=1); off = fixed c. Wall time is only trustworthy
                              // when nothing else shares the verify batch (prefill, peers, lookup spans), which the server cannot tell here
};

inline bool common_spec_confcal_parse(const char * raw, common_spec_confcal_opts & out, std::string & err) {
    out = {};
    err.clear();
    if (raw == nullptr) {
        return true;
    }
    std::string s(raw);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) { s.erase(s.begin()); }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) { s.pop_back(); }
    if (s.empty() || s == "0" || s == "off") {
        return true;
    }
    common_spec_confcal_opts o;
    o.enabled = true;
    if (s == "1" || s == "on") {
        out = o;
        return true;
    }
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) {
            comma = s.size();
        }
        std::string tok = s.substr(pos, comma - pos);
        pos = comma + 1;
        auto trim = [](std::string & t) {
            while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) { t.erase(t.begin()); }
            while (!t.empty() && (t.back() == ' ' || t.back() == '\t')) { t.pop_back(); }
        };
        trim(tok);
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= tok.size()) {
            err = "expected key=value, got '" + tok + "'";
            return false;
        }
        std::string key = tok.substr(0, eq);
        std::string val = tok.substr(eq + 1);
        trim(key);
        trim(val);
        if (val.empty() || val[0] == '+' || val.find_first_of("xX") != std::string::npos) {
            err = "bad number in '" + tok + "' (plain decimal, no sign or hex)";
            return false;
        }
        char * end = nullptr;
        const double v = std::strtod(val.c_str(), &end);
        if (end == val.c_str() || *end != '\0' || !std::isfinite(v)) {
            err = "bad number in '" + tok + "'";
            return false;
        }
        if (key == "c") {
            o.c_fallback = (float) v;
            if (!(o.c_fallback > 0.0f && o.c_fallback < 1.0f)) { err = "c must be in (0, 1)"; return false; }
        } else if (key == "n0") {
            if (v < 1.0 || v > 1e6) { err = "n0 must be in [1, 1e6] (an empty prior lets one lucky round decide a bin)"; return false; }
            o.n0 = (float) v;
        } else if (key == "explore") {
            if (v < 0.0 || v > 1e6 || std::floor(v) != v || (v > 0.0 && v < 4.0)) { err = "explore must be 0 (off) or an integer in [4, 1e6] (an exploring window lasts 3 rounds)"; return false; }
            o.explore = (int) v;
        } else if (key == "timed") {
            if (v != 0.0 && v != 1.0) { err = "timed must be 0 or 1"; return false; }
            o.timed = v == 1.0;
        } else if (key == "refresh") {
            if (v < 1.0 || v > 1e6 || std::floor(v) != v) { err = "refresh must be an integer in [1, 1e6]"; return false; }
            o.refresh = (int) v;
        } else {
            err = "unknown key '" + key + "' (expected c, n0, explore, refresh, timed)";
            return false;
        }
    }
    out = o;
    return true;
}

// The calibrator is pure (no llama dependency): feed it rounds, read the threshold.
class common_spec_confcal {
public:
    static constexpr int N_BINS   = 16; // bin b holds x in (2^-(b+1), 2^-b]: b = 0 is (0.5, 1], b = 15 is x <= 2^-15 (and NaN)
    static constexpr int MAX_N    = 16; // round depths tracked for the cost slope
    static constexpr int MIN_CNT  = 6;  // rounds per depth before it enters the slope fit

    explicit common_spec_confcal(const common_spec_confcal_opts & o = common_spec_confcal_opts()) : opts(o) {
        refresh_locked();
        publish_locked();
    }

    static int bin_of(float x) {
        if (!(x > 0.0f)) {
            return N_BINS - 1;
        }
        const int b = (int) std::floor(-std::log2((double) std::min(x, 1.0f)));
        return std::min(std::max(b, 0), N_BINS - 1);
    }
    // upper edge of bin b (x in (2^-(b+1), 2^-b]; the identity prior is evaluated at the bin's geometric centre)
    static float bin_hi(int b) { return std::ldexp(1.0f, -b); }
    static float bin_mid(int b) { return std::ldexp(1.0f, -b) * 0.7071068f; }

    // One verified round. xs[j-1] = x_j for each drafted slot j (>= 1); n_acc = draft tokens accepted;
    // round_us = wall time of the round (< 0 = unknown).
    void observe(const float * xs, int n_drafted, int n_acc, int64_t round_us) {
        if (n_drafted <= 0 || xs == nullptr) {
            return;
        }
        n_acc = std::min(std::max(n_acc, 0), n_drafted);
        std::lock_guard<std::mutex> lk(mtx);
        // slot 1 is never gated, so only slots >= 2 calibrate the gate; slot 1 still counts for E[tokens]
        for (int j = 2; j <= n_drafted; ++j) {
            const int b = bin_of(xs[j - 1]);
            n_[b] += 1.0;
            k_[b] += (n_acc >= j) ? 1.0 : 0.0;
        }
        const double tok = (double) n_acc + 1.0;
        etok_ = n_rounds_ == 0 ? tok : etok_ + 0.02 * (tok - etok_);
        if (opts.timed && round_us > 0 && n_drafted < MAX_N) { // deeper rounds are not timed: they would all land in the last bucket
            const int n = n_drafted;
            if (cnt_[n] >= MIN_CNT && t_[n] > 0.0 && (double) round_us > 3.0 * t_[n] && n_reject_[n] < 8) {
                // outlier (a prefill or a stall in the same slot): ignore. Eight in a row are a real latency shift
                // (longer context, another clock): restart this depth from the new level instead of freezing at the old one.
                n_reject_[n]++;
            } else {
                if (n_reject_[n] >= 8) {
                    cnt_[n] = 0;
                }
                n_reject_[n] = 0;
                t_[n] = cnt_[n] == 0 ? (double) round_us : t_[n] + 0.05 * ((double) round_us - t_[n]);
                if (cnt_[n] < 1000000) {
                    cnt_[n]++;
                }
            }
        }
        n_rounds_++;
        if (n_rounds_ % (uint64_t) std::max(opts.refresh, 1) == 0) {
            refresh_locked();
        }
        // the counter only: explore on every explore-th round
        if (opts.explore > 0 && n_rounds_ % (uint64_t) opts.explore == 0) {
            explore_reads_ = 16; // exploring lasts for 16 gate reads (about one round), not until the next observed round
        }
        publish_locked();
    }

    // Threshold on x_j for slots >= 2 (0 = no gate). Lock-free read for the draft loop.
    float threshold() const {
        int r = explore_reads_a_.load(std::memory_order_acquire);
        while (r > 0 && !explore_reads_a_.compare_exchange_weak(r, r - 1, std::memory_order_acquire, std::memory_order_acquire)) {
        }
        return r > 0 ? thr_explore_.load(std::memory_order_relaxed) : thr_eff_.load(std::memory_order_relaxed);
    }

    // for logs and tests
    float calibrated(int b) const {
        std::lock_guard<std::mutex> lk(mtx);
        return p_[b];
    }
    double cost_ratio() const {
        std::lock_guard<std::mutex> lk(mtx);
        return c_;
    }
    double etok() const {
        std::lock_guard<std::mutex> lk(mtx);
        return etok_;
    }
    uint64_t rounds() const {
        std::lock_guard<std::mutex> lk(mtx);
        return n_rounds_;
    }
    bool slope_measured() const {
        std::lock_guard<std::mutex> lk(mtx);
        return slope_ok_;
    }
    std::string summary() const {
        std::lock_guard<std::mutex> lk(mtx);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "rounds %llu, E[tok] %.2f, c %.4f (%s), x* %.4f",
                (unsigned long long) n_rounds_, etok_, c_, slope_ok_ ? "measured" : "fallback", (double) x_star_);
        return buf;
    }

private:
    void publish_locked() {
        thr_eff_.store(x_star_, std::memory_order_relaxed);
        // below x*, so the bins that the gate keeps out get data: a quarter of a high x*, half of a low one
        thr_explore_.store(x_star_ > 0.5f ? 0.25f : 0.5f * x_star_, std::memory_order_relaxed);
        if (explore_reads_ > 0) { // a new trigger opens the window ...
            explore_reads_a_.store(explore_reads_, std::memory_order_release);
            explore_reads_ = 0;
            explore_until_ = n_rounds_ + 2;
        } else if (n_rounds_ > explore_until_) { // ... and it closes after two more observed rounds, whatever is left of its reads
            explore_reads_a_.store(0, std::memory_order_relaxed);
        }
    }

    void refresh_locked() {
        // calibrated keep rate per bin
        for (int b = 0; b < N_BINS; ++b) {
            const double prior = (double) bin_mid(b);
            p_[b] = (float) ((k_[b] + (double) opts.n0 * prior) / (n_[b] + (double) opts.n0 + 1e-12));
        }
        // pool adjacent violators: p must not decrease toward higher x (lower bin index)
        {
            double v[N_BINS], w[N_BINS];
            int    len[N_BINS];
            int    m = 0;
            for (int b = N_BINS - 1; b >= 0; --b) { // low x first
                v[m] = p_[b]; w[m] = n_[b] + (double) opts.n0 + 1e-12; len[m] = 1; m++;
                while (m > 1 && v[m - 2] > v[m - 1]) {
                    const double ww = w[m - 2] + w[m - 1];
                    v[m - 2] = (v[m - 2] * w[m - 2] + v[m - 1] * w[m - 1]) / ww;
                    w[m - 2] = ww;
                    len[m - 2] += len[m - 1];
                    m--;
                }
            }
            int b = N_BINS - 1;
            for (int i = 0; i < m; ++i) {
                for (int r = 0; r < len[i]; ++r, --b) {
                    p_[b] = (float) v[i];
                }
            }
        }
        // round-cost slope over depths with enough data
        double sw = 0, sn = 0, st = 0;
        int    nd = 0;
        for (int n = 1; n < MAX_N; ++n) {
            if (cnt_[n] >= MIN_CNT) {
                const double w = (double) std::min<int64_t>(cnt_[n], 200);
                sw += w; sn += w * n; st += w * t_[n]; nd++;
            }
        }
        slope_ok_ = false;
        c_ = (double) opts.c_fallback;
        // mean round time = count-weighted mean of the per-depth levels, so it follows a latency shift exactly as fast as the slope does
        double tall = 0.0;
        if (sw > 0) {
            tall = st / sw;
        }
        int nmin = MAX_N, nmax = 0;
        for (int n = 1; n < MAX_N; ++n) {
            if (cnt_[n] >= MIN_CNT) { nmin = std::min(nmin, n); nmax = std::max(nmax, n); }
        }
        if (nd >= 2 && nmax - nmin >= 2 && sw > 0 && tall > 0) {
            const double nm = sn / sw, tm = st / sw;
            double sxy = 0, sxx = 0;
            for (int n = 1; n < MAX_N; ++n) {
                if (cnt_[n] >= MIN_CNT) {
                    const double w = (double) std::min<int64_t>(cnt_[n], 200);
                    sxy += w * ((double) n - nm) * (t_[n] - tm);
                    sxx += w * ((double) n - nm) * ((double) n - nm);
                }
            }
            if (sxx > 0 && sxy > 0) { // a flat or negative slope is noise, not a free slot: keep the fallback
                const double dc = sxy / sxx;
                c_ = std::min(0.2, std::max(0.005, dc / tall));
                slope_ok_ = true;
            }
        }
        // x*: lowest x whose calibrated keep rate pays for a slot
        // a slot is worth at most one token: cap the bar below what a calibrated drafter delivers in its best bin (about 0.75),
        // so a costly drafter or a large c never switches drafting off outright
        const double need = std::min(0.5, c_ * (n_rounds_ == 0 ? 3.0 : etok_));
        float x_star;
        bool  found = false;
        for (int b = N_BINS - 1; b >= 0; --b) { // from low x to high x
            if ((double) p_[b] >= need) {
                x_star = b == N_BINS - 1 ? 0.0f : bin_hi(b + 1); // lower edge of bin b (= upper edge of b+1)
                found = true;
                break;
            }
        }
        if (!found) {
            x_star = 0.999f;
        }
        x_star_ = x_star; // caller publishes
    }

    common_spec_confcal_opts opts;
    mutable std::mutex mtx;
    std::atomic<float> thr_eff_{0.0f}; // x* (halved on an exploring round): one word, so a reader never sees a torn pair
    std::atomic<float> thr_explore_{0.0f};
    mutable std::atomic<int> explore_reads_a_{0};
    int    explore_reads_ = 0;
    uint64_t explore_until_ = 0;
    float  x_star_ = 0.0f;
    std::array<double, N_BINS> n_ = {};
    std::array<double, N_BINS> k_ = {};
    std::array<float,  N_BINS> p_ = {};
    std::array<double, MAX_N>  t_ = {};
    std::array<int64_t, MAX_N> cnt_ = {};
    std::array<int, MAX_N>     n_reject_ = {};
    double   etok_ = 3.0;
    double   c_ = 0.05;
    bool     slope_ok_ = false;
    uint64_t n_rounds_ = 0;
};
