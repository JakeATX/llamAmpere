#pragma once

// Cost-Driven Adaptive Draft / Verify Width Controller (LLAMA_SPEC_ADAPTIVE_WIDTH=1, default off).
//
// Selects the (draft_width g, verify_width v) pair -- ALWAYS including plain decode (0, 0) as a
// first-class candidate -- that maximizes expected committed tokens per second:
//
//   throughput(g, v) = (1 + sum_{d=1..v} S_d) / (t_draft(g) + t_verify(v))
//
// Key design features:
//   1. Plain decode width=0 is always evaluated: at g=0, v=0, expected tokens = 1.0, t_draft(0) = 0,
//      and t_verify(0) = rolling 1-row plain decode time. When drafting slows decode (low acceptance,
//      8-12 GB cards with steep verify-row costs, or 2-4 concurrent users), the controller drops
//      cleanly to plain decode and periodically probes width=1 to recover as soon as acceptance rises.
//   2. Rolling median-of-3 launch timings kept separately for draft_time(g) and verify_time(v),
//      bucketed by (context_class, active_user_bucket) so context depth shifts and multi-user batch
//      changes do not corrupt each other, and single-round stalls/graph captures are rejected.
//   3. Calibrated per-step survival rates S_d:
//      - Online exponential mean (weight 0.25 after initial warmup) per depth d;
//      - Optional 8-bin isotonic regression (Pool Adjacent Violators) calibrating drafter confidence
//        scores c_d in [0, 1] into non-decreasing conditional acceptance rates p_cal(c_d).
//   4. Time-budgeted exploration (~1% of decode time, LOOK_SHARE = 0.01): schedules wider probes
//      (or recovery probes from width=0) without exceeding the ~1% overhead budget.
//   5. Multi-user shared verify-row allocation (`allocate_shared_rows`): distributes a shared verify
//      row budget across concurrent users greedily by marginal expected accepted tokens per row.
//   6. Lossless: uses only past verified rounds and current drafter confidences (never target logits),
//      leaving the target distribution untouched under exact verification.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct common_spec_width_ctrl_cfg {
    bool   enabled          = false;
    bool   allow_plain      = true;   // always include plain decode width=0 as a candidate
    double look_share       = 0.01;   // target fraction (~1%) of decode time spent on exploration probes
    double survival_alpha   = 0.25;   // online mean weight for per-depth survival S_d
    double hysteresis       = 0.02;   // relative tok/s margin required to switch widths
    double prior_slope      = 0.12;   // prior marginal verify cost per extra row before timing is measured
    double prior_draft_frac = 0.15;   // prior draft cost as fraction of plain decode before timing is measured
    double pav_prior_n      = 4.0;    // pseudo-observations per isotonic confidence bin
    int    min_probe_gap    = 16;     // minimum non-probe rounds between exploration probes
};

struct common_spec_width_decision {
    int    draft_width  = 0;     // g: tokens to draft (0 = plain decode)
    int    verify_width = 0;     // v: draft tokens to verify (0 <= v <= g; total target rows = v + 1)
    bool   is_probe     = false; // true if this round is an exploratory probe
    double est_tps      = 0.0;   // estimated committed tokens/sec for the chosen (g, v)
    double plain_tps    = 0.0;   // estimated committed tokens/sec for plain decode (0, 0)
};

class common_spec_width_ctrl {
public:
    static constexpr int MAX_W        = 16; // widths 0..16 (0 = plain decode)
    static constexpr int N_CTX_BUCKETS = 5; // <4K, 4-16K, 16-64K, 64-128K, 128K+
    static constexpr int N_USR_BUCKETS = 4; // 1, 2, 3-4, 5+
    static constexpr int N_CONF_BINS   = 8; // 8-bin isotonic PAV calibration

    struct rolling_med3 {
        double   ring[3] = { 0.0, 0.0, 0.0 };
        int      count   = 0;
        int      cursor  = 0;

        void push(double v) {
            if (!(v > 0.0) || !std::isfinite(v)) {
                return;
            }
            ring[cursor] = v;
            cursor = (cursor + 1) % 3;
            if (count < 3) {
                ++count;
            }
        }

        bool has_value() const { return count > 0; }

        double median() const {
            if (count <= 0) {
                return 0.0;
            }
            if (count == 1) {
                return ring[0];
            }
            if (count == 2) {
                return 0.5 * (ring[0] + ring[1]);
            }
            double a = ring[0], b = ring[1], c = ring[2];
            if (a > b) { std::swap(a, b); }
            if (b > c) { std::swap(b, c); }
            if (a > b) { std::swap(a, b); }
            return b;
        }
    };

    struct timing_bucket {
        std::array<rolling_med3, MAX_W + 1> draft_us;  // draft_us[g] for g = 1..MAX_W
        std::array<rolling_med3, MAX_W + 1> verify_us; // verify_us[v] for v = 0..MAX_W (v+1 rows)
    };

    static const common_spec_width_ctrl_cfg & env_cfg() {
        static const common_spec_width_ctrl_cfg c = [] {
            common_spec_width_ctrl_cfg r;
            auto get_d = [](const char * name, double def) {
                const char * e = std::getenv(name);
                return (e && *e) ? std::atof(e) : def;
            };
            const char * on = std::getenv("LLAMA_SPEC_ADAPTIVE_WIDTH");
            r.enabled = on != nullptr && (std::strcmp(on, "1") == 0 || std::strcmp(on, "on") == 0 || std::strcmp(on, "true") == 0);
            r.look_share     = std::clamp(get_d("LLAMA_SPEC_ADAPTIVE_LOOK_SHARE", 0.01), 0.0, 0.20);
            r.survival_alpha = std::clamp(get_d("LLAMA_SPEC_ADAPTIVE_SURV_WEIGHT", 0.25), 0.02, 0.75);
            r.hysteresis     = std::clamp(get_d("LLAMA_SPEC_ADAPTIVE_HYST", 0.02), 0.0, 0.25);
            r.allow_plain    = get_d("LLAMA_SPEC_ADAPTIVE_ALLOW_PLAIN", 1.0) != 0.0;
            r.min_probe_gap  = std::max(1, (int) get_d("LLAMA_SPEC_ADAPTIVE_PROBE_GAP", 16.0));
            return r;
        }();
        return c;
    }

    static bool env_enabled() { return env_cfg().enabled; }

    static int context_bucket(int64_t ctx_pos) {
        if (ctx_pos < 4096)   { return 0; }
        if (ctx_pos < 16384)  { return 1; }
        if (ctx_pos < 65536)  { return 2; }
        if (ctx_pos < 131072) { return 3; }
        return 4;
    }

    static int user_bucket(int n_users) {
        if (n_users <= 1) { return 0; }
        if (n_users == 2) { return 1; }
        if (n_users <= 4) { return 2; }
        return 3;
    }

    static int conf_bin(float c) {
        if (!std::isfinite(c) || c <= 0.0f) { return 0; }
        if (c >= 1.0f) { return N_CONF_BINS - 1; }
        const int b = (int) std::floor(c * (float) N_CONF_BINS);
        return std::clamp(b, 0, N_CONF_BINS - 1);
    }

    void reset(int max_width, const common_spec_width_ctrl_cfg & cfg_in = env_cfg()) {
        cfg_   = cfg_in;
        max_w_ = std::clamp(max_width, 0, MAX_W);
        active_ = max_w_ > 0;

        for (int d = 0; d <= MAX_W; ++d) {
            cond_p_[d]       = (d == 0) ? 1.0 : 0.75;
            surv_[d]         = (d == 0) ? 1.0 : std::pow(0.75, (double) d);
            surv_obs_[d]     = 0;
            last_obs_rnd_[d] = 0;
            pick_hist_[d]    = 0;
        }
        for (int b = 0; b < N_CONF_BINS; ++b) {
            pav_n_[b] = 0.0;
            pav_k_[b] = 0.0;
            pav_p_[b] = ((double) b + 0.5) / (double) N_CONF_BINS;
        }
        for (int cb = 0; cb < N_CTX_BUCKETS; ++cb) {
            for (int ub = 0; ub < N_USR_BUCKETS; ++ub) {
                buckets_[cb][ub] = timing_bucket{};
            }
        }
        cur_g_           = std::min(max_w_, 4);
        cur_v_           = cur_g_;
        rounds_          = 0;
        probes_          = 0;
        switches_        = 0;
        rounds_since_pr_ = 0;
        probe_followup_  = 0;
        total_decode_us_ = 0.0;
        probe_decode_us_ = 0.0;
    }

    bool active() const { return active_; }
    int  max_width() const { return max_w_; }
    int  cur_draft_width() const { return cur_g_; }
    int  cur_verify_width() const { return cur_v_; }
    uint64_t rounds() const { return rounds_; }
    uint64_t probes() const { return probes_; }
    uint64_t switches() const { return switches_; }
    double   probe_time_share() const {
        return total_decode_us_ > 0.0 ? (probe_decode_us_ / total_decode_us_) : 0.0;
    }

    double survival_at(int d) const {
        if (d <= 0) { return 1.0; }
        if (d > max_w_) { return 0.0; }
        return surv_[d];
    }

    double calibrated_conf(float c) const {
        return pav_p_[conf_bin(c)];
    }

    // Observe draft launch time for drafting g tokens.
    void observe_draft(int g, double draft_us, int64_t ctx_pos, int n_users) {
        if (!active_ || g < 1 || g > max_w_ || !(draft_us > 0.0)) {
            return;
        }
        buckets_[context_bucket(ctx_pos)][user_bucket(n_users)].draft_us[g].push(draft_us);
    }

    // Observe a plain decode round (width = 0, 1 target row, 1 committed token).
    void observe_plain(double verify_us, int64_t ctx_pos, int n_users, bool was_probe = false) {
        if (!active_) {
            return;
        }
        if (verify_us > 0.0 && std::isfinite(verify_us)) {
            buckets_[context_bucket(ctx_pos)][user_bucket(n_users)].verify_us[0].push(verify_us);
            total_decode_us_ += verify_us;
            if (was_probe) {
                probe_decode_us_ += verify_us;
                ++probes_;
                rounds_since_pr_ = 0;
            } else {
                ++rounds_since_pr_;
            }
        }
        ++rounds_;
    }

    // Observe a verified speculative round (drafted g, verified v draft tokens, accepted n_accepted).
    // Optionally pass per-step drafter confidences `step_conf[0..n_conf-1]` to train the 8-bin PAV fit.
    void observe_verify(
            int          g,
            int          v,
            int          n_accepted,
            double       draft_us,
            double       verify_us,
            int64_t      ctx_pos,
            int          n_users,
            const float * step_conf = nullptr,
            int          n_conf = 0,
            bool         was_probe = false) {
        if (!active_) {
            return;
        }
        if (v <= 0) {
            observe_plain(verify_us, ctx_pos, n_users, was_probe);
            return;
        }
        v = std::min(v, max_w_);
        g = std::clamp(g, v, max_w_);
        n_accepted = std::clamp(n_accepted, 0, v);

        auto & bkt = buckets_[context_bucket(ctx_pos)][user_bucket(n_users)];
        if (draft_us > 0.0 && std::isfinite(draft_us)) {
            bkt.draft_us[g].push(draft_us);
        }
        if (verify_us > 0.0 && std::isfinite(verify_us)) {
            bkt.verify_us[v].push(verify_us);
        }

        const double round_us = std::max(0.0, draft_us) + std::max(0.0, verify_us);
        if (round_us > 0.0 && std::isfinite(round_us)) {
            total_decode_us_ += round_us;
            if (was_probe) {
                probe_decode_us_ += round_us;
                ++probes_;
                rounds_since_pr_ = 0;
            } else {
                ++rounds_since_pr_;
            }
        }

        // Update conditional per-step acceptance cond_p_[d] = P(step d accepted | steps 1..d-1 accepted)
        // for every reached position d = 1..min(n_accepted + 1, v).
        const int reached = std::min(n_accepted + 1, v);
        for (int d = 1; d <= reached; ++d) {
            const double hit = (d <= n_accepted) ? 1.0 : 0.0;
            surv_obs_[d]++;
            const double w = (surv_obs_[d] <= 3) ? (1.0 / (double) surv_obs_[d]) : cfg_.survival_alpha;
            cond_p_[d] += w * (hit - cond_p_[d]);
            last_obs_rnd_[d] = rounds_ + 1;
        }
        // If an exploration probe achieved full acceptance, allow rapid step-up validation rounds
        // so a regime transition from low -> high acceptance climbs promptly without stalling.
        if (was_probe && n_accepted == v && v > cur_v_) {
            probe_followup_ = 3;
        } else if (probe_followup_ > 0 && n_accepted < v) {
            probe_followup_ = 0;
        }
        recompute_survival();

        // Update 8-bin isotonic PAV calibrator on conditional per-step acceptance
        // for every reached position (up to min(n_accepted + 1, v)).
        if (step_conf != nullptr && n_conf > 0) {
            const int reached = std::min({ v, n_conf, n_accepted + 1 });
            for (int j = 0; j < reached; ++j) {
                const int bin = conf_bin(step_conf[j]);
                pav_n_[bin] += 1.0;
                if (j < n_accepted) {
                    pav_k_[bin] += 1.0;
                }
            }
            refit_pav();
        }

        ++rounds_;
    }

    // Estimate verify launch time (us) for width v (v+1 rows) in the given (ctx, users) bucket.
    double estimate_verify_us(int v, int64_t ctx_pos, int n_users) const {
        v = std::clamp(v, 0, max_w_);
        const auto & bkt = buckets_[context_bucket(ctx_pos)][user_bucket(n_users)];
        if (bkt.verify_us[v].has_value()) {
            return bkt.verify_us[v].median();
        }
        // Interpolate/extrapolate from nearest measured width in this bucket.
        int best_m = -1;
        for (int m = 0; m <= max_w_; ++m) {
            if (bkt.verify_us[m].has_value()) {
                if (best_m < 0 || std::abs(m - v) < std::abs(best_m - v)) {
                    best_m = m;
                }
            }
        }
        if (best_m < 0) {
            // Prior before any measurement: 1000 us plain + prior_slope per verify row.
            return 1000.0 * (1.0 + cfg_.prior_slope * (double) v);
        }
        const double ref = bkt.verify_us[best_m].median();
        // Check if we have two measured widths to estimate local slope.
        int lo_m = -1, hi_m = -1;
        for (int m = 0; m <= max_w_; ++m) {
            if (!bkt.verify_us[m].has_value()) { continue; }
            if (lo_m < 0) { lo_m = m; }
            hi_m = m;
        }
        if (lo_m >= 0 && hi_m > lo_m) {
            const double t_lo = bkt.verify_us[lo_m].median();
            const double t_hi = bkt.verify_us[hi_m].median();
            const double slope = std::max(0.0, (t_hi - t_lo) / (double) (hi_m - lo_m));
            return std::max(0.2 * ref, ref + slope * (double) (v - best_m));
        }
        return std::max(0.2 * ref, ref * (1.0 + cfg_.prior_slope * (double) (v - best_m)));
    }

    // Estimate draft launch time (us) for drafting g tokens (g == 0 => 0 us).
    double estimate_draft_us(int g, int64_t ctx_pos, int n_users) const {
        if (g <= 0) {
            return 0.0;
        }
        g = std::min(g, max_w_);
        const auto & bkt = buckets_[context_bucket(ctx_pos)][user_bucket(n_users)];
        if (bkt.draft_us[g].has_value()) {
            return bkt.draft_us[g].median();
        }
        int best_m = -1;
        for (int m = 1; m <= max_w_; ++m) {
            if (bkt.draft_us[m].has_value()) {
                if (best_m < 0 || std::abs(m - g) < std::abs(best_m - g)) {
                    best_m = m;
                }
            }
        }
        if (best_m < 0) {
            const double t0 = estimate_verify_us(0, ctx_pos, n_users);
            return t0 * cfg_.prior_draft_frac * (0.5 + 0.5 * (double) g / (double) std::max(1, max_w_));
        }
        const double ref = bkt.draft_us[best_m].median();
        // Scale modestly with width when unmeasured (chain drafters scale ~linearly; block drafters are flatter).
        const double factor = std::max(0.25, 1.0 + 0.15 * (double) (g - best_m) / (double) std::max(1, best_m));
        return ref * factor;
    }

    // Expected committed tokens for verify width v (optionally lifted by drafter step confidences).
    double expected_tokens(int v, const float * step_conf = nullptr, int n_conf = 0) const {
        v = std::clamp(v, 0, max_w_);
        double e = 1.0;
        if (v == 0) {
            return e;
        }
        if (step_conf != nullptr && n_conf > 0) {
            double prod = 1.0;
            for (int d = 1; d <= v; ++d) {
                const double p_step = (d - 1 < n_conf)
                    ? pav_p_[conf_bin(step_conf[d - 1])]
                    : (surv_[d - 1] > 1e-6 ? std::clamp(surv_[d] / surv_[d - 1], 0.0, 1.0) : 0.0);
                prod *= p_step;
                // Blend isotonic confidence survival with online per-depth survival.
                const double s_blend = 0.5 * prod + 0.5 * surv_[d];
                e += s_blend;
            }
            return e;
        }
        for (int d = 1; d <= v; ++d) {
            e += surv_[d];
        }
        return e;
    }

    // Choose (draft_width g, verify_width v) for the upcoming round.
    // Always considers plain decode (0, 0) when `cfg_.allow_plain` is true.
    common_spec_width_decision pick(
            int64_t       ctx_pos,
            int           n_users,
            int           cap_width = -1,
            const float * next_conf = nullptr,
            int           n_next_conf = 0) {
        common_spec_width_decision dec;
        if (!active_) {
            return dec;
        }
        const int hi = (cap_width >= 0) ? std::min(max_w_, cap_width) : max_w_;
        const int lo = cfg_.allow_plain ? 0 : std::min(1, hi);
        if (hi == 0) {
            dec.draft_width  = 0;
            dec.verify_width = 0;
            dec.plain_tps    = 1e6 / std::max(1.0, estimate_verify_us(0, ctx_pos, n_users));
            dec.est_tps      = dec.plain_tps;
            pick_hist_[0]++;
            return dec;
        }

        const auto & bkt = buckets_[context_bucket(ctx_pos)][user_bucket(n_users)];
        const double t_plain = std::max(1.0, estimate_verify_us(0, ctx_pos, n_users));
        dec.plain_tps = 1e6 / t_plain;

        auto score_pair = [&](int g, int v) -> double {
            const double td = estimate_draft_us(g, ctx_pos, n_users);
            const double tv = estimate_verify_us(v, ctx_pos, n_users);
            const double dt = std::max(1.0, td + tv);
            return 1e6 * expected_tokens(v, next_conf, n_next_conf) / dt;
        };

        // Bootstrap: measure plain decode width=0 once early so the baseline comparison is real.
        if (cfg_.allow_plain && !bkt.verify_us[0].has_value() && rounds_ >= 2) {
            dec.draft_width  = 0;
            dec.verify_width = 0;
            dec.is_probe     = true;
            dec.est_tps      = dec.plain_tps;
            pick_hist_[0]++;
            return dec;
        }

        // Evaluate all legal (g, v) pairs with 0 <= v <= g <= hi (including (0, 0)).
        int    best_g   = std::clamp(cur_g_, lo, hi);
        int    best_v   = std::clamp(cur_v_, lo, best_g);
        double cur_tps  = score_pair(best_g, best_v);
        double best_tps = cur_tps;

        // First candidate: plain decode (0, 0) if allowed.
        if (cfg_.allow_plain) {
            if (dec.plain_tps > best_tps * (1.0 + cfg_.hysteresis)) {
                best_g   = 0;
                best_v   = 0;
                best_tps = dec.plain_tps;
            }
        }

        // Speculative candidates (g, v) with 1 <= v <= g <= hi.
        for (int g = std::max(1, lo); g <= hi; ++g) {
            for (int v = 1; v <= g; ++v) {
                const double tps = score_pair(g, v);
                if (tps > best_tps * (1.0 + cfg_.hysteresis)) {
                    best_g   = g;
                    best_v   = v;
                    best_tps = tps;
                }
            }
        }

        if (best_g != cur_g_ || best_v != cur_v_) {
            ++switches_;
            cur_g_ = best_g;
            cur_v_ = best_v;
        }

        // Time-budgeted ~1% exploration probe: keep wider widths (or width=1 when parked at plain decode)
        // calibrated so the controller adapts immediately if acceptance or latency shifts.
        int  out_g = cur_g_;
        int  out_v = cur_v_;
        bool probe = false;
        if (probe_followup_ > 0 && cur_v_ < hi) {
            // Short follow-up after a successful probe to verify whether a regime shift occurred.
            --probe_followup_;
            out_g = cur_v_ + 1;
            out_v = cur_v_ + 1;
            probe = true;
        } else if (cfg_.look_share > 0.0 && rounds_ >= 8 && rounds_since_pr_ >= cfg_.min_probe_gap) {
            const int    est_probe_w = (cur_v_ < hi) ? (cur_v_ + 1) : (cfg_.allow_plain ? 0 : cur_v_);
            const double est_probe_us = estimate_draft_us(est_probe_w, ctx_pos, n_users) +
                                        estimate_verify_us(est_probe_w, ctx_pos, n_users);
            const double budget_us = cfg_.look_share * (total_decode_us_ + est_probe_us);
            if (probe_decode_us_ + est_probe_us <= budget_us + 0.5 * est_probe_us &&
                probe_decode_us_ < cfg_.look_share * total_decode_us_) {
                if (cur_v_ < hi) {
                    out_g = cur_v_ + 1;
                    out_v = cur_v_ + 1;
                    probe = true;
                } else if (cfg_.allow_plain && cur_v_ > 0) {
                    // Refresh plain decode baseline occasionally when running at ceiling.
                    out_g = 0;
                    out_v = 0;
                    probe = true;
                }
            }
        }

        dec.draft_width  = out_g;
        dec.verify_width = out_v;
        dec.is_probe     = probe;
        dec.est_tps      = score_pair(out_g, out_v);
        pick_hist_[out_v]++;
        return dec;
    }

    // Multi-user shared verify-row allocation: distribute `total_verify_rows` (including 1 anchor row
    // per user) across `ctrls.size()` concurrent users by highest marginal expected survival per row,
    // never exceeding each user's cost-optimal width (and returning 0 = plain decode when drafting
    // does not pay for that user).
    static std::vector<int> allocate_shared_rows(
            const std::vector<const common_spec_width_ctrl *> & ctrls,
            int     total_verify_rows,
            int64_t ctx_pos,
            int     n_users) {
        const size_t U = ctrls.size();
        std::vector<int> widths(U, 0);
        if (U == 0) {
            return widths;
        }
        int spare = std::max(0, total_verify_rows - (int) U);
        if (spare == 0) {
            return widths;
        }

        // Compute per-user cost-optimal upper cap (respecting plain decode width=0).
        std::vector<int> caps(U, 0);
        for (size_t u = 0; u < U; ++u) {
            if (ctrls[u] == nullptr || !ctrls[u]->active()) {
                continue;
            }
            const auto & c = *ctrls[u];
            const double plain_tps = 1e6 / std::max(1.0, c.estimate_verify_us(0, ctx_pos, n_users));
            double best_tps = plain_tps;
            int    best_v   = 0;
            for (int v = 1; v <= c.max_width(); ++v) {
                const double dt = std::max(1.0, c.estimate_draft_us(v, ctx_pos, n_users) +
                                                c.estimate_verify_us(v, ctx_pos, n_users));
                const double tps = 1e6 * c.expected_tokens(v) / dt;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_v   = v;
                }
            }
            caps[u] = best_v;
        }

        // Greedy marginal allocation: each extra verify row goes to the user with the highest S_{v+1}.
        while (spare > 0) {
            int    best_u = -1;
            double best_s = 0.0;
            for (size_t u = 0; u < U; ++u) {
                if (widths[u] >= caps[u] || ctrls[u] == nullptr) {
                    continue;
                }
                const double s = ctrls[u]->survival_at(widths[u] + 1);
                if (s > best_s) {
                    best_s = s;
                    best_u = (int) u;
                }
            }
            if (best_u < 0 || best_s <= 0.0) {
                break;
            }
            widths[(size_t) best_u]++;
            --spare;
        }
        return widths;
    }

    std::string summary() const {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                "cur=(g=%d,v=%d) rounds=%llu switches=%llu probes=%llu (%.2f%% time) S=(",
                cur_g_, cur_v_,
                (unsigned long long) rounds_,
                (unsigned long long) switches_,
                (unsigned long long) probes_,
                100.0 * probe_time_share());
        std::string out(buf);
        for (int d = 1; d <= std::min(max_w_, 8); ++d) {
            std::snprintf(buf, sizeof(buf), "%s%.2f", d > 1 ? "," : "", surv_[d]);
            out += buf;
        }
        out += ") picks=(";
        bool first = true;
        for (int w = 0; w <= max_w_; ++w) {
            if (pick_hist_[w] > 0) {
                std::snprintf(buf, sizeof(buf), "%sw%d:%llu", first ? "" : " ", w, (unsigned long long) pick_hist_[w]);
                out += buf;
                first = false;
            }
        }
        out += ")";
        return out;
    }

private:
    void recompute_survival() {
        surv_[0] = 1.0;
        double prod = 1.0;
        const uint64_t now_r = rounds_ + 1;
        for (int d = 1; d <= max_w_; ++d) {
            double p_d = cond_p_[d];
            // Unobserved or stale deeper steps gently decay toward conservative geometric extrapolation
            // from the previous step so stale estimates from an old regime cannot trap width low.
            if (d > 1 && (surv_obs_[d] == 0 || (now_r > last_obs_rnd_[d] && now_r - last_obs_rnd_[d] > 48))) {
                const double extrap = 0.96 * cond_p_[d - 1];
                p_d = (surv_obs_[d] == 0) ? extrap : (0.35 * p_d + 0.65 * extrap);
            }
            p_d = std::clamp(p_d, 0.0, 1.0);
            prod *= p_d;
            surv_[d] = prod;
        }
    }

    void refit_pav() {
        double v[N_CONF_BINS];
        double w[N_CONF_BINS];
        int    len[N_CONF_BINS];
        int    m = 0;

        for (int b = 0; b < N_CONF_BINS; ++b) {
            const double prior_p = ((double) b + 0.5) / (double) N_CONF_BINS;
            const double nb = pav_n_[b] + cfg_.pav_prior_n;
            const double kb = pav_k_[b] + cfg_.pav_prior_n * prior_p;
            v[m]   = kb / nb;
            w[m]   = nb;
            len[m] = 1;
            ++m;
            // Pool adjacent violators to guarantee non-decreasing p_cal across bins 0..7.
            while (m > 1 && v[m - 2] > v[m - 1]) {
                const double ww = w[m - 2] + w[m - 1];
                v[m - 2] = (v[m - 2] * w[m - 2] + v[m - 1] * w[m - 1]) / ww;
                w[m - 2] = ww;
                len[m - 2] += len[m - 1];
                --m;
            }
        }
        int b = 0;
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < len[i]; ++r, ++b) {
                pav_p_[b] = std::clamp(v[i], 0.0, 1.0);
            }
        }
    }

    common_spec_width_ctrl_cfg cfg_;
    bool     active_          = false;
    int      max_w_           = 0;
    int      cur_g_           = 0;
    int      cur_v_           = 0;
    uint64_t rounds_          = 0;
    uint64_t probes_          = 0;
    uint64_t switches_        = 0;
    int      rounds_since_pr_ = 0;
    int      probe_followup_  = 0;
    double   total_decode_us_ = 0.0;
    double   probe_decode_us_ = 0.0;

    std::array<double, MAX_W + 1>   cond_p_       = {};
    std::array<double, MAX_W + 1>   surv_         = {};
    std::array<int, MAX_W + 1>      surv_obs_     = {};
    std::array<uint64_t, MAX_W + 1> last_obs_rnd_ = {};
    std::array<uint64_t, MAX_W + 1> pick_hist_    = {};

    std::array<double, N_CONF_BINS> pav_n_ = {};
    std::array<double, N_CONF_BINS> pav_k_ = {};
    std::array<double, N_CONF_BINS> pav_p_ = {};

    timing_bucket buckets_[N_CTX_BUCKETS][N_USR_BUCKETS];
};
