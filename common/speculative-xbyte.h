#pragma once

// [XBYTE] cost-aware MTP draft depth (LLAMA_SPEC_XBYTE=1, default off; one sequence).
//
// With the MoE experts in host memory and a VRAM expert cache, every extra verify row selects experts of its own,
// and the ones that are not resident are copied over PCIe before that layer can run. A draft row therefore costs
// (a) the copy of its extra misses and (b) its compute (draft head pass + verify row), and it pays only when it is
// accepted. This controller picks the depth n in [0, cap] (0 = a plain step) that maximizes the expected tokens per
// second of a round:
//
//   E(n) = 1 + sum_{k=1..n} prod_{j<=k} (h_j * p_j)    (h_j: head emits position j, p_j: conditional acceptance)
//   T(n) = a + s*[n>=1] + c*n + u*(B_0 + sum_{k=1..n} B_k)   (us)
//
// B_r is the running (decayed) mean of the expert bytes row r of a lookup makes the step copy, measured by the cache
// itself (llama_moe_cache_xbyte_row_stats: experts of the row that were not resident and not selected by an earlier
// row). a (base step), s (fixed overhead of a drafting round: draft pass, N>1 verify path, accept/rollback), c (per
// draft row compute) and u (us per MiB copied, incl. the host round trip) are fitted by a decayed least-squares
// regression of the measured round wall time on [1, drafted?, rows, MiB]. Nothing is a constant except weak
// starting priors that the data replaces within a few dozen rounds.
//
// T is fitted on actual widths. Predictions weight each extra row by its probability of being emitted before a
// head stop (e.g. p_min). A drafting attempt pays s even if no token is emitted.
//
// Inside the draft loop, after token k is drawn with draft confidence q_k, p_k is replaced by the calibrated
// acceptance of that confidence (decayed per-bucket acceptance, shrunk to p_k) and the cap is re-evaluated over
// n in [k, cap] (the drafted tokens are kept; the stop only skips the next draft steps).
//
// Rounds are timed plan-to-plan (the server calls plan() at the start of each round of the slot), so a round's wall
// includes draft, verify, sampling and server work, for plain and drafting rounds alike. Rounds that cross a request
// boundary, show cache lookups on rows the round did not verify, or are > 4x the predicted wall are discarded.
// Every XBYTE_EXPLORE rounds another depth (all depths in turn) is run so the fit keeps seeing every depth it compares.
//
// Pure logic, no llama.cpp types: unit-tested in tests/test-spec-xbyte.cpp.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct common_spec_xbyte_cfg {
    bool   on        = false;
    double decay     = 0.98; // LLAMA_SPEC_XBYTE_DECAY: forgetting factor per verified draft
    double fit_decay = 0.995;// LLAMA_SPEC_XBYTE_FIT_DECAY: same for the wall-time fit and the bytes per row
    int    explore   = 32;   // LLAMA_SPEC_XBYTE_EXPLORE: every N rounds run another depth, all depths in turn (0 = never)
    double hyst      = 0.01; // LLAMA_SPEC_XBYTE_HYST: relative gain needed to leave the current depth
    bool   conf      = true; // LLAMA_SPEC_XBYTE_CONF=0: no in-loop confidence stop (plan() only)
    int    log_every = 512;  // LLAMA_SPEC_XBYTE_LOG: summary row every N rounds (0 = only at request begin)
    bool   trace     = false;// LLAMA_SPEC_XBYTE_TRACE=1: one [XBYTE] row per round

    static common_spec_xbyte_cfg from_env() {
        common_spec_xbyte_cfg c;
        auto num = [](const char * k, double def, double lo, double hi) {
            const char * e = std::getenv(k);
            if (e == nullptr || *e == '\0') {
                return def;
            }
            const double v = std::atof(e);
            return std::isfinite(v) ? std::min(hi, std::max(lo, v)) : def;
        };
        const char * on = std::getenv("LLAMA_SPEC_XBYTE");
        c.on        = on != nullptr && std::strcmp(on, "1") == 0;
        if (!c.on) {
            return c;
        }
        c.decay     = num("LLAMA_SPEC_XBYTE_DECAY", 0.98, 0.5, 0.9999);
        c.fit_decay = num("LLAMA_SPEC_XBYTE_FIT_DECAY", 0.995, 0.5, 0.9999);
        c.explore   = (int) num("LLAMA_SPEC_XBYTE_EXPLORE", 32, 0, 1 << 20);
        c.hyst      = num("LLAMA_SPEC_XBYTE_HYST", 0.01, 0.0, 1.0);
        c.conf      = num("LLAMA_SPEC_XBYTE_CONF", 1, 0, 1) != 0.0;
        c.log_every = (int) num("LLAMA_SPEC_XBYTE_LOG", 512, 0, 1 << 30);
        c.trace     = num("LLAMA_SPEC_XBYTE_TRACE", 0, 0, 1) != 0.0;
        return c;
    }
    static const common_spec_xbyte_cfg & get() {
        static const common_spec_xbyte_cfg c = from_env();
        return c;
    }
};

struct common_spec_xbyte {
    static constexpr int R  = 8;  // verify rows the cache counts (decode ubatch <= 8 rows)
    static constexpr int NB = 10; // draft confidence buckets
    static constexpr int NF = 4;  // regression features: 1, drafted?, draft rows, MiB copied

    common_spec_xbyte_cfg cfg;

    // decayed estimates
    double acc_n[R]  = {}; double acc_d[R]  = {}; // [k] acceptance of draft position k (1-based; [0] unused)
    double emitted[R] = {}, attempts[R] = {};
    double cb_n[NB]  = {}; double cb_d[NB]  = {}; // acceptance of a reached draft token by its confidence bucket
    double mb_n[R]   = {}; double mb_d[R]   = {}; // MiB row r makes the step copy
    double ms_n[R]   = {};                        // misses of row r (same weights as mb_d; for the log)
    double S[NF][NF] = {}; double Sy[NF]    = {}; // decayed normal equations of the wall-time fit
    double y_sum = 0.0, w_sum = 0.0;              // decayed mean wall (prior of the base term)
    double th[NF] = {};                           // fitted a, s, c, u
    bool   fit_ok = false;

    // round in flight
    bool     pend = false;
    bool     counters = false;
    bool     probe = false;  // measure warm-up and exploration depths without the XBYTE confidence stop
    int64_t  t0 = 0;
    int      plan_n = 0;     // depth handed to the drafter
    int      limit = 0;      // depth still requested after XBYTE confidence cuts
    int      drafted = -1;   // tokens the drafter returned (-1: drafter not run this round)
    int      accepted = -1;  // accepted draft tokens (-1: no verify result seen)
    uint64_t c_miss[R] = {}, c_bytes[R] = {}, c_look[R] = {}; // counters at round start
    std::vector<float> q;    // confidences of this round's drafted tokens (calibrated acceptance per position)
    std::vector<float> qraw; // raw confidences (bucket index)

    // state + stats
    int      cur = -1;
    uint64_t rounds = 0, valid = 0, dropped = 0, explored = 0, conf_stops = 0;
    uint64_t hist[R + 1] = {};
    int      explore_next = 0; // the depth the next exploration round tries (round robin over [0, cap])
    int      last_cap = 0;

    explicit common_spec_xbyte(const common_spec_xbyte_cfg & c = common_spec_xbyte_cfg::get()) : cfg(c) {}

    // --- estimates --------------------------------------------------------------------------------------------
    double p_acc(int k) const { // conditional acceptance of draft position k >= 1 (weak prior 0.7, weight 1)
        k = std::min(std::max(k, 1), R - 1);
        return (acc_n[k] + 0.7) / (acc_d[k] + 1.0);
    }
    static int bucket(float qv) {
        if (!std::isfinite(qv)) {
            return 0;
        }
        return std::min(NB - 1, std::max(0, (int) (qv * NB)));
    }
    double p_conf(int k, float qv) const { // calibrated acceptance of a token drawn at confidence qv (shrunk to p_acc)
        const int b = bucket(qv);
        const double w = 2.0;
        return (cb_n[b] + w * p_acc(k)) / (cb_d[b] + w);
    }
    double mib_row(int r) const { // expected MiB row r makes the step copy; an unseen row repeats the last seen one
        r = std::min(std::max(r, 0), R - 1);
        for (int i = r; i >= 0; --i) {
            if (mb_d[i] > 0.5) {
                return mb_n[i] / mb_d[i];
            }
        }
        return 0.0;
    }
    double miss_row(int r) const {
        return mb_d[r] > 0.5 ? ms_n[r] / mb_d[r] : 0.0;
    }
    double p_emit(int k) const {
        return (emitted[k] + 1.0) / (attempts[k] + 1.0);
    }
    double t_pred(int n, bool ran, int known = 0) const {
        double t = th[0] + (ran ? th[1] : 0.0) + th[3] * mib_row(0);
        double reach = 1.0;
        for (int k = 1; k <= n && k < R; ++k) {
            if (k > known) {
                reach *= p_emit(k);
            }
            t += reach * (th[2] + th[3] * mib_row(k));
        }
        return std::max(1.0, t);
    }
    // expected tokens of a round of n draft rows; p[0..m) overrides the first m positions (calibrated confidences)
    double e_tok(int n, const float * p = nullptr, int m = 0) const {
        double e = 1.0, prod = 1.0;
        for (int k = 1; k <= n && k < R; ++k) {
            prod *= (k - 1 < m && p) ? (double) p[k - 1] : p_emit(k) * p_acc(k);
            e += prod;
        }
        return e;
    }

    void fit() {
        solve(NF);
        if (th[3] < 0.0) {
            // The constrained optimum is on the zero-cost boundary. Clamping only the slope leaves a biased intercept.
            th[3] = 0.0;
            solve(NF - 1);
        }
    }

    void solve(int nf) {
        // ridge relative to each feature's own scale (keeps collinear features, e.g. s and c at cap 1, finite)
        double A[NF][NF + 1];
        const double prior[NF] = { w_sum > 0 ? y_sum / w_sum : 0.0, 0.0, 0.0, 0.0 };
        for (int i = 0; i < nf; ++i) {
            for (int j = 0; j < nf; ++j) {
                A[i][j] = S[i][j];
            }
            const double lam = 1e-3 * S[i][i] + 1e-6;
            A[i][i] += lam;
            A[i][nf] = Sy[i] + lam * prior[i];
        }
        for (int c = 0; c < nf; ++c) {
            int piv = c;
            for (int r = c + 1; r < nf; ++r) {
                if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) {
                    piv = r;
                }
            }
            if (std::fabs(A[piv][c]) < 1e-12) {
                fit_ok = false;
                return;
            }
            for (int j = 0; j <= nf; ++j) {
                std::swap(A[c][j], A[piv][j]);
            }
            for (int r = 0; r < nf; ++r) {
                if (r == c) {
                    continue;
                }
                const double f = A[r][c] / A[c][c];
                for (int j = c; j <= nf; ++j) {
                    A[r][j] -= f * A[c][j];
                }
            }
        }
        for (int i = 0; i < nf; ++i) {
            th[i] = A[i][nf] / A[i][i];
        }
        fit_ok = std::isfinite(th[0]) && std::isfinite(th[1]) && std::isfinite(th[2]) && std::isfinite(th[3]) && th[0] > 0.0;
    }

    // --- round life cycle -------------------------------------------------------------------------------------
    // a request (re)starts: the round in flight spans the prompt, drop it; the estimates carry over
    void begin() {
        pend = false;
        q.clear();
        qraw.clear();
    }

    // the drafter ran and returned n tokens this round
    void on_draft(int n) {
        if (pend) {
            drafted = n;
        }
    }

    // the verify accepted n_acc of the drafted tokens (is_other: another drafter's tokens, the round is not ours)
    void on_accept(int n_acc, bool is_other) {
        if (!pend || drafted < 0) {
            return;
        }
        if (is_other) {
            drafted = -2; // marks the round invalid
            return;
        }
        accepted = n_acc;
    }

    void update_acceptance() {
        const double d = cfg.decay;
        for (int k = 1; k < R; ++k) {
            acc_n[k] *= d;
            acc_d[k] *= d;
        }
        for (int b = 0; b < NB; ++b) {
            cb_n[b] *= d;
            cb_d[b] *= d;
        }
        for (int k = 1; k <= std::min(accepted + 1, drafted) && k < R; ++k) {
            const double hit = k <= accepted ? 1.0 : 0.0;
            acc_n[k] += hit;
            acc_d[k] += 1.0;
            if (k - 1 < (int) qraw.size()) {
                const int b = bucket(qraw[k - 1]);
                cb_n[b] += hit;
                cb_d[b] += 1.0;
            }
        }
    }

    // in-loop stop: k tokens drafted, the k-th drawn at confidence qk; returns the cap to use from here (>= k)
    int conf_cap(int k, float qk, int cap) {
        if (!pend || k < 1 || k >= R) {
            return std::max(k, cap);
        }
        if ((int) qraw.size() < k) {
            qraw.resize(k, NAN);
            q.resize(k, NAN);
        }
        qraw[k - 1] = qk;
        q[k - 1]    = (float) p_conf(k, qk);
        if (probe || !cfg.conf || !fit_ok || k >= cap) {
            return std::max(k, cap);
        }
        int    best = k;
        double best_sc = -1.0;
        for (int n = k; n <= std::min(cap, R - 1); ++n) {
            const double sc = e_tok(n, q.data(), k) / t_pred(n, true, k);
            if (sc > best_sc) {
                best_sc = sc;
                best = n;
            }
        }
        if (best < cap) {
            limit = best;
            conf_stops += best == k ? 1 : 0;
        }
        return best;
    }

    // start of a round: finish the previous one from the cache counters and the clock, then pick the depth in [0, cap].
    // miss/bytes/look: cumulative llama_moe_cache_xbyte_row_stats arrays (R entries) or nullptr without a cache.
    int plan(int cap, int64_t now_us, const uint64_t * miss, const uint64_t * bytes, const uint64_t * look) {
        cap = std::max(0, std::min(cap, R - 1));
        finish(now_us, miss, bytes, look);

        int pick;
        probe = false;
        const int warm = 3 * (cap + 1);
        if (cap == 0) {
            pick = 0;
        } else if (valid < (uint64_t) warm || !fit_ok) {
            probe = true;
            pick = cap - (int) (rounds % (uint64_t) (cap + 1)); // warm-up: every depth in turn
        } else {
            int    best = cur >= 0 ? std::min(cur, cap) : cap;
            double best_sc = e_tok(best) / t_pred(best, best > 0) * (cur >= 0 ? 1.0 + cfg.hyst : 1.0);
            for (int n = 0; n <= cap; ++n) {
                const double sc = e_tok(n) / t_pred(n, n > 0);
                if (sc > best_sc) {
                    best_sc = sc;
                    best = n;
                }
            }
            cur  = best;
            pick = best;
            if (cfg.explore > 0 && rounds % (uint64_t) cfg.explore == (uint64_t) cfg.explore - 1) {
                // every other depth in turn, so the fit keeps seeing plain steps and the deep rows it compares against
                int cand = explore_next % (cap + 1);
                if (cand == best) {
                    cand = (cand + 1) % (cap + 1);
                }
                explore_next = cand + 1;
                if (cand != best) {
                    pick = cand;
                    probe = true;
                    explored++;
                }
            }
        }
        last_cap = cap;
        rounds++;
        hist[pick]++;
        pend = true;
        counters = look && miss && bytes;
        t0 = now_us;
        plan_n = pick;
        limit = pick;
        drafted = pick == 0 ? 0 : -1;
        accepted = pick == 0 ? 0 : -1;
        for (int r = 0; r < R; ++r) {
            c_miss[r]  = miss  ? miss[r]  : 0;
            c_bytes[r] = bytes ? bytes[r] : 0;
            c_look[r]  = look  ? look[r]  : 0;
        }
        q.clear();
        qraw.clear();
        return pick;
    }

    std::string last_row; // the last finished round, for the trace

    void finish(int64_t now_us, const uint64_t * miss, const uint64_t * bytes, const uint64_t * look) {
        if (!pend) {
            return;
        }
        pend = false;
        const double t = (double) (now_us - t0);
        bool ok = t > 0.0 && drafted >= 0 && drafted <= plan_n && (drafted == 0 || accepted >= 0) && accepted <= drafted &&
                  counters == (look && miss && bytes);
        const int rows = ok ? drafted + 1 : 0;
        double mib = 0.0, row_mib[R] = {}, row_miss[R] = {};
        if (ok && counters) {
            const uint64_t visits = look[0] - c_look[0];
            for (int r = 0; r < R; ++r) {
                const uint64_t dl = look[r] - c_look[r];
                // A split ubatch restarts row numbering. Its byte deltas cannot be mapped back to draft positions.
                if (dl != (r < rows ? visits : 0) || look[r] < c_look[r] || bytes[r] < c_bytes[r] || miss[r] < c_miss[r]) {
                    ok = false;
                    break;
                }
                row_mib[r]  = (double) (bytes[r] - c_bytes[r]) / (1024.0 * 1024.0);
                row_miss[r] = (double) (miss[r] - c_miss[r]);
                if (r < rows) {
                    mib += row_mib[r];
                }
            }
        }
        if (ok && fit_ok && valid > 8 && t > 4.0 * t_pred(drafted, plan_n > 0, drafted)) {
            ok = false; // a stall (graph rebuild, host hiccup) is not a property of the depth
        }
        if (!ok) {
            dropped++;
            return;
        }
        valid++;
        for (int k = 1; k <= std::min(limit, drafted + 1); ++k) {
            attempts[k] = cfg.decay * attempts[k] + 1.0;
            emitted[k] = cfg.decay * emitted[k] + (k <= drafted ? 1.0 : 0.0);
        }
        if (drafted > 0) {
            update_acceptance();
        }
        const double d = cfg.fit_decay;
        for (int r = 0; r < R; ++r) {
            mb_n[r] *= d; mb_d[r] *= d; ms_n[r] *= d;
        }
        for (int r = 0; r < rows && r < R; ++r) {
            mb_n[r] += row_mib[r]; ms_n[r] += row_miss[r]; mb_d[r] += 1.0;
        }
        const double x[NF] = { 1.0, plan_n > 0 ? 1.0 : 0.0, (double) (rows - 1), mib };
        for (int i = 0; i < NF; ++i) {
            for (int j = 0; j < NF; ++j) {
                S[i][j] = d * S[i][j] + x[i] * x[j];
            }
            Sy[i] = d * Sy[i] + x[i] * t;
        }
        y_sum = d * y_sum + t;
        w_sum = d * w_sum + 1.0;
        fit();
        if (cfg.trace) {
            char buf[256];
            snprintf(buf, sizeof(buf), "[XBYTE] row: depth=%d drafted=%d accepted=%d wall_us=%.0f misses=%.0f/%.0f/%.0f MiB=%.2f",
                    plan_n, drafted, accepted, t, row_miss[0], row_miss[1], row_miss[2], mib);
            last_row = buf;
        }
    }

    std::string summary() const {
        std::string out;
        char buf[160];
        snprintf(buf, sizeof(buf), "[XBYTE] rounds=%llu valid=%llu dropped=%llu explore=%llu conf_stops=%llu depth hist",
                (unsigned long long) rounds, (unsigned long long) valid, (unsigned long long) dropped,
                (unsigned long long) explored, (unsigned long long) conf_stops);
        out += buf;
        for (int n = 0; n <= std::max(last_cap, 1) && n <= R; ++n) {
            snprintf(buf, sizeof(buf), " %d:%llu", n, (unsigned long long) hist[n]);
            out += buf;
        }
        out += " | misses/row";
        for (int r = 0; r <= std::max(last_cap, 1) && r < R; ++r) {
            snprintf(buf, sizeof(buf), " r%d=%.1f(%.1fMiB)", r, miss_row(r), mib_row(r));
            out += buf;
        }
        snprintf(buf, sizeof(buf), " | fit%s us: base=%.0f spec=%.0f row=%.0f per_MiB=%.1f | p:", fit_ok ? "" : "(warm)",
                th[0], th[1], th[2], th[3]);
        out += buf;
        for (int k = 1; k <= std::max(last_cap, 1) && k < R; ++k) {
            snprintf(buf, sizeof(buf), " %.2f", p_acc(k));
            out += buf;
        }
        if (fit_ok) {
            out += " | pred tok/s:";
            for (int n = 0; n <= std::max(last_cap, 1) && n < R; ++n) {
                snprintf(buf, sizeof(buf), " d%d=%.1f", n, 1e6 * e_tok(n) / t_pred(n, n > 0));
                out += buf;
            }
        }
        return out;
    }
};
