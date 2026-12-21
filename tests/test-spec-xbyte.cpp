// [XBYTE] cost-aware MTP draft depth (common/speculative-xbyte.h): fit, depth choice incl. plain steps, confidence stop,
// discarded rounds. Pure logic, no model.
#include "speculative-xbyte.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

struct rng {
    uint64_t s;
    double u() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (double) (s >> 11) / 9007199254740992.0; }
};

// synthetic card: wall = a + s*[d>0] + c*d + u_mib * MiB(rows) (+-3% noise); row r copies mib[r]; acceptance p (or by conf)
struct world {
    double a, s, c, u_mib;
    double mib[8];
    double p;
    bool   conf_world = false; // acceptance = the draw's confidence (q uniform in [0.2, 1])
};

struct sim_out { uint64_t hist[8]; double tok_per_s; };

// mean tok/s of the best fixed depth in [0, cap] of a constant-acceptance world
static double best_fixed(const world & w, int cap) {
    double best = 0;
    for (int d = 0; d <= cap; ++d) {
        double e = 1, pr = 1, mib = 0;
        for (int k = 1; k <= d; ++k) { pr *= w.p; e += pr; }
        for (int r = 0; r <= d; ++r) { mib += w.mib[r]; }
        best = std::max(best, 1e6 * e / (w.a + (d ? w.s : 0) + w.c * d + w.u_mib * mib));
    }
    return best;
}

static sim_out run(common_spec_xbyte & x, const world & w, int cap, int n_rounds, uint64_t seed) {
    rng r{ seed };
    uint64_t miss[8] = {}, bytes[8] = {}, look[8] = {};
    int64_t now = 1000;
    double tok = 0, t_all = 0;
    sim_out o{};
    for (int i = 0; i < n_rounds; ++i) {
        const int d = x.plan(cap, now, miss, bytes, look);
        o.hist[d]++;
        int drafted = 0, acc = 0;
        bool chain = true;
        int cap_now = d;
        for (int k = 1; k <= cap_now; ++k) {
            const double q = w.conf_world ? 0.2 + 0.8 * r.u() : 0.7;
            drafted = k;
            const bool ok = r.u() < (w.conf_world ? q : w.p);
            if (chain && ok) { acc++; } else { chain = false; }
            cap_now = std::min(cap_now, x.conf_cap(k, (float) q, cap_now));
        }
        const int rows = drafted + 1;
        double mib = 0;
        for (int row = 0; row < rows; ++row) {
            const double m = w.mib[row] * (0.8 + 0.4 * r.u());
            const uint64_t n_miss = (uint64_t) std::lround(m / 2.0); // 2 MiB per expert tuple
            miss[row] += n_miss; bytes[row] += n_miss * 2 * 1024 * 1024; look[row] += 56;
            mib += (double) n_miss * 2.0;
        }
        const double wall = (w.a + (d > 0 ? w.s : 0) + w.c * drafted + w.u_mib * mib) * (0.97 + 0.06 * r.u());
        if (d > 0) {
            x.on_draft(drafted);
            x.on_accept(acc, false);
        }
        now += (int64_t) wall;
        if (i > n_rounds / 2) { tok += 1 + acc; t_all += wall; }
    }
    o.tok_per_s = 1e6 * tok / t_all;
    return o;
}

int main() {
    common_spec_xbyte_cfg cfg;
    cfg.on = true; cfg.decay = 0.98; cfg.fit_decay = 0.995; cfg.explore = 32; cfg.hyst = 0.01; cfg.conf = false; cfg.log_every = 0;

    // 1) the profiled Nano M1 shape (gen3 card): plain 16.97 ms with 42 MiB; a draft row copies 1.6x a plain row and the
    //    N>1 path costs ~9 ms more (multi-row sort + serialized copies). At cap 1 the plain step wins (1.75 tok in
    //    31.2 ms = 56.1/s vs 58.9/s); at cap 3 depth 3 amortizes the fixed cost (2.73 tok in 40.4 ms = 67.7/s).
    {
        world w{ 14450, 9000, 1000, 60, { 42, 70, 60, 60, 60, 60, 60, 60 }, 0.75 };
        common_spec_xbyte x1(cfg);
        const sim_out o1 = run(x1, w, 1, 3000, 1);
        std::printf("case1 cap1 %.1f tok/s best fixed %.1f | %s\n", o1.tok_per_s, best_fixed(w, 1), x1.summary().c_str());
        CHECK(o1.hist[0] > 4 * o1.hist[1]);
        CHECK(o1.tok_per_s > 0.95 * best_fixed(w, 1));
        CHECK(std::fabs(x1.th[3] - 60.0) < 15.0);         // us per MiB recovered
        CHECK(std::fabs(x1.mib_row(1) - 70.0) < 8.0);     // row-1 MiB recovered
        common_spec_xbyte x3(cfg);
        const sim_out o3 = run(x3, w, 3, 3000, 4);
        std::printf("case1 cap3 %.1f tok/s best fixed %.1f | %s\n", o3.tok_per_s, best_fixed(w, 3), x3.summary().c_str());
        CHECK(o3.hist[3] > o3.hist[0] + o3.hist[1] + o3.hist[2]);
        CHECK(o3.tok_per_s > 0.95 * best_fixed(w, 3));
    }
    // 2) cheap verify rows (after the multi-row top-k fix): drafting wins, the controller is near the best fixed depth
    {
        world w{ 14450, 1500, 800, 30, { 42, 50, 50, 50, 50, 50, 50, 50 }, 0.75 };
        common_spec_xbyte x(cfg);
        const sim_out o = run(x, w, 3, 3000, 2);
        std::printf("case2 %.1f tok/s best fixed %.1f | %s\n", o.tok_per_s, best_fixed(w, 3), x.summary().c_str());
        CHECK(o.hist[0] < o.hist[1] + o.hist[2] + o.hist[3]);
        CHECK(o.tok_per_s > 0.95 * best_fixed(w, 3));
    }
    // 3) confidence stop: acceptance = draw confidence; with the stop on, low-confidence draws end the draft early
    {
        common_spec_xbyte_cfg c2 = cfg; c2.conf = true;
        world w{ 14450, 1500, 800, 30, { 42, 50, 50, 50, 50, 50, 50, 50 }, 0.6, true };
        common_spec_xbyte x_on(c2), x_off(cfg);
        const sim_out on  = run(x_on,  w, 3, 4000, 3);
        const sim_out off = run(x_off, w, 3, 4000, 3);
        std::printf("case3 on %.1f off %.1f tok/s | %s\n", on.tok_per_s, off.tok_per_s, x_on.summary().c_str());
        CHECK(x_on.conf_stops > 0);
        CHECK(x_on.p_conf(2, 0.95f) > x_on.p_conf(2, 0.25f) + 0.3); // calibration learned
        CHECK(on.tok_per_s >= off.tok_per_s * 0.99);
    }
    // 4) discarded rounds: lookups on a row the round did not verify, a reused-draft round, and a missing accept
    {
        common_spec_xbyte x(cfg);
        uint64_t miss[8] = {}, bytes[8] = {}, look[8] = {};
        int64_t now = 0;
        int d = x.plan(2, now, miss, bytes, look);  // warm-up starts at the cap
        CHECK(d == 2);
        x.on_draft(1); x.on_accept(1, false);       // verified 2 rows
        look[3] = 5;                                // ... but row 3 saw lookups
        d = x.plan(2, now += 20000, miss, bytes, look);
        CHECK(x.dropped == 1 && x.valid == 0);
        x.begin();                                  // reused draft / request boundary: dropped silently
        d = x.plan(2, now += 20000, miss, bytes, look);
        CHECK(x.dropped == 1 && x.valid == 0);
        while (d == 0) {                            // a plain round is valid without any accept call
            const uint64_t v = x.valid;
            d = x.plan(2, now += 17000, miss, bytes, look);
            CHECK(x.valid == v + 1);
        }
        const uint64_t dr = x.dropped;              // a drafting round whose accept never came: dropped
        d = x.plan(2, now += 20000, miss, bytes, look);
        CHECK(x.dropped == dr + 1);
        if (d > 0) {                                // the drafter returned nothing (no accept call): valid, 1 row
            x.on_draft(0);
            const uint64_t v = x.valid;
            x.plan(2, now += 19000, miss, bytes, look);
            CHECK(x.valid == v + 1);
        }
        CHECK(x.plan(0, now += 17000, miss, bytes, look) == 0); // cap 0: always plain
    }
    // 5) no cache counters (nullptr): time-only fit still runs and picks within [0, cap]
    {
        common_spec_xbyte x(cfg);
        int64_t now = 0;
        for (int i = 0; i < 200; ++i) {
            const int d = x.plan(2, now, nullptr, nullptr, nullptr);
            CHECK(d >= 0 && d <= 2);
            if (d > 0) { x.on_draft(d); x.on_accept(d, false); }
            now += 17000 + 3000 * d;
        }
        CHECK(x.valid > 150);
    }
    // A first-head stop still pays the draft overhead, but verifies just the anchor and has no accept callback.
    {
        common_spec_xbyte x(cfg);
        CHECK(x.plan(3, 0, nullptr, nullptr, nullptr) == 3);
        x.on_draft(0);
        x.plan(3, 20000, nullptr, nullptr, nullptr);
        CHECK(x.valid == 1 && x.S[0][1] == 1 && x.S[0][2] == 0);
        CHECK(x.acc_d[1] == 0);
    }
    // A pessimistic early fit must not truncate the probes that measure deeper rows.
    {
        auto c = cfg;
        c.conf = true;
        c.explore = 1;
        common_spec_xbyte x(c);
        x.fit_ok = true;
        x.th[0] = 1;
        x.th[2] = 100;
        CHECK(x.plan(3, 0, nullptr, nullptr, nullptr) == 3);
        CHECK(x.conf_cap(1, 0.01f, 3) == 3);
        x.begin();
        x.valid = 12;
        x.explore_next = 3;
        CHECK(x.plan(3, 1, nullptr, nullptr, nullptr) == 3);
        CHECK(x.conf_cap(1, 0.01f, 3) == 3);
        CHECK(x.conf_cap(2, 0.01f, 1) == 2);
        x.begin();
        x.cfg.explore = 0;
        x.th[2] = 0;
        CHECK(x.plan(3, 2, nullptr, nullptr, nullptr) == 3);
        x.th[2] = 100;
        CHECK(x.conf_cap(1, 0.01f, 3) == 1);
    }
    // A split verify restarts row indices. Neither cost nor confidence estimates should learn from it.
    {
        common_spec_xbyte x(cfg);
        uint64_t counts[8] = {}, look[8] = {};
        x.plan(3, 0, counts, counts, look);
        x.conf_cap(1, 0.8f, 3);
        x.on_draft(3);
        x.on_accept(1, false);
        look[0] = look[1] = 112;
        x.plan(3, 20000, counts, counts, look);
        CHECK(x.dropped == 1 && x.valid == 0);
        CHECK(x.acc_d[1] == 0 && x.cb_d[8] == 0);
        x.on_draft(2);
        x.on_accept(2, false);
        x.begin();
        CHECK(x.acc_d[1] == 0);
    }
    // An accidental negative correlation with bytes should reduce to the time-only fit.
    {
        common_spec_xbyte x(cfg);
        uint64_t miss[8] = {}, bytes[8] = {}, look[8] = {};
        x.plan(0, 0, miss, bytes, look);
        look[0]++; miss[0] += 100; bytes[0] += 100u << 20;
        x.plan(0, 20000, miss, bytes, look);
        look[0]++; miss[0] += 200; bytes[0] += 200u << 20;
        x.plan(0, 30000, miss, bytes, look);
        CHECK(x.fit_ok && x.th[3] == 0);
        CHECK(std::fabs(x.t_pred(0, false) - x.y_sum/x.w_sum) < 1);
    }
    // A head threshold can stop every attempt before token one. Paying the draft overhead never helps here.
    {
        common_spec_xbyte x(cfg);
        int64_t now = 0;
        for (int i = 0; i < 256; ++i) {
            const int d = x.plan(3, now, nullptr, nullptr, nullptr);
            if (d > 0) {
                x.on_draft(0);
            }
            now += d ? 15000 : 10000;
        }
        CHECK(x.hist[0] > 200);
        CHECK(x.acc_d[1] == 0);
        CHECK(x.e_tok(3) < 1.2);
    }
    // Hysteresis applies to leaving the current depth, not to every pair of candidates during the search.
    {
        common_spec_xbyte x(cfg);
        x.cfg.hyst = 0.1;
        x.valid = 12;
        x.fit_ok = true;
        x.th[0] = 100;
        x.th[2] = 25;
        x.cur = 0;
        CHECK(x.plan(2, 0, nullptr, nullptr, nullptr) == 2);
        x.begin();
        x.cur = 1;
        CHECK(x.plan(2, 1, nullptr, nullptr, nullptr) == 1);
    }
    if (g_fail == 0) {
        std::printf("test-spec-xbyte: OK\n");
    }
    return g_fail == 0 ? 0 : 1;
}
