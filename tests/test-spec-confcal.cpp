// calibrated draft stop (common/speculative-confcal.h): parser, calibration, monotone threshold, cost slope
#include "speculative-confcal.h"
#include "speculative-dgate.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

// Simulated drafter: slot j confidence x_j (pre-draw, product form) while the true keep rate is truth(x).
// Rounds draft up to n_max slots, gate at the calibrator's threshold, accept slot j with prob truth(x_j) given j-1 accepted
// ... simplified to P(n_acc >= j) = truth(x_j), which is what the calibrator estimates.
static double run(common_spec_confcal & cc, double (*truth)(double), double slot_us, int rounds, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double tok_sum = 0;
    for (int r = 0; r < rounds; ++r) {
        float xs[8];
        int n = 0;
        double prod = 1.0;
        const float thr = cc.threshold();
        for (int j = 1; j <= 7; ++j) {
            const double qmax = 0.55 + 0.4 * u(rng);
            const double x = prod * qmax;
            if (j >= 2 && x < thr) {
                break;
            }
            xs[n++] = (float) x;
            prod *= qmax * (0.8 + 0.2 * u(rng));
        }
        int acc = 0;
        for (int j = 1; j <= n; ++j) {
            // slot j accepted only if all earlier were (nested events with P(acc>=j) = truth(x_j))
            if (j == 1) { if (u(rng) < truth(xs[0])) acc = 1; else break; }
            else {
                const double pc = truth(xs[j - 1]) / std::max(truth(xs[j - 2]), 1e-6);
                if (u(rng) < std::min(1.0, pc)) acc = j; else break;
            }
        }
        cc.observe(xs, n, acc, (int64_t) (20000.0 + slot_us * n));
        tok_sum += acc + 1;
    }
    return tok_sum / rounds;
}

static double truth_calibrated(double x) { return x; }
static double truth_overconfident(double x) { return x * x; } // drafter claims more than it delivers

int main() {
    common_spec_confcal_opts o;
    std::string err;
    CHECK(common_spec_confcal_parse(nullptr, o, err) && !o.enabled);
    CHECK(common_spec_confcal_parse("0", o, err) && !o.enabled);
    CHECK(common_spec_confcal_parse("off", o, err) && !o.enabled);
    CHECK(common_spec_confcal_parse("1", o, err) && o.enabled && o.c_fallback == 0.05f);
    CHECK(common_spec_confcal_parse("c=0.1,n0=4,explore=0,refresh=8", o, err) && o.enabled && o.explore == 0 && o.refresh == 8 && o.c_fallback == 0.1f);
    CHECK(!common_spec_confcal_parse("c=1.5", o, err) && !o.enabled);
    CHECK(!common_spec_confcal_parse("zzz=1", o, err));
    CHECK(!common_spec_confcal_parse("c", o, err));
    CHECK(!common_spec_confcal_parse("refresh=0", o, err));
    CHECK(common_spec_confcal_parse("timed=1", o, err) && o.timed);
    CHECK(common_spec_confcal_parse("1", o, err) && !o.timed);
    CHECK(!common_spec_confcal_parse("timed=2", o, err));
    // an untimed calibrator ignores wall times and keeps the fixed c
    {
        common_spec_confcal_opts ou; ou.enabled = true; ou.refresh = 1;
        common_spec_confcal cu(ou);
        float xu[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
        for (int i = 0; i < 60; ++i) { cu.observe(xu, 2, 1, 20000); cu.observe(xu, 6, 3, 40000); }
        CHECK(!cu.slope_measured());
    }

    // bins: (0.5, 1] = 0, (0.25, 0.5] = 1, tiny -> last
    CHECK(common_spec_confcal::bin_of(1.0f) == 0);
    CHECK(common_spec_confcal::bin_of(0.75f) == 0);
    CHECK(common_spec_confcal::bin_of(0.5f) == 1);
    CHECK(common_spec_confcal::bin_of(0.3f) == 1);
    CHECK(common_spec_confcal::bin_of(1e-9f) == common_spec_confcal::N_BINS - 1);
    CHECK(common_spec_confcal::bin_of(0.0f) == common_spec_confcal::N_BINS - 1);

    // prior only (no data): identity, need = c * 3 = 0.15; bin 2 (0.125, 0.25] has centre 0.177 >= 0.15, bin 3 does not -> x* = 0.125
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true;
        common_spec_confcal cc(oo);
        CHECK(cc.threshold() == 0.125f);
    }
    // parser edge cases
    CHECK(common_spec_confcal_parse(" c=0.1 , n0=4 ", o, err) && o.c_fallback == 0.1f && o.n0 == 4.0f);
    CHECK(common_spec_confcal_parse("  1 ", o, err) && o.enabled);
    CHECK(!common_spec_confcal_parse("explore=0.5", o, err));
    CHECK(!common_spec_confcal_parse("explore=2", o, err));
    CHECK(!common_spec_confcal_parse("explore=3", o, err));
    CHECK(common_spec_confcal_parse("explore=4", o, err));
    CHECK(!common_spec_confcal_parse("refresh=1.5", o, err));
    CHECK(!common_spec_confcal_parse("c=0x1p-4", o, err));
    CHECK(!common_spec_confcal_parse("c=+0.1", o, err));
    CHECK(!common_spec_confcal_parse("c=nan", o, err));
    CHECK(!common_spec_confcal_parse("c=inf", o, err));
    CHECK(!common_spec_confcal_parse("c=0", o, err));
    CHECK(!common_spec_confcal_parse("n0=-1", o, err));
    CHECK(!common_spec_confcal_parse("n0=0,explore=0", o, err)); // would wedge at its first guess
    CHECK(!common_spec_confcal_parse("n0=0,explore=8", o, err)); // an empty prior lets one lucky round decide a bin
    CHECK(!common_spec_confcal_parse("n0=1e-40,explore=0", o, err));
    CHECK(common_spec_confcal_parse("n0=1,explore=0", o, err) && o.enabled);
    // observe(): bad input is ignored or clamped, never crashes
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true;
        common_spec_confcal cc(oo);
        cc.observe(nullptr, 3, 1, 1000);
        CHECK(cc.rounds() == 0);
        float xs[3] = {0.9f, 0.8f, 0.7f};
        cc.observe(xs, 3, -4, 1000);  // negative accepted count clamps to 0
        cc.observe(xs, 3, 99, 1000);  // more than drafted clamps to 3
        CHECK(cc.rounds() == 2 && cc.etok() >= 1.0 && cc.etok() <= 4.0);
    }
    // a flat or negative cost slope is noise: keep the fallback c and report it
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true; oo.refresh = 1; oo.explore = 0;
        common_spec_confcal cc(oo);
        float xs[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
        for (int i = 0; i < 40; ++i) { cc.observe(xs, 2, 1, 30000); cc.observe(xs, 5, 2, 30000 - 500); } // deeper round is faster
        CHECK(!cc.slope_measured());
        CHECK(std::fabs(cc.cost_ratio() - 0.05) < 1e-6);
        // two adjacent depths are not enough for a slope (spread < 2)
        common_spec_confcal c2(oo);
        for (int i = 0; i < 40; ++i) { c2.observe(xs, 3, 1, 30000); c2.observe(xs, 4, 2, 31000); }
        CHECK(!c2.slope_measured());
    }
    // a lasting >3x latency shift (longer context) is followed after 8 rejected rounds, not frozen out
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true; oo.refresh = 1; oo.explore = 0;
        common_spec_confcal cc(oo);
        float xs[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
        for (int i = 0; i < 40; ++i) { cc.observe(xs, 2, 1, 20000); cc.observe(xs, 6, 3, 28000); }
        CHECK(cc.slope_measured());
        const double c_before = cc.cost_ratio();
        for (int i = 0; i < 200; ++i) { cc.observe(xs, 2, 1, 80000); cc.observe(xs, 6, 3, 112000); } // 4x slower everywhere
        CHECK(cc.slope_measured());
        // the slope relative to the round time stays about the same once both depths follow the shift
        CHECK(std::fabs(cc.cost_ratio() - c_before) < 0.5 * c_before);
    }
    // explore schedule: exactly every explore-th observed round halves x*
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true; oo.refresh = 1000; oo.explore = 4;
        common_spec_confcal cc(oo);
        float xs[2] = {0.9f, 0.9f};
        const float base = cc.threshold();
        std::vector<int> halved;
        for (int i = 1; i <= 12; ++i) {
            cc.observe(xs, 2, 1, 1000);
            if (cc.threshold() < base) halved.push_back(i);
        }
        CHECK((halved == std::vector<int>{4, 5, 6, 8, 9, 10, 12})); // a trigger opens a window of at most 16 reads and 2 more observed rounds
        // exploring ends after 16 gate reads even when no round is observed in between
        common_spec_confcal c3(oo);
        for (int i = 0; i < 4; ++i) c3.observe(xs, 2, 1, 1000);
        int low = 0;
        for (int i = 0; i < 100; ++i) low += c3.threshold() < base;
        CHECK(low == 16);
        // one read per round (depth 2): the window still closes after two rounds, not sixteen
        common_spec_confcal_opts o4 = oo; o4.explore = 32;
        common_spec_confcal c4(o4);
        const float base4 = c4.threshold();
        int n_low = 0;
        for (int i = 0; i < 96; ++i) { c4.observe(xs, 2, 1, 1000); n_low += c4.threshold() < base4; }
        CHECK(n_low == 7); // triggers at rounds 32, 64, 96: three low rounds each (the last is cut off), not 16
        // a costly drafter (c * E[tok] > 1) must not switch drafting off: the bar is capped below one token
        common_spec_confcal_opts oh; oh.enabled = true; oh.timed = true; oh.refresh = 1; oh.explore = 0;
        common_spec_confcal ch(oh);
        float xh[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        for (int i = 0; i < 300; ++i) { for (int n = 1; n <= 7; ++n) ch.observe(xh, n, n, 10000 + 5000 * n); }
        CHECK(ch.threshold() < 0.999f);
        // a large fixed c: bar capped at 0.5, which the prior of the top bin (0.707) clears
        common_spec_confcal_opts ol; ol.enabled = true; ol.c_fallback = 0.3f;
        CHECK(common_spec_confcal(ol).threshold() < 0.999f);
        // a running exploration window is not cancelled by rounds that do not trigger one
        common_spec_confcal_opts ow; ow.enabled = true; ow.refresh = 1000; ow.explore = 4;
        common_spec_confcal cw(ow);
        float xw[2] = {0.9f, 0.9f};
        const float bw = cw.threshold();
        for (int i = 0; i < 4; ++i) cw.observe(xw, 2, 1, 1000);   // trigger on the 4th
        cw.observe(xw, 2, 1, 1000);                                 // two more peers observe before anyone reads
        cw.observe(xw, 2, 1, 1000);
        CHECK(cw.threshold() < bw);
    }
    // calibrated drafter: threshold stays near the cost point, p monotone
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true; oo.explore = 0;
        common_spec_confcal cc(oo);
        run(cc, truth_calibrated, 1000.0, 40000, 1);
        for (int b = 1; b < common_spec_confcal::N_BINS; ++b) {
            CHECK(cc.calibrated(b) <= cc.calibrated(b - 1) + 1e-6f); // non-decreasing in x
        }
        CHECK(cc.threshold() < 0.6f);
        CHECK(cc.slope_measured());
        // measured slope 1000 us per slot over ~ (20000 + 1000n): c about 0.04-0.05
        CHECK(cc.cost_ratio() > 0.02 && cc.cost_ratio() < 0.09);
    }
    // over-confident drafter (true keep rate x^2): learned threshold must be higher than for the calibrated one
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true; oo.explore = 8;
        common_spec_confcal ca(oo), cb(oo);
        run(ca, truth_calibrated, 1500.0, 60000, 2);
        run(cb, truth_overconfident, 1500.0, 60000, 2);
        CHECK(cb.threshold() > ca.threshold());
        // bin 0 keep rate near its true value (x in (0.5,1], x^2 about 0.6)
        CHECK(cb.calibrated(0) < 0.85f && cb.calibrated(0) > 0.3f);
    }
    // threshold is bounded below 1 and exploring halves it
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true; oo.explore = 1; oo.refresh = 1; oo.n0 = 0.0f;
        common_spec_confcal cc(oo);
        float xs[3] = {0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 400; ++i) cc.observe(xs, 3, 0, 30000); // never accepted: nothing pays
        CHECK(cc.threshold() <= 0.25f + 1e-6f); // exploring a closed gate reads a quarter of x*
        oo.explore = 0;
        common_spec_confcal c2(oo);
        for (int i = 0; i < 400; ++i) c2.observe(xs, 3, 0, 30000);
        CHECK(c2.threshold() > 0.9f && c2.threshold() < 1.0f);
    }
    // degenerate input is ignored
    {
        common_spec_confcal_opts oo; oo.enabled = true; oo.timed = true;
        common_spec_confcal cc(oo);
        float xs[1] = {0.5f};
        cc.observe(xs, 0, 0, 1000);
        CHECK(cc.rounds() == 0);
    }

    // DGATE composition: the logger feeds x_j on the gate's product mode (kept: prod q_i(d_i), top1: prod max q_i)
    for (int top1 = 0; top1 <= 1; ++top1) {
        common_spec_confcal_opts oo; oo.enabled = true; oo.refresh = 1; oo.explore = 0;
        common_spec_confcal cc(oo);
        common_spec_dgate_logger lg;
        lg.init(1, &cc, top1 != 0);
        CHECK(lg.enabled);
        for (int i = 0; i < 100; ++i) {
            // (qmax, qkept) per slot: x_2 = 0.3 * 0.9 = 0.27 (bin 1) on kept, 0.9 * 0.9 = 0.81 (bin 0) on top1
            lg.set_pending(0, {{0.9f, 0.3f}, {0.9f, 0.3f}});
            lg.on_accept(0, 2, 2, 0);
        }
        CHECK(cc.rounds() == 100);
        if (top1) {
            CHECK(cc.calibrated(0) > 0.9f && cc.calibrated(1) < 0.4f);
        } else {
            CHECK(cc.calibrated(1) > 0.9f);
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "test-spec-confcal: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-spec-confcal: OK\n");
    return 0;
}
