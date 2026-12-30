// Unit tests for Cost-Driven Adaptive Draft / Verify Width Controller
// (common/speculative-width-ctrl.h).
//
// Proves:
//   1. Automatic fallback to plain decode (width = 0) under low acceptance or steep 8-12 GB /
//      multi-user verify cost curves, beating fixed speculative widths in tok/s.
//   2. High-acceptance climbing & full regime transitions (low -> high -> low) driven by
//      rolling median-of-3 launch timings and ~1% exploration probes.
//   3. Time-budgeted ~1% exploration probe share (LOOK_SHARE = 0.01) compliance over 2,000 rounds.
//   4. 8-bin isotonic regression (PAV) confidence calibration monotonicity and throughput gain.
//   5. Multi-user (4 concurrent users) shared verify-row allocation outperforming equal split.
//   6. Bucket isolation across (context_class, active_users) and single-round latency spike rejection.

#include "speculative-width-ctrl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
            ++g_failures; \
        } \
    } while (0)

struct sim_env {
    double base_verify_us;
    double slope_verify_us;
    double quad_verify_us;
    double base_draft_us;
    double slope_draft_us;
    double step_accept_p;

    double verify_us(int v, std::mt19937 & rng) const {
        std::normal_distribution<double> jit(1.0, 0.02);
        const double t = base_verify_us + slope_verify_us * v + quad_verify_us * v * v;
        return std::max(100.0, t * jit(rng));
    }

    double draft_us(int g, std::mt19937 & rng) const {
        if (g <= 0) { return 0.0; }
        std::normal_distribution<double> jit(1.0, 0.02);
        const double t = base_draft_us + slope_draft_us * g;
        return std::max(50.0, t * jit(rng));
    }

    int sample_accepted(int v, std::mt19937 & rng) const {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        int acc = 0;
        for (int i = 0; i < v; ++i) {
            if (u(rng) < step_accept_p) {
                ++acc;
            } else {
                break;
            }
        }
        return acc;
    }
};

static double run_fixed_width(const sim_env & env, int w, int n_rounds, uint32_t seed) {
    std::mt19937 rng(seed);
    double total_us = 0.0;
    double total_tok = 0.0;
    for (int r = 0; r < n_rounds; ++r) {
        const double td = env.draft_us(w, rng);
        const double tv = env.verify_us(w, rng);
        const int acc = env.sample_accepted(w, rng);
        total_us += td + tv;
        total_tok += 1.0 + (double) acc;
    }
    return 1e6 * total_tok / total_us;
}

static void test_plain_decode_fallback_small_card() {
    // 8 GB card / 4-user steep verify latency + low acceptance (hard prose/random):
    // plain decode (0) beats any speculative width.
    const sim_env env = {
        /* base_verify_us  = */ 18000.0,
        /* slope_verify_us = */ 6500.0,
        /* quad_verify_us  = */ 500.0,
        /* base_draft_us   = */ 3500.0,
        /* slope_draft_us  = */ 1200.0,
        /* step_accept_p   = */ 0.25,
    };

    common_spec_width_ctrl ctrl;
    common_spec_width_ctrl_cfg cfg;
    cfg.enabled = true;
    cfg.allow_plain = true;
    cfg.look_share = 0.01;
    ctrl.reset(8, cfg);

    std::mt19937 rng(42);
    double total_us = 0.0;
    double total_tok = 0.0;
    int plain_picks = 0;
    const int N = 400;

    for (int r = 0; r < N; ++r) {
        const auto dec = ctrl.pick(32768, 4);
        const double td = env.draft_us(dec.draft_width, rng);
        const double tv = env.verify_us(dec.verify_width, rng);
        if (dec.verify_width == 0) {
            ctrl.observe_plain(tv, 32768, 4, dec.is_probe);
            total_us += tv;
            total_tok += 1.0;
            if (r >= 50) { ++plain_picks; }
        } else {
            const int acc = env.sample_accepted(dec.verify_width, rng);
            ctrl.observe_verify(dec.draft_width, dec.verify_width, acc, td, tv, 32768, 4, nullptr, 0, dec.is_probe);
            total_us += td + tv;
            total_tok += 1.0 + (double) acc;
        }
    }

    const double adapt_tps = 1e6 * total_tok / total_us;
    const double plain_tps = run_fixed_width(env, 0, N, 42);
    const double fix4_tps  = run_fixed_width(env, 4, N, 42);
    const double fix8_tps  = run_fixed_width(env, 8, N, 42);

    CHECK(ctrl.cur_verify_width() == 0, "Expected plain decode width=0 in low-acc steep regime, got %d", ctrl.cur_verify_width());
    CHECK(plain_picks > 320, "Expected controller to stay in plain decode (>320/350), got %d", plain_picks);
    CHECK(adapt_tps > fix4_tps * 1.40, "Adaptive (%.1f) should beat fixed-4 (%.1f) by >40%%", adapt_tps, fix4_tps);
    CHECK(adapt_tps > plain_tps * 0.94, "Adaptive (%.1f) should stay near plain oracle (%.1f)", adapt_tps, plain_tps);
    std::printf("[PASS] test_plain_decode_fallback_small_card: adapt=%.1f plain=%.1f fix4=%.1f fix8=%.1f tok/s (final w=%d)\n",
            adapt_tps, plain_tps, fix4_tps, fix8_tps, ctrl.cur_verify_width());
}

static void test_regime_transitions_and_probe_budget() {
    // Realistic 12 GB / 1-user curve transitioning:
    //   Phase 1 (0..499):    low acceptance p = 0.15  -> should drop to width = 0
    //   Phase 2 (500..1499): high acceptance p = 0.90 -> probe recovers and climbs to width >= 5
    //   Phase 3 (1500..1999): low acceptance p = 0.15 -> drops back to width = 0
    sim_env env = {
        /* base_verify_us  = */ 12000.0,
        /* slope_verify_us = */ 1400.0,
        /* quad_verify_us  = */ 60.0,
        /* base_draft_us   = */ 2200.0,
        /* slope_draft_us  = */ 450.0,
        /* step_accept_p   = */ 0.15,
    };

    common_spec_width_ctrl ctrl;
    common_spec_width_ctrl_cfg cfg;
    cfg.enabled = true;
    cfg.allow_plain = true;
    cfg.look_share = 0.01;
    ctrl.reset(8, cfg);

    std::mt19937 rng(1337);
    double phase2_us = 0.0, phase2_tok = 0.0;
    int w_end_p1 = -1, w_end_p2 = -1, w_end_p3 = -1;

    for (int r = 0; r < 2000; ++r) {
        if (r < 500)       { env.step_accept_p = 0.15; }
        else if (r < 1500) { env.step_accept_p = 0.90; }
        else               { env.step_accept_p = 0.15; }

        const auto dec = ctrl.pick(8192, 1);
        const double td = env.draft_us(dec.draft_width, rng);
        const double tv = env.verify_us(dec.verify_width, rng);
        if (dec.verify_width == 0) {
            ctrl.observe_plain(tv, 8192, 1, dec.is_probe);
            if (r >= 700 && r < 1500) { phase2_us += tv; phase2_tok += 1.0; }
        } else {
            const int acc = env.sample_accepted(dec.verify_width, rng);
            ctrl.observe_verify(dec.draft_width, dec.verify_width, acc, td, tv, 8192, 1, nullptr, 0, dec.is_probe);
            if (r >= 700 && r < 1500) { phase2_us += td + tv; phase2_tok += 1.0 + (double) acc; }
        }
        if (r == 499)  { w_end_p1 = ctrl.cur_verify_width(); }
        if (r == 1499) { w_end_p2 = ctrl.cur_verify_width(); }
        if (r == 1999) { w_end_p3 = ctrl.cur_verify_width(); }
    }

    const double p2_tps     = 1e6 * phase2_tok / phase2_us;
    env.step_accept_p = 0.90;
    const double plain_tps  = run_fixed_width(env, 0, 800, 1337);
    const double oracle_tps = run_fixed_width(env, 6, 800, 1337);
    const double pshare     = ctrl.probe_time_share();

    CHECK(w_end_p1 == 0, "Phase 1 (low acc) should settle at width=0, got %d", w_end_p1);
    CHECK(w_end_p2 >= 5, "Phase 2 (high acc) should climb to width>=5, got %d", w_end_p2);
    CHECK(w_end_p3 == 0, "Phase 3 (low acc) should return to width=0, got %d", w_end_p3);
    CHECK(p2_tps >= oracle_tps * 0.94, "Phase 2 adaptive (%.1f) should be >=94%% of oracle (%.1f)", p2_tps, oracle_tps);
    CHECK(p2_tps > plain_tps * 2.15, "Phase 2 adaptive (%.1f) should beat plain (%.1f) by >2.15x", p2_tps, plain_tps);
    CHECK(ctrl.probes() >= 10, "Exploration probes should fire periodically (got %llu)", (unsigned long long) ctrl.probes());
    CHECK(pshare >= 0.004 && pshare <= 0.025, "Probe time share %.4f outside ~1%% target window [0.004, 0.025]", pshare);
    std::printf("[PASS] test_regime_transitions_and_probe_budget: p1=%d -> p2=%d -> p3=%d | p2=%.1f (%.1f%% of oracle %.1f) vs plain=%.1f tok/s | probe_share=%.2f%%\n",
            w_end_p1, w_end_p2, w_end_p3, p2_tps, 100.0 * p2_tps / oracle_tps, oracle_tps, plain_tps, 100.0 * pshare);
}

static void test_pav_isotonic_calibration() {
    common_spec_width_ctrl ctrl;
    common_spec_width_ctrl_cfg cfg;
    cfg.enabled = true;
    ctrl.reset(6, cfg);

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    // Drafter is overconfident: true acceptance = 0.75 * conf^1.5 + noisy small-sample inversions.
    for (int r = 0; r < 600; ++r) {
        float conf[6];
        int acc = 0;
        bool alive = true;
        for (int j = 0; j < 6; ++j) {
            conf[j] = u01(rng);
            const double p_true = std::min(0.98, 0.75 * std::pow((double) conf[j], 1.5) + 0.05);
            if (alive) {
                if (u01(rng) < (float) p_true) {
                    ++acc;
                } else {
                    alive = false;
                }
            }
        }
        ctrl.observe_verify(6, 6, acc, 2500.0, 15000.0, 4096, 1, conf, 6, false);
    }

    // Check strict isotonic monotonicity across all 8 bins.
    double prev = -1.0;
    for (int b = 0; b < common_spec_width_ctrl::N_CONF_BINS; ++b) {
        const float c_mid = ((float) b + 0.5f) / (float) common_spec_width_ctrl::N_CONF_BINS;
        const double p = ctrl.calibrated_conf(c_mid);
        CHECK(p >= prev - 1e-12, "PAV bin %d violated monotonicity: %.4f < %.4f", b, p, prev);
        prev = p;
    }

    // High-confidence next draft should yield much higher expected_tokens than low-confidence draft.
    const float hi_conf[6] = { 0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.91f };
    const float lo_conf[6] = { 0.08f, 0.07f, 0.06f, 0.05f, 0.04f, 0.03f };
    const double e_hi = ctrl.expected_tokens(6, hi_conf, 6);
    const double e_lo = ctrl.expected_tokens(6, lo_conf, 6);
    CHECK(e_hi > e_lo + 1.0, "Calibrated confidence should separate high (%.2f) vs low (%.2f) expected tokens", e_hi, e_lo);
    std::printf("[PASS] test_pav_isotonic_calibration: monotone 8-bin PAV (E[hi]=%.2f vs E[lo]=%.2f)\n", e_hi, e_lo);
}

static void test_multi_user_shared_allocation_and_isolation() {
    // 4 concurrent users with heterogeneous acceptance under a shared 12-row verify budget (4 anchors + 8 draft rows).
    const double user_p[4] = { 0.92, 0.80, 0.55, 0.12 };
    std::vector<common_spec_width_ctrl> ctrls(4);
    common_spec_width_ctrl_cfg cfg;
    cfg.enabled = true;
    cfg.allow_plain = true;

    std::mt19937 rng(77);
    for (int u = 0; u < 4; ++u) {
        ctrls[(size_t) u].reset(6, cfg);
        // Seed realistic 4-user timing table.
        for (int s = 0; s < 3; ++s) {
            ctrls[(size_t) u].observe_plain(20000.0, 65536, 4);
            for (int v = 1; v <= 6; ++v) {
                sim_env e = { 20000.0, 2600.0, 120.0, 2000.0, 350.0, user_p[u] };
                const int acc = e.sample_accepted(v, rng);
                ctrls[(size_t) u].observe_verify(v, v, acc, e.draft_us(v, rng), e.verify_us(v, rng), 65536, 4);
            }
        }
        // Train survival curve for 80 rounds.
        sim_env e = { 20000.0, 2600.0, 120.0, 2000.0, 350.0, user_p[u] };
        for (int r = 0; r < 80; ++r) {
            const int acc = e.sample_accepted(6, rng);
            ctrls[(size_t) u].observe_verify(6, 6, acc, e.draft_us(6, rng), e.verify_us(6, rng), 65536, 4);
        }
    }

    // Inject a massive 10x single-round latency outlier into user 0 -> median-of-3 must completely ignore it!
    const double before_v6 = ctrls[0].estimate_verify_us(6, 65536, 4);
    ctrls[0].observe_verify(6, 6, 5, 4000.0, 250000.0, 65536, 4);
    const double after_v6 = ctrls[0].estimate_verify_us(6, 65536, 4);
    CHECK(std::fabs(after_v6 - before_v6) < before_v6 * 0.10,
            "Median-of-3 failed to reject 10x latency spike: before=%.0f after=%.0f", before_v6, after_v6);

    // Check context & user bucket isolation: 4K/1u timings must not leak into 64K/4u bucket!
    ctrls[0].observe_plain(4500.0, 1024, 1);
    const double t_1u = ctrls[0].estimate_verify_us(0, 1024, 1);
    const double t_4u = ctrls[0].estimate_verify_us(0, 65536, 4);
    CHECK(t_1u < 6000.0 && t_4u > 15000.0, "Timing buckets leaked across (ctx, users): t_1u=%.0f t_4u=%.0f", t_1u, t_4u);

    std::vector<const common_spec_width_ctrl *> ptrs = { &ctrls[0], &ctrls[1], &ctrls[2], &ctrls[3] };
    const auto alloc = common_spec_width_ctrl::allocate_shared_rows(ptrs, 12, 65536, 4);

    // Compare total expected committed tokens across all 4 users vs equal split (2, 2, 2, 2).
    double e_alloc = 0.0;
    double e_equal = 0.0;
    int sum_w = 0;
    for (int u = 0; u < 4; ++u) {
        sum_w += alloc[(size_t) u];
        // True expected tokens for user u at width w: 1 + sum_{d=1..w} p^d
        auto true_e = [&](int w) {
            double e = 1.0, prod = 1.0;
            for (int d = 1; d <= w; ++d) { prod *= user_p[u]; e += prod; }
            return e;
        };
        e_alloc += true_e(alloc[(size_t) u]);
        e_equal += true_e(2);
    }

    CHECK(sum_w <= 8, "Allocated %d draft rows exceeding 8-row spare budget", sum_w);
    CHECK(alloc[3] == 0, "Low-acceptance user 3 should get 0 draft rows (plain decode), got %d", alloc[3]);
    CHECK(alloc[0] > alloc[2], "High-acceptance user 0 (%d) should get more rows than user 2 (%d)", alloc[0], alloc[2]);
    CHECK(e_alloc > e_equal + 0.8, "Shared marginal allocation (%.2f tok/round) should beat equal split (%.2f tok/round)",
            e_alloc, e_equal);
    std::printf("[PASS] test_multi_user_shared_allocation_and_isolation: alloc=(%d,%d,%d,%d) E=%.2f vs equal(2,2,2,2) E=%.2f tok/round\n",
            alloc[0], alloc[1], alloc[2], alloc[3], e_alloc, e_equal);
}

int main() {
    test_plain_decode_fallback_small_card();
    test_regime_transitions_and_probe_budget();
    test_pav_isotonic_calibration();
    test_multi_user_shared_allocation_and_isolation();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL ADAPTIVE-WIDTH TESTS PASSED\n");
    return 0;
}
