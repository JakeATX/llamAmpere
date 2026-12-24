// KL@10 / EAR@10 / full-vocabulary EAR of the KL-divergence scorer (tools/perplexity/kld-topk.h) on hand-made
// distributions with known answers. Exit 0 = pass.
#include "kld-topk.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static int g_fail = 0;

static void expect(const char * what, double got, double want, double tol = 1e-6) {
    const bool ok = std::fabs(got - want) <= tol;
    std::printf("%-52s got %.9f want %.9f %s\n", what, got, want, ok ? "ok" : "FAIL");
    g_fail += ok ? 0 : 1;
}

static void expect_true(const char * what, bool ok) {
    std::printf("%-52s %s\n", what, ok ? "ok" : "FAIL");
    g_fail += ok ? 0 : 1;
}

static std::vector<double> to_logp(const std::vector<double> & p) {
    std::vector<double> lp(p.size());
    for (size_t i = 0; i < p.size(); ++i) {
        lp[i] = p[i] > 0.0 ? std::log(p[i]) : -INFINITY;
    }
    return lp;
}

static double full_kl_ref(const std::vector<double> & lp, const std::vector<double> & lq) {
    double kl = 0.0;
    for (size_t i = 0; i < lp.size(); ++i) {
        if (lp[i] == -INFINITY || lp[i] == lq[i]) continue;
        const double p = std::exp(lp[i]);
        const double q_lp = (lq[i] == -INFINITY) ? kld_topk::LUMPED_KL_MIN_LOGQ : lq[i];
        kl += p * (lp[i] - q_lp);
    }
    return kl;
}

struct metrics { double kl10, ear10, ear; std::vector<int> top; };

// p, q: probabilities over the same vocabulary (need not sum to 1 for q: the scorer works from log-probs).
static metrics score(const std::vector<double> & p, const std::vector<double> & q) {
    kld_topk::top_k top{};
    double ear = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        top.push((int) i, (float) std::log(p[i]));
        ear += kld_topk::accept((float) std::log(p[i]), (float) std::log(q[i]));
    }
    float lq[kld_topk::K] = {};
    for (int k = 0; k < top.n; ++k) {
        lq[k] = (float) std::log(q[top.id[k]]);
    }
    const kld_topk::result r = kld_topk::over(top.lp, lq, top.n);
    metrics m{r.kl, r.ear, ear, {}};
    for (int k = 0; k < top.n; ++k) {
        m.top.push_back(top.id[k]);
    }
    return m;
}

int main() {
    // 1. identical distributions: KL@10 = 0, EAR@10 = EAR = 1
    {
        std::vector<double> p = {0.4, 0.3, 0.2, 0.1};
        const metrics m = score(p, p);
        expect("identical: KL@10", m.kl10, 0.0);
        expect("identical: EAR@10", m.ear10, 1.0);
        expect("identical: EAR", m.ear, 1.0);
    }
    // 2. two tokens, p = (0.5, 0.5), q = (0.9, 0.1): KL = 0.5 ln(25/9), EAR = 0.5 + 0.1 = 0.6 (fewer than 10 tokens)
    {
        const metrics m = score({0.5, 0.5}, {0.9, 0.1});
        expect("two-token: KL@10", m.kl10, 0.5*std::log(25.0/9.0));
        expect("two-token: EAR@10", m.ear10, 0.6);
        expect("two-token: EAR", m.ear, 0.6);
    }
    // 3. renormalization: p = 10 x 0.09 + 2 x 0.05, q = 10 x 0.045 + 2 x 0.275. Inside p's top 10 both are uniform after
    //    renormalizing, so KL@10 = 0 and EAR@10 = 1, while the full EAR = 10 x 0.045 + 2 x 0.05 = 0.55.
    {
        std::vector<double> p(12, 0.09), q(12, 0.045);
        p[3] = p[7] = 0.05;
        q[3] = q[7] = 0.275;
        const metrics m = score(p, q);
        expect("renorm: KL@10", m.kl10, 0.0);
        expect("renorm: EAR@10", m.ear10, 1.0);
        expect("renorm: EAR", m.ear, 0.55);
        bool skip = true;
        for (int id : m.top) skip = skip && id != 3 && id != 7;
        expect("renorm: top-10 excludes ids 3 and 7", skip ? 1 : 0, 1);
    }
    // 4. a reordered top 10: p over 11 tokens = (0.2, 0.1 x 7, 0.04, 0.03, 0.03); q swaps tokens 0 and 1. Top 10 of p =
    //    ids 0..9 (the 0.03 tie keeps id 9), mass 0.97 on both sides. KL@10 = (0.2 ln 2 + 0.1 ln 0.5) / 0.97 = 0.1 ln 2 / 0.97;
    //    EAR@10 = (0.1 + 0.1 + 0.6 + 0.04 + 0.03) / 0.97 = 0.87 / 0.97; full EAR = 0.87 + 0.03 = 0.90 (TV = 0.1).
    {
        std::vector<double> p = {0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.04, 0.03, 0.03};
        std::vector<double> q = p;
        q[0] = 0.1; q[1] = 0.2;
        const metrics m = score(p, q);
        expect("swap: KL@10", m.kl10, 0.1*std::log(2.0)/0.97);
        expect("swap: EAR@10", m.ear10, 0.87/0.97);
        expect("swap: EAR", m.ear, 0.90);
        expect("swap: top-10 = ids 0..9", m.top.size() == 10 && m.top.back() == 9 ? 1 : 0, 1);
    }
    // 5. ties: 12 equal tokens keep ids 0..9 in order; a later larger value goes first
    {
        std::vector<double> p(12, 1.0/13.0);
        p[11] = 2.0/13.0;
        const metrics m = score(p, p);
        const std::vector<int> want = {11, 0, 1, 2, 3, 4, 5, 6, 7, 8};
        expect("ties: top-10 order", m.top == want ? 1 : 0, 1);
    }
    // 6. disjoint support inside the top 10 cannot happen with q > 0, but a far-off q gives EAR close to 0 and a large KL
    {
        std::vector<double> p(20, 0.0), q(20, 0.0);
        for (int i = 0; i < 20; ++i) {
            p[i] = i < 10 ? 0.0999 : 0.0001;
            q[i] = i < 10 ? 1e-9 : 0.1 - 1e-9;
        }
        const metrics m = score(p, q);
        expect("far: EAR (= 10 x 1e-9 + 10 x 1e-4)", m.ear, 10*1e-9 + 10*1e-4, 1e-8);
        expect("far: EAR@10 (q uniform after renorm)", m.ear10, 1.0, 1e-6);
    }
    // 7. AGREE@10: same top 10 in another order = 1; q's top 10 shares 6 of p's = 0.6; fewer than K tokens counts over K
    {
        kld_topk::top_k a, b, c, d;
        for (int i = 0; i < 30; ++i) {
            a.push(i, (float) -i);            // top 10 = 0..9
            b.push(i, (float) (i < 10 ? i : -100 - i)); // top 10 = 0..9, reversed order
            c.push(i, (float) (i < 6 || (i >= 20 && i < 24) ? 0 : -i)); // 0..5 and 20..23
        }
        for (int i = 0; i < 5; ++i) {
            d.push(i, (float) -i);
        }
        expect("agree: same set, other order", kld_topk::agree(a, b), 1.0);
        expect("agree: 6 of 10 shared", kld_topk::agree(a, c), 0.6);
        expect("agree: 5-token list vs top 10", kld_topk::agree(d, a), 0.5);
    }
    // 8. Sampler-aware EAR cutoff swap example: top_k=3, temp=1.0, top_p=1.0, min_p=0.0
    //    p = (0.40, 0.25, 0.15, 0.12, 0.08) -> top-3 renorm = (0.50, 0.3125, 0.1875) on {0,1,2}
    //    q = (0.40, 0.25, 0.09, 0.18, 0.08) -> top-3 renorm = (40/83, 25/83, 18/83) on {0,1,3}
    //    sampler_ear = 40/83 + 25/83 = 65/83 ~= 0.783132530
    {
        const double lp[5] = { std::log(0.40), std::log(0.25), std::log(0.15), std::log(0.12), std::log(0.08) };
        const double lq[5] = { std::log(0.40), std::log(0.25), std::log(0.09), std::log(0.18), std::log(0.08) };
        kld_topk::sampler_params sp;
        sp.top_k = 3; sp.temp = 1.0; sp.top_p = 1.0; sp.min_p = 0.0;
        const auto dp = kld_topk::apply_sampler(lp, 5, sp);
        const auto dq = kld_topk::apply_sampler(lq, 5, sp);
        expect("sampler_ear: top_k=3 cutoff swap", kld_topk::sampler_ear(dp, dq), 65.0 / 83.0, 1e-6);
        expect("sampler_ear: identical = 1", kld_topk::sampler_ear(dp, dp), 1.0, 1e-6);
    }
    // 9. Sampler-aware EAR with top_p and min_p filtering
    {
        const double lp[4] = { std::log(0.80), std::log(0.16), std::log(0.03), std::log(0.01) };
        kld_topk::sampler_params sp;
        sp.top_k = 20; sp.temp = 1.0; sp.top_p = 0.95; sp.min_p = 0.0;
        const auto dp = kld_topk::apply_sampler(lp, 4, sp);
        expect("sampler top_p=0.95 keeps 2 tokens", dp.n, 2.0, 1e-9);
        expect("sampler top_p=0.95 renorm p0", dp.p[0], 0.80 / 0.96, 1e-6);

        sp.top_p = 1.0; sp.min_p = 0.10; // thresh = 0.08 -> keeps 0.80 and 0.16
        const auto dm = kld_topk::apply_sampler(lp, 4, sp);
        expect("sampler min_p=0.10 keeps 2 tokens", dm.n, 2.0, 1e-9);
    }
    // 10. EAR@50 via top_k_n<50>
    {
        kld_topk::top_k_n<50> t50;
        std::vector<double> lp(60), lq(60);
        for (int i = 0; i < 60; ++i) {
            lp[i] = -0.1 * i;
            lq[i] = -0.1 * i;
            t50.push(i, (float) lp[i]);
        }
        float lq50[50];
        for (int k = 0; k < t50.n; ++k) lq50[k] = (float) lq[t50.id[k]];
        const auto r50 = kld_topk::over(t50.lp, lq50, t50.n);
        expect("EAR@50 identical = 1", r50.ear, 1.0, 1e-6);
        expect("KL@50 identical = 0", r50.kl, 0.0, 1e-6);
    }
    // 11. Tail-lumped mass-clipped KL: exact zero when p == q (both p_tail == 0 and p_tail > 0)
    {
        std::vector<double> p(200, 0.0);
        double sum = 0.0;
        for (int i = 0; i < 200; ++i) {
            p[i] = std::exp(-0.04 * i);
            sum += p[i];
        }
        for (double & x : p) x /= sum;
        const auto lp = to_logp(p);
        const auto mk = kld_topk::compute_mass_kl(lp.data(), lp.data(), 200);
        expect_true("mass_kl identical: kl_top20 == 0.0 exact",  mk.kl_top20 == 0.0);
        expect_true("mass_kl identical: kl_top100 == 0.0 exact", mk.kl_top100 == 0.0);
        expect_true("mass_kl identical: kl_p95 == 0.0 exact",    mk.kl_p95 == 0.0);
        expect_true("mass_kl identical: kl_p99 == 0.0 exact",    mk.kl_p99 == 0.0);
        expect_true("lumped_kl_over identical 10-tok == 0.0",    kld_topk::lumped_kl_over(lp.data(), lp.data(), 10) == 0.0);
        const auto lp_small = to_logp({0.5, 0.3, 0.2});
        expect_true("lumped_kl_over identical p_tail==0 == 0.0", kld_topk::lumped_kl_over(lp_small.data(), lp_small.data(), 3) == 0.0);
    }
    // 12. Tail-leakage penalty: proportional inside top-10 (renorm KL@10 = 0), mass leaks to tail
    {
        std::vector<double> p(12, 0.09), q(12, 0.045);
        p[3] = p[7] = 0.05;
        q[3] = q[7] = 0.275;
        const auto lp = to_logp(p);
        const auto lq = to_logp(q);
        // Pick the 10 high-probability ids (everything except 3 and 7)
        double hlp[10], hlq[10];
        int m = 0;
        for (int i = 0; i < 12; ++i) {
            if (i == 3 || i == 7) continue;
            hlp[m] = lp[i];
            hlq[m] = lq[i];
            ++m;
        }
        const double want_lumped = 0.9 * std::log(2.0) + 0.1 * std::log(0.1 / 0.55);
        expect("tail-leakage: lumped_kl_over(top-10)", kld_topk::lumped_kl_over(hlp, hlq, 10), want_lumped, 1e-12);
        expect_true("tail-leakage: strictly positive penalty", kld_topk::lumped_kl_over(hlp, hlq, 10) > 0.45);
        // Full 12 tokens: top20/top100 cover all 12, p95 covers 11 (sum 0.95), p99 covers 12
        const double kl_full = full_kl_ref(lp, lq);
        expect("tail-leakage: kl_top20 == kl_full", kld_topk::kl_top20(lp.data(), lq.data(), 12), kl_full, 1e-12);
        expect("tail-leakage: kl_p95 <= kl_p99", kld_topk::kl_p95(lp.data(), lq.data(), 12) <= kld_topk::kl_p99(lp.data(), lq.data(), 12) + 1e-12 ? 1.0 : 0.0, 1.0);
    }
    // 13. Degenerate p_tail == 0 with explicit tail (even when q_tail == 0 or q_tail > 0)
    {
        const auto lp = to_logp({0.6, 0.4});
        const auto lq = to_logp({0.3, 0.7});
        const double want = 0.6 * std::log(2.0) + 0.4 * std::log(4.0 / 7.0);
        expect("explicit p_tail=0, q_tail=0", kld_topk::lumped_kl_over(lp.data(), lq.data(), 2, true, 0.0, 0.0), want, 1e-12);
        expect("explicit p_tail=0, q_tail=0.25 (no NaN)", kld_topk::lumped_kl_over(lp.data(), lq.data(), 2, true, 0.0, 0.25), want, 1e-12);
        // Implicit tiny tail accuracy vs explicit complement tail
        const auto lp_t = to_logp({0.999999, 0.000001});
        const auto lq_t = to_logp({0.99, 0.01});
        const double got_imp = kld_topk::lumped_kl_over(lp_t.data(), lq_t.data(), 1);
        const double got_exp = kld_topk::lumped_kl_over(lp_t.data(), lq_t.data(), 1, true, 1e-6, 1e-2);
        expect("implicit vs explicit small tail", got_imp, got_exp, 1e-10);
    }
    // 14. log(0) clamping: q=0 on support or q_tail=0 with p_tail>0 stays finite and positive; p=0 contributes 0
    {
        const auto lp = to_logp({0.5, 0.0, 0.5});
        const auto lq = to_logp({0.5, 0.5, 0.0});
        const double got_head = kld_topk::lumped_kl_over(lp.data(), lq.data(), 2);
        expect_true("log(0) clamp: q_tail=0 finite positive", std::isfinite(got_head) && got_head > 300.0);
        const double got_all = kld_topk::lumped_kl_over(lp.data(), lq.data(), 3);
        expect_true("log(0) clamp: q[i]=0 finite positive", std::isfinite(got_all) && got_all > 300.0);
        const double got_exact_want = 0.5 * (std::log(0.5) - kld_topk::LUMPED_KL_MIN_LOGQ);
        expect("log(0) clamp: exact value matches floor", got_all, got_exact_want, 1e-9);
    }
    // 15. Data-processing inequality monotonicity across peaked, heavy-tail, flat (>100 slow path), and tied dists
    {
        auto check_dpi = [](const char * label, const std::vector<double> & p, const std::vector<double> & q) {
            const auto lp = to_logp(p);
            const auto lq = to_logp(q);
            const int n = (int) p.size();
            const auto mk = kld_topk::compute_mass_kl(lp.data(), lq.data(), n);
            const double kf = full_kl_ref(lp, lq);
            const double tol = 1e-12;
            const bool ok_top = (mk.kl_top20 >= 0.0) && (mk.kl_top20 <= mk.kl_top100 + tol) && (mk.kl_top100 <= kf + tol);
            const bool ok_nuc = (mk.kl_p95   >= 0.0) && (mk.kl_p95   <= mk.kl_p99   + tol) && (mk.kl_p99   <= kf + tol);
            const bool ok_fn  = std::fabs(mk.kl_top20  - kld_topk::kl_topk_lumped(lp.data(), lq.data(), n, 20))    <= 1e-12 &&
                                std::fabs(mk.kl_top100 - kld_topk::kl_topk_lumped(lp.data(), lq.data(), n, 100))   <= 1e-12 &&
                                std::fabs(mk.kl_p95    - kld_topk::kl_nucleus_lumped(lp.data(), lq.data(), n, 0.95)) <= 1e-12 &&
                                std::fabs(mk.kl_p99    - kld_topk::kl_nucleus_lumped(lp.data(), lq.data(), n, 0.99)) <= 1e-12;
            expect_true(label, ok_top && ok_nuc && ok_fn);
        };
        // Peaked (fast path, n=200)
        {
            std::vector<double> p(200), q(200);
            double sp = 0.0, sq = 0.0;
            for (int i = 0; i < 200; ++i) {
                p[i] = std::exp(-0.15 * i);
                q[i] = std::exp(-0.12 * ((i + 3) % 200));
                sp += p[i]; sq += q[i];
            }
            for (int i = 0; i < 200; ++i) { p[i] /= sp; q[i] /= sq; }
            check_dpi("DPI peaked fast-path (n=200)", p, q);
        }
        // Flat (slow path: top-100 mass = 0.25 < 0.99, n=400)
        {
            std::vector<double> p(400, 1.0 / 400.0), q(400, 0.0);
            double sq = 0.0;
            for (int i = 0; i < 400; ++i) { q[i] = 1.0 + 0.01 * (i % 17); sq += q[i]; }
            for (int i = 0; i < 400; ++i) { q[i] /= sq; }
            check_dpi("DPI flat slow-path (n=400)", p, q);
            // Verify exact single-token perturbation in slow-path nucleus (p95 keeps 380, p99 keeps 396)
            std::vector<double> p2(400, 1.0 / 400.0), q2(400, 1.0 / 400.0);
            // Perturb indices 390 and 391 (outside p95=380, inside p99=396)
            q2[390] = 0.004;
            q2[391] = 0.001;
            const auto mk2 = kld_topk::compute_mass_kl(to_logp(p2).data(), to_logp(q2).data(), 400);
            const double p_t95 = 20.0 / 400.0;
            const double q_t95 = 18.0 / 400.0 + 0.005;
            const double want95 = p_t95 * std::log(p_t95 / q_t95);
            expect("slow-path p95 lumps tail perturbation", mk2.kl_p95, want95, 1e-12);
            const double p_t99 = 4.0 / 400.0;
            const double want99 = (1.0 / 400.0) * (std::log(0.0025 / 0.004) + std::log(0.0025 / 0.001)) + p_t99 * std::log(1.0);
            expect("slow-path p99 resolves indices 390,391", mk2.kl_p99, want99, 1e-12);
        }
        // Tied probabilities across top-20 / top-100 boundaries (n=150)
        {
            std::vector<double> p(150, 0.005), q(150, 0.005);
            double sp = 0.0, sq = 0.0;
            for (int i = 0; i < 150; ++i) {
                p[i] = (i < 30) ? 0.02 : 0.003;
                q[i] = (i % 2 == 0) ? p[i] * 1.3 : p[i] * 0.7;
                sp += p[i]; sq += q[i];
            }
            for (int i = 0; i < 150; ++i) { p[i] /= sp; q[i] /= sq; }
            check_dpi("DPI tied boundary (n=150)", p, q);
        }
        // Short vocab (n=7 < 20)
        {
            check_dpi("DPI short vocab (n=7 < 20)", {0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.02}, {0.3, 0.3, 0.1, 0.15, 0.05, 0.05, 0.05});
        }
    }
    // 16. Nucleus edge cases: single-token nucleus (p0 = 0.995) with tail leakage
    {
        std::vector<double> p(50, 0.005 / 49.0), q(50, 0.40 / 49.0);
        p[0] = 0.995;
        q[0] = 0.60;
        const auto lp = to_logp(p);
        const auto lq = to_logp(q);
        const double want = 0.995 * std::log(0.995 / 0.60) + 0.005 * std::log(0.005 / 0.40);
        expect("nucleus single-token p95 penalizes tail", kld_topk::kl_p95(lp.data(), lq.data(), 50), want, 1e-12);
        expect("nucleus single-token p99 penalizes tail", kld_topk::kl_p99(lp.data(), lq.data(), 50), want, 1e-12);
    }
    // 17. Non-finite guards (NaN / +inf anywhere, including tail beyond top-100; null/empty)
    {
        std::vector<double> lp(120, -std::log(120.0)), lq(120, -std::log(120.0));
        lp[119] = std::numeric_limits<double>::quiet_NaN();
        const auto mk_nan = kld_topk::compute_mass_kl(lp.data(), lq.data(), 120);
        expect_true("non-finite guard: NaN in base tail -> NaN",
                    std::isnan(mk_nan.kl_top20) && std::isnan(mk_nan.kl_top100) && std::isnan(mk_nan.kl_p95) && std::isnan(mk_nan.kl_p99));
        lp[119] = -std::log(120.0);
        lq[119] = INFINITY;
        expect_true("non-finite guard: +inf in q tail -> NaN", std::isnan(kld_topk::kl_top20(lp.data(), lq.data(), 120)));
        lq[119] = -std::log(120.0);
        expect_true("non-finite guard: bad explicit tail -> NaN",
                    std::isnan(kld_topk::lumped_kl_over(lp.data(), lq.data(), 5, true, -0.1, 0.1)));
        expect_true("non-finite guard: bad target_mass -> NaN",
                    std::isnan(kld_topk::kl_nucleus_lumped(lp.data(), lq.data(), 120, 1.5)));
        expect_true("empty/null guard returns 0.0",
                    kld_topk::lumped_kl_over(nullptr, nullptr, 0) == 0.0 && kld_topk::kl_top20(nullptr, nullptr, 0) == 0.0);
    }
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
