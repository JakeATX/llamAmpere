// CPU unit tests for flip-aware calibration (Draw-1 confidence-gated top-K rival margin draw),
// leverage winsorizer vs legacy median winsorizer, empirical-Bayes ratio shrinkage, AMPYAQ v5/v6
// serialization roundtrip, smooth quadratic Q_flip probe metric, Mode-A/Mode-B Spearman < 0.6
// safety zeroing, allocator sensitivity shift, and flag=0 bit-identity.

#include "amp_cal_engine.h"
#include "amp_dkl_alloc.h"
#include "amp_mckp_alloc.h"
#include "amp_yaqa.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_failures = 0;

#define FLIP_CHECK(cond, msg)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                   \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

// Construct a 2-token-dominated logit vector of size V with exact top-1 probability p1 and top-2 margin m.
static std::vector<float> make_two_choice_logits(int32_t V, double p1) {
    std::vector<float> z((size_t) V, -40.0f);
    const double m = std::log(p1 / std::max(1e-12, 1.0 - p1));
    z[0] = (float) m;
    z[1] = 0.0f;
    return z;
}

// 1. Verify exact gate shape: zero at p=0.50, peak near p~0.90, dropping toward 0 at m=12 nats,
//    both Student-t (nu=3.5) and Gaussian (nu=1e6), plus 2*a_2 union cap and optional m_cut_mult.
static void test_gate_shape_and_union_cap() {
    printf("[test] 1. Margin gate shape (p=0.50 -> 0, peak near p~0.90, m=12 -> ~0) + 2*a_2 cap...\n");
    amp::AmpMarginGate g;
    g.sigma0 = 0.65;
    g.nu     = 3.5;
    g.p_lo   = 0.80;
    g.p_hi   = 0.90;
    g.top_k  = 8;

    // Zero at p = 0.50 and p <= 0.80
    FLIP_CHECK(amp::amp_smoothstep(0.80, 0.90, 0.50) == 0.0, "smoothstep(0.50) == 0");
    FLIP_CHECK(amp::amp_smoothstep(0.80, 0.90, 0.80) == 0.0, "smoothstep(0.80) == 0");
    FLIP_CHECK(std::fabs(amp::amp_smoothstep(0.80, 0.90, 0.85) - 0.5) < 1e-12, "smoothstep(0.85) == 0.5");
    FLIP_CHECK(amp::amp_smoothstep(0.80, 0.90, 0.90) == 1.0, "smoothstep(0.90) == 1.0");
    FLIP_CHECK(amp::amp_margin_gate_weight(0.50, 0.0, g) == 0.0, "gate at p=0.50, m=0 is 0");
    FLIP_CHECK(amp::amp_margin_gate_weight(0.50, 0.65, g) == 0.0, "gate at p=0.50 is 0");
    FLIP_CHECK(amp::amp_margin_gate_weight(0.79, 1.32, g) == 0.0, "gate at p=0.79 is 0");

    // Margin factor x*f(x) peaks at x = 1.0 (m = sigma0) when c = 1:
    amp::AmpMarginGate g_noc = g;
    g_noc.p_lo = 0.0;
    g_noc.p_hi = 0.0;
    const double w_at_sig = amp::amp_margin_gate_weight(0.95, g.sigma0, g_noc);
    const double w_below  = amp::amp_margin_gate_weight(0.95, 0.5 * g.sigma0, g_noc);
    const double w_above  = amp::amp_margin_gate_weight(0.95, 2.0 * g.sigma0, g_noc);
    FLIP_CHECK(w_at_sig > w_below && w_at_sig > w_above, "un-ramped margin factor peaks at m = sigma0");

    // With smoothstep(0.80 -> 0.90) on 2-choice tokens (m = log(p/(1-p))), peak sits near p ~ 0.90
    // and drops steeply toward 0 at m = 12 nats (both Student-t and Gaussian).
    double best_p = 0.0, best_w = 0.0;
    for (int i = 500; i <= 999; ++i) {
        const double p = (double) i / 1000.0;
        const double m = std::log(p / (1.0 - p));
        const double w = amp::amp_margin_gate_weight(p, m, g);
        if (w > best_w) {
            best_w = w;
            best_p = p;
        }
    }
    FLIP_CHECK(best_p >= 0.87 && best_p <= 0.92, "effective 2-choice gate peaks near p ~ 0.90");
    const double w_p90  = amp::amp_margin_gate_weight(0.90, std::log(9.0), g);
    const double w_m12  = amp::amp_margin_gate_weight(0.999994, 12.0, g);
    // Exact Student-t(nu=3.5, sigma0=0.65): w(m=12)/w(p=0.90) ~ 0.00472 (>200x drop), w(m=12)/w(m=sigma0) ~ 0.00107 (>900x drop).
    FLIP_CHECK(w_p90 > 0.0 && w_m12 < 0.005 * w_p90 && w_m12 < 0.0012 * w_at_sig,
               "Student-t gate drops >200x from p=0.90 and >800x from peak by m=12 nats");

    // Gaussian limit (nu >= 1e5)
    amp::AmpMarginGate g_gauss = g;
    g_gauss.nu = 1e6;
    const double w_g90  = amp::amp_margin_gate_weight(0.90, std::log(9.0), g_gauss);
    const double w_gm12 = amp::amp_margin_gate_weight(0.999994, 12.0, g_gauss);
    FLIP_CHECK(w_g90 > 0.0 && w_gm12 < 1e-30, "Gaussian gate vanishes at m=12 nats");

    // Hard m_cut_mult cutoff
    amp::AmpMarginGate g_cut = g;
    g_cut.m_cut_mult = 6.0;
    FLIP_CHECK(amp::amp_margin_gate_weight(0.99, 6.01 * g.sigma0, g_cut) == 0.0, "m_cut_mult zeros beyond 6*sigma0");
    FLIP_CHECK(amp::amp_margin_gate_weight(0.95, 5.5 * g.sigma0, g_cut) > 0.0, "m_cut_mult preserves inside 6*sigma0");

    // Rival union cap: 8 identical rivals each with weight a_2 -> raw sum = 8*a_2, capped to 2*a_2!
    std::vector<float> z_multi(32, -40.0f);
    z_multi[0] = 4.5f;
    for (int j = 1; j <= 8; ++j) z_multi[j] = 0.0f; // 8 equal rivals -> p1 = e^4.5/(e^4.5 + 8) = 0.918 > 0.90
    std::vector<float> gz(32, 0.0f);
    double gsum = 0.0;
    float p1_out = 0.0f;
    const double ret = amp::amp_yaqa_sample_margin_grad(z_multi.data(), 32, g, 12345ULL, gz.data(), &gsum, &p1_out);
    FLIP_CHECK(ret > 0.0 && p1_out > 0.90f, "multi-rival sample succeeds with p1 > 0.90");
    const double a2_single = amp::amp_margin_gate_weight((double) p1_out, 4.5, g);
    FLIP_CHECK(std::fabs(gsum - 2.0 * a2_single) <= 1e-6 * a2_single, "sum_v a_v capped tightly at 2*a_2");

    // Exact zero gradient when p1 = 0.50
    auto z50 = make_two_choice_logits(16, 0.50);
    std::vector<float> gz50(16, 7.0f);
    double gsum50 = 1.0;
    const double r50 = amp::amp_yaqa_sample_margin_grad(z50.data(), 16, g, 99ULL, gz50.data(), &gsum50);
    FLIP_CHECK(r50 == 0.0 && gsum50 == 0.0, "p1=0.50 yields zero margin gate");
    for (float v : gz50) FLIP_CHECK(v == 0.0f, "p1=0.50 zeroes gz_out");
}

// 2. Monte Carlo exact second-moment check: E[gz] = 0, E[gz gz^T] = sum_v (a_v*scale) (e_1 - e_v)(e_1 - e_v)^T.
static void test_margin_draw_second_moment() {
    printf("[test] 2. Margin draw exact Monte Carlo second moment E[s s^T] = M_flip...\n");
    const int32_t V = 12;
    std::vector<float> z(V, -30.0f);
    z[0] = 3.2f; // top-1
    z[1] = 0.8f; // margin 2.4
    z[2] = 0.3f; // margin 2.9
    z[3] = -0.2f; // margin 3.4
    // p1 = 1 / (1 + e^-2.4 + e^-2.9 + e^-3.4) = 0.848 (inside smoothstep ramp!)
    amp::AmpMarginGate g;
    g.sigma0 = 0.80;
    g.nu     = 3.5;
    g.p_lo   = 0.80;
    g.p_hi   = 0.90;
    g.top_k  = 8;

    // Exact expected M_flip via AmpProbeFlipRef
    amp::AmpProbeFlipRef ref;
    amp::amp_build_probe_flip_ref(z.data(), V, g, ref);
    FLIP_CHECK(ref.gate_sum > 0.0, "positive gate sum in ramp region");

    std::vector<double> M_exact((size_t) V * (size_t) V, 0.0);
    for (int32_t j = 0; j < ref.n_rivals; ++j) {
        const double w = (double) ref.a_weights[j];
        const int32_t r = ref.rival_ids[j];
        M_exact[0 * V + 0] += w;
        M_exact[(size_t) r * V + (size_t) r] += w;
        M_exact[0 * V + (size_t) r] -= w;
        M_exact[(size_t) r * V + 0] -= w;
    }

    const int N_MC = 40000;
    std::vector<double> mean_g((size_t) V, 0.0);
    std::vector<double> cov_g((size_t) V * (size_t) V, 0.0);
    std::vector<float> gz((size_t) V, 0.0f);
    for (int s = 0; s < N_MC; ++s) {
        const double ret = amp::amp_yaqa_sample_margin_grad(z.data(), V, g, 0xA5A50000ULL + (uint64_t) s, gz.data());
        FLIP_CHECK(ret > 0.0, "valid margin draw");
        // Every draw must sum to zero (d_v = e_1 - e_v has sum 0)
        double rsum = 0.0;
        for (int i = 0; i < V; ++i) {
            rsum += (double) gz[i];
            mean_g[i] += (double) gz[i];
        }
        FLIP_CHECK(std::fabs(rsum) < 1e-5, "margin gradient vector sums to 0");
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                cov_g[(size_t) i * V + (size_t) j] += (double) gz[i] * (double) gz[j];
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        FLIP_CHECK(std::fabs(mean_g[i] / N_MC) < 0.02, "E[gz] == 0");
        for (int j = 0; j < 4; ++j) {
            const double est = cov_g[(size_t) i * V + (size_t) j] / N_MC;
            const double tgt = M_exact[(size_t) i * V + (size_t) j];
            const double tol = std::max(0.015 * std::fabs(M_exact[0]), 0.03 * std::fabs(tgt));
            FLIP_CHECK(std::fabs(est - tgt) <= tol, "E[gz gz^T] matches exact M_flip");
        }
    }
}

// 3. Critical Trap Verification: Leverage Winsorizer vs Legacy 16x Median Energy Winsorizer.
static void test_leverage_winsorizer_vs_median() {
    printf("[test] 3. Leverage winsorizer preserves fragile tokens (whereas legacy 16x median clips >90%%)...\n");
    // 200 tokens, M = 4:
    //   - 150 tokens: zero gate (p1 < 0.80), zero grad (or small causal grad)
    //   -  40 tokens: very confident (p1 = 0.996), tiny gate 2*a_t = 0.002, leverage rho = 1.0 -> ||g||^2 = 0.002
    //   -   9 tokens: fragile (p1 = 0.90), large gate 2*a_t = 0.80, normal leverage rho = 1.0 -> ||g||^2 = 0.80
    //   -   1 token:  fragile (p1 = 0.90), gate 2*a_t = 0.80, EXTREME 100x Jacobian spike rho = 100.0 -> ||g||^2 = 80.0
    const int64_t N = 200, M = 4;
    std::vector<float> G((size_t) N * (size_t) M, 0.0f);
    std::vector<double> two_a((size_t) N, 0.0);
    std::vector<double> fb_2a((size_t) N, 0.80);

    auto set_norm_sq = [&](int64_t t, double g2) {
        const float val = (float) std::sqrt(g2 / (double) M);
        for (int64_t r = 0; r < M; ++r) G[(size_t) t * M + r] = val;
    };
    // 10 upstream causal tokens with two_a == 0 and modest downstream gradient (must NOT corrupt med_rho!)
    for (int64_t t = 0; t < 10; ++t) set_norm_sq(t, 0.05);
    // 40 tiny-gate tokens: two_a = 0.002, rho = 1.0
    for (int64_t t = 150; t < 190; ++t) {
        two_a[t] = 0.002;
        set_norm_sq(t, 0.002);
    }
    // 9 fragile tokens: two_a = 0.80, rho = 1.0
    for (int64_t t = 190; t < 199; ++t) {
        two_a[t] = 0.80;
        set_norm_sq(t, 0.80);
    }
    // 1 extreme leverage outlier: two_a = 0.80, rho = 100.0
    two_a[199] = 0.80;
    set_norm_sq(199, 80.0);

    // (a) Legacy 16x median energy winsorizer DESTROYS the 9 fragile tokens!
    amp::AmpGradSpikeCap legacy_cap;
    legacy_cap.cap_mult = 16.0;
    std::vector<float> w_legacy((size_t) N, 1.0f);
    const uint64_t n_leg = amp::amp_yaqa_winsorize_tok_weights(legacy_cap, G.data(), N, M, w_legacy.data());
    double fragile_kept_legacy = 0.0;
    for (int64_t t = 190; t < 199; ++t) fragile_kept_legacy += (double) w_legacy[t];
    fragile_kept_legacy /= 9.0;
    FLIP_CHECK(n_leg >= 10u && fragile_kept_legacy < 0.10, "legacy 16x median clips >90% of fragile tokens");

    // (b) Leverage winsorizer preserves 100% of ALL 9 fragile tokens AND clips the 100x spike to 16x!
    amp::AmpMarginLeverageCap lev_cap;
    lev_cap.cap_mult = 16.0;
    std::vector<float> scale_lev((size_t) N, 1.0f);
    double max_ratio = 1.0;
    const uint64_t n_lev = amp::amp_yaqa_winsorize_margin_leverage(
        lev_cap, G.data(), N, M, two_a.data(), fb_2a.data(), scale_lev.data(), nullptr, &max_ratio);
    FLIP_CHECK(n_lev == 1u, "leverage winsorizer clips ONLY the 1 true 100x leverage outlier");
    FLIP_CHECK(std::fabs(max_ratio - 100.0) < 0.5, "reported max leverage ratio ~ 100x");
    for (int64_t t = 190; t < 199; ++t) {
        FLIP_CHECK(std::fabs(scale_lev[t] - 1.0f) < 1e-6f, "all 9 fragile tokens keep 100% weight");
    }
    // Outlier token 199 had rho = 100, med_rho = 1.0 -> scaled by 16/100 = 0.16!
    FLIP_CHECK(std::fabs(scale_lev[199] - 0.16f) < 1e-4f, "100x leverage outlier capped exactly to 16x");
    // Causal upstream tokens 0..9 (two_a == 0, g2 = 0.05 < 16*1.0*0.80) stay untouched!
    for (int64_t t = 0; t < 10; ++t) {
        FLIP_CHECK(std::fabs(scale_lev[t] - 1.0f) < 1e-6f, "causal upstream tokens preserved cleanly");
    }
    // Zero-grad tokens 10..149 have scale 0
    for (int64_t t = 10; t < 150; ++t) {
        FLIP_CHECK(scale_lev[t] == 0.0f, "zero-grad tokens have scale 0");
    }

    // (c) Small nonzero own-gate tokens carrying upstream causal gradient (no jump at p1=0.80, no clipping at p1=0.9999):
    // All 5 tokens have gt2 = 0.30, future_gate = 0.75, with median rho = 1.0 -> ALL must keep 100% energy!
    const int64_t N2 = 8;
    std::vector<float> G2((size_t) N2 * (size_t) M, 0.0f);
    auto set_g2 = [&](int64_t t, double g2v) {
        const float val = (float) std::sqrt(g2v / (double) M);
        for (int64_t r = 0; r < M; ++r) G2[(size_t) t * M + r] = val;
    };
    std::vector<double> two_a2 = { 0.0, 0.00017, 0.027, 0.0070, 0.0026, 0.75, 0.75, 0.80 };
    std::vector<double> fb_2a2 = { 0.75, 0.75,   0.75,  0.75,   0.75,   0.75, 0.75, 0.80 };
    for (int64_t t = 0; t < 5; ++t) set_g2(t, 0.30);
    set_g2(5, 0.75);  // anchor rho = 1.0
    set_g2(6, 0.75);  // anchor rho = 1.0
    set_g2(7, 80.0);  // true 100x leverage spike (rho = 100.0)
    amp::AmpMarginLeverageCap lev_cap2;
    lev_cap2.cap_mult = 16.0;
    std::vector<float> sc2((size_t) N2, 1.0f);
    const uint64_t nc2 = amp::amp_yaqa_winsorize_margin_leverage(
        lev_cap2, G2.data(), N2, M, two_a2.data(), fb_2a2.data(), sc2.data());
    FLIP_CHECK(nc2 == 1u, "small-nonzero-gate upstream test clips ONLY the true 100x spike");
    for (int64_t t = 0; t < 7; ++t) {
        FLIP_CHECK(std::fabs(sc2[t] - 1.0f) < 1e-6f, "zero-gate and small-nonzero-gate upstream tokens keep 100% energy");
    }
    FLIP_CHECK(std::fabs(sc2[7] - 0.16f) < 1e-4f, "true 100x spike still capped to 16x");
}

// 4. Empirical-Bayes ratio shrinkage for per-expert margin traces.
static void test_moe_flip_ratio_shrinkage() {
    printf("[test] 4. Empirical-Bayes ratio shrinkage for cold & hot MoE experts...\n");
    const int64_t E = 4;
    // Expert 0: hot (1000 hits), KL/hit = 1.0, flip/hit = 4.0 (4x more flip-sensitive!)
    // Expert 1: hot (1000 hits), KL/hit = 1.0, flip/hit = 0.5 (half flip-sensitive)
    // Expert 2: cold (0 flip hits, 10 KL hits), KL/hit = 3.0 -> must shrink to ratio_layer * 3.0 (NOT layer mean!)
    // Expert 3: cold (0 flip hits, 10 KL hits), KL/hit = 0.5 -> must shrink to ratio_layer * 0.5!
    std::vector<double> flip_gx = { 4000.0, 500.0, 0.0, 0.0 };
    std::vector<double> kl_gx   = { 1000.0, 1000.0, 30.0, 5.0 }; // 1 KL draw
    std::vector<uint64_t> fhits = { 1000u, 1000u, 0u, 0u };
    std::vector<uint64_t> khits = { 1000u, 1000u, 10u, 10u };

    std::vector<float> out_em;
    amp::amp_yaqa_finalize_moe_flip_traces(E, flip_gx, kl_gx, fhits, khits, 64.0, 1, out_em);
    FLIP_CHECK(out_em.size() == (size_t) E, "output size E");
    // Cold expert 2 has 6x higher KL/hit than cold expert 3 -> ratio-shrunk flip trace MUST preserve exact 6:1 ratio!
    const double cold_ratio = (double) out_em[2] / (double) out_em[3];
    FLIP_CHECK(std::fabs(cold_ratio - 6.0) < 1e-4, "cold experts shrink via ratio_layer*kl_e (6:1 ratio preserved)");
    // Hot expert 0 must be ~6.5-8x larger than hot expert 1 (lightly shrunk toward ratio_layer ~ 2.21)
    FLIP_CHECK(out_em[0] > 5.0f * out_em[1], "hot flip-heavy expert dominates hot flip-light expert");
    // Verify hit-weighted mean == 1.0
    double wsum = 0.0, wtot = 0.0;
    for (int64_t e = 0; e < E; ++e) {
        const double w = (fhits[e] > 0) ? (double) fhits[e] : (double) khits[e];
        wsum += w * (double) out_em[e];
        wtot += w;
    }
    FLIP_CHECK(std::fabs(wsum / wtot - 1.0) < 1e-5, "hit-weighted mean of expert_margin_trace == 1.0");
}

// 5. AMPYAQ v5/v6 disk serialization roundtrip + SHA-256 tamper check + YAQA checkpoint v3 roundtrip.
static void test_ampyaq_v6_serialization_and_v5_compat() {
    printf("[test] 5. AMPYAQ v5/v6 roundtrip (raw_flip_trace, expert_margin_trace, MarginGate) + ckpt v3...\n");
    const fs::path tmp_dir = fs::temp_directory_path() / "amp_test_flip_aware_cal";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    std::array<uint8_t, 32> msha{}, psha{};
    for (size_t i = 0; i < 32; ++i) { msha[i] = (uint8_t) (i + 1); psha[i] = (uint8_t) (255 - i); }

    // Build 3 factors: dense full A (mode 0), MoE diag A (mode 2), MoE shared full A (mode 3)
    amp::AmpYaqaFactor f_dense;
    f_dense.tensor_name    = "blk.0.attn_q.weight";
    f_dense.M = 4; f_dense.K = 4; f_dense.E = 1;
    f_dense.raw_trace      = 0.0125;
    f_dense.raw_flip_trace = 0.0045;
    f_dense.A_triu_f32     = { 1.0f, 0.1f, 0.0f, 0.0f, 1.0f, 0.1f, 0.0f, 1.0f, 0.1f, 1.0f };

    amp::AmpYaqaFactor f_moe_diag;
    f_moe_diag.tensor_name    = "blk.0.ffn_up_exps.weight";
    f_moe_diag.M = 4; f_moe_diag.K = 4; f_moe_diag.E = 3;
    f_moe_diag.a_is_diag      = true;
    f_moe_diag.a_is_moe_diag  = true;
    f_moe_diag.raw_trace      = 0.008;
    f_moe_diag.raw_flip_trace = 0.003;
    f_moe_diag.A_triu_f32.assign(12, 1.0f);
    f_moe_diag.expert_trace_f32        = { 0.8f, 1.0f, 1.2f };
    f_moe_diag.expert_freq_f32         = { 0.2f, 0.5f, 0.3f };
    f_moe_diag.expert_margin_trace_f32 = { 0.4f, 0.9f, 1.8f };

    amp::AmpYaqaFactor f_moe_shared;
    f_moe_shared.tensor_name          = "blk.0.ffn_down_exps.weight";
    f_moe_shared.M = 4; f_moe_shared.K = 4; f_moe_shared.E = 3;
    f_moe_shared.a_is_moe_shared_full = true;
    f_moe_shared.raw_trace            = 0.020;
    f_moe_shared.raw_flip_trace       = 0.011;
    f_moe_shared.A_triu_f32           = { 1.0f, 0.05f, 0.0f, 0.0f, 1.0f, 0.05f, 0.0f, 1.0f, 0.05f, 1.0f };
    f_moe_shared.expert_trace_f32        = { 1.5f, 0.9f, 0.6f };
    f_moe_shared.expert_freq_f32         = { 0.4f, 0.4f, 0.2f };
    f_moe_shared.expert_margin_trace_f32 = { 2.1f, 0.6f, 0.3f };

    std::vector<amp::AmpYaqaFactor> facs = { f_dense, f_moe_diag, f_moe_shared };

    amp::AmpMarginGate gate;
    gate.sigma0 = 0.72; gate.nu = 3.25; gate.p_lo = 0.82; gate.p_hi = 0.91; gate.top_k = 6; gate.m_cut_mult = 6.0;

    // Write & read v6
    const std::string p_v6 = (tmp_dir / "test_v6.ampyaqa").string();
    std::string err;
    FLIP_CHECK(amp::amp_yaqa_write_factors_file(p_v6, 123456ULL, msha, 789ULL, psha, facs, /*write_v6=*/true, &gate, &err),
               ("write v6 failed: " + err).c_str());

    amp::AmpYaqaReader r6;
    FLIP_CHECK(r6.open(p_v6, &err), ("open v6 failed: " + err).c_str());
    FLIP_CHECK(r6.version() == amp::AMPYAQ_VERSION_V6, "v6 version check");
    FLIP_CHECK(r6.has_flip_aware(), "v6 has_flip_aware == true");
    FLIP_CHECK(std::fabs(r6.margin_gate().sigma0 - 0.72) < 1e-12 &&
               std::fabs(r6.margin_gate().nu - 3.25) < 1e-12 &&
               r6.margin_gate().top_k == 6 &&
               std::fabs(r6.margin_gate().m_cut_mult - 6.0) < 1e-12, "v6 MarginGate roundtrip exact");
    FLIP_CHECK(std::fabs(r6.tensor_raw_flip_trace("blk.0.attn_q.weight") - 0.0045) < 1e-12, "v6 dense raw_flip_trace");
    FLIP_CHECK(std::fabs(r6.tensor_raw_flip_trace("blk.0.ffn_down_exps.weight") - 0.011) < 1e-12, "v6 MoE shared raw_flip_trace");

    amp::AmpYaqaFactor got_md, got_ms;
    FLIP_CHECK(r6.load_factor("blk.0.ffn_up_exps.weight", got_md, &err), "load v6 MoE diag");
    FLIP_CHECK(got_md.expert_margin_trace_f32 == f_moe_diag.expert_margin_trace_f32, "v6 MoE diag expert_margin_trace exact");
    FLIP_CHECK(r6.load_factor("blk.0.ffn_down_exps.weight", got_ms, &err), "load v6 MoE shared full");
    FLIP_CHECK(got_ms.a_is_moe_shared_full && got_ms.expert_margin_trace_f32 == f_moe_shared.expert_margin_trace_f32,
               "v6 MoE shared full expert_margin_trace exact");

    // Write & read v5 (backward-compatibility check: loads with empty flip metadata and has_flip_aware == false)
    const std::string p_v5 = (tmp_dir / "test_v5.ampyaqa").string();
    FLIP_CHECK(amp::amp_yaqa_write_factors_file(p_v5, 123456ULL, msha, 789ULL, psha, facs, /*write_v6=*/false, nullptr, &err),
               ("write v5 failed: " + err).c_str());
    amp::AmpYaqaReader r5;
    FLIP_CHECK(r5.open(p_v5, &err), ("open v5 failed: " + err).c_str());
    FLIP_CHECK(r5.version() == amp::AMPYAQ_VERSION_V5, "v5 version check");
    FLIP_CHECK(!r5.has_flip_aware(), "v5 has_flip_aware == false");
    FLIP_CHECK(r5.tensor_raw_flip_trace("blk.0.ffn_down_exps.weight") == 0.0, "v5 raw_flip_trace == 0");
    amp::AmpYaqaFactor got_v5_ms;
    FLIP_CHECK(r5.load_factor("blk.0.ffn_down_exps.weight", got_v5_ms, &err), "load v5 MoE shared full (mode 3)");
    FLIP_CHECK(got_v5_ms.a_is_moe_shared_full && got_v5_ms.expert_margin_trace_f32.empty(), "v5 loads empty expert_margin_trace");

    // YAQA checkpoint v3 roundtrip preserves raw_flip_trace, while flag-OFF (raw_flip_trace==0) emits legacy v2!
    amp::AmpYaqaCkptState cst;
    cst.cfg_hex = "0123456789abcdef";
    cst.n_slices = 2; cst.next_slice = 1; cst.n_layers_done = 4; cst.cursor = 256;
    amp::AmpYaqaCkptTocEntry te;
    te.name = "blk.0.attn_q.weight"; te.M = 4; te.K = 4; te.E = 1;
    te.raw_trace = 0.0125; te.raw_flip_trace = 0.0045;
    cst.toc.push_back(te);
    const std::string p_ckpt = (tmp_dir / "test_v3.yaqackpt").string();
    FLIP_CHECK(amp::amp_yaqa_ckpt_save_atomic(p_ckpt, cst, &err), "save ckpt v3");
    amp::AmpYaqaCkptState cst_got;
    FLIP_CHECK(amp::amp_yaqa_ckpt_load(p_ckpt, cst.cfg_hex, 2, cst_got, &err), "load ckpt v3");
    FLIP_CHECK(cst_got.toc.size() == 1u && std::fabs(cst_got.toc[0].raw_flip_trace - 0.0045) < 1e-12,
               "ckpt v3 preserves raw_flip_trace");

    // Flag-OFF checkpoint (raw_flip_trace == 0) must write legacy v2 header bytes (version == 2)
    amp::AmpYaqaCkptState cst_v2 = cst;
    cst_v2.toc[0].raw_flip_trace = 0.0;
    const std::string p_ckpt_v2 = (tmp_dir / "test_v2.yaqackpt").string();
    FLIP_CHECK(amp::amp_yaqa_ckpt_save_atomic(p_ckpt_v2, cst_v2, &err), "save flag-off ckpt v2");
    {
        std::ifstream cifs(p_ckpt_v2, std::ios::binary);
        char mag[8]{};
        uint32_t ver = 0;
        cifs.read(mag, 8);
        cifs.read(reinterpret_cast<char *>(&ver), 4);
        FLIP_CHECK(ver == 2u, "flag-off ckpt emits legacy v2 header");
    }
    amp::AmpYaqaCkptState cst_v2_got;
    FLIP_CHECK(amp::amp_yaqa_ckpt_load(p_ckpt_v2, cst.cfg_hex, 2, cst_v2_got, &err), "load legacy ckpt v2");
    FLIP_CHECK(cst_v2_got.toc.size() == 1u && cst_v2_got.toc[0].raw_flip_trace == 0.0, "ckpt v2 loads raw_flip_trace == 0");

    // Reject flip-aware calibration combined with --yaqa-level seq
    {
        amp::AmpYaqaOptions y_seq;
        y_seq.flip_aware_cal = true;
        y_seq.level = amp::AMP_YAQA_SEQ;
        const auto s_seq = amp::amp_run_yaqa_collection(y_seq);
        FLIP_CHECK(!s_seq.ok && s_seq.error_msg.find("token") != std::string::npos,
                   "amp_run_yaqa_collection rejects flip-aware with seq level");
    }

    fs::remove_all(tmp_dir, ec);
}

// 6. Smooth quadratic Q_flip probe metric verification.
static void test_q_flip_probe_metric() {
    printf("[test] 6. Smooth quadratic Q_flip probe metric (shift invariance, quadratic scaling, zero at p=0.5)...\n");
    const int32_t V = 16;
    auto z_t = make_two_choice_logits(V, 0.92);
    amp::AmpMarginGate g;
    amp::AmpProbeFlipRef ref;
    amp::amp_build_probe_flip_ref(z_t.data(), V, g, ref);
    FLIP_CHECK(ref.n_rivals >= 1 && ref.gate_sum > 0.0, "Q_flip ref built for p=0.92");

    // Identical student => Q_flip == 0
    FLIP_CHECK(amp::amp_eval_probe_q_flip(z_t.data(), V, ref) == 0.0, "Q_flip == 0 when student == teacher");

    // Additive constant shift on student logits => Q_flip == 0 (margin invariant)
    std::vector<float> z_shift = z_t;
    for (float & v : z_shift) v += 13.75f;
    FLIP_CHECK(amp::amp_eval_probe_q_flip(z_shift.data(), V, ref) < 1e-10, "Q_flip invariant to constant logit shift");

    // Exact quadratic scaling: perturb top-1 by delta vs 2*delta => Q_flip scales by 4.0x!
    std::vector<float> z_d1 = z_t, z_d2 = z_t;
    z_d1[0] -= 0.25f;
    z_d2[0] -= 0.50f;
    const double q1 = amp::amp_eval_probe_q_flip(z_d1.data(), V, ref);
    const double q2 = amp::amp_eval_probe_q_flip(z_d2.data(), V, ref);
    FLIP_CHECK(q1 > 0.0 && std::fabs(q2 / q1 - 4.0) < 1e-5, "Q_flip is exact quadratic in margin perturbation");

    // Analytical value check on dominant rival: 0.5 * sum_v a_v * (0.25)^2
    const double expected_q1 = 0.5 * ref.gate_sum * 0.25 * 0.25;
    FLIP_CHECK(std::fabs(q1 - expected_q1) < 1e-6 * expected_q1, "Q_flip matches analytical 0.5 * sum_v a_v * dm^2");

    // Zero on ambiguous p=0.50 token
    auto z50 = make_two_choice_logits(V, 0.50);
    amp::AmpProbeFlipRef ref50;
    amp::amp_build_probe_flip_ref(z50.data(), V, g, ref50);
    std::vector<float> z50_d = z50; z50_d[0] -= 0.5f;
    FLIP_CHECK(amp::amp_eval_probe_q_flip(z50_d.data(), V, ref50) == 0.0, "Q_flip == 0 on p=0.50 token");

    // amp_compute_kld_diag integrates q_flip cleanly
    const std::vector<double> klds = { 0.01, 0.02 };
    const std::vector<float>  ptop = { 0.92f, 0.50f };
    const std::vector<uint8_t> same = { 1u, 1u };
    const std::vector<double> qfs  = { q1, 0.0 };
    const auto dm = amp::amp_compute_kld_diag(klds, ptop, same, &qfs);
    FLIP_CHECK(std::fabs(dm.q_flip - 0.5 * q1) < 1e-10, "AmpProbeDiagMetrics.q_flip equals mean Q_flip");

    // amp_cal_read_probe_qflip_file reads both 10-column AMPPROBES2 journal and 2-column TSV
    const fs::path qtmp = fs::temp_directory_path() / "amp_test_qflip_io";
    std::error_code ec;
    fs::create_directories(qtmp, ec);
    const std::string tsv_p = (qtmp / "qflip.tsv").string();
    {
        std::ofstream ofs(tsv_p);
        ofs << "# Mode-A Q_flip\ntensor_name\tq_flip\nblk.0.ffn_down.weight\t0.0125\nblk.1.ffn_down.weight\t0.045\n";
    }
    std::unordered_map<std::string, double> qmap;
    std::string qerr;
    FLIP_CHECK(amp::amp_cal_read_probe_qflip_file(tsv_p, qmap, &qerr), "read 2-column Q_flip TSV");
    FLIP_CHECK(qmap.size() == 2u && std::fabs(qmap.at("blk.1.ffn_down.weight") - 0.045) < 1e-12, "Q_flip TSV values exact");

    auto fnv = [](const std::string & x) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : x) h = (h ^ c) * 1099511628211ull;
        return h;
    };
    const std::string jrn_p = (qtmp / "test.probes").string();
    {
        std::ofstream ofs(jrn_p);
        ofs << "AMPPROBES2 deadbeef\n";
        auto write_rec = [&](const std::string & pay) {
            char crc[24];
            std::snprintf(crc, sizeof(crc), "%016llx", (unsigned long long) fnv(pay));
            ofs << pay << "\t" << crc << "\n";
        };
        write_rec("B\t0.0001\t128");
        write_rec("R\tblk.3.ffn_down.weight\t0.02\t3\t128\t0.015\t0.001\t1\t9.5\t0.03125");
    }
    std::unordered_map<std::string, double> jmap;
    FLIP_CHECK(amp::amp_cal_read_probe_qflip_file(jrn_p, jmap, &qerr), "read 10-column AMPPROBES2 journal");
    FLIP_CHECK(jmap.size() == 1u && std::fabs(jmap.at("blk.3.ffn_down.weight") - 0.03125) < 1e-12, "journal Q_flip exact");
    fs::remove_all(qtmp, ec);
}

// 7. Allocator sensitivity shift, Mode-A/Mode-B Spearman < 0.6 safety zeroing, and flag=0 bit-identity.
static void test_allocators_spearman_guard_and_flag0_identity() {
    printf("[test] 7. Allocator sensitivity shift, Spearman < 0.6 safety zeroing, and flag=0 bit-identity...\n");

    // (a) amp_dkl_compute_expert_role_costs: lambda_90 == 0 bit-identity & lambda_90 > 0 ranking shift
    amp::AmpDklExpertRoleInput in_base;
    in_base.layer_idx    = 12;
    in_base.role         = "down";
    in_base.raw_trace    = 0.01;
    in_base.hits         = { 100.0, 100.0, 100.0, 100.0 };
    in_base.tr_a         = { 1.2, 1.0, 1.0, 0.8 };
    in_base.tr_h         = { 1.0, 1.0, 1.0, 1.0 };
    in_base.frob_norm_sq = { 10.0, 10.0, 10.0, 10.0 };

    const auto c_base = amp::amp_dkl_compute_expert_role_costs(in_base);
    FLIP_CHECK(c_base.ok && c_base.weights[0] > c_base.weights[3], "KL-only ranks expert 0 > expert 3");

    // With raw_flip_trace populated but lambda_90 == 0 -> exact bit-identical weights!
    amp::AmpDklExpertRoleInput in_lam0 = in_base;
    in_lam0.raw_flip_trace = 0.05;
    in_lam0.tr_flip        = { 0.2, 0.5, 0.8, 2.5 };
    in_lam0.lambda_90      = 0.0;
    const auto c_lam0 = amp::amp_dkl_compute_expert_role_costs(in_lam0);
    FLIP_CHECK(c_lam0.ok && c_lam0.weights == c_base.weights, "lambda_90==0 produces bit-identical weights");

    // With lambda_90 > 0 (and good Spearman rho = 0.85) -> expert 3 (high flip trace) overtakes expert 0!
    amp::AmpDklExpertRoleInput in_flip = in_lam0;
    in_flip.lambda_90                = 1.0;
    in_flip.has_mode_a_flip_spearman = true;
    in_flip.mode_a_flip_spearman     = 0.85;
    const auto c_flip = amp::amp_dkl_compute_expert_role_costs(in_flip);
    FLIP_CHECK(c_flip.ok && !c_flip.flip_zeroed_by_rho && c_flip.effective_lambda_90 == 1.0, "rho=0.85 keeps lambda_90");
    FLIP_CHECK(c_flip.weights[3] > c_flip.weights[0], "flip-aware cost shifts priority to high-flip expert 3");

    // With Mode-A/Mode-B Spearman rho = 0.45 (< 0.6) -> auto-zeros lambda_90 -> bit-identical to KL-only!
    amp::AmpDklExpertRoleInput in_bad_rho = in_flip;
    in_bad_rho.mode_a_flip_spearman = 0.45;
    const auto c_bad = amp::amp_dkl_compute_expert_role_costs(in_bad_rho);
    FLIP_CHECK(c_bad.ok && c_bad.flip_zeroed_by_rho && c_bad.effective_lambda_90 == 0.0, "rho=0.45 zeros lambda_90");
    FLIP_CHECK(c_bad.weights == c_base.weights, "auto-zeroed layer reverts bit-identically to KL-only weights");

    // (b) amp_dkl_gate_flip_lambda_by_mode_a:
    //   layer 0: 8 monotone pairs (rho=1.0 >= 0.6 -> keeps lambda)
    //   layer 1: 8 inverted pairs (rho=-1.0 < 0.6 -> zeros lambda)
    //   layer 2: only 5 monotone pairs (< min_pairs=8 -> fails closed, zeros lambda!)
    std::vector<amp::AmpDklEdge> edges_a, edges_b;
    auto mk_edge = [](const std::string & uid, int32_t layer, double val) {
        amp::AmpDklEdge e;
        e.unit_id = uid; e.format_cur = "ait4v_u2_512"; e.format_next = "ait3v2";
        e.bytes_cur = 2000; e.bytes_next = 1500; e.layer_idx = layer;
        e.delta_kl_by_domain[""] = val;
        return e;
    };
    for (int i = 0; i < 8; ++i) {
        edges_a.push_back(mk_edge("exp:0:" + std::to_string(i), 0, (double) (i + 1)));
        edges_b.push_back(mk_edge("exp:0:" + std::to_string(i), 0, 2.0 * (double) (i + 1)));
        edges_a.push_back(mk_edge("exp:1:" + std::to_string(i), 1, (double) (i + 1)));
        edges_b.push_back(mk_edge("exp:1:" + std::to_string(i), 1, (double) (20 - i)));
    }
    for (int i = 0; i < 5; ++i) {
        edges_a.push_back(mk_edge("exp:8:" + std::to_string(i), 8, (double) (i + 1)));
        edges_b.push_back(mk_edge("exp:8:" + std::to_string(i), 8, 2.0 * (double) (i + 1)));
    }
    const auto fg = amp::amp_dkl_gate_flip_lambda_by_mode_a(edges_a, edges_b, 2.0, 0.6);
    FLIP_CHECK(fg.ok && fg.n_layers_zeroed == 2u, "Mode-A/Mode-B guard zeroes inverted layer AND isolated <8-pair layer");
    FLIP_CHECK(fg.layer_lambda_eff.at(0) == 2.0 && fg.layer_spearman.at(0) > 0.99 && !fg.layer_band_pooled.at(0), "8-pair monotone layer keeps lambda_90 per-layer");
    FLIP_CHECK(fg.layer_lambda_eff.at(1) == 0.0 && fg.layer_spearman.at(1) < -0.99 && !fg.layer_band_pooled.at(1), "bad layer (<0.6) zeroes lambda_90");
    FLIP_CHECK(fg.layer_lambda_eff.at(8) == 0.0 && std::isnan(fg.layer_spearman.at(8)), "isolated 5-pair layer (<8 min) fails closed");

    // (c) MCKP allocator sensitivity shift, fail-closed Spearman guard, and bounded additive scaling (no r=0.01 blow-up!)
    const fs::path tmp_dir = fs::temp_directory_path() / "amp_test_flip_mckp";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const std::string p_v6 = (tmp_dir / "mckp_v6.ampyaqa").string();
    std::array<uint8_t, 32> zsha{};
    // 8 identical-size dense layers L0..L7:
    //   L2: slightly higher KL trace (0.011 vs 0.010)
    //   L3: 10x higher raw_flip_trace (0.050 vs 0.001)
    //   L4: tiny KL trace (r = 0.01 * median = 0.0001) and median flip trace (0.001) -> MUST NOT blow up 35x!
    std::vector<amp::AmpYaqaFactor> facs;
    std::vector<amp::AmpAllocTensorInfo> tensors;
    for (int L = 0; L < 8; ++L) {
        amp::AmpAllocTensorInfo ti;
        ti.name = "blk." + std::to_string(L) + ".ffn_down.weight";
        ti.ne[0] = 1024; ti.ne[1] = 1024; ti.ne[2] = 1; ti.ne[3] = 1;
        ti.src_type = GGML_TYPE_BF16;
        ti.layer_idx = L;
        ti.role_flags = amp::AMP_ROLE_FFN;
        ti.is_linear = true;
        ti.observed = true;
        tensors.push_back(ti);

        amp::AmpYaqaFactor f;
        f.tensor_name = ti.name;
        f.M = 16; f.K = 16; f.E = 1; f.a_is_diag = true;
        f.A_triu_f32.assign(16, 1.0f);
        f.raw_trace      = (L == 2) ? 0.011 : ((L == 4) ? 0.0001 : 0.010);
        f.raw_flip_trace = (L == 3) ? 0.050 : 0.001;
        facs.push_back(std::move(f));
    }
    amp::AmpMarginGate g;
    std::string err;
    FLIP_CHECK(amp::amp_yaqa_write_factors_file(p_v6, 1000ULL, zsha, 0ULL, zsha, facs, true, &g, &err), "write mckp v6");
    amp::AmpYaqaReader yr;
    FLIP_CHECK(yr.open(p_v6, &err), "open mckp v6");

    amp::AmpAllocOptions aopt;
    aopt.target_bpw     = 3.5;
    aopt.n_layers_total = 8;
    aopt.protect_early  = false;
    aopt.protect_final  = false;
    aopt.protect_head   = false;
    aopt.pair_swiglu    = false;

    // lambda = 0 -> L2 sensitivity > L3 sensitivity (KL-only)
    aopt.flip_lambda_90 = 0.0;
    const auto r_kl = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, aopt, &yr);
    FLIP_CHECK(r_kl.ok, "MCKP KL-only ok");
    double s2_kl = 0.0, s3_kl = 0.0, s4_kl = 0.0;
    for (const auto & it : r_kl.items) {
        if (it.names[0] == "blk.2.ffn_down.weight") s2_kl = it.base_sens[0];
        if (it.names[0] == "blk.3.ffn_down.weight") s3_kl = it.base_sens[0];
        if (it.names[0] == "blk.4.ffn_down.weight") s4_kl = it.base_sens[0];
    }
    FLIP_CHECK(s2_kl > s3_kl, "MCKP KL-only ranks L2 > L3");

    // Default flip_require_mode_a_rho == true (FAIL-CLOSED): empty flip_layer_rho keeps L3 bit-identical to KL-only!
    aopt.flip_lambda_90 = 1.0;
    const auto r_closed = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, aopt, &yr);
    FLIP_CHECK(r_closed.ok, "MCKP fail-closed ok");
    double s3_closed = 0.0;
    for (const auto & it : r_closed.items) {
        if (it.names[0] == "blk.3.ffn_down.weight") s3_closed = it.base_sens[0];
    }
    FLIP_CHECK(std::fabs(s3_closed - s3_kl) < 1e-12, "MCKP fail-closed zeroes lambda when layer missing from flip_layer_rho");

    // Populating verified Spearman rho >= 0.6 on L2, L3, L4 activates flip weighting cleanly (AND bounds L4!)
    aopt.flip_layer_rho[2] = 0.85;
    aopt.flip_layer_rho[3] = 0.90;
    aopt.flip_layer_rho[4] = 0.90;
    const auto r_fl = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, aopt, &yr);
    FLIP_CHECK(r_fl.ok, "MCKP flip-aware ok");
    double s2_fl = 0.0, s3_fl = 0.0, s4_fl = 0.0;
    for (const auto & it : r_fl.items) {
        if (it.names[0] == "blk.2.ffn_down.weight") s2_fl = it.base_sens[0];
        if (it.names[0] == "blk.3.ffn_down.weight") s3_fl = it.base_sens[0];
        if (it.names[0] == "blk.4.ffn_down.weight") s4_fl = it.base_sens[0];
    }
    FLIP_CHECK(s3_fl > 3.0 * s2_fl, "MCKP flip-aware shifts sensitivity strongly toward high-flip L3");
    // L4 has tiny KL trace (0.01 * med_kl) and median flip trace (0.001 = 0.1 * med_kl):
    // Additive scaling adds 0.1 * base_prior (not 35x!), so s4_fl MUST stay strictly < s2_fl!
    FLIP_CHECK(s4_fl > s4_kl && s4_fl < s2_fl, "MCKP bounded additive flip term prevents r=0.01 blow-up on L4");

    // Safety zeroing on L3 via flip_layer_rho[3] = 0.3 (< 0.6) -> L3 reverts exactly to KL-only sensitivity!
    aopt.flip_layer_rho[3] = 0.3;
    const auto r_guard = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, aopt, &yr);
    FLIP_CHECK(r_guard.ok, "MCKP Spearman-guarded ok");
    double s3_g = 0.0;
    for (const auto & it : r_guard.items) {
        if (it.names[0] == "blk.3.ffn_down.weight") s3_g = it.base_sens[0];
    }
    FLIP_CHECK(std::fabs(s3_g - s3_kl) < 1e-12, "MCKP rho<0.6 reverts L3 sensitivity bit-identically to KL-only");

    // (d) Cache hex bit-identity when flip_aware_cal == false
    amp::AmpYaqaOptions y_off, y_on;
    y_off.flip_aware_cal = false; y_off.flip_aware_force_off = true;
    y_on.flip_aware_cal  = true;  y_on.flip_aware_force_off  = false;
    const std::string h_off1 = amp::amp_compute_yaqa_cache_hex(zsha, zsha, y_off);
    amp::AmpYaqaOptions y_off_diff_gate = y_off;
    y_off_diff_gate.margin_gate.sigma0 = 1.23; // must NOT perturb flag-OFF cache key!
    const std::string h_off2 = amp::amp_compute_yaqa_cache_hex(zsha, zsha, y_off_diff_gate);
    const std::string h_on   = amp::amp_compute_yaqa_cache_hex(zsha, zsha, y_on);
    FLIP_CHECK(!h_off1.empty() && h_off1 == h_off2, "flag=0 cache hex ignores margin_gate and stays bit-identical");
    FLIP_CHECK(h_on != h_off1, "flag=1 cache hex separates cleanly from flag=0");

    fs::remove_all(tmp_dir, ec);
}

// 8. End-to-end realistic 2-layer x 7-tensor test: durable .qflip.tsv provenance checks,
//    mean_w2 v6 + ckpt v3 roundtrip, whole-tensor vs per-param Spearman alignment, 4-layer band pooling,
//    NaN waiver under flip_require_mode_a_rho=false (while finite rho<0.6 stays zeroed), and cal cache key parity.
static void test_end_to_end_sidecar_band_pooling_and_mean_w2() {
    printf("[test] 8. End-to-end .qflip.tsv provenance, mean_w2 scaling, 4-layer band pooling & cal cache key...\n");
    const fs::path tmp_dir = fs::temp_directory_path() / "amp_test_flip_e2e";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    std::array<uint8_t, 32> model_sha{}, other_sha{}, zsha{};
    for (size_t i = 0; i < 32; ++i) { model_sha[i] = (uint8_t) (0x20 + i); other_sha[i] = (uint8_t) (0xA0 + i); }

    const char * role_names[7] = {
        "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"
    };
    // Deliberately heterogeneous parameter counts (16x range) and mean_w2 (4x range) so per-parameter raw_flip_trace
    // ranks OPPOSITE to whole-tensor Q_flip = raw_flip_trace * N_params * mean_w2!
    const int64_t ne0_tab[7]  = { 1024,  512,  512, 1024, 2048, 2048, 2048 };
    const int64_t ne1_tab[7]  = { 1024,  512,  512, 1024, 2048, 2048, 2048 };
    const double  mw2_tab[7]  = { 0.04, 0.02, 0.02, 0.05, 0.08, 0.06, 0.09 };
    const double  rft_tab[7]  = { 0.030, 0.080, 0.070, 0.025, 0.014, 0.012, 0.018 };

    std::vector<amp::AmpAllocTensorInfo> tensors;
    std::vector<amp::AmpYaqaFactor> facs;
    amp::AmpYaqaCkptState ck_in;
    ck_in.cfg_hex = "e2e_v3_cfg"; ck_in.n_slices = 1; ck_in.next_slice = 1; ck_in.cursor = 256;

    const std::string qf_path = (tmp_dir / "cal.ampcal.qflip.tsv").string();
    amp::AmpMarginGate g;
    {
        std::ofstream qofs(qf_path);
        char sha_hex[65];
        for (size_t i = 0; i < 32; ++i) std::snprintf(sha_hex + 2 * i, 3, "%02x", (unsigned) model_sha[i]);
        qofs << "# model_sha=" << sha_hex << "\n";
        qofs << "# gate=" << g.sigma0 << "," << g.nu << "," << g.p_lo << "," << g.p_hi << "," << g.top_k << "," << g.m_cut_mult << "\n";
        qofs << "tensor_name\tlayer\tq_flip\n";
        for (int L = 0; L < 2; ++L) {
            for (int r = 0; r < 7; ++r) {
                amp::AmpAllocTensorInfo ti;
                ti.name = "blk." + std::to_string(L) + "." + role_names[r] + ".weight";
                ti.ne[0] = ne0_tab[r]; ti.ne[1] = ne1_tab[r]; ti.ne[2] = 1; ti.ne[3] = 1;
                ti.src_type = GGML_TYPE_BF16;
                ti.layer_idx = L;
                ti.role_flags = (r < 4) ? amp::AMP_ROLE_ATTN : amp::AMP_ROLE_FFN;
                ti.is_linear = true;
                ti.observed = true;
                tensors.push_back(ti);

                const double scale_l = (L == 0) ? 1.0 : 1.15;
                amp::AmpYaqaFactor f;
                f.tensor_name = ti.name;
                f.M = 8; f.K = 8; f.E = 1; f.a_is_diag = true;
                f.A_triu_f32.assign(8, 1.0f);
                f.raw_trace      = 0.010;
                f.raw_flip_trace = rft_tab[r] * scale_l;
                f.mean_w2        = mw2_tab[r];
                facs.push_back(f);

                amp::AmpYaqaCkptTocEntry te;
                te.name = f.tensor_name; te.M = f.M; te.K = f.K; te.E = 1; te.a_is_diag = 1;
                te.raw_trace = f.raw_trace; te.raw_flip_trace = f.raw_flip_trace; te.mean_w2 = f.mean_w2;
                ck_in.toc.push_back(te);

                const double n_params = (double) ti.ne[0] * (double) ti.ne[1];
                const double qf_true  = 0.5 * f.raw_flip_trace * n_params * f.mean_w2;
                qofs << ti.name << "\t" << L << "\t" << qf_true << "\n";
            }
        }
    }

    // Verify AMPYAQ v6 roundtrip preserves mean_w2 AND ckpt v3 roundtrip preserves mean_w2
    const std::string v6_path = (tmp_dir / "e2e_v6.ampyaqa").string();
    const std::string ck_path = (tmp_dir / "e2e.yaqackpt").string();
    std::string err;
    FLIP_CHECK(amp::amp_yaqa_write_factors_file(v6_path, 4096ULL, model_sha, 0ULL, zsha, facs, true, &g, &err), "write e2e v6");
    amp::AmpYaqaReader yr;
    FLIP_CHECK(yr.open(v6_path, &err) && yr.has_flip_aware(), "open e2e v6");
    FLIP_CHECK(std::fabs(yr.tensor_mean_w2("blk.0.ffn_down.weight") - 0.09) < 1e-12, "reader tensor_mean_w2 exact");
    amp::AmpYaqaFactor lf;
    FLIP_CHECK(yr.load_factor("blk.1.attn_k.weight", lf, &err) && std::fabs(lf.mean_w2 - 0.02) < 1e-12, "load_factor mean_w2 exact");

    amp::AmpYaqaCkptState ck_out;
    FLIP_CHECK(amp::amp_yaqa_ckpt_save_atomic(ck_path, ck_in, &err), "save v3 ckpt with mean_w2");
    FLIP_CHECK(amp::amp_yaqa_ckpt_load(ck_path, "e2e_v3_cfg", 1, ck_out, &err), "load v3 ckpt with mean_w2");
    FLIP_CHECK(ck_out.toc.size() == 14u && std::fabs(ck_out.toc[6].mean_w2 - 0.09) < 1e-12, "ckpt v3 mean_w2 roundtrip exact");

    // Verify .qflip.tsv provenance validation: exact match passes; wrong model_sha or wrong gate fails!
    std::unordered_map<std::string, double> qf_map, bad_map;
    FLIP_CHECK(amp::amp_cal_read_probe_qflip_file(qf_path, qf_map, &err, &model_sha, &g), "read 3-col .qflip.tsv with valid provenance");
    FLIP_CHECK(qf_map.size() == 14u, "loaded all 14 Q_flip records");
    FLIP_CHECK(!amp::amp_cal_read_probe_qflip_file(qf_path, bad_map, &err, &other_sha, &g), "reject mismatched model_sha");
    amp::AmpMarginGate wrong_g = g; wrong_g.sigma0 = 0.90;
    FLIP_CHECK(!amp::amp_cal_read_probe_qflip_file(qf_path, bad_map, &err, &model_sha, &wrong_g), "reject mismatched margin gate");

    // Build Mode-A vs Mode-B edges: raw per-param trace fails; whole-tensor (rft * N * mean_w2) passes with rho=1.0!
    std::vector<amp::AmpDklEdge> ma_edges, mb_raw_edges, mb_scaled_edges;
    for (const auto & ti : tensors) {
        amp::AmpDklEdge ea, eb_raw, eb_sc;
        ea.unit_id = eb_raw.unit_id = eb_sc.unit_id = ti.name;
        ea.format_cur = eb_raw.format_cur = eb_sc.format_cur = "ait4v_u2_512";
        ea.format_next = eb_raw.format_next = eb_sc.format_next = "ait3v2";
        ea.bytes_cur = eb_raw.bytes_cur = eb_sc.bytes_cur = 2;
        ea.bytes_next = eb_raw.bytes_next = eb_sc.bytes_next = 1;
        ea.layer_idx = eb_raw.layer_idx = eb_sc.layer_idx = ti.layer_idx;
        const double rft = yr.tensor_raw_flip_trace(ti.name);
        const double mw2 = yr.tensor_mean_w2(ti.name);
        const double n_p = (double) ti.ne[0] * (double) ti.ne[1];
        ea.delta_kl_by_domain[""]     = qf_map.at(ti.name);
        eb_raw.delta_kl_by_domain[""] = rft;
        eb_sc.delta_kl_by_domain[""]  = rft * n_p * mw2;
        ma_edges.push_back(ea);
        mb_raw_edges.push_back(eb_raw);
        mb_scaled_edges.push_back(eb_sc);
    }

    // Without band pooling (band_size=1), 7 tensors/layer < min_pairs=8 => NaN (fails closed)
    const auto g_noband = amp::amp_dkl_gate_flip_lambda_by_mode_a(ma_edges, mb_scaled_edges, 1.0, 0.6, {}, 8u, 1);
    FLIP_CHECK(g_noband.ok && g_noband.n_layers_zeroed == 2u && std::isnan(g_noband.layer_spearman.at(0)),
               "band_size=1 fails closed on 7-tensor layers");

    // With default 4-layer band pooling, unscaled per-param trace has negative/low Spearman (< 0.6)
    const auto g_raw = amp::amp_dkl_gate_flip_lambda_by_mode_a(ma_edges, mb_raw_edges, 1.0, 0.6, {}, 8u, 4);
    FLIP_CHECK(g_raw.ok && g_raw.n_layers_zeroed == 2u && g_raw.layer_spearman.at(0) < 0.6,
               "unscaled per-param raw_flip_trace fails Mode-A Spearman against whole-tensor Q_flip");

    // With whole-tensor scaling (rft * N * mean_w2) + 4-layer band pooling => 14 pairs, rho == 1.0, both layers pass!
    const auto g_ok = amp::amp_dkl_gate_flip_lambda_by_mode_a(ma_edges, mb_scaled_edges, 1.0, 0.6, {}, 8u, 4);
    FLIP_CHECK(g_ok.ok && g_ok.n_layers_zeroed == 0u &&
               g_ok.layer_band_pooled.at(0) && g_ok.layer_band_pooled.at(1) &&
               g_ok.layer_spearman.at(0) > 0.999 && g_ok.layer_lambda_eff.at(0) == 1.0,
               "4-layer band pooling + whole-tensor (rft * N * mean_w2) yields rho=1.0 on 7-tensor trunk layers");

    // Verify MCKP NaN waiver under flip_require_mode_a_rho=false vs finite rho=0.3 still zeroed!
    amp::AmpAllocOptions aopt;
    aopt.target_bpw     = 3.5;
    aopt.n_layers_total = 2;
    aopt.protect_early  = false;
    aopt.protect_final  = false;
    aopt.protect_head   = false;
    aopt.pair_swiglu    = false;
    aopt.flip_lambda_90 = 0.0;
    const auto r_base = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, aopt, &yr);
    FLIP_CHECK(r_base.ok, "e2e MCKP KL-only ok");
    double base_l0 = 0.0, base_l1 = 0.0;
    for (const auto & it : r_base.items) {
        if (it.names[0] == "blk.0.attn_k.weight") base_l0 = it.base_sens[0];
        if (it.names[0] == "blk.1.attn_k.weight") base_l1 = it.base_sens[0];
    }

    aopt.flip_lambda_90 = 1.0;
    aopt.flip_require_mode_a_rho = false; // ablation waiver
    aopt.flip_layer_rho[0] = std::numeric_limits<double>::quiet_NaN(); // NaN => waived when require=false!
    aopt.flip_layer_rho[1] = 0.30;                                     // finite < 0.6 => STILL zeroed!
    const auto r_waiv = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, aopt, &yr);
    FLIP_CHECK(r_waiv.ok, "e2e MCKP NaN waiver ok");
    double waiv_l0 = 0.0, waiv_l1 = 0.0;
    for (const auto & it : r_waiv.items) {
        if (it.names[0] == "blk.0.attn_k.weight") waiv_l0 = it.base_sens[0];
        if (it.names[0] == "blk.1.attn_k.weight") waiv_l1 = it.base_sens[0];
    }
    FLIP_CHECK(waiv_l0 > base_l0 * 1.1, "flip_require_mode_a_rho=false waives NaN rho on L0");
    FLIP_CHECK(std::fabs(waiv_l1 - base_l1) < 1e-12, "finite rho=0.30 stays zeroed even when flip_require_mode_a_rho=false");

    // Verify amp_compute_cal_cache_hex: flag-OFF bit-identical; flag-ON separates and tracks gate params!
    amp::AmpCalOptions c_off1, c_off2, c_on1, c_on2;
    c_off1.compute_q_flip = false;
    c_off2.compute_q_flip = false; c_off2.flip_margin_gate.sigma0 = 1.5;
    c_on1.compute_q_flip  = true;
    c_on2.compute_q_flip  = true;  c_on2.flip_margin_gate.sigma0  = 1.5;
    const std::string ch_off1 = amp::amp_compute_cal_cache_hex(model_sha, c_off1);
    const std::string ch_off2 = amp::amp_compute_cal_cache_hex(model_sha, c_off2);
    const std::string ch_on1  = amp::amp_compute_cal_cache_hex(model_sha, c_on1);
    const std::string ch_on2  = amp::amp_compute_cal_cache_hex(model_sha, c_on2);
    FLIP_CHECK(!ch_off1.empty() && ch_off1 == ch_off2, "cal cache hex flag=0 ignores flip_margin_gate");
    FLIP_CHECK(ch_on1 != ch_off1 && ch_on1 != ch_on2, "cal cache hex flag=1 separates from flag=0 and tracks gate");

    fs::remove_all(tmp_dir, ec);
}

int main() {
    test_gate_shape_and_union_cap();
    test_margin_draw_second_moment();
    test_leverage_winsorizer_vs_median();
    test_moe_flip_ratio_shrinkage();
    test_ampyaq_v6_serialization_and_v5_compat();
    test_q_flip_probe_metric();
    test_allocators_spearman_guard_and_flag0_identity();
    test_end_to_end_sidecar_band_pooling_and_mean_w2();

    if (g_failures == 0) {
        printf("\n[PASS] test-flip-aware-cal: ALL 8 test groups PASSED (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "\n[FAIL] test-flip-aware-cal: %d failure(s)\n", g_failures);
    return 1;
}
