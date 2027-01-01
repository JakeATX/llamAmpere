#include "amp_kl_polish.h"
#include "amp_polish_tail.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fails = 0;

#define TCHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fails; \
    } \
} while (0)

static void set_env_var(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else   unsetenv(k);
#endif
}

// 1. Exact analytic gradient vs numerical central finite difference (< 1e-5 relative error)
//    for: (a) tail-weighted KL (beta > 0), (b) p >= 0.90 top-1 margin hinge, (c) both combined,
//    (d) sub-threshold token (p < 0.90) where margin hinge must contribute exact 0 gradient.
static void test_tail_loss_and_grad_fd() {
    std::mt19937 rng(20261231);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int32_t V = 48;

    auto make_case = [&](float top1_boost, std::vector<float> & zt, std::vector<float> & zs) {
        zt.resize((size_t) V);
        zs.resize((size_t) V);
        for (int32_t v = 0; v < V; ++v) {
            zt[(size_t) v] = nd(rng);
            zs[(size_t) v] = zt[(size_t) v] + 0.6f * nd(rng);
        }
        zt[3] += top1_boost;
        // Perturb student so top-1 is flipped or margin-short on high-confidence token
        zs[3] = zt[3] - 2.5f;
        zs[7] = zt[3] - 1.2f;
    };

    // High-confidence case: p_top1 > 0.95
    std::vector<float> zt_hi, zs_hi;
    make_case(9.5f, zt_hi, zs_hi);
    const amp::AmpTeacherPosCache tp_hi = amp::amp_extract_teacher_pos(zt_hi.data(), V, 32);
    TCHECK(!tp_hi.probs.empty() && tp_hi.probs[0] >= 0.95f,
           "expected high-confidence teacher p_top1 >= 0.95, got %.6f", tp_hi.probs.empty() ? -1.0f : tp_hi.probs[0]);

    // Moderate-confidence case: p_top1 < 0.70 (must NOT trigger p >= 0.90 margin hinge)
    std::vector<float> zt_lo, zs_lo;
    make_case(0.5f, zt_lo, zs_lo);
    const amp::AmpTeacherPosCache tp_lo = amp::amp_extract_teacher_pos(zt_lo.data(), V, 32);
    TCHECK(!tp_lo.probs.empty() && tp_lo.probs[0] < 0.80f,
           "expected low-confidence teacher p_top1 < 0.80, got %.6f", tp_lo.probs.empty() ? -1.0f : tp_lo.probs[0]);

    auto check_fd = [&](const char * label, const std::vector<float> & zs, const amp::AmpTeacherPosCache & tp,
                        const amp::AmpKlPolishOptions & opts, double norm_scale) {
        std::vector<float> g_ana((size_t) V, 0.0f);
        const double l0 = amp::amp_compute_polish_loss_and_grad_weighted(zs.data(), V, tp, opts, g_ana.data(), norm_scale);
        TCHECK(l0 >= 0.0 && std::isfinite(l0), "%s: invalid loss %.6g", label, l0);

        const float eps = 1e-3f;
        double max_rel = 0.0;
        double max_abs = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            std::vector<float> zp = zs, zm = zs;
            zp[(size_t) v] = zs[(size_t) v] + eps;
            zm[(size_t) v] = zs[(size_t) v] - eps;
            const double actual_2eps = (double) zp[(size_t) v] - (double) zm[(size_t) v];
            const double lp = amp::amp_compute_polish_loss_and_grad_weighted(zp.data(), V, tp, opts, nullptr, norm_scale);
            const double lm = amp::amp_compute_polish_loss_and_grad_weighted(zm.data(), V, tp, opts, nullptr, norm_scale);
            const double g_num = (lp - lm) / actual_2eps;
            const double err = std::fabs((double) g_ana[(size_t) v] - g_num);
            const double denom = std::max(1.0, std::max(std::fabs((double) g_ana[(size_t) v]), std::fabs(g_num)));
            const double rel = err / denom;
            if (rel > max_rel) max_rel = rel;
            if (err > max_abs) max_abs = err;
        }
        TCHECK(max_rel < 1e-5, "%s: FD relative error %.3e >= 1e-5 (max_abs=%.3e)", label, max_rel, max_abs);
    };

    // (a) Tail-weighted KL only (beta = 3.0, normalized scale = 0.65)
    {
        amp::AmpKlPolishOptions opts;
        opts.tail_weight_beta = 3.0;
        opts.tail_weight_tau  = 0.85;
        opts.tail_weight_temp = 0.05;
        check_fd("tail-kl-hi", zs_hi, tp_hi, opts, 0.65);
        check_fd("tail-kl-lo", zs_lo, tp_lo, opts, 0.65);
    }

    // (b) Smooth-gated, capped, smooth top-K rival margin hinge (beta = 0, tail_margin_w = 0.5)
    {
        amp::AmpKlPolishOptions opts;
        opts.tail_margin_w          = 0.5;
        opts.tail_margin_gate_lo    = 0.80;
        opts.tail_margin_p90_thresh = 0.90;
        opts.tail_margin_sigma0     = 1.0;
        opts.tail_margin_max_gap    = 3.0;
        opts.tail_margin_top_rivals = 8;
        opts.tail_margin_rival_beta = 2.0;
        check_fd("tail-margin-smooth-hi", zs_hi, tp_hi, opts, 1.0);
        check_fd("tail-margin-smooth-lo", zs_lo, tp_lo, opts, 1.0);

        // Verify smoothstep ramp at p_top1 in (0.80, 0.90): exact 0 at <=0.80, 0.5 at 0.85, 1.0 at >=0.90
        TCHECK(amp::amp_polish_smoothstep(0.80, 0.90, 0.80) == 0.0, "smoothstep(0.80) == 0");
        TCHECK(std::fabs(amp::amp_polish_smoothstep(0.80, 0.90, 0.85) - 0.5) < 1e-12, "smoothstep(0.85) == 0.5");
        TCHECK(amp::amp_polish_smoothstep(0.80, 0.90, 0.90) == 1.0, "smoothstep(0.90) == 1.0");

        // Verify rival-tie smoothness: two tied top rivals split gradient 50/50 (no hard-max jump!)
        std::vector<float> z_tie(V, -5.0f);
        z_tie[tp_hi.ids[0]] = 1.0f;
        const int32_t r1 = (tp_hi.ids[0] == 1) ? 2 : 1;
        const int32_t r2 = (tp_hi.ids[0] == 4) ? 5 : 4;
        z_tie[(size_t) r1] = 2.0f;
        z_tie[(size_t) r2] = 2.0f;
        std::vector<float> g_tie((size_t) V, 0.0f);
        const double l_tie = amp::amp_polish_tail_margin_p90_loss_and_grad(
            z_tie.data(), V, tp_hi.ids[0], 0.95, 5.0, 0.5, 0.80, 0.90, 1.0, 3.0, 8, 2.0, g_tie.data());
        TCHECK(l_tie > 0.0 && g_tie[(size_t) r1] > 0.0f && std::fabs(g_tie[(size_t) r1] - g_tie[(size_t) r2]) < 1e-6f,
               "tied rivals must share smooth gradient equally (g_r1=%.6f g_r2=%.6f)", g_tie[(size_t) r1], g_tie[(size_t) r2]);
        // Exact zero-sum shift invariance of margin gradient
        double g_sum = 0.0;
        for (float gv : g_tie) g_sum += (double) gv;
        TCHECK(std::fabs(g_sum) < 1e-5, "margin gradient must sum to 0 (shift-invariant), got %.3e", g_sum);

        // Verify low-confidence token (p < 0.80) gets EXACTLY 0 margin contribution (bit-identical to legacy)
        amp::AmpKlPolishOptions legacy;
        std::vector<float> g_m((size_t) V), g_l((size_t) V);
        const double lm = amp::amp_compute_polish_loss_and_grad(zs_lo.data(), V, tp_lo, opts, g_m.data());
        const double ll = amp::amp_compute_polish_loss_and_grad(zs_lo.data(), V, tp_lo, legacy, g_l.data());
        TCHECK(lm == ll && g_m == g_l, "p < 0.80 token must have zero tail-margin loss/grad");

        // Verify rock-solid syntax token (teacher gap ~15 nats, student margin 13.0 >= 3*sigma0) has EXACT 0 margin penalty
        std::vector<float> zs_safe = zt_hi;
        const int32_t t0 = tp_hi.ids[0];
        float max_other = -1e30f;
        for (int32_t v = 0; v < V; ++v) if (v != t0 && zs_safe[(size_t) v] > max_other) max_other = zs_safe[(size_t) v];
        zs_safe[(size_t) t0] = max_other + 6.0f; // smooth-max gap > 3.0 nats
        const double l_safe_m = amp::amp_compute_polish_loss_and_grad(zs_safe.data(), V, tp_hi, opts, g_m.data());
        const double l_safe_l = amp::amp_compute_polish_loss_and_grad(zs_safe.data(), V, tp_hi, legacy, g_l.data());
        TCHECK(l_safe_m == l_safe_l && g_m == g_l, "student margin >= max_gap must yield zero tail-margin penalty");

        // Verify student == teacher yields EXACT 0 loss and EXACT 0 gradient across split-rival distributions!
        const std::vector<std::vector<double>> exact_cases = {
            { 0.90, 0.10 },
            { 0.90, 0.05, 0.05 },
            { 0.85, 0.05, 0.05, 0.05 },
            { 0.92, 0.05, 0.03 },
        };
        for (size_t ci = 0; ci < exact_cases.size(); ++ci) {
            std::vector<float> z_exact((size_t) V, -25.0f);
            for (size_t j = 0; j < exact_cases[ci].size(); ++j) {
                z_exact[j] = (float) std::log(exact_cases[ci][j]);
            }
            const amp::AmpTeacherPosCache tp_ex = amp::amp_extract_teacher_pos(z_exact.data(), V, 32);
            std::vector<float> g_ex((size_t) V, 0.0f);
            const double l_ex = amp::amp_compute_polish_loss_and_grad(z_exact.data(), V, tp_ex, opts, g_ex.data());
            TCHECK(l_ex < 1e-6, "student==teacher case %zu must have ~0 loss, got %.3e", ci, l_ex);
            double g_max = 0.0;
            for (float gv : g_ex) g_max = std::max(g_max, std::fabs((double) gv));
            TCHECK(g_max < 1e-5, "student==teacher case %zu must have ~0 grad, got %.3e", ci, g_max);

            // Standalone smooth-margin helper on extracted FP32 logits_shifted (within FP32 rounding)
            std::vector<float> g_only((size_t) V, 0.0f);
            const int32_t k_eff = std::min<int32_t>(opts.tail_margin_top_rivals, (int32_t) tp_ex.logits_shifted.size() - 1);
            const double gt = amp::amp_polish_teacher_smooth_gap(
                tp_ex.logits_shifted.data(), (int32_t) tp_ex.logits_shifted.size(), k_eff, opts.tail_margin_rival_beta);
            const double lm_only = amp::amp_polish_tail_margin_p90_loss_and_grad(
                z_exact.data(), V, tp_ex.ids[0], (double) tp_ex.probs[0], gt,
                opts.tail_margin_w, opts.tail_margin_gate_lo, opts.tail_margin_p90_thresh,
                opts.tail_margin_sigma0, opts.tail_margin_max_gap, k_eff, opts.tail_margin_rival_beta, g_only.data());
            TCHECK(lm_only < 1e-12, "standalone smooth margin on student==teacher case %zu must be ~0, got %.3e", ci, lm_only);
            for (int32_t v = 0; v < V; ++v) {
                TCHECK(std::fabs(g_only[(size_t) v]) < 1e-6f,
                       "standalone smooth margin grad[%d] on student==teacher must be ~0, got %.3e", v, g_only[(size_t) v]);
            }

            // When student logits equal shifted teacher logits identically, margin loss & grad are EXACT 0.0
            std::vector<float> z_shift_student((size_t) V, -25.0f);
            for (size_t k = 0; k < tp_ex.ids.size(); ++k) {
                z_shift_student[(size_t) tp_ex.ids[k]] = tp_ex.logits_shifted[k];
            }
            std::fill(g_only.begin(), g_only.end(), 0.0f);
            const double lm_exact = amp::amp_polish_tail_margin_p90_loss_and_grad(
                z_shift_student.data(), V, tp_ex.ids[0], (double) tp_ex.probs[0], gt,
                opts.tail_margin_w, opts.tail_margin_gate_lo, opts.tail_margin_p90_thresh,
                opts.tail_margin_sigma0, opts.tail_margin_max_gap, k_eff, opts.tail_margin_rival_beta, g_only.data());
            TCHECK(lm_exact == 0.0, "exact shifted student==teacher case %zu must be exact 0.0, got %.3e", ci, lm_exact);
            for (int32_t v = 0; v < V; ++v) {
                TCHECK(g_only[(size_t) v] == 0.0f, "exact shifted student==teacher grad[%d] must be exact 0.0f", v);
            }
        }
    }

    // (c) Combined tail-weighted KL + p >= 0.90 margin hinge (and sym-kl combo)
    {
        amp::AmpKlPolishOptions opts;
        opts.tail_weight_beta    = 4.0;
        opts.tail_margin_w       = 0.25;
        opts.tail_margin_max_gap = 3.0;
        check_fd("tail-kl+margin-hi", zs_hi, tp_hi, opts, 0.72);
        check_fd("tail-kl+margin-lo", zs_lo, tp_lo, opts, 0.72);
    }

    // (d) Bit-identity check: beta=0, tail_margin_w=0 vs default legacy AmpKlPolishOptions
    {
        amp::AmpKlPolishOptions legacy;
        amp::AmpKlPolishOptions explicit_zero;
        explicit_zero.tail_weight_beta = 0.0;
        explicit_zero.tail_margin_w    = 0.0;
        std::vector<float> g0((size_t) V), g1((size_t) V);
        const double l0 = amp::amp_compute_polish_loss_and_grad(zs_hi.data(), V, tp_hi, legacy, g0.data());
        const double l1 = amp::amp_compute_polish_loss_and_grad_weighted(zs_hi.data(), V, tp_hi, explicit_zero, g1.data(), 1.0);
        TCHECK(std::memcmp(&l0, &l1, sizeof(double)) == 0, "beta=0 loss must be bit-identical to legacy");
        TCHECK(std::memcmp(g0.data(), g1.data(), (size_t) V * sizeof(float)) == 0, "beta=0 grad must be bit-identical to legacy");
    }

    std::printf("[PASS] test_tail_loss_and_grad_fd\n");
}

// 2. Weight normalization exactness, monotonicity, masking, and beta=0 bit-identity.
static void test_tail_weight_normalization() {
    const std::vector<double> p0 = { 0.10, 0.50, 0.80, 0.85, 0.90, 0.95, 0.99, 0.40 };
    const std::vector<uint8_t> mask = { 1, 1, 0, 1, 1, 1, 1, 0 };
    std::vector<float> w;

    // Unmasked normalization: mean == 1.0
    const double inv_m = amp::amp_polish_normalize_tail_weights(p0, nullptr, 3.0, 0.85, 0.05, w);
    TCHECK(inv_m > 0.0 && inv_m < 1.0, "expected inv_mean in (0, 1) for beta=3, got %.6f", inv_m);
    double sum = 0.0;
    for (float v : w) sum += (double) v;
    const double mean = sum / (double) w.size();
    TCHECK(std::fabs(mean - 1.0) < 1e-6, "unmasked normalized weight mean must be 1.0, got %.8f", mean);
    // Strict monotonicity across p = 0.10 < 0.50 < 0.80 < 0.85 < 0.90 < 0.95 < 0.99
    for (size_t i = 0; i < 6; ++i) {
        TCHECK(w[i + 1] > w[i], "weight must increase monotonically with p_top1 at idx %zu", i);
    }
    // Check ratio at p=0.95 vs p=0.10 (~ 1 + 3*sig(2) vs 1 + 3*sig(-15) -> ~3.64x)
    const double ratio = (double) w[5] / (double) w[0];
    TCHECK(ratio > 3.5 && ratio < 3.8, "expected w(0.95)/w(0.10) ~ 3.64, got %.4f", ratio);

    // Masked normalization: active mean == 1.0, inactive == 0.0f
    const double inv_mm = amp::amp_polish_normalize_tail_weights(p0, &mask, 3.0, 0.85, 0.05, w);
    TCHECK(inv_mm > 0.0, "masked inv_mean > 0");
    double asum = 0.0;
    size_t n_act = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        if (mask[i]) { asum += (double) w[i]; ++n_act; }
        else TCHECK(w[i] == 0.0f, "masked-out token must have weight 0.0f");
    }
    TCHECK(std::fabs(asum / (double) n_act - 1.0) < 1e-6, "active masked mean must be 1.0, got %.8f", asum / (double) n_act);

    // beta == 0 -> exact 1.0f active, inv_mean == 1.0
    const double inv_z = amp::amp_polish_normalize_tail_weights(p0, &mask, 0.0, 0.85, 0.05, w);
    TCHECK(inv_z == 1.0, "beta=0 inv_mean must be exact 1.0");
    for (size_t i = 0; i < w.size(); ++i) {
        TCHECK(w[i] == (mask[i] ? 1.0f : 0.0f), "beta=0 weights must be exact 1.0f/0.0f");
    }

    std::printf("[PASS] test_tail_weight_normalization\n");
}

// 3. Exact flip_p90 counter.
static void test_flip_p90_counter() {
    amp::AmpPolishFlipP90Counter ctr;
    // Below 0.90: must NOT count even if flipped
    ctr.add_token(0.8999, 5, 9);
    ctr.add_token(0.50, 2, 2);
    TCHECK(ctr.n_p90 == 0 && ctr.n_flips == 0 && ctr.rate() == 0.0, "sub-0.90 tokens must be ignored");

    // At/above 0.90: 3 agree, 2 flip -> 2/5 = 0.40
    ctr.add_token(0.90, 10, 10);
    ctr.add_token(0.95, 11, 12); // flip
    ctr.add_token(0.99, 13, 13);
    ctr.add_token(0.91, 14, 14);
    ctr.add_token(0.98, 15, 0);  // flip
    TCHECK(ctr.n_p90 == 5 && ctr.n_flips == 2, "expected 2/5 flips, got %llu/%llu",
           (unsigned long long) ctr.n_flips, (unsigned long long) ctr.n_p90);
    TCHECK(std::fabs(ctr.rate() - 0.4) < 1e-12, "expected rate 0.4, got %.12f", ctr.rate());

    std::printf("[PASS] test_flip_p90_counter\n");
}

// 4. MoE hit-normalized LR scaling (Qwen 4 35B-A3B 8/256 = 3.125% routing rate) + tensor name classifier.
static void test_moe_hit_normalized_lr() {
    // Tensor name classification: routed experts vs always-active shared experts / attention / GDN / HC / lm_head
    TCHECK(amp::amp_polish_is_moe_tensor_name("blk.0.ffn_down_exps.weight"), "3D routed down_exps must match");
    TCHECK(amp::amp_polish_is_moe_tensor_name("blk.17.ffn_gate_exps_b3.weight"), "bucketed routed _exps_b3 must match");
    TCHECK(!amp::amp_polish_is_moe_tensor_name("blk.0.ffn_down_shexp.weight"), "shared expert must NOT match routed MoE");
    TCHECK(!amp::amp_polish_is_moe_tensor_name("blk.3.attn_qkv.weight"), "GDN/attn must NOT match routed MoE");
    TCHECK(!amp::amp_polish_is_moe_tensor_name("blk.3.attn_hc_alpha.weight"), "hyper-connection must NOT match routed MoE");
    TCHECK(!amp::amp_polish_is_moe_tensor_name("output.weight"), "lm_head must NOT match routed MoE");

    // Legacy config: mult=1.0, hit_norm=false -> always exact 1.0
    const amp::AmpPolishMoeLrConfig legacy_cfg = { 1.0, false, 8.0 };
    TCHECK(amp::amp_polish_moe_expert_lr_mult(64, 2048, legacy_cfg) == 1.0, "legacy moe_lr must be 1.0");
    TCHECK(amp::amp_polish_moe_expert_lr_mult(0, 2048, legacy_cfg) == 1.0, "legacy zero-hit must be 1.0");

    // Fixed multiplier (4x) and sub-1 multiplier (0.5x)
    const amp::AmpPolishMoeLrConfig fixed_cfg = { 4.0, false, 8.0 };
    TCHECK(amp::amp_polish_moe_expert_lr_mult(64, 2048, fixed_cfg) == 4.0, "fixed 4x on active expert");
    TCHECK(amp::amp_polish_moe_expert_lr_mult(0, 2048, fixed_cfg) == 1.0, "zero-hit expert must never be boosted");
    const amp::AmpPolishMoeLrConfig shrink_cfg = { 0.5, false, 8.0 };
    TCHECK(amp::amp_polish_moe_expert_lr_mult(0, 2048, shrink_cfg) == 0.5, "zero-hit expert must respect mult < 1");

    // Hit-normalized Qwen 4 35B-A3B: T_step = 2048, 8/256 routing -> avg 64 hits => sqrt(32) = 5.65685x
    const amp::AmpPolishMoeLrConfig hn_cfg = { 1.0, true, 8.0 };
    const double m_avg  = amp::amp_polish_moe_expert_lr_mult(64, 2048, hn_cfg);
    const double m_hot  = amp::amp_polish_moe_expert_lr_mult(512, 2048, hn_cfg);
    const double m_cold = amp::amp_polish_moe_expert_lr_mult(10, 2048, hn_cfg);
    const double m_zero = amp::amp_polish_moe_expert_lr_mult(0, 2048, hn_cfg);
    const double m_loop = amp::amp_polish_moe_expert_lr_mult(4096, 2048, hn_cfg); // looped MoE: hits > T_step
    TCHECK(std::fabs(m_avg - std::sqrt(32.0)) < 1e-9, "avg 8/256 expert mult must be sqrt(32)=5.657, got %.6f", m_avg);
    TCHECK(std::fabs(m_hot - 2.0) < 1e-9, "hot 25%% expert mult must be 2.0, got %.6f", m_hot);
    TCHECK(m_cold == 8.0, "cold expert must clamp safely at max_mult=8.0, got %.6f", m_cold);
    TCHECK(m_zero == 1.0, "zero-hit expert must stay 1.0, got %.6f", m_zero);
    TCHECK(m_loop == 1.0, "looped hits > T_step must floor at 1.0, got %.6f", m_loop);

    std::printf("[PASS] test_moe_hit_normalized_lr\n");
}

// 5. Dual-slice validation gate: MUST reject a synthetic step that improves 7-domain general KL
//    while hurting Coding/Agentic KL or flip_p90! Also tests val flip_p90 guard & LLAMA_DEFAULTS=legacy.
static void test_dual_slice_coding_guard_and_legacy_env() {
    amp::AmpPolishDualGuardConfig cfg;
    cfg.guard_val_kl           = true;
    cfg.guard_val_kl_tol       = 0.0;
    cfg.guard_val_flip_p90     = true;
    cfg.guard_val_flip_p90_tol = 0.0;
    cfg.guard_coding_kl        = true;
    cfg.guard_coding_kl_tol    = 0.0;
    cfg.guard_coding_flip_p90  = true;
    cfg.guard_coding_flip_p90_tol = 0.0;

    // Baseline: 7-domain val KL=0.050, flip_p90=0.40%; Coding guard KL=0.030, flip_p90=0.20%
    const amp::AmpPolishDualSliceSnapshot base = { 0.050, 0.0040, 5000, true, 0.030, 0.0020, 2000 };

    // Case A: Both 7-domain and Coding improve -> ACCEPT
    const amp::AmpPolishDualSliceSnapshot good = { 0.042, 0.0025, 5000, true, 0.028, 0.0015, 2000 };
    const auto r_good = amp::amp_polish_eval_dual_slice_gate(good, base, cfg);
    TCHECK(r_good.ok && r_good.reject_tag().empty(), "expected ACCEPT when both 7-domain and coding improve");

    // Case B: 7-domain KL drops massively (-20%) and 7-domain flips drop (-50%),
    //         BUT Coding KL regresses (+5%: 0.030 -> 0.0315) -> MUST REJECT!
    const amp::AmpPolishDualSliceSnapshot nuke_code_kl = { 0.040, 0.0020, 5000, true, 0.0315, 0.0020, 2000 };
    const auto r_nuke_kl = amp::amp_polish_eval_dual_slice_gate(nuke_code_kl, base, cfg);
    TCHECK(!r_nuke_kl.ok && r_nuke_kl.val_kl_ok && r_nuke_kl.val_flip_ok && !r_nuke_kl.coding_kl_ok && r_nuke_kl.coding_flip_ok,
           "expected REJECT when 7-domain drops but coding KL regresses");
    TCHECK(r_nuke_kl.reject_tag() == " [CODING-KL-GUARD REJECT]",
           "unexpected reject tag: '%s'", r_nuke_kl.reject_tag().c_str());

    // Case C: 7-domain improves, Coding KL flat, BUT Coding flip_p90 regresses (0.20% -> 0.35%) -> MUST REJECT!
    const amp::AmpPolishDualSliceSnapshot nuke_code_flip = { 0.041, 0.0020, 5000, true, 0.0295, 0.0035, 2000 };
    const auto r_nuke_fl = amp::amp_polish_eval_dual_slice_gate(nuke_code_flip, base, cfg);
    TCHECK(!r_nuke_fl.ok && !r_nuke_fl.coding_flip_ok && r_nuke_fl.coding_kl_ok,
           "expected REJECT when coding flip_p90 regresses");
    TCHECK(r_nuke_fl.reject_tag() == " [CODING-FLIP90-GUARD REJECT]",
           "unexpected reject tag: '%s'", r_nuke_fl.reject_tag().c_str());

    // Case D: Primary val KL drops, Coding improves, BUT primary val flip_p90 regresses -> MUST REJECT!
    const amp::AmpPolishDualSliceSnapshot val_flip_reg = { 0.045, 0.0055, 5000, true, 0.029, 0.0015, 2000 };
    const auto r_vfl = amp::amp_polish_eval_dual_slice_gate(val_flip_reg, base, cfg);
    TCHECK(!r_vfl.ok && !r_vfl.val_flip_ok && r_vfl.val_kl_ok && r_vfl.coding_kl_ok,
           "expected REJECT when primary val flip_p90 regresses");

    // Case E: Tolerance allows tiny 0.05 pp flip_p90 jitter when configured
    amp::AmpPolishDualGuardConfig cfg_tol = cfg;
    cfg_tol.guard_val_flip_p90_tol = 0.0005;
    const amp::AmpPolishDualSliceSnapshot tiny_jitter = { 0.045, 0.0044, 5000, true, 0.029, 0.0020, 2000 };
    TCHECK(amp::amp_polish_eval_dual_slice_gate(tiny_jitter, base, cfg_tol).ok,
           "flip_p90 within configured tolerance should pass");

    // Case F: LLAMA_DEFAULTS=legacy override forces all new tail/MoE knobs to legacy defaults
    set_env_var("LLAMA_DEFAULTS", "legacy");
    double beta = 3.0, tmw = 0.25, mlr = 4.0;
    bool hn = true, gfl = true;
    int32_t esp = 3;
    const bool overridden = amp::amp_polish_apply_legacy_env_overrides(beta, tmw, mlr, hn, gfl, esp);
    TCHECK(overridden && beta == 0.0 && tmw == 0.0 && mlr == 1.0 && !hn && !gfl && esp == 0,
           "LLAMA_DEFAULTS=legacy must reset all tail/MoE options to legacy values");
    set_env_var("LLAMA_DEFAULTS", nullptr);
    beta = 3.0;
    TCHECK(!amp::amp_polish_apply_legacy_env_overrides(beta, tmw, mlr, hn, gfl, esp) && beta == 3.0,
           "unset LLAMA_DEFAULTS must leave options untouched");

    // Case G: Fail-closed coding guard option validation & checkpoint resume live coding-eval failure
    {
        std::string err;
        TCHECK(!amp::amp_polish_validate_coding_guard_opts(false, true, false, &err),
               "coding KL gate without corpus must fail closed");
        TCHECK(!amp::amp_polish_validate_coding_guard_opts(false, false, true, &err),
               "coding flip_p90 gate without corpus must fail closed");
        TCHECK(!amp::amp_polish_validate_coding_guard_opts(true, false, false, &err),
               "coding corpus with both gates disabled must fail closed");
        TCHECK(amp::amp_polish_validate_coding_guard_opts(true, true, false, &err),
               "coding corpus + KL gate must pass validation");
        TCHECK(amp::amp_polish_validate_coding_guard_opts(false, false, false, &err),
               "no coding corpus + no coding gates must pass validation");

        // Verify amp_run_kl_polish itself rejects coding gate without corpus and corpus without gate
        amp::AmpKlPolishOptions bad_no_corpus;
        bad_no_corpus.teacher_model_path = "/nonexistent/teacher.gguf";
        bad_no_corpus.student_gguf_path  = "/nonexistent/student.gguf";
        bad_no_corpus.guard_coding_kl    = true;
        const auto s1 = amp::amp_run_kl_polish(bad_no_corpus);
        TCHECK(!s1.ok && s1.error_msg.find("guard-coding-text") != std::string::npos,
               "amp_run_kl_polish must reject coding gate without corpus (got '%s')", s1.error_msg.c_str());

        amp::AmpKlPolishOptions bad_no_gate;
        bad_no_gate.teacher_model_path = "/nonexistent/teacher.gguf";
        bad_no_gate.student_gguf_path  = "/nonexistent/student.gguf";
        bad_no_gate.guard_coding_text  = "int main() { return 0; }";
        const auto s2 = amp::amp_run_kl_polish(bad_no_gate);
        TCHECK(!s2.ok && s2.error_msg.find("disabled") != std::string::npos,
               "amp_run_kl_polish must reject coding corpus with both gates disabled (got '%s')", s2.error_msg.c_str());

        // Resume check: primary val OK but coding guard live re-eval FAILED -> MUST fail closed!
        TCHECK(!amp::amp_polish_resume_evals_valid(/*val_ok=*/true, /*coding_active=*/true, /*coding_ok=*/false),
               "resume with failed coding guard eval must fail closed");
        TCHECK(amp::amp_polish_resume_evals_valid(/*val_ok=*/true, /*coding_active=*/true, /*coding_ok=*/true),
               "resume with both evals ok must pass");
        TCHECK(amp::amp_polish_resume_evals_valid(/*val_ok=*/true, /*coding_active=*/false, /*coding_ok=*/false),
               "resume with coding guard inactive must pass when primary val ok");
        TCHECK(!amp::amp_polish_resume_evals_valid(/*val_ok=*/false, /*coding_active=*/false, /*coding_ok=*/false),
               "resume with primary val failed must fail closed");
    }

    std::printf("[PASS] test_dual_slice_coding_guard_and_legacy_env\n");
}

int main() {
    test_tail_loss_and_grad_fd();
    test_tail_weight_normalization();
    test_flip_p90_counter();
    test_moe_hit_normalized_lr();
    test_dual_slice_coding_guard_and_legacy_env();
    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("ALL test-polish-tail CHECKS PASSED\n");
    return 0;
}
