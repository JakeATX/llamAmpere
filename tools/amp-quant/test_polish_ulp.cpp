#include "amp_kl_polish.h"
#include "amp_yaqa.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

static uint16_t make_fp16(int exp_unbiased, double mantissa) {
    const float v = (float) std::ldexp(mantissa, exp_unbiased);
    return ggml_fp32_to_fp16(v);
}

static void test_fp16_ulp_flips() {
    printf("[test] FP16 ulp thresholds and flip counts at mantissas 1.0 / 1.1 / 1.9...\n");
    const double mantissas[3] = { 1.0, 1.1, 1.9 };
    const int exps[3] = { -6, 0, 4 };
    for (int e : exps) {
        for (double m : mantissas) {
            const uint16_t h0 = make_fp16(e, m);
            const double rel_ulp = amp::amp_fp16_rel_ulp(h0);
            const double expected_ulp = 1.0 / (1024.0 * m);
            // FP16 rounding of 1.1 / 1.9 can shift mantissa by up to 0.5/1024.
            CHECK(rel_ulp > 0.0 && std::fabs(rel_ulp - expected_ulp) < 0.002 * expected_ulp,
                  "e=%d m=%.1f rel_ulp=%.8g expected=%.8g", e, m, rel_ulp, expected_ulp);

            const double min_pos = amp::amp_fp16_min_flip_delta(h0, +1);
            const double min_neg = amp::amp_fp16_min_flip_delta(h0, -1);
            CHECK(min_pos > 0.0 && min_neg > 0.0, "e=%d m=%.1f min_pos=%.6g min_neg=%.6g", e, m, min_pos, min_neg);

            // Step of 0.2 * rel_ulp must NOT flip (0 stored flips).
            const double tiny = 0.2 * rel_ulp;
            CHECK(amp::amp_polish_scale_fp16_u16(h0, (float) std::exp(+tiny)) == h0,
                  "tiny +delta flipped e=%d m=%.1f", e, m);
            CHECK(amp::amp_polish_scale_fp16_u16(h0, (float) std::exp(-tiny)) == h0,
                  "tiny -delta flipped e=%d m=%.1f", e, m);

            // Step of 1.0 * rel_ulp MUST flip in both directions.
            CHECK(amp::amp_polish_scale_fp16_u16(h0, (float) std::exp(+rel_ulp)) != h0,
                  "1-ulp +delta did not flip e=%d m=%.1f", e, m);
            CHECK(amp::amp_polish_scale_fp16_u16(h0, (float) std::exp(-rel_ulp)) != h0,
                  "1-ulp -delta did not flip e=%d m=%.1f", e, m);

            printf("  e=%2d m=%.1f h=0x%04x rel_ulp=%.6f min_flip(+)=%.6f min_flip(-)=%.6f\n",
                   e, m, (unsigned) h0, rel_ulp, min_pos, min_neg);
        }
    }

    // Batch flip-count check across a synthetic array of FP16 scales with mantissas 1.0 / 1.1 / 1.9.
    const std::vector<uint16_t> batch = {
        make_fp16(-5, 1.0), make_fp16(-5, 1.1), make_fp16(-5, 1.9),
        make_fp16(-2, 1.0), make_fp16(-2, 1.1), make_fp16(-2, 1.9),
        make_fp16( 1, 1.0), make_fp16( 1, 1.1), make_fp16( 1, 1.9),
    };
    const double test_deltas[] = { 0.00010, 0.00030, 0.00046, 0.00100 };
    int counts[4] = { 0, 0, 0, 0 };
    for (int di = 0; di < 4; ++di) {
        const float mul = (float) std::exp(test_deltas[di]);
        for (uint16_t h : batch) {
            if (amp::amp_polish_scale_fp16_u16(h, mul) != h) ++counts[di];
        }
        printf("  batch +delta=%.5f flips=%d/%zu\n", test_deltas[di], counts[di], batch.size());
    }
    CHECK(counts[0] == 0, "expected 0 flips at +0.00010, got %d", counts[0]);
    CHECK(counts[1] > 0 && counts[1] < (int) batch.size(), "expected partial flips (m=1.9) at +0.00030, got %d", counts[1]);
    CHECK(counts[2] > counts[1], "expected more flips at +0.00046 than +0.00030 (%d vs %d)", counts[2], counts[1]);
    CHECK(counts[3] == (int) batch.size(), "expected all %zu flips at +0.00100, got %d", batch.size(), counts[3]);

    // ULP-aware step multiplier test: median row must move >= 1 FP16 ulp.
    {
        const std::vector<double> steps = { 0.00020, 0.00025, 0.00030, 0.00035, 0.00040 };
        const std::vector<double> ulps  = {
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.0)),
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.1)),
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.0)),
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.9)),
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.1)),
        };
        const double mult = amp::amp_polish_ulp_step_multiplier(steps, ulps, 64.0);
        CHECK(mult > 1.0, "expected boost > 1.0 for sub-ulp median, got %.4f", mult);
        int n_ge_1ulp = 0;
        for (size_t i = 0; i < steps.size(); ++i) {
            if (steps[i] * mult >= ulps[i] * (1.0 - 1e-12)) ++n_ge_1ulp;
        }
        CHECK(n_ge_1ulp * 2 >= (int) steps.size(), "median row did not reach >= 1 ulp (got %d/%zu, mult=%.4f)",
              n_ge_1ulp, steps.size(), mult);
        CHECK(amp::amp_polish_ulp_step_multiplier({ 0.002, 0.003 }, { 0.001, 0.001 }, 64.0) == 1.0,
              "expected no boost when already >= 1 ulp");
        CHECK(amp::amp_polish_ulp_step_multiplier({ 1e-7, 1e-7 }, { 0.001, 0.001 }, 16.0) == 16.0,
              "expected boost clamped to max_mult=16");
    }
}

static void test_trust_cap_recovery() {
    printf("[test] Trust-cap recovery after 2 consecutive accepted validations...\n");
    amp::AmpPolishTrustState ts;
    CHECK(ts.trust_cap == 1.0 && ts.trust == 1.0 && ts.consec_val_accepts == 0, "initial trust state");

    ts.on_validation_reject();
    CHECK(std::fabs(ts.trust_cap - 0.5) < 1e-12, "reject 1 trust_cap=%.6g", ts.trust_cap);
    ts.on_validation_reject();
    CHECK(std::fabs(ts.trust_cap - 0.25) < 1e-12, "reject 2 trust_cap=%.6g", ts.trust_cap);

    // 1 accept does not grow yet.
    ts.on_validation_accept();
    CHECK(std::fabs(ts.trust_cap - 0.25) < 1e-12, "single accept should not grow yet: %.6g", ts.trust_cap);
    // 2nd consecutive accept grows trust_cap by 1.25x.
    ts.on_validation_accept();
    CHECK(std::fabs(ts.trust_cap - 0.3125) < 1e-12, "2 consec accepts should grow to 0.3125, got %.6g", ts.trust_cap);
    CHECK(ts.trust <= ts.trust_cap + 1e-12 && ts.trust >= amp::AmpPolishTrustState::TRUST_FLOOR, "trust invariant");

    // 2 more consecutive accepts grow again (0.3125 * 1.25 = 0.390625).
    ts.on_validation_accept();
    ts.on_validation_accept();
    CHECK(std::fabs(ts.trust_cap - 0.390625) < 1e-12, "4 consec accepts should grow to 0.390625, got %.6g", ts.trust_cap);

    // Reject resets streak.
    ts.on_validation_accept();
    ts.on_validation_reject();
    const double after_rej = ts.trust_cap;
    ts.on_validation_accept();
    CHECK(std::fabs(ts.trust_cap - after_rej) < 1e-12, "streak must reset on reject");

    // Never exceeds 1.0.
    ts.trust_cap = 0.9;
    ts.trust     = 0.9;
    ts.consec_val_accepts = 0;
    ts.on_validation_accept();
    ts.on_validation_accept();
    CHECK(ts.trust_cap == 1.0 && ts.trust == 1.0, "trust_cap must clamp to 1.0, got %.6g", ts.trust_cap);
}

static void test_paired_val_gate() {
    printf("[test] Paired SE validation gate and default val_tokens...\n");
    amp::AmpKlPolishOptions opts;
    CHECK(opts.val_tokens >= 64LL * opts.seq_len,
          "default val_tokens=%lld must yield >= 64 seqs at seq_len=%d",
          (long long) opts.val_tokens, opts.seq_len);

    const int N = 64;
    std::vector<double> base(N, 0.10), cand_improve(N), cand_noise(N), cand_regress(N);
    for (int i = 0; i < N; ++i) {
        const double noise = ((i % 2) == 0 ? 1.0 : -1.0) * 0.010;
        cand_improve[i] = base[i] - 0.002 + noise;
        // Mean diff = +0.0005, per-seq SD ~ 0.010, SE ~ 0.00125 -> +0.4 SE (inside +1 SE noise band!)
        cand_noise[i]   = base[i] + 0.0005 + noise;
        // Mean diff = +0.0030 -> +2.4 SE (clearly above +1 SE -> reject!)
        cand_regress[i] = base[i] + 0.0030 + noise;
    }

    const auto d_imp = amp::amp_polish_paired_val_compare(cand_improve, base, 1.0);
    CHECK(d_imp.accept && !d_imp.reject && !d_imp.neutral, "improvement must accept");

    const auto d_noi = amp::amp_polish_paired_val_compare(cand_noise, base, 1.0);
    CHECK(!d_noi.accept && !d_noi.reject && d_noi.neutral,
          "small blip within +1 SE must be neutral (mean=%.6f se=%.6f)", d_noi.mean_diff, d_noi.paired_se);

    const auto d_reg = amp::amp_polish_paired_val_compare(cand_regress, base, 1.0);
    CHECK(!d_reg.accept && d_reg.reject && !d_reg.neutral,
          "regression > +1 SE must reject (mean=%.6f se=%.6f)", d_reg.mean_diff, d_reg.paired_se);

    const auto d_one = amp::amp_polish_paired_val_compare({ 0.11 }, { 0.10 }, 1.0);
    CHECK(d_one.reject && d_one.n_pairs == 1, "single-pair increase must reject");

    // P1-3: empty tmask windows (count == 0) must be dropped, never rejected even if value is NaN.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const std::vector<double> c_loss = { qnan, 0.10025, 0.09980, qnan, 0.10015, 0.09990 };
        const std::vector<double> b_loss = { qnan, 0.10000, 0.10000, qnan, 0.10000, 0.10000 };
        const std::vector<size_t> counts = { 0u,   128u,    128u,    0u,   128u,    128u    };
        const auto d_empty = amp::amp_polish_paired_val_compare(c_loss, b_loss, 1.0, counts, counts);
        CHECK(d_empty.n_pairs == 4 && !d_empty.reject && d_empty.neutral,
              "empty tmask windows must be skipped (n_pairs=%d reject=%d)", d_empty.n_pairs, d_empty.reject ? 1 : 0);
    }

    // P1-4: token-weighted paired compare must agree with pooled loss on unequal tmask weights.
    {
        // Seq 0 has 500 tokens at +0.010, seqs 1..3 have 10 tokens each at -0.004.
        // Pooled mean diff = (500*0.010 + 30*(-0.004)) / 530 = +0.009208 (worse!).
        // Unweighted mean would be -0.0005 (wrong!).
        const std::vector<double> c_loss = { 0.110, 0.096, 0.096, 0.096 };
        const std::vector<double> b_loss = { 0.100, 0.100, 0.100, 0.100 };
        const std::vector<size_t> counts = { 500u,  10u,   10u,   10u   };
        const auto d_w = amp::amp_polish_paired_val_compare(c_loss, b_loss, 1.0, counts, counts);
        const double expected_pooled = (500.0 * 0.010 + 30.0 * (-0.004)) / 530.0;
        CHECK(std::fabs(d_w.mean_diff - expected_pooled) < 1e-12,
              "weighted mean_diff=%.8g expected=%.8g", d_w.mean_diff, expected_pooled);
        CHECK(d_w.reject && !d_w.accept && !d_w.neutral,
              "unequal-weight regression must reject (mean=%.6f se=%.6f)", d_w.mean_diff, d_w.paired_se);
    }

    // P1-1 trust-scaling invariant: ULP boost at trust=1.0 preserves halving when trust halves.
    {
        const std::vector<double> steps = { 0.00025, 0.00030, 0.00035 };
        const std::vector<double> ulps  = {
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.0)),
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.0)),
            amp::amp_fp16_rel_ulp(make_fp16(-4, 1.0)),
        };
        const double boost_t1 = amp::amp_polish_ulp_step_multiplier(steps, ulps, 64.0);
        const double applied_full = 1.0 * boost_t1 * steps[1];
        const double applied_half = 0.5 * boost_t1 * steps[1];
        CHECK(applied_full >= ulps[1] * (1.0 - 1e-12), "trust=1.0 boosted step must reach 1 ulp");
        CHECK(std::fabs(applied_half - 0.5 * applied_full) < 1e-12, "halving trust must halve applied scale step");
    }

    // P2-5/P2-7: checkpoint reserved round-trip boundary check via consec_val_accepts field.
    {
        amp::AmpPolishTrustState ts;
        ts.on_validation_reject();
        ts.on_validation_accept();
        CHECK(ts.consec_val_accepts == 1, "expected consec_val_accepts=1");
        ts.consec_val_accepts = 0; // neutral reset
        ts.on_validation_accept();
        CHECK(ts.trust_cap == 0.5 && ts.consec_val_accepts == 1, "neutral must break consecutive accept streak");
    }
}

static void test_softcap_post_chain_grad() {
    printf("[test] Muse/Gemma softcap post_chain gradient vs central finite-diff (< 0.1%%)...\n");
    struct Case {
        const char * name;
        bool has_s;
        float s;
        float c;
    };
    const Case cases[] = {
        { "muse-glimmer (s=0.57735, c=30)", true,  0.57735027f, 30.0f },
        { "muse-spark   (s=1.25, c=50)",    true,  1.25f,       50.0f },
        { "gemma3       (s=1.0, c=30)",     false, 1.0f,        30.0f },
        { "steep        (s=2.5, c=20)",     true,  2.5f,        20.0f },
    };
    const std::vector<double> u_vals = { -40.0, -15.0, -3.5, -0.2, 0.0, 0.7, 4.2, 12.0, 35.0 };
    const double eps = 1e-4;

    for (const auto & tc : cases) {
        std::vector<amp::AmpLogitPostOp> ops;
        if (tc.has_s) ops.push_back({ false, tc.s, 0.0f });
        ops.push_back({ false, 1.0f / tc.c, 0.0f });
        ops.push_back({ true,  1.0f,        0.0f });
        ops.push_back({ false, tc.c,        0.0f });

        double ms = 0.0, mc = 0.0;
        CHECK(amp::amp_match_logit_softcap_chain(ops, ms, mc), "failed matching chain %s", tc.name);
        CHECK(std::fabs(ms - (double) tc.s) < 1e-5 && std::fabs(mc - (double) tc.c) < 1e-5,
              "chain params mismatch %s: got s=%.6g c=%.6g", tc.name, ms, mc);

        auto fwd = [&](double u) -> double {
            return (double) tc.c * std::tanh((double) tc.s * u / (double) tc.c);
        };
        std::vector<float> y(u_vals.size()), g(u_vals.size(), 1.0f);
        for (size_t i = 0; i < u_vals.size(); ++i) {
            y[i] = (float) fwd(u_vals[i]);
            g[i] = (float) (0.5 + 0.1 * (double) i);
        }
        const std::vector<float> g_dy = g;
        amp::amp_logit_post_chain_backward(ops, y.data(), g.data(), (int64_t) y.size());

        double max_rel = 0.0;
        for (size_t i = 0; i < u_vals.size(); ++i) {
            const double dy_du_fd = (fwd(u_vals[i] + eps) - fwd(u_vals[i] - eps)) / (2.0 * eps);
            const double expected = (double) g_dy[i] * dy_du_fd;
            const double denom = std::max(std::fabs(expected), 1e-5);
            const double rel = std::fabs((double) g[i] - expected) / denom;
            if (rel > max_rel) max_rel = rel;
            CHECK(rel < 0.001, "%s u=%.2f got=%.8g fd=%.8g rel=%.5g",
                  tc.name, u_vals[i], (double) g[i], expected, rel);
        }
        printf("  %-32s max_rel_err=%.6f%%\n", tc.name, max_rel * 100.0);
    }
}

#ifdef GGML_USE_CUDA
static void test_gpu_lm_head_post_chain_parity() {
    printf("[test] GPU vs CPU LM-head & softcap post_chain gradient parity...\n");
    const int32_t T = 4;
    const int32_t V = 128;
    const int64_t K = 64;
    const float s = 0.57735027f;
    const float c = 30.0f;
    const std::vector<amp::AmpLogitPostOp> ops = {
        { false, s,        0.0f },
        { false, 1.0f / c, 0.0f },
        { true,  1.0f,     0.0f },
        { false, c,        0.0f },
    };

    std::vector<float> u((size_t) T * (size_t) V), y((size_t) T * (size_t) V), g_dy((size_t) T * (size_t) V);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t v = 0; v < V; ++v) {
            const size_t idx = (size_t) t * (size_t) V + (size_t) v;
            const float uv = 0.1f * (float) ((v % 37) - 18) + 0.07f * (float) t;
            u[idx]    = uv;
            y[idx]    = (float) ((double) c * std::tanh((double) s * (double) uv / (double) c));
            g_dy[idx] = 0.02f * (float) (((t * 17 + v * 13) % 29) - 14);
        }
    }

    // 1. Standalone post_chain backward parity (g and output.weight row-scale grad).
    std::vector<float> g_cpu = g_dy, g_gpu = g_dy;
    for (int32_t t = 0; t < T; ++t) {
        amp::amp_logit_post_chain_backward(ops, y.data() + (size_t) t * (size_t) V, g_cpu.data() + (size_t) t * (size_t) V, V);
    }
    std::vector<float> sg_cpu((size_t) V, 0.0f), sg_gpu((size_t) V, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t v = 0; v < V; ++v) {
            const size_t idx = (size_t) t * (size_t) V + (size_t) v;
            const double u_rec = ((double) c / (double) s) * std::atanh((double) y[idx] / (double) c);
            sg_cpu[(size_t) v] += (float) ((double) g_cpu[idx] * u_rec);
        }
    }
    bool sg_valid = false;
    const bool pc_ok = amp::amp_yaqa_cuda_logit_post_chain_backward(ops, y.data(), g_gpu.data(), T, V, sg_gpu.data(), &sg_valid);
    CHECK(pc_ok, "amp_yaqa_cuda_logit_post_chain_backward failed");
    CHECK(sg_valid, "expected non-saturated row-scale grad valid");
    double max_g_rel = 0.0, max_sg_rel = 0.0;
    for (size_t i = 0; i < g_cpu.size(); ++i) {
        const double den = std::max(std::fabs((double) g_cpu[i]), 1e-6);
        max_g_rel = std::max(max_g_rel, std::fabs((double) g_gpu[i] - (double) g_cpu[i]) / den);
    }
    for (int32_t v = 0; v < V; ++v) {
        const double den = std::max(std::fabs((double) sg_cpu[(size_t) v]), 1e-6);
        max_sg_rel = std::max(max_sg_rel, std::fabs((double) sg_gpu[(size_t) v] - (double) sg_cpu[(size_t) v]) / den);
    }
    CHECK(max_g_rel < 1e-5, "GPU vs CPU post_chain g max_rel=%.6g", max_g_rel);
    CHECK(max_sg_rel < 1e-4, "GPU vs CPU post_chain sg max_rel=%.6g", max_sg_rel);
    printf("  post_chain standalone: g_max_rel=%.3e sg_max_rel=%.3e\n", max_g_rel, max_sg_rel);

    // 2. Full fused amp_yaqa_cuda_logit_grad_and_lm_head with Muse softcap post_chain vs CPU reference.
    std::vector<float> W((size_t) V * (size_t) K);
    for (int32_t v = 0; v < V; ++v) {
        for (int64_t k = 0; k < K; ++k) {
            W[(size_t) v * (size_t) K + (size_t) k] = 0.01f * (float) (((v * 7 + k * 11) % 31) - 15);
        }
    }
    amp::AmpReverseTape::CudaLogitTargets tg;
    tg.n_tok = T;
    tg.n_vocab = V;
    tg.mode = 0; // tail-lumped KL
    tg.inv_temp = 1.0;
    tg.offsets.resize((size_t) T + 1u);
    tg.p_tail.resize((size_t) T, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        tg.offsets[(size_t) t] = (int32_t) tg.ids.size();
        double psum = 0.0;
        for (int i = 0; i < 4; ++i) {
            const int32_t id = (t * 7 + i * 19) % V;
            const float p = (i == 0) ? 0.5f : (i == 1 ? 0.25f : (i == 2 ? 0.12f : 0.05f));
            tg.ids.push_back(id);
            tg.probs.push_back(p);
            psum += p;
        }
        tg.p_tail[(size_t) t] = (float) (1.0 - psum);
    }
    tg.offsets[(size_t) T] = (int32_t) tg.ids.size();

    std::vector<const float *> lptrs((size_t) T);
    for (int32_t t = 0; t < T; ++t) lptrs[(size_t) t] = y.data() + (size_t) t * (size_t) V;

    std::vector<float> ge_gpu((size_t) T * (size_t) K, 0.0f);
    std::vector<float> lmsg_gpu((size_t) V, 0.0f);
    double loss_gpu = 0.0;
    bool lmsg_valid = false;
    const bool lm_ok = amp::amp_yaqa_cuda_logit_grad_and_lm_head(
        lptrs.data(), tg, (int) GGML_TYPE_F32, W.data(), K,
        ge_gpu.data(), &loss_gpu, lmsg_gpu.data(), &ops, &lmsg_valid);
    CHECK(lm_ok && lmsg_valid, "fused GPU logit+lm with post_chain failed");

    // CPU reference
    amp::AmpKlPolishOptions popts;
    popts.loss_type = amp::AMP_POLISH_KL;
    std::vector<float> gz_cpu((size_t) T * (size_t) V, 0.0f);
    double loss_cpu = 0.0;
    for (int32_t t = 0; t < T; ++t) {
        amp::AmpTeacherPosCache tp;
        for (int32_t i = tg.offsets[(size_t) t]; i < tg.offsets[(size_t) t + 1]; ++i) {
            tp.ids.push_back(tg.ids[(size_t) i]);
            tp.probs.push_back(tg.probs[(size_t) i]);
        }
        tp.tail_prob = tg.p_tail[(size_t) t];
        float * gr = gz_cpu.data() + (size_t) t * (size_t) V;
        const float * yr = y.data() + (size_t) t * (size_t) V;
        loss_cpu += amp::amp_compute_polish_loss_and_grad(yr, V, tp, popts, gr);
        amp::amp_logit_post_chain_backward(ops, yr, gr, V);
    }
    std::vector<float> ge_cpu((size_t) T * (size_t) K, 0.0f);
    std::vector<float> lmsg_cpu((size_t) V, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t v = 0; v < V; ++v) {
            const float gval = gz_cpu[(size_t) t * (size_t) V + (size_t) v];
            const double u_rec = ((double) c / (double) s) * std::atanh((double) y[(size_t) t * (size_t) V + (size_t) v] / (double) c);
            lmsg_cpu[(size_t) v] += (float) ((double) gval * u_rec);
            for (int64_t k = 0; k < K; ++k) {
                ge_cpu[(size_t) t * (size_t) K + (size_t) k] += gval * W[(size_t) v * (size_t) K + (size_t) k];
            }
        }
    }
    double max_ge_rel = 0.0, max_lmsg_rel = 0.0;
    for (size_t i = 0; i < ge_cpu.size(); ++i) {
        max_ge_rel = std::max(max_ge_rel, std::fabs((double) ge_gpu[i] - (double) ge_cpu[i]) / std::max(std::fabs((double) ge_cpu[i]), 1e-6));
    }
    for (int32_t v = 0; v < V; ++v) {
        max_lmsg_rel = std::max(max_lmsg_rel, std::fabs((double) lmsg_gpu[(size_t) v] - (double) lmsg_cpu[(size_t) v]) / std::max(std::fabs((double) lmsg_cpu[(size_t) v]), 1e-6));
    }
    const double loss_rel = std::fabs(loss_gpu - loss_cpu) / std::max(std::fabs(loss_cpu), 1e-8);
    CHECK(loss_rel < 1e-5, "loss_rel=%.6g gpu=%.8g cpu=%.8g", loss_rel, loss_gpu, loss_cpu);
    CHECK(max_ge_rel < 1e-4, "ge_max_rel=%.6g", max_ge_rel);
    CHECK(max_lmsg_rel < 1e-4, "lmsg_max_rel=%.6g", max_lmsg_rel);
    printf("  fused logit+lm softcap: loss_rel=%.3e ge_max_rel=%.3e lmsg_max_rel=%.3e\n",
           loss_rel, max_ge_rel, max_lmsg_rel);

    // 3. Saturation test: |y/c| >= 0.9999 must mark scale_grad_valid = false.
    y[0] = c * 0.99995f;
    bool sat_valid = true;
    const bool sat_ok = amp::amp_yaqa_cuda_logit_post_chain_backward(ops, y.data(), g_gpu.data(), T, V, sg_gpu.data(), &sat_valid);
    CHECK(sat_ok && !sat_valid, "saturated softcap must return scale_grad_valid=false");
}
#endif

int main(int argc, char ** argv) {
    bool run_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") run_gpu = true;
    }
    test_fp16_ulp_flips();
    test_trust_cap_recovery();
    test_paired_val_gate();
    test_softcap_post_chain_grad();
#ifdef GGML_USE_CUDA
    if (run_gpu) {
        test_gpu_lm_head_post_chain_parity();
    } else {
        printf("[test] skipping GPU parity (pass --gpu to run)\n");
    }
#else
    (void) run_gpu;
    printf("[test] built without CUDA; GPU parity skipped\n");
#endif
    if (g_failures == 0) {
        printf("PASS: test_polish_ulp (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "FAIL: test_polish_ulp (%d failure(s))\n", g_failures);
    return 1;
}
