#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#include "amp_dead_neuron.h"
#include "amp_encode_provenance.h"
#include "amp_kl_polish.h"
#include "amp_portability.h"
#include "amp_reuse_gguf.h"
#include "amp_yaqa.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fails; \
    } \
} while (0)

static void test_dead_neuron_and_zero_hit() {
    printf("--- Test 1: Dead-neuron error sink guards + zero-hit expert prior floor ---\n");
    const int64_t K = 64;
    std::vector<double> diag((size_t) K, 1.0);
    diag[3] = 0.0;
    diag[17] = 0.0;
    diag[42] = 1e-9; // tiny rare-fact neuron: must NEVER be flagged dead under exact-zero rel_eps=0.0!

    amp::AmpDeadNeuronConfig cfg;
    cfg.enabled = true;
    cfg.min_obs = 1000000;
    cfg.rel_eps = 0.0;
    cfg.max_dead_frac = 0.25;

    // Gate 1: valid multi-million-token slice detects exact zeros and spares rare nonzero col 42.
    auto r_ok = amp::amp_detect_dead_cols(diag.data(), K, 1048576, false, cfg);
    CHECK(r_ok.active, "expected active mask on 1M-token slice");
    CHECK(r_ok.n_dead == 2, "expected 2 dead cols, got %lld", (long long) r_ok.n_dead);
    CHECK(r_ok.mask.size() == (size_t) K && r_ok.mask[3] == 1 && r_ok.mask[17] == 1 && r_ok.mask[42] == 0,
          "expected exact-zero cols 3,17 masked and rare col 42 preserved");

    // Gate 2: low observation count refused.
    auto r_low = amp::amp_detect_dead_cols(diag.data(), K, 50000, false, cfg);
    CHECK(!r_low.active && r_low.low_obs_skip, "expected low_obs_skip");

    // Gate 3: zero-hit expert refused even if n_obs passed artificially.
    auto r_zh = amp::amp_detect_dead_cols(diag.data(), K, 2000000, true, cfg);
    CHECK(!r_zh.active && r_zh.zero_hit_skip, "expected zero_hit_skip");

    // Gate 4: >25% dead fraction refused (degenerate calibration slice).
    std::vector<double> diag_many((size_t) K, 1.0);
    for (int64_t i = 0; i < 20; ++i) diag_many[(size_t) i] = 0.0; // 20/64 = 31.25% > 25%
    auto r_cap = amp::amp_detect_dead_cols(diag_many.data(), K, 2000000, false, cfg);
    CHECK(!r_cap.active && r_cap.frac_cap_skip, "expected frac_cap_skip");

    // Gate 5: NaN / negative rejected.
    std::vector<double> diag_bad = diag;
    diag_bad[10] = -1.0;
    auto r_bad = amp::amp_detect_dead_cols(diag_bad.data(), K, 2000000, false, cfg);
    CHECK(!r_bad.active && r_bad.bad_data_skip, "expected bad_data_skip on negative");

    // Gate 6: zero-hit expert prior floor guarantees non-zero weight and median positive trace.
    const float raw_trace[4] = { 2.0f, 0.0f, 6.0f, 4.0f };
    const float raw_freq[4]  = { 0.4f, 0.0f, 0.3f, 0.3f };
    std::vector<double> eff_t, eff_f;
    auto pst = amp::amp_apply_expert_prior_floors(eff_t, eff_f, raw_trace, raw_freq, 4, 0.05);
    CHECK(pst.n_zero_hit == 1, "expected 1 zero-hit expert, got %zu", pst.n_zero_hit);
    CHECK(std::fabs(eff_t[1] - 4.0) < 1e-9, "expected zero-hit trace floored to median positive 4.0, got %g", eff_t[1]);
    CHECK(std::fabs(eff_f[1] - 0.05) < 1e-9, "expected zero-hit freq scale floored to 0.05, got %g", eff_f[1]);
    CHECK(std::fabs(eff_f[0] - 1.6) < 1e-6, "expected positive expert freq scale preserved, got %g", eff_f[0]);

    // All-zero fallback must stay finite and non-zero.
    const float zt[3] = { 0.0f, 0.0f, 0.0f };
    const float zf[3] = { 0.0f, 0.0f, 0.0f };
    auto pst_z = amp::amp_apply_expert_prior_floors(eff_t, eff_f, zt, zf, 3, 0.05);
    CHECK(pst_z.n_zero_hit == 3 && eff_t[0] == 1.0 && std::fabs(eff_f[0] - 0.05) < 1e-9,
          "expected safe all-zero prior fallback");

    printf("  [PASS] dead-neuron guards + zero-hit prior floors\n");
}

static void test_input_scale_suh() {
    printf("--- Test 2: Input-side scaling (suh) math, FD grad check, AdamW, F32 fold, JSON export ---\n");
    const int64_t T = 8, M = 6, K = 10;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> X((size_t) (T * K)), W((size_t) (M * K)), target((size_t) (T * M));
    for (auto & v : X) v = nd(rng);
    for (auto & v : W) v = nd(rng);
    for (auto & v : target) v = nd(rng);

    auto eval_loss = [&](const std::vector<float> & delta, std::vector<float> * x_sc_out, std::vector<float> * g_x_out) -> double {
        std::vector<float> x_sc((size_t) (T * K));
        amp::amp_polish_apply_input_scale_fwd(X.data(), delta.data(), T, K, 0.25f, x_sc.data());
        std::vector<float> Y((size_t) (T * M), 0.0f), g_y((size_t) (T * M), 0.0f);
        double loss = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t m = 0; m < M; ++m) {
                double s = 0.0;
                for (int64_t k = 0; k < K; ++k) s += (double) x_sc[(size_t) (t * K + k)] * (double) W[(size_t) (m * K + k)];
                Y[(size_t) (t * M + m)] = (float) s;
                const double diff = s - (double) target[(size_t) (t * M + m)];
                loss += 0.5 * diff * diff;
                g_y[(size_t) (t * M + m)] = (float) diff;
            }
        }
        if (g_x_out) {
            g_x_out->assign((size_t) (T * K), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < K; ++k) {
                    double gx = 0.0;
                    for (int64_t m = 0; m < M; ++m) gx += (double) g_y[(size_t) (t * M + m)] * (double) W[(size_t) (m * K + k)];
                    (*g_x_out)[(size_t) (t * K + k)] = (float) gx;
                }
            }
        }
        if (x_sc_out) *x_sc_out = std::move(x_sc);
        return loss;
    };

    // Finite-difference gradient check at non-zero delta_in.
    std::vector<float> delta((size_t) K);
    for (int64_t k = 0; k < K; ++k) delta[(size_t) k] = 0.05f * std::sin((float) (k + 1));
    std::vector<float> x_sc, g_x, g_delta((size_t) K, 0.0f);
    (void) eval_loss(delta, &x_sc, &g_x);
    (void) amp::amp_polish_input_scale_grad(x_sc.data(), g_x.data(), T, K, g_delta.data(), 0.0, 1);

    const float eps = 1e-3f;
    double max_rel = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        auto dp = delta, dm = delta;
        dp[(size_t) k] += eps;
        dm[(size_t) k] -= eps;
        const double fd = (eval_loss(dp, nullptr, nullptr) - eval_loss(dm, nullptr, nullptr)) / (2.0 * (double) eps);
        const double an = (double) g_delta[(size_t) k];
        const double rel = std::fabs(an - fd) / std::max(1e-5, std::fabs(fd));
        max_rel = std::max(max_rel, rel);
    }
    CHECK(max_rel < 5e-3, "suh FD check failed: max_rel=%.6g", max_rel);

    // AdamW optimization strictly reduces loss.
    amp::AmpInputScaleState st;
    st.name = "blk.0.attn_q.weight";
    st.K = K;
    st.M = M;
    st.foldable = true;
    st.delta.assign((size_t) K, 0.0f);
    st.best_delta.assign((size_t) K, 0.0f);
    st.grad.assign((size_t) K, 0.0f);
    st.m.assign((size_t) K, 0.0f);
    st.v.assign((size_t) K, 0.0f);

    const double loss0 = eval_loss(st.delta, nullptr, nullptr);
    double loss_cur = loss0;
    for (int32_t step = 1; step <= 40; ++step) {
        std::fill(st.grad.begin(), st.grad.end(), 0.0f);
        (void) eval_loss(st.delta, &x_sc, &g_x);
        (void) amp::amp_polish_input_scale_grad(x_sc.data(), g_x.data(), T, K, st.grad.data(), 0.0, 1);
        amp::amp_polish_input_scale_adam_step(st, 0.02, 0.0, 0.25f, step);
        loss_cur = eval_loss(st.delta, nullptr, nullptr);
    }
    st.best_delta = st.delta;
    CHECK(loss_cur < loss0 * 0.99, "expected suh AdamW to reduce loss (%.6f -> %.6f)", loss0, loss_cur);

    // Exact zero-byte column fold equivalence: (x * exp(delta)) @ W^T == x @ (W * exp(delta))^T
    std::vector<float> W_fold = W;
    amp::amp_polish_fold_input_scales_f32(W_fold.data(), M, K, st.best_delta.data(), 0.25f);
    amp::amp_polish_apply_input_scale_fwd(X.data(), st.best_delta.data(), T, K, 0.25f, x_sc.data());
    double max_diff = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t m = 0; m < M; ++m) {
            double y1 = 0.0, y2 = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                y1 += (double) x_sc[(size_t) (t * K + k)] * (double) W[(size_t) (m * K + k)];
                y2 += (double) X[(size_t) (t * K + k)] * (double) W_fold[(size_t) (m * K + k)];
            }
            max_diff = std::max(max_diff, std::fabs(y1 - y2));
        }
    }
    CHECK(max_diff < 1e-6, "F32 column fold mismatch: max_diff=%.3e", max_diff);

    // JSON sidecar export round-trip check.
    const std::string jp = (std::filesystem::temp_directory_path() / "test_v0965_suh.json").string();
    std::string jerr;
    CHECK(amp::amp_polish_save_input_scales_json(jp, { st }, 0.25f, &jerr), "JSON export failed: %s", jerr.c_str());
    {
        std::ifstream ifs(jp);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(txt.find("blk.0.attn_q.weight") != std::string::npos && txt.find("\"scales\"") != std::string::npos,
              "JSON sidecar missing expected keys");
    }
    std::error_code ec;
    std::filesystem::remove(jp, ec);

    printf("  [PASS] suh FD max_rel=%.3e, AdamW loss %.4f -> %.4f, fold max_diff=%.3e\n",
           max_rel, loss0, loss_cur, max_diff);
}

static void test_p3_degraded_cal_and_shard_identity() {
    printf("--- Test P3: Degraded cal blocks release + encoder revision changes shard key ---\n");
    // 1. Degraded calibration refuses without --allow-degraded-cal and blocks release even with it.
    amp::AmpCalMetadata meta;
    meta.degraded = true;
    std::string derr;
    CHECK(!amp::amp_check_degraded_cal(meta, "fake_34p5pct.ampcal", "calibration", /*allow_degraded=*/false, &derr),
          "degraded cal must be rejected when allow_degraded=false");
    CHECK(derr.find("DEGRADED") != std::string::npos, "degraded cal rejection message must explain DEGRADED flag");
    CHECK(amp::amp_check_degraded_cal(meta, "fake_34p5pct.ampcal", "calibration", /*allow_degraded=*/true, &derr),
          "degraded cal must be allowed only with explicit waiver flag");

    amp::AmpEncodeProvenance prov;
    prov.quality = "standard";
    prov.yaqa = true;
    prov.polish = amp::AMP_POLISH_STATE_APPLIED;
    prov.draft = false;
    prov.fallback_count = 0u;
    prov.degraded_cal = false;
    prov.unverified = false;
    prov.allow_unweighted = false;
    CHECK(amp::amp_provenance_release_ok(prov), "clean provenance should be release-eligible");
    prov.degraded_cal = true;
    std::string why;
    CHECK(!amp::amp_provenance_release_ok(prov, &why), "degraded_cal=true must block release provenance");
    CHECK(why.find("degraded") != std::string::npos, "release block reason must mention degraded");

    // 2. Encoder version + aitvl revision change shard identity hash.
    auto hash_id = [](const char * enc_ver, const char * aitvl_rev) -> std::string {
        amp::Sha256 s;
        s.update_str("amp-quant-shard-v7");
        s.update_str(enc_ver);
        s.update_str(aitvl_rev);
        return amp::Sha256::to_hex(s.finish());
    };
    const std::string h_old = hash_id("enc-v1.3-v0964", "base-unversioned");
    const std::string h_new = hash_id("enc-v1.5-v097", "base-unversioned");
    const std::string h_rev = hash_id("enc-v1.5-v097", "aitvl-enc-rev-3-v097");
    CHECK(h_old != h_new, "bumping AMP_QUANT_ENCODER_VERSION must change shard key");
    CHECK(h_new != h_rev, "bumping aitvl_encoder_revision() must change shard key");

    // 3. Explicit control delimiters preserve Python "\n\n\n" inside whole documents.
    const std::string py_docs =
        "def a():\n    return 1\n\n\ndef b():\n    return 2\n<|end_of_text|>\n"
        "def c():\n    return 3\n\n\ndef d():\n    return 4\n<|end_of_text|>\n";
    const auto sp = amp::amp_split_calib_text_docs_with_delims(py_docs, true);
    CHECK(sp.size() == 2u && sp[0].text.find("\n\n\n") != std::string::npos && sp[0].trailing_control == "<|end_of_text|>",
          "explicit <|end_of_text|> must preserve Python blank lines inside whole docs");

    // 4. Autocal cache key bumped from v11 to v12 (differs from legacy v11 hash).
    {
        std::array<uint8_t, 32> msha{};
        amp::AmpCalOptions co;
        const std::string k_new = amp::amp_compute_cal_cache_hex(msha, co);
        CHECK(!k_new.empty(), "amp_compute_cal_cache_hex must return non-empty hex");
        // Verify legacy v11 string alone does not match (sanity check of bump)
        amp::Sha256 ls; ls.update_str("amp-autocal-v11"); ls.update(msha.data(), 32);
        CHECK(k_new != amp::Sha256::to_hex(ls.finish()), "autocal cache key must differ from legacy v11");
    }

    // 5. Bidirectional fold_sha256, cal_sha256, fallback_count, and KV-type safety in AmpReuseGgufReader.
    {
        const std::filesystem::path td = std::filesystem::temp_directory_path() / "test_v0965_p3_reuse";
        std::error_code ec;
        std::filesystem::remove_all(td, ec);
        std::filesystem::create_directories(td, ec);
        auto mk_donor = [&](const std::filesystem::path & p, const char * ssha, const char * fsha, const char * csha, uint32_t fb, bool bad_fb) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, amp::AMP_PROV_QUALITY, "standard");
            gguf_set_val_u32(g, amp::AMP_PROV_YAQA, 1u);
            gguf_set_val_u32(g, amp::AMP_PROV_POLISH, 0u);
            gguf_set_val_u32(g, amp::AMP_PROV_DRAFT, 0u);
            if (bad_fb) gguf_set_val_str(g, amp::AMP_PROV_FALLBACK_COUNT, "bad");
            else        gguf_set_val_u32(g, amp::AMP_PROV_FALLBACK_COUNT, fb);
            if (ssha) gguf_set_val_str(g, "amp.encode.source_model_sha256", ssha);
            if (fsha) gguf_set_val_str(g, "amp.encode.fold_sha256", fsha);
            if (csha) gguf_set_val_str(g, amp::AMP_PROV_CAL_SHA, csha);
            CHECK(gguf_write_to_file(g, p.string().c_str(), false), "write test donor");
            gguf_free(g);
        };
        amp::AmpReuseGgufReader rd;
        std::string rerr;
        mk_donor(td / "folded.gguf", "s1", "fold_A", "c1", 0u, false);
        CHECK(!rd.open((td / "folded.gguf").string(), false, &rerr, "s1", false, "c1", "none"), "folded donor refused under --no-fold");
        mk_donor(td / "unfolded.gguf", "s1", "none", "c1", 0u, false);
        CHECK(!rd.open((td / "unfolded.gguf").string(), false, &rerr, "s1", false, "c1", "fold_B"), "unfolded donor refused under active fold");
        mk_donor(td / "badcal.gguf", "s1", "fold_A", "c_other", 0u, false);
        CHECK(!rd.open((td / "badcal.gguf").string(), false, &rerr, "s1", false, "c1", "fold_A"), "cal mismatch refused");
        mk_donor(td / "fb1.gguf", "s1", "fold_A", "c1", 1u, false);
        CHECK(rd.open((td / "fb1.gguf").string(), false, &rerr, "s1", false, "c1", "fold_A") && rd.donor_fallback_count() == 1u, "hop1 fb=1 carried over");
        mk_donor(td / "badkv.gguf", "s1", "fold_A", "c1", 0u, true);
        CHECK(!rd.open((td / "badkv.gguf").string(), false, &rerr, "s1", false, "c1", "fold_A"), "non-u32 fallback_count refused");
        std::filesystem::remove_all(td, ec);
    }

    printf("  [PASS] degraded cal blocks release + shard/autocal identity + splitter + bidirectional reuse checks\n");
}

#ifdef GGML_USE_CUDA
static void cpu_ref_weighted_outer(
        const float * X, const float * w, int64_t T, int64_t D, double * acc) {
    for (int64_t t = 0; t < T; ++t) {
        const double wt = w ? std::max(0.0, (double) w[t]) : 1.0;
        if (wt == 0.0) continue;
        const float * xt = X + (size_t) t * (size_t) D;
        for (int64_t r = 0; r < D; ++r) {
            const double wr = wt * (double) xt[r];
            double * dst = acc + (size_t) r * (size_t) D;
            for (int64_t c = 0; c < D; ++c) dst[c] += wr * (double) xt[c];
        }
    }
}

static void check_acc_case(const char * label, int64_t T, int64_t D, int n_calls, bool use_weights, bool mix_cpu_call) {
    std::mt19937 rng(9876 + (uint32_t) D + (uint32_t) (use_weights ? 17 : 0));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> wd(0.1f, 3.0f);

    std::vector<double> acc_ref((size_t) D * (size_t) D, 0.0);
    std::vector<double> acc_syrk((size_t) D * (size_t) D, 0.0);
    std::vector<double> acc_gpu((size_t) D * (size_t) D, 0.0);
    int key_tag = 0;

    for (int ci = 0; ci < n_calls; ++ci) {
        std::vector<float> X((size_t) T * (size_t) D);
        std::vector<float> w((size_t) T, 1.0f);
        for (auto & v : X) v = nd(rng);
        for (auto & v : w) v = use_weights ? wd(rng) : 1.0f;
        const float * wp = use_weights ? w.data() : nullptr;

        if (D <= 600) cpu_ref_weighted_outer(X.data(), wp, T, D, acc_ref.data());
        CHECK(amp::amp_yaqa_cuda_weighted_syrk_f64(X.data(), wp, T, D, acc_syrk.data()),
              "%s: weighted_syrk_f64 failed", label);

        if (mix_cpu_call && ci == 1) {
            cpu_ref_weighted_outer(X.data(), wp, T, D, acc_gpu.data());
        } else {
            CHECK(amp::amp_yaqa_cuda_acc_weighted_outer_f64(&key_tag, X.data(), wp, T, D),
                  "%s: acc_weighted_outer_f64 failed on call %d", label, ci);
            CHECK(amp::amp_yaqa_cuda_acc_has(&key_tag), "%s: acc_has returned false after accumulate", label);
        }
    }
    CHECK(amp::amp_yaqa_cuda_acc_finalize_f64(&key_tag, acc_gpu.data(), D, /*add_to_host=*/mix_cpu_call),
          "%s: acc_finalize_f64 failed", label);
    CHECK(!amp::amp_yaqa_cuda_acc_has(&key_tag), "%s: acc_has still true after finalize", label);

    double max_vs_syrk = 0.0, ref_max = 1e-12;
    double max_vs_cpu = 0.0;
    for (size_t i = 0; i < acc_gpu.size(); ++i) {
        ref_max = std::max(ref_max, std::fabs(acc_syrk[i]));
        max_vs_syrk = std::max(max_vs_syrk, std::fabs(acc_gpu[i] - acc_syrk[i]));
        if (D <= 600) max_vs_cpu = std::max(max_vs_cpu, std::fabs(acc_gpu[i] - acc_ref[i]));
    }
    const double rel_syrk = max_vs_syrk / ref_max;
    const double rel_cpu  = (D <= 600) ? (max_vs_cpu / ref_max) : 0.0;
    CHECK(rel_syrk < 1e-5, "%s: gpu_acc vs syrk mismatch rel=%.3e", label, rel_syrk);
    if (D <= 600) {
        CHECK(rel_cpu < 1e-3, "%s: gpu_acc vs CPU FP64 mismatch rel=%.3e (TF32 GEMM tol)", label, rel_cpu);
    }
    printf("  [PASS] %-26s T=%lld D=%lld calls=%d rel_vs_syrk=%.3e rel_vs_cpu=%.3e\n",
           label, (long long) T, (long long) D, n_calls, rel_syrk, rel_cpu);
}

static void test_gpu_fp64_acc_and_bench() {
    printf("--- Test 3 (CUDA): GPU-resident FP64 accumulator parity + speed ---\n");
    amp::amp_yaqa_cuda_acc_clear();

    check_acc_case("odd_small_unweighted",  37,   99, 3, false, false);
    check_acc_case("odd_small_weighted",    41,   99, 4, true,  true);
    check_acc_case("med_513_weighted",     128,  513, 3, true,  false);
    check_acc_case("multitile_4160_wt",     64, 4160, 2, true,  true);

    // Quick speed comparison at D=4096, T=512, 6 calls (same host input).
    const int64_t T = 512, D = 4096;
    const int n_calls = 6;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<float> X((size_t) T * (size_t) D), w((size_t) T, 1.0f);
    for (auto & v : X) v = nd(rng);
    for (int64_t t = 0; t < T; ++t) w[(size_t) t] = 0.5f + (float) (t % 5) * 0.25f;

    std::vector<double> acc1((size_t) D * (size_t) D, 0.0);
    std::vector<double> acc2((size_t) D * (size_t) D, 0.0);

    // Warmup both
    (void) amp::amp_yaqa_cuda_weighted_syrk_f64(X.data(), w.data(), T, D, acc1.data());
    int kbench = 0;
    (void) amp::amp_yaqa_cuda_acc_weighted_outer_f64(&kbench, X.data(), w.data(), T, D);
    (void) amp::amp_yaqa_cuda_acc_finalize_f64(&kbench, acc2.data(), D, false);
    std::fill(acc1.begin(), acc1.end(), 0.0);
    std::fill(acc2.begin(), acc2.end(), 0.0);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_calls; ++i) {
        CHECK(amp::amp_yaqa_cuda_weighted_syrk_f64(X.data(), w.data(), T, D, acc1.data()), "bench syrk failed");
    }
    const double ms_syrk = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_calls; ++i) {
        CHECK(amp::amp_yaqa_cuda_acc_weighted_outer_f64(&kbench, X.data(), w.data(), T, D), "bench acc failed");
    }
    CHECK(amp::amp_yaqa_cuda_acc_finalize_f64(&kbench, acc2.data(), D, false), "bench finalize failed");
    const double ms_gpu_acc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    double max_d = 0.0, ref_m = 1e-12;
    for (size_t i = 0; i < acc1.size(); ++i) {
        ref_m = std::max(ref_m, std::fabs(acc1[i]));
        max_d = std::max(max_d, std::fabs(acc1[i] - acc2[i]));
    }
    printf("  [BENCH] D=4096 T=512 calls=%d: legacy_syrk=%.1f ms | gpu_fp64_acc=%.1f ms | speedup=%.2fx | rel_diff=%.3e\n",
           n_calls, ms_syrk, ms_gpu_acc, ms_syrk / std::max(1e-6, ms_gpu_acc), max_d / ref_m);
    amp::amp_yaqa_cuda_acc_clear();
}
#endif

int main(int argc, char ** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    test_dead_neuron_and_zero_hit();
    test_input_scale_suh();
    test_p3_degraded_cal_and_shard_identity();
#ifdef GGML_USE_CUDA
    if (!cpu_only) {
        test_gpu_fp64_acc_and_bench();
    } else {
        printf("--- Test 3 (CUDA): skipped (--cpu-only) ---\n");
    }
#else
    (void) cpu_only;
    printf("--- Test 3 (CUDA): skipped (built without GGML_USE_CUDA) ---\n");
#endif
    if (g_fails > 0) {
        fprintf(stderr, "test-v0965-cal-polish FAILED (%d failures)\n", g_fails);
        return 1;
    }
    printf("test-v0965-cal-polish ALL PASSED\n");
    return 0;
}
