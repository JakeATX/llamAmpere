#include "ai4_v3_encode.h"
#include "aif25-survivor.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

static double weighted_sqnr_db(
        const std::vector<float> & W_ref,
        const std::vector<float> & W_hat,
        const std::vector<double> & H_orig,
        int64_t M, int64_t K) {
    double sig = 0.0, err = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W_ref.data() + (size_t) r * (size_t) K;
        const float * wh = W_hat.data() + (size_t) r * (size_t) K;
        for (int64_t i = 0; i < K; ++i) {
            double hwi = 0.0, hei = 0.0;
            const double * Hi = H_orig.data() + (size_t) i * (size_t) K;
            for (int64_t j = 0; j < K; ++j) {
                hwi += Hi[j] * (double) wr[j];
                hei += Hi[j] * ((double) wr[j] - (double) wh[j]);
            }
            sig += (double) wr[i] * hwi;
            err += ((double) wr[i] - (double) wh[i]) * hei;
        }
    }
    return (err > 1e-30 && sig > 0.0) ? 10.0 * std::log10(sig / err) : 99.0;
}

static double diag_weighted_sqnr_db(
        const std::vector<float> & W_ref,
        const std::vector<float> & W_hat,
        const std::vector<double> & h_diag,
        int64_t M, int64_t K) {
    double sig = 0.0, err = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            const double w = (double) W_ref[(size_t) r * (size_t) K + (size_t) c];
            const double e = w - (double) W_hat[(size_t) r * (size_t) K + (size_t) c];
            sig += w * w * h_diag[(size_t) c];
            err += e * e * h_diag[(size_t) c];
        }
    }
    return (err > 1e-30 && sig > 0.0) ? 10.0 * std::log10(sig / err) : 99.0;
}

static void test_all_4_formats_roundtrip() {
    printf("[test-v3-encoder-cpu] 1. Roundtrip SQNR, cosine, byte-size, and libggml dequant parity across all 4 locked formats...\n");
    std::mt19937 rng(20261126u);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    struct Case { ggml_type type; int64_t M; int64_t K; double min_sqnr_db; double min_cos; };
    const Case cases[] = {
        { GGML_TYPE_AIT2_U2,      16,  640, 11.4,  0.960 },
        { GGML_TYPE_AIT2_U2_512,  16,  512, 11.4,  0.960 },
        { GGML_TYPE_AIF25_V3,     64, 1024, 14.45, 0.980 },
        { GGML_TYPE_AIF25_V3_128, 32,  640, 14.45, 0.980 },
        { GGML_TYPE_AIT3_U2,      16,  640, 17.3,  0.990 },
        { GGML_TYPE_AIT3_U,       16,  512, 17.5,  0.990 },
        { GGML_TYPE_AIF35_V3,     64, 1024, 20.1,  0.995 },
        { GGML_TYPE_AIF35_V3_128, 32,  640, 20.1,  0.995 },
        { GGML_TYPE_AIT4_U,       16,  512, 23.2,  0.997 },
        { GGML_TYPE_AIT4_U2,      16,  640, 23.2,  0.997 },
        { GGML_TYPE_AIT4_U2_512,  16,  512, 23.2,  0.997 },
        { GGML_TYPE_AIT5_U,       16,  512, 29.0,  0.9993 },
        { GGML_TYPE_AIT5_U,       32, 1152, 29.0,  0.9993 },
        { GGML_TYPE_AI65NL,       32, 1152, 36.0,  0.9998 },
        { GGML_TYPE_AI65NL,       32, 1024, 36.0,  0.9998 },
        { GGML_TYPE_AI8H,         32, 1152, 44.0,  0.9999 },
        { GGML_TYPE_AI8H,         32, 1024, 44.0,  0.9999 },
        { GGML_TYPE_Q8_0,         32, 1024, 38.0,  0.9999 },
        { GGML_TYPE_Q6_K,         32, 1024, 33.0,  0.9997 },
    };

    for (const Case & c : cases) {
        std::vector<float> W((size_t) c.M * (size_t) c.K);
        for (float & v : W) v = nd(rng);
        const size_t nb = ai4_v3_tensor_nbytes(c.type, c.M, c.K);
        CHECK(nb > 0, "tensor_nbytes == 0 for %s", ggml_type_name(c.type));
        std::vector<uint8_t> enc(nb);
        CHECK(ai4_v3_cpu_encode_tensor(c.type, W.data(), c.M, c.K, nullptr, nullptr, enc.data(), nb),
              "encode failed for %s", ggml_type_name(c.type));
        const ai4_v3_verify_stats st = ai4_v3_verify_dequant_cpu(c.type, W.data(), enc.data(), nb, c.M, c.K, c.min_cos, true);
        printf("  %-13s %3lldx%-4lld | %7zu B | SQNR=%6.2f dB (>= %.1f) | min_cos=%.6f | NaNs=%lld | %s\n",
               ggml_type_name(c.type), (long long) c.M, (long long) c.K, nb,
               st.sqnr_db, c.min_sqnr_db, st.min_cos, (long long) st.nan_count,
               (st.ok && st.sqnr_db >= c.min_sqnr_db) ? "PASS" : "FAIL");
        CHECK(st.ok && st.nan_count == 0, "verify failed for %s", ggml_type_name(c.type));
        CHECK(st.sqnr_db >= c.min_sqnr_db, "%s SQNR %.2f dB < %.2f dB", ggml_type_name(c.type), st.sqnr_db, c.min_sqnr_db);
    }
}

static void test_diag_imatrix_intra_block_ldlq() {
    printf("[test-v3-encoder-cpu] 2. Diagonal imatrix intra-block Hessian-LDLQ on AIF25_V3 (SPAN=256 == rb=256)...\n");
    const int64_t M = 16, K = 512;
    std::mt19937 rng(2026u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);

    // Realistic outlier diagonal imatrix (4 channels per 256-block are 500x larger)
    std::vector<double> h_diag((size_t) K, 1.0);
    for (int64_t b = 0; b < K; b += 256) {
        h_diag[(size_t) (b + 3)]   = 800.0;
        h_diag[(size_t) (b + 41)]  = 400.0;
        h_diag[(size_t) (b + 137)] = 600.0;
        h_diag[(size_t) (b + 219)] = 300.0;
    }

    ai4_v3_hess_plan plan;
    CHECK(ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, 256, GGML_TYPE_AIF25_V3, 0.05, nullptr, plan),
          "build_hess_plan_diag_fp64 failed");

    const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
    std::vector<uint8_t> enc_unwt(nb), enc_auto(nb);
    ai4_v3_encode_opts o_auto;
    o_auto.ldlq_mode = AI4_V3_LDLQ_AUTO; o_auto.mm_iters = 2; o_auto.refine_passes = 2; o_auto.hess_scale = true;

    CHECK(ai4_v3_cpu_encode_tensor(GGML_TYPE_AIF25_V3, W.data(), M, K, nullptr, nullptr, enc_unwt.data(), nb), "unwt encode failed");
    CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_auto, enc_auto.data(), nb), "diagH encode failed");

    std::vector<float> deq_u((size_t) M * (size_t) K), deq_a((size_t) M * (size_t) K);
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, enc_unwt.data(), K, 0, deq_u.data()), "deq unwt failed");
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, enc_auto.data(), K, 0, deq_a.data()), "deq diagH failed");

    const auto st_a = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), enc_auto.data(), nb, M, K, 0.945, true);
    const double db_u = diag_weighted_sqnr_db(W, deq_u, h_diag, M, K);
    const double db_a = diag_weighted_sqnr_db(W, deq_a, h_diag, M, K);
    printf("  AIF25_V3 (SPAN=256) diag-imatrix SQNR: old-unwt=%.2f dB -> new-diagH(AUTO)=%.2f dB (gain=%+.2f dB, min_cos=%.5f)\n",
           db_u, db_a, db_a - db_u, st_a.min_cos);
    CHECK(st_a.ok, "diagH verify failed (min_cos=%.5f)", st_a.min_cos);
    CHECK(db_a > db_u + 1.5, "diagH intra-block gain %.2f dB <= 1.5 dB", db_a - db_u);

    // Also verify diagonal-imatrix intra-128 scalar LDLQ + weighted scale selection on AI8H
    ai4_v3_hess_plan plan_8h;
    CHECK(ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, 256, GGML_TYPE_AI8H, 0.05, nullptr, plan_8h),
          "build_hess_plan_diag_fp64 AI8H failed");
    const size_t nb8h = ai4_v3_tensor_nbytes(GGML_TYPE_AI8H, M, K);
    std::vector<uint8_t> enc_8h_u(nb8h), enc_8h_a(nb8h);
    CHECK(ai4_v3_cpu_encode_tensor(GGML_TYPE_AI8H, W.data(), M, K, nullptr, nullptr, enc_8h_u.data(), nb8h), "AI8H unwt failed");
    CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AI8H, W.data(), M, K, &plan_8h, nullptr, o_auto, enc_8h_a.data(), nb8h), "AI8H diagH failed");
    std::vector<float> deq_8hu((size_t) M * (size_t) K), deq_8ha((size_t) M * (size_t) K);
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AI8H, enc_8h_u.data(), K, 0, deq_8hu.data()), "deq AI8H unwt failed");
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AI8H, enc_8h_a.data(), K, 0, deq_8ha.data()), "deq AI8H diagH failed");
    const auto st_8ha = ai4_v3_verify_dequant_cpu(GGML_TYPE_AI8H, W.data(), enc_8h_a.data(), nb8h, M, K, 0.9990, true);
    const double db_8hu = diag_weighted_sqnr_db(W, deq_8hu, h_diag, M, K);
    const double db_8ha = diag_weighted_sqnr_db(W, deq_8ha, h_diag, M, K);
    printf("  AI8H     (SPAN=128) diag-imatrix SQNR: old-unwt=%.2f dB -> new-diagH(LDLQ)=%.2f dB (gain=%+.2f dB, min_cos=%.5f)\n",
           db_8hu, db_8ha, db_8ha - db_8hu, st_8ha.min_cos);
    CHECK(st_8ha.ok, "AI8H diagH verify failed (min_cos=%.5f)", st_8ha.min_cos);
    CHECK(db_8ha > db_8hu + 3.0, "AI8H diagH intra-128 scalar LDLQ gain %.2f dB <= 3.0 dB", db_8ha - db_8hu);
}

static void test_full_hess_ldlq_gain() {
    printf("[test-v3-encoder-cpu] 3. Full-Hessian H=X^T X LDLQ + ROLL=64 + MM-Viterbi + Scale Polish across ALL 6 core rungs...\n");
    const int64_t M = 16, K = 640; // divisible by 128 and 640 (tests AIT2/3/4_U2, AIT5_U, AIF25_V3_128, AI65NL!)
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Strongly correlated low-rank + diagonal Hessian H_orig
    const int64_t R = 32;
    std::vector<double> X((size_t) R * (size_t) K);
    for (double & v : X) v = (double) nd(rng);
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) {
        H[(size_t) i * (size_t) K + (size_t) i] = 1e-3;
        for (int64_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (int64_t r = 0; r < R; ++r) s += X[(size_t) r * (size_t) K + (size_t) i] * X[(size_t) r * (size_t) K + (size_t) j];
            H[(size_t) i * (size_t) K + (size_t) j] += s / (double) R;
        }
    }

    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng) * 0.05f;

    const ggml_type core6[] = {
        GGML_TYPE_AIT2_U2, GGML_TYPE_AIF25_V3_128,
        GGML_TYPE_AIT3_U2, GGML_TYPE_AIF35_V3_128,
        GGML_TYPE_AIT4_U2, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL, GGML_TYPE_AI8H,
    };
    for (ggml_type t : core6) {
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        std::vector<uint8_t> enc_no(nb), enc_auto(nb);
        ai4_v3_encode_opts o;
        o.ldlq_mode = AI4_V3_LDLQ_AUTO; o.mm_iters = 2; o.refine_passes = 2; o.hess_scale = true;

        CHECK(ai4_v3_cpu_encode_tensor(t, W.data(), M, K, nullptr, nullptr, enc_no.data(), nb), "no-ldlq encode failed");

        const double guard = (t == GGML_TYPE_AIT2_U2) ? 0.945 : (t == GGML_TYPE_AI8H ? 0.9985 : 0.955);
        ai4_v3_verify_stats st;
        double used_d = 0.05;
        for (double d_try : { 0.05, 0.10, 0.20, 0.40, 0.80 }) {
            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, ai4_v3_rot_size(t, K), t, d_try, nullptr, plan),
                  "build_hess_plan_fp64 failed for %s", ggml_type_name(t));
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o, enc_auto.data(), nb), "fullH encode failed");
            st = ai4_v3_verify_dequant_cpu(t, W.data(), enc_auto.data(), nb, M, K, guard, true);
            used_d = d_try;
            if (st.ok) break;
        }

        std::vector<float> deq_no((size_t) M * (size_t) K), deq_a((size_t) M * (size_t) K);
        CHECK(ggml_ai4_dequantize_slab(t, enc_no.data(), K, 0, deq_no.data()), "deq no failed");
        CHECK(ggml_ai4_dequantize_slab(t, enc_auto.data(), K, 0, deq_a.data()), "deq fullH failed");

        const double h_no = weighted_sqnr_db(W, deq_no, H, M, K);
        const double h_a  = weighted_sqnr_db(W, deq_a,  H, M, K);
        printf("  %-13s full-H SQNR: unwt=%5.2f dB -> fullH-LDLQ(d=%.2f)=%5.2f dB (gain=%+.2f dB, min_cos=%.5f)\n",
               ggml_type_name(t), h_no, used_d, h_a, h_a - h_no, st.min_cos);
        CHECK(st.ok, "%s fullH verify failed (min_cos=%.5f)", ggml_type_name(t), st.min_cos);
        CHECK(h_a > h_no + 2.5, "%s fullH gain %.2f dB <= 2.5 dB", ggml_type_name(t), h_a - h_no);
    }
}

static void test_pre_hadamard_pis() {
    printf("[test-v3-encoder-cpu] 4. Pre-Hadamard Fisher diagonal channel balancing (pis) & RMSNorm absorption...\n");
    const int64_t M = 16, K = 256;
    std::mt19937 rng(999u);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    std::vector<float> W((size_t) M * (size_t) K);
    std::vector<float> h_I((size_t) K, 1.0f);
    for (int64_t c = 0; c < K; ++c) {
        const float ch_scale = (c < 16) ? 10.0f : 1.0f;
        h_I[(size_t) c] = (c < 16) ? 0.05f : 1.0f;
        for (int64_t r = 0; r < M; ++r) W[(size_t) r * (size_t) K + (size_t) c] = nd(rng) * ch_scale;
    }
    std::vector<float> pis((size_t) K);
    CHECK(ai4_v3_compute_pis(W.data(), M, K, h_I.data(), nullptr, pis.data()), "compute_pis failed");

    double log_sum = 0.0;
    for (int64_t c = 0; c < K; ++c) log_sum += std::log((double) pis[(size_t) c]);
    const double gmean = std::exp(log_sum / (double) K);
    CHECK(std::abs(gmean - 1.0) < 1e-4, "pis gmean %.6f != 1.0", gmean);

    const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AI65NL, M, K);
    std::vector<uint8_t> enc_raw(nb), enc_pis(nb);
    CHECK(ai4_v3_cpu_encode_tensor(GGML_TYPE_AI65NL, W.data(), M, K, nullptr, nullptr,    enc_raw.data(), nb), "AI65NL raw failed");
    CHECK(ai4_v3_cpu_encode_tensor(GGML_TYPE_AI65NL, W.data(), M, K, nullptr, pis.data(), enc_pis.data(), nb), "AI65NL pis failed");
    std::vector<float> deq_raw((size_t) M * (size_t) K), deq_pis((size_t) M * (size_t) K);
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AI65NL, enc_raw.data(), K, 0, deq_raw.data()), "deq raw failed");
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AI65NL, enc_pis.data(), K, 0, deq_pis.data()), "deq pis failed");

    double sig = 0.0, err_raw = 0.0, err_pis = 0.0;
    for (int t = 0; t < 32; ++t) {
        std::vector<float> x((size_t) K);
        for (int64_t c = 0; c < K; ++c) x[(size_t) c] = nd(rng) * std::sqrt(h_I[(size_t) c]);
        for (int64_t r = 0; r < M; ++r) {
            double y_ref = 0.0, y_r = 0.0, y_p = 0.0;
            for (int64_t c = 0; c < K; ++c) {
                y_ref += (double) W[(size_t) r * (size_t) K + (size_t) c] * (double) x[(size_t) c];
                y_r   += (double) deq_raw[(size_t) r * (size_t) K + (size_t) c] * (double) x[(size_t) c];
                y_p   += (double) deq_pis[(size_t) r * (size_t) K + (size_t) c] * ((double) x[(size_t) c] * (double) pis[(size_t) c]);
            }
            sig += y_ref * y_ref; err_raw += (y_ref - y_r) * (y_ref - y_r); err_pis += (y_ref - y_p) * (y_ref - y_p);
        }
    }
    const double sqnr_raw = 10.0 * std::log10(sig / err_raw), sqnr_pis = 10.0 * std::log10(sig / err_pis);
    printf("  AI65NL matvec SQNR: raw=%.2f dB -> Pre-Hadamard pis=%.2f dB (gain=%+.2f dB, gmean=%.6f)\n",
           sqnr_raw, sqnr_pis, sqnr_pis - sqnr_raw, gmean);
    CHECK(sqnr_pis > sqnr_raw + 0.5, "pis gain failed");

    // Verify strict global-scale invariance (h_I scaled by 1e8 and W/h_O scaled by 1e3 must produce identical pis!)
    std::vector<float> h_I_huge((size_t) K), h_O_var((size_t) M), h_O_huge((size_t) M);
    for (int64_t c = 0; c < K; ++c) h_I_huge[(size_t) c] = h_I[(size_t) c] * 1e8f;
    for (int64_t r = 0; r < M; ++r) {
        h_O_var[(size_t) r] = (r < 4) ? 10.0f : 1.0f;
        h_O_huge[(size_t) r] = h_O_var[(size_t) r] * 1e6f;
    }
    std::vector<float> pis_huge((size_t) K), pis_ho1((size_t) K), pis_ho2((size_t) K);
    CHECK(ai4_v3_compute_pis(W.data(), M, K, h_I_huge.data(), nullptr, pis_huge.data()), "pis huge failed");
    CHECK(ai4_v3_compute_pis(W.data(), M, K, h_I.data(),      h_O_var.data(),  pis_ho1.data()), "pis hO1 failed");
    CHECK(ai4_v3_compute_pis(W.data(), M, K, h_I_huge.data(), h_O_huge.data(), pis_ho2.data()), "pis hO2 failed");
    float max_diff_hi = 0.0f, max_diff_ho = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
        max_diff_hi = std::max(max_diff_hi, std::abs(pis[(size_t) c] - pis_huge[(size_t) c]));
        max_diff_ho = std::max(max_diff_ho, std::abs(pis_ho1[(size_t) c] - pis_ho2[(size_t) c]));
    }
    printf("  post_input_scale global-scale invariance: max_diff(h_I*1e8)=%.2e, max_diff(h_I*1e8,h_O*1e6)=%.2e\n",
           max_diff_hi, max_diff_ho);
    CHECK(max_diff_hi < 1e-5f, "pis not scale-invariant in h_I: %.2e", max_diff_hi);
    CHECK(max_diff_ho < 1e-5f, "pis not scale-invariant in h_O: %.2e", max_diff_ho);

    // Verify RMSNorm-fold exact algebraic identity: (W * diag(pis^-1)) @ (diag(pis) * x) == W @ x
    double max_fold_err = 0.0;
    std::vector<float> x0((size_t) K);
    for (int64_t c = 0; c < K; ++c) x0[(size_t) c] = nd(rng) * std::sqrt(h_I[(size_t) c]);
    for (int64_t r = 0; r < M; ++r) {
        double y0 = 0.0, y1 = 0.0;
        for (int64_t c = 0; c < K; ++c) {
            const double w = (double) W[(size_t) r * (size_t) K + (size_t) c];
            const double p = (double) pis[(size_t) c];
            y0 += w * (double) x0[(size_t) c];
            y1 += (w / p) * ((double) x0[(size_t) c] * p);
        }
        max_fold_err = std::max(max_fold_err, std::abs(y0 - y1));
    }
    CHECK(max_fold_err < 1e-10, "RMSNorm-fold algebraic identity drift: %.2e", max_fold_err);
}

static void test_qwen35_gdn_permutation() {
    printf("[test-v3-encoder-cpu] 5. Qwen 3.5 GDN V-head permutation (16, 3, 128) -> (3, 16, 128) exactness...\n");
    const int64_t M = 4, K = 6144;
    std::vector<float> src((size_t) M * (size_t) K), dst((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < K; ++c) src[(size_t) r * (size_t) K + (size_t) c] = (float) (r * 100000 + c);
    CHECK(ai4_v3_permute_qwen35_gdn_f32("blk.0.ssm_out.weight", src.data(), dst.data(), M, K), "ssm_out perm failed");
    CHECK(dst[(size_t) 2 * 6144u + (size_t) ((2 * 16 + 5) * 128 + 11)] == (float) (2 * 100000 + (5 * 3 + 2) * 128 + 11), "ssm_out mismatch");
    printf("  Qwen 3.5 GDN V-head permutation: PASS\n");
}

static void test_aitk_blk8_extreme_outlier_and_u2_span() {
    printf("[test-v3-encoder-cpu] 6. AITk blk8 (k=2/3/4/5, U2, U2_512, diagH) + AUTO preservation + isolated U2 cross-span...\n");
    std::mt19937 rng(20261129);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    struct Case { ggml_type t; int64_t M; int64_t K; double min_cos_floor; const char * name; };
    const Case cases[] = {
        { GGML_TYPE_AIT2_U2,     16, 1280, 0.945, "ait2_u2(2span)" },
        { GGML_TYPE_AIT3_U2,     16, 1280, 0.97,  "ait3_u2(2span)" },
        { GGML_TYPE_AIT4_U2,     16, 1280, 0.99,  "ait4_u2(2span)" },
        { GGML_TYPE_AIT4_U,      16,  512, 0.99,  "ait4_u"         },
        { GGML_TYPE_AIT3_U2_512, 16, 1024, 0.97,  "ait3_u2_512"    },
        { GGML_TYPE_AIT4_U2_512, 16, 1024, 0.99,  "ait4_u2_512"    },
        { GGML_TYPE_AIT5_U,      16,  512, 0.995, "ait5_u"         },
    };

    for (const auto & cs : cases) {
        const int64_t M = cs.M, K = cs.K;
        const size_t nb = ai4_v3_tensor_nbytes(cs.t, M, K);
        CHECK(nb > 0, "valid tensor_nbytes for blk8 outlier test");
        std::vector<float> W((size_t) M * (size_t) K);
        for (auto & x : W) x = nd(rng);

        // Flat H = I must NOT trigger blk8 in AUTO or AUTO_BLK8 mode
        std::vector<double> H_flat((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H_flat[(size_t) i * (size_t) K + (size_t) i] = 1.0;
        ai4_v3_hess_plan plan_flat;
        CHECK(ai4_v3_build_hess_plan_fp64(H_flat.data(), K, ai4_v3_rot_size(cs.t, K), cs.t, 0.05, nullptr, plan_flat),
              "flat plan build");
        ai4_v3_encode_opts o_auto;
        o_auto.ldlq_mode = AI4_V3_LDLQ_AUTO; o_auto.mm_iters = 0; o_auto.refine_passes = 2; o_auto.use_psp = false;
        ai4_v3_encode_opts o_auto8 = o_auto;
        o_auto8.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8;
        CHECK(!ai4_v3_plan_prefers_aitk_blk8(&plan_flat, o_auto),  "AUTO stays off blk8 on flat H=I");
        CHECK(!ai4_v3_plan_prefers_aitk_blk8(&plan_flat, o_auto8), "AUTO_BLK8 stays off blk8 on flat H=I");

        // Extreme rank-1 100,000x single-channel outlier Hessian (models Qwen 27B blk.3.attn_q ch 3994!)
        std::vector<double> H_out((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H_out[(size_t) i * (size_t) K + (size_t) i] = 1.0;
        const int64_t hot_col = 173; // inside chunk 1 (cols 128..255)
        H_out[(size_t) hot_col * (size_t) K + (size_t) hot_col] = 100000.0;
        if (K >= 1024) {
            const int64_t partner = (hot_col + (K == 1024 ? 512 : 640)) % K;
            H_out[(size_t) hot_col * (size_t) K + (size_t) partner] = 200.0;
            H_out[(size_t) partner * (size_t) K + (size_t) hot_col] = 200.0;
            H_out[(size_t) partner * (size_t) K + (size_t) partner] += 5.0;
        }

        ai4_v3_hess_plan plan;
        CHECK(ai4_v3_build_hess_plan_fp64(H_out.data(), K, ai4_v3_rot_size(cs.t, K), cs.t, 0.01, nullptr, plan),
              "outlier plan build");
        CHECK(plan.h_diag_max_over_med > 50000.0, "h_diag_max_over_med detects 100,000x outlier");
        // Default AUTO must preserve existing AITk behavior (NO silent default flip!)
        CHECK(!ai4_v3_plan_prefers_aitk_blk8(&plan, o_auto), "default AUTO does NOT silently flip to blk8");
        // Opt-in AUTO_BLK8 triggers blk8 on outlier Hessian
        CHECK(ai4_v3_plan_prefers_aitk_blk8(&plan, o_auto8), "AUTO_BLK8 selects blk8 on 100,000x outlier Hessian");

        ai4_v3_encode_opts o128 = o_auto; o128.ldlq_mode = AI4_V3_LDLQ_BLK128;
        ai4_v3_encode_opts o8   = o_auto; o8.ldlq_mode   = AI4_V3_LDLQ_BLK8;

        std::vector<uint8_t> b128(nb), b8(nb), bauto(nb), bauto8(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(cs.t, W.data(), M, K, &plan, nullptr, o128,    b128.data(),   nb), "blk128 encode");
        CHECK(ai4_v3_cpu_encode_tensor_ex(cs.t, W.data(), M, K, &plan, nullptr, o8,      b8.data(),     nb), "blk8 encode");
        CHECK(ai4_v3_cpu_encode_tensor_ex(cs.t, W.data(), M, K, &plan, nullptr, o_auto,  bauto.data(),  nb), "auto encode");
        CHECK(ai4_v3_cpu_encode_tensor_ex(cs.t, W.data(), M, K, &plan, nullptr, o_auto8, bauto8.data(), nb), "auto_blk8 encode");
        CHECK(memcmp(b128.data(), bauto.data(),  nb) == 0, "default AUTO matches blk128 (zero silent flip)");
        CHECK(memcmp(b8.data(),   bauto8.data(), nb) == 0, "AUTO_BLK8 matches explicit blk8 byte-for-byte on outlier");

        auto eval_h_err = [&](const std::vector<uint8_t> & buf) -> std::pair<double, double> {
            std::vector<float> deq((size_t) M * (size_t) K);
            for (int64_t g = 0; g < M / 16; ++g) {
                CHECK(ggml_ai4_dequantize_slab(cs.t, buf.data(), K, g, deq.data() + (size_t) g * 16u * (size_t) K), "deq");
            }
            double sig = 0.0, err = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                const float * wr = W.data() + (size_t) r * (size_t) K;
                const float * dr = deq.data() + (size_t) r * (size_t) K;
                for (int64_t i = 0; i < K; ++i) {
                    const double wi = wr[i], ei = wr[i] - dr[i];
                    const double * Hi = H_out.data() + (size_t) i * (size_t) K;
                    double hwi = 0.0, hei = 0.0;
                    for (int64_t j = 0; j < K; ++j) {
                        const double hij = Hi[j];
                        if (hij == 0.0) continue;
                        hwi += hij * wr[j];
                        hei += hij * (wr[j] - dr[j]);
                    }
                    sig += wi * hwi;
                    err += ei * hei;
                }
            }
            return { 10.0 * std::log10(sig / std::max(err, 1e-30)), err / std::max(sig, 1e-30) };
        };

        auto [db128, rel128] = eval_h_err(b128);
        auto [db8,   rel8]   = eval_h_err(b8);
        const double err_red_pct = (1.0 - rel8 / std::max(rel128, 1e-30)) * 100.0;
        const auto st8 = ai4_v3_verify_dequant_cpu(cs.t, W.data(), b8.data(), nb, M, K, cs.min_cos_floor, true);
        printf("  %-14s 100,000x outlier: blk128=%.2f dB -> blk8=%.2f dB (error reduction = -%.1f%%, min_cos=%.5f, NaNs=%lld)\n",
               cs.name, db128, db8, err_red_pct, st8.min_cos, (long long) st8.nan_count);
        CHECK(st8.ok, "blk8 passes unweighted min_cos floor and 0 NaNs");
        // Exact conditional Schur refit + monotonic 2-pass slab retention lifts blk128 on rank-1 outliers (~38-46 dB);
        // blk8 (no_psp) still cuts remaining outlier error strictly (>20% across all formats, >60-98% with PSP in Test 7).
        CHECK(err_red_pct > 20.0, "blk8 cuts outlier H-weighted error by >20%% vs blk128");
    }

    // Diagonal-imatrix AIT3_U test with blk8 (verifies diag_fp64 populates G_sub8 & improves weighted error)
    {
        const int64_t M = 16, K = 512;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT3_U, M, K);
        std::vector<float> W((size_t) M * (size_t) K);
        for (auto & x : W) x = nd(rng);
        std::vector<double> h_diag((size_t) K, 1.0);
        h_diag[42] = 50000.0;
        h_diag[300] = 20000.0;
        ai4_v3_hess_plan plan_d;
        CHECK(ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, ai4_v3_rot_size(GGML_TYPE_AIT3_U, K), GGML_TYPE_AIT3_U, 0.01, nullptr, plan_d),
              "diag_fp64 plan build for AIT3_U");
        CHECK(plan_d.for_aitk && !plan_d.G_sub8.empty() && plan_d.h_diag_max_over_med > 20000.0, "diag_fp64 populates G_sub8");
        ai4_v3_encode_opts o128, o8;
        o128.ldlq_mode = AI4_V3_LDLQ_BLK128; o128.mm_iters = 0; o128.refine_passes = 2; o128.use_psp = false;
        o8.ldlq_mode   = AI4_V3_LDLQ_BLK8;   o8.mm_iters   = 0; o8.refine_passes   = 2; o8.use_psp   = false;
        std::vector<uint8_t> b128(nb), b8(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT3_U, W.data(), M, K, &plan_d, nullptr, o128, b128.data(), nb), "diag blk128");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT3_U, W.data(), M, K, &plan_d, nullptr, o8,   b8.data(),   nb), "diag blk8");
        auto eval_diag = [&](const std::vector<uint8_t> & buf) -> double {
            std::vector<float> deq((size_t) M * (size_t) K);
            CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIT3_U, buf.data(), K, 0, deq.data()), "diag deq");
            double sig = 0.0, err = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < K; ++c) {
                    const double w = W[(size_t) r * (size_t) K + (size_t) c];
                    const double e = w - deq[(size_t) r * (size_t) K + (size_t) c];
                    sig += h_diag[(size_t) c] * w * w;
                    err += h_diag[(size_t) c] * e * e;
                }
            }
            return err / std::max(sig, 1e-30);
        };
        const double r128 = eval_diag(b128), r8 = eval_diag(b8);
        const double red = (1.0 - r8 / std::max(r128, 1e-30)) * 100.0;
        const auto st8 = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIT3_U, W.data(), b8.data(), nb, M, K, 0.97, true);
        printf("  ait3_u(diagH)  50,000x outlier: error reduction = -%.1f%%, min_cos=%.5f\n", red, st8.min_cos);
        CHECK(st8.ok && red > 40.0, "diagH AIT3_U blk8 cuts error >40%% and passes min_cos");
    }

    // Isolated U2 cross-span propagation test: compare H_xs (coupled chunk 0 col 17 <-> chunk 5 col 657)
    // against IDENTICAL-DIAGONAL H_diag_only (zero off-diagonal) so ONLY cross-span propagation is measured!
    {
        const int64_t M = 16, K = 1280;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT3_U2, M, K);
        std::vector<float> W((size_t) M * (size_t) K);
        for (auto & x : W) x = nd(rng);
        std::vector<double> H_diag_only((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H_diag_only[(size_t) i * (size_t) K + (size_t) i] = 1.0;
        const int64_t c0 = 17, c1 = 657;
        const double w_xs = 100.0;
        H_diag_only[(size_t) c0 * (size_t) K + (size_t) c0] += w_xs * w_xs;
        H_diag_only[(size_t) c1 * (size_t) K + (size_t) c1] += w_xs * w_xs;
        std::vector<double> H_xs = H_diag_only;
        H_xs[(size_t) c0 * (size_t) K + (size_t) c1] += w_xs * w_xs;
        H_xs[(size_t) c1 * (size_t) K + (size_t) c0] += w_xs * w_xs;

        ai4_v3_hess_plan plan_do, plan_xs;
        CHECK(ai4_v3_build_hess_plan_fp64(H_diag_only.data(), K, ai4_v3_rot_size(GGML_TYPE_AIT3_U2, K), GGML_TYPE_AIT3_U2, 0.01, nullptr, plan_do),
              "isolated U2 diag-only control plan build");
        CHECK(ai4_v3_build_hess_plan_fp64(H_xs.data(), K, ai4_v3_rot_size(GGML_TYPE_AIT3_U2, K), GGML_TYPE_AIT3_U2, 0.01, nullptr, plan_xs),
              "isolated U2 cross-span plan build");
        ai4_v3_encode_opts o_h;
        o_h.ldlq_mode = AI4_V3_LDLQ_BLK128; o_h.mm_iters = 0; o_h.refine_passes = 2; o_h.use_psp = false;
        std::vector<uint8_t> bdo(nb), bh(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT3_U2, W.data(), M, K, &plan_do, nullptr, o_h, bdo.data(), nb), "xspan diag-only control");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT3_U2, W.data(), M, K, &plan_xs, nullptr, o_h, bh.data(),  nb), "xspan coupled blk128");
        auto coupled_err = [&](const std::vector<uint8_t> & buf) -> double {
            std::vector<float> deq((size_t) M * (size_t) K);
            CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIT3_U2, buf.data(), K, 0, deq.data()), "xspan deq");
            double e2 = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                const double e0 = W[(size_t) r * (size_t) K + (size_t) c0] - deq[(size_t) r * (size_t) K + (size_t) c0];
                const double e1 = W[(size_t) r * (size_t) K + (size_t) c1] - deq[(size_t) r * (size_t) K + (size_t) c1];
                e2 += (e0 + e1) * (e0 + e1);
            }
            return e2;
        };
        const double edo = coupled_err(bdo), eh = coupled_err(bh);
        const double red = (1.0 - eh / std::max(edo, 1e-30)) * 100.0;
        printf("  ait3_u2 isolated chunk0->span1 cross-span (vs identical-diag control): coupled error reduction = -%.1f%%\n", red);
        CHECK(red > 50.0, "isolated U2 chunk 0 -> span 1 cross-span LDLQ cuts coupled error by >50%% vs identical-diag control");
    }
}

static void test_aitk_full_tile_psp() {
    printf("[test-v3-encoder-cpu] 7. Full-tile Per-Survivor Processing (PSP) intra-8 causality & H=I invariance...\n");
    fflush(stdout);
    std::mt19937 rng(20261215u);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    // 1. Flat H = I: PSP MUST match --no-psp bit-for-bit across AIT2_U, AIT3_U, AIT4_U!
    {
        const int64_t M = 16, K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        std::vector<double> H_id((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H_id[(size_t) i * (size_t) K + (size_t) i] = 1.0;

        for (ggml_type t : { GGML_TYPE_AIT2_U, GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U }) {
            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_fp64(H_id.data(), K, 256, t, 0.05, nullptr, plan), "PSP H=I plan build");
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            std::vector<uint8_t> b_psp(nb), b_no(nb);
            ai4_v3_encode_opts o_psp, o_no;
            o_psp.ldlq_mode = AI4_V3_LDLQ_BLK8; o_psp.mm_iters = 0; o_psp.refine_passes = 2; o_psp.use_psp = true;
            o_no = o_psp; o_no.use_psp = false;
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_psp, b_psp.data(), nb), "PSP H=I encode");
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_no,  b_no.data(),  nb), "no-PSP H=I encode");
            CHECK(memcmp(b_psp.data(), b_no.data(), nb) == 0, "PSP equals no-PSP bit-for-bit on flat H=I");
        }
        fflush(stdout);
    }

    // 1b. Extreme 100,000x outlier Hessian in default AUTO mode: PSP alone eliminates intra-8 outlier error!
    {
        const int64_t M = 16, K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        std::vector<double> H_out((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H_out[(size_t) i * (size_t) K + (size_t) i] = 1.0;
        H_out[(size_t) 173 * (size_t) K + (size_t) 173] = 100000.0;
        for (ggml_type t : { GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U }) {
            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_fp64(H_out.data(), K, ai4_v3_rot_size(t, K), t, 0.01, nullptr, plan), "PSP outlier plan");
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            std::vector<uint8_t> b_no(nb), b_psp(nb);
            ai4_v3_encode_opts o_no, o_psp;
            o_no.ldlq_mode = AI4_V3_LDLQ_AUTO; o_no.mm_iters = 0; o_no.refine_passes = 2; o_no.use_psp = false;
            o_psp = o_no; o_psp.use_psp = true;
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_no,  b_no.data(),  nb), "AUTO outlier no-PSP");
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_psp, b_psp.data(), nb), "AUTO outlier PSP");
            std::vector<float> dq_no((size_t) M * (size_t) K), dq_psp((size_t) M * (size_t) K);
            for (int64_t g = 0; g < M / 16; ++g) {
                CHECK(ggml_ai4_dequantize_slab(t, b_no.data(),  K, g, dq_no.data()),  "deq outlier no-PSP");
                CHECK(ggml_ai4_dequantize_slab(t, b_psp.data(), K, g, dq_psp.data()), "deq outlier PSP");
            }
            const double db_no  = weighted_sqnr_db(W, dq_no,  H_out, M, K);
            const double db_psp = weighted_sqnr_db(W, dq_psp, H_out, M, K);
            const double red_pct = (1.0 - std::pow(10.0, -(db_psp - db_no) / 10.0)) * 100.0;
            printf("  %-8s mode=auto 100,000x outlier PSP: no_psp=%.2f dB -> psp=%.2f dB (error reduction = -%.1f%%)\n",
                   ggml_type_name(t), db_no, db_psp, red_pct);
            const double min_gain_db = (t == GGML_TYPE_AIT3_U) ? 3.0 : 1.2;
            CHECK(db_psp > db_no + min_gain_db, "PSP improves AUTO mode on 100,000x outlier cleanly");
        }
        fflush(stdout);
    }

    // 2. Correlated intra-tile (8-col) Hessian AFTER rotation (blocks of rank-1 correlated spikes):
    // construct H_rot directly by choosing strong coupling inside every 8-col rotated tile and transforming back!
    {
        struct Case { ggml_type t; int64_t M; int64_t K; double min_cos; const char * name; };
        const Case cases[] = {
            { GGML_TYPE_AIT2_U,  16, 512,  0.915, "ait2_u"  },
            { GGML_TYPE_AIT2_U2, 16, 640,  0.915, "ait2_u2" },
            { GGML_TYPE_AIT3_U,  16, 512,  0.970, "ait3_u"  },
            { GGML_TYPE_AIT3_U2, 16, 640,  0.970, "ait3_u2" },
            { GGML_TYPE_AIT4_U,  16, 512,  0.990, "ait4_u"  },
        };
        for (const auto & cs : cases) {
            const int64_t M = cs.M, K = cs.K;
            const int rb = ai4_v3_rot_size(cs.t, K);
            const size_t nb = ai4_v3_tensor_nbytes(cs.t, M, K);
            std::vector<float> W((size_t) M * (size_t) K);
            for (float & v : W) v = nd(rng);

            // Build SPD H_rot with strong intra-8 tile coupling + anisotropy, then un-rotate H_orig = R H_rot R^T
            std::vector<float> H_rot_f32((size_t) K * (size_t) K, 0.0f);
            for (int64_t i = 0; i < K; ++i) H_rot_f32[(size_t) i * (size_t) K + (size_t) i] = 0.05f;
            for (int64_t c0 = 0; c0 < K; c0 += 8) {
                // Couple columns c0..c0+7 strongly inside each 8-col trellis tile!
                double v8[8] = { 3.5, -2.8, 2.2, -1.7, 1.3, -0.9, 0.6, -0.4 };
                for (int i = 0; i < 8; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        H_rot_f32[(size_t) (c0 + i) * (size_t) K + (size_t) (c0 + j)] += (float) (4.0 * v8[i] * v8[j]);
                    }
                }
            }
            // Apply transpose rotation R * H_rot * R^T by rotating rows then columns with ai4_v3_unrotate_matrix_cpu
            std::vector<float> tmp_mat((size_t) K * (size_t) K), H_unrot((size_t) K * (size_t) K);
            ai4_v3_unrotate_matrix_cpu(H_rot_f32.data(), tmp_mat.data(), K, K, rb);
            std::vector<float> tmp_T((size_t) K * (size_t) K);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    tmp_T[(size_t) j * (size_t) K + (size_t) i] = tmp_mat[(size_t) i * (size_t) K + (size_t) j];
            ai4_v3_unrotate_matrix_cpu(tmp_T.data(), H_unrot.data(), K, K, rb);
            std::vector<double> H_orig((size_t) K * (size_t) K);
            for (int64_t i = 0; i < K; ++i) {
                for (int64_t j = 0; j < K; ++j) {
                    H_orig[(size_t) i * (size_t) K + (size_t) j] =
                        0.5 * ((double) H_unrot[(size_t) i * (size_t) K + (size_t) j] +
                               (double) H_unrot[(size_t) j * (size_t) K + (size_t) i]);
                }
            }

            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_fp64(H_orig.data(), K, rb, cs.t, 0.01, nullptr, plan), "PSP correlated plan build");
            CHECK(!plan.U_tile8.empty() && !plan.D_tile8.empty(), "plan populates U_tile8 & D_tile8");

            for (ai4_v3_ldlq_mode md : { AI4_V3_LDLQ_BLK8, AI4_V3_LDLQ_AUTO }) {
                ai4_v3_encode_opts o_no, o_psp;
                o_no.ldlq_mode = md; o_no.mm_iters = 0; o_no.refine_passes = 2; o_no.use_psp = false;
                o_psp = o_no; o_psp.use_psp = true;
                std::vector<uint8_t> b_no(nb), b_psp(nb);
                CHECK(ai4_v3_cpu_encode_tensor_ex(cs.t, W.data(), M, K, &plan, nullptr, o_no,  b_no.data(),  nb), "no-PSP encode");
                CHECK(ai4_v3_cpu_encode_tensor_ex(cs.t, W.data(), M, K, &plan, nullptr, o_psp, b_psp.data(), nb), "PSP encode");

                std::vector<float> dq_no((size_t) M * (size_t) K), dq_psp((size_t) M * (size_t) K);
                CHECK(ggml_ai4_dequantize_slab(cs.t, b_no.data(),  K, 0, dq_no.data()),  "deq no-PSP");
                CHECK(ggml_ai4_dequantize_slab(cs.t, b_psp.data(), K, 0, dq_psp.data()), "deq PSP");
                const double db_no  = weighted_sqnr_db(W, dq_no,  H_orig, M, K);
                const double db_psp = weighted_sqnr_db(W, dq_psp, H_orig, M, K);
                const auto st_psp   = ai4_v3_verify_dequant_cpu(cs.t, W.data(), b_psp.data(), nb, M, K, cs.min_cos, true);
                const double err_red_pct = (1.0 - std::pow(10.0, -(db_psp - db_no) / 10.0)) * 100.0;
                printf("  %-8s mode=%s intra-8 PSP: no_psp=%.2f dB -> psp=%.2f dB (error reduction = -%.1f%%, min_cos=%.5f)\n",
                       cs.name, (md == AI4_V3_LDLQ_BLK8 ? "blk8" : "auto"), db_no, db_psp, err_red_pct, st_psp.min_cos);
                CHECK(st_psp.ok && st_psp.nan_count == 0, "PSP verify passes min_cos and 0 NaNs");
                CHECK(db_psp > db_no + 0.8, "PSP improves H-weighted SQNR by >0.8 dB vs --no-psp");
            }
        }
    }
}

static void test_aif25_cross_span_replay() {
    printf("[test-v3-encoder-cpu] 8. AIF25_V3 cross-span replay verification (K=512, 1024)...\n");
    std::mt19937 rng(20261216u);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    for (int64_t K : { (int64_t) 512, (int64_t) 1024 }) {
        const int64_t M = 16;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        const int rb = ai4_v3_rot_size(GGML_TYPE_AIF25_V3, K);

        // Build W where span 0 has 10x larger energy in chunk 1 [128..255] than chunk 0 [0..127] so 2-pass refit shifts d_* significantly,
        // and build SPD H_rot strongly coupling chunk 0 (col c0=17) with chunk 2 (span 1 col c2=273).
        std::vector<float> W_rot_s((size_t) M * (size_t) K);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < K; ++c) {
                const float scale = (c >= 128 && c < 256) ? 10.0f : 1.0f;
                W_rot_s[(size_t) r * (size_t) K + (size_t) c] = nd(rng) * scale;
            }
        }
        std::vector<float> W((size_t) M * (size_t) K);
        ai4_v3_unrotate_matrix_cpu(W_rot_s.data(), W.data(), M, K, rb);

        const int64_t c0 = 17, c2 = 273;
        std::vector<float> H_rot_f32((size_t) K * (size_t) K, 0.0f);
        for (int64_t i = 0; i < K; ++i) H_rot_f32[(size_t) i * (size_t) K + (size_t) i] = 0.05f;
        H_rot_f32[(size_t) c0 * (size_t) K + (size_t) c0] += 50.0f;
        H_rot_f32[(size_t) c2 * (size_t) K + (size_t) c2] += 50.0f;
        H_rot_f32[(size_t) c0 * (size_t) K + (size_t) c2] += 49.0f;
        H_rot_f32[(size_t) c2 * (size_t) K + (size_t) c0] += 49.0f;

        std::vector<float> tmp_mat((size_t) K * (size_t) K), H_unrot((size_t) K * (size_t) K);
        ai4_v3_unrotate_matrix_cpu(H_rot_f32.data(), tmp_mat.data(), K, K, rb);
        std::vector<float> tmp_T((size_t) K * (size_t) K);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                tmp_T[(size_t) j * (size_t) K + (size_t) i] = tmp_mat[(size_t) i * (size_t) K + (size_t) j];
        ai4_v3_unrotate_matrix_cpu(tmp_T.data(), H_unrot.data(), K, K, rb);
        std::vector<double> H_orig((size_t) K * (size_t) K);
        std::vector<double> h_diag((size_t) K);
        for (int64_t i = 0; i < K; ++i) {
            for (int64_t j = 0; j < K; ++j) {
                H_orig[(size_t) i * (size_t) K + (size_t) j] =
                    0.5 * ((double) H_unrot[(size_t) i * (size_t) K + (size_t) j] +
                           (double) H_unrot[(size_t) j * (size_t) K + (size_t) i]);
            }
            h_diag[(size_t) i] = H_orig[(size_t) i * (size_t) K + (size_t) i];
        }

        ai4_v3_hess_plan p_full, p_diag;
        CHECK(ai4_v3_build_hess_plan_fp64(H_orig.data(), K, rb, GGML_TYPE_AIF25_V3, 0.01, nullptr, p_full), "aif25 full plan K=%lld", (long long) K);
        CHECK(ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, rb, GGML_TYPE_AIF25_V3, 0.01, nullptr, p_diag), "aif25 diag plan K=%lld", (long long) K);

        ai4_v3_encode_opts o;
        o.ldlq_mode = AI4_V3_LDLQ_BLK128; o.mm_iters = 0; o.refine_passes = 2; o.use_psp = false;
        std::vector<uint8_t> b_full(nb), b_diag(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &p_full, nullptr, o, b_full.data(), nb), "aif25 full enc");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &p_diag, nullptr, o, b_diag.data(), nb), "aif25 diag enc");

        std::vector<float> dq_f((size_t) M * (size_t) K), dq_d((size_t) M * (size_t) K);
        CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_full.data(), K, 0, dq_f.data()), "deq full");
        CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_diag.data(), K, 0, dq_d.data()), "deq diag");

        // Compare rotated residual energy along coupled direction (e_c0 + e_c2)^2 in rotated space!
        std::vector<float> qr_f((size_t) M * (size_t) K), qr_d((size_t) M * (size_t) K);
        ai4_v3_rotate_matrix_cpu(dq_f.data(), qr_f.data(), M, K, rb, nullptr);
        ai4_v3_rotate_matrix_cpu(dq_d.data(), qr_d.data(), M, K, rb, nullptr);
        double ef = 0.0, ed = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            const double df0 = (double) W_rot_s[(size_t) r * (size_t) K + (size_t) c0] - (double) qr_f[(size_t) r * (size_t) K + (size_t) c0];
            const double df2 = (double) W_rot_s[(size_t) r * (size_t) K + (size_t) c2] - (double) qr_f[(size_t) r * (size_t) K + (size_t) c2];
            const double dd0 = (double) W_rot_s[(size_t) r * (size_t) K + (size_t) c0] - (double) qr_d[(size_t) r * (size_t) K + (size_t) c0];
            const double dd2 = (double) W_rot_s[(size_t) r * (size_t) K + (size_t) c2] - (double) qr_d[(size_t) r * (size_t) K + (size_t) c2];
            ef += (df0 + df2) * (df0 + df2);
            ed += (dd0 + dd2) * (dd0 + dd2);
        }
        const double red = (1.0 - ef / std::max(ed, 1e-30)) * 100.0;
        printf("  AIF25_V3 K=%lld chunk0->span1 cross-span replay: coupled error reduction = -%.1f%%\n", (long long) K, red);
        CHECK(red > 55.0, "AIF25_V3 K=%lld cross-span replay reduces coupled error >55%%", (long long) K);
    }
}

static void test_conditional_scale_19_13_and_2pass() {
    printf("[test-v3-encoder-cpu] 9. Conditional scale exactness (19/13 counterexample) & monotonic 2-pass retention...\n");

    // 1. Exact 19/13 numerical counterexample on ai4_v3_conditional_refit_fp16_row:
    // W = Y_0 = (1, 2), Q = (1, 1), N_{0,128} = 0.5, S = I
    // => Y_eff = Y_0 + WN = (1, 2.5), Q_eff = Q(I+N) = (1, 1.5)
    // => d_* = <Q_eff, Y_eff> / <Q_eff, Q_eff> = (1 + 3.75) / (1 + 2.25) = 19/13 ≈ 1.46154
    {
        std::vector<float> q_eff(256, 0.0f), y_eff(256, 0.0f);
        q_eff[0] = 1.0f; q_eff[128] = 1.5f;
        y_eff[0] = 1.0f; y_eff[128] = 2.5f;
        const uint16_t du_fb = 0x3C00u; // 1.0f
        double best_j = 0.0;
        const uint16_t du = ai4_v3_conditional_refit_fp16_row(q_eff.data(), y_eff.data(), nullptr, 2, du_fb, &best_j);
        const double d_sel = (double) ggml_fp16_to_fp32((ggml_fp16_t) du);
        const double expected = 19.0 / 13.0;
        const double loss_sel = (d_sel - 1.0) * (d_sel - 1.0) + (1.5 * d_sel - 2.5) * (1.5 * d_sel - 2.5);
        const double loss_15  = (1.5 - 1.0) * (1.5 - 1.0) + (1.5 * 1.5 - 2.5) * (1.5 * 1.5 - 2.5);
        printf("  19/13 check: got d=%.6f (expected %.6f), loss=%.6f vs naive(1.5)=%.6f\n", d_sel, expected, loss_sel, loss_15);
        CHECK(std::fabs(d_sel - expected) < 1e-3, "conditional refit selects 19/13 FP16 neighbor");
        CHECK(loss_sel < loss_15 - 1e-3, "conditional refit strictly beats fixed-Y d=1.5");
    }

    // 2. Correlated full-Hessian 2-pass monotonic retention on AIF25_V3 and AIT3_U (refine_passes=2 >= refine_passes=1)
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    const int64_t M = 16, K = 512;
    const int64_t R = 16;
    std::vector<double> X((size_t) R * (size_t) K);
    for (double & v : X) v = (double) nd(rng) * 20.0;
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) {
        H[(size_t) i * (size_t) K + (size_t) i] = 0.01;
        for (int64_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (int64_t r = 0; r < R; ++r) s += X[(size_t) r * (size_t) K + (size_t) i] * X[(size_t) r * (size_t) K + (size_t) j];
            H[(size_t) i * (size_t) K + (size_t) j] += s / (double) R;
        }
    }
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);

    for (ggml_type t : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIT3_U }) {
        ai4_v3_hess_plan plan;
        CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, ai4_v3_rot_size(t, K), t, 0.05, nullptr, plan), "2pass plan build");
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        std::vector<uint8_t> b1(nb), b2(nb);
        ai4_v3_encode_opts o1, o2;
        o1.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8; o1.mm_iters = 0; o1.refine_passes = 1;
        o2 = o1; o2.refine_passes = 2;
        CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o1, b1.data(), nb), "1-pass encode");
        CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o2, b2.data(), nb), "2-pass encode");
        std::vector<float> dq1((size_t) M * (size_t) K), dq2((size_t) M * (size_t) K);
        CHECK(ggml_ai4_dequantize_slab(t, b1.data(), K, 0, dq1.data()), "deq p1");
        CHECK(ggml_ai4_dequantize_slab(t, b2.data(), K, 0, dq2.data()), "deq p2");
        const double db1 = weighted_sqnr_db(W, dq1, H, M, K);
        const double db2 = weighted_sqnr_db(W, dq2, H, M, K);
        printf("  %-10s 2-pass best-retention: pass1=%.3f dB -> pass2=%.3f dB (delta=%+.3f dB)\n",
               ggml_type_name(t), db1, db2, db2 - db1);
        CHECK(db2 >= db1 - 0.02, "2-pass monotonic retention never meaningfully regresses");
    }
}

static void test_ai8h_schur_refit_and_clipping() {
    printf("[test-v3-encoder-cpu] 10. AI8H 2nd-pass Schur scale refit & causal clipping resilience...\n");
    const int64_t M = 16, K = 256;
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    // Extreme rank-deficient + outlier Hessian causing strong causal feedback variance growth
    const int64_t R = 8;
    std::vector<double> X((size_t) R * (size_t) K);
    for (double & v : X) v = (double) nd(rng) * 30.0;
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) {
        H[(size_t) i * (size_t) K + (size_t) i] = 0.005;
        for (int64_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (int64_t r = 0; r < R; ++r) s += X[(size_t) r * (size_t) K + (size_t) i] * X[(size_t) r * (size_t) K + (size_t) j];
            H[(size_t) i * (size_t) K + (size_t) j] += s / (double) R;
        }
    }
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);
    // Inject sharp local spike to exercise causal headroom refit cleanly
    for (int64_t r = 0; r < M; ++r) W[(size_t) r * (size_t) K + 5u] *= 6.0f;

    ai4_v3_hess_plan plan;
    CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, 256, GGML_TYPE_AI8H, 0.02, nullptr, plan), "AI8H ill-cond plan");
    const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AI8H, M, K);
    std::vector<uint8_t> b_noldlq(nb), b_ldlq(nb);
    ai4_v3_encode_opts o_no, o_ld;
    o_no.use_ldlq = false;
    o_ld.use_ldlq = true;
    CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AI8H, W.data(), M, K, nullptr, nullptr, o_no, b_noldlq.data(), nb), "AI8H unwt enc");
    CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AI8H, W.data(), M, K, &plan,   nullptr, o_ld, b_ldlq.data(),   nb), "AI8H LDLQ refit enc");

    std::vector<float> dq_no((size_t) M * (size_t) K), dq_ld((size_t) M * (size_t) K);
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AI8H, b_noldlq.data(), K, 0, dq_no.data()), "deq AI8H unwt");
    CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AI8H, b_ldlq.data(),   K, 0, dq_ld.data()), "deq AI8H ldlq");
    const auto st = ai4_v3_verify_dequant_cpu(GGML_TYPE_AI8H, W.data(), b_ldlq.data(), nb, M, K, 0.9985, true);
    const double db_no = weighted_sqnr_db(W, dq_no, H, M, K);
    const double db_ld = weighted_sqnr_db(W, dq_ld, H, M, K);
    printf("  AI8H 2nd-pass Schur refit SQNR: unwt=%.2f dB -> ldlq=%.2f dB (gain=%+.2f dB, min_cos=%.5f)\n",
           db_no, db_ld, db_ld - db_no, st.min_cos);
    CHECK(st.ok && st.nan_count == 0, "AI8H 2nd-pass verify ok");
    CHECK(db_ld > db_no + 6.0, "AI8H 2nd-pass Schur refit gains >6 dB over RTN");
}

static void test_psp_weak_threshold_skip_and_aif25_psp() {
    printf("[test-v3-encoder-cpu] 11. PSP 0.05 weak-offdiag skip identity & AIF25_V3 intra-tile PSP...\n");
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    // 1. Weak off-diagonal H_rot (|U_tile8[k,c]| ~ 0.015 < 0.05) MUST skip PSP bit-for-bit vs --no-psp
    // even when diagonal weights D vary by 10,000x across the matrix!
    {
        const int64_t M = 16, K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        for (ggml_type t : { GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U, GGML_TYPE_AIF25_V3 }) {
            const int rb = ai4_v3_rot_size(t, K);
            std::vector<float> H_rot_f32((size_t) K * (size_t) K, 0.0f);
            for (int64_t i = 0; i < K; ++i) {
                H_rot_f32[(size_t) i * (size_t) K + (size_t) i] = (i < K / 2) ? 100.0f : 0.01f;
            }
            for (int64_t i = 0; i + 1 < K; i += 2) {
                const float d0 = H_rot_f32[(size_t) i * (size_t) K + (size_t) i];
                const float d1 = H_rot_f32[(size_t) (i + 1) * (size_t) K + (size_t) (i + 1)];
                const float c = 0.015f * std::sqrt(d0 * d1);
                H_rot_f32[(size_t) i * (size_t) K + (size_t) (i + 1)] = c;
                H_rot_f32[(size_t) (i + 1) * (size_t) K + (size_t) i] = c;
            }
            std::vector<float> tmp_m((size_t) K * (size_t) K), H_un((size_t) K * (size_t) K);
            ai4_v3_unrotate_matrix_cpu(H_rot_f32.data(), tmp_m.data(), K, K, rb);
            std::vector<float> tmp_T((size_t) K * (size_t) K);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    tmp_T[(size_t) j * (size_t) K + (size_t) i] = tmp_m[(size_t) i * (size_t) K + (size_t) j];
            ai4_v3_unrotate_matrix_cpu(tmp_T.data(), H_un.data(), K, K, rb);
            std::vector<double> H_weak((size_t) K * (size_t) K);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    H_weak[(size_t) i * (size_t) K + (size_t) j] = 0.5 * ((double) H_un[(size_t) i * (size_t) K + (size_t) j] + (double) H_un[(size_t) j * (size_t) K + (size_t) i]);

            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_fp64(H_weak.data(), K, rb, t, 0.01, nullptr, plan), "weak H plan");
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            std::vector<uint8_t> b_psp(nb), b_no(nb);
            ai4_v3_encode_opts o_psp, o_no;
            o_psp.ldlq_mode = AI4_V3_LDLQ_BLK128; o_psp.mm_iters = 0; o_psp.refine_passes = 2; o_psp.use_psp = true;
            o_no = o_psp; o_no.use_psp = false;
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_psp, b_psp.data(), nb), "weak PSP enc");
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_no,  b_no.data(),  nb), "weak no-PSP enc");
            CHECK(memcmp(b_psp.data(), b_no.data(), nb) == 0, "weak |U| <= 0.05 skips PSP bit-for-bit on %s", ggml_type_name(t));
        }
    }

    // 2. Strong intra-tile (8-col in AIF25 perm128 order) coupling improves AIF25_V3 cleanly via PSP!
    {
        const int64_t M = 16, K = 512;
        const int rb = ai4_v3_rot_size(GGML_TYPE_AIF25_V3, K);
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);

        auto pair_to_colpair = [](int p) {
            const int t = p >> 4, kg = (p >> 2) & 3, h = (p >> 1) & 1, q = p & 1;
            return kg * 16 + h * 8 + t * 2 + q;
        };
        std::vector<float> H_rot_f32((size_t) K * (size_t) K, 0.0f);
        for (int64_t i = 0; i < K; ++i) H_rot_f32[(size_t) i * (size_t) K + (size_t) i] = 0.05f;
        const double v8[8] = { 3.5, -2.8, 2.2, -1.7, 1.3, -0.9, 0.6, -0.4 };
        for (int64_t ch0 = 0; ch0 < K; ch0 += 128) {
            for (int ct = 0; ct < 16; ++ct) {
                int cols8[8];
                for (int m = 0; m < 4; ++m) {
                    const int cp = pair_to_colpair(ct * 4 + m);
                    cols8[2 * m + 0] = (int) ch0 + 2 * cp + 0;
                    cols8[2 * m + 1] = (int) ch0 + 2 * cp + 1;
                }
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j < 8; ++j)
                        H_rot_f32[(size_t) cols8[i] * (size_t) K + (size_t) cols8[j]] += (float) (4.0 * v8[i] * v8[j]);
            }
        }
        std::vector<float> tmp_m((size_t) K * (size_t) K), H_un((size_t) K * (size_t) K);
        ai4_v3_unrotate_matrix_cpu(H_rot_f32.data(), tmp_m.data(), K, K, rb);
        std::vector<float> tmp_T((size_t) K * (size_t) K);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                tmp_T[(size_t) j * (size_t) K + (size_t) i] = tmp_m[(size_t) i * (size_t) K + (size_t) j];
        ai4_v3_unrotate_matrix_cpu(tmp_T.data(), H_un.data(), K, K, rb);
        std::vector<double> H_orig((size_t) K * (size_t) K);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                H_orig[(size_t) i * (size_t) K + (size_t) j] = 0.5 * ((double) H_un[(size_t) i * (size_t) K + (size_t) j] + (double) H_un[(size_t) j * (size_t) K + (size_t) i]);

        ai4_v3_hess_plan plan;
        CHECK(ai4_v3_build_hess_plan_fp64(H_orig.data(), K, rb, GGML_TYPE_AIF25_V3, 0.01, nullptr, plan), "AIF25 PSP plan");
        ai4_v3_encode_opts o_no, o_psp;
        o_no.ldlq_mode = AI4_V3_LDLQ_BLK128; o_no.mm_iters = 0; o_no.refine_passes = 2; o_no.use_psp = false;
        o_psp = o_no; o_psp.use_psp = true;
        std::vector<uint8_t> b_no(nb), b_psp(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_no,  b_no.data(),  nb), "AIF25 no-PSP");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_psp, b_psp.data(), nb), "AIF25 PSP");
        std::vector<float> dq_no((size_t) M * (size_t) K), dq_psp((size_t) M * (size_t) K);
        CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_no.data(),  K, 0, dq_no.data()),  "deq AIF25 no-PSP");
        CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_psp.data(), K, 0, dq_psp.data()), "deq AIF25 PSP");
        const auto st = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_psp.data(), nb, M, K, 0.940, true);
        const double db_no = weighted_sqnr_db(W, dq_no,  H_orig, M, K);
        const double db_ps = weighted_sqnr_db(W, dq_psp, H_orig, M, K);
        const double red = (1.0 - std::pow(10.0, -(db_ps - db_no) / 10.0)) * 100.0;
        printf("  AIF25_V3 intra-8 PSP: no_psp=%.2f dB -> psp=%.2f dB (error reduction = -%.1f%%, min_cos=%.5f)\n",
               db_no, db_ps, red, st.min_cos);
        CHECK(st.ok && st.nan_count == 0, "AIF25 PSP verify ok");
        CHECK(db_ps > db_no + 1.5, "AIF25_V3 PSP gains >1.5 dB on correlated intra-tile H");
    }
}

static void test_sprint1_cpu_p1_p2_fixes() {
    printf("[test-v3-encoder-cpu] 12. P1-5 nonnegative lower scale boundary & P2-1 AIF25 chunk-D normalization...\n");

    // 1. P1-5: ai4_v3_conditional_refit_fp16_row evaluates 0u/1u/2u cleanly when num <= 0 & den > 0 and handles den==0
    {
        std::vector<float> q_eff(256, 0.0f), y_eff(256, 0.0f);
        q_eff[0] = 1.0f;
        y_eff[0] = -1.0f; // num = -1, den = 1 -> optimal nonnegative d >= 0 is exact d = 0 (J = 0 vs J(1) = 3)
        double best_j = 123.0;
        const uint16_t du_neg = ai4_v3_conditional_refit_fp16_row(q_eff.data(), y_eff.data(), nullptr, 2, 0x3C00u, &best_j);
        CHECK(du_neg == 0u && std::fabs(best_j) < 1e-12, "num<=0, den>0 evaluates zero scale (du=0, J=0)");

        y_eff[0] = 1e-7f; // tiny positive optimal scale near FP16 subnormal minimum
        const uint16_t du_sub = ai4_v3_conditional_refit_fp16_row(q_eff.data(), y_eff.data(), nullptr, 2, 0x3C00u, &best_j);
        CHECK((du_sub == 0u || du_sub == 1u || du_sub == 2u) && best_j < 1.0,
              "tiny positive num evaluates nonnegative subnormal scales near zero cleanly");

        q_eff[0] = 0.0f; y_eff[0] = 0.0f;
        const uint16_t du_z = ai4_v3_conditional_refit_fp16_row(q_eff.data(), y_eff.data(), nullptr, 2, 0x3800u, &best_j);
        CHECK(du_z == 0x3800u && std::fabs(best_j) < 1e-12, "degenerate den==0 safely keeps fallback scale");
    }

    // 2. P2-1: AIF25_V3 chunk-level D_tile8 normalization preserves inter-tile Schur weight ratios across 128 cols
    {
        const int64_t M = 16, K = 256;
        const int rb = ai4_v3_rot_size(GGML_TYPE_AIF25_V3, K);
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::mt19937 rng(20261221u);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);

        auto pair_to_colpair = [](int p) {
            const int t = p >> 4, kg = (p >> 2) & 3, h = (p >> 1) & 1, q = p & 1;
            return kg * 16 + h * 8 + t * 2 + q;
        };
        std::vector<float> H_rot_f32((size_t) K * (size_t) K, 0.0f);
        for (int64_t i = 0; i < K; ++i) H_rot_f32[(size_t) i * (size_t) K + (size_t) i] = 0.001f;
        // Tile 0 within each 128-col chunk has 1000x larger Schur weight than tiles 1..15 (plus modest coupling so PSP runs)
        for (int64_t ch0 = 0; ch0 < K; ch0 += 128) {
            int hi_cols[8];
            for (int m = 0; m < 4; ++m) {
                const int cp = pair_to_colpair(m);
                hi_cols[2 * m + 0] = (int) ch0 + 2 * cp + 0;
                hi_cols[2 * m + 1] = (int) ch0 + 2 * cp + 1;
            }
            for (int i = 0; i < 8; ++i) H_rot_f32[(size_t) hi_cols[i] * (size_t) K + (size_t) hi_cols[i]] = 100.0f;
            H_rot_f32[(size_t) hi_cols[0] * (size_t) K + (size_t) hi_cols[1]] = 20.0f;
            H_rot_f32[(size_t) hi_cols[1] * (size_t) K + (size_t) hi_cols[0]] = 20.0f;
        }
        std::vector<float> tmp_m((size_t) K * (size_t) K), H_un((size_t) K * (size_t) K);
        ai4_v3_unrotate_matrix_cpu(H_rot_f32.data(), tmp_m.data(), K, K, rb);
        std::vector<float> tmp_T((size_t) K * (size_t) K);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                tmp_T[(size_t) j * (size_t) K + (size_t) i] = tmp_m[(size_t) i * (size_t) K + (size_t) j];
        ai4_v3_unrotate_matrix_cpu(tmp_T.data(), H_un.data(), K, K, rb);
        std::vector<double> H_orig((size_t) K * (size_t) K);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                H_orig[(size_t) i * (size_t) K + (size_t) j] = 0.5 * ((double) H_un[(size_t) i * (size_t) K + (size_t) j] + (double) H_un[(size_t) j * (size_t) K + (size_t) i]);

        ai4_v3_hess_plan plan;
        CHECK(ai4_v3_build_hess_plan_fp64(H_orig.data(), K, rb, GGML_TYPE_AIF25_V3, 0.01, nullptr, plan), "AIF25 chunk-D plan");
        ai4_v3_encode_opts o_unw, o_h;
        o_unw.ldlq_mode = AI4_V3_LDLQ_BLK128; o_unw.mm_iters = 0; o_unw.refine_passes = 2; o_unw.use_psp = true;
        o_h = o_unw;
        std::vector<uint8_t> b_unw(nb), b_h(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, nullptr, nullptr, o_unw, b_unw.data(), nb), "AIF25 unw enc");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_h, b_h.data(), nb), "AIF25 H enc");
        std::vector<float> dq_u((size_t) M * (size_t) K), dq_h((size_t) M * (size_t) K);
        CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_unw.data(), K, 0, dq_u.data()), "deq unw");
        CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_h.data(), K, 0, dq_h.data()), "deq H");
        const double db_u = weighted_sqnr_db(W, dq_u, H_orig, M, K);
        const double db_h = weighted_sqnr_db(W, dq_h, H_orig, M, K);
        const auto st = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_h.data(), nb, M, K, 0.90, true);
        printf("  AIF25 chunk-D 128-col normalization: unw=%.2f dB -> H-LDLQ=%.2f dB (min_cos=%.5f)\n",
               db_u, db_h, st.min_cos);
        CHECK(st.ok && st.nan_count == 0 && db_h > db_u + 1.5,
              "chunk-level D_tile8 preserves inter-tile Schur weight prioritization (+>1.5 dB)");
    }
}

static void test_h256_joint_schur_refit_and_verifier() {
    printf("=== Test 13: H256 Coupled Joint Schur Refit (AIF35_V3 & AIF25_V3) + Verifier Hardening ===\n");
    std::mt19937 rng(20261219);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    {
        const int64_t M = 16, K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);

        std::vector<double> H((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H[(size_t) i * (size_t) K + (size_t) i] = 1.0;
        for (int m = 0; m < 12; ++m) {
            std::vector<double> v((size_t) K, 0.0);
            for (int64_t i = 0; i < K; ++i) {
                v[(size_t) i] = (double) nd(rng) * 35.0;
            }
            for (int64_t i = 0; i < K; ++i) {
                for (int64_t j = 0; j < K; ++j) {
                    H[(size_t) i * (size_t) K + (size_t) j] += v[(size_t) i] * v[(size_t) j];
                }
            }
        }
        for (int sp = 0; sp < 2; ++sp) {
            for (int k = 0; k < 16; ++k) {
                const int64_t a = sp * 256 + k * 7;
                const int64_t b = sp * 256 + 128 + k * 7;
                H[(size_t) a * (size_t) K + (size_t) a] += 2500.0;
                H[(size_t) b * (size_t) K + (size_t) b] += 2500.0;
                H[(size_t) a * (size_t) K + (size_t) b] += 2200.0;
                H[(size_t) b * (size_t) K + (size_t) a] += 2200.0;
            }
        }

        for (ggml_type t : { GGML_TYPE_AIF35_V3, GGML_TYPE_AIF25_V3 }) {
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, 256, t, 0.02, nullptr, plan), "build correlated H256 plan");
            ai4_v3_encode_opts o_h, o_u;
            o_h.ldlq_mode = AI4_V3_LDLQ_AUTO; o_h.mm_iters = 2; o_h.refine_passes = 2; o_h.hess_scale = true;
            o_u.ldlq_mode = AI4_V3_LDLQ_AUTO; o_u.mm_iters = 0; o_u.refine_passes = 2; o_u.hess_scale = false;

            std::vector<uint8_t> enc_h(nb), enc_u(nb);
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o_h, enc_h.data(), nb), "correlated H256 encode");
            CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, o_u, enc_u.data(), nb), "unweighted H256 encode");

            std::vector<float> deq_h((size_t) M * (size_t) K), deq_u((size_t) M * (size_t) K);
            CHECK(ggml_ai4_dequantize_slab(t, enc_h.data(), K, 0, deq_h.data()), "deq H256");
            CHECK(ggml_ai4_dequantize_slab(t, enc_u.data(), K, 0, deq_u.data()), "deq unw H256");

            const double db_h = weighted_sqnr_db(W, deq_h, H, M, K);
            const double db_u = weighted_sqnr_db(W, deq_u, H, M, K);
            const auto st = ai4_v3_verify_dequant_cpu(t, W.data(), enc_h.data(), nb, M, K, 0.94, true);

            const size_t blk_b = (t == GGML_TYPE_AIF35_V3) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN256_BYTES;
            auto eval_scaled_db = [&](float mult) -> double {
                std::vector<uint8_t> pert = enc_h;
                for (int sp = 0; sp < 2; ++sp) {
                    uint16_t * dh = reinterpret_cast<uint16_t *>(pert.data() + (size_t) sp * blk_b);
                    for (int r = 0; r < 16; ++r) {
                        const float df = ggml_fp16_to_fp32(dh[r]) * mult;
                        dh[r] = ggml_fp32_to_fp16(df);
                    }
                }
                std::vector<float> dq((size_t) M * (size_t) K);
                CHECK(ggml_ai4_dequantize_slab(t, pert.data(), K, 0, dq.data()), "deq pert");
                return weighted_sqnr_db(W, dq, H, M, K);
            };
            const double db_lo = eval_scaled_db(0.75f);
            const double db_hi = eval_scaled_db(1.25f);

            printf("  %-10s correlated H256: H-LDLQ=%.2f dB vs unw=%.2f dB (+%.2f dB) | pert(0.75x)=%.2f pert(1.25x)=%.2f | cos=%.5f rel_rmse=%.4f\n",
                   ggml_type_name(t), db_h, db_u, db_h - db_u, db_lo, db_hi, st.min_cos, st.rel_rmse);
            CHECK(st.ok, "correlated H256 verify passes");
            CHECK(db_h > db_u + 1.0, "correlated H256 joint Schur refit beats unweighted by >1 dB");
            CHECK(db_h > db_lo && db_h > db_hi, "joint Schur refit scale sits near exact H-weighted optimum");
        }
    }

    {
        const int64_t M = 16, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF35_V3, M, K);
        std::vector<float> W_zero((size_t) M * (size_t) K, 0.0f);
        std::vector<float> W_nz((size_t) M * (size_t) K);
        for (float & v : W_nz) v = nd(rng);
        std::vector<uint8_t> enc_zero(nb, 0u), enc_nz(nb, 0u);

        CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_zero.data(), K, enc_zero.data(), nb), "quantize all-zero slab");
        CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_nz.data(),   K, enc_nz.data(),   nb), "quantize non-zero slab");

        const auto st_zz = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_zero.data(), enc_zero.data(), nb, M, K, 0.95, true);
        CHECK(st_zz.ok && st_zz.nan_count == 0, "all-zero ref + all-zero encoded must pass");

        const auto st_nz_z = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_nz.data(), enc_zero.data(), nb, M, K, 0.95, true);
        CHECK(!st_nz_z.ok, "non-zero ref collapsed to all-zero encoded must FAIL verifier");

        const auto st_z_nz = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_zero.data(), enc_nz.data(), nb, M, K, 0.95, true);
        CHECK(!st_z_nz.ok, "all-zero ref with non-zero encoded must FAIL verifier");

        std::vector<float> W_nan = W_nz;
        W_nan[17] = std::numeric_limits<float>::quiet_NaN();
        const auto st_nan = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_nan.data(), enc_nz.data(), nb, M, K, 0.95, true);
        CHECK(!st_nan.ok && st_nan.nan_count > 0, "NaN in W_ref must FAIL verifier");

        std::vector<uint8_t> enc_3x = enc_nz;
        uint16_t * dh = reinterpret_cast<uint16_t *>(enc_3x.data());
        for (int r = 0; r < 16; ++r) {
            dh[r] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(dh[r]) * 3.0f);
        }
        const auto st_3x = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_nz.data(), enc_3x.data(), nb, M, K, 0.95, true);
        CHECK(!st_3x.ok && st_3x.rel_rmse > 1.5, "3x scale corruption must FAIL verifier rel_rmse check despite high cosine");

        {
            const int64_t M3 = 48;
            const size_t nb3 = ai4_v3_tensor_nbytes(GGML_TYPE_AIF35_V3, M3, K);
            std::vector<float> W3((size_t) M3 * (size_t) K);
            for (float & v : W3) v = nd(rng);
            std::vector<uint8_t> enc3(nb3, 0u);
            const size_t sb1 = nb3 / 3u;
            CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W3.data() + 0 * 16 * K, K, enc3.data() + 0 * sb1, sb1), "quantize slab 0");
            CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W3.data() + 1 * 16 * K, K, enc3.data() + 1 * sb1, sb1), "quantize slab 1");
            const auto st_az = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W3.data(), enc3.data(), nb3, M3, K, 0.0, true);
            CHECK(!st_az.ok, "asymmetric-zero slab must FAIL verifier even at min_cos_thresh=0.0");
        }

        std::vector<uint8_t> enc_bad(nb, 0u);
        CHECK(!ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_nan.data(), K, enc_bad.data(), nb), "NaN source must fail quantize_slab");
        W_nan[17] = std::numeric_limits<float>::infinity();
        CHECK(!ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_nan.data(), K, enc_bad.data(), nb), "Inf source must fail quantize_slab");
        printf("  [PASS] verifier zero/collapse/NaN/3x-scale + quantize_slab nonfinite rejection\n");
    }
}

// Emulate the CUDA butterfly order, history buffers and transposed backpointers without initializing CUDA.
static int emulate_aif25_chunk(const float * y, float scale, const ai4_v3_hess_plan & plan, const float * d, bool full, uint32_t * words, float * q) {
    memset(words, 0, 40);
    if (scale <= 0.0f) {
        memset(q, 0, 128 * sizeof(float));
        return 0;
    }
    float target[128];
    for (int p = 0; p < 64; ++p) {
        const int cp = ggml_aif25_v3_pair_to_colpair(p);
        target[2 * p] = y[2 * cp];
        target[2 * p + 1] = y[2 * cp + 1];
    }

    constexpr float inf = 1e30f;
    float scores[2][2048];
    uint16_t history[2][3 * 2112];
    uint8_t arg[64][2048];
    uint16_t st[64];
    int ring = -1;
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = 0; t < 2048; ++t) scores[0][t] = pass && t != ring ? inf : 0.0f;
        int best = 0;
        float cost = inf;
        const int first = pass ? 0 : 63 - AIF25_V3_ROLL;
        for (int s = 0; s < 64; ++s) {
            const int p = (s + (pass ? 0 : AIF25_V3_ROLL)) & 63;
            const int m = p & 3;
            const float * u = plan.U_tile8.empty() ? nullptr : plan.U_tile8.data() + (p / 4) * 64;
            bool psp = false;
            if (u) {
                for (int i = 0; i < 64; ++i) psp |= i % 8 > i / 8 && std::fabs(u[i]) > 0.05f;
            }
            const float * prev = scores[s & 1];
            const uint16_t * cur = history[s & 1];
            uint16_t * next = history[1 - (s & 1)];
            for (int g = 0; g < 64; ++g) {
                if (pass && s == 63 && g != (ring & 63)) continue;
                bool skip = aif25_can_prune(full, ring, s);
                for (int l = 0; l < 32 && skip; ++l) skip = prev[g * 32 + l] == inf;
                float a[32][2];
                for (int l = 0; l < 32 && !skip; ++l) {
                    const int pred = g * 32 + l;
                    a[l][0] = target[2 * p];
                    a[l][1] = target[2 * p + 1];
                    for (int k = 0; psp && s && k < m; ++k) {
                        const int src = !full && prev[pred] == inf ? 0 : pred;
                        const uint32_t state = full ? aif25_history_state<true>(cur, src, 0, m, k)
                                                    : aif25_history_state<false>(cur, src, cur[aif25_pad(pred)], m, k);
                        uint8_t level[2];
                        ggml_aif25_v3_decode_state_u8(state, &level[0], &level[1]);
                        for (int j = 0; j < 2; ++j) {
                            const int i = 2 * k + j;
                            const float e = target[2 * (p - m) + i] - (level[j] - 22.5f) * scale;
                            for (int b = 0; b < 2; ++b) a[l][b] = std::fma(e, u[i * 8 + 2 * m + b], a[l][b]);
                        }
                    }
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int t = lane * 64 + g;
                    if (pass && s == 63 && t != ring) continue;
                    float bc = inf;
                    int lo = 0;
                    for (int l = 0; l < 32 && !skip; ++l) {
                        uint8_t x, z;
                        ggml_aif25_v3_decode_state_u8(t * 32 + l, &x, &z);
                        const float v = (x - 22.5f) * scale;
                        const float e0 = v - a[l][0];
                        const float intra = psp ? (target[2 * p] - v) * u[2 * m * 8 + 2 * m + 1] : 0.0f;
                        const float e1 = (z - 22.5f) * scale - (a[l][1] + intra);
                        const float c0 = psp ? d[2 * p] * (e0 * e0) : d[2 * p] * e0 * e0;
                        const float c1 = psp ? d[2 * p + 1] * (e1 * e1) : d[2 * p + 1] * e1 * e1;
                        const float c = prev[g * 32 + l] + c0 + c1;
                        if (c < bc) { bc = c; lo = l; }
                    }
                    if (s == 63) {
                        const int state = t * 32 + lo;
                        if (bc < cost || (bc == cost && state < best)) { best = state; cost = bc; }
                        continue;
                    }
                    scores[1 - (s & 1)][t] = bc;
                    if (s >= first) arg[s + 1][g * 32 + lane] = (uint8_t) lo;
                    if (psp && m < 3) {
                        if (full) {
                            aif25_save_full_history(next, cur, m, t, lo, bc < inf);
                        } else {
                            const uint32_t prefix = m ? cur[aif25_pad(g * 32 + lo)] : 0;
                            next[aif25_pad(t)] = aif25_compact_history(cur, m, lo, prefix, bc < inf);
                        }
                    }
                }
            }
        }
        for (int s = 63; s >= first; --s) {
            st[s] = (uint16_t) best;
            const int t = best & 2047;
            if (s > first) best = t * 32 + arg[s][(t & 63) * 32 + (t >> 6)];
        }
        if (!pass) ring = st[first] >> 5;
    }
    for (int p = 0; p < 64; ++p) {
        for (int b = 0; b < 5; ++b) {
            const int bit = (5 * p + 11 + b) % 320;
            words[bit / 32] |= ((st[p] >> (11 + b)) & 1u) << (bit % 32);
        }
        uint8_t x, z;
        ggml_aif25_v3_decode_state_u8(st[p], &x, &z);
        const int cp = ggml_aif25_v3_pair_to_colpair(p);
        q[2 * cp] = x - 22.5f;
        q[2 * cp + 1] = z - 22.5f;
    }
    return ring;
}

static void test_aif25_survivors() {
    printf("[test-v3-encoder-cpu] AIF25 CUDA survivor emulation (10 words and 128 decoded values per case)...\n");
    ai4_v3_hess_plan plan;
    float y[128];
    for (float & v : y) v = -7.604f;
    auto check = [&](const char * name, float scale, bool full, int seam = -1, const ai4_v3_tile_diag * upload = nullptr) {
        uint32_t ref[10], words[10], words_slow[10];
        float expected[128], q[128], q_slow[128];
        const ai4_v3_tile_diag base = { &plan.D_tile8, plan.D_tile8.data() };
        const ai4_v3_tile_diag & src = upload ? *upload : base;
        aif25_chunk_dispatch fast_disp, slow_disp;
        CHECK(aif25_select_chunk_dispatch(src, {}, 0, 0, true, fast_disp) && fast_disp.device, "%s fast dispatch", name);
        CHECK(aif25_select_chunk_dispatch(src, {}, 0, 0, false, slow_disp) && slow_disp.device == fast_disp.device, "%s fallback dispatch", name);
        if (!fast_disp.device) return 0u;
        CHECK(fast_disp.full_history == full, "%s fast full_history", name);
        CHECK(fast_disp.use_edges, "%s fast path keeps predecoded edges even with full history", name);
        CHECK(slow_disp.full_history && !slow_disp.use_edges, "%s fallback forces full history without edge table", name);
        ai4_v3_test_aif25_reference(y, scale, plan, ref, expected);
        const int ring = emulate_aif25_chunk(y, scale, plan, fast_disp.device, fast_disp.full_history, words, q);
        const int ring_slow = emulate_aif25_chunk(y, scale, plan, slow_disp.device, slow_disp.full_history, words_slow, q_slow);
        if (seam >= 0) CHECK(ring == seam, "%s seam %d vs %d", name, ring, seam);
        CHECK(ring == ring_slow, "%s fast vs fallback seam %d vs %d", name, ring, ring_slow);
        CHECK(memcmp(words, ref, sizeof(words)) == 0, "%s packed words (first %08x vs %08x)", name, words[0], ref[0]);
        CHECK(memcmp(q, expected, sizeof(q)) == 0, "%s decoded values", name);
        CHECK(memcmp(words, words_slow, sizeof(words)) == 0, "%s fast vs fallback packed words", name);
        CHECK(memcmp(q, q_slow, sizeof(q)) == 0, "%s fast vs fallback decoded values", name);
        printf("  %s seam=%d first=%08x\n", name, ring, words[0]);
        return words[0];
    };
    CHECK(aif25_fast_enc_parse(nullptr), "unset LLAMA_AIF25_FAST_ENC defaults on");
    CHECK(aif25_fast_enc_parse(""), "empty LLAMA_AIF25_FAST_ENC defaults on");
    CHECK(aif25_fast_enc_parse("1"), "LLAMA_AIF25_FAST_ENC=1 enables fast path");
    CHECK(!aif25_fast_enc_parse("0"), "LLAMA_AIF25_FAST_ENC=0 disables fast path");
    // Verify predecoded edge-table indexing matches on-the-fly decoding across all 65536 edges.
    {
        std::vector<uint32_t> edge_table(4u * 2048u * 4u, 0u);
        for (int idx = 0; idx < 4 * 2048; ++idx) {
            const int t = ((idx & 31) << 6) | ((idx >> 5) & 63);
            const int lo = (idx >> 11) * 8;
            for (int j = 0; j < 4; ++j) {
                uint8_t a, b, c, d;
                ggml_aif25_v3_decode_state_u8((uint32_t) (t * 32 + lo + 2 * j), &a, &b);
                ggml_aif25_v3_decode_state_u8((uint32_t) (t * 32 + lo + 2 * j + 1), &c, &d);
                edge_table[(size_t) idx * 4u + (size_t) j] = (uint32_t) a | ((uint32_t) b << 8) | ((uint32_t) c << 16) | ((uint32_t) d << 24);
            }
        }
        bool edges_match = true;
        for (int group = 0; group < 64 && edges_match; ++group) {
            for (int lane = 0; lane < 32 && edges_match; ++lane) {
                const int pred = group * 32 + lane;
                const int t = lane * 64 + group;
                for (int base = 0; base < 32; base += 8) {
                    const uint32_t * pack = &edge_table[((size_t) (base / 8) * 2048u + (size_t) pred) * 4u];
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t uv = pack[j / 2] >> (16 * (j & 1));
                        uint8_t u0 = 0, u1 = 0;
                        ggml_aif25_v3_decode_state_u8((uint32_t) (t * 32 + base + j), &u0, &u1);
                        if ((uv & 255u) != u0 || ((uv >> 8) & 255u) != u1) { edges_match = false; break; }
                    }
                }
            }
        }
        CHECK(edges_match, "AIF25 predecoded edge table matches on-the-fly decode across all 65536 transitions");
    }
    plan.D_tile8.assign(128, 1.0f);
    plan.D_tile8[0] = 0x1p108f;
    plan.D_tile8[2] = -0x1p100f;
    CHECK(check("sentinel recovery", 1.0f, true, 992) == 0x000133e0u, "review counterexample");
    {
        ai4_v3_hess_plan aitk;
        aitk.K = 256;
        aitk.for_aitk = true;
        aitk.G_sub8.resize(2 * 128 * 128);
        aitk.D_tile8.assign(256, 1.0f);
        aitk.D_tile8_blk8 = plan.D_tile8;
        aitk.D_tile8_blk8.resize(256, 1.0f);
        ai4_v3_encode_opts opts;
        opts.ldlq_mode = AI4_V3_LDLQ_BLK8;
        opts.use_psp = false;
        opts.refine_passes = 1;
        const auto & src = ai4_v3_aitk_diagonal(aitk, ai4_v3_plan_prefers_aitk_blk8(&aitk, opts));
        std::vector<float> uploaded = src;
        const ai4_v3_tile_diag base = { &src, uploaded.data() };
        CHECK(check("AIF25 with AITk BLK8 plan", 1.0f, true, 992, &base) == 0x000133e0u, "mismatched plan sentinel recovery");

        aif25_chunk_dispatch disp;
        CHECK(aif25_select_chunk_dispatch(base, {}, 0, 0, true, disp) && disp.device == uploaded.data() && disp.full_history && disp.use_edges,
              "negative first chunk with fast_enc=true keeps predecoded edges + full history");
        CHECK(aif25_select_chunk_dispatch(base, {}, 0, 0, false, disp) && disp.device == uploaded.data() && disp.full_history && !disp.use_edges,
              "negative first chunk with fast_enc=false disables predecoded edges + keeps full history");
        CHECK(aif25_select_chunk_dispatch(base, {}, 0, 1, true, disp) && disp.device == uploaded.data() + 128 && !disp.full_history && disp.use_edges,
              "nonnegative second chunk with fast_enc=true uses compact history + predecoded edges");
        CHECK(aif25_select_chunk_dispatch(base, {}, 0, 1, false, disp) && disp.device == uploaded.data() + 128 && disp.full_history && !disp.use_edges,
              "kill switch forces full history without edges on second chunk");
        CHECK(!aif25_select_chunk_dispatch(base, {}, 0, 2, true, disp), "missing diagonal chunk");
        CHECK(!aif25_select_chunk_dispatch(base, {}, 0, 2, false, disp), "missing diagonal chunk with kill switch");
        const ai4_v3_tile_diag ordinary = { &aitk.D_tile8, aitk.D_tile8.data() };
        CHECK(aif25_select_chunk_dispatch(ordinary, base, 0, 0, true, disp) && disp.device == ordinary.device && !disp.full_history && disp.use_edges,
              "ordinary diagonal with fast_enc=true");
        CHECK(aif25_select_chunk_dispatch(ordinary, base, 0, 0, false, disp) && disp.device == ordinary.device && disp.full_history && !disp.use_edges,
              "ordinary diagonal with kill switch");
        CHECK(aif25_select_chunk_dispatch(ordinary, base, 16, 0, true, disp) && disp.device == base.device && disp.full_history && disp.use_edges,
              "sub16 negative diagonal keeps predecoded edges when fast_enc=true");
        CHECK(aif25_select_chunk_dispatch(ordinary, base, 16, 0, false, disp) && disp.device == base.device && disp.full_history && !disp.use_edges,
              "sub16 negative diagonal disables edges when fast_enc=false");
        CHECK(aif25_select_chunk_dispatch(ordinary, base, 32, 0, true, disp) && !disp.device && !disp.full_history && disp.use_edges,
              "sub32 has no diagonal and keeps edges when fast_enc=true");
        CHECK(aif25_select_chunk_dispatch(ordinary, base, 32, 0, false, disp) && !disp.device && disp.full_history && !disp.use_edges,
              "sub32 with kill switch forces full history without edges");
    }
    plan.U_tile8.assign(16 * 64, 0.0f);
    plan.U_tile8[2] = 0.5f;
    check("PSP no winner", 1.0f, true);
    plan.D_tile8.assign(128, 1.0f);
    plan.D_tile8[10] = 0x1p108f;
    plan.D_tile8[12] = -0x1p100f;
    plan.U_tile8[64 + 4] = 0.5f;
    check("PSP no winner with prefix", 1.0f, true);
    check("zero scale", 0.0f, true);
    plan.D_tile8.assign(128, 0.0f);
    CHECK(check("ties", 1.0f, false, 0) == 0, "lowest state must win");
    plan.D_tile8.assign(128, 1.0f);
    plan.U_tile8.assign(16 * 64, 0.0f);
    for (int i = 0; i < 128; ++i) y[i] = (i * 53 % 101 - 50) * 0.125f;
    for (int t = 0; t < 16; ++t) {
        plan.U_tile8[t * 64 + 2] = t % 2 ? 0.05f : 0.25f;
        plan.U_tile8[t * 64 + 7] = t % 2 ? 0.0f : -0.125f;
    }
    check("mixed PSP", 0.5f, false);
    plan.D_tile8[127] = -1.0f;
    check("mixed PSP negative tail", 0.5f, true);
    plan.D_tile8[127] = 1.0f;
    y[0] = std::numeric_limits<float>::quiet_NaN();
    check("NaN", 1.0f, false);
    y[0] = std::numeric_limits<float>::infinity();
    check("infinity", 1.0f, false);
}

int main() {
    test_aif25_survivors();
    test_all_4_formats_roundtrip();
    test_diag_imatrix_intra_block_ldlq();
    test_full_hess_ldlq_gain();
    test_pre_hadamard_pis();
    test_qwen35_gdn_permutation();
    test_aitk_blk8_extreme_outlier_and_u2_span();
    test_aitk_full_tile_psp();
    test_aif25_cross_span_replay();
    test_conditional_scale_19_13_and_2pass();
    test_ai8h_schur_refit_and_clipping();
    test_psp_weak_threshold_skip_and_aif25_psp();
    test_sprint1_cpu_p1_p2_fixes();
    test_h256_joint_schur_refit_and_verifier();
    if (g_failures == 0) {
        printf("\n[test-v3-encoder-cpu] ALL CPU TESTS PASSED (failures=0)\n");
        return 0;
    }
    fprintf(stderr, "\n[test-v3-encoder-cpu] FAILED (%d failures)\n", g_failures);
    return 1;
}
