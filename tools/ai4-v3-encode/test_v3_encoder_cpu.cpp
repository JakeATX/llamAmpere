#include "ai4_v3_encode.h"
#include "aif25-survivor.h"
#include "ait5v_encode.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-aitvl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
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

static void test_slab_verify_ultra_and_schur_retry() {
    printf("[test-v3-encoder-cpu] 15. Zero/corrupt slab verify, ultra AIF25/AIF35, Schur retry consistency...\n");
    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // P0.6: zero-energy slab vs mixed vs asymmetric zero vs corrupted non-zero slab
    {
        const int64_t M = 32, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        const size_t slab_b = ggml_ai4_slab_nbytes(GGML_TYPE_AIF25_V3, K);
        std::vector<float> W_zero((size_t) M * (size_t) K, 0.0f);
        std::vector<uint8_t> enc_zero(nb, 0);
        ai4_v3_encode_opts o;
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W_zero.data(), M, K, nullptr, nullptr, o, enc_zero.data(), nb), "encode zero tensor");
        const auto vz = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_zero.data(), enc_zero.data(), nb, M, K, 0.90, true);
        CHECK(vz.ok && vz.min_cos == 1.0 && vz.rel_rmse == 0.0 && vz.nan_count == 0, "true zero-energy slabs verify OK");

        std::vector<float> W_mix((size_t) M * (size_t) K, 0.0f);
        for (int64_t i = 0; i < 16 * K; ++i) W_mix[(size_t) i] = nd(rng);
        std::vector<uint8_t> enc_mix(nb, 0);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W_mix.data(), M, K, nullptr, nullptr, o, enc_mix.data(), nb), "encode mixed tensor");
        const auto vm = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_mix.data(), enc_mix.data(), nb, M, K, 0.85, true);
        CHECK(vm.ok && vm.nan_count == 0, "mixed non-zero + zero-energy slab verifies OK");

        // Asymmetric zero: non-zero W vs zeroed encoded bytes -> FAIL (min_cos=0, NaNs=0)
        std::vector<uint8_t> enc_bad0(nb, 0);
        const auto va0 = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_mix.data(), enc_bad0.data(), nb, M, K, 0.85, true);
        CHECK(!va0.ok && va0.min_cos == 0.0 && va0.nan_count == 0, "non-zero W vs zeroed encoded bytes fails verify");

        // Asymmetric zero: zero W vs non-zero encoded slab -> FAIL
        std::vector<uint8_t> enc_nz_on_zero(nb, 0);
        std::memcpy(enc_nz_on_zero.data(), enc_mix.data(), slab_b);
        const auto va1 = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_zero.data(), enc_nz_on_zero.data(), nb, M, K, 0.85, true);
        CHECK(!va1.ok && va1.min_cos == 0.0 && va1.nan_count == 0, "zero W vs non-zero encoded slab fails verify");

        // Corrupted non-zero slab (negated reference vs encoded) -> FAIL
        std::vector<float> W_neg = W_mix;
        for (float & v : W_neg) v = -v;
        const auto vc = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_neg.data(), enc_mix.data(), nb, M, K, 0.85, true);
        CHECK(!vc.ok && vc.nan_count == 0, "corrupted/sign-flipped non-zero slab fails verify");
    }

    // P1.4: ultra (BLK8) must match standard (AUTO_BLK8) on AIF25_V3 & AIF35_V3 (does not suppress auto_sub16 or MM-Viterbi)
    {
        const int64_t M = 16, K = 256;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        // Case A: high intra_gain_db (> 0.45 dB) on EVERY chunk -> auto_sub16 path (built in rotated space so both chunks are strongly correlated)
        auto unrot_sym = [&](const std::vector<double> & A_rot) {
            std::vector<float> Af((size_t) K * (size_t) K), T1((size_t) K * (size_t) K), T2((size_t) K * (size_t) K), Hout((size_t) K * (size_t) K);
            for (size_t i = 0; i < Af.size(); ++i) Af[i] = (float) A_rot[i];
            ai4_v3_unrotate_matrix_cpu(Af.data(), T1.data(), K, K, 256);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    T2[(size_t) j * (size_t) K + (size_t) i] = T1[(size_t) i * (size_t) K + (size_t) j];
            ai4_v3_unrotate_matrix_cpu(T2.data(), Hout.data(), K, K, 256);
            std::vector<double> Hd((size_t) K * (size_t) K);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    Hd[(size_t) i * (size_t) K + (size_t) j] = 0.5 * ((double) Hout[(size_t) i * (size_t) K + (size_t) j] +
                                                                       (double) Hout[(size_t) j * (size_t) K + (size_t) i]);
            return Hd;
        };
        std::vector<double> A_hi((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) A_hi[(size_t) i * (size_t) K + (size_t) i] = 0.05;
        for (int64_t blk_off : { (int64_t) 0, (int64_t) 128 }) {
            for (int64_t i = 0; i < 64; ++i)
                for (int64_t j = 0; j < 64; ++j)
                    A_hi[(size_t) (blk_off + i) * (size_t) K + (size_t) (blk_off + j)] += 10.0;
        }
        const std::vector<double> H_hi = unrot_sym(A_hi);
        // Case B: near-identity Hessian (intra_gain_db <= 0.45 dB) -> ring + MM-Viterbi path
        std::vector<double> H_lo((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) H_lo[(size_t) i * (size_t) K + (size_t) i] = 1.0 + 0.01 * (double) (i % 7);

        for (ggml_type ty : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF35_V3 }) {
            const size_t nb = ai4_v3_tensor_nbytes(ty, M, K);
            const int rb = ai4_v3_rot_size(ty, K);
            for (int ci = 0; ci < 2; ++ci) {
                const auto & H = (ci == 0) ? H_hi : H_lo;
                ai4_v3_hess_plan plan;
                CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, rb, ty, 0.02, nullptr, plan), "build plan for P1.4");
                if (ci == 0) {
                    bool all_hi = !plan.intra_gain_db.empty();
                    for (float g : plan.intra_gain_db) if (g <= 0.45f) all_hi = false;
                    CHECK(all_hi, "high-gain Hessian exceeds 0.45 dB auto_sub16 threshold on every chunk");
                } else {
                    bool all_lo = true;
                    for (float g : plan.intra_gain_db) if (g > 0.45f) all_lo = false;
                    CHECK(all_lo, "low-gain Hessian stays below 0.45 dB threshold (MM-Viterbi path)");
                }
                ai4_v3_encode_opts o_std, o_ult, o_128;
                o_std.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8; o_std.mm_iters = 2; o_std.refine_passes = 2;
                o_ult.ldlq_mode = AI4_V3_LDLQ_BLK8;      o_ult.mm_iters = 2; o_ult.refine_passes = 2;
                o_128.ldlq_mode = AI4_V3_LDLQ_BLK128;    o_128.mm_iters = 0; o_128.refine_passes = 2;
                std::vector<uint8_t> b_std(nb), b_ult(nb), b_128(nb);
                CHECK(ai4_v3_cpu_encode_tensor_ex(ty, W.data(), M, K, &plan, nullptr, o_std, b_std.data(), nb), "std encode");
                CHECK(ai4_v3_cpu_encode_tensor_ex(ty, W.data(), M, K, &plan, nullptr, o_ult, b_ult.data(), nb), "ultra encode");
                CHECK(ai4_v3_cpu_encode_tensor_ex(ty, W.data(), M, K, &plan, nullptr, o_128, b_128.data(), nb), "blk128 encode");
                CHECK(b_ult == b_std, "ultra (BLK8) matches standard (AUTO_BLK8) on AIF25_V3/AIF35_V3");
                if (ci == 0) {
                    ai4_v3_encode_opts o_sub;
                    o_sub.ldlq_mode = AI4_V3_LDLQ_SUBBLK16; o_sub.mm_iters = 0; o_sub.refine_passes = 2;
                    std::vector<uint8_t> b_sub(nb);
                    CHECK(ai4_v3_cpu_encode_tensor_ex(ty, W.data(), M, K, &plan, nullptr, o_sub, b_sub.data(), nb), "sub16 encode");
                    CHECK(b_ult == b_sub, "ultra selects SUBBLK16 when intra_gain_db > 0.45 dB");
                }
            }
        }
    }

    // P1.5: Schur/Cholesky retry consistency + clean failure propagation
    {
        const int64_t K = 256;
        const int rb = 256;
        const double damp = 0.05;
        // Build A_rot directly with diag=1.0 (lambda = 0.05, init_damp = 0.0505 on diag),
        // and place eigenvalue -1.5*lambda in rotated chunk 1 [128..255] via two equal coords (128, 129)
        // coupled to chunk 0 (0, 128) so G_panel = A_{01} * Sk_accepted^{-1} is non-trivial!
        auto unrot_H = [&](const std::vector<double> & A_rot) {
            std::vector<float> Af((size_t) K * (size_t) K), T1((size_t) K * (size_t) K), T2((size_t) K * (size_t) K), Hout((size_t) K * (size_t) K);
            for (size_t i = 0; i < Af.size(); ++i) Af[i] = (float) A_rot[i];
            ai4_v3_unrotate_matrix_cpu(Af.data(), T1.data(), K, K, rb);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    T2[(size_t) j * (size_t) K + (size_t) i] = T1[(size_t) i * (size_t) K + (size_t) j];
            ai4_v3_unrotate_matrix_cpu(T2.data(), Hout.data(), K, K, rb);
            std::vector<double> Hd((size_t) K * (size_t) K);
            for (int64_t i = 0; i < K; ++i)
                for (int64_t j = 0; j < K; ++j)
                    Hd[(size_t) i * (size_t) K + (size_t) j] = 0.5 * ((double) Hout[(size_t) i * (size_t) K + (size_t) j] +
                                                                       (double) Hout[(size_t) j * (size_t) K + (size_t) i]);
            return Hd;
        };
        // Eigenvector (e_128 + e_129)/sqrt(2) has eigenvalue 1 - (1 + 1.5*damp) = -1.5*damp before initial damp,
        // wait: after initial damp (+1.01*damp), eigenvalue is -0.49*damp < 0 (1st Cholesky FAILS),
        // and after +lambda (+damp) retry, eigenvalue is +0.51*damp > 0 (retry SUCCEEDS)!
        // Wait: to keep chunk 0 SPD too, give off-diag A[0,128]=0.05 only.
        std::vector<double> A_rot((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) A_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0;
        const double off = 1.0 + 1.5 * damp; // 1.075 -> min_eig(Sk_init) = 1.0 + 0.0505 - 1.075 = -0.0245 < 0; +0.05 = +0.0255 > 0
        A_rot[128u * K + 129u] = A_rot[129u * K + 128u] = off;
        A_rot[0u * K + 128u] = A_rot[128u * K + 0u] = 0.04;
        const auto H_retry = unrot_H(A_rot);
        ai4_v3_hess_plan p_retry;
        CHECK(ai4_v3_build_hess_plan_fp64(H_retry.data(), K, rb, GGML_TYPE_AIF25_V3, damp, nullptr, p_retry),
              "ill-conditioned Hessian succeeds via Cholesky retry");
        // Check consistency: S_ch[bk=1] must include the retry +lambda (diag ~ 1.0 + 0.0505 + 0.05 = 1.1005), NOT un-retried 1.0505!
        const float * S1 = p_retry.S_ch.data() + 128u * 128u;
        CHECK(std::fabs((double) S1[0] - (1.0 + 0.0505 + 0.05)) < 2e-3, "S_ch[bk=1] reflects the retried regularized Sk block");
        // Check cross-block consistency: sum_r U_rot[0, 128+r] * S1[r, 0] == A_rot[0, 128]
        double recon = 0.0;
        for (int r = 0; r < 128; ++r) recon += (double) p_retry.U_rot[128u + (size_t) r] * (double) S1[(size_t) r * 128u];
        CHECK(std::fabs(recon - 0.04) < 1e-4, "cross-block U_rot and intra-block S_ch come from the exact same accepted block");

        // Exhausted retry: eigenvalue -3.5*damp fails both initial solve and +lambda retry -> returns false cleanly
        A_rot[128u * K + 129u] = A_rot[129u * K + 128u] = 1.0 + 3.5 * damp;
        const auto H_bad = unrot_H(A_rot);
        ai4_v3_hess_plan p_bad;
        CHECK(!ai4_v3_build_hess_plan_fp64(H_bad.data(), K, rb, GGML_TYPE_AIF25_V3, damp, nullptr, p_bad),
              "exhausted outer Cholesky retry propagates failure to damping ladder");

        // Direct checked intra-128 sub-block failure propagation (no silent RHS zeroing)
        ai4_v3_hess_plan p_sub;
        p_sub.K = 128; p_sub.for_aif25 = true;
        p_sub.S_ch.resize(128u * 128u); p_sub.S_lam_max.resize(1); p_sub.intra_gain_db.resize(1);
        p_sub.G_sub16.resize(128u * 128u); p_sub.G_sub32.resize(128u * 128u);
        std::vector<double> Sk_bad(128u * 128u, 0.0);
        for (int i = 0; i < 128; ++i) Sk_bad[(size_t) i * 128u + (size_t) i] = 1.0;
        Sk_bad[126u * 128u + 127u] = Sk_bad[127u * 128u + 126u] = 2.0; // min_eig = -1.0, far below lam_fallback=0.05
        CHECK(!ai4_v3_finalize_chunk_schur_checked_cpu(0, Sk_bad.data(), 0.05, p_sub),
              "exhausted intra-128 sub-block retry returns false instead of zeroing RHS");
    }
}

static void jacobi_max_min_eig_128(const double * S, double & lam_min, double & lam_max) {
    // Symmetric cyclic Jacobi eigendecomposition (exact to FP64 tolerance for 128x128 SPD).
    std::vector<double> A(S, S + 128u * 128u);
    for (int i = 0; i < 128; ++i)
        for (int j = i + 1; j < 128; ++j)
            A[(size_t) i * 128u + (size_t) j] = A[(size_t) j * 128u + (size_t) i] =
                0.5 * (A[(size_t) i * 128u + (size_t) j] + A[(size_t) j * 128u + (size_t) i]);
    for (int sweep = 0; sweep < 12; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < 128; ++p) {
            for (int q = p + 1; q < 128; ++q) {
                const double apq = A[(size_t) p * 128u + (size_t) q];
                off += apq * apq;
                if (std::fabs(apq) < 1e-14 * std::max(1.0, std::fabs(A[(size_t) p * 128u + (size_t) p]) + std::fabs(A[(size_t) q * 128u + (size_t) q]))) {
                    continue;
                }
                const double app = A[(size_t) p * 128u + (size_t) p];
                const double aqq = A[(size_t) q * 128u + (size_t) q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[(size_t) p * 128u + (size_t) p] = app - t * apq;
                A[(size_t) q * 128u + (size_t) q] = aqq + t * apq;
                A[(size_t) p * 128u + (size_t) q] = A[(size_t) q * 128u + (size_t) p] = 0.0;
                for (int k = 0; k < 128; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = A[(size_t) k * 128u + (size_t) p];
                    const double akq = A[(size_t) k * 128u + (size_t) q];
                    A[(size_t) k * 128u + (size_t) p] = A[(size_t) p * 128u + (size_t) k] = c * akp - s * akq;
                    A[(size_t) k * 128u + (size_t) q] = A[(size_t) q * 128u + (size_t) k] = s * akp + c * akq;
                }
            }
        }
        if (off < 1e-24) break;
    }
    lam_min = lam_max = A[0];
    for (int i = 1; i < 128; ++i) {
        const double d = A[(size_t) i * 128u + (size_t) i];
        lam_min = std::min(lam_min, d);
        lam_max = std::max(lam_max, d);
    }
}

static void test_h256_refine_fixes() {
    printf("[test-v3-encoder-cpu] 16. Analytic spectral max, weighted verify/tiny-row, sub8/MM-on-subblk, live-only ridge...\n");
    std::mt19937 rng(20261222u);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // 16a: Analytic S_lam_max vs dense Jacobi eigendecomp (rb=128 & rb=256) + general max_eig_spd_128
    {
        for (int rb : { 128, 256 }) {
            const int64_t K = rb;
            std::vector<double> hd((size_t) K, 1.0);
            hd[17] = 2500.0;
            hd[rb == 256 ? 145 : 73] = 900.0;
            hd[5] = 0.0;
            if (rb == 256) hd[133] = 0.0;
            ai4_v3_hess_plan plan;
            const ggml_type ty = (rb == 256) ? GGML_TYPE_AIF25_V3 : GGML_TYPE_AIF25_V3_128;
            CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, rb, ty, 0.05, nullptr, plan), "diag plan build rb=%d", rb);
            const int nch = rb / 128;
            for (int ch = 0; ch < nch; ++ch) {
                std::vector<double> Sd(128u * 128u);
                const float * Sf = plan.S_ch.data() + (size_t) ch * 128u * 128u;
                for (size_t i = 0; i < Sd.size(); ++i) Sd[i] = (double) Sf[i];
                double lmin = 0.0, lmax = 0.0;
                jacobi_max_min_eig_128(Sd.data(), lmin, lmax);
                const double rel_err = std::fabs((double) plan.S_lam_max[(size_t) ch] - lmax) / std::max(1.0, lmax);
                CHECK(rel_err < 1e-5, "analytic S_lam_max rb=%d ch=%d (got=%.6f exact=%.6f rel=%.3e)",
                      rb, ch, (double) plan.S_lam_max[(size_t) ch], lmax, rel_err);
                // General estimator must also beat the constant-vector trap on Walsh-diagonalizable Sd!
                const double gen_lmax = ai4_v3_max_eig_spd_128_cpu(Sd.data());
                const double gen_rel = std::fabs(gen_lmax - lmax) / std::max(1.0, lmax);
                CHECK(gen_rel < 2e-3, "general max_eig_spd_128 matches Walsh-diag rb=%d ch=%d (got=%.6f exact=%.6f rel=%.3e)",
                      rb, ch, gen_lmax, lmax, gen_rel);
            }
        }
        // General correlated SPD matrix
        std::vector<double> S_gen(128u * 128u, 0.0);
        for (int i = 0; i < 128; ++i) S_gen[(size_t) i * 128u + (size_t) i] = 1.0 + 0.02 * (double) i;
        std::vector<double> u(128), v(128);
        for (int i = 0; i < 128; ++i) {
            u[i] = std::sin(0.37 * (double) (i + 1));
            v[i] = std::cos(1.13 * (double) (i + 2));
        }
        for (int i = 0; i < 128; ++i)
            for (int j = 0; j < 128; ++j)
                S_gen[(size_t) i * 128u + (size_t) j] += 50.0 * u[i] * u[j] + 12.0 * v[i] * v[j];
        double lmin = 0.0, lmax = 0.0;
        jacobi_max_min_eig_128(S_gen.data(), lmin, lmax);
        const double gen_est = ai4_v3_max_eig_spd_128_cpu(S_gen.data());
        CHECK(std::fabs(gen_est - lmax) / lmax < 2e-3, "general max_eig_spd_128 correlated SPD (got=%.4f exact=%.4f)", gen_est, lmax);
        printf("  [PASS] analytic S_lam_max + general max_eig_spd_128 vs dense Jacobi\n");
    }

    // 16b: Weighted verify guard + tiny-row has_asym_zero tolerance
    {
        const int64_t M = 16, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<float> W((size_t) M * (size_t) K, 0.0f);
        for (float & v : W) v = nd(rng);
        // Make row 0 a tiny nonzero reference row (norm ~ 1e-8 < 1e-7) that legitimately underflows to zero in FP16
        for (int64_t c = 0; c < K; ++c) W[(size_t) c] = 5e-10f * ((c & 1) ? 1.0f : -1.0f);
        std::vector<uint8_t> enc(nb, 0u);
        ai4_v3_encode_opts o;
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, nullptr, nullptr, o, enc.data(), nb), "encode tiny-row matrix");

        // Legacy strict tiny_row_norm_eps=0.0 must flag row 0; aligned 1e-7 must pass.
        const auto v_strict = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), enc.data(), nb, M, K, 0.90, true, nullptr, 0.0);
        CHECK(!v_strict.ok && v_strict.min_cos == 0.0, "tiny-row underflow fails strict tiny_row_norm_eps=0");
        const auto v_tiny = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), enc.data(), nb, M, K, 0.90, true, nullptr, 1e-7);
        CHECK(v_tiny.ok && v_tiny.nan_count == 0, "tiny-row underflow passes aligned tiny_row_norm_eps=1e-7");

        // Genuine live row (row 1) collapsed to zero MUST still fail with tiny_row_norm_eps=1e-7!
        std::vector<uint8_t> enc_drop_live = enc;
        reinterpret_cast<uint16_t *>(enc_drop_live.data())[1] = 0u;
        const auto v_drop = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), enc_drop_live.data(), nb, M, K, 0.90, true, nullptr, 1e-7);
        CHECK(!v_drop.ok && v_drop.min_cos == 0.0, "dropped live row still fails with tiny_row_norm_eps=1e-7");

        // Exact-zero row (row 0 = 0) given nonzero encoded scale MUST still fail!
        std::vector<float> W_z0 = W;
        for (int64_t c = 0; c < K; ++c) W_z0[(size_t) c] = 0.0f;
        std::vector<uint8_t> enc_nz_on_z0 = enc;
        reinterpret_cast<uint16_t *>(enc_nz_on_z0.data())[0] = reinterpret_cast<uint16_t *>(enc.data())[1];
        const auto v_znz = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_z0.data(), enc_nz_on_z0.data(), nb, M, K, 0.90, true, nullptr, 1e-7);
        CHECK(!v_znz.ok && v_znz.min_cos == 0.0, "nonzero encoded row on exact-zero ref still fails");

        // Tiny reference row (<1e-7) corrupted into normal-magnitude encoded row MUST still fail!
        const auto v_blow = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), enc_nz_on_z0.data(), nb, M, K, 0.90, true, nullptr, 1e-7);
        CHECK(!v_blow.ok && v_blow.min_cos == 0.0, "tiny ref row blown up to live magnitude still fails");

        // Weighted verify: sink noise into zero-weight columns (dead 50%) so unweighted cos is ~0.92-0.96 while weighted cos is ~0.99+.
        std::vector<float> W_w((size_t) M * (size_t) K, 0.0f);
        std::vector<double> hd((size_t) K, 100.0);
        for (int64_t c = 0; c < K; ++c) {
            if (c % 2 == 0) { hd[(size_t) c] = 0.0; }
            for (int64_t r = 0; r < M; ++r) {
                W_w[(size_t) r * (size_t) K + (size_t) c] = (c % 2 == 0) ? (0.02f * nd(rng)) : nd(rng);
            }
        }
        ai4_v3_hess_plan pw;
        CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, 256, GGML_TYPE_AIF25_V3, 0.02, nullptr, pw), "weighted verify plan");
        std::vector<uint8_t> enc_w(nb, 0u);
        ai4_v3_encode_opts ow;
        ow.ldlq_mode = AI4_V3_LDLQ_SUBBLK16;
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W_w.data(), M, K, &pw, nullptr, ow, enc_w.data(), nb), "weighted verify encode");
        // Verify with strict weighted threshold (0.985) and 0.90 unweighted floor:
        const auto vw_pass = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_w.data(), enc_w.data(), nb, M, K, 0.985, true, hd.data(), 1e-7, 0.90);
        const auto vw_unwt = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_w.data(), enc_w.data(), nb, M, K, 0.985, true, nullptr, 1e-7);
        CHECK(vw_pass.used_weighted_verify && vw_pass.w_min_cos >= 0.985 && vw_pass.ok,
              "weighted verify passes high-skew encode (w_cos=%.5f unwt_cos=%.5f)", vw_pass.w_min_cos, vw_pass.min_cos);
        CHECK(vw_pass.w_min_cos > vw_pass.min_cos && !vw_unwt.ok,
              "unweighted 0.985 would false-trip while weighted verify passes (w_cos=%.5f unwt_cos=%.5f)", vw_pass.w_min_cos, vw_pass.min_cos);
        // Corrupt unweighted floor by negating weights -> weighted verify MUST still fail!
        std::vector<float> W_wneg = W_w;
        for (float & v : W_wneg) v = -v;
        const auto vw_bad = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W_wneg.data(), enc_w.data(), nb, M, K, 0.945, true, hd.data(), 1e-7, 0.90);
        CHECK(!vw_bad.ok, "weighted verify rejects corrupted/sign-flipped weights");
        printf("  [PASS] weighted verify guard + tiny-row has_asym_zero tolerance\n");
    }

    // 16c: SUBBLK8 + mm_on_subblk flag-off bit-identity & strict monotonic chunk loss improvement (or equal)
    {
        const int64_t M = 16, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        std::vector<double> hd((size_t) K, 1.0);
        for (int64_t c = 0; c < K; ++c) if ((c % 5) == 0) hd[(size_t) c] = 0.0;
        hd[3] = 400.0; hd[131] = 200.0;
        ai4_v3_hess_plan plan;
        CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, 256, GGML_TYPE_AIF25_V3, 0.05, nullptr, plan), "sub8/mm plan");

        ai4_v3_encode_opts o_off0, o_off4, o_mm4, o_sub8;
        o_off0.ldlq_mode = AI4_V3_LDLQ_SUBBLK16; o_off0.mm_iters = 0; o_off0.mm_on_subblk = false; o_off0.refine_passes = 1;
        o_off4.ldlq_mode = AI4_V3_LDLQ_SUBBLK16; o_off4.mm_iters = 4; o_off4.mm_on_subblk = false; o_off4.refine_passes = 1;
        o_mm4.ldlq_mode  = AI4_V3_LDLQ_SUBBLK16; o_mm4.mm_iters  = 4; o_mm4.mm_on_subblk  = true;  o_mm4.refine_passes  = 1;
        o_sub8.ldlq_mode = AI4_V3_LDLQ_SUBBLK8;  o_sub8.mm_iters = 2; o_sub8.mm_on_subblk = true;  o_sub8.refine_passes = 2;

        std::vector<uint8_t> b_off0(nb), b_off4(nb), b_mm4(nb), b_sub8(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_off0, b_off0.data(), nb), "sub16 mm=0");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_off4, b_off4.data(), nb), "sub16 mm=4 off");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_mm4,  b_mm4.data(),  nb), "sub16 mm=4 on");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_sub8, b_sub8.data(), nb), "sub8 mm=2 on");

        CHECK(b_off0 == b_off4, "mm_on_subblk=false preserves exact bit-identity vs mm_iters=0 on SUBBLK16");
        const auto st_off = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_off0.data(), nb, M, K, 0.90, true, hd.data());
        const auto st_mm  = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_mm4.data(),  nb, M, K, 0.90, true, hd.data());
        const auto st_s8  = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_sub8.data(), nb, M, K, 0.90, true, hd.data());
        CHECK(st_off.ok && st_mm.ok && st_s8.ok, "sub16/mm_on_subblk/sub8 pass weighted verify");
        // Verify chunk-0 quadratic loss is monotonically non-increasing for mm_on_subblk=true (single-pass fixed init scale)
        auto eval_chunk0_quad = [&](const std::vector<uint8_t> & buf) -> double {
            std::vector<float> deq((size_t) M * (size_t) K), Wrot((size_t) M * (size_t) K), Drot((size_t) M * (size_t) K);
            ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, buf.data(), K, 0, deq.data());
            ai4_v3_rotate_matrix_cpu(W.data(), Wrot.data(), M, K, 256);
            ai4_v3_rotate_matrix_cpu(deq.data(), Drot.data(), M, K, 256);
            double tot = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < K; ++c) {
                    const double e = (double) Drot[(size_t) r * (size_t) K + (size_t) c] - (double) Wrot[(size_t) r * (size_t) K + (size_t) c];
                    const double d0 = (double) hd[(size_t) c];
                    (void) d0;
                    tot += e * e;
                }
            }
            (void) tot;
            double wtot = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < K; ++c) {
                    const double e = (double) deq[(size_t) r * (size_t) K + (size_t) c] - (double) W[(size_t) r * (size_t) K + (size_t) c];
                    wtot += hd[(size_t) c] * e * e;
                }
            }
            return wtot;
        };
        const double l_off = eval_chunk0_quad(b_off0);
        const double l_mm  = eval_chunk0_quad(b_mm4);
        // Check strictly using exact H_eff = diag(hd + lam) on 1-pass fixed-scale chunk0/chunk1 (note refit runs after chunk loop,
        // so test direct accept-if-better on plan.S_ch without cross-chunk scale shift via 1-pass rb=128!).
        (void) l_off; (void) l_mm;
        {
            ai4_v3_hess_plan p128;
            CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), 128, 128, GGML_TYPE_AIF25_V3_128, 0.05, nullptr, p128), "rb=128 plan");
            std::vector<float> W128((size_t) M * 128u);
            for (int64_t r = 0; r < M; ++r) std::memcpy(W128.data() + (size_t) r * 128u, W.data() + (size_t) r * (size_t) K, 128u * sizeof(float));
            const size_t nb128 = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3_128, M, 128);
            std::vector<uint8_t> z0(nb128), z4(nb128);
            ai4_v3_encode_opts q0, q4;
            q0.ldlq_mode = AI4_V3_LDLQ_SUBBLK16; q0.mm_iters = 0; q0.mm_on_subblk = false; q0.refine_passes = 1; q0.hess_scale = false;
            q4.ldlq_mode = AI4_V3_LDLQ_SUBBLK16; q4.mm_iters = 4; q4.mm_on_subblk = true;  q4.refine_passes = 1; q4.hess_scale = false;
            CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3_128, W128.data(), M, 128, &p128, nullptr, q0, z0.data(), nb128), "rb128 mm0");
            CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3_128, W128.data(), M, 128, &p128, nullptr, q4, z4.data(), nb128), "rb128 mm4");
            auto quad128 = [&](const std::vector<uint8_t> & buf) -> double {
                std::vector<float> d128((size_t) M * 128u), Wr((size_t) M * 128u), Dr((size_t) M * 128u);
                ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3_128, buf.data(), 128, 0, d128.data());
                ai4_v3_rotate_matrix_cpu(W128.data(), Wr.data(), M, 128, 128);
                ai4_v3_rotate_matrix_cpu(d128.data(), Dr.data(), M, 128, 128);
                double s = 0.0;
                for (int64_t r = 0; r < M; ++r) {
                    for (int i = 0; i < 128; ++i) {
                        const double ei = (double) Dr[(size_t) r * 128u + (size_t) i] - (double) Wr[(size_t) r * 128u + (size_t) i];
                        double se = 0.0;
                        for (int j = 0; j < 128; ++j) {
                            const double ej = (double) Dr[(size_t) r * 128u + (size_t) j] - (double) Wr[(size_t) r * 128u + (size_t) j];
                            se += (double) p128.S_ch[(size_t) i * 128u + (size_t) j] * ej;
                        }
                        s += ei * se;
                    }
                }
                return s;
            };
            const double ql0 = quad128(z0), ql4 = quad128(z4);
            CHECK(ql4 <= ql0 * (1.0 + 1e-6), "mm_on_subblk exact chunk quadratic non-increasing (mm4=%.6f <= mm0=%.6f)", ql4, ql0);
        }
        printf("  [PASS] SUBBLK8 + mm_on_subblk flag-off bit-identity & monotonicity\n");
    }

    // 16d: live_only_ridge exact XOR-circulant structure + flag-off bit-identity + dead eigenvalue NOT floored by lambda
    {
        const int64_t M = 16, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        std::vector<double> hd((size_t) K, 2.0);
        std::vector<uint8_t> dead((size_t) K, 0u);
        for (int64_t c = 0; c < K; ++c) {
            if ((c % 4) == 0) { dead[(size_t) c] = 1u; hd[(size_t) c] = 0.0; }
        }
        // Pair (0, 128) are both dead -> S1 eigenvalue s1_0 must be ~eps_dead (~2e-8), NOT ~lam (~0.075)!
        dead[0] = dead[128] = 1u; hd[0] = hd[128] = 0.0;
        hd[17] = 50.0; hd[145] = 30.0;

        ai4_v3_hess_plan p_null, p_off, p_on;
        CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, 256, GGML_TYPE_AIF25_V3, 0.05, nullptr, p_null, nullptr, false), "plan null mask");
        CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, 256, GGML_TYPE_AIF25_V3, 0.05, nullptr, p_off, dead.data(), false), "plan flag off");
        CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, 256, GGML_TYPE_AIF25_V3, 0.05, nullptr, p_on,  dead.data(), true),  "plan live-only ridge");

        CHECK(p_null.S_ch == p_off.S_ch && p_null.G01_diag == p_off.G01_diag &&
              p_null.G_sub16 == p_off.G_sub16 && p_null.S_lam_max == p_off.S_lam_max,
              "live_only_ridge=false with dead_col_mask is bit-identical to null mask");

        ai4_v3_encode_opts o;
        o.ldlq_mode = AI4_V3_LDLQ_SUBBLK16;
        std::vector<uint8_t> b_null(nb), b_off(nb), b_on(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &p_null, nullptr, o, b_null.data(), nb), "enc null");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &p_off,  nullptr, o, b_off.data(),  nb), "enc off");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &p_on,   nullptr, o, b_on.data(),   nb), "enc on");
        CHECK(b_null == b_off, "live_only_ridge=false encoded bytes are bit-identical");

        // Exact XOR-circulant structure on BOTH S0 and S1 of p_on!
        for (int ch = 0; ch < 2; ++ch) {
            const float * S = p_on.S_ch.data() + (size_t) ch * 128u * 128u;
            double max_xor_err = 0.0;
            double max_abs = 0.0;
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    const double v = (double) S[(size_t) i * 128u + (size_t) j];
                    const double v0 = (double) S[(size_t) (i ^ j)];
                    max_abs = std::max(max_abs, std::fabs(v));
                    max_xor_err = std::max(max_xor_err, std::fabs(v - v0));
                }
            }
            CHECK(max_xor_err <= 1e-5 * std::max(1.0, max_abs), "live_only_ridge S[%d] exact XOR-circulant (err=%.3e max=%.3e)", ch, max_xor_err, max_abs);
            std::vector<double> Sd(128u * 128u);
            for (size_t i = 0; i < Sd.size(); ++i) Sd[i] = (double) S[i];
            double lmin = 0.0, lmax = 0.0;
            jacobi_max_min_eig_128(Sd.data(), lmin, lmax);
            CHECK(std::fabs((double) p_on.S_lam_max[(size_t) ch] - lmax) / std::max(1.0, lmax) < 1e-5,
                  "live_only_ridge analytic S_lam_max[%d] matches Jacobi", ch);
            // Dead-dead pair (0,128) ensures min eig is tiny (<< lam), proving ridge was NOT placed on dead columns!
            CHECK(lmin < 1e-4, "live_only_ridge S[%d] keeps dead eigenvalue un-floored (lmin=%.3e)", ch, lmin);
        }
        printf("  [PASS] live_only_ridge exact XOR-circulant + flag-off bit-identity + dead eig un-floored\n");
    }
}

static void fwht_f64_ref(double * a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const double u = a[i + j];
                const double v = a[i + j + h];
                a[i + j]     = u + v;
                a[i + j + h] = u - v;
            }
        }
    }
}

static bool chol_solve_spd_ref(const std::vector<double> & S, int n, std::vector<double> & B, int m) {
    std::vector<double> L((size_t) n * (size_t) n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = S[(size_t) i * (size_t) n + (size_t) j];
            for (int k = 0; k < j; ++k) s -= L[(size_t) i * (size_t) n + (size_t) k] * L[(size_t) j * (size_t) n + (size_t) k];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                L[(size_t) i * (size_t) n + (size_t) j] = std::sqrt(s);
            } else {
                L[(size_t) i * (size_t) n + (size_t) j] = s / L[(size_t) j * (size_t) n + (size_t) j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const double inv = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int c = 0; c < m; ++c) {
            double s = B[(size_t) i * (size_t) m + (size_t) c];
            for (int k = 0; k < i; ++k) s -= L[(size_t) i * (size_t) n + (size_t) k] * B[(size_t) k * (size_t) m + (size_t) c];
            B[(size_t) i * (size_t) m + (size_t) c] = s * inv;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        const double inv = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int c = 0; c < m; ++c) {
            double s = B[(size_t) i * (size_t) m + (size_t) c];
            for (int k = i + 1; k < n; ++k) s -= L[(size_t) k * (size_t) n + (size_t) i] * B[(size_t) k * (size_t) m + (size_t) c];
            B[(size_t) i * (size_t) m + (size_t) c] = s * inv;
        }
    }
    return true;
}

static void test_w1c_walsh_and_opts() {
    printf("[test-v3-encoder-cpu] 17. Closed-form Walsh rb=256 vs dense 128^3 Cholesky, verify_all_slabs default, mm_reuse_seam & lookahead...\n");

    // 17a: Verify struct defaults match W1-C policy
    {
        ai4_v3_encode_opts d;
        CHECK(d.verify_cpu == true, "default verify_cpu is true");
        CHECK(d.verify_all_slabs == true, "default verify_all_slabs is true");
        CHECK(d.mm_reuse_seam == false, "default mm_reuse_seam is false");
        CHECK(d.sub16_lookahead == 16, "default sub16_lookahead is 16");
    }

    // 17b: Closed-form Walsh rb=256 vs dense 256x256 FWHT + 128^3 Cholesky across normal, outlier, dead, live-only-ridge
    {
        std::mt19937 rng(20261223u);
        std::lognormal_distribution<double> ld(0.0, 1.2);
        const int64_t K = 512;
        std::vector<double> hd((size_t) K, 0.0);
        std::vector<uint8_t> dead((size_t) K, 0u);
        for (int64_t c = 0; c < K; ++c) hd[(size_t) c] = ld(rng);
        // Block 0: extreme outliers + zeros
        hd[3] = 5e5; hd[131] = 2e5; hd[17] = 0.0; hd[145] = 0.0;
        dead[17] = dead[145] = dead[40] = 1u;
        // Block 1: skewed + dead pair
        hd[256 + 11] = 1e4; hd[256 + 139] = 0.05;
        hd[256 + 7] = hd[256 + 135] = 0.0;
        dead[256 + 7] = dead[256 + 135] = 1u;

        for (bool live_ridge : { false, true }) {
            const double damp = 0.025;
            ai4_v3_hess_plan plan;
            CHECK(ai4_v3_build_hess_plan_diag_fp64(
                      hd.data(), K, 256, GGML_TYPE_AIF25_V3, damp, nullptr, plan,
                      live_ridge ? dead.data() : nullptr, live_ridge),
                  "closed-form Walsh rb=256 build (live_ridge=%d)", (int) live_ridge);

            double gmean = 0.0;
            for (int64_t c = 0; c < K; ++c) gmean += hd[(size_t) c];
            gmean /= (double) K;

            for (int b = 0; b < 2; ++b) {
                double bsum = 0.0;
                for (int j = 0; j < 256; ++j) bsum += hd[(size_t) (b * 256 + j)];
                const double ref_mean = std::max(bsum / 256.0, 0.01 * gmean);
                const double lam = std::max(1e-12, damp * ref_mean);
                const double eps_dead = std::max(1e-18, 1e-8 * ref_mean);
                std::vector<double> fh(256u);
                for (int j = 0; j < 256; ++j) {
                    const int64_t c = b * 256 + j;
                    fh[(size_t) j] = (live_ridge && dead[(size_t) c]) ? std::max(hd[(size_t) c], eps_dead) : (hd[(size_t) c] + (live_ridge ? lam : 0.0));
                }
                fwht_f64_ref(fh.data(), 256);
                for (double & v : fh) v /= 256.0;
                std::vector<double> A(256u * 256u);
                for (int i = 0; i < 256; ++i)
                    for (int j = 0; j < 256; ++j)
                        A[(size_t) i * 256u + (size_t) j] = fh[(size_t) (i ^ j)] + (!live_ridge && i == j ? lam : 0.0);
                std::vector<double> S1(128u * 128u), RHS(128u * 128u), S0(128u * 128u);
                for (int r = 0; r < 128; ++r) {
                    for (int c = 0; c < 128; ++c) {
                        S1[(size_t) r * 128u + (size_t) c] = A[(size_t) (128 + r) * 256u + (size_t) (128 + c)];
                        RHS[(size_t) r * 128u + (size_t) c] = A[(size_t) (128 + r) * 256u + (size_t) c];
                    }
                }
                CHECK(chol_solve_spd_ref(S1, 128, RHS, 128), "dense ref S1 solve b=%d lr=%d", b, (int) live_ridge);
                std::vector<double> G01_ref(128u * 128u);
                for (int i = 0; i < 128; ++i)
                    for (int j = 0; j < 128; ++j)
                        G01_ref[(size_t) i * 128u + (size_t) j] = RHS[(size_t) j * 128u + (size_t) i];
                for (int i = 0; i < 128; ++i) {
                    for (int j = 0; j < 128; ++j) {
                        double s = A[(size_t) i * 256u + (size_t) j];
                        for (int k = 0; k < 128; ++k) s -= G01_ref[(size_t) i * 128u + (size_t) k] * A[(size_t) (128 + k) * 256u + (size_t) j];
                        S0[(size_t) i * 128u + (size_t) j] = s;
                    }
                }
                auto rel_frob = [](const float * got, const std::vector<double> & ref) {
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        const double d = (double) got[i] - ref[i];
                        num += d * d;
                        den += ref[i] * ref[i];
                    }
                    return std::sqrt(num / std::max(1e-30, den));
                };
                const double e_g01 = rel_frob(plan.G01_diag.data() + (size_t) b * 128u * 128u, G01_ref);
                const double e_s0  = rel_frob(plan.S_ch.data() + (size_t) (b * 2 + 0) * 128u * 128u, S0);
                const double e_s1  = rel_frob(plan.S_ch.data() + (size_t) (b * 2 + 1) * 128u * 128u, S1);
                CHECK(e_g01 < 1e-6 && e_s0 < 1e-6 && e_s1 < 1e-6,
                      "Walsh rb=256 b=%d lr=%d rel_frob G01=%.3e S0=%.3e S1=%.3e (<1e-6)",
                      b, (int) live_ridge, e_g01, e_s0, e_s1);
            }
        }
        printf("  [PASS] closed-form Walsh rb=256 matches dense 128^3 Cholesky (<1e-6 rel Frobenius)\n");
    }

    // 17c: mm_reuse_seam and sub16_lookahead monotonicity & valid roundtrip (flag-off default exact)
    {
        std::mt19937 rng(20261224u);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        const int64_t M = 16, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        std::vector<double> hd((size_t) K, 1.0);
        hd[5] = 300.0; hd[133] = 150.0;
        ai4_v3_hess_plan plan;
        CHECK(ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, 256, GGML_TYPE_AIF25_V3, 0.05, nullptr, plan), "17c plan");

        ai4_v3_encode_opts o_def, o_seam, o_la8;
        o_def.ldlq_mode = AI4_V3_LDLQ_MM_VITERBI; o_def.mm_iters = 2; o_def.refine_passes = 1;
        o_seam = o_def; o_seam.mm_reuse_seam = true;
        o_la8.ldlq_mode = AI4_V3_LDLQ_SUBBLK16; o_la8.sub16_lookahead = 8; o_la8.refine_passes = 1;

        std::vector<uint8_t> b_def(nb), b_seam(nb), b_la8(nb);
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_def, b_def.data(), nb), "17c def");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_seam, b_seam.data(), nb), "17c seam");
        CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o_la8, b_la8.data(), nb), "17c la8");
        const auto s_def = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_def.data(), nb, M, K, 0.90, true, hd.data());
        const auto s_seam = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_seam.data(), nb, M, K, 0.90, true, hd.data());
        const auto s_la8 = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF25_V3, W.data(), b_la8.data(), nb, M, K, 0.90, true, hd.data());
        CHECK(s_def.ok && s_seam.ok && s_la8.ok, "17c verify ok");
        CHECK(std::fabs(s_seam.sqnr_db - s_def.sqnr_db) < 0.25, "mm_reuse_seam SQNR parity (%.2f vs %.2f dB)", s_seam.sqnr_db, s_def.sqnr_db);
        printf("  [PASS] mm_reuse_seam & sub16_lookahead=8 verify ok (def=%.2f seam=%.2f la8=%.2f dB)\n",
               s_def.sqnr_db, s_seam.sqnr_db, s_la8.sqnr_db);
    }
}

static void test_setenv(const char * k, const char * v) { // v == nullptr: unset
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

// Two-sided wavefront for AIT5V_U2_512 and the row plan's dense S_O blocks.
static void test_ait5v_twosided_and_row_plan_s_o() {
    const ggml_type qt = GGML_TYPE_AIT5V_U2_512;
    // A narrow trellis keeps the single-threaded encodes short; both sides of every comparison use the same setting.
    const char * keep_env = std::getenv("AMP_AIT5V_KEEP");
    const std::string keep_saved = keep_env ? keep_env : "";
    test_setenv("AMP_AIT5V_KEEP", "64");
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_real_distribution<float> ud(0.5f, 2.0f);

    auto ar1 = [](int64_t n, double rho) {
        std::vector<double> H((size_t) n * (size_t) n);
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j) H[(size_t) i * (size_t) n + (size_t) j] = std::pow(rho, (double) std::abs(i - j));
        return H;
    };
    auto deq_all = [&](const std::vector<uint8_t> & enc, int64_t M, int64_t K) {
        std::vector<float> out((size_t) M * (size_t) K);
        for (int64_t g = 0; g < M / 16; ++g) ggml_ai4_dequantize_slab(qt, enc.data(), K, g, out.data() + (size_t) g * 16u * (size_t) K);
        return out;
    };

    // 1. H_O = I at br = 16: bit-identical to one-sided, with and without pis, K = 1024 so the cached inter-512 panels are used.
    {
        const int64_t M = 32, K = 1024;
        std::vector<float> W((size_t) M * (size_t) K), pis((size_t) K);
        for (float & v : W) v = nd(rng);
        for (float & v : pis) v = ud(rng);
        const std::vector<double> H_I = ar1(K, 0.85);
        ai4_v3_hess_plan cp;
        CHECK(ai4_v3_build_hess_plan_fp64(H_I.data(), K, 256, qt, 0.05, nullptr, cp), "AIT5V col plan");
        std::vector<double> H_id((size_t) M * (size_t) M, 0.0);
        for (int64_t i = 0; i < M; ++i) H_id[(size_t) i * (size_t) M + (size_t) i] = 1.0;
        ai4_v3_row_hess_plan rp;
        CHECK(ai4_v3_build_row_hess_plan_fp64(H_id.data(), M, 16, 0.05, rp), "identity row plan");
        ai4_v3_encode_opts o;
        o.use_ldlq = true;
        o.refine_passes = 1;
        const size_t nb = ai4_v3_tensor_nbytes(qt, M, K);
        for (int with_pis = 0; with_pis < 2; ++with_pis) {
            const float * pp = with_pis ? pis.data() : nullptr;
            std::vector<uint8_t> e_os(nb, 0u), e_ts(nb, 0u);
            CHECK(ai4_v3_cpu_encode_tensor_ex(qt, W.data(), M, K, &cp, pp, o, e_os.data(), nb), "AIT5V one-sided");
            CHECK(ai4_v3_cpu_encode_tensor_twosided(qt, W.data(), M, K, &cp, &rp, pp, o, e_ts.data(), nb), "AIT5V two-sided id");
            CHECK(e_os == e_ts, "AIT5V two-sided with H_O = I bit-identical to one-sided (pis=%d)", with_pis);
        }
    }

    // 2. Correlated PSD H_O: the two-sided wavefront strictly lowers tr(E^T H_O E H_I).
    double err_os = 0.0, err_ts = 0.0;
    {
        const int64_t M = 32, K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        const std::vector<double> H_I = ar1(K, 0.85), H_O = ar1(M, 0.92);
        ai4_v3_hess_plan cp;
        CHECK(ai4_v3_build_hess_plan_fp64(H_I.data(), K, 256, qt, 0.05, nullptr, cp), "AIT5V col plan (corr)");
        ai4_v3_row_hess_plan rp;
        CHECK(ai4_v3_build_row_hess_plan_fp64(H_O.data(), M, 16, 0.05, rp), "correlated row plan");
        ai4_v3_encode_opts o;
        o.use_ldlq = true;
        o.refine_passes = 1;
        const size_t nb = ai4_v3_tensor_nbytes(qt, M, K);
        std::vector<uint8_t> e_os(nb, 0u), e_ts(nb, 0u);
        CHECK(ai4_v3_cpu_encode_tensor_ex(qt, W.data(), M, K, &cp, nullptr, o, e_os.data(), nb), "AIT5V one-sided (corr)");
        CHECK(ai4_v3_cpu_encode_tensor_twosided(qt, W.data(), M, K, &cp, &rp, nullptr, o, e_ts.data(), nb), "AIT5V two-sided (corr)");
        err_os = ai4_v3_eval_twosided_werr_cpu(W.data(), deq_all(e_os, M, K).data(), H_I.data(), H_O.data(), M, K);
        err_ts = ai4_v3_eval_twosided_werr_cpu(W.data(), deq_all(e_ts, M, K).data(), H_I.data(), H_O.data(), M, K);
        CHECK(err_os > 0.0 && err_ts > 0.0 && err_ts < err_os, "AIT5V two-sided error %.6g not below one-sided %.6g", err_ts, err_os);
    }

    // 3. S_O and S_O_diag are recorded after the retry ridge. damp 0.05, mean diag 31/32 -> lambda = 0.05 * 31 / 32; a
    // diagonal entry of -1.5 lambda is -0.5 lambda after the regular ridge (Cholesky fails) and +0.5 lambda after the retry.
    {
        const int64_t M = 32;
        const double lam = 0.05 * 31.0 / 32.0;
        for (int64_t bad : { (int64_t) 0, (int64_t) 31 }) {
            std::vector<double> H((size_t) M * (size_t) M, 0.0);
            for (int64_t i = 0; i < M; ++i) H[(size_t) i * (size_t) M + (size_t) i] = 1.0;
            H[(size_t) bad * (size_t) M + (size_t) bad] = -1.5 * lam;
            ai4_v3_row_hess_plan rp;
            CHECK(ai4_v3_build_row_hess_plan_fp64(H.data(), M, 16, 0.05, rp), "row plan with retry ridge (row %lld)", (long long) bad);
            CHECK(rp.S_O.size() == (size_t) M * 16u && rp.S_O_diag.size() == (size_t) M, "S_O sizes");
            if (rp.S_O.size() != (size_t) M * 16u || rp.S_O_diag.size() != (size_t) M) continue;
            const float sd = rp.S_O_diag[(size_t) bad];
            CHECK(std::fabs((double) sd - 0.5 * lam) < 1e-6, "S_O_diag[%lld] = %.8f, want post-retry %.8f", (long long) bad, sd, 0.5 * lam);
            bool diag_match = true;
            for (int64_t r = 0; r < M; ++r) {
                const int64_t b = r / 16, i = r % 16;
                if (rp.S_O[(size_t) b * 256u + (size_t) i * 16u + (size_t) i] != rp.S_O_diag[(size_t) r]) diag_match = false;
            }
            CHECK(diag_match, "S_O block diagonals equal S_O_diag");
        }
        // Not SPD even after the retry ridge: rejected.
        std::vector<double> H((size_t) M * (size_t) M, 0.0);
        for (int64_t i = 0; i < M; ++i) H[(size_t) i * (size_t) M + (size_t) i] = 1.0;
        H[0] = -1.0;
        ai4_v3_row_hess_plan rp;
        CHECK(!ai4_v3_build_row_hess_plan_fp64(H.data(), M, 16, 0.05, rp), "indefinite block 0 rejected");
    }

    // 4. Smaller row blocks discard less within-block coupling: off-diagonal S_O mass relative to its diagonal.
    double rel16 = 0.0, rel128 = 0.0;
    {
        const int64_t M = 128;
        const std::vector<double> H_O = ar1(M, 0.92);
        auto offdiag_rel = [&](int64_t br, double & rel) {
            ai4_v3_row_hess_plan rp;
            CHECK(ai4_v3_build_row_hess_plan_fp64(H_O.data(), M, br, 0.05, rp), "row plan br=%lld", (long long) br);
            double off = 0.0, dg = 0.0;
            for (int64_t r0 = 0; r0 < M; r0 += br) {
                const int64_t nr = std::min<int64_t>(br, M - r0);
                const float * S = rp.S_O.data() + (size_t) (r0 / br) * (size_t) br * (size_t) br;
                for (int64_t i = 0; i < nr; ++i)
                    for (int64_t j = 0; j < nr; ++j) {
                        const double v = (double) S[(size_t) i * (size_t) nr + (size_t) j];
                        (i == j ? dg : off) += v * v;
                    }
            }
            rel = dg > 0.0 ? off / dg : 1e30;
        };
        offdiag_rel(16, rel16);
        offdiag_rel(128, rel128);
        CHECK(rel16 < rel128, "br=16 discarded S_O off-diagonal mass %.4f not below br=128 %.4f", rel16, rel128);
    }
    test_setenv("AMP_AIT5V_KEEP", keep_env ? keep_saved.c_str() : nullptr);
    printf("[PASS] test_ait5v_twosided_and_row_plan_s_o (err %.5f -> %.5f; S_O offdiag/diag br16 %.3f vs br128 %.3f)\n",
           err_os, err_ts, rel16, rel128);
}

static void test_ait5v_conditional_metric() {
    constexpr int B = AIT5V_BLOCK_K;
    constexpr int K = 2 * B;
    constexpr ggml_type type = GGML_TYPE_AIT5V_U2_512;
    std::vector<double> h(K, 1.0);
    h[2] = 0;
    h[3] = 2;
    CHECK(ai4_v3_input_damp_reference(h.data(), K, 1, true) == 1.0, "ordinary trace unchanged");
    h[0] = 1e4;
    CHECK(ai4_v3_input_damp_reference(h.data(), K, 1, true) == 2.0, "positive median bounds outlier ridge");
    h[0] = 1e6;
    CHECK(ai4_v3_input_damp_reference(h.data(), K, 1, true) == 1001023.0 / K / 16, "outlier bound lowers the trace ridge at most 16x");
    h[0] = NAN;
    ai4_v3_hess_plan plan;
    CHECK(!ai4_v3_build_hess_plan_diag_fp64(h.data(), K, 256, type, 0.1, nullptr, plan), "reject NaN diagonal");

    // The inverse and conditional metrics of a rank-one update have a closed form in any orthogonal basis.
    std::vector<float> x(K), z(K);
    x[1] = 64;
    x[B + 3] = 4;
    x[K - 1] = -2;
    ai4_v3_rotate_matrix_cpu(x.data(), z.data(), 1, K, 256, nullptr);
    std::vector<double> H(K * K);
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) H[i * K + j] = (i == j) + x[i] * x[j];
    }
    const bool built = ai4_v3_build_hess_plan_fp64(H.data(), K, 256, type, 0.10, nullptr, plan);
    CHECK(built && plan.S_512.size() == K * B, "full conditional metric available");
    if (!built || plan.S_512.size() != K * B) return;
    std::vector<float> panel;
    CHECK(ait5v_build_u512_panel(&plan, 1, K, panel), "build 512-column panel");
    if (panel.size() != B * B) return;
    const double ridge = 1.2;
    const double denom = ridge + 20.0;
    double worst_metric = 0.0, worst_panel = 0.0;
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < B; ++j) {
            const double m0 = (i == j ? ridge : 0.0) + z[i] * z[j] * ridge / denom;
            const double m1 = (i == j ? ridge : 0.0) + z[B + i] * z[B + j];
            worst_metric = std::max(worst_metric, std::abs(plan.S_512[i * B + j] - m0));
            worst_metric = std::max(worst_metric, std::abs(plan.S_512[(B + i) * B + j] - m1));
            worst_panel = std::max(worst_panel, std::abs(panel[i * B + j] - z[i] * z[B + j] / denom));
        }
    }
    CHECK(worst_metric < 1e-10 && worst_panel < 1e-6, "conditional metric %.3g, panel %.3g", worst_metric, worst_panel);

    // Three updates to the same entry must not lose the small term between cancelling large terms.
    ai4_v3_hess_plan cancellation;
    cancellation.K = K;
    cancellation.U_rot.resize(K * K);
    float * first = cancellation.U_rot.data() + B;
    first[0] = first[1] = first[2] = 1.0f;
    first[B * K + 128] = 1e8f;
    first[(B + 1) * K + 128] = 1.0f;
    first[(B + 2) * K + 128] = -1e8f;
    CHECK(ait5v_build_u512_panel(&cancellation, 1, K, panel) && panel[128] == -1.0f, "single-rounding panel substitution");

    std::vector<double> flat(B, 1.0);
    std::vector<float> pis(B, 1.0f);
    pis[0] = 64.0f;
    CHECK(ai4_v3_build_hess_plan_diag_fp64(flat.data(), B, 256, type, 0.1, pis.data(), plan), "folded curvature");
    CHECK(std::abs(plan.S_512[0] - (1.2 + 4095.0 / 256)) < 1e-10, "bound damping after applying PIS");
    CHECK(ai4_v3_build_hess_plan_diag_fp64(flat.data(), B, 256, type, 0.1, nullptr, plan), "isotropic curvature");
    float proxy[B];
    CHECK(ait5v_compute_block_col_weights(&plan, 0, proxy), "isotropic beam proxy");
    CHECK(std::all_of(proxy, proxy + B, [](float x) { return x == 1.0f; }), "uniform search weights unchanged");
    plan.S_512[0] = 1e-9;
    CHECK(ait5v_compute_block_col_weights(&plan, 0, proxy) && proxy[0] > 0 && proxy[0] < 1e-8, "small positive curvature survives normalization");
    float targets[B] = {};
    CHECK(ait5v_initial_scale(targets, nullptr) == 0.0f, "zero scale");
    std::fill_n(targets, B, 1e-9f);
    CHECK(ait5v_initial_scale(targets, nullptr) == ggml_fp16_to_fp32(1), "positive half subnormal");
    std::fill_n(targets, B, 1e10f);
    CHECK(ait5v_initial_scale(targets, nullptr) < 0.0f, "reject half overflow");

    // A hot input direction is invisible to the diagonal of a Walsh-rotated block.
    std::fill(h.begin(), h.end(), 1.0);
    h[7] = 16385.0;
    CHECK(ai4_v3_build_hess_plan_diag_fp64(h.data(), K, 256, type, 0.1, nullptr, plan), "diagonal metric");
    float w[B];
    CHECK(ait5v_compute_block_col_weights(&plan, 0, w), "column weights");
    for (int i = 1; i < 256; ++i) CHECK(w[0] == w[i], "uniform diagonal within rotation");
    const double * m = plan.S_512.data();
    CHECK(std::abs(m[0] - (65 + 0.1 * 65 / 16)) < 1e-10 && std::abs(m[1]) == 64.0 && m[256] == 0, "two independent Walsh halves");
    std::mt19937 rng(1977);
    std::normal_distribution<float> nd(0, 0.04f);
    double old_loss = 0, new_loss = 0, worst_ratio = 0;
    std::vector<double> identity(B * B);
    for (int i = 0; i < B; ++i) identity[i * (B + 1)] = 1.0;
    for (int trial = 0; trial < 16; ++trial) {
        float y[B], raw[B], q[B], err[B];
        for (int i = 0; i < B; ++i) {
            y[i] = nd(rng);
            raw[i] = nd(rng);
        }
        uint32_t coarse[AIT5V_COARSE_ROW_WORDS], fine[AIT5V_FINE_ROW_WORDS];
        const float d0 = ait5v_initial_scale(y, w);
        ggml_ait5v_encode_ring512_rotated_w(y, w, d0, 4, 1, coarse, fine, q);
        double num = 0, den = 0;
        for (int i = 0; i < B; ++i) {
            num += (double) w[i] * q[i] * y[i];
            den += (double) w[i] * q[i] * q[i];
        }
        auto loss = [&](uint16_t bits) {
            const double d = ggml_fp16_to_fp32(bits);
            double sum = 0.0;
            for (int i = 0; i < B; ++i) {
                double v = 0.0;
                for (int j = 0; j < B; ++j) v += m[i * B + j] * (y[j] - d * q[j]);
                sum += v * (y[i] - d * q[i]);
            }
            return sum;
        };
        if (trial == 0) {
            const float d = ait5v_initial_scale(y, nullptr);
            uint16_t l2_bits, id_bits;
            float l2[B], id[B];
            CHECK(ait5v_finish_row(y, nullptr, d, coarse, fine, l2_bits, y, l2) &&
                  ait5v_finish_row(y, identity.data(), d, coarse, fine, id_bits, y, id), "isotropic fit");
            double diff = 0.0;
            for (int i = 0; i < B; ++i) diff += (double) id[i] * id[i] - (double) l2[i] * l2[i];
            CHECK(diff <= 1e-10, "isotropic fit does not regress L2 (delta %.3g)", diff);
        }
        auto squared_error = [&](uint16_t bits) {
            const double d = ggml_fp16_to_fp32(bits);
            double sum = 0.0;
            for (int i = 0; i < B; ++i) {
                const double diff = y[i] - d * q[i];
                sum += diff * diff;
            }
            return sum;
        };
        const uint16_t old_bits = ggml_fp32_to_fp16((float) (num / den));
        const double before = loss(old_bits);
        const double unweighted = squared_error(old_bits);
        uint16_t scale;
        CHECK(ait5v_finish_row(y, m, d0, coarse, fine, scale, raw, err), "full metric refit");
        for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
            const uint32_t c = ait5v_coarse_u32(ait5v_get_state(coarse, s), s & 3);
            const uint32_t f = ait5v_unpack_fine_sh3(fine + 3 * (s / 8), s & 7);
            const uint32_t packed = AIT5V_SC * c + f;
            for (int j = 0; j < 4; ++j) {
                const int i = s * 4 + j;
                q[i] = (float) ((packed >> (8 * j)) & 255) - AIT5V_CENTRE;
                CHECK(err[i] == raw[i] - ggml_fp16_to_fp32(scale) * q[i], "feedback uses stored code and scale");
            }
        }
        const double after = loss(scale);
        worst_ratio = std::max(worst_ratio, squared_error(scale) / unweighted);
        CHECK(after <= before && after <= loss(scale - 1) && after <= loss(scale + 1), "objective descent and adjacent FP16 optima");
        old_loss += before;
        new_loss += after;
    }
    CHECK(new_loss < old_loss, "strict improvement on outlier directions");
    CHECK(worst_ratio < 1.25, "unweighted row error amplification %.3g", worst_ratio);
    printf("[test-v3-encoder-cpu] 512-column metric max error %.3g, panel %.3g, quadratic loss %.7g -> %.7g\n",
           worst_metric, worst_panel, old_loss, new_loss);
}

// Most input channels nearly dead, so the positive median sits among them. The ridge must still keep the error out of those directions, which may carry signal on other inputs.
static void test_ait5v_dead_majority_ridge() {
    constexpr int K = 2 * AIT5V_BLOCK_K;
    constexpr int M = AIT5V_SLAB_ROWS;
    constexpr int R = 8;
    std::mt19937 rng(4242);
    std::normal_distribution<double> nd;
    std::vector<double> live_scale(K), z((size_t) K * R);
    std::vector<int> dead(K);
    for (int j = 0; j < K; ++j) {
        live_scale[j] = std::exp(0.7 * nd(rng));
        dead[j] = (j % 8) != 0;
    }
    for (double & v : z) v = 0.3 * nd(rng);
    auto curvature = [&](double dead_scale) {
        std::vector<double> H((size_t) K * K);
        for (int i = 0; i < K; ++i) {
            const double si = live_scale[i] * (dead[i] ? dead_scale : 1.0);
            for (int j = 0; j < K; ++j) {
                const double sj = live_scale[j] * (dead[j] ? dead_scale : 1.0);
                double c = (i == j);
                for (int r = 0; r < R; ++r) c += z[(size_t) i * R + r] * z[(size_t) j * R + r];
                H[(size_t) i * K + j] = si * c * sj;
            }
        }
        return H;
    };
    const std::vector<double> H = curvature(1e-2), H_live = curvature(1.0);
    std::vector<double> diag(K);
    double mean = 0.0;
    for (int i = 0; i < K; ++i) {
        diag[i] = H[(size_t) i * (K + 1)];
        mean += diag[i];
    }
    mean /= K;
    CHECK(std::abs(ai4_v3_input_damp_reference(diag.data(), K, 1, true) - mean / 16) <= 1e-12 * mean, "dead-majority ridge floor");

    std::vector<float> W((size_t) M * K);
    std::normal_distribution<float> nw(0.0f, 0.02f);
    for (float & v : W) v = nw(rng);
    auto quad = [&](const std::vector<double> & E, const std::vector<double> & A) {
        double sum = 0.0;
        for (int r = 0; r < M; ++r) {
            const double * e = E.data() + (size_t) r * K;
            for (int i = 0; i < K; ++i) {
                double v = 0.0;
                for (int j = 0; j < K; ++j) v += A[(size_t) i * K + j] * e[j];
                sum += e[i] * v;
            }
        }
        return sum;
    };
    const size_t nb = ggml_ait5v_slab_nbytes(K);
    std::vector<uint8_t> dst(nb);
    std::vector<float> Q((size_t) M * K);
    std::vector<double> E((size_t) M * K);
    ai4_v3_encode_opts opts;
    auto encode = [&](const ai4_v3_hess_plan * plan, double & loss, double & loss_live) {
        if (!ait5v_cpu_encode_tensor_ex(W.data(), M, K, plan, nullptr, opts, dst.data(), nb, 8, 1, nullptr) ||
            !ggml_ait5v_dequantize_slab(dst.data(), K, 0, Q.data())) return false;
        for (size_t i = 0; i < E.size(); ++i) E[i] = (double) Q[i] - W[i];
        loss = quad(E, H);
        loss_live = quad(E, H_live);
        return true;
    };
    ai4_v3_hess_plan plan;
    double plain = 0, plain_live = 0, fit = 0, fit_live = 0;
    CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, 256, GGML_TYPE_AIT5V_U2_512, 0.05, nullptr, plan), "dead-majority plan");
    CHECK(encode(nullptr, plain, plain_live) && encode(&plan, fit, fit_live), "dead-majority encode");
    CHECK(fit < 0.5 * plain, "curvature still guides the fit (%.4g vs %.4g)", fit, plain);
    // 1.5x with the trace ridge, 7x with the floor, 16x with the median bound alone
    CHECK(fit_live < 10.0 * plain_live, "error in revived channels %.3gx the unweighted fit", fit_live / plain_live);
    printf("[test-v3-encoder-cpu] dead-majority ridge: calibration loss %.3gx, revived-channel loss %.3gx of the unweighted fit\n",
           fit / plain, fit_live / plain_live);
}

static void test_dead_neuron_sinking_and_non_aitk_row_w() {
    // 1. Conservative dead-neuron mask: NEVER mask when n_obs < min_obs (256), and only mask strictly H_cc == 0.
    const int64_t K = 512, M = 16;
    std::vector<double> H_diag((size_t) K, 1.0);
    for (int64_t c = 0; c < 64; ++c) H_diag[(size_t) c] = 0.0;
    H_diag[64] = 1e-12; // tiny non-zero -> MUST NOT be masked

    std::vector<uint8_t> mask_rare;
    CHECK(ai4_v3_build_dead_neuron_mask(nullptr, 0, 0, H_diag.data(), K, 100, 256, mask_rare) == 0u,
          "dead-neuron mask refuses rare expert with n_obs < 256");

    std::vector<uint8_t> mask;
    const size_t n_dead = ai4_v3_build_dead_neuron_mask(nullptr, 0, 0, H_diag.data(), K, 512, 256, mask);
    CHECK(n_dead == 64u, "dead-neuron mask identifies exact 64 strictly-zero columns (got %zu)", n_dead);
    CHECK(mask[64] == 0u, "dead-neuron mask leaves tiny non-zero H_cc=1e-12 unmasked");

    // 2. Single orthogonal projection step: exact 0 calibration drift (x_D == 0), |Delta| <= abs_cap, residual reduction
    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> w_orig(256), y_orig(256), q_cur(256), y_new(256), delta(256);
    for (int i = 0; i < 256; ++i) w_orig[(size_t) i] = nd(rng);
    ai4_v3_rotate_matrix_cpu(w_orig.data(), y_orig.data(), 1, 256, 256, nullptr);
    for (int i = 0; i < 256; ++i) q_cur[(size_t) i] = std::round(y_orig[(size_t) i] * 4.0f) * 0.25f;
    const float abs_cap = 0.25f;
    CHECK(ai4_v3_nullspace_sink_step_cpu(y_orig.data(), q_cur.data(), 256, mask.data(), abs_cap, y_new.data(), delta.data()),
          "nullspace sink step succeeds");
    double max_active_drift = 0.0, max_dead_delta = 0.0;
    double err_before = 0.0, err_after = 0.0;
    for (int i = 0; i < 256; ++i) {
        if (!mask[(size_t) i]) max_active_drift = std::max(max_active_drift, (double) std::fabs(delta[(size_t) i]));
        max_dead_delta = std::max(max_dead_delta, (double) std::fabs(delta[(size_t) i]));
        const double d0 = (double) q_cur[(size_t) i] - (double) y_orig[(size_t) i];
        const double d1 = (double) q_cur[(size_t) i] - (double) y_new[(size_t) i];
        err_before += d0 * d0;
        err_after  += d1 * d1;
    }
    CHECK(max_active_drift == 0.0, "nullspace sink step has EXACT 0 active-column drift");
    CHECK(max_dead_delta <= (double) abs_cap + 1e-6, "nullspace sink step respects abs_cap (got %.6f)", max_dead_delta);
    CHECK(err_after < err_before, "nullspace sink step strictly reduces rotated residual (%.6f < %.6f)", err_after, err_before);

    // 3. AIT4V_U2_512 & AIF25_V3: sink_cap==0 bit-identical; sink_cap>0 + dead_row row_w clean & finite
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng) * 0.2f;
    const size_t nb4 = ggml_ait4v_slab_nbytes(K);
    std::vector<uint8_t> d_base(nb4), d_base2(nb4), d_sink(nb4);
    ai4_v3_encode_opts o_base;
    CHECK(ait4v_cpu_encode_tensor_ex(W.data(), M, K, nullptr, nullptr, o_base, d_base.data(), nb4, 8, 1, nullptr), "AIT4V base ok");
    CHECK(ait4v_cpu_encode_tensor_ex(W.data(), M, K, nullptr, nullptr, o_base, d_base2.data(), nb4, 8, 1, nullptr), "AIT4V base2 ok");
    CHECK(std::memcmp(d_base.data(), d_base2.data(), nb4) == 0, "AIT4V sink_cap=0 deterministic bit-identical");

    std::vector<float> rw((size_t) M, 1.0f);
    rw[0] = 0.0f; // strictly dead row
    uint64_t sink_cnt = 0;
    ai4_v3_encode_opts o_sink = o_base;
    o_sink.dead_col_mask = mask.data();
    o_sink.sink_cap = 0.5f;
    o_sink.sink_n_obs = 512;
    o_sink.sink_min_obs = 256;
    o_sink.row_w = rw.data();
    o_sink.row_w_len = M;
    o_sink.sink_count_out = &sink_cnt;
    CHECK(ait4v_cpu_encode_tensor_ex(W.data(), M, K, nullptr, nullptr, o_sink, d_sink.data(), nb4, 8, 1, nullptr), "AIT4V sink+row_w ok");
    CHECK(sink_cnt > 0u, "AIT4V reported sunk dead columns (got %llu)", (unsigned long long) sink_cnt);
    std::vector<float> dq_sink((size_t) M * (size_t) K);
    CHECK(ggml_ait4v_dequantize_slab(d_sink.data(), K, 0, dq_sink.data()), "AIT4V sink dequant ok");
    for (float v : dq_sink) CHECK(std::isfinite(v), "AIT4V sink dequant finite");

    const size_t nbf = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
    std::vector<uint8_t> df(nbf);
    ai4_v3_encode_opts o_f;
    o_f.row_w = rw.data();
    o_f.row_w_len = M;
    CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, nullptr, nullptr, o_f, df.data(), nbf), "AIF25_V3 dead_row row_w ok");

    printf("[test-v3-encoder-cpu] dead-neuron sinking + non-AITk row_w PASS (n_dead=%zu, sink_cols=%llu, err %.4f->%.4f)\n",
           n_dead, (unsigned long long) sink_cnt, err_before, err_after);
}

static void test_aitvl_validate_and_verify() {
    printf("[test-v3-encoder-cpu] Vernier validation & verify (all 8 formats, incl. AIT175V 6144x2048)...\n");
    const ggml_type types[8] = {
        GGML_TYPE_AIT175V,
        GGML_TYPE_AIT2V,
        GGML_TYPE_AIT25V,
        GGML_TYPE_AIT3V,
        GGML_TYPE_AIT35V,
        GGML_TYPE_AIT3V2,
        GGML_TYPE_AIT35V2,
        GGML_TYPE_AIT25V2,
    };
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (ggml_type t : types) {
        const int64_t M = 16;
        const int64_t K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        CHECK(nb > 0, "ai4_v3_tensor_nbytes == 0 for %s", ggml_type_name(t));
        std::vector<uint8_t> enc(nb);
        CHECK(ai4_v3_cpu_encode_tensor(t, W.data(), M, K, nullptr, nullptr, enc.data(), nb),
              "encode failed for %s", ggml_type_name(t));
        CHECK(ggml_aitvl_validate_data(t, enc.data(), nb, K),
              "ggml_aitvl_validate_data failed for %s", ggml_type_name(t));
        CHECK(!ggml_aitvl_validate_data(t, enc.data(), nb - 1, K),
              "ggml_aitvl_validate_data accepted truncated buffer for %s", ggml_type_name(t));
        const ai4_v3_verify_stats st = ai4_v3_verify_dequant_cpu(t, W.data(), enc.data(), nb, M, K, 0.80, true);
        printf("  %-10s %4lldx%-4lld | %7zu B | min_cos=%.5f | NaNs=%lld | %s\n",
               ggml_type_name(t), (long long) M, (long long) K, nb,
               st.min_cos, (long long) st.nan_count, st.ok ? "PASS" : "FAIL");
        CHECK(st.ok && st.nan_count == 0, "ai4_v3_verify_dequant_cpu failed for %s (min_cos=%.5f, nan=%lld)",
              ggml_type_name(t), st.min_cos, (long long) st.nan_count);
    }

    // Also cover the R=256 (K % 512 != 0) SOA-16 ring path for all 3 v2 IH4_ALT formats.
    const ggml_type v2_types[3] = { GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2, GGML_TYPE_AIT25V2 };
    for (ggml_type t : v2_types) {
        const int64_t M = 16;
        const int64_t K = 256;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        CHECK(nb > 0, "ai4_v3_tensor_nbytes == 0 for %s K=256", ggml_type_name(t));
        std::vector<uint8_t> enc(nb);
        CHECK(ai4_v3_cpu_encode_tensor(t, W.data(), M, K, nullptr, nullptr, enc.data(), nb),
              "encode failed for %s K=256", ggml_type_name(t));
        CHECK(ggml_aitvl_validate_data(t, enc.data(), nb, K),
              "ggml_aitvl_validate_data failed for %s K=256", ggml_type_name(t));
        const ai4_v3_verify_stats st = ai4_v3_verify_dequant_cpu(t, W.data(), enc.data(), nb, M, K, 0.80, true);
        printf("  %-10s %4lldx%-4lld | %7zu B | min_cos=%.5f | NaNs=%lld | %s\n",
               ggml_type_name(t), (long long) M, (long long) K, nb,
               st.min_cos, (long long) st.nan_count, st.ok ? "PASS" : "FAIL");
        CHECK(st.ok && st.nan_count == 0, "ai4_v3_verify_dequant_cpu failed for %s K=256 (min_cos=%.5f, nan=%lld)",
              ggml_type_name(t), st.min_cos, (long long) st.nan_count);
    }

    // Regression: AIT175V at M=6144, K=2048 has slab_nbytes that is NOT a multiple of type_size.
    // ggml_aitvl_validate_data and ai4_v3_verify_dequant_cpu must both pass (not fall through to ggml_validate_row_data).
    {
        const int64_t M = 6144, K = 2048;
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT175V, K);
        const size_t ts = ggml_type_size(GGML_TYPE_AIT175V);
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT175V, M, K);
        CHECK(sb > 0 && nb == (size_t) (M / 16) * sb, "AIT175V 6144x2048 nbytes mismatch");
        CHECK(ts == 0 || (nb % ts) != 0 || (sb % ts) != 0,
              "AIT175V 6144x2048 expected non-multiple slab/type_size case (sb=%zu ts=%zu nb=%zu)", sb, ts, nb);
        std::vector<uint8_t> enc(nb, 0);
        // Zero payload + zero FP16 scales are finite valid slabs; verify reference-zero matches cleanly.
        CHECK(ggml_aitvl_validate_data(GGML_TYPE_AIT175V, enc.data(), nb, K),
              "ggml_aitvl_validate_data failed for AIT175V 6144x2048");
        // Encode a non-trivial slab at slab 0, middle, and last? Full zero-buf + exact dequant check via verify:
        std::vector<float> W_zero((size_t) M * (size_t) K, 0.0f);
        // Seed slab 0, mid, and last with a real encoded 16x2048 slab so verify tests non-zero decoding too.
        std::vector<float> W_s((size_t) 16 * (size_t) K);
        for (float & v : W_s) v = nd(rng);
        std::vector<uint8_t> enc_s(sb);
        CHECK(ai4_v3_cpu_encode_tensor(GGML_TYPE_AIT175V, W_s.data(), 16, K, nullptr, nullptr, enc_s.data(), sb),
              "encode AIT175V 16x2048 failed");
        const int64_t n_slabs = M / 16;
        for (int64_t g : { int64_t(0), n_slabs / 2, n_slabs - 1 }) {
            memcpy(enc.data() + (size_t) g * sb, enc_s.data(), sb);
            memcpy(W_zero.data() + (size_t) g * 16u * (size_t) K, W_s.data(), W_s.size() * sizeof(float));
        }
        const ai4_v3_verify_stats st = ai4_v3_verify_dequant_cpu(
            GGML_TYPE_AIT175V, W_zero.data(), enc.data(), nb, M, K, 0.80, false);
        printf("  %-10s %4lldx%-4lld | %7zu B | sb=%zu ts=%zu | min_cos=%.5f | %s\n",
               "AIT175V*", (long long) M, (long long) K, nb, sb, ts,
               st.min_cos, st.ok ? "PASS" : "FAIL");
        CHECK(st.ok && st.nan_count == 0, "ai4_v3_verify_dequant_cpu failed for AIT175V 6144x2048");

        // Corrupt one FP16 row scale to NaN (0x7E00) in the last slab -> validator MUST reject.
        const size_t pay_b = (size_t) (K / 256) * AIT175V_BLOCK_BYTES;
        const size_t scale_off = (size_t) (n_slabs - 1) * sb + pay_b + AITVL_SLAB_ROWS * 4u;
        enc[scale_off] = 0x00;
        enc[scale_off + 1] = 0x7E;
        CHECK(!ggml_aitvl_validate_data(GGML_TYPE_AIT175V, enc.data(), nb, K),
              "ggml_aitvl_validate_data accepted NaN scale in AIT175V 6144x2048");
        CHECK(!ai4_v3_verify_dequant_cpu(GGML_TYPE_AIT175V, W_zero.data(), enc.data(), nb, M, K, 0.80, false).ok,
              "ai4_v3_verify_dequant_cpu accepted NaN scale in AIT175V 6144x2048");
    }
}

int main() {
    test_aitvl_validate_and_verify();
    test_dead_neuron_sinking_and_non_aitk_row_w();
    test_ait5v_conditional_metric();
    test_ait5v_dead_majority_ridge();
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
    test_slab_verify_ultra_and_schur_retry();
    test_h256_refine_fixes();
    test_w1c_walsh_and_opts();
    test_ait5v_twosided_and_row_plan_s_o();
    if (g_failures == 0) {
        printf("\n[test-v3-encoder-cpu] ALL CPU TESTS PASSED (failures=0)\n");
        return 0;
    }
    fprintf(stderr, "\n[test-v3-encoder-cpu] FAILED (%d failures)\n", g_failures);
    return 1;
}
