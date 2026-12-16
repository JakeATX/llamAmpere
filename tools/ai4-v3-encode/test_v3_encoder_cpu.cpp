#include "ai4_v3_encode.h"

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
        GGML_TYPE_AIT4_U2, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL,
    };
    for (ggml_type t : core6) {
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        std::vector<uint8_t> enc_no(nb), enc_auto(nb);
        ai4_v3_encode_opts o;
        o.ldlq_mode = AI4_V3_LDLQ_AUTO; o.mm_iters = 2; o.refine_passes = 2; o.hess_scale = true;

        CHECK(ai4_v3_cpu_encode_tensor(t, W.data(), M, K, nullptr, nullptr, enc_no.data(), nb), "no-ldlq encode failed");

        const double guard = (t == GGML_TYPE_AIT2_U2) ? 0.945 : 0.955;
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
        o_auto.ldlq_mode = AI4_V3_LDLQ_AUTO; o_auto.mm_iters = 0; o_auto.refine_passes = 2;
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
        CHECK(err_red_pct > 50.0, "blk8 cuts outlier H-weighted error by >50%% vs blk128");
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
        o128.ldlq_mode = AI4_V3_LDLQ_BLK128; o128.mm_iters = 0; o128.refine_passes = 2;
        o8.ldlq_mode   = AI4_V3_LDLQ_BLK8;   o8.mm_iters   = 0; o8.refine_passes   = 2;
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
        o_h.ldlq_mode = AI4_V3_LDLQ_BLK128; o_h.mm_iters = 0; o_h.refine_passes = 2;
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

static void test_h256_joint_schur_refit_and_verifier() {
    printf("=== Test 7: H256 Coupled Joint Schur Refit (AIF35_V3 & AIF25_V3) + Verifier Hardening ===\n");
    std::mt19937 rng(20261219);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    // 7A. Correlated H256 (K=512 = 2 spans) with strong within-span ch0<->ch1 coupling + cross-span coupling
    {
        const int64_t M = 16, K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);

        // Build SPD H_orig = I + sum_k v_k v_k^T with strong off-diagonal couplings within span 0 (ch0<->ch1) and across spans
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
        // Extra explicit ch0<->ch1 coupling inside span 0 and span 1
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

            // Verify perturbing span scales +/- 25% strictly degrades the true Hessian-weighted objective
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

    // 7B. Verifier hardening (Astra P1-10) & quantize_slab nonfinite rejection (Astra P1-11)
    {
        const int64_t M = 16, K = 256;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF35_V3, M, K);
        std::vector<float> W_zero((size_t) M * (size_t) K, 0.0f);
        std::vector<float> W_nz((size_t) M * (size_t) K);
        for (float & v : W_nz) v = nd(rng);
        std::vector<uint8_t> enc_zero(nb, 0u), enc_nz(nb, 0u);

        CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_zero.data(), K, enc_zero.data(), nb), "quantize all-zero slab");
        CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_nz.data(),   K, enc_nz.data(),   nb), "quantize non-zero slab");

        // Both energies zero -> accept
        const auto st_zz = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_zero.data(), enc_zero.data(), nb, M, K, 0.95, true);
        CHECK(st_zz.ok && st_zz.nan_count == 0, "all-zero ref + all-zero encoded must pass");

        // Non-zero ref + all-zero encoded (collapsed zero) -> MUST FAIL
        const auto st_nz_z = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_nz.data(), enc_zero.data(), nb, M, K, 0.95, true);
        CHECK(!st_nz_z.ok, "non-zero ref collapsed to all-zero encoded must FAIL verifier");

        // All-zero ref + non-zero encoded -> MUST FAIL
        const auto st_z_nz = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_zero.data(), enc_nz.data(), nb, M, K, 0.95, true);
        CHECK(!st_z_nz.ok, "all-zero ref with non-zero encoded must FAIL verifier");

        // Non-finite reference -> MUST FAIL
        std::vector<float> W_nan = W_nz;
        W_nan[17] = std::numeric_limits<float>::quiet_NaN();
        const auto st_nan = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_nan.data(), enc_nz.data(), nb, M, K, 0.95, true);
        CHECK(!st_nan.ok && st_nan.nan_count > 0, "NaN in W_ref must FAIL verifier");

        // 3x scale corruption (cos ~ 1.0, rel_rmse ~ 2.0) -> MUST FAIL relative RMSE guard
        std::vector<uint8_t> enc_3x = enc_nz;
        uint16_t * dh = reinterpret_cast<uint16_t *>(enc_3x.data());
        for (int r = 0; r < 16; ++r) {
            dh[r] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(dh[r]) * 3.0f);
        }
        const auto st_3x = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W_nz.data(), enc_3x.data(), nb, M, K, 0.95, true);
        CHECK(!st_3x.ok && st_3x.rel_rmse > 1.5, "3x scale corruption must FAIL verifier rel_rmse check despite high cosine");

        // Asymmetric-zero slab (1 collapsed slab among 3 energetic slabs) -> MUST FAIL even with min_cos_thresh == 0.0 (Astra P1-10)
        {
            const int64_t M3 = 48;
            const size_t nb3 = ai4_v3_tensor_nbytes(GGML_TYPE_AIF35_V3, M3, K);
            std::vector<float> W3((size_t) M3 * (size_t) K);
            for (float & v : W3) v = nd(rng);
            std::vector<uint8_t> enc3(nb3, 0u);
            const size_t sb1 = nb3 / 3u;
            CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W3.data() + 0 * 16 * K, K, enc3.data() + 0 * sb1, sb1), "quantize slab 0");
            CHECK(ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W3.data() + 1 * 16 * K, K, enc3.data() + 1 * sb1, sb1), "quantize slab 1");
            // Leave slab 2 all-zero -> rel_rmse ~ 0.577 < 0.90, min_cos = 0.0 == min_cos_thresh(0.0), must STILL FAIL!
            const auto st_az = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W3.data(), enc3.data(), nb3, M3, K, 0.0, true);
            CHECK(!st_az.ok, "asymmetric-zero slab must FAIL verifier even at min_cos_thresh=0.0");
        }

        // Non-finite input to ggml_aif35_v3_quantize_slab -> MUST return false
        std::vector<uint8_t> enc_bad(nb, 0u);
        CHECK(!ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_nan.data(), K, enc_bad.data(), nb), "NaN source must fail quantize_slab");
        W_nan[17] = std::numeric_limits<float>::infinity();
        CHECK(!ggml_aif35_v3_quantize_slab(GGML_TYPE_AIF35_V3, W_nan.data(), K, enc_bad.data(), nb), "Inf source must fail quantize_slab");
        printf("  [PASS] verifier zero/collapse/NaN/3x-scale + quantize_slab nonfinite rejection\n");
    }
}

int main() {
    test_all_4_formats_roundtrip();
    test_diag_imatrix_intra_block_ldlq();
    test_full_hess_ldlq_gain();
    test_pre_hadamard_pis();
    test_qwen35_gdn_permutation();
    test_aitk_blk8_extreme_outlier_and_u2_span();
    test_h256_joint_schur_refit_and_verifier();
    if (g_failures == 0) {
        printf("\n[test-v3-encoder-cpu] ALL CPU TESTS PASSED (failures=0)\n");
        return 0;
    }
    fprintf(stderr, "\n[test-v3-encoder-cpu] FAILED (%d failures)\n", g_failures);
    return 1;
}
