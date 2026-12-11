// fork (KVCAL): CPU checks of the SJWU transform fitter (tools/kvcal/kvcal-fit.h) on synthetic data:
// eigen solver, identity statistics give the built-in Hadamard, AQ^T AK = I and AO AV = I, file layouts, and the real
// SJ-KVaRN 4/4 scalar codec: the fitted transform lowers the score error and the V reconstruction error vs the Hadamard.

#include "kvcal-capture.h"
#include "kvcal-fit.h"
#include "ggml-sjkvarn.h"

#include <cstdio>
#include <cstdlib>
#include <random>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++g_fail; } } while (0)

static double max_abs_diff(const std::vector<double> & a, const std::vector<double> & b) {
    double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i])); return m;
}

static void test_eig() {
    const int D = 48;
    std::mt19937 gen(1); std::normal_distribution<double> nd;
    std::vector<double> B((size_t) D*D), M((size_t) D*D, 0.0);
    for (auto & x : B) x = nd(gen);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) for (int k = 0; k < D; ++k) M[(size_t) i*D + j] += B[(size_t) i*D + k]*B[(size_t) j*D + k];
    std::vector<double> V, w;
    kvcal::eig_sym(M, D, V, w);
    const auto R = kvcal::sym_pow(V, w, D, 1.0);
    CHECK(max_abs_diff(R, M) < 1e-8*kvcal::trace(M, D), "eig reconstruction %g", max_abs_diff(R, M));
    const auto VtV = kvcal::matmul(kvcal::transpose(V, D), V, D);
    std::vector<double> I((size_t) D*D, 0.0); for (int i = 0; i < D; ++i) I[(size_t) i*D + i] = 1;
    CHECK(max_abs_diff(VtV, I) < 1e-10, "eigenvectors not orthonormal %g", max_abs_diff(VtV, I));
    const auto h = kvcal::sym_pow(V, w, D, 0.5);
    CHECK(max_abs_diff(kvcal::matmul(h, h, D), M) < 1e-8*kvcal::trace(M, D), "square root");
}

// synthetic head: anisotropic K with a mean and outlier channels, Q with its own spectrum, V with channel scales
struct synth { std::vector<float> K, Q, V; int n, nq; };

static synth make_synth(int D, int n, int nq, uint32_t seed) {
    std::mt19937 gen(seed); std::normal_distribution<float> nd;
    auto mix = [&](float decay) {
        std::vector<float> B((size_t) D*D);
        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) B[(size_t) i*D + j] = nd(gen)*std::exp(-(float) j/decay)/std::sqrt((float) D);
        return B;
    };
    const auto BK = mix(20.0f), BQ = mix(40.0f), BV = mix(30.0f);
    std::vector<float> mu(D), chs(D);
    for (int d = 0; d < D; ++d) { mu[d] = 0.5f*nd(gen); chs[d] = d % 37 == 0 ? 6.0f : 1.0f; }
    synth s; s.n = n; s.nq = nq;
    auto draw = [&](const std::vector<float> & B, std::vector<float> & out, int rows, bool k) {
        out.assign((size_t) rows*D, 0.0f);
        std::vector<float> z(D);
        for (int r = 0; r < rows; ++r) {
            for (auto & x : z) x = nd(gen);
            for (int i = 0; i < D; ++i) {
                float a = 0; for (int j = 0; j < D; ++j) a += B[(size_t) i*D + j]*z[j];
                out[(size_t) r*D + i] = k ? (a + mu[i])*chs[i] : a*(1.0f + (i % 5));
            }
        }
    };
    draw(BK, s.K, n, true);
    draw(BQ, s.Q, nq, false);
    draw(BV, s.V, n, false);
    return s;
}

static kvcal::head_stats stats_of(const synth & s, int D) {
    kvcal::head_stats h; h.init(D);
    kvcal::accum_xxt(h.skk.data(), s.K.data(), s.n, D, D, 0, 2);
    kvcal::accum_xxt(h.skk.data(), s.K.data(), s.n, D, D, 1, 2); // two "threads"
    kvcal::accum_xxt(h.sqq.data(), s.Q.data(), s.nq, D, D);
    kvcal::accum_xxt(h.svv.data(), s.V.data(), s.n, D, D);
    kvcal::sym_fill(h.skk, D); kvcal::sym_fill(h.sqq, D); kvcal::sym_fill(h.svv, D);
    for (int r = 0; r < s.n; ++r) for (int d = 0; d < D; ++d) h.sk[d] += s.K[(size_t) r*D + d];
    h.n_k = h.n_v = s.n; h.n_q = s.nq;
    return h;
}

static std::vector<float> apply(const std::vector<double> & A, const float * x, int D) {
    std::vector<float> y(D);
    for (int i = 0; i < D; ++i) { double a = 0; for (int j = 0; j < D; ++j) a += A[(size_t) i*D + j]*x[j]; y[i] = (float) a; }
    return y;
}

// real codec errors of one transform set: score error variance over tokens (per query, averaged), V reconstruction MSE
static void codec_error(const synth & s, const kvcal::head_fit & f, int D, double & e_score, double & e_v) {
    const int G = 128;
    const auto l = ggml_sj_kvarn::make_layout(D, G, 4, 4);
    std::vector<ggml_fp16_t> kt((size_t) G*D), vt((size_t) G*D);
    std::vector<uint8_t> rec(l.bytes);
    std::vector<float> khat((size_t) s.n*D), row(D);
    e_v = 0;
    for (int g0 = 0; g0 < s.n; g0 += G) {
        for (int t = 0; t < G; ++t) {
            const auto k = apply(f.ak, &s.K[(size_t) (g0 + t)*D], D), v = apply(f.av, &s.V[(size_t) (g0 + t)*D], D);
            for (int d = 0; d < D; ++d) { kt[(size_t) t*D + d] = ggml_fp32_to_fp16(k[d]); vt[(size_t) t*D + d] = ggml_fp32_to_fp16(v[d]); }
        }
        ggml_sj_kvarn::seal_group(kt.data(), vt.data(), D, l, 16, rec.data());
        for (int t = 0; t < G; ++t) {
            ggml_sj_kvarn::decode_k_row(rec.data(), l, t, &khat[(size_t) (g0 + t)*D]);
            ggml_sj_kvarn::decode_v_row(rec.data(), l, t, row.data());
            const auto v = apply(f.ao, row.data(), D);
            for (int d = 0; d < D; ++d) { const double e = v[d] - s.V[(size_t) (g0 + t)*D + d]; e_v += e*e; }
        }
    }
    e_v /= (double) s.n*D;
    e_score = 0;
    for (int qi = 0; qi < s.nq; qi += 8) {
        const float * q = &s.Q[(size_t) qi*D];
        const auto qp = apply(f.aq, q, D);
        double m = 0, m2 = 0;
        for (int t = 0; t < s.n; ++t) {
            double a = 0, b = 0;
            for (int d = 0; d < D; ++d) { a += (double) qp[d]*khat[(size_t) t*D + d]; b += (double) q[d]*s.K[(size_t) t*D + d]; }
            m += a - b; m2 += (a - b)*(a - b);
        }
        m /= s.n; e_score += m2/s.n - m*m; // a per-query constant shift does not change the softmax
    }
    e_score /= (s.nq + 7)/8;
}

// capture filter on the node shapes and names the Qwen 3.5 graph builds: exactly one Q, K and V per layer
static void test_classify() {
    ggml_init_params ip = { 16*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int D = 256, Hq = 6, Hkv = 2, T = 8;
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * vproj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D*Hkv, T);    ggml_set_name(vproj, "Vcur-3");
    ggml_tensor * v3    = ggml_reshape_3d(ctx, vproj, D, Hkv, T);              ggml_set_name(v3, "Vcur-3");
    ggml_tensor * v3b   = ggml_reshape_3d(ctx, v3, D, Hkv, T);                 ggml_set_name(v3b, "Vcur-3");
    ggml_tensor * kpre  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hkv, T);   ggml_set_name(kpre, "Kcur-3");
    ggml_tensor * krope = ggml_rope(ctx, kpre, pos, 64, 0);                    ggml_set_name(krope, "Kcur-3");
    ggml_tensor * qpre  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, T);    ggml_set_name(qpre, "Qcur_normed-3");
    ggml_tensor * qrope = ggml_rope(ctx, qpre, pos, 64, 0);                    ggml_set_name(qrope, "Qcur-3");
    ggml_tensor * other = ggml_rope(ctx, qpre, pos, 64, 0);                    ggml_set_name(other, "lsa_spec_q-3");
    int counts[3] = { 0, 0, 0 };
    for (ggml_tensor * t : { vproj, v3, v3b, kpre, krope, qpre, qrope, other, pos }) {
        int il = -1;
        const int k = kvcal::classify(t, il);
        if (k >= 0) { ++counts[k]; CHECK(il == 3, "layer parse"); }
    }
    CHECK(counts[0] == 1 && counts[1] == 1 && counts[2] == 1, "capture counts q %d k %d v %d", counts[0], counts[1], counts[2]);
    int il = -1;
    CHECK(kvcal::classify(v3, il) == 2 && kvcal::classify(krope, il) == 1 && kvcal::classify(qrope, il) == 0, "capture picks");
    ggml_free(ctx);
}

int main() {
    test_eig();
    test_classify();

    const int D = 256;
    const auto H = kvcal::hadamard(D);
    std::vector<double> I((size_t) D*D, 0.0); for (int i = 0; i < D; ++i) I[(size_t) i*D + i] = 1;

    // identity statistics: the fit is the built-in Hadamard (up to float rounding)
    {
        kvcal::head_stats st; st.init(D);
        for (int i = 0; i < D; ++i) { st.skk[(size_t) i*D + i] = st.sqq[(size_t) i*D + i] = st.svv[(size_t) i*D + i] = 100.0; }
        st.n_k = st.n_q = st.n_v = 100;
        const auto f = kvcal::fit_head(st, D, {});
        CHECK(max_abs_diff(f.ak, H) < 1e-9 && max_abs_diff(f.aq, H) < 1e-9 && max_abs_diff(f.av, H) < 1e-9 && max_abs_diff(f.ao, H) < 1e-9,
              "identity statistics did not give the Hadamard (%g %g)", max_abs_diff(f.ak, H), max_abs_diff(f.av, H));
    }

    const synth s = make_synth(D, 2048, 512, 7);
    const auto st = stats_of(s, D);
    for (double ridge : { 0.0, 0.05 }) {
        kvcal::fit_opts o; o.ridge = ridge;
        const auto f = kvcal::fit_head(st, D, o);
        const double ik = max_abs_diff(kvcal::matmul(kvcal::transpose(f.aq, D), f.ak, D), I);
        const double iv = max_abs_diff(kvcal::matmul(f.ao, f.av, D), I);
        CHECK(ik < 1e-6 && iv < 1e-6, "inverse pair broken: AQ^T AK %g, AO AV %g (ridge %g)", ik, iv, ridge);
        CHECK(kvcal::fit_ok(f), "fit not finite (ridge %g, clamped to at least %g)", ridge, kvcal::min_ridge);
        CHECK(f.ek_fit < f.ek_had && f.ev_fit < f.ev_had, "model error not lowered (ridge %g)", ridge);
        kvcal::head_fit hf; hf.aq = hf.ak = hf.av = hf.ao = H;
        double sh, vh, sf, vf;
        codec_error(s, hf, D, sh, vh);
        codec_error(s, f, D, sf, vf);
        fprintf(stderr, "ridge %.2f: model K %.3f V %.3f | 4/4 codec score error fit/had %.3f, V MSE fit/had %.3f\n",
                ridge, f.ek_fit/f.ek_had, f.ev_fit/f.ev_had, sf/sh, vf/vh);
        CHECK(sf < 0.9*sh, "codec score error not lowered: fit %g had %g", sf, sh);
        CHECK(vf < 0.9*vh, "codec V error not lowered: fit %g had %g", vf, vh);
        // --only k keeps the V pair at the Hadamard
        o.fit_v = false;
        const auto fk = kvcal::fit_head(st, D, o);
        CHECK(max_abs_diff(fk.av, H) == 0 && max_abs_diff(fk.ao, H) == 0 && max_abs_diff(fk.ak, f.ak) == 0, "--only k");
    }

    // files: statistics round trip, SJWU size as the loader checks it (20 + NL*(4 + 4*H*D*D*4))
    {
        const char * tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
        const std::string ps = std::string(tmp) + "/test-kvcal-fit.kvcs", pw = std::string(tmp) + "/test-kvcal-fit.sjwu";
        std::vector<kvcal::layer_stats> L(2);
        L[0].il = 3; L[1].il = 7;
        for (auto & l : L) { l.heads = { st, st }; }
        CHECK(kvcal::write_stats(ps, D, 2, L), "write stats");
        int D2 = 0, H2 = 0; std::vector<kvcal::layer_stats> L2;
        CHECK(kvcal::read_stats(ps, D2, H2, L2) && D2 == D && H2 == 2 && L2.size() == 2 && L2[1].il == 7 &&
              L2[1].heads[1].skk == st.skk && L2[0].heads[0].sk == st.sk && L2[0].heads[1].n_q == st.n_q, "stats round trip");
        const auto f = kvcal::fit_head(st, D, {});
        std::vector<std::vector<kvcal::head_fit>> fits(2, { f, f });
        CHECK(kvcal::write_sjwu(pw, D, 2, { 3, 7 }, fits), "write sjwu");
        FILE * fp = fopen(pw.c_str(), "rb");
        std::vector<char> raw;
        if (fp) { int c; while ((c = fgetc(fp)) != EOF) raw.push_back((char) c); fclose(fp); }
        CHECK(raw.size() == 20 + 2*(4 + (size_t) 4*2*D*D*sizeof(float)) && memcmp(raw.data(), "SJWU", 4) == 0, "sjwu size %zu", raw.size());
        if (raw.size() > 24) {
            uint32_t hdr[4]; int32_t il0; float ak00;
            memcpy(hdr, raw.data() + 4, 16); memcpy(&il0, raw.data() + 20, 4);
            memcpy(&ak00, raw.data() + 24 + (size_t) 2*D*D*4, 4); // AK block follows the AQ block of both heads
            CHECK(hdr[0] == 1 && hdr[1] == (uint32_t) D && hdr[2] == 2 && hdr[3] == 2 && il0 == 3 && ak00 == (float) f.ak[0], "sjwu layout");
        }
        remove(ps.c_str()); remove(pw.c_str());
    }

    if (g_fail) { fprintf(stderr, "test-kvcal-fit: %d failure(s)\n", g_fail); return 1; }
    fprintf(stderr, "test-kvcal-fit: OK\n");
    return 0;
}
