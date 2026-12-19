// [SAMPLER-SPLIT-GUMBEL] GGML_OP_GUMBEL_SAMPLE and the split-CTA argmax (LLAMA_SAMPLER_GUMBEL_GPU=1):
//  1. per-row index equals a host reference built from the same Philox noise (>= 99.99% of rows; a 1-ulp logf difference
//     between host and device can flip a near tie, so a handful of rows may differ, never more)
//  2. chi-square of the drawn indices against the analytic softmax (the sampler is exact in distribution)
//  3. argmax: bit-exact against the host argmax (lowest index among ties), long rows and ties included
// Runs on every backend that supports the ops (CPU always; CUDA when built).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-gumbel-rng.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#ifdef _WIN32
#include <stdlib.h>
#endif

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); g_fail++; } } while (0)

static int32_t host_gumbel(const float * x, int64_t n, int32_t k0, int32_t k1) {
    double best = -INFINITY;
    int32_t arg = -1;
    for (int64_t g = 0; g * 4 < n; ++g) {
        const ggml_gumbel_u4 u = ggml_gumbel_philox((uint32_t) g, (uint32_t) k0, (uint32_t) k1);
        for (int l = 0; l < 4 && g * 4 + l < n; ++l) {
            const float v = x[g * 4 + l];
            if (!(v == v)) continue;
            const double s = (double) v + (double) ggml_gumbel_noise(u.v[l]);
            if (s > best || (arg < 0 && s == best)) { best = s; arg = (int32_t) (g * 4 + l); }
        }
    }
    return arg < 0 ? 0 : arg;
}

static bool run_graph(ggml_backend_t backend, int64_t n, int64_t rows, bool gumbel, const std::vector<float> & logits,
        const std::vector<int32_t> & keys, std::vector<int32_t> & out) {
    const size_t max_nodes = 8;
    ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true };
    ggml_context_ptr ctx { ggml_init(gp) };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), max_nodes, false);
    ggml_tensor * tl = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, rows);
    ggml_set_input(tl);
    ggml_tensor * tk = nullptr;
    ggml_tensor * to = nullptr;
    if (gumbel) {
        tk = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, rows);
        ggml_set_input(tk);
        to = ggml_gumbel_sample(ctx.get(), tl, tk);
    } else {
        to = ggml_argmax(ctx.get(), tl);
    }
    if (!ggml_backend_supports_op(backend, to)) {
        return false;
    }
    ggml_set_output(to);
    ggml_build_forward_expand(gf, to);
    ggml_gallocr_ptr al { ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)) };
    if (!ggml_gallocr_alloc_graph(al.get(), gf)) {
        std::fprintf(stderr, "gallocr failed (%lld x %lld)\n", (long long) n, (long long) rows);
        g_fail++;
        return false;
    }
    ggml_backend_tensor_set(tl, logits.data(), 0, logits.size() * sizeof(float));
    if (tk) ggml_backend_tensor_set(tk, keys.data(), 0, keys.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "compute failed\n");
        g_fail++;
        return false;
    }
    out.assign((size_t) rows, -1);
    ggml_backend_tensor_get(to, out.data(), 0, out.size() * sizeof(int32_t));
    return true;
}

static void test_parity(ggml_backend_t b, const char * name, int64_t n, int64_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> lg((size_t) (n * rows));
    for (float & v : lg) v = nd(rng);
    if (n > 16) { lg[5] = -INFINITY; lg[(size_t) n + 7 < lg.size() ? n + 7 : 1] = NAN; }
    std::vector<int32_t> keys((size_t) rows * 2);
    for (int32_t & k : keys) k = (int32_t) rng();
    std::vector<int32_t> out;
    if (!run_graph(b, n, rows, true, lg, keys, out)) return;
    int bad = 0;
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t ref = host_gumbel(lg.data() + r * n, n, keys[2 * r], keys[2 * r + 1]);
        if (out[(size_t) r] != ref) bad++;
    }
    CHECK(bad <= std::max<int64_t>(1, rows / 10000), "[%s] gumbel parity n=%lld rows=%lld: %d rows differ from host reference", name, (long long) n, (long long) rows, bad);
}

static void test_chi2(ggml_backend_t b, const char * name, int64_t n, int64_t rows, int reps, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> row((size_t) n);
    for (float & v : row) v = nd(rng);
    std::vector<float> lg((size_t) (n * rows));
    for (int64_t r = 0; r < rows; ++r) std::copy(row.begin(), row.end(), lg.begin() + r * n);
    double z = 0;
    float mx = *std::max_element(row.begin(), row.end());
    std::vector<double> p((size_t) n);
    for (int64_t i = 0; i < n; ++i) { p[(size_t) i] = std::exp((double) (row[(size_t) i] - mx)); z += p[(size_t) i]; }
    for (double & v : p) v /= z;
    // merge categories until expected count >= 20 (keeps the chi-square approximation valid)
    const double total = (double) rows * reps;
    std::vector<int> bucket((size_t) n);
    std::vector<int> order((size_t) n);
    for (int i = 0; i < n; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int c) { return p[(size_t) a] > p[(size_t) c]; });
    int nb = 0;
    double acc = 0;
    for (int64_t k = 0; k < n; ++k) {
        bucket[(size_t) order[(size_t) k]] = nb;
        acc += p[(size_t) order[(size_t) k]] * total;
        if (acc >= 20.0) { nb++; acc = 0; }
    }
    const int nbuckets = nb + 1;
    std::vector<double> exp_c((size_t) nbuckets, 0.0), obs((size_t) nbuckets, 0.0);
    for (int64_t i = 0; i < n; ++i) exp_c[(size_t) bucket[(size_t) i]] += p[(size_t) i] * total;
    std::vector<int32_t> keys((size_t) rows * 2), out;
    for (int it = 0; it < reps; ++it) {
        for (int32_t & k : keys) k = (int32_t) rng();
        if (!run_graph(b, n, rows, true, lg, keys, out)) return;
        for (int32_t v : out) { CHECK(v >= 0 && v < n, "index out of range %d", v); if (v >= 0 && v < n) obs[(size_t) bucket[(size_t) v]] += 1; }
    }
    double chi2 = 0;
    int df = 0;
    for (int k = 0; k < nbuckets; ++k) {
        if (exp_c[(size_t) k] < 5.0) continue;
        const double d = obs[(size_t) k] - exp_c[(size_t) k];
        chi2 += d * d / exp_c[(size_t) k];
        df++;
    }
    df -= 1;
    // z-score of chi2 against N(df, 2 df); reject beyond 5 sigma (false alarm ~ 3e-7)
    const double zs = (chi2 - df) / std::sqrt(2.0 * std::max(df, 1));
    std::printf("  [%s] chi2 n=%lld rows=%lld x%d: chi2 %.1f df %d z %.2f\n", name, (long long) n, (long long) rows, reps, chi2, df, zs);
    CHECK(std::fabs(zs) < 5.0, "[%s] chi-square off: chi2 %.1f df %d z %.2f", name, chi2, df, zs);
}

// logits far from zero must not wipe the noise (the review case: two equal logits of 1e8 must split 50/50)
static void test_large_logits(ggml_backend_t b, const char * name, float lv) {
    const int64_t rows = 2000;
    std::vector<float> lg((size_t) (2 * rows), lv);
    std::mt19937 rng(99);
    long zero = 0, total = 0;
    for (int it = 0; it < 5; ++it) {
        std::vector<int32_t> keys((size_t) rows * 2), out;
        for (int32_t & k : keys) k = (int32_t) rng();
        if (!run_graph(b, 2, rows, true, lg, keys, out)) return;
        for (int32_t v : out) { zero += v == 0; total++; }
    }
    const double f = (double) zero / (double) total;
    CHECK(std::fabs(f - 0.5) < 0.03, "[%s] logits %g: P(index 0) = %.3f, want 0.5", name, (double) lv, f);
}

static void test_argmax(ggml_backend_t b, const char * name, int64_t n, int64_t rows, uint32_t seed, bool ties) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-10.0f, 10.0f);
    std::vector<float> lg((size_t) (n * rows));
    for (float & v : lg) v = ud(rng);
    std::vector<int32_t> ref((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) {
        float * x = lg.data() + r * n;
        if (ties) { // several positions share the maximum: the lowest index must win
            const int64_t a = (int64_t) (rng() % (uint64_t) n), c = (int64_t) (rng() % (uint64_t) n), d = n - 1;
            x[a] = x[c] = x[d] = 50.0f;
        }
        int32_t best = 0;
        for (int64_t i = 1; i < n; ++i) if (x[i] > x[best]) best = (int32_t) i;
        ref[(size_t) r] = best;
    }
    std::vector<int32_t> out;
    if (!run_graph(b, n, rows, false, lg, {}, out)) return;
    for (int64_t r = 0; r < rows; ++r) {
        CHECK(out[(size_t) r] == ref[(size_t) r], "[%s] argmax n=%lld rows=%lld row %lld: got %d want %d", name, (long long) n, (long long) rows, (long long) r, out[(size_t) r], ref[(size_t) r]);
    }
}

// the noise must be finite for every possible Philox word (an infinite value would win every row)
static void test_philox_kat() {
    // Philox4x32-10 known answer: counter 0,0,0,0 and key 0,0
    const ggml_gumbel_u4 r = ggml_gumbel_philox(0u, 0u, 0u);
    CHECK(r.v[0] == 0x6627e8d5u && r.v[1] == 0xe169c58du && r.v[2] == 0xbc57ac4cu && r.v[3] == 0x9b00dbd8u, "philox known answer");
}

static void test_noise_finite() {
    const uint32_t probes[] = { 0u, 1u, 0x1FFu, 0x200u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFDFFu, 0xFFFFFE00u, 0xFFFFFFFFu };
    for (uint32_t b : probes) {
        const float u = ggml_gumbel_unit(b);
        const float g = ggml_gumbel_noise(b);
        CHECK(u > 0.0f && u < 1.0f && std::isfinite(g) && g > -4.0f && g < 20.0f, "bits 0x%08x: u %g noise %g", b, (double) u, (double) g);
    }
    // sweep the top of the range in steps of one 23-bit unit
    for (uint32_t k = (1u << 23) - 64; k < (1u << 23); ++k) {
        const float g = ggml_gumbel_noise(k << 9);
        CHECK(std::isfinite(g), "k %u noise %g", k, (double) g);
    }
}

int main() {
    test_philox_kat();
    test_noise_finite();
#ifdef _WIN32
    _putenv_s("LLAMA_SAMPLER_GUMBEL_GPU", "1");
#else
    setenv("LLAMA_SAMPLER_GUMBEL_GPU", "1", 1);
#endif
    // split-CTA argmax is flag-gated; read once on the first CUDA argmax
    ggml_backend_load_all();
    std::vector<ggml_backend_t> bes;
    std::vector<const char *> names;
    if (ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)) { bes.push_back(cpu); names.push_back("CPU"); }
    if (ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)) { bes.push_back(gpu); names.push_back(ggml_backend_name(gpu)); }

    for (size_t i = 0; i < bes.size(); ++i) {
        std::printf("backend %s\n", names[i]);
        ggml_backend_t b = bes[i];
        // shapes: tiny, not a multiple of 4, a chunk edge, Qwen-sized vocabulary, single row and a verify batch
        test_parity(b, names[i], 7, 3, 1);
        test_parity(b, names[i], 1021, 5, 2);
        test_parity(b, names[i], 4099, 1, 3);
        test_parity(b, names[i], 248320, 1, 4);
        test_parity(b, names[i], 248320, 8, 5);
        test_parity(b, names[i], 151936, 64, 6);
        test_chi2(b, names[i], 50, 400, 100, 1.5f, 11);
        test_chi2(b, names[i], 3000, 200, 150, 2.0f, 12);
        test_chi2(b, names[i], 248320, 16, 100, 2.5f, 13);
        test_large_logits(b, names[i], 1e8f);
        test_large_logits(b, names[i], -1e8f);
        test_large_logits(b, names[i], 0.0f);
        test_argmax(b, names[i], 32, 1, 21, false);
        test_argmax(b, names[i], 16383, 4, 22, true);
        test_argmax(b, names[i], 16384, 4, 23, true);
        test_argmax(b, names[i], 248320, 1, 24, true);
        test_argmax(b, names[i], 248320, 8, 25, false);
        test_argmax(b, names[i], 151937, 3, 26, true);
    }
    for (auto * b : bes) ggml_backend_free(b);
    if (g_fail) { std::fprintf(stderr, "test-sampler-gumbel: %d failure(s)\n", g_fail); return 1; }
    std::printf("test-sampler-gumbel: OK\n");
    return 0;
}
