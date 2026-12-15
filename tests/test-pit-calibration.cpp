// Served-distribution calibration gate (randomized PIT, common/pit.h): CPU law tests.
//
//   1. the math: the intervals [C(x), C(x)+p(x)) tile [0,1), v = 0 / v -> 1 are the interval ends, ties are ordered by
//      token id, zero-probability and out-of-range tokens are flagged, unnormalised weights give the same value;
//   2. the distribution replay: common_sampler_pit_chain_dist() on a real llama sampler chain gives the softmax of the
//      candidates that survive the chain (top-k, top-p, min-p, temperature in either order) and refuses chains that are
//      stateful or random (penalties, XTC, a greedy tail);
//   3. the law: tokens drawn by the real chain (exact sampling) give uniform u (chi-square over 10 and 20 bins and
//      Kolmogorov-Smirnov, alpha 0.001); tokens from a deliberately biased sampler (a few percent of draws replaced by
//      the most likely token, which is what an over-eager acceptance rule does; a temperature that differs from the
//      one the gate replays) fail the same test. Fixed seeds, so the result is deterministic.
#include "llama.h"
#include "sampling.h"
#include "pit.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); ++g_fail; } } while (0)

// ----- statistics -----

// chi-square critical values at alpha = 0.001
static double chi2_crit(int df) {
    switch (df) {
        case 9:  return 27.877;
        case 19: return 43.820;
        default: assert(false); return 0.0;
    }
}

static double chi2_binned(const std::vector<double> & u, int bins) {
    std::vector<double> cnt((size_t) bins, 0.0);
    for (double x : u) {
        cnt[std::min((size_t) (x * bins), (size_t) bins - 1)] += 1.0;
    }
    const double e = (double) u.size() / bins;
    double chi = 0.0;
    for (double c : cnt) {
        chi += (c - e) * (c - e) / e;
    }
    return chi;
}

// sqrt(n) * D_n; its alpha = 0.001 critical value is 1.949
static double ks_stat(std::vector<double> u) {
    std::sort(u.begin(), u.end());
    const double n = (double) u.size();
    double d = 0.0;
    for (size_t i = 0; i < u.size(); ++i) {
        d = std::max(d, std::max((double) (i + 1) / n - u[i], u[i] - (double) i / n));
    }
    return d * std::sqrt(n);
}

static bool uniform_ok(const std::vector<double> & u, double * chi10, double * chi20, double * ks) {
    *chi10 = chi2_binned(u, 10);
    *chi20 = chi2_binned(u, 20);
    *ks    = ks_stat(u);
    return *chi10 < chi2_crit(9) && *chi20 < chi2_crit(19) && *ks < 1.949;
}

// ----- 1. the math -----

static void test_math() {
    const std::vector<double> p = { 0.05, 0.40, 0.10, 0.10, 0.30, 0.05 }; // ties: 2,3 and 0,5
    const size_t n = p.size();

    // the intervals tile [0,1): sort by c, each starts where the previous ends
    std::vector<std::pair<double, double>> iv; // (c, c + p)
    for (size_t k = 0; k < n; ++k) {
        const auto lo = common_pit_from_probs(p.data(), n, k, 0.0);
        const auto hi = common_pit_from_probs(p.data(), n, k, 1.0 - 1e-12);
        CHECK(lo.status == COMMON_PIT_OK && hi.status == COMMON_PIT_OK, "status ok");
        CHECK(std::fabs(lo.u - lo.c) < 1e-15, "v=0 gives C");
        CHECK(std::fabs(hi.u - (lo.c + lo.p)) < 1e-9, "v->1 gives C+p (token %zu)", k);
        CHECK(std::fabs(lo.p - p[k]) < 1e-15, "p reported");
        iv.emplace_back(lo.c, lo.c + lo.p);
    }
    std::sort(iv.begin(), iv.end());
    CHECK(std::fabs(iv.front().first) < 1e-15, "first interval starts at 0");
    for (size_t i = 1; i < iv.size(); ++i) {
        CHECK(std::fabs(iv[i].first - iv[i - 1].second) < 1e-12, "interval %zu starts where %zu ends", i, i - 1);
    }
    CHECK(std::fabs(iv.back().second - 1.0) < 1e-12, "last interval ends at 1");

    // order: probability descending, ties by lower id: token 1 (0.40) first, then 4 (0.30), then 2, 3, then 0, 5
    CHECK(std::fabs(common_pit_from_probs(p.data(), n, 1, 0.0).c - 0.0) < 1e-15, "top token has C = 0");
    CHECK(std::fabs(common_pit_from_probs(p.data(), n, 4, 0.0).c - 0.40) < 1e-15, "second token C");
    CHECK(std::fabs(common_pit_from_probs(p.data(), n, 3, 0.0).c - 0.80) < 1e-15, "tie: higher id ranks after the lower id");
    CHECK(std::fabs(common_pit_from_probs(p.data(), n, 0, 0.0).c - 0.90) < 1e-15, "tie at the tail");

    // the same distribution listed in another order with explicit ids gives the same value for every token
    {
        const std::vector<int32_t> perm = { 4, 0, 5, 2, 1, 3 };
        std::vector<double> pw(n); std::vector<int32_t> pid(n);
        for (size_t i = 0; i < n; ++i) { pw[i] = p[(size_t) perm[i]]; pid[i] = perm[i]; }
        for (size_t i = 0; i < n; ++i) {
            const auto a = common_pit_from_probs(p.data(), n, (size_t) perm[i], 0.37);
            const auto b = common_pit_from_cands(pw.data(), pid.data(), n, i, 0.37);
            CHECK(std::fabs(a.u - b.u) < 1e-15, "order independent (token %d)", perm[i]);
        }
    }

    // unnormalised weights give the same value
    std::vector<double> w(n);
    for (size_t k = 0; k < n; ++k) { w[k] = p[k] * 37.5; }
    for (size_t k = 0; k < n; ++k) {
        const auto a = common_pit_from_probs(p.data(), n, k, 0.3);
        const auto b = common_pit_from_probs(w.data(), n, k, 0.3);
        CHECK(std::fabs(a.u - b.u) < 1e-12 && std::fabs(a.p - b.p) < 1e-12, "scale invariance");
    }

    // a token outside the support, or outside the array, is flagged and never given a u
    const std::vector<double> q = { 0.5, 0.0, 0.5 };
    CHECK(common_pit_from_probs(q.data(), q.size(), 1, 0.5).status == COMMON_PIT_OUT_OF_SUPPORT, "p = 0 flagged");
    CHECK(common_pit_from_probs(q.data(), q.size(), 7, 0.5).status == COMMON_PIT_OUT_OF_SUPPORT, "index outside flagged");
    CHECK(common_pit_from_probs(nullptr, 0, 0, 0.5).status == COMMON_PIT_OUT_OF_SUPPORT, "null flagged");
    // u stays below 1 even when v is 1 on the last interval
    const auto top = common_pit_from_probs(q.data(), q.size(), 2, 1.0);
    CHECK(top.u < 1.0 && top.u > 0.99, "u < 1");
}

// ----- 2. the distribution replay -----

static std::vector<float> make_row(std::mt19937 & rng, int n) {
    std::vector<float> x((size_t) n);
    for (auto & v : x) {
        v = std::normal_distribution<float>(0.0f, 2.0f)(rng);
    }
    for (int j = 0; j < 6; ++j) { // a head of likely tokens
        x[rng() % (size_t) n] = std::normal_distribution<float>(8.0f, 1.5f)(rng);
    }
    return x;
}

// the real chain a request would build: [top-k] [top-p] [min-p] [temp] dist
static llama_sampler * make_chain(int top_k, float top_p, float min_p, float temp, uint32_t seed, bool temp_first = false) {
    auto * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp_first) {
        llama_sampler_chain_add(c, llama_sampler_init_temp_ext(temp, 0.0f, 1.0f));
    }
    llama_sampler_chain_add(c, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(c, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(c, llama_sampler_init_min_p(min_p, 1));
    if (!temp_first) {
        llama_sampler_chain_add(c, llama_sampler_init_temp_ext(temp, 0.0f, 1.0f));
    }
    llama_sampler_chain_add(c, llama_sampler_init_dist(seed));
    return c;
}

static llama_token draw(llama_sampler * chain, const std::vector<float> & row) {
    std::vector<llama_token_data> cur(row.size());
    for (size_t i = 0; i < row.size(); ++i) {
        cur[i] = llama_token_data{ (llama_token) i, row[i], 0.0f };
    }
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(chain, &cur_p);
    assert(cur_p.selected >= 0);
    return cur_p.data[cur_p.selected].id;
}

static void test_replay() {
    std::mt19937 rng(7);
    const int n = 64;
    const auto row = make_row(rng, n);

    // top-k 5, temperature 0.7 last (the default order): the 5 largest logits, softmax of logit / 0.7
    {
        llama_sampler * c = make_chain(5, 1.0f, 0.0f, 0.7f, 1);
        std::vector<llama_token> ids; std::vector<double> w; std::string why;
        CHECK(common_sampler_pit_chain_dist(c, row.data(), n, ids, w, &why), "replay ok: %s", why.c_str());
        std::vector<int> order((size_t) n);
        for (int i = 0; i < n; ++i) { order[(size_t) i] = i; }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return row[(size_t) a] > row[(size_t) b]; });
        CHECK(ids.size() == 5, "5 candidates, got %zu", ids.size());
        double z = 0.0;
        for (int i = 0; i < 5; ++i) { z += std::exp((double) row[(size_t) order[(size_t) i]] / 0.7); }
        for (size_t i = 0; i < ids.size(); ++i) {
            const double want = std::exp((double) row[(size_t) ids[i]] / 0.7) / z;
            double have = 0.0, wz = 0.0;
            for (double x : w) { wz += x; }
            have = w[i] / wz;
            CHECK(std::find(order.begin(), order.begin() + 5, ids[i]) != order.begin() + 5, "token %d is in the top 5", ids[i]);
            CHECK(std::fabs(want - have) < 1e-6, "probability of token %d: want %.9f have %.9f", ids[i], want, have);
        }
        llama_sampler_free(c);
    }

    // top-p / min-p after a temperature that comes first: the kept set changes with the order, the replay follows the chain
    {
        llama_sampler * a = make_chain(40, 0.9f, 0.05f, 0.6f, 1, false);
        llama_sampler * b = make_chain(40, 0.9f, 0.05f, 0.6f, 1, true);
        std::vector<llama_token> ia, ib; std::vector<double> wa, wb;
        CHECK(common_sampler_pit_chain_dist(a, row.data(), n, ia, wa), "replay a");
        CHECK(common_sampler_pit_chain_dist(b, row.data(), n, ib, wb), "replay b");
        CHECK(!ia.empty() && !ib.empty(), "non-empty");
        // the replay is a pure function of the row: the same call twice gives the same answer
        std::vector<llama_token> ia2; std::vector<double> wa2;
        CHECK(common_sampler_pit_chain_dist(a, row.data(), n, ia2, wa2), "replay a again");
        CHECK(ia == ia2 && wa == wa2, "replay is deterministic and does not advance the chain");
        llama_sampler_free(a);
        llama_sampler_free(b);
    }

    // a GPU top-K candidate row (the 20 best logits, value desc) replayed from the top-k split point gives the same
    // distribution as the full row through the whole chain (this is how the production tail sees the card's rows)
    {
        llama_sampler * c = make_chain(20, 0.95f, 0.0f, 0.9f, 1);
        std::vector<llama_token> ids_f, ids_k; std::vector<double> w_f, w_k;
        CHECK(common_sampler_pit_chain_dist(c, row.data(), n, ids_f, w_f), "full row replay");
        std::vector<int> order((size_t) n);
        for (int i = 0; i < n; ++i) { order[(size_t) i] = i; }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return row[(size_t) a] > row[(size_t) b]; });
        std::vector<llama_token> cid; std::vector<float> clg;
        for (int i = 0; i < 20; ++i) { cid.push_back(order[(size_t) i]); clg.push_back(row[(size_t) order[(size_t) i]]); }
        CHECK(common_sampler_pit_chain_dist_cands(c, 0, cid.data(), clg.data(), 20, ids_k, w_k), "candidate row replay");
        double zf = 0.0, zk = 0.0;
        for (double x : w_f) { zf += x; }
        for (double x : w_k) { zk += x; }
        CHECK(ids_f.size() == ids_k.size(), "same kept set: %zu vs %zu", ids_f.size(), ids_k.size());
        for (size_t i = 0; i < ids_f.size(); ++i) {
            const auto it = std::find(ids_k.begin(), ids_k.end(), ids_f[i]);
            CHECK(it != ids_k.end(), "token %d kept on both rows", ids_f[i]);
            if (it != ids_k.end()) {
                CHECK(std::fabs(w_f[i] / zf - w_k[(size_t) (it - ids_k.begin())] / zk) < 1e-9, "same probability for token %d", ids_f[i]);
            }
        }
        llama_sampler_free(c);
    }

    // stateful or random chains are refused with a reason
    {
        auto * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(c, llama_sampler_init_penalties(n, 64, 1.1f, 0.0f, 0.0f));
        llama_sampler_chain_add(c, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(c, llama_sampler_init_dist(1));
        std::vector<llama_token> ids; std::vector<double> w; std::string why;
        CHECK(!common_sampler_pit_chain_dist(c, row.data(), n, ids, w, &why) && why.find("penalties") != std::string::npos,
                "penalties refused: '%s'", why.c_str());
        llama_sampler_free(c);

        c = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(c, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(c, llama_sampler_init_greedy());
        CHECK(!common_sampler_pit_chain_supported(c, &why), "greedy tail refused");
        llama_sampler_free(c);

        c = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(c, llama_sampler_init_xtc(0.5f, 0.1f, 1, 1));
        llama_sampler_chain_add(c, llama_sampler_init_dist(1));
        CHECK(!common_sampler_pit_chain_supported(c, &why), "active XTC refused");
        llama_sampler_free(c);

        // a disabled sampler ("?top-p" at 1.0) is fine
        c = make_chain(20, 1.0f, 0.0f, 1.0f, 1);
        CHECK(common_sampler_pit_chain_supported(c, &why), "neutral chain ok: %s", why.c_str());
        llama_sampler_free(c);
    }
}

// ----- 3. the law -----

struct law_result { double chi10, chi20, ks; bool ok; };

// n_rows different logits rows, `per_row` draws each, drawn by `sampler(row)`; u from the chain the gate replays
static law_result run_law(llama_sampler * gate_chain, int n_rows, int per_row, uint32_t seed,
        const std::function<llama_token(const std::vector<float> &)> & sampler) {
    std::mt19937 rng(seed);
    std::mt19937_64 vrng(seed ^ 0x9e3779b97f4a7c15ULL);
    const int n = 48;
    std::vector<double> u;
    u.reserve((size_t) n_rows * per_row);
    for (int r = 0; r < n_rows; ++r) {
        const auto row = make_row(rng, n);
        std::vector<llama_token> ids; std::vector<double> w;
        const bool ok = common_sampler_pit_chain_dist(gate_chain, row.data(), n, ids, w);
        assert(ok); (void) ok;
        for (int i = 0; i < per_row; ++i) {
            const llama_token t = sampler(row);
            const auto it = std::find(ids.begin(), ids.end(), t);
            if (it == ids.end()) { // outside the gate's support: count as u = 0 (fails the law)
                u.push_back(0.0);
                continue;
            }
            const double v = std::uniform_real_distribution<double>(0.0, 1.0)(vrng);
            const auto r2 = common_pit_from_cands(w.data(), ids.data(), w.size(), (size_t) (it - ids.begin()), v);
            assert(r2.status == COMMON_PIT_OK);
            u.push_back(r2.u);
        }
    }
    law_result res;
    res.ok = uniform_ok(u, &res.chi10, &res.chi20, &res.ks);
    return res;
}

static void test_law() {
    const int n_rows = 20, per_row = 10000; // 200,000 draws

    // preset-like chain: top-k 20, top-p 0.95, temp 1; and a sharper temperature with min-p
    struct cfg { int k; float p, mp, t; } cfgs[] = { { 20, 0.95f, 0.0f, 1.0f }, { 0, 1.0f, 0.0f, 1.0f }, { 40, 1.0f, 0.02f, 0.8f } };
    for (const auto & c : cfgs) {
        llama_sampler * real = make_chain(c.k, c.p, c.mp, c.t, 1234);
        llama_sampler * gate = make_chain(c.k, c.p, c.mp, c.t, 0);
        const auto ex = run_law(gate, n_rows, per_row, 99, [&](const std::vector<float> & row) { return draw(real, row); });
        printf("  exact  k=%d p=%.2f minp=%.2f T=%.1f : chi2(10)=%.1f chi2(20)=%.1f KS=%.3f  -> %s\n",
                c.k, c.p, c.mp, c.t, ex.chi10, ex.chi20, ex.ks, ex.ok ? "uniform" : "NOT uniform");
        CHECK(ex.ok, "exact sampling must look uniform (k=%d)", c.k);

        // biased 1: 3% of draws are replaced by the most likely token (mode-bias-like over-acceptance)
        std::mt19937 brng(5);
        const auto b1 = run_law(gate, n_rows, per_row, 99, [&](const std::vector<float> & row) {
            llama_token t = draw(real, row);
            if (std::uniform_real_distribution<double>(0.0, 1.0)(brng) < 0.03) {
                t = (llama_token) (std::max_element(row.begin(), row.end()) - row.begin());
            }
            return t;
        });
        printf("  biased (3%% -> argmax)          : chi2(10)=%.1f chi2(20)=%.1f KS=%.3f  -> %s\n",
                b1.chi10, b1.chi20, b1.ks, b1.ok ? "uniform" : "NOT uniform");
        CHECK(!b1.ok, "a 3%% argmax bias must be caught (k=%d)", c.k);

        // biased 2: the server samples at a temperature 5% lower than the one the gate replays
        llama_sampler * sharp = make_chain(c.k, c.p, c.mp, c.t * 0.95f, 4321);
        const auto b2 = run_law(gate, n_rows, per_row, 99, [&](const std::vector<float> & row) { return draw(sharp, row); });
        printf("  biased (T x 0.95)               : chi2(10)=%.1f chi2(20)=%.1f KS=%.3f  -> %s\n",
                b2.chi10, b2.chi20, b2.ks, b2.ok ? "uniform" : "NOT uniform");
        CHECK(!b2.ok, "a 5%% temperature mismatch must be caught (k=%d)", c.k);

        llama_sampler_free(real);
        llama_sampler_free(gate);
        llama_sampler_free(sharp);
    }
}

int main() {
    printf("test-pit-calibration: math\n");
    test_math();
    printf("test-pit-calibration: distribution replay\n");
    test_replay();
    printf("test-pit-calibration: law (exact vs biased samplers)\n");
    test_law();
    if (g_fail) {
        printf("test-pit-calibration: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-pit-calibration: OK\n");
    return 0;
}
