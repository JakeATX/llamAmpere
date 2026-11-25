// LOGITCULL: the opt-in pre-sort cull (LLAMA_SAMPLER_PRESORT_CULL=1) must leave every sampler result unchanged:
// same size, sorted flag, selected token, and the same ids, logits and probabilities bit for bit in the same order,
// ties included. Each case runs the same chain on the same input with the env unset and set; random and adversarial
// inputs (many ties at the cut, all-equal logits, -inf and NaN entries, huge and tiny ranges, k >= n, p = 1, tiny p,
// temperature before or after the cut). Also checks that the cull really ran, per case: the env is set to 2, which logs
// the ENGAGED line at every cull, so each case knows whether its cull-on run took the cut path. The cull must engage in
// every plain top_k case on the normal input at n = 151936 with 16 k <= n (there the sampled cut always holds), and the
// test prints how many cases engaged in all. Exit 1 on failure.
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_engaged = 0;

static void set_cull(bool on) {
#if defined(_WIN32)
    _putenv_s("LLAMA_SAMPLER_PRESORT_CULL", on ? "2" : "");
#else
    if (on) { setenv("LLAMA_SAMPLER_PRESORT_CULL", "2", 1); } else { unsetenv("LLAMA_SAMPLER_PRESORT_CULL"); }
#endif
}

static void log_cb(ggml_log_level level, const char * text, void * ud) {
    (void) level; (void) ud;
    if (strstr(text, "LLAMA_SAMPLER_PRESORT_CULL ENGAGED")) { ++g_engaged; }
}

struct result {
    std::vector<llama_token_data> data;
    bool    sorted   = false;
    int64_t selected = -1;
};

static result run_chain(const std::vector<llama_token_data> & in, const std::function<void(llama_sampler *)> & build, bool cull) {
    set_cull(cull);
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    build(chain);
    std::vector<llama_token_data> buf = in;
    llama_token_data_array cur = { buf.data(), buf.size(), -1, false };
    llama_sampler_apply(chain, &cur);
    llama_sampler_free(chain);
    set_cull(false);
    result r;
    r.data.assign(cur.data, cur.data + cur.size);
    r.sorted = cur.sorted;
    r.selected = cur.selected;
    return r;
}

int main() {
    llama_log_set(log_cb, nullptr);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();

    // input generators: name -> logits
    struct gen { const char * name; std::function<float(size_t, size_t)> f; };
    const std::vector<gen> gens = {
        { "normal3",     [&](size_t, size_t) { return 3.0f*nd(rng); } },
        { "temp0.7",     [&](size_t, size_t) { return 3.0f*nd(rng)/0.7f; } },
        { "llm-like",    [&](size_t, size_t) { return 2.0f*nd(rng) + (rng() % 1000 == 0 ? 25.0f : 0.0f); } },
        { "wide>10",     [&](size_t, size_t) { return 12.0f + 6.0f*nd(rng); } },
        { "ties-half",   [&](size_t, size_t) { return std::round(4.0f*nd(rng))/2.0f; } },
        { "ties-int",    [&](size_t, size_t) { return (float) (int) (rng() % 7) - 3.0f; } },
        { "all-equal",   [&](size_t, size_t) { return 1.5f; } },
        { "neg-inf30",   [&](size_t, size_t) { return rng() % 10 < 3 ? -inf : 3.0f*nd(rng); } },
        { "nan-few",     [&](size_t, size_t) { return rng() % 997 == 0 ? nan : 3.0f*nd(rng); } },
        { "pos-inf-few", [&](size_t, size_t) { return rng() % 5003 == 0 ? inf : 3.0f*nd(rng); } },
        { "huge",        [&](size_t, size_t) { return 1.0e7f*nd(rng); } },
        { "tiny-range",  [&](size_t, size_t) { return 1.0e-4f*nd(rng); } },
        { "low-tail",    [&](size_t, size_t) { return -9.0f + 0.5f*nd(rng); } },
    };
    const std::vector<size_t> sizes = { 151936, 32768, 4100 };
    const std::vector<int> ks = { 129, 200, 256, 1000, 4100, 9000, 151936, 160000 };
    const std::vector<float> ps = { 1.0f, 0.95f, 0.5f, 1e-6f };

    int fails = 0, cases = 0, engaged_cases = 0;
    for (size_t n : sizes) {
        for (const gen & g : gens) {
            std::vector<llama_token_data> in(n);
            for (size_t i = 0; i < n; ++i) { in[i] = { (llama_token) i, g.f(i, n), 0.0f }; }
            std::vector<std::pair<std::string, std::function<void(llama_sampler *)>>> chains;
            std::vector<bool> must_engage;   // per chain, filled in step with chains
            for (int k : ks) {
                chains.push_back({ "top_k " + std::to_string(k), [k](llama_sampler * c) { llama_sampler_chain_add(c, llama_sampler_init_top_k(k)); } });
                must_engage.push_back(n == 151936 && strcmp(g.name, "normal3") == 0 && (size_t) k*16 <= n);
                must_engage.push_back(false);
                chains.push_back({ "top_k " + std::to_string(k) + " +top_p 0.95 +temp 0.8 +dist", [k](llama_sampler * c) {
                    llama_sampler_chain_add(c, llama_sampler_init_top_k(k));
                    llama_sampler_chain_add(c, llama_sampler_init_top_p(0.95f, 1));
                    llama_sampler_chain_add(c, llama_sampler_init_temp(0.8f));
                    llama_sampler_chain_add(c, llama_sampler_init_dist(42)); } });
            }
            for (float p : ps) {
                for (size_t mk : { (size_t) 1, (size_t) 300 }) {
                    chains.push_back({ "top_p " + std::to_string(p) + " min_keep " + std::to_string(mk) + " +dist", [p, mk](llama_sampler * c) {
                        llama_sampler_chain_add(c, llama_sampler_init_top_p(p, mk));
                        llama_sampler_chain_add(c, llama_sampler_init_dist(7)); } });
                }
                chains.push_back({ "temp 0.6 +top_p " + std::to_string(p) + " +dist", [p](llama_sampler * c) {
                    llama_sampler_chain_add(c, llama_sampler_init_temp(0.6f));
                    llama_sampler_chain_add(c, llama_sampler_init_top_p(p, 1));
                    llama_sampler_chain_add(c, llama_sampler_init_dist(9)); } });
            }
            must_engage.resize(chains.size(), false);
            for (size_t ci = 0; ci < chains.size(); ++ci) {
                const auto & ch = chains[ci];
                const int e0 = g_engaged;
                const result a = run_chain(in, ch.second, false);
                if (g_engaged != e0) {
                    ++fails;
                    printf("FAIL n=%zu input=%s chain=[%s]: ENGAGED logged with the cull off\n", n, g.name, ch.first.c_str());
                }
                const int e1 = g_engaged;
                const result b = run_chain(in, ch.second, true);
                const bool eng = g_engaged != e1;
                engaged_cases += eng;
                if (must_engage[ci] && !eng) {
                    ++fails;
                    printf("FAIL n=%zu input=%s chain=[%s]: the cull did not engage where it must\n", n, g.name, ch.first.c_str());
                }
                const bool same = a.data.size() == b.data.size() && a.sorted == b.sorted && a.selected == b.selected &&
                                  (a.data.empty() || memcmp(a.data.data(), b.data.data(), a.data.size()*sizeof(llama_token_data)) == 0);
                ++cases;
                if (!same) {
                    ++fails;
                    printf("FAIL n=%zu input=%s chain=[%s]: size %zu vs %zu, selected %lld vs %lld\n", n, g.name, ch.first.c_str(),
                           a.data.size(), b.data.size(), (long long) a.selected, (long long) b.selected);
                }
            }
        }
    }
    printf("presort cull on == off: %d cases, %d failures; cull engaged in %d of %d cases\n", cases, fails, engaged_cases, cases);
    if (!engaged_cases) { printf("FAIL: the cull never engaged, the test proves nothing\n"); }
    const bool ok = fails == 0 && engaged_cases > 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
