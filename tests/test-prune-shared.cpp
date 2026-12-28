// Layers without a cache of their own (Gemma 4 E-series) take the output rows of a batch only. Two checks:
//  masks: every token of a prompt batch is an output, one-bit prompt masks against F16 masks (LLAMA_KQ_MASK_PROMPT_BITS=0)
//  rows:  some tokens are outputs; the output rows only (LLAMA_PRUNE_SHARED=2) against every row in every layer (0), 1 to 4 sequences with different
//         numbers of outputs (none at all, too), streams apart and unified. Kernels for few and for many rows round differently, so the same with the
//         output rows repeated up to the rows of the batch (3), where the kernels see the same shapes as with 0: nothing may be left there
// LLAMA_TEST_PRUNE_IDS=<file of int32 token ids>: text for a trained model, judged by the KL of each position instead of the logits
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static std::atomic<int> g_bits{0};
static std::atomic<int> g_pruned{0};

struct row { llama_token token; llama_pos pos; int seq; bool out; };

using logits_map = std::map<int, std::vector<float>>;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static bool run(llama_context * ctx, const std::vector<row> & rows, const bool all, logits_map & logits, const int n_vocab) {
    llama_batch batch = llama_batch_init((int32_t) rows.size(), 0, 1);
    for (const auto & r : rows) {
        common_batch_add(batch, r.token, r.pos, { r.seq }, all || r.out);
    }
    bool ok = llama_decode(ctx, batch) == 0;
    for (int i = 0; ok && i < (int) rows.size(); ++i) {
        if (rows[i].out) {
            const float * l = llama_get_logits_ith(ctx, i);
            ok = l != nullptr;
            if (ok) {
                logits[i].assign(l, l + n_vocab);
            }
        }
    }
    llama_batch_free(batch);
    return ok;
}

struct comparison {
    double kl_sum = 0.0, kl_max = 0.0, rel_max = 0.0;
    int    n = 0, n_top = 0, n_same = 0;

    void add(const std::vector<float> & w, const std::vector<float> & h) {
        const size_t n_vocab = w.size();
        const double mw = *std::max_element(w.begin(), w.end());
        const double mh = *std::max_element(h.begin(), h.end());
        double sw = 0.0, sh = 0.0, d = 0.0, m = 0.0;
        for (size_t v = 0; v < n_vocab; ++v) {
            sw += std::exp(w[v] - mw);
            sh += std::exp(h[v] - mh);
            d = std::max(d, std::isfinite(h[v]) && std::isfinite(w[v]) ? (double) std::fabs(h[v] - w[v]) : 1e30);
            m = std::max(m, (double) std::fabs(w[v]));
        }
        double kl = 0.0;
        for (size_t v = 0; v < n_vocab; ++v) {
            const double lw = w[v] - mw - std::log(sw);
            kl += std::exp(lw)*(lw - (h[v] - mh - std::log(sh)));
        }
        kl = std::isfinite(kl) ? std::max(kl, 0.0) : 1e30;
        kl_sum += kl;
        kl_max  = std::max(kl_max, kl);
        rel_max = std::max(rel_max, d/std::max(m, 1e-9));
        n_same += w == h;
        n_top  += std::max_element(h.begin(), h.end()) - h.begin() == std::max_element(w.begin(), w.end()) - w.begin();
        ++n;
    }
};

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_log_set([](ggml_log_level, const char * text, void *) {
        g_bits   += strstr(text, "[KQ_MASK_BITS]") != nullptr;
        g_pruned += strstr(text, "[PRUNE_SHARED]") != nullptr;
        fputs(text, stderr);
    }, nullptr);

    llama_backend_init();
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), common_model_params_to_llama(params)));
    if (!model) {
        fprintf(stderr, "no model\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    std::vector<llama_token> ids;
    if (const char * path = getenv("LLAMA_TEST_PRUNE_IDS"); path && *path) {
        std::ifstream f(path, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        ids.resize(bytes.size()/sizeof(llama_token));
        memcpy(ids.data(), bytes.data(), ids.size()*sizeof(llama_token));
        if (ids.size() < 8192) {
            fprintf(stderr, "%s: fewer than 8192 ids\n", path);
            return 1;
        }
    }

    int      bad = 0;
    uint32_t rng = 1;
    const auto next = [&](const uint32_t n) { rng = rng*1664525u + 1013904223u; return (rng >> 8) % n; };
    const auto token = [&](const int seq, const int pos) { return ids.empty() ? (llama_token) next((uint32_t) n_vocab) : ids[seq*2048 + pos]; };

    // limit 0: the same kernels on both sides
    const auto report = [&](const std::string & what, const bool ok, const comparison & c, const double limit) {
        const bool good = ok && c.n > 0 && (limit == 0.0 ? c.rel_max <= 1e-5 && c.n_top == c.n :
            ids.empty() ? c.rel_max <= limit : c.kl_sum/c.n <= 1e-4 && c.kl_max <= 1e-2);
        bad += !good;
        printf("%s: %s: %d output rows, KL mean %.6f max %.6f, largest relative logit difference %.7f (limit %.7f), same top token in %d, same bits in %d\n",
                good ? "ok  " : "FAIL", what.c_str(), c.n, c.kl_sum/std::max(c.n, 1), c.kl_max, c.rel_max, std::max(limit, 1e-5), c.n_top, c.n_same);
        fflush(stdout);
    };
    const auto make_ctx = [&](const int n_seq, const bool unified, const uint32_t n_ubatch) {
        auto cp = common_context_params_to_llama(params);
        cp.n_seq_max  = n_seq;
        cp.kv_unified = unified;
        cp.n_ctx      = 1024*n_seq;
        cp.n_batch    = 2048;
        cp.n_ubatch   = n_ubatch;
        return llama_context_ptr(llama_init_from_model(model.get(), cp));
    };

    for (const int n : { 65, 200, 500 }) {
        std::vector<row> rows;
        for (int i = 0; i < n; ++i) {
            rows.push_back({ token(0, i), i, 0, true });
        }
        logits_map got[2];
        bool ok = true;
        for (const int bits : { 0, 1 }) {
            set_env("LLAMA_KQ_MASK_PROMPT_BITS", bits ? "1" : "0");
            auto ctx = make_ctx(1, false, 512);
            ok = ok && ctx && run(ctx.get(), rows, true, got[bits], n_vocab);
        }
        comparison c;
        for (int i = 0; ok && i < n; ++i) {
            c.add(got[0].at(i), got[1].at(i));
        }
        report("one-bit masks against F16 masks, " + std::to_string(n) + " rows in a batch", ok, c, 0.0);
    }
    if (g_bits == 0 && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr) {
        printf("FAIL: no batch had one-bit masks\n");
        ++bad;
    }

    for (const int kind : { 1, 2, 3, 4, -2, -4 }) { // below zero: one stream for all sequences
        const int n_seq = std::abs(kind);
        for (const uint32_t n_ubatch : { 512u, 96u }) {
            // every row in every layer, the output rows, the output rows repeated, and every row again in batches of 24 and of 8 rows
            llama_context_ptr ctx[5];
            bool ok = true;
            for (int k = 0; k < 5; ++k) {
                set_env("LLAMA_PRUNE_SHARED", k == 1 ? "2" : k == 2 ? "3" : "0");
                ctx[k] = make_ctx(n_seq, kind < 0, k < 3 ? n_ubatch : k == 3 ? 24 : 8);
                ok = ok && ctx[k];
            }
            comparison c[5];
            for (int round = 0; ok && round < 6; ++round) {
                // two batches a round, the second behind the first; the last round has more than 64 outputs of each sequence
                std::vector<row> part[2];
                std::vector<llama_pos> pos(n_seq, 0);
                for (auto & p : part) {
                    for (int s = 0; s < n_seq; ++s) {
                        const uint32_t n    = round == 5 ? 200 : round == 2 ? 100 : 2 + next(&p == &part[1] ? 40 : 220);
                        const uint32_t last = round % 2 ? next(4) : 1;
                        for (uint32_t i = 0; i < n; ++i) {
                            const llama_token t = token(s, pos[s]);
                            p.push_back({ t, pos[s]++, s, i + last >= n || (round >= 3 && next(round == 5 ? 2 : 50) == 0) });
                        }
                    }
                }
                logits_map got[5];
                for (int b = 0; ok && b < 2; ++b) {
                    for (int k = 0; k < 5; ++k) {
                        if (b == 0) {
                            llama_memory_clear(llama_get_memory(ctx[k].get()), true);
                        }
                        ok = ok && run(ctx[k].get(), part[b], false, got[k], n_vocab);
                    }
                    for (const auto & [i, w] : got[0]) {
                        for (int k = 1; ok && k < 5; ++k) {
                            c[k].add(w, got[k].at(i));
                        }
                    }
                    for (auto & g : got) {
                        g.clear();
                    }
                }
            }
            const std::string what = std::to_string(n_seq) + " sequences" + (kind < 0 ? " in one stream" : "") + ", n_ubatch " + std::to_string(n_ubatch);
            report(what + ", output rows repeated against all rows", ok, c[2], 0.0);
            // fewer rows run on other kernels, and these round differently: the difference may be as large as that of other batch widths with nothing
            // left out. Twice, as both are the largest of some hundred rows; never above 0.005
            const double width = std::max(c[3].rel_max, c[4].rel_max);
            report(what + ", output rows against all rows", ok, c[1], std::min(std::max(2*width, 1e-3), 5e-3));
        }
    }
    if (g_pruned < 2) { // a line for one stream and one for several
        printf("FAIL: no batch took the output rows only\n");
        ++bad;
    }
    printf("%s\n", bad ? "FAILED" : "all checks passed");
    return bad ? 1 : 0;
}
