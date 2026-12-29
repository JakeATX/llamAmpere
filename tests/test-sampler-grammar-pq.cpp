// fork GRAMPQ: p/q draft verification under a grammar follows the law of plain (non-speculative) grammar sampling.
// Default run: LLAMA_SPEC_PQ_GRAMMAR unset. "off": LLAMA_SPEC_PQ_GRAMMAR=0, the id-match fallback (same law). CPU only, no model file.
#ifdef NDEBUG
#define TEST_RELEASE_LIB 1
#undef NDEBUG
#else
#define TEST_RELEASE_LIB 0
#endif

#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "sampling.h"
#include "spec-tree1seq.h"
#include "spec-xtree.h"
#include "../src/llama-arch.h"
#include "test-kv-writer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static const uint32_t    N_VOCAB = 32;
static const llama_token A = 0, B = 1, C = 2, D = 3, CD = 29, EOS = 31;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

static void init_zero_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<uint8_t> zeros(ggml_nbytes(tensor), 0);
    ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
}

static llama_model * make_model() {
    gguf_context * meta = gguf_init_empty();
    test_kv_writer ms(LLM_ARCH_LLAMA, meta);
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  N_VOCAB);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(64));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    // single letters "a", "b", ...; the rwkv tokenizer needs no merges, the grammar needs real pieces
    std::vector<std::string> tokens(N_VOCAB);
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        tokens[i] = std::string(1, (char) ((i < 26 ? 'a' : 'A' - 26) + i));
    }
    tokens[CD]  = "cd";
    tokens[30]  = "\\n";
    tokens[EOS] = "<eos>";
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "rwkv");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, uint32_t(EOS));
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_init_from_user(meta, init_zero_tensor, nullptr, mp);
    gguf_free(meta);
    return model;
}

// the same row law at every position
static void set_probs(llama_context * ctx, const std::vector<std::pair<llama_token, double>> & probs) {
    for (int row = 0; row < 4; ++row) {
        float * logits = llama_get_logits_ith(ctx, row);
        std::fill(logits, logits + N_VOCAB, -50.0f);
        for (const auto & [id, p] : probs) { logits[id] = (float) std::log(p); }
    }
}

// every row: p(a) = 0.4, p(d) = 0.3, p(b) = 0.2, p(c) = 0.1
static void set_logits(llama_context * ctx) {
    set_probs(ctx, { { A, 0.4 }, { D, 0.3 }, { B, 0.2 }, { C, 0.1 } });
}

static common_params_sampling make_params(const char * grammar) {
    common_params_sampling sp;
    sp.seed       = 4242;
    sp.temp       = 1.0f;
    sp.top_k      = 3;
    sp.top_p      = 1.0f;
    sp.min_p      = 0.0f;
    sp.spec_lossy = false;
    sp.grammar    = common_grammar(COMMON_GRAMMAR_TYPE_USER, grammar);
    return sp;
}

static void check_law(const char * name, const std::vector<int> & counts, int n) {
    // chain law {a 4/9, d 3/9, b 2/9} with d resampled from the grammar-first law {a 4/7, b 2/7, c 1/7}
    const double law[] = { 4.0/9 + 4.0/21, 2.0/9 + 2.0/21, 1.0/21, 0.0 };
    for (int k = 0; k < 4; ++k) {
        const double f = (double) counts[k] / n;
        printf("  %s token %d: %.4f (law %.4f)\n", name, k, f, law[k]);
        assert(std::abs(f - law[k]) < 0.008);
    }
    assert(counts[D] == 0);
}

static void test_law(llama_model * model, llama_context * ctx, bool on) {
    const std::vector<llama_token_data> q = { { A, 0.0f, 0.7f }, { B, 0.0f, 0.05f }, { C, 0.0f, 0.05f }, { D, 0.0f, 0.2f } };
    const int n = 100000;
    std::mt19937 rng(7);
    std::discrete_distribution<int> draw_q({ 0.7, 0.05, 0.05, 0.2 });

    auto sp = make_params("root ::= [a-c]*");
    common_sampler * plain = common_sampler_init(model, sp);
    common_sampler * spec  = common_sampler_init(model, sp);
    sp.spec_lossy    = true;
    sp.spec_mb_kappa = 3.0f;
    common_sampler * lossy = common_sampler_init(model, sp);
    assert(common_sampler_pq_supported(spec) == on && common_sampler_pq_supported(lossy) == on);
    double u[3];
    assert(!common_sampler_peek_pq_draws(spec, u, 3) && !common_sampler_peek_pq_draws(lossy, u, 3));

    set_logits(ctx);
    std::vector<int> n_plain(N_VOCAB), n_spec(N_VOCAB);
    for (int i = 0; i < n; ++i) {
        const llama_token x = common_sampler_sample(plain, ctx, 0);
        common_sampler_accept(plain, x, true);
        n_plain[x]++;

        const llama_tokens draft = { draw_q(rng), draw_q(rng) };
        const auto out = common_sampler_sample_and_accept_n_pq(spec, ctx, { 0, 1, 2 }, draft, { q, q });
        n_spec[out[0]]++;
        for (size_t j = 0; j < out.size(); ++j) {
            assert(out[j] == A || out[j] == B || out[j] == C);
            assert(j + 1 == out.size() || out[j] == draft[j]);
        }
        if (i < 10000) {
            for (const llama_token t : common_sampler_sample_and_accept_n_pq(lossy, ctx, { 0, 1, 2 }, draft, { q, q })) {
                assert(t == A || t == B || t == C);
            }
        }
    }
    check_law("plain", n_plain, n);
    check_law("spec ", n_spec,  n);
    assert(on ? common_sampler_get_pq_stats(spec).n_pos >= (size_t) n : common_sampler_get_pq_stats(spec).n_pos == 0);
    assert(on ? common_sampler_get_pq_stats(lossy).n_pos > 0          : common_sampler_get_pq_stats(lossy).n_pos == 0);
    assert(common_sampler_get_pq_stats(lossy).n_lossy == 0); // no mode bias under a grammar

    // clone and copy replay the same decisions
    common_sampler * clone  = common_sampler_clone(spec);
    common_sampler * copied = common_sampler_init(model, sp);
    common_sampler_copy(spec, copied);
    for (int i = 0; i < 256; ++i) {
        const llama_tokens draft = { draw_q(rng), draw_q(rng) };
        const auto out = common_sampler_sample_and_accept_n_pq(spec, ctx, { 0, 1, 2 }, draft, { q, q });
        assert(common_sampler_sample_and_accept_n_pq(clone,  ctx, { 0, 1, 2 }, draft, { q, q }) == out);
        assert(common_sampler_sample_and_accept_n_pq(copied, ctx, { 0, 1, 2 }, draft, { q, q }) == out);
    }
    for (auto * s : { plain, spec, lossy, clone, copied }) { common_sampler_free(s); }
}

typedef std::vector<double> dist; // indexed by token id

static dist top_k_law(const std::vector<std::pair<llama_token, double>> & probs, size_t top_k, llama_token n_valid) {
    auto v = probs;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const auto & e) { return e.first >= n_valid; }), v.end());
    std::stable_sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
    v.resize(std::min(v.size(), top_k));
    dist   out(N_VOCAB, 0.0);
    double sum = 0.0;
    for (const auto & e : v) { sum += e.second; }
    for (const auto & e : v) { out[e.first] = e.second/sum; }
    return out;
}

struct fit { double chi2 = 0.0, max_z = 0.0, tv = 0.0; };

// counts against an exact law; a token outside the law must never appear
static fit check_fit(const std::vector<int> & counts, const dist & law) {
    fit    f;
    double n = 0.0;
    for (const int c : counts) { n += c; }
    for (uint32_t t = 0; t < N_VOCAB; ++t) {
        if (law[t] <= 0.0) {
            assert(counts[t] == 0);
            continue;
        }
        f.tv += 0.5*std::abs(counts[t]/n - law[t]);
        const double e = n*law[t];
        if (e >= 10.0) {
            f.chi2 += (counts[t] - e)*(counts[t] - e)/e;
            f.max_z = std::max(f.max_z, std::abs(counts[t] - e)/std::sqrt(e*(1.0 - law[t]) + 1e-9));
        }
    }
    // at most 6 cells: chi2 > 35 has p < 1e-5
    if (!(f.chi2 < 35.0) || !(f.max_z < 5.0)) {
        for (uint32_t t = 0; t < N_VOCAB; ++t) {
            if (law[t] > 0.0) { printf("  token %u: %.5f (law %.5f)\n", t, counts[t]/n, law[t]); }
        }
        printf("  chi2 %.1f max |z| %.2f\n", f.chi2, f.max_z);
    }
    assert(f.chi2 < 35.0 && f.max_z < 5.0);
    return f;
}

static bool within_5_sigma(double count, double n, double p) {
    return std::abs(count - n*p) <= 5.0*std::sqrt(n*p*(1.0 - p)) + 1.0;
}

static llama_token draw(std::mt19937 & rng, const dist & q) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    llama_token last = LLAMA_TOKEN_NULL;
    for (uint32_t t = 0; t < N_VOCAB; ++t) {
        if (q[t] > 0.0) {
            last = (llama_token) t;
            u -= q[t];
            if (u < 0.0) { break; }
        }
    }
    return last;
}

static std::vector<llama_token_data> to_q(const dist & q) {
    std::vector<llama_token_data> out;
    for (uint32_t t = 0; t < N_VOCAB; ++t) {
        if (q[t] > 0.0) { out.push_back({ (llama_token) t, 0.0f, (float) q[t] }); }
    }
    return out;
}

// top-k 4 over { a, b valid; i, j refused }; c, d, e are valid but only the grammar-first law reaches them.
// V = mass of the chain's law the grammar accepts. Every sampler has the mode bias on (kappa 3): it must not act.
static void test_law_matrix(llama_model * model, llama_context * ctx, bool on) {
    const llama_token E = 4, I = 8, J = 9;
    struct row_def { double v; std::vector<std::pair<llama_token, double>> probs; };
    const std::vector<row_def> rows = {
        { 0.99, { { A, 0.60 }, { B, 0.39 }, { I, 0.006 }, { J, 0.004 }, { C, 0.0039 }, { D, 0.0038 }, { E, 0.0037 } } },
        { 0.90, { { A, 0.60 }, { B, 0.30 }, { I, 0.06 },  { J, 0.04 },  { C, 0.039 },  { D, 0.038 },  { E, 0.037 }  } },
        { 0.50, { { A, 0.30 }, { B, 0.20 }, { I, 0.30 },  { J, 0.20 },  { C, 0.19 },   { D, 0.18 },   { E, 0.17 }   } },
        { 0.10, { { A, 0.06 }, { B, 0.04 }, { I, 0.50 },  { J, 0.40 },  { C, 0.039 },  { D, 0.038 },  { E, 0.037 }  } },
    };
    const std::vector<std::pair<const char *, std::vector<std::pair<llama_token, double>>>> qs = {
        { "q valid",         { { A, 0.8 }, { B, 0.2 } } },
        { "q refused",       { { I, 0.5 }, { J, 0.3 }, { B, 0.2 } } },
        { "q grammar-first", { { C, 0.4 }, { D, 0.4 }, { A, 0.2 } } },
        { "q mixed",         { { A, 0.1 }, { B, 0.3 }, { C, 0.2 }, { E, 0.1 }, { I, 0.2 }, { 20, 0.1 } } },
        { "q = 1 valid",     { { A, 1.0 } } },
        { "q = 1 refused",   { { I, 1.0 } } },
    };
    auto sp = make_params("root ::= [a-e]*");
    sp.top_k         = 4;
    sp.spec_lossy    = true;
    sp.spec_mb_kappa = 3.0f;
    const int n = 100000;
    for (const auto & r : rows) {
        const dist c = top_k_law(r.probs, 4, N_VOCAB), g = top_k_law(r.probs, 4, E + 1);
        dist   law(N_VOCAB, 0.0), cv(N_VOCAB, 0.0);
        double v = 0.0;
        for (llama_token t = 0; t <= E; ++t) { cv[t] = c[t]; v += c[t]; }
        for (llama_token t = 0; t <= E; ++t) { law[t] = cv[t] + (1.0 - v)*g[t]; }
        assert(std::abs(v - r.v) < 1e-6);
        set_probs(ctx, r.probs);

        common_sampler * plain = common_sampler_init(model, sp);
        std::vector<int> n_plain(N_VOCAB);
        for (int i = 0; i < n; ++i) { n_plain[common_sampler_sample(plain, ctx, 0)]++; }
        const fit fp = check_fit(n_plain, law);
        printf("  V %.2f plain            max|z| %.2f tv %.4f\n", v, fp.max_z, fp.tv);
        common_sampler_free(plain);

        for (const auto & [name, q_def] : qs) {
            dist q(N_VOCAB, 0.0);
            for (const auto & [t, p] : q_def) { q[t] = p; }
            // step 1 keeps min(cv, q); step 2 (probability 1 - V) keeps min(g, q2)
            double m = 0.0, m2 = 0.0, id_match = 0.0, best = 0.0;
            for (uint32_t t = 0; t < N_VOCAB; ++t) { m += std::min(cv[t], q[t]); id_match += law[t]*q[t]; best += std::min(law[t], q[t]); }
            for (uint32_t t = 0; t < N_VOCAB; ++t) { m2 += std::min(g[t], std::max(0.0, q[t] - cv[t])/(1.0 - m)); }
            const double acc = on ? m + (1.0 - v)*m2 : id_match;

            common_sampler * s = common_sampler_init(model, sp);
            const auto qv = to_q(q);
            std::mt19937 rng(11);
            std::vector<int> first(N_VOCAB), second(N_VOCAB); // second: given that the first draft token was kept
            int n_acc = 0;
            for (int i = 0; i < n; ++i) {
                const llama_tokens draft = { draw(rng, q), draw(rng, q) };
                const auto out = common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1, 2 }, draft, { qv, qv });
                first[out[0]]++;
                n_acc += out[0] == draft[0];
                if (out.size() > 1) { second[out[1]]++; }
                assert(common_sampler_get_first_rescue(s) == -1);
            }
            const fit f1 = check_fit(first, law);
            if (n_acc > 1000) { check_fit(second, law); }
            assert(within_5_sigma(n_acc, n, acc) && acc <= best + 1e-9);
            const auto & st = common_sampler_get_pq_stats(s);
            assert(st.n_lossy == 0 && st.n_mb_weighted == 0);
            assert(st.n_pos == st.n_match + st.n_extra + st.n_rej);
            if (on) {
                assert(st.n_grammar_pos == st.n_pos && st.n_pos == (size_t) (n + n_acc));
                assert(within_5_sigma((double) st.n_grammar_full, (double) st.n_pos, 1.0 - v)); // as often as plain sampling
            }
            printf("  V %.2f %-16s max|z| %.2f tv %.4f accept %.3f (id-match %.3f, bound %.3f) full passes %zu/%zu\n",
                    v, name, f1.max_z, f1.tv, (double) n_acc/n, id_match, best, st.n_grammar_full, st.n_grammar_pos);
            common_sampler_free(s);
        }
    }

    // the same sampler without a grammar does use the mode bias
    sp.grammar = {};
    set_probs(ctx, rows[0].probs);
    common_sampler * s = common_sampler_init(model, sp);
    for (int i = 0; i < 1000; ++i) { common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1 }, { A }, { { { A, 0.0f, 1.0f } } }); }
    assert(common_sampler_get_pq_stats(s).n_lossy > 0);
    common_sampler_free(s);

    // clone and copy replay the same tokens when the full pass runs often
    sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= [a-e]*");
    set_probs(ctx, rows[2].probs);
    dist q(N_VOCAB, 0.0);
    for (const auto & [t, p] : qs[3].second) { q[t] = p; }
    const auto qv = to_q(q);
    std::mt19937 rng(5);
    s = common_sampler_init(model, sp);
    common_sampler * copied = common_sampler_init(model, sp);
    for (int i = 0; i < 500; ++i) {
        common_sampler * clone = common_sampler_clone(s);
        common_sampler_copy(s, copied);
        const llama_tokens draft = { draw(rng, q), draw(rng, q) };
        const auto out = common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1, 2 }, draft, { qv, qv });
        assert(common_sampler_sample_and_accept_n_pq(clone,  ctx, { 0, 1, 2 }, draft, { qv, qv }) == out);
        assert(common_sampler_sample_and_accept_n_pq(copied, ctx, { 0, 1, 2 }, draft, { qv, qv }) == out);
        common_sampler_free(clone);
    }
    common_sampler_free(s);
    common_sampler_free(copied);
}

// a wide top-k almost always holds a refused token with next to no mass: no full pass for it
static void test_full_pass_count(llama_model * model, llama_context * ctx, bool on) {
    std::vector<std::pair<llama_token, double>> probs = { { A, 0.7 }, { B, 0.299 } };
    for (llama_token t = 5; t < 25; ++t) { probs.push_back({ t, 0.001/20 }); }
    set_probs(ctx, probs);
    auto sp = make_params("root ::= [a-e]*");
    sp.top_k      = 20;
    sp.spec_lossy = true;
    common_sampler * s = common_sampler_init(model, sp);
    const std::vector<llama_token_data> q = { { A, 0.0f, 0.5f }, { B, 0.0f, 0.5f } };
    std::mt19937 rng(3);
    for (int i = 0; i < 20000; ++i) {
        common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1 }, { (llama_token) (rng() & 1) }, { q });
    }
    const auto & st = common_sampler_get_pq_stats(s);
    printf("  0.1%% refused mass in every row: full passes %zu/%zu\n", st.n_grammar_full, st.n_grammar_pos);
    assert(!on || (st.n_grammar_pos == 20000 && st.n_grammar_full < 100));
    common_sampler_free(s);
}

// common_sampler_grammar_draft appends "cd" (q = 1) after "a" or "b". It is not the only valid token there: "c" is too.
// "cd" is the likelier one, so a mode-biased accept would shift its frequency.
static void test_forced_tokens(llama_model * model, llama_context * ctx, bool on) {
    set_probs(ctx, { { A, 0.35 }, { B, 0.15 }, { C, 0.12 }, { CD, 0.3 }, { D, 0.08 } });
    auto sp = make_params("root ::= ([ab] \"cd\")*");
    sp.top_k         = 5;
    sp.spec_lossy    = true;
    sp.spec_mb_kappa = 3.0f;
    common_sampler * s = common_sampler_init(model, sp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    common_grammar_draft_vocab_ptr cache;
    dist q(N_VOCAB, 0.0);
    q[A] = 0.6; q[B] = 0.4;
    const auto qv = to_q(q);
    std::mt19937 rng(9);
    std::vector<int> first(N_VOCAB), forced(N_VOCAB);
    int n_forced = 0;
    for (int i = 0; i < 100000; ++i) {
        llama_tokens draft = { draw(rng, q) };
        std::vector<std::vector<llama_token_data>> dq = { qv };
        n_forced += common_sampler_grammar_draft(s, vocab, draft, dq, 2, cache).n_forced;
        assert(draft.size() == 2 && draft[1] == CD && dq[1].size() == 1 && dq[1][0].p == 1.0f);
        const auto out = common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1, 2 }, draft, dq);
        first[out[0]]++;
        if (out.size() > 1) { forced[out[1]]++; }
        size_t len = 0;
        for (const llama_token t : out) { len += t == CD ? 2 : 1; }
        while (len % 3 != 0) { // back to the start of the pattern
            const llama_token t = common_sampler_sample(s, ctx, 0);
            common_sampler_accept(s, t, true);
            len += t == CD ? 2 : 1;
        }
    }
    dist law1(N_VOCAB, 0.0), law2(N_VOCAB, 0.0);
    law1[A] = 0.7;       law1[B]  = 0.3;       // c restricted to { a, b }, the rest from g = { 0.7, 0.3 }
    law2[C] = 0.12/0.42; law2[CD] = 0.30/0.42; // c restricted to { c, cd }, the rest from g in the same ratio
    const fit f1 = check_fit(first, law1), f2 = check_fit(forced, law2);
    const auto & st = common_sampler_get_pq_stats(s);
    assert(n_forced == 100000 && st.n_lossy == 0 && st.n_mb_weighted == 0);
    assert(on ? st.n_grammar_pos > 100000 : st.n_pos == 0);
    printf("  grammar-forced tokens: drafted max|z| %.2f, forced max|z| %.2f, mode-biased %zu\n", f1.max_z, f2.max_z, st.n_lossy);
    common_sampler_free(s);
}

// common_sampler_grammar_draft on drafts with a refused token at any position: the law of every position stays that of plain
// sampling. Dropping the refused token would give a = 0.75 instead of 0.5 from the second position on.
static void test_refused_in_draft(llama_model * model, llama_context * ctx, bool on) {
    set_probs(ctx, { { A, 0.5 }, { B, 0.5 } });
    auto sp = make_params("root ::= [a-c]*");
    sp.top_k = 2;
    dist law(N_VOCAB, 0.0), q(N_VOCAB, 0.0);
    law[A] = law[B] = 0.5;
    q[A]   = q[D]   = 0.5;
    const auto qv = to_q(q);
    common_sampler * s = common_sampler_init(model, sp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    common_grammar_draft_vocab_ptr cache;
    std::mt19937 rng(13);
    std::vector<int> counts[4];
    for (auto & c : counts) { c.resize(N_VOCAB); }
    int n_refused[3] = {};
    for (int i = 0; i < 200000; ++i) {
        const llama_tokens drawn = { draw(rng, q), draw(rng, q), draw(rng, q) };
        const size_t       bad   = std::find(drawn.begin(), drawn.end(), D) - drawn.begin();
        const size_t       keep  = std::min<size_t>(3, bad + 1);

        llama_tokens draft = drawn;
        std::vector<std::vector<llama_token_data>> dq = { qv, qv, qv };
        const auto gs = common_sampler_grammar_draft(s, vocab, draft, dq, 3, cache);
        assert(draft == llama_tokens(drawn.begin(), drawn.begin() + keep));
        assert(dq.size() == keep && dq.back().size() == qv.size());
        assert(gs.n_cut == (int) (3 - keep) && gs.n_forced == 0);
        if (bad < 3) { n_refused[bad]++; }

        // without q the check is id-match: the refused token goes, unless it is the only one
        llama_tokens d2 = drawn;
        std::vector<std::vector<llama_token_data>> none;
        common_sampler_grammar_draft(s, vocab, d2, none, 3, cache);
        assert(d2.size() == std::max<size_t>(1, bad) && none.empty());

        std::vector<int> idxs(draft.size() + 1);
        for (size_t j = 0; j < idxs.size(); ++j) { idxs[j] = (int) j; }
        const auto out = common_sampler_sample_and_accept_n_pq(s, ctx, idxs, draft, dq);
        for (size_t j = 0; j < out.size(); ++j) { counts[j][out[j]]++; }
    }
    assert(n_refused[1] > 1000 && n_refused[2] > 1000);
    for (int j = 0; j < 4; ++j) {
        const fit f = check_fit(counts[j], law);
        printf("  refused token in the draft, position %d: max|z| %.2f\n", j + 1, f.max_z);
    }
    assert(on == (common_sampler_get_pq_stats(s).n_grammar_pos > 0));
    common_sampler_free(s);
}

// a lazy (tool-call) grammar: exact verification before the trigger, where nothing is refused, and after it
static void test_lazy(llama_model * model, llama_context * ctx, bool on) {
    const std::vector<std::pair<llama_token, double>> probs = { { A, 0.4 }, { B, 0.3 }, { 8, 0.2 }, { 9, 0.1 } };
    set_probs(ctx, probs);
    auto sp = make_params("root ::= \"z\" [a-e]*");
    sp.top_k            = 4;
    sp.spec_lossy       = true;
    sp.spec_mb_kappa    = 3.0f;
    sp.grammar_lazy     = true;
    sp.grammar_triggers = { { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "z", LLAMA_TOKEN_NULL } };
    const std::vector<llama_token_data> q = { { A, 0.0f, 0.8f }, { 8, 0.0f, 0.2f } };
    std::mt19937 rng(17);
    for (const bool triggered : { false, true }) {
        std::vector<int> counts(N_VOCAB);
        size_t n_full = 0;
        for (int block = 0; block < 500; ++block) { // short replies: the trigger search rereads the whole reply
            sp.seed = 1000 + block;
            common_sampler * s = common_sampler_init(model, sp);
            if (triggered) { common_sampler_accept(s, 25, true); } // "z"
            for (int i = 0; i < 200; ++i) {
                counts[common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1 }, { rng() % 5 ? A : 8 }, { q })[0]]++;
            }
            const auto & st = common_sampler_get_pq_stats(s);
            assert(st.n_lossy == 0 && st.n_mb_weighted == 0);
            n_full += st.n_grammar_full;
            common_sampler_free(s);
        }
        // after the trigger: { a, b } with the refused mass in the same ratio
        const fit f = check_fit(counts, top_k_law(probs, 4, triggered ? 5 : N_VOCAB));
        assert((n_full > 0) == (on && triggered));
        printf("  lazy grammar, %s trigger: max|z| %.2f\n", triggered ? "after" : "before", f.max_z);
    }
}

// both tree verify paths follow the same law, without mode bias
static void test_tree(llama_model * model, llama_context * ctx) {
    const llama_token I = 8, J = 9;
    const std::vector<std::pair<llama_token, double>> probs = { { A, 0.30 }, { B, 0.20 }, { I, 0.30 }, { J, 0.20 }, { C, 0.19 }, { D, 0.18 } };
    set_probs(ctx, probs);
    auto sp = make_params("root ::= [a-d]*");
    sp.top_k         = 4;
    sp.spec_lossy    = true;
    sp.spec_mb_kappa = 3.0f;
    const dist c = top_k_law(probs, 4, N_VOCAB), g = top_k_law(probs, 4, D + 1);
    dist law(N_VOCAB, 0.0), q(N_VOCAB, 0.0);
    for (llama_token t = 0; t <= D; ++t) { law[t] = c[t] + 0.5*g[t]; }
    q[A] = 0.1; q[B] = 0.4; q[C] = 0.2; q[I] = 0.3;
    const auto qv = to_q(q);
    common_sampler * tree = common_sampler_init(model, sp);
    common_sampler * col  = common_sampler_init(model, sp);
    std::mt19937 rng(21), rng_leaf(22);
    std::vector<int> n_tree(N_VOCAB), n_col(N_VOCAB);
    int n_leaf = 0;
    for (int i = 0; i < 100000; ++i) {
        const llama_tokens draft = { draw(rng, q) };
        const auto plan = common_q4s_tree_build(A, draft, { qv }, 1, 3, rng_leaf);
        assert(plan.n_leaves == 1);
        const auto r = common_sampler_sample_and_accept_tree_pq(tree, ctx, 0, draft, { qv }, plan);
        n_tree[r.tokens[0]]++;
        n_leaf += r.leaf_won;

        const std::vector<llama_token> alt = { A, B };
        n_col[common_sampler_sample_verify_col(col, ctx, 0, &qv, draft[0], {}, nullptr, &alt, /*mb_strict=*/1)]++;
    }
    const fit ft = check_fit(n_tree, law), fc = check_fit(n_col, law);
    assert(n_leaf > 0);
    assert(common_sampler_get_pq_stats(tree).n_lossy == 0 && common_sampler_get_pq_stats(col).n_lossy == 0);
    printf("  tree max|z| %.2f, column max|z| %.2f\n", ft.max_z, fc.max_z);
    common_sampler_free(tree);
    common_sampler_free(col);
}

// LLAMA_SPEC_XTREE_MB=1: a tree column accepts its drawn child by the chain's mode-biased rule. (1) at one node, with other
// children beside the drawn one, the emitted token follows the law of the chain's rule and the chain itself does too;
// (2) a tree without branches gives the chain's tokens, counters and first rescue, seed by seed.
static void test_tree_chain_rule(llama_model * model, llama_context * ctx) {
    const llama_token E = 4;
    const std::vector<std::vector<std::pair<llama_token, double>>> rows = {
        { { A, 0.40 }, { B, 0.30 }, { C, 0.20 }, { D, 0.10 } },
        { { A, 0.15 }, { B, 0.25 }, { C, 0.35 }, { D, 0.25 } },
        { { A, 0.25 }, { B, 0.05 }, { C, 0.30 }, { E, 0.40 } },
        { { B, 0.50 }, { D, 0.30 }, { E, 0.20 } },
    };
    for (int r = 0; r < 4; ++r) {
        float * logits = llama_get_logits_ith(ctx, r);
        std::fill(logits, logits + N_VOCAB, -50.0f);
        for (const auto & [id, p] : rows[r]) { logits[id] = (float) std::log(p); }
    }
    std::vector<std::vector<llama_token_data>> qs;
    std::vector<dist> qd;
    for (const auto & def : std::vector<std::vector<std::pair<llama_token, double>>>{
            { { A, 0.10 }, { B, 0.50 }, { C, 0.35 }, { D, 0.05 } }, { { A, 0.40 }, { C, 0.20 }, { D, 0.40 } }, { { B, 0.45 }, { C, 0.45 }, { E, 0.10 } } }) {
        dist q(N_VOCAB, 0.0);
        for (const auto & [t, p] : def) { q[t] = p; }
        qd.push_back(q);
        qs.push_back(to_q(q));
    }
    auto sp = make_params("");
    sp.grammar = {};
    sp.top_k   = 4;

    // a tree of the drawn chain and, at the first node, the children in extra
    const auto tree_of = [&](const llama_tokens & draft, const llama_tokens & extra) {
        common_spec_xtree xt;
        const auto add = [&](llama_token t, int32_t parent, int32_t depth) {
            xt.tree.tok.push_back(t); xt.tree.parent.push_back(parent); xt.tree.depth.push_back(depth);
            xt.drawn.push_back(-1); xt.q.push_back({}); xt.kind.push_back(XTREE_FIXED);
        };
        add(A, -1, 0);
        for (size_t i = 0; i < draft.size(); ++i) {
            add(draft[i], (int32_t) i, (int32_t) i + 1);
            xt.drawn[i] = (int32_t) i + 1;
            xt.q[i]     = qs[i];
        }
        for (const llama_token t : extra) {
            if (draft.empty() || t != draft[0]) { add(t, 0, 1); }
        }
        xt.chain = draft;
        return xt;
    };
    // the server's walk; the row of a column is its depth
    const auto walk = [&](common_sampler * s, const common_spec_xtree & xt, llama_token stop_tok, int strict, bool chain_rule) {
        common_sampler_mb_walk mb;
        mb.n_draft = xt.chain.size();
        size_t n = 0;
        const auto is_stop = [&](llama_token t) { return t == stop_tok; };
        return common_spec_xtree_walk(xt, [&](int32_t col, const std::vector<llama_token_data> * q, llama_token d) {
            mb.pos = n++;
            std::vector<llama_token> alt;
            for (size_t c = 0; c < xt.size(); ++c) { if (xt.tree.parent[c] == col) { alt.push_back(xt.tree.tok[c]); } }
            return common_sampler_sample_verify_col(s, ctx, xt.tree.depth[col], q, d, is_stop, nullptr, &alt, strict, chain_rule ? &mb : nullptr);
        }, is_stop);
    };

    struct cfg { const char * name; bool lossy; float kappa, alpha; bool pos_weight, no_consec; llama_token stop; };
    const cfg cfgs[] = {
        { "kappa 3 (default)", true,  3.0f, 1.0f, false, false, LLAMA_TOKEN_NULL },
        { "kappa 3, stop on c", true, 3.0f, 1.0f, false, false, C },
        { "kappa 3, by position", true, 3.0f, 1.0f, true, false, LLAMA_TOKEN_NULL },
        { "kappa 2.5, alpha 0.7, no two in a row", true, 2.5f, 0.7f, true, true, LLAMA_TOKEN_NULL },
        { "classic", true, 0.0f, 1.0f, false, false, LLAMA_TOKEN_NULL },
        { "exact", false, 3.0f, 1.0f, false, false, LLAMA_TOKEN_NULL },
    };
    for (const auto & c : cfgs) {
        sp.spec_lossy = c.lossy; sp.spec_mb_kappa = c.kappa; sp.spec_mb_alpha = c.alpha;
        sp.spec_mb_pos_weight = c.pos_weight; sp.spec_mb_no_consec = c.no_consec;
        const auto stop_n = [&](llama_token t, const llama_tokens &) { return t == c.stop; };

        // (1) one node: the law of the rule, from its own formula
        dist law(N_VOCAB, 0.0);
        {
            std::vector<llama_token_data> pv;
            for (const auto & [id, p] : rows[0]) { pv.push_back({ id, 0.0f, (float) p }); }
            llama_token_data_array pa = { pv.data(), pv.size(), 0, false };
            common_sampler_mb_params mb;
            mb.kappa = c.kappa; mb.alpha = c.alpha; mb.pos_weight = c.pos_weight; mb.no_consec = c.no_consec;
            mb.kappa = common_sampler_mb_effective_kappa(mb, 0, 1);
            const auto l = common_sampler_pq_mode_distribution(pa, qs[0], [&](llama_token t) { return t == c.stop; }, mb);
            for (size_t k = 0; k < pv.size(); ++k) { law[pv[k].id] = c.lossy ? l[k] : pv[k].p; }
        }
        common_sampler * s1 = common_sampler_init(model, sp), * s2 = common_sampler_init(model, sp);
        std::mt19937 rng(31);
        std::vector<int> n_node(N_VOCAB), n_chain(N_VOCAB);
        for (int i = 0; i < 100000; ++i) {
            const llama_tokens draft = { draw(rng, qd[0]) };
            n_node[walk(s1, tree_of(draft, { A, B, C, E }), c.stop, 0, true).tokens[0]]++;
            n_chain[common_sampler_sample_and_accept_n_pq(s2, ctx, { 0, 1 }, draft, { qs[0] }, false, false, -1, -1, stop_n)[0]]++;
        }
        const fit fn = check_fit(n_node, law), fc = check_fit(n_chain, law);
        assert((common_sampler_get_pq_stats(s1).n_lossy > 0) == c.lossy);
        common_sampler_free(s1); common_sampler_free(s2);

        // (2) no branches: the same tokens and counters as the chain; the other two rules must differ somewhere
        int n_diff_exact = 0, n_diff_strict = 0, n_rescued = 0;
        for (int i = 0; i < 20000; ++i) {
            sp.seed = 5000 + i;
            const llama_tokens draft = { draw(rng, qd[0]), draw(rng, qd[1]), draw(rng, qd[2]) };
            const auto xt = tree_of(draft, {});
            common_sampler * s[4];
            for (auto & x : s) { x = common_sampler_init(model, sp); }
            const auto out = common_sampler_sample_and_accept_n_pq(s[0], ctx, { 0, 1, 2, 3 }, draft, qs, false, false, -1, -1, stop_n);
            assert(walk(s[1], xt, c.stop, 0, true).tokens == out);
            const auto & a = common_sampler_get_pq_stats(s[0]), & b = common_sampler_get_pq_stats(s[1]);
            assert(a.n_pos == b.n_pos && a.n_match == b.n_match && a.n_extra == b.n_extra && a.n_rej == b.n_rej && a.n_lossy == b.n_lossy);
            assert(a.n_mb_weighted == b.n_mb_weighted && a.n_mb_no_consec == b.n_mb_no_consec && a.sum_p_d == b.sum_p_d && a.sum_min == b.sum_min);
            assert(common_sampler_get_first_rescue(s[0]) == common_sampler_get_first_rescue(s[1]));
            n_rescued     += common_sampler_get_first_rescue(s[0]) >= 0;
            n_diff_exact  += walk(s[2], xt, c.stop, 0, false).tokens != out;
            n_diff_strict += walk(s[3], xt, c.stop, 1, false).tokens != out;
            for (auto & x : s) { common_sampler_free(x); }
        }
        sp.seed = 4242;
        printf("  %-38s node max|z| %.2f, chain max|z| %.2f; no branches: 20000 of 20000 as the chain, %d with a rescue; exact rule differs in %d, strict in %d\n",
                c.name, fn.max_z, fc.max_z, n_rescued, n_diff_exact, n_diff_strict);
        assert((n_rescued > 200) == c.lossy && (n_diff_exact > 200) == c.lossy && (n_rescued == 0) == !c.lossy);
        assert(!c.lossy || c.kappa <= 1.0f || n_diff_strict > 200);
    }
}

// a trailing top-k 1 selects greedily and leaves no probabilities: the grammar must still be checked
static void test_no_probs(llama_model * model, llama_context * ctx) {
    auto sp = make_params("root ::= [b-c]*");
    sp.top_k    = 1;
    sp.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
    common_sampler * s = common_sampler_init(model, sp);
    set_logits(ctx);
    const std::vector<llama_token_data> q = { { A, 0.0f, 0.5f }, { B, 0.0f, 0.5f } };
    assert(common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1 }, { A }, { q }) == llama_tokens({ B }));
    assert(common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1 }, { B }, { q }) == llama_tokens({ B, B }));
    common_sampler_free(s);
}

// a finished grammar allows only EOG and EOG is banned (ignore_eos): same outcome as the plain path, no abort
static void test_no_candidates(llama_model * model, llama_context * ctx) {
    auto sp = make_params("root ::= \"a\"");
    sp.logit_bias.push_back({ EOS, -INFINITY });
    llama_tokens out[2];
    bool threw[2] = {};
    for (int pq = 0; pq < 2; ++pq) {
        common_sampler * s = common_sampler_init(model, sp);
        common_sampler_accept(s, A, true);
        set_logits(ctx);
        try {
            out[pq] = pq ? common_sampler_sample_and_accept_n_pq(s, ctx, { 0, 1 }, { D }, { { { D, 0.0f, 1.0f } } })
                         : common_sampler_sample_and_accept_n(s, ctx, std::vector<int>{ 0, 1 }, llama_tokens{ D });
        } catch (const std::runtime_error &) {
            threw[pq] = true;
        }
        common_sampler_free(s);
    }
    assert(out[0] == out[1] && threw[0] == threw[1]);
}

static void test_rbudget_supported(llama_model * model, bool on) {
    common_params_sampling sp;
    sp.temp                    = 1.0f;
    sp.reasoning_budget_start  = { 20 };
    sp.reasoning_budget_end    = { { 21 } };
    sp.reasoning_budget_forced = { 21 };
    sp.reasoning_budget_tokens = 8;
    common_sampler * s = common_sampler_init(model, sp);
    common_sampler_accept(s, 20, true);
    assert(common_sampler_pq_supported(s) == on);
    common_sampler_free(s);
}

int main(int argc, char ** argv) {
    const bool on = !(argc > 1 && strcmp(argv[1], "off") == 0);
    const char * value = argc > 2 ? argv[2] : on ? nullptr : "0"; // a second argument is the value to test ("on on", "off false")
    set_env("LLAMA_SPEC_PQ_GRAMMAR", value);
    set_env("LLAMA_Q4S_DQ", nullptr);

    llama_model * model = make_model();
    assert(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = cp.n_ubatch = 8; cp.n_threads = cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    assert(ctx);
    {
        common_batch batch(ctx);
        for (int i = 0; i < 4; ++i) { batch.add(i, i, 0, true); }
        assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }

    test_law(model, ctx, on);
    test_law_matrix(model, ctx, on);
    test_full_pass_count(model, ctx, on);
    test_forced_tokens(model, ctx, on);
    test_refused_in_draft(model, ctx, on);
    test_lazy(model, ctx, on);
    test_tree(model, ctx);
    test_tree_chain_rule(model, ctx);
    test_no_probs(model, ctx);
    if (TEST_RELEASE_LIB) { // the dist sampler has its own debug assert on rows without a finite logit
        test_no_candidates(model, ctx);
    }
    test_rbudget_supported(model, on);

    llama_free(ctx);
    llama_model_free(model);
    printf("test-sampler-grammar-pq %s: PASS\n", on ? "on" : "off");
    return 0;
}
