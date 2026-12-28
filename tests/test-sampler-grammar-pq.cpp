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
    for (int row = 0; row < 3; ++row) {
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

// common_sampler_grammar_draft appends "cd" after "a" or "b" and clears draft_q so verification falls back to exact
// id-match (matching v0.9.4) instead of running p/q on grammar-edited drafts.
static void test_forced_tokens(llama_model * model, llama_context * ctx, bool /*on*/) {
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
        assert(draft.size() == 2 && draft[1] == CD && dq.empty());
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
    assert(n_forced == 100000 && st.n_pos == 0 && st.n_grammar_pos == 0 && st.n_lossy == 0 && st.n_mb_weighted == 0);
    printf("  grammar-forced tokens (id-match): drafted max|z| %.2f, forced max|z| %.2f, pq_pos %zu\n", f1.max_z, f2.max_z, st.n_pos);
    common_sampler_free(s);
}

// --spec-grammar-forced with a grammar-refused token at position 2 (and 3): draft is cut at the refused token and
// draft_q is cleared so verification uses exact id-match and preserves the exact 50/50 target distribution.
static void test_forced_cut_pos2(llama_model * model, llama_context * ctx) {
    set_probs(ctx, { { A, 0.35 }, { B, 0.35 }, { C, 0.15 }, { D, 0.15 } });
    auto sp = make_params("root ::= (\"a\" [ab] [ab] | \"b\" [bc] [bc])*");
    sp.top_k         = 4;
    sp.spec_lossy    = true;
    sp.spec_mb_kappa = 3.0f;
    common_sampler * s = common_sampler_init(model, sp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    common_grammar_draft_vocab_ptr cache;
    dist q0(N_VOCAB, 0.0), q1(N_VOCAB, 0.0), q2(N_VOCAB, 0.0);
    q0[A] = 0.5; q0[B] = 0.5;
    q1[A] = 0.8; q1[B] = 0.2; // A is refused at pos 2 whenever pos 1 == B
    q2[D] = 1.0;              // D is always refused at pos 3 (keeps surviving draft <= 2 so idxs <= 3)
    const auto qv0 = to_q(q0), qv1 = to_q(q1), qv2 = to_q(q2);
    std::mt19937 rng(42);
    std::vector<int> pos0(N_VOCAB), pos1_after_a(N_VOCAB), pos1_after_b(N_VOCAB);
    int64_t n_cut_pos2 = 0, n_cut_pos3 = 0;
    for (int i = 0; i < 60000; ++i) {
        const llama_token d0 = draw(rng, q0);
        const llama_token d1 = draw(rng, q1);
        const llama_token d2 = D;
        llama_tokens draft = { d0, d1, d2 };
        std::vector<std::vector<llama_token_data>> dq = { qv0, qv1, qv2 };
        const auto gs = common_sampler_grammar_draft(s, vocab, draft, dq, 3, cache);
        assert(dq.empty());
        if (d0 == B && d1 == A) {
            assert(gs.n_cut == 2 && draft.size() == 1 && draft[0] == B);
            n_cut_pos2++;
        } else {
            assert(gs.n_cut == 1 && draft.size() == 2);
            n_cut_pos3++;
        }
        std::vector<int> idxs;
        for (size_t k = 0; k <= draft.size(); ++k) { idxs.push_back((int) k); }
        const auto out = common_sampler_sample_and_accept_n_pq(s, ctx, idxs, draft, dq);
        pos0[out[0]]++;
        if (out.size() >= 2) {
            if (out[0] == A) { pos1_after_a[out[1]]++; }
            else             { pos1_after_b[out[1]]++; }
        }
        size_t len = out.size();
        while (len < 2) {
            const llama_token t = common_sampler_sample(s, ctx, 0);
            common_sampler_accept(s, t, true);
            if (out[0] == A) { pos1_after_a[t]++; }
            else             { pos1_after_b[t]++; }
            len++;
        }
        while (len % 3 != 0) {
            const llama_token t = common_sampler_sample(s, ctx, 0);
            common_sampler_accept(s, t, true);
            len++;
        }
    }
    dist law0(N_VOCAB, 0.0), law1a(N_VOCAB, 0.0), law1b(N_VOCAB, 0.0);
    law0[A]  = 0.5;          law0[B]  = 0.5;
    law1a[A] = 0.5;          law1a[B] = 0.5;
    law1b[B] = 0.35 / 0.50;  law1b[C] = 0.15 / 0.50;
    const fit f0 = check_fit(pos0, law0);
    const fit fa = check_fit(pos1_after_a, law1a);
    const fit fb = check_fit(pos1_after_b, law1b);
    const auto & st = common_sampler_get_pq_stats(s);
    assert(n_cut_pos2 > 20000 && n_cut_pos3 > 20000);
    assert(st.n_pos == 0 && st.n_grammar_pos == 0 && st.n_lossy == 0);
    printf("  grammar-forced cut pos2/pos3 (id-match): pos0 max|z| %.2f, after-a %.2f, after-b %.2f, cuts %lld/%lld, pq_pos %zu\n",
           f0.max_z, fa.max_z, fb.max_z, (long long) n_cut_pos2, (long long) n_cut_pos3, st.n_pos);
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
    set_env("LLAMA_SPEC_PQ_GRAMMAR", on ? nullptr : "0");
    set_env("LLAMA_Q4S_DQ", nullptr);

    llama_model * model = make_model();
    assert(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = cp.n_ubatch = 8; cp.n_threads = cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    assert(ctx);
    {
        common_batch batch(ctx);
        for (int i = 0; i < 3; ++i) { batch.add(i, i, 0, true); }
        assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }

    test_law(model, ctx, on);
    test_law_matrix(model, ctx, on);
    test_full_pass_count(model, ctx, on);
    test_forced_tokens(model, ctx, on);
    test_forced_cut_pos2(model, ctx);
    test_lazy(model, ctx, on);
    test_tree(model, ctx);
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
