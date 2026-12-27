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
#include "../src/llama-arch.h"
#include "test-kv-writer.h"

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
static const llama_token A = 0, B = 1, C = 2, D = 3, EOS = 31;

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

// every row: p(a) = 0.4, p(d) = 0.3, p(b) = 0.2, p(c) = 0.1
static void set_logits(llama_context * ctx) {
    for (int row = 0; row < 3; ++row) {
        float * logits = llama_get_logits_ith(ctx, row);
        for (uint32_t k = 0; k < N_VOCAB; ++k) { logits[k] = -50.0f; }
        logits[A] = std::log(0.4f); logits[D] = std::log(0.3f); logits[B] = std::log(0.2f); logits[C] = std::log(0.1f);
    }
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
    sp.spec_lossy = true;
    common_sampler * lossy = common_sampler_init(model, sp);
    assert(common_sampler_pq_supported(spec) == on && common_sampler_pq_supported(lossy) == on);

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
    assert(on ? common_sampler_get_pq_stats(lossy).n_lossy > 0        : common_sampler_get_pq_stats(lossy).n_pos == 0);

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
