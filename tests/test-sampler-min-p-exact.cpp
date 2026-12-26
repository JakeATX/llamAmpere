// A leading min-p sampler loads only the candidates it keeps. Ids, logits, order and drawn tokens must be the same as with the full candidate array.
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "reasoning-budget.h"
#include "sampling.h"

#include "../src/llama-arch.h"
#include "test-kv-writer.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const uint32_t N_VOCAB = 4000;

static bool candidates_equal(const llama_token_data_array & a, const llama_token_data_array & b) {
    return a.size == b.size && a.selected == b.selected && a.sorted == b.sorted &&
        std::memcmp(a.data, b.data, a.size * sizeof(llama_token_data)) == 0;
}

// common_sampler_min_p_exact against the min-p sampler on the full array
static int test_candidates() {
    std::mt19937 rng(20261225);
    int n_bad = 0;
    int n_test = 0;
    std::vector<llama_token_data> got;
    for (int t = 0; t < 3000; ++t) {
        const int mode = t % 6;
        const int n = t / 6 % 20 == 0 ? 262144 : 1 + (int) (rng() % 6000);
        const float p = std::vector<float>{ 0.005f, 0.05f, 0.5f, 1.0f, 1.5f }[rng() % 5];
        std::vector<float> logits(n);
        for (auto & x : logits) {
            switch (mode) {
                case 0:  x = std::normal_distribution<float>(0.0f, 3.0f)(rng); break;
                case 1:  x = (float) (rng() % 7); break;                         // heavy ties
                case 2:  x = -1000.0f - (float) (rng() % 50); break;
                case 3:  x = (rng() % 3 == 0) ? -INFINITY : (float) (rng() % 20); break;
                case 4:  x = -INFINITY; break;
                default: x = (rng() % 97 == 0) ? NAN : std::normal_distribution<float>(0.0f, 2.0f)(rng); break;
            }
        }
        if (mode == 0) {
            logits[rng() % n] = rng() % 2 ? 14.0f : INFINITY;
        }
        const float max_logit = common_sampler_min_p_exact(logits.data(), n, p, got);
        if (got.empty()) {
            // the caller takes the full path; for p <= 1 only if there is no logit above -inf
            const bool any = std::any_of(logits.begin(), logits.end(), [](float x) { return x > -INFINITY; });
            n_bad += p <= 1.0f && any;
            continue;
        }
        std::vector<llama_token_data> ref(n);
        for (int i = 0; i < n; ++i) {
            ref[i] = { i, logits[i], 0.0f };
        }
        llama_token_data_array ref_p = { ref.data(), ref.size(), -1, false };
        llama_token_data_array got_p = { got.data(), got.size(), -1, false };
        bool same = std::any_of(got.begin(), got.end(), [&](const llama_token_data & c) { return c.logit == max_logit; });
        for (auto * smpl : { llama_sampler_init_min_p(p, 0), llama_sampler_init_temp(0.8f) }) {
            llama_sampler_apply(smpl, &ref_p);
            llama_sampler_apply(smpl, &got_p);
            llama_sampler_free(smpl);
            same = same && candidates_equal(ref_p, got_p);
        }
        for (auto * p_cur : { &ref_p, &got_p }) {
            auto * dist = llama_sampler_init_dist(t);
            llama_sampler_apply(dist, p_cur);
            llama_sampler_free(dist);
        }
        if (!same || ref_p.selected != got_p.selected) {
            ++n_bad;
            fprintf(stderr, "candidates mismatch: n %d p %g mode %d: %zu vs %zu\n", n, p, mode, ref_p.size, got_p.size);
        }
        ++n_test;
    }
    printf("candidates: %d cases, %d mismatches\n", n_test, n_bad);
    return n_bad;
}

static llama_model * make_model() {
    gguf_context * meta = gguf_init_empty();
    test_kv_writer ms(LLM_ARCH_LLAMA, meta);
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  N_VOCAB);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(64));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(32));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    std::vector<std::string> tokens(N_VOCAB);
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(N_VOCAB, 0.0f));

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_init_from_user(meta, [](ggml_tensor * t, void *) {
        const std::vector<float> ones(ggml_nelements(t), 1.0f); // a rope factor of 0 makes the output NaN
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        ggml_backend_tensor_set(t, ones.data(), 0, ggml_nbytes(t));
    }, nullptr, mp);
    gguf_free(meta);
    return model;
}

// common_sampler_sample with min-p first, against the same request plus a bias of 0, which keeps the full array
static int test_sample() {
    llama_model * model = make_model();
    assert(model != nullptr);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 8;
    llama_context * ctx = llama_init_from_model(model, cp);
    assert(ctx != nullptr);
    llama_token first = 1;
    assert(llama_decode(ctx, llama_batch_get_one(&first, 1)) == 0);
    float * logits = llama_get_logits_ith(ctx, -1); // overwritten before each sample

    const llama_token TOP = 1234, SECOND = 77, START = 10, END = 11, FORCED = 3210;
    std::mt19937 rng(20261226);
    int n_bad = 0;
    int n_test = 0;
    for (int t = 0; t < 400; ++t) {
        common_params_sampling params;
        params.seed     = t;
        params.top_k    = 0;
        params.top_p    = 1.0f;
        params.temp     = 1.0f;
        params.min_p    = t % 2 ? 0.005f : 0.3f;
        params.min_keep = t % 5 - 1; // -1 .. 3
        if (t / 5 % 4 == 1 || t / 5 % 4 == 3) {
            params.logit_bias.push_back({ TOP, -INFINITY }); // the largest logit is banned
        }
        if (t / 5 % 4 >= 2) {
            params.reasoning_budget_start  = { START };
            params.reasoning_budget_end    = {{ END }};
            params.reasoning_budget_forced = { t / 5 % 8 == 6 ? TOP : FORCED, END }; // never a banned token
            params.reasoning_budget_tokens = 2;
        }
        common_params_sampling params_full = params;
        params_full.logit_bias.push_back({ SECOND, 0.0f });

        common_sampler * got = common_sampler_init(model, params);
        common_sampler * ref = common_sampler_init(model, params_full);
        for (int step = 0; step < 8; ++step) {
            for (uint32_t i = 0; i < N_VOCAB; ++i) {
                logits[i] = t % 3 ? std::normal_distribution<float>(0.0f, 2.0f)(rng) : (float) (rng() % 7);
            }
            logits[TOP]    = 14.0f;
            logits[SECOND] = step % 2 ? 14.0f : 11.0f;
            const llama_token id_got = common_sampler_sample(got, ctx, -1);
            const llama_token id_ref = common_sampler_sample(ref, ctx, -1);
            if (id_got != id_ref || !candidates_equal(*common_sampler_get_candidates(got, false), *common_sampler_get_candidates(ref, false))) {
                ++n_bad;
                fprintf(stderr, "sample mismatch: request %d step %d: %d vs %d\n", t, step, id_got, id_ref);
            }
            ++n_test;
            const llama_token next = step == 0 ? START : id_ref;
            common_sampler_accept(got, next, true);
            common_sampler_accept(ref, next, true);
            if (step == 3) {
                common_sampler * clone = common_sampler_clone(got);
                common_sampler_free(got);
                got = clone;
            }
            if (step == 5) {
                common_sampler * copy = common_sampler_init(model, params);
                common_sampler_copy(got, copy);
                common_sampler_free(got);
                got = copy;
            }
        }
        common_sampler_free(got);
        common_sampler_free(ref);
    }
    llama_free(ctx);
    llama_model_free(model);
    printf("samples: %d cases, %d mismatches\n", n_test, n_bad);
    return n_bad;
}

int main() {
    llama_backend_init();
    const int n_bad = test_candidates() + test_sample();
    llama_backend_free();
    return n_bad == 0 ? 0 : 1;
}
