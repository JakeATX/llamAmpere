// llama_rs_keep_next(): a wide verify batch whose state from before stays on the card must leave exactly the logits that a
// saved and restored state leaves. A random schedule of narrow and wide rounds, each with a random number of accepted tokens,
// runs twice on one context: 0 = the state is saved before each wide round and restored after a deep reject, 1 = kept on the
// card. Every logit row of every round must be the same bits.
//
// usage: test-rs-keep-next -m model.gguf [-ngl 99 -c 4096 -ctk sjkvarn4 ...]; env ROUNDS (20), PROMPT (64), SEED (1)
// skipped (exit 0) for a model or layout without the feature; KEEP_NEXT_MUST=1 makes that a failure

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int env_num(const char * name, int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

struct runner {
    llama_context * ctx;
    int             n_vocab;
    std::vector<llama_token> toks; // the text every round takes its tokens from

    // decode tokens [from, from + n) as one batch, all rows with logits
    bool decode(int from, int n, bool all, std::vector<float> & out) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            common_batch_add(b, toks[from + i], from + i, { 0 }, all || i + 1 == n);
        }
        const bool ok = llama_decode(ctx, b) == 0;
        llama_batch_free(b);
        if (!ok) {
            return false;
        }
        const int n_out = all ? n : 1;
        out.resize((size_t) n_out * n_vocab);
        for (int i = 0; i < n_out; ++i) {
            const float * l = llama_get_logits_ith(ctx, all ? i : -1);
            if (l == nullptr) {
                return false;
            }
            memcpy(out.data() + (size_t) i * n_vocab, l, n_vocab * sizeof(float));
        }
        return true;
    }
};

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.n_parallel = 1;
    ggml_backend_load_all();
    llama_backend_init();
    const bool must = env_num("KEEP_NEXT_MUST", 0) != 0;

    auto mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (model == nullptr) {
        return 1;
    }
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max         = 1;
    cparams.n_rs_seq          = env_num("RS", 7);
    cparams.n_outputs_max     = 0;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        return 1;
    }
    const int K     = (int) llama_n_rs_seq(ctx) + 1;
    const int n_max = (int) llama_rs_keep_next_max(ctx);
    if (n_max == 0) {
        fprintf(stderr, "skipped: this context cannot keep the state before a batch\n");
        return must ? 1 : 0;
    }

    const int n_prompt = env_num("PROMPT", 64), n_rounds = env_num("ROUNDS", 20);
    runner r { ctx, llama_vocab_n_tokens(llama_model_get_vocab(model)), {} };
    std::mt19937 text(7);
    r.toks.resize(n_prompt + n_rounds * 64 + 65);
    for (auto & t : r.toks) {
        t = (llama_token) (text() % std::min(r.n_vocab, 20000));
    }
    if ((int) llama_n_ctx(ctx) < (int) r.toks.size()) {
        fprintf(stderr, "needs -c %zu\n", r.toks.size());
        return 1;
    }

    std::vector<std::vector<float>> ref;
    llama_memory_t mem = llama_get_memory(ctx);
    int n_wide = 0, n_deep = 0, n_place = 0, n_bad = 0;
    for (int mode = 0; mode < 2; ++mode) {
        std::mt19937 rng(env_num("SEED", 1));
        llama_memory_clear(mem, true);
        std::vector<float> out;
        size_t k = 0;
        auto check = [&](const char * what, int n) {
            if (mode == 0) {
                ref.push_back(out);
            } else {
                const bool same = ref[k].size() == out.size() && memcmp(ref[k].data(), out.data(), out.size() * sizeof(float)) == 0;
                if (!same) {
                    fprintf(stderr, "DIFFERENT: decode %zu (%s, %d tokens)\n", k, what, n);
                    n_bad++;
                }
            }
            ++k;
        };
        int pos = 0;
        for (; pos < n_prompt; ) {
            const int n = std::min<int>(n_prompt - pos, (int) llama_n_ubatch(ctx));
            if (!r.decode(pos, n, false, out)) {
                return 1;
            }
            pos += n;
        }
        check("prompt", n_prompt);
        std::vector<uint8_t> blob;
        for (int i = 0; i < n_rounds; ++i) {
            const bool wide = rng() % 2;
            int n = wide ? K + 1 + (int) (rng() % (n_max - K)) : 1 + (int) (rng() % K);
            if (wide && rng() % 2) {
                n = 8 * (2 + rng() % 3); // the widths of the copy path: 16, 24, 32
                n = std::max(n, K + 1);
            }
            const int keep = rng() % 3 == 0 ? n : 1 + (int) (rng() % n); // rows that stay
            const int back = n - keep;
            if (wide) {
                if (mode == 0) {
                    blob.resize(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    if (llama_state_seq_get_data_ext(ctx, blob.data(), blob.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != blob.size()) {
                        return 1;
                    }
                } else if (!llama_rs_keep_next(ctx, n)) {
                    fprintf(stderr, "refused at %d tokens\n", n);
                    return 1;
                }
            }
            const bool ok = r.decode(pos, n, true, out);
            llama_rs_keep_next(ctx, 0);
            if (!ok) {
                return 1;
            }
            check(wide ? "wide" : "narrow", n);
            n_wide += wide && mode == 1;
            if (wide && back > K - 2) { // too deep for the snapshots: back to before the round, then the kept rows again
                if (mode == 0 && llama_state_seq_set_data_ext(ctx, blob.data(), blob.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != blob.size()) {
                    return 1;
                }
                if (!llama_memory_seq_rm(mem, 0, pos, -1) || llama_memory_seq_pos_max(mem, 0) != pos - 1) {
                    fprintf(stderr, "round %d: whole batch of %d not taken back\n", i, n);
                    return 1;
                }
                // the kept rows can be wide too: ask again, as the server does
                if (mode == 1 && keep > K && !llama_rs_keep_next(ctx, keep)) {
                    return 1;
                }
                const bool ok2 = r.decode(pos, keep, true, out);
                llama_rs_keep_next(ctx, 0);
                if (!ok2) {
                    return 1;
                }
                check("again", keep);
                n_deep += mode == 1;
            } else if (back > 0) {
                if (!llama_memory_seq_rm(mem, 0, pos + keep, -1)) {
                    fprintf(stderr, "round %d: %d of %d not taken back\n", i, back, n);
                    return 1;
                }
                n_place += wide && mode == 1;
            }
            pos += keep;
        }
    }
    fprintf(stderr, "%s: %zu decodes compared, %d wide rounds kept on the card, %d of them taken back whole, %d in place, %d different\n",
            n_bad ? "FAIL" : "OK", ref.size(), n_wide, n_deep, n_place, n_bad);
    llama_free(ctx);
    llama_model_free(model);
    return n_bad ? 1 : 0;
}
