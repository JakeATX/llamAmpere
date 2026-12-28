// Several sequences in one stream of a sliding-window cache, one of them with draft tokens in the same batch as the prompts of the others: the drafts move its
// newest position ahead, and a later ubatch takes the cells that are outside the window counted from there. When the drafts are rejected, the tokens that follow
// must still see their whole window. Logits of the drafting sequence against the same tokens in a context of its own.
// usage: test-kv-swa-drafts -m <gemma4-dense.gguf> [common args]
#include "arg.h"
#include "common.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    uint32_t rng = 7;
    const auto next = [&](const uint32_t n) { rng = rng*1664525u + 1013904223u; return (rng >> 8) % n; };
    int bad = 0;
    for (const int window : { 32, 64 }) {
        llama_model_kv_override window_kv[2] = {};
        snprintf(window_kv[0].key, sizeof(window_kv[0].key), "gemma4.attention.sliding_window");
        window_kv[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
        window_kv[0].val_i64 = window;
        auto mparams = common_model_params_to_llama(params);
        mparams.kv_overrides = window_kv;
        llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), mparams));
        if (!model || llama_model_n_swa(model.get()) != window) {
            fprintf(stderr, "no Gemma 4 model with a window of %d positions\n", window);
            return 1;
        }
        const int  n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto token   = [&]() { return (llama_token) next((uint32_t) n_vocab); };
        const auto make_ctx = [&](const int n_seq, const uint32_t n_ubatch) {
            auto cp = common_context_params_to_llama(params);
            cp.n_seq_max  = n_seq;
            cp.kv_unified = true;
            cp.n_ctx      = 4096*n_seq;
            cp.n_batch    = 512;
            cp.n_ubatch   = n_ubatch;
            return llama_context_ptr(llama_init_from_model(model.get(), cp));
        };
        for (const int n_seq : { 2, 4 }) {
            for (const uint32_t n_ubatch : { 32u, 64u, 128u }) {
                for (const int n_draft : { 0, 3, 15 }) { // 0: the control
                    const auto alone = make_ctx(1, n_ubatch);
                    const auto pool  = make_ctx(n_seq, n_ubatch);
                    bool   ok      = alone && pool;
                    int    wrong   = 0, rows = 0;
                    double largest = 0.0;
                    llama_batch batch = llama_batch_init(1024, 0, 1);
                    std::vector<llama_pos> n_past(n_seq, 0);
                    // the drafting sequence 0 has a full window, the others start empty
                    std::vector<llama_token> text;
                    for (int i = 0; i < 2*window + 5; ++i) {
                        text.push_back(token());
                    }
                    const auto run = [&](llama_context * ctx, const std::vector<llama_token> & mine, const llama_pos p0, const int n_other) {
                        common_batch_clear(batch);
                        for (size_t i = 0; i < mine.size(); ++i) {
                            common_batch_add(batch, mine[i], p0 + (llama_pos) i, { 0 }, true);
                        }
                        for (int s = 1; n_other > 0 && s < n_seq; ++s) {
                            for (int i = 0; i < n_other; ++i) {
                                common_batch_add(batch, token(), n_past[s]++, { s }, i + 1 == n_other);
                            }
                        }
                        return llama_decode(ctx, batch) == 0;
                    };
                    ok = ok && run(pool.get(), text, 0, 0) && run(alone.get(), text, 0, 0);
                    llama_pos p = (llama_pos) text.size();
                    for (int round = 0; ok && round < 24; ++round) {
                        // one token and its drafts, beside a piece of every other prompt; all drafts are rejected
                        std::vector<llama_token> mine;
                        for (int i = 0; i <= n_draft; ++i) {
                            mine.push_back(token());
                        }
                        ok = run(pool.get(), mine, p, (int) std::min<uint32_t>(n_ubatch, 480/(n_seq - 1))) &&
                             llama_memory_seq_rm(llama_get_memory(pool.get()), 0, p + 1, -1);
                        ok = ok && run(alone.get(), { mine[0] }, p, 0);
                        ++p;
                        // the token behind it, no prompt beside it
                        const llama_token t = token();
                        ok = ok && run(pool.get(), { t }, p, 0) && run(alone.get(), { t }, p, 0);
                        ++p;
                        if (!ok) {
                            break;
                        }
                        const float * l = llama_get_logits_ith(pool.get(), 0);
                        const float * w = llama_get_logits_ith(alone.get(), 0);
                        double d = 0.0, m = 1e-9;
                        for (int v = 0; v < n_vocab; ++v) {
                            d = std::max(d, std::isfinite(l[v]) ? (double) std::fabs(l[v] - w[v]) : 1e30);
                            m = std::max(m, (double) std::fabs(w[v]));
                        }
                        ++rows;
                        wrong  += d/m > 0.0008;
                        largest = std::max(largest, d/m);
                    }
                    llama_batch_free(batch);
                    printf("%s: window %d, %d sequences in one stream, n_ubatch %u, %d drafts: %d of %d rows wrong, largest relative logit difference %.6f\n",
                            ok && wrong == 0 ? "ok  " : "FAIL", window, n_seq, n_ubatch, n_draft, wrong, rows, largest);
                    fflush(stdout);
                    bad += !ok || wrong > 0;
                }
            }
        }
    }
    printf("%s\n", bad ? "FAILED" : "all checks passed");
    return bad ? 1 : 0;
}
