// Several sequences in one stream of a sliding-window cache, new tokens for all of them in one batch that is split into several ubatches: every token must see
// its whole window. Logits against each sequence alone in a context of its own. (A later ubatch takes cells an earlier one still needs; the dry run of
// llama_kv_cache::prepare() has to put them back. LLAMA_INKKV_SWA_DRYRUN_KEEP=0 must fail here.) Windows of 32, 48 and 64 positions, 2 to 4 sequences.
// With LLAMA_INKKV_SWA_DRYRUN_KEEP=0 set, only cases that can see the fault run (3 sequences, n_ubatch 64), and the test passes when each of them shows it.
#include "arg.h"
#include "common.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    const char * keep = getenv("LLAMA_INKKV_SWA_DRYRUN_KEEP");
    const bool   want_fault = keep && atoi(keep) == 0;
    int bad = 0, unseen = 0;
    for (const int window : { 32, 48, 64 }) {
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
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto make_ctx = [&](const int n_seq, const uint32_t n_ubatch) {
            auto cp = common_context_params_to_llama(params);
            cp.n_seq_max  = n_seq;
            cp.kv_unified = true;
            cp.n_ctx      = 1024*n_seq;
            cp.n_batch    = 1024;
            cp.n_ubatch   = n_ubatch;
            return llama_context_ptr(llama_init_from_model(model.get(), cp));
        };
        // tokens [first, first + n) of the sequences given in one batch, every one an output
        using tokens = std::vector<llama_token>;
        const auto decode = [&](llama_context * ctx, const std::vector<tokens> & text, const std::vector<int> & seqs, const int first, const int n,
                const auto & each) {
            llama_batch batch = llama_batch_init(n*(int) seqs.size(), 0, 1);
            for (size_t s = 0; s < seqs.size(); ++s) {
                for (int i = first; i < first + n; ++i) {
                    common_batch_add(batch, text[seqs[s]][i], i, { (llama_seq_id) s }, true);
                }
            }
            const bool ok = llama_decode(ctx, batch) == 0;
            for (int i = 0; ok && i < batch.n_tokens; ++i) {
                each(seqs[i/n], first + i%n, llama_get_logits_ith(ctx, i));
            }
            llama_batch_free(batch);
            return ok;
        };

        for (const int n_seq : { 2, 3, 4 }) {
            for (const uint32_t n_ubatch : { 32u, 64u, 96u, 128u, 512u }) { // 32: 24 new tokens each, as replies and short turns; else a whole message each
                if (want_fault && (n_seq != 3 || n_ubatch != 64)) {
                    continue;
                }
                const int n = 2*(3*window + 4); // two messages
                std::vector<tokens> text(n_seq, tokens(n));
                std::vector<int> all;
                for (auto & t : text) {
                    all.push_back((int) all.size());
                    for (auto & id : t) {
                        id = (llama_token) next((uint32_t) n_vocab);
                    }
                }
                std::vector<std::vector<float>> want(n_seq*n);
                const auto alone = make_ctx(1, 512);
                const auto pool  = make_ctx(n_seq, n_ubatch);
                bool ok = alone && pool;
                for (int s = 0; ok && s < n_seq; ++s) {
                    llama_memory_clear(llama_get_memory(alone.get()), true);
                    ok = decode(alone.get(), text, { s }, 0, n, [&](const int seq, const int i, const float * l) { want[seq*n + i].assign(l, l + n_vocab); });
                }
                int    wrong   = 0;
                double largest = 0.0;
                const auto check = [&](const int seq, const int i, const float * l) {
                    const auto & w = want[seq*n + i];
                    double d = 0.0, m = 1e-9;
                    for (int v = 0; v < n_vocab; ++v) {
                        d = std::max(d, std::isfinite(l[v]) ? (double) std::fabs(l[v] - w[v]) : 1e30);
                        m = std::max(m, (double) std::fabs(w[v]));
                    }
                    wrong  += d/m > 0.01;
                    largest = std::max(largest, d/m);
                };
                const int step = n_ubatch == 32 ? 24 : n/2;
                for (int first = 0; ok && first < n; first += step) {
                    ok = decode(pool.get(), text, all, first, std::min(step, n - first), check);
                }
                printf("%s: window %d, %d sequences in one stream, n_ubatch %u: %d of %d rows wrong, largest relative logit difference %.6f\n",
                        ok && wrong == 0 ? "ok  " : "FAIL", window, n_seq, n_ubatch, wrong, n_seq*n, largest);
                fflush(stdout);
                bad    += !ok || wrong > 0;
                unseen += !ok || wrong == 0;
            }
        }
    }
    if (want_fault) {
        printf("%s\n", unseen ? "FAILED: the fault does not show" : "the fault shows in every case, as it must");
        return unseen ? 1 : 0;
    }
    printf("%s\n", bad ? "FAILED" : "all checks passed");
    return bad ? 1 : 0;
}
