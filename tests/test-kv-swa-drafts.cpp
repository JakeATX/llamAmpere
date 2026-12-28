// Several sequences in one stream of a sliding-window cache, some of them with draft tokens in the same batch as the prompts of the others: the drafts move
// their newest position ahead, and a later ubatch takes the cells that are outside the window counted from there. When drafts are rejected, the tokens that
// follow must still see their whole window. Logits of the drafting sequences against the same tokens in contexts of their own: every draft rejected and the next
// token read alone, or some accepted and the next round, with more of the prompts, right behind.
// A pool without a free cell needs smaller ubatches for that, one with room for the drafts (n_outputs_max_per_seq given) does not; never the old rule.
// usage: test-kv-swa-drafts -m <gemma4-dense.gguf> [common args]
#include "arg.h"
#include "common.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int n_cut   = 0; // batches that got smaller ubatches
static int n_given = 0; // batches that took the old rule

static void on_log(ggml_log_level level, const char * text, void * /*data*/) {
    n_cut   += strstr(text, "drafts beside prompts in a full window cache") != nullptr && strstr(text, "do not fit") == nullptr;
    n_given += strstr(text, "no room to keep the window") != nullptr;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_log_set(on_log, nullptr);
    uint32_t rng = 7;
    const auto next = [&](const uint32_t n) { rng = rng*1664525u + 1013904223u; return (rng >> 8) % n; };

    constexpr int n_batch = 512;
    // rows with a missing cell were off by 0.0036 and more. A card has other kernels for one row than for a batch: up to 0.0016 with every cell
    // there (LLAMA_INKKV_SWA_CHECK), the CPU 0.0006
    const bool   on_card = params.n_gpu_layers != 0 && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    const double limit   = on_card ? 0.0025 : 0.0008;
    struct round_kind {
        int users;  // sequences that draft, the others read prompts
        int drafts; // each
        int keep;   // accepted ones; -1: none, and the next token is read alone
    };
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
        const auto make_ctx = [&](const int n_seq, const uint32_t n_ubatch, const int n_out) {
            auto cp = common_context_params_to_llama(params);
            cp.n_seq_max  = n_seq;
            cp.kv_unified = true;
            cp.n_ctx      = 16384;
            cp.n_batch    = n_batch;
            cp.n_ubatch   = n_ubatch;
            cp.n_outputs_max         = n_seq*n_out; // 0: not said
            cp.n_outputs_max_per_seq = n_out;
            return llama_context_ptr(llama_init_from_model(model.get(), cp));
        };
        const auto run = [&](const int n_seq, const uint32_t n_ubatch, const round_kind & k, const bool room) {
            const auto pool = make_ctx(n_seq, n_ubatch, room ? 1 + k.drafts : 0);
            std::vector<llama_context_ptr> alone;
            bool ok = pool != nullptr;
            for (int u = 0; u < k.users; ++u) {
                alone.push_back(make_ctx(1, n_ubatch, 0));
                ok = ok && alone.back();
            }
            int    wrong = 0, rows = 0;
            double largest = 0.0;
            n_cut = n_given = 0;
            std::vector<llama_pos> n_past(n_seq, 0);
            llama_batch batch = llama_batch_init(n_batch, 0, 1);
            const auto read_alone = [&](const int u, const std::vector<llama_token> & t, const int n) {
                common_batch_clear(batch);
                for (int i = 0; i < n; ++i) {
                    common_batch_add(batch, t[i], n_past[u] + i, { 0 }, true);
                }
                return llama_decode(alone[u].get(), batch) == 0;
            };
            // rows first .. first + n - 1 of the pool's last batch against rows 0 .. n - 1 of the last one of u's own context
            const auto compare = [&](const int u, const int first, const int n) {
                for (int i = 0; i < n; ++i) {
                    const float * l = llama_get_logits_ith(pool.get(), first + i);
                    const float * w = llama_get_logits_ith(alone[u].get(), i);
                    double d = 0.0, m = 1e-9;
                    for (int v = 0; v < n_vocab; ++v) {
                        d = std::max(d, std::isfinite(l[v]) ? (double) std::fabs(l[v] - w[v]) : 1e30);
                        m = std::max(m, (double) std::fabs(w[v]));
                    }
                    ++rows;
                    wrong  += d/m > limit;
                    largest = std::max(largest, d/m);
                }
            };
            // the drafting sequences have a full window, the others start empty
            for (int u = 0; ok && u < k.users; ++u) {
                std::vector<llama_token> text;
                for (int i = 0; i < 2*window + 5 + 11*u; ++i) {
                    text.push_back(token());
                }
                ok = read_alone(u, text, (int) text.size());
                common_batch_clear(batch);
                for (size_t i = 0; i < text.size(); ++i) {
                    common_batch_add(batch, text[i], (llama_pos) i, { u }, i + 1 == text.size());
                }
                ok = ok && llama_decode(pool.get(), batch) == 0;
                n_past[u] += (llama_pos) text.size();
            }
            const int n_mine  = 1 + k.drafts;
            const int n_piece = (n_batch - k.users*n_mine)/(n_seq - k.users);
            for (int round = 0; ok && round < 16; ++round) {
                // of every drafting sequence one token and its drafts, beside a piece of every prompt
                std::vector<std::vector<llama_token>> mine(k.users);
                std::vector<llama_token> all;
                for (auto & t : mine) {
                    for (int i = 0; i < n_mine; ++i) {
                        t.push_back(token());
                    }
                }
                const int n_kept = 1 + std::max(k.keep, 0);
                for (int u = 0; ok && u < k.users; ++u) {
                    ok = read_alone(u, mine[u], n_kept);
                }
                common_batch_clear(batch);
                for (int u = 0; u < k.users; ++u) {
                    for (int i = 0; i < n_mine; ++i) {
                        common_batch_add(batch, mine[u][i], n_past[u] + i, { u }, true);
                    }
                }
                for (int s = k.users; s < n_seq; ++s) {
                    for (int i = 0; i < n_piece; ++i) {
                        common_batch_add(batch, token(), n_past[s]++, { s }, i + 1 == n_piece);
                    }
                }
                ok = ok && llama_decode(pool.get(), batch) == 0;
                for (int u = 0; ok && u < k.users; ++u) {
                    compare(u, u*n_mine, n_kept);
                    n_past[u] += n_kept;
                    ok = llama_memory_seq_rm(llama_get_memory(pool.get()), u, n_past[u], -1);
                }
                for (int u = 0; ok && k.keep < 0 && u < k.users; ++u) { // the token behind it, no prompt beside it
                    const llama_token t = token();
                    ok = read_alone(u, { t }, 1);
                    common_batch_clear(batch);
                    common_batch_add(batch, t, n_past[u], { u }, true);
                    ok = ok && llama_decode(pool.get(), batch) == 0;
                    if (ok) {
                        compare(u, 0, 1);
                    }
                    ++n_past[u];
                }
            }
            llama_batch_free(batch);
            // cells the pool has beside the windows (n - 1 each) and one ubatch
            const int  n_need = window*n_seq + (int) n_ubatch, n_free = (n_need + (room ? n_seq*k.drafts : 0) + 255)/256*256 - n_need + n_seq;
            const bool cut    = k.users*k.drafts > n_free;
            const bool good   = ok && wrong == 0 && n_given == 0 && (n_cut > 0) == cut;
            printf("%s: window %d, %d sequences in one stream, n_ubatch %u, %d with %d drafts, %s accepted%s: %d of %d rows wrong, largest relative logit difference %.6f; "
                   "%s smaller ubatches%s, %d batches with the old rule\n", good ? "ok  " : "FAIL", window, n_seq, n_ubatch, k.users, k.drafts,
                    k.keep < 0 ? "none" : std::to_string(k.keep).c_str(), room ? ", room for them in the pool" : "", wrong, rows, largest,
                    n_cut > 0 ? "with" : "without", (n_cut > 0) == cut ? "" : " (NOT AS EXPECTED)", n_given);
            fflush(stdout);
            bad += !good;
        };
        for (const int n_seq : { 2, 4 }) {
            for (const uint32_t n_ubatch : { 32u, 64u, 128u }) {
                for (const round_kind & k : { round_kind { 1, 0, -1 }, { 1, 3, -1 }, { 1, 15, -1 }, { 1, 15, 6 }, { 2, 7, 3 } }) { // the first: the control
                    if (k.users < n_seq) {
                        run(n_seq, n_ubatch, k, false);
                        if ((window*n_seq + n_ubatch) % 256 == 0 && k.drafts > 0) {
                            run(n_seq, n_ubatch, k, true);
                        }
                    }
                }
            }
        }
    }
    printf("%s\n", bad ? "FAILED" : "all checks passed");
    return bad ? 1 : 0;
}
