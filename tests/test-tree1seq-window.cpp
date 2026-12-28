// Tree rounds (llama_tree1seq_set) on a sliding-window model with two sequences in one stream: every column must see its ancestors and nothing of its
// siblings, also when the decode purges old positions of the sequence that carries the tree. Logits of every column against its root path in a context with
// the full cache. The fault this looks for is 0.0010 to 0.0036 of the largest logit, rounding on the CPU at most 0.0005, on a card up to 0.0018: run it on
// the CPU to judge the logits; on a card it judges the refused calls and gross errors only. usage: test-tree1seq-window -m <gemma4-dense.gguf> [common args]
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
    const bool   on_card = params.n_gpu_layers != 0 && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    const double limit   = on_card ? 0.01 : 0.0008;
    printf("limit %.4f of the largest logit (%s)\n", limit, on_card ? "on a card" : "CPU");
    for (const int window : { 32, 48 }) {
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
        for (const int n_seq : { 1, 2, 3, 4 }) {
            const auto make_ctx = [&](const bool full) {
                auto cp = common_context_params_to_llama(params);
                cp.n_seq_max  = n_seq;
                cp.kv_unified = !full;
                cp.swa_full   = full;
                cp.n_ctx      = 2048*n_seq;
                cp.n_batch    = 64;
                cp.n_ubatch   = 64;
                return llama_context_ptr(llama_init_from_model(model.get(), cp));
            };
            const auto pool = make_ctx(false);
            const auto want = make_ctx(true);
            if (!pool || !want) {
                return 1;
            }
            struct row { llama_token t; llama_pos p; llama_seq_id s; };
            const auto decode = [](llama_context * ctx, const std::vector<row> & rows) {
                llama_batch batch = llama_batch_init((int) rows.size(), 0, 1);
                for (const auto & r : rows) {
                    common_batch_add(batch, r.t, r.p, { r.s }, true);
                }
                const bool ok = llama_decode(ctx, batch) == 0;
                llama_batch_free(batch);
                return ok;
            };
            const auto rm = [](llama_context * ctx, const llama_seq_id s, const llama_pos p) { return llama_memory_seq_rm(llama_get_memory(ctx), s, p, -1); };
            const auto token = [&]() { return (llama_token) next((uint32_t) n_vocab); };
            std::vector<llama_pos> n_past(n_seq, 0);
            int  wrong = 0, columns = 0, trees = 0;
            double largest = 0.0; // relative logit difference
            const char * failed = nullptr; // the first call that was refused
            const auto must = [&](const bool r, const char * what) { failed = r || failed ? failed : what; return r; };
            bool ok = true;
            for (int round = 0; ok && round < 160; ++round) {
                // plain tokens of a random sequence; some of them are taken back at once, as rejected drafts are
                const int s = (int) next(n_seq);
                std::vector<row> plain;
                for (int i = 0, n = n_past[s] == 0 ? window + 8 : 1 + (int) next(12); i < n; ++i) {
                    plain.push_back({ token(), n_past[s]++, s });
                }
                ok = must(decode(pool.get(), plain) && decode(want.get(), plain), "plain decode");
                if (ok && next(2) == 0) {
                    n_past[s] -= (int) next((uint32_t) std::min<size_t>(plain.size(), 12));
                    ok = must(rm(pool.get(), s, n_past[s]) && rm(want.get(), s, n_past[s]), "rollback");
                }
                // a tree of a random sequence that has text: a chain of 4 and four more columns below random parents
                const int q = (int) next(n_seq);
                if (!ok || n_past[q] == 0) {
                    continue;
                }
                std::vector<int32_t> parent = { -1, 0, 1, 2 }, depth = { 0, 1, 2, 3 };
                for (int c = 4; c < 8; ++c) {
                    parent.push_back((int32_t) next(c));
                    depth.push_back(depth[parent.back()] + 1);
                }
                std::vector<row> tree;
                for (const int32_t d : depth) {
                    tree.push_back({ token(), n_past[q] + d, q });
                }
                ok = must(llama_tree1seq_set(pool.get(), q, parent.data(), (int32_t) parent.size()), "llama_tree1seq_set") && must(decode(pool.get(), tree), "tree decode");
                if (!ok) {
                    break;
                }
                const int n_check = llama_tree1seq_declined(pool.get(), q) ? 4 : 8; // declined: only the chain counts
                trees += n_check == 8;
                std::vector<int32_t> path;
                for (int c = 0; ok && c < n_check; ++c) {
                    path.clear();
                    for (int32_t a = c; a >= 0; a = parent[a]) {
                        path.insert(path.begin(), a);
                    }
                    std::vector<row> alone;
                    for (const int32_t a : path) {
                        alone.push_back(tree[a]);
                    }
                    ok = must(decode(want.get(), alone), "path decode");
                    if (!ok) {
                        break;
                    }
                    const float * w = llama_get_logits_ith(want.get(), (int) alone.size() - 1);
                    const float * l = llama_get_logits_ith(pool.get(), c);
                    double d = 0.0, m = 1e-9;
                    for (int v = 0; v < n_vocab; ++v) {
                        d = std::max(d, std::isfinite(l[v]) ? (double) std::fabs(l[v] - w[v]) : 1e30);
                        m = std::max(m, (double) std::fabs(w[v]));
                    }
                    ++columns;
                    wrong += d/m > limit;
                    largest = std::max(largest, d/m);
                    ok = rm(want.get(), q, n_past[q]);
                }
                // keep the path of a random column
                const int32_t keep = (int32_t) next(n_check);
                path.clear();
                for (int32_t a = keep; a >= 0; a = parent[a]) {
                    path.insert(path.begin(), a);
                }
                std::vector<row> kept;
                for (const int32_t a : path) {
                    kept.push_back(tree[a]);
                }
                ok = ok && must(llama_tree1seq_commit(pool.get(), q, path.data(), (int32_t) path.size()), "llama_tree1seq_commit") && must(decode(want.get(), kept), "kept path decode");
                n_past[q] += (llama_pos) path.size();
            }
            printf("%s: window %d, %d sequence(s) in one stream: %d of %d columns wrong, largest relative logit difference %.6f, %d rounds verified as trees%s%s\n",
                    ok && wrong == 0 && trees > 0 ? "ok  " : "FAIL", window, n_seq, wrong, columns, largest, trees, failed ? ", refused: " : "", failed ? failed : "");
            fflush(stdout);
            bad += !ok || wrong > 0 || trees == 0;
        }
    }
    printf("%s\n", bad ? "FAILED" : "all checks passed");
    return bad ? 1 : 0;
}
