// XTREE: tree verify identity on a real model at long context (GPU). After a prefill of XT_TARGET prompt tokens, each
// round decodes a random 32-column tree (TREE1SEQ layout, depth <= 7) in one batch and compares the logits of every
// column with a plain chain decode of that column's root path (the reference). Then it commits a random root path
// (llama_tree1seq_commit compacts the K/V rows of every cache half, the sliding-window half included) and checks the
// next token's logits against a chain decode of the same path plus that token.
//
// A negative control (XT_NEG=1, default on) re-decodes the tree with a wrong ancestor table (branch columns moved to a
// sibling of their parent: same depths and positions, wrong mask) and expects those columns to differ clearly.
//
// usage: test-xtree-model-ident -m model.gguf -c CTX -ngl 99 -fa on [-ctk T -ctv T] (env: XT_PROMPT=file,
//   XT_TARGET=tokens, XT_ROUNDS=n, XT_SEED=s, XT_NEG=0|1)
// prints per round: max/mean KLD, argmax agreement and max |dlogit| for chain columns, branch columns, the negative
// control and the post-commit token; exits non-zero when a branch column is further from its reference than the chain
// columns' noise allows (KLD > max(0.001, 2 * chain max)) or a branch argmax flips with a top-2 gap above twice the chain
// columns' max |dlogit|.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int env_i(const char * n, int d) {
    const char * e = getenv(n);
    return e && *e ? atoi(e) : d;
}

struct cmp_t {
    double kld = 0.0, dmax = 0.0;
    bool   argmax_same = true;
    double gap         = 0.0;   // the reference's top-2 logit gap (a flip inside the measured noise is rounding)
};

static cmp_t compare(const float * ref, const float * got, int n_vocab) {
    cmp_t r;
    double mr = -INFINITY, mg = -INFINITY;
    int ar = 0, ag = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (ref[i] > mr) { mr = ref[i]; ar = i; }
        if (got[i] > mg) { mg = got[i]; ag = i; }
        r.dmax = std::max(r.dmax, (double) std::fabs(ref[i] - got[i]));
    }
    double second = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) {
        if (i != ar) second = std::max(second, (double) ref[i]);
    }
    r.gap = mr - second;
    double zr = 0.0, zg = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        zr += std::exp(ref[i] - mr);
        zg += std::exp(got[i] - mg);
    }
    const double lzr = std::log(zr), lzg = std::log(zg);
    double kld = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const double lp = ref[i] - mr - lzr;
        const double lq = got[i] - mg - lzg;
        const double p  = std::exp(lp);
        if (p > 0.0) kld += p * (lp - lq);
    }
    r.kld = std::max(0.0, kld);
    r.argmax_same = ar == ag;
    return r;
}

struct tree_t {
    std::vector<int32_t>     parent;
    std::vector<int32_t>     depth;
    std::vector<llama_token> tok;
};

// random tree in DFS pre-order, chain (cols 1..L) first, n columns, depth <= max_depth
static tree_t make_tree(std::mt19937 & rng, llama_token anchor, int n, int max_depth, int n_vocab_lo) {
    // structure: children lists; first child of each chain node continues the chain
    std::vector<int32_t> par(1, -1), dep(1, 0);
    std::uniform_int_distribution<int> tokd(100, n_vocab_lo - 1);
    // chain of length L
    const int L = std::min(max_depth, 3 + (int) (rng() % (unsigned) (max_depth - 2)));
    for (int d = 1; d <= L; ++d) { par.push_back(d - 1); dep.push_back(d); }
    while ((int) par.size() < n) {
        const int p = (int) (rng() % par.size());
        if (dep[p] >= max_depth) continue;
        par.push_back(p);
        dep.push_back(dep[p] + 1);
    }
    // pre-order relayout: children in creation order (the chain child is the first child of each chain node)
    const int m = (int) par.size();
    std::vector<std::vector<int>> kids(m);
    for (int c = 1; c < m; ++c) kids[par[c]].push_back(c);
    tree_t t;
    std::vector<int> newid(m, -1);
    std::vector<int> st{0};
    while (!st.empty()) {
        const int v = st.back(); st.pop_back();
        newid[v] = (int) t.parent.size();
        t.parent.push_back(v == 0 ? -1 : newid[par[v]]);
        t.depth.push_back(dep[v]);
        t.tok.push_back(v == 0 ? anchor : (llama_token) tokd(rng));
        for (auto it = kids[v].rbegin(); it != kids[v].rend(); ++it) st.push_back(*it);
    }
    // siblings must carry distinct tokens
    for (int c = 1; c < m; ++c) {
        for (int j = 1; j < c; ++j) {
            if (t.parent[j] == t.parent[c] && t.tok[j] == t.tok[c]) { t.tok[c] = (t.tok[c] + 7) % n_vocab_lo; j = 0; }
        }
    }
    return t;
}

static std::vector<int> root_path(const tree_t & t, int c) {
    std::vector<int> p;
    for (int v = c; v >= 0; v = t.parent[v]) p.push_back(v);
    std::reverse(p.begin(), p.end());
    return p;
}

static int decode_rows(llama_context * ctx, const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos,
        const std::vector<int8_t> & out, llama_seq_id seq_id = 0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq_id; b.logits[i] = out[i];
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc;
}

static int decode_rows_multi(llama_context * ctx, const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos,
        const std::vector<llama_seq_id> & seqs, const std::vector<int8_t> & out) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = seqs[i]; b.logits[i] = out[i];
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const int xt_np = env_i("XT_NP", 0);
    if (xt_np > 0) {
        params.n_parallel = xt_np;
    }
    if (env_i("XT_UNIFIED", 0) != 0) {
        params.kv_unified = true;
    }
    if (params.n_parallel < 1) {
        params.n_parallel = 1;
    }
    params.n_outputs_max         = 0;
    params.n_outputs_max_per_seq = 64;
    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const char * why = llama_tree1seq_unsupported(ctx);
    printf("tree1seq (np=%d, kv_unified=%d): %s\n", params.n_parallel, params.kv_unified ? 1 : 0, why ? why : "supported");
    if (why) {
        return 2;
    }

    const char * pf = getenv("XT_PROMPT");
    std::string text;
    if (pf) {
        std::ifstream f(pf);
        std::stringstream ss; ss << f.rdbuf(); text = ss.str();
    } else {
        for (int i = 0; i < 4000; ++i) text += "The quick brown fox jumps over the lazy dog number " + std::to_string(i) + ". ";
    }
    std::vector<llama_token> prompt = common_tokenize(ctx, text, true, false);
    const int target = env_i("XT_TARGET", 8192);
    if ((int) prompt.size() > target) prompt.resize(target);
    const int n_ctx_seq = (int) llama_n_ctx_seq(ctx);
    const int max_p = params.kv_unified ? (int) llama_n_ctx(ctx) / params.n_parallel : n_ctx_seq;
    if ((int) prompt.size() + 512 > max_p) prompt.resize(std::max(64, max_p - 512));
    printf("prompt %zu tokens, n_ctx %u (per_seq %d), n_parallel %d, n_batch %u, n_ubatch %u\n",
           prompt.size(), llama_n_ctx(ctx), n_ctx_seq, params.n_parallel, llama_n_batch(ctx), llama_n_ubatch(ctx));

    if (params.n_parallel > 1) {
        const int U = params.n_parallel;
        const int nb = (int) llama_n_batch(ctx);
        const int64_t t0 = ggml_time_us();
        auto argmax = [&](const float * lg) { return (llama_token) (std::max_element(lg, lg + n_vocab) - lg); };
        auto * mem = llama_get_memory(ctx);

        // Prefill each user with a slightly different prompt slice so users have distinct contexts & lengths
        std::vector<llama_token> anchors(U);
        std::vector<llama_pos>   pos0s(U);
        for (int u = 0; u < U; ++u) {
            const int len_u = std::max(64, (int) prompt.size() - u * 37);
            for (int i = 0; i < len_u; i += nb) {
                const int n = std::min(nb, len_u - i);
                std::vector<llama_token> tk(n);
                std::vector<llama_pos> ps(n);
                std::vector<int8_t> o(n, 0);
                for (int j = 0; j < n; ++j) {
                    // perturb a few tokens per user so their KV caches diverge completely
                    tk[j] = (j == 13 && u > 0) ? (llama_token) ((prompt[i + j] + u * 97) % n_vocab) : prompt[i + j];
                    ps[j] = i + j;
                }
                o[n - 1] = i + n == len_u;
                if (decode_rows(ctx, tk, ps, o, (llama_seq_id) u) != 0) {
                    fprintf(stderr, "MU prefill failed u=%d at %d\n", u, i);
                    return 1;
                }
            }
            anchors[u] = argmax(llama_get_logits_ith(ctx, -1));
            pos0s[u]   = (llama_pos) len_u;
        }
        printf("MU prefill (%d users) %.1f s\n", U, (ggml_time_us() - t0) / 1e6);

        std::mt19937 rng(env_i("XT_SEED", 1234));
        const int rounds = env_i("XT_ROUNDS", 4);
        const int ncols  = env_i("XT_COLS", 8);
        double worst_solo = 0.0, worst_commit = 0.0, worst_mixed = 0.0;
        int n_declined = 0, argmax_bad = 0;

        for (int r = 0; r < rounds; ++r) {
            // Build U distinct trees (different topologies, tokens, depths)
            std::vector<tree_t> trees(U);
            std::vector<llama_token> b_toks;
            std::vector<llama_pos>   b_pos;
            std::vector<llama_seq_id> b_seq;
            std::vector<int8_t>      b_out;
            for (int u = 0; u < U; ++u) {
                trees[u] = make_tree(rng, anchors[u], ncols, std::min(7, ncols - 1), std::min(n_vocab, 150000));
                if (!llama_tree1seq_set(ctx, (llama_seq_id) u, trees[u].parent.data(), ncols)) {
                    fprintf(stderr, "round %d u=%d: MU arm refused\n", r, u);
                    return 1;
                }
                for (int c = 0; c < ncols; ++c) {
                    b_toks.push_back(trees[u].tok[c]);
                    b_pos.push_back(pos0s[u] + trees[u].depth[c]);
                    b_seq.push_back((llama_seq_id) u);
                    b_out.push_back(1);
                }
            }
            if (decode_rows_multi(ctx, b_toks, b_pos, b_seq, b_out) != 0) {
                fprintf(stderr, "round %d: MU tree decode failed\n", r);
                return 1;
            }
            std::vector<std::vector<std::vector<float>>> tl(U, std::vector<std::vector<float>>(ncols, std::vector<float>(n_vocab)));
            for (int u = 0; u < U; ++u) {
                if (const char * dec = llama_tree1seq_declined(ctx, (llama_seq_id) u)) {
                    printf("round %d u=%d: DECLINED (%s)\n", r, u, dec);
                    n_declined++;
                }
                for (int c = 0; c < ncols; ++c) {
                    std::copy_n(llama_get_logits_ith(ctx, u * ncols + c), n_vocab, tl[u][c].data());
                }
            }
            // Commit distinct path lengths across users: u==0 -> 0-accept on even rounds / branch on odd, others varied
            std::vector<std::vector<int>> cpaths(U);
            std::vector<llama_token> nxts(U);
            for (int u = 0; u < U; ++u) {
                int cc = 0;
                if ((u + r) % 4 == 0) {
                    cc = 0; // 0-accept (root only)
                } else if ((u + r) % 4 == 1) {
                    cc = ncols - 1; // deepest / last branch col
                } else {
                    cc = 1 + (int) (rng() % (unsigned) (ncols - 1));
                }
                cpaths[u] = root_path(trees[u], cc);
                std::vector<int32_t> keep(cpaths[u].begin(), cpaths[u].end());
                if (!llama_tree1seq_commit(ctx, (llama_seq_id) u, keep.data(), (int32_t) keep.size())) {
                    fprintf(stderr, "round %d u=%d: MU commit failed\n", r, u);
                    return 1;
                }
                nxts[u] = argmax(tl[u][cc].data());
            }
            // Post-commit simultaneous decode for all U users
            std::vector<llama_token> c_toks;
            std::vector<llama_pos>   c_pos;
            std::vector<llama_seq_id> c_seq;
            std::vector<int8_t>      c_out(U, 1);
            for (int u = 0; u < U; ++u) {
                c_toks.push_back(nxts[u]);
                c_pos.push_back(pos0s[u] + (llama_pos) cpaths[u].size());
                c_seq.push_back((llama_seq_id) u);
            }
            if (decode_rows_multi(ctx, c_toks, c_pos, c_seq, c_out) != 0) {
                fprintf(stderr, "round %d: MU post-commit decode failed\n", r);
                return 1;
            }
            std::vector<std::vector<float>> after(U);
            for (int u = 0; u < U; ++u) {
                const float * lg = llama_get_logits_ith(ctx, u);
                after[u].assign(lg, lg + n_vocab);
            }

            // Verify zero cross-user leakage: replay user 0 and user U-1 SOLO (1 seq in batch) with exact same trees & commits!
            double r_solo = 0.0, r_commit = 0.0;
            for (int u : { 0, U - 1 }) {
                llama_memory_seq_rm(mem, (llama_seq_id) u, pos0s[u], -1);
                if (!llama_tree1seq_set(ctx, (llama_seq_id) u, trees[u].parent.data(), ncols)) {
                    fprintf(stderr, "round %d u=%d: solo replay arm failed\n", r, u);
                    return 1;
                }
                std::vector<llama_pos> ps(ncols);
                for (int c = 0; c < ncols; ++c) ps[c] = pos0s[u] + trees[u].depth[c];
                if (decode_rows(ctx, trees[u].tok, ps, std::vector<int8_t>(ncols, 1), (llama_seq_id) u) != 0) {
                    fprintf(stderr, "round %d u=%d: solo replay decode failed\n", r, u);
                    return 1;
                }
                for (int c = 0; c < ncols; ++c) {
                    const cmp_t m = compare(llama_get_logits_ith(ctx, c), tl[u][c].data(), n_vocab);
                    r_solo = std::max(r_solo, m.kld);
                    if (!m.argmax_same && m.gap >= 0.05) argmax_bad++;
                }
                std::vector<int32_t> keep(cpaths[u].begin(), cpaths[u].end());
                if (!llama_tree1seq_commit(ctx, (llama_seq_id) u, keep.data(), (int32_t) keep.size())) {
                    fprintf(stderr, "round %d u=%d: solo replay commit failed\n", r, u);
                    return 1;
                }
                if (decode_rows(ctx, { nxts[u] }, { pos0s[u] + (llama_pos) cpaths[u].size() }, { 1 }, (llama_seq_id) u) != 0) {
                    fprintf(stderr, "round %d u=%d: solo replay cont failed\n", r, u);
                    return 1;
                }
                const cmp_t mc = compare(llama_get_logits_ith(ctx, 0), after[u].data(), n_vocab);
                r_commit = std::max(r_commit, mc.kld);
                if (!mc.argmax_same && mc.gap >= 0.05) argmax_bad++;
            }
            for (int u = 0; u < U; ++u) {
                anchors[u] = nxts[u];
                pos0s[u]  += (llama_pos) cpaths[u].size() + 1;
            }
            worst_solo   = std::max(worst_solo, r_solo);
            worst_commit = std::max(worst_commit, r_commit);
            printf("MU round %d (%du x %d cols): solo-parity max KLD %.7f | post-commit max KLD %.7f | declined %d | argmax-bad %d\n",
                   r, U, ncols, r_solo, r_commit, n_declined, argmax_bad);
            fflush(stdout);
        }

        // Mixed batch check (user 0 = 8-row tree, user 1 = 1-token plain decode) + mid-stream cancellation of user U-1
        {
            const tree_t t0 = make_tree(rng, anchors[0], ncols, std::min(7, ncols - 1), std::min(n_vocab, 150000));
            if (!llama_tree1seq_set(ctx, 0, t0.parent.data(), ncols)) {
                fprintf(stderr, "mixed arm failed\n"); return 1;
            }
            std::vector<llama_token> m_toks = t0.tok;
            std::vector<llama_pos>   m_pos(ncols);
            std::vector<llama_seq_id> m_seq(ncols, 0);
            std::vector<int8_t>      m_out(ncols + 1, 1);
            for (int c = 0; c < ncols; ++c) m_pos[c] = pos0s[0] + t0.depth[c];
            const llama_token t1 = anchors[1];
            m_toks.push_back(t1); m_pos.push_back(pos0s[1]); m_seq.push_back(1);
            if (decode_rows_multi(ctx, m_toks, m_pos, m_seq, m_out) != 0) {
                fprintf(stderr, "mixed decode failed\n"); return 1;
            }
            if (const char * dec = llama_tree1seq_declined(ctx, 0)) {
                printf("mixed: seq 0 DECLINED (%s)\n", dec);
                n_declined++;
            }
            std::vector<std::vector<float>> ml(ncols, std::vector<float>(n_vocab));
            for (int c = 0; c < ncols; ++c) std::copy_n(llama_get_logits_ith(ctx, c), n_vocab, ml[c].data());
            std::vector<int32_t> k0{ 0 };
            if (!llama_tree1seq_commit(ctx, 0, k0.data(), 1)) { fprintf(stderr, "mixed commit failed\n"); return 1; }

            // Now arm user U-1 then cancel mid-stream (disarm + seq_rm), then replay seq 0 solo to verify zero interference
            if (!llama_tree1seq_set(ctx, (llama_seq_id) (U - 1), t0.parent.data(), ncols)) {
                fprintf(stderr, "cancel arm failed\n"); return 1;
            }
            llama_tree1seq_set(ctx, (llama_seq_id) (U - 1), nullptr, 0);
            llama_memory_seq_rm(mem, (llama_seq_id) (U - 1), -1, -1);

            llama_memory_seq_rm(mem, 0, pos0s[0], -1);
            if (!llama_tree1seq_set(ctx, 0, t0.parent.data(), ncols)) { fprintf(stderr, "mixed solo arm failed\n"); return 1; }
            std::vector<llama_pos> p0(ncols);
            for (int c = 0; c < ncols; ++c) p0[c] = pos0s[0] + t0.depth[c];
            if (decode_rows(ctx, t0.tok, p0, std::vector<int8_t>(ncols, 1), 0) != 0) { fprintf(stderr, "mixed solo decode failed\n"); return 1; }
            for (int c = 0; c < ncols; ++c) {
                worst_mixed = std::max(worst_mixed, compare(llama_get_logits_ith(ctx, c), ml[c].data(), n_vocab).kld);
            }
            llama_tree1seq_commit(ctx, 0, k0.data(), 1);
        }

        const bool ok = n_declined == 0 && argmax_bad == 0 && worst_solo <= 0.002 && worst_commit <= 0.002 && worst_mixed <= 0.002;
        printf("MU SUMMARY (%du, unified=%d): solo-parity max KLD %.7f, commit max KLD %.7f, mixed+cancel max KLD %.7f, declined %d, argmax-bad %d -> %s\n",
               U, params.kv_unified ? 1 : 0, worst_solo, worst_commit, worst_mixed, n_declined, argmax_bad, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    // prefill
    const int nb = (int) llama_n_batch(ctx);
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < (int) prompt.size(); i += nb) {
        const int n = std::min(nb, (int) prompt.size() - i);
        std::vector<llama_token> tk(prompt.begin() + i, prompt.begin() + i + n);
        std::vector<llama_pos> ps(n);
        std::vector<int8_t> o(n, 0);
        for (int j = 0; j < n; ++j) ps[j] = i + j;
        o[n - 1] = i + n == (int) prompt.size();
        if (decode_rows(ctx, tk, ps, o) != 0) { fprintf(stderr, "prefill decode failed at %d\n", i); return 1; }
    }
    printf("prefill %.1f s\n", (ggml_time_us() - t0) / 1e6);
    auto argmax = [&](const float * lg) { return (llama_token) (std::max_element(lg, lg + n_vocab) - lg); };
    llama_token anchor = argmax(llama_get_logits_ith(ctx, -1));
    llama_pos   pos0   = (llama_pos) prompt.size();

    std::mt19937 rng(env_i("XT_SEED", 1234));
    const int rounds = env_i("XT_ROUNDS", 6);
    const bool neg   = env_i("XT_NEG", 1) != 0;
    const int  ncols = env_i("XT_COLS", 32);
    int fail = 0;
    double worst_chain = 0.0, worst_branch = 0.0, worst_commit = 0.0, min_neg = INFINITY;
    int n_declined = 0, argmax_bad = 0;
    auto * mem = llama_get_memory(ctx);

    for (int r = 0; r < rounds; ++r) {
        const tree_t t = make_tree(rng, anchor, ncols, 7, std::min(n_vocab, 150000));
        const int n = (int) t.parent.size();
        int L = 0;
        while (L + 1 < n && t.parent[L + 1] == L) L++;

        // tree decode
        if (!llama_tree1seq_set(ctx, 0, t.parent.data(), n)) { fprintf(stderr, "round %d: arm refused\n", r); return 1; }
        std::vector<llama_pos> ps(n);
        for (int c = 0; c < n; ++c) ps[c] = pos0 + t.depth[c];
        if (decode_rows(ctx, t.tok, ps, std::vector<int8_t>(n, 1)) != 0) { fprintf(stderr, "round %d: tree decode failed\n", r); return 1; }
        const char * dec = llama_tree1seq_declined(ctx, 0);
        std::vector<std::vector<float>> tl(n, std::vector<float>(n_vocab));
        for (int c = 0; c < n; ++c) std::copy_n(llama_get_logits_ith(ctx, c), n_vocab, tl[c].data());
        // commit target: a random column's path (biased to branches), then decode the next token after it
        int cc = 1 + (int) (rng() % (unsigned) (n - 1));
        const auto cpath = root_path(t, cc);
        std::vector<int32_t> keep(cpath.begin(), cpath.end());
        const bool committed = llama_tree1seq_commit(ctx, 0, keep.data(), (int32_t) keep.size());
        std::vector<float> after;
        const llama_token nxt = argmax(tl[cc].data());
        if (committed) {
            if (decode_rows(ctx, { nxt }, { pos0 + (llama_pos) cpath.size() }, { 1 }) != 0) { fprintf(stderr, "post-commit decode failed\n"); return 1; }
            after.assign(llama_get_logits_ith(ctx, 0), llama_get_logits_ith(ctx, 0) + n_vocab);
        }
        // references: chain decode of each column's root path
        double kc_max = 0.0, kb_max = 0.0, kc_sum = 0.0, kb_sum = 0.0, dmax = 0.0;
        int nbad = 0, nbad_chain = 0, nb_cols = 0;
        double dmax_chain = 0.0;
        for (int c = 0; c < n; ++c) {
            llama_memory_seq_rm(mem, 0, pos0, -1);
            const auto p = root_path(t, c);
            std::vector<llama_token> tk; std::vector<llama_pos> pp; std::vector<int8_t> o;
            for (size_t j = 0; j < p.size(); ++j) { tk.push_back(t.tok[p[j]]); pp.push_back(pos0 + (llama_pos) j); o.push_back(j + 1 == p.size()); }
            if (decode_rows(ctx, tk, pp, o) != 0) { fprintf(stderr, "ref decode failed\n"); return 1; }
            const cmp_t m = compare(llama_get_logits_ith(ctx, -1), tl[c].data(), n_vocab);
            const bool chain = c <= L;
            (chain ? kc_max : kb_max) = std::max(chain ? kc_max : kb_max, m.kld);
            (chain ? kc_sum : kb_sum) += m.kld;
            nb_cols += chain ? 0 : 1;
            dmax = std::max(dmax, m.dmax);
            // chain columns (c <= L) come first and see only chain ancestors, so they measure the batch-width noise of
            // this model; a branch flip counts only when its gap is above twice that noise
            if (chain) {
                dmax_chain = std::max(dmax_chain, m.dmax);
                if (!m.argmax_same && m.gap >= 0.02) nbad_chain++;
            } else if (!m.argmax_same && m.gap >= std::max(0.02, 2.0 * dmax_chain)) {
                nbad++;
            }
        }
        // post-commit reference: path + next token as a chain
        double kcommit = -1.0;
        if (committed) {
            llama_memory_seq_rm(mem, 0, pos0, -1);
            std::vector<llama_token> tk; std::vector<llama_pos> pp; std::vector<int8_t> o;
            for (size_t j = 0; j < cpath.size(); ++j) { tk.push_back(t.tok[cpath[j]]); pp.push_back(pos0 + (llama_pos) j); o.push_back(0); }
            tk.push_back(nxt); pp.push_back(pos0 + (llama_pos) cpath.size()); o.push_back(1);
            if (decode_rows(ctx, tk, pp, o) != 0) { fprintf(stderr, "commit ref decode failed\n"); return 1; }
            kcommit = compare(llama_get_logits_ith(ctx, -1), after.data(), n_vocab).kld;
        }
        // negative control: same tokens and positions, branch columns re-parented to a sibling of their parent
        double kneg = -1.0;
        if (neg) {
            llama_memory_seq_rm(mem, 0, pos0, -1);
            std::vector<int32_t> bad = t.parent;
            std::vector<int> moved;
            for (int c = L + 1; c < n; ++c) {
                const int p = t.parent[c];
                for (int j = 1; j < c; ++j) {
                    if (j != p && t.depth[j] == t.depth[p] && j < c) { bad[c] = j; moved.push_back(c); break; }
                }
            }
            if (!moved.empty() && llama_tree1seq_set(ctx, 0, bad.data(), n) &&
                    decode_rows(ctx, t.tok, ps, std::vector<int8_t>(n, 1)) == 0) {
                kneg = 0.0;
                for (int c : moved) kneg += compare(tl[c].data(), llama_get_logits_ith(ctx, c), n_vocab).kld;
                kneg /= (double) moved.size();
                std::vector<int32_t> k0{0};
                llama_tree1seq_commit(ctx, 0, k0.data(), 1);
            }
        }
        // next round from the committed path (re-decoded as a chain so the cache holds exactly path + nxt)
        llama_memory_seq_rm(mem, 0, pos0, -1);
        {
            std::vector<llama_token> tk; std::vector<llama_pos> pp; std::vector<int8_t> o;
            for (size_t j = 0; j < cpath.size(); ++j) { tk.push_back(t.tok[cpath[j]]); pp.push_back(pos0 + (llama_pos) j); o.push_back(j + 1 == cpath.size()); }
            if (decode_rows(ctx, tk, pp, o) != 0) { fprintf(stderr, "advance decode failed\n"); return 1; }
            anchor = nxt;
            pos0  += (llama_pos) cpath.size();
        }
        n_declined += dec ? 1 : 0;
        argmax_bad += nbad;
        worst_chain  = std::max(worst_chain, kc_max);
        worst_branch = std::max(worst_branch, kb_max);
        if (kcommit >= 0) worst_commit = std::max(worst_commit, kcommit);
        if (kneg >= 0) min_neg = std::min(min_neg, kneg);
        printf("round %d: cols %d chain %d depth<=7 declined=%s | KLD chain max %.7f mean %.7f | branch max %.7f mean %.7f | "
               "max|dlogit| %.4f (chain %.4f) | argmax flips chain %d branch-bad %d | commit(%zu) %s KLD %.7f | neg-control mean KLD %.5f\n",
               r, n, L, dec ? dec : "no", kc_max, kc_sum / (L + 1), kb_max, nb_cols ? kb_sum / nb_cols : 0.0, dmax, dmax_chain, nbad_chain, nbad,
               cpath.size(), committed ? "ok" : "FAILED", kcommit, kneg);
        fflush(stdout);
        if (!committed && !dec) fail++;
    }
    // bounds scale with this model's own noise: the chain columns of the same tree batch against their chain re-decode
    const double floor = std::max(0.001, 2.0 * worst_chain);
    const bool ok_branch = worst_branch <= floor;
    const bool ok_commit = worst_commit <= floor;
    const bool ok_neg    = !neg || min_neg > 10.0 * std::max(0.001, worst_branch);
    printf("SUMMARY: chain KLD max %.7f, branch KLD max %.7f (bound %.5f) %s, commit KLD max %.7f %s, argmax bad %d, "
           "declined %d/%d, neg-control min %.5f %s\n",
           worst_chain, worst_branch, floor, ok_branch ? "OK" : "FAIL", worst_commit, ok_commit ? "OK" : "FAIL", argmax_bad,
           n_declined, rounds, min_neg, ok_neg ? "CAUGHT" : "NOT CAUGHT");
    const bool ok = fail == 0 && ok_branch && ok_commit && ok_neg && argmax_bad == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
