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
        const std::vector<int8_t> & out) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = out[i];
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
    params.n_parallel            = 1;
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
    printf("tree1seq: %s\n", why ? why : "supported");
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
    const int n_ctx = (int) llama_n_ctx(ctx);
    if ((int) prompt.size() + 512 > n_ctx) prompt.resize(n_ctx - 512);
    printf("prompt %zu tokens, n_ctx %d, n_batch %u, n_ubatch %u\n", prompt.size(), n_ctx, llama_n_batch(ctx), llama_n_ubatch(ctx));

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
