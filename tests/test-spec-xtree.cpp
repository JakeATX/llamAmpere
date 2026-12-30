// XTREE exactness: generations built from repeated exact-tree rounds must follow the target law token for token.
//
// A toy target p(. | context) (a function of the last token and the position) and a toy lattice drafter (k candidates
// per position, predecessor-conditioned scores, deliberately mismatched with p) drive common_spec_xtree_build and
// common_spec_xtree_walk with the server's own rejection rule (common_sampler_verify_pq). The joint law of the first T
// generated tokens is compared with the exact product of p by a chi-square test and the total-variation distance:
//   A  small vocab, joint (t1, t2, t3), trees up to 32 rows, prompt-match candidates from a repetitive history
//   B  vocab 200 with the request filter temp 1.0 / top_k 64 / top_p 0.95 applied by the llama samplers, joint (t1, t2)
//   C  prompt-match candidates that are always offered and often wrong, q sharpened and trimmed hard
//   N  negative control: a lossy accept rule (keep the drawn token whenever p(d) > 0) must FAIL the same test
//   S  the rate the tree-or-chain choice works with counts the tokens won on a branch, not only the chain's
// Also: tree layout checks (chain first, pre-order, distinct siblings, <= 32 rows, drawn child per node <= 1).

#include "llama.h"
#include "sampling.h"
#include "spec-xtree.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

namespace {

struct toy {
    int   V;
    int   K;
    bool  filter;        // temp 1.0 / top_k 64 / top_p 0.95 through the llama samplers
    float draft_noise;   // how far the drafter is from the target
    float sharp;         // drafter logit scale (> 1: over-confident)

    // target logits of the next token given the last token and the position (deterministic)
    void logits(llama_token last, int pos, std::vector<float> & out) const {
        out.resize(V);
        uint64_t h = 0x9e3779b97f4a7c15ull ^ ((uint64_t) (uint32_t) last * 0xbf58476d1ce4e5b9ull) ^ ((uint64_t) pos * 0x94d049bb133111ebull);
        for (int i = 0; i < V; ++i) {
            h ^= h >> 31; h *= 0xd6e8feb96cb4ab55ull; h ^= h >> 29;
            const double u = (double) (h >> 11) * (1.0 / 9007199254740992.0);
            // a few strong tokens and a long tail
            out[i] = (float) (3.0 * std::pow(u, 3.0) * (V > 50 ? 3.0 : 1.5) - 1.0 + ((i + last) % 7 == 0 ? 1.0 : 0.0));
        }
    }

    // the target law (normalized, filtered when asked)
    void law(llama_token last, int pos, std::vector<llama_token_data> & p) const {
        std::vector<float> l;
        logits(last, pos, l);
        p.resize(V);
        for (int i = 0; i < V; ++i) {
            p[i] = { i, l[i], 0.0f };
        }
        llama_token_data_array a = { p.data(), p.size(), -1, false };
        if (filter) {
            llama_sampler * tk = llama_sampler_init_top_k(64);
            llama_sampler * tp = llama_sampler_init_top_p(0.95f, 1);
            llama_sampler * tt = llama_sampler_init_temp(1.0f);
            llama_sampler_apply(tk, &a);
            llama_sampler_apply(tp, &a);
            llama_sampler_apply(tt, &a);
            llama_sampler_free(tk);
            llama_sampler_free(tp);
            llama_sampler_free(tt);
        }
        // softmax over the survivors
        float mx = -INFINITY;
        for (size_t i = 0; i < a.size; ++i) {
            mx = std::max(mx, a.data[i].logit);
        }
        double z = 0.0;
        for (size_t i = 0; i < a.size; ++i) {
            z += std::exp((double) a.data[i].logit - mx);
        }
        std::vector<llama_token_data> out(a.size);
        for (size_t i = 0; i < a.size; ++i) {
            out[i] = { a.data[i].id, a.data[i].logit, (float) (std::exp((double) a.data[i].logit - mx) / z) };
        }
        p = std::move(out);
    }

    // a lattice of n_pos rows for a draft from `last` at position `pos`: row i holds K candidates (the target's top ones
    // mixed with random ones) and K x K predecessor-conditioned scores (noisy target logits)
    void lattice(llama_token last, int pos, int n_pos, std::mt19937 & rng, std::vector<float> & buf, size_t & stride) const {
        stride = (size_t) K + (size_t) K * K;
        buf.assign(stride * (n_pos + 1), 0.0f);
        std::normal_distribution<float> nd(0.0f, draft_noise);
        std::vector<llama_token> prev_ids(K, last);
        for (int i = 1; i <= n_pos; ++i) {
            float * row = buf.data() + stride * i;
            // candidates: the best tokens after the previous row's first candidate, then random distinct ones
            std::vector<float> l;
            logits(prev_ids[0], pos + i - 1, l);
            std::vector<int> idx(V);
            for (int t = 0; t < V; ++t) idx[t] = t;
            std::partial_sort(idx.begin(), idx.begin() + std::min(V, K), idx.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::vector<llama_token> ids;
            for (int t = 0; t < V && (int) ids.size() < K / 2; ++t) ids.push_back(idx[t]);
            std::uniform_int_distribution<int> ud(0, V - 1);
            while ((int) ids.size() < K) {
                const int c = ud(rng);
                if (std::find(ids.begin(), ids.end(), c) == ids.end()) ids.push_back(c);
            }
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int c = 0; c < K; ++c) row[c] = (float) ids[c];
            for (int j = 0; j < K; ++j) {
                const llama_token pj = i == 1 ? last : prev_ids[j];
                std::vector<float> lj;
                logits(pj, pos + i - 1, lj);
                for (int c = 0; c < K; ++c) {
                    row[K + j * K + c] = sharp * lj[ids[c]] + nd(rng);
                }
            }
            prev_ids = ids;
        }
    }
};

llama_token draw(const std::vector<llama_token_data> & p, std::mt19937 & rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const auto & c : p) {
        u -= c.p;
        if (u < 0.0) return c.id;
    }
    return p.back().id;
}

struct run_cfg {
    const char * name;
    toy   tg;
    int   T;          // tokens per generation tested jointly
    int   n_gen;
    int   n_pos;      // lattice rows (max depth)
    bool  suffix;
    bool  lossy;      // negative control
    float ts_fixed;
    float trim_fixed;
    int   f_top_k;
    float f_top_p;
    int   max_drawn = -1; // -1 = cfg default, 0 = single-drawn (v5), >= 2 = multi-drawn
};

struct stats {
    double chi2 = 0.0; int df = 0; double tv = 0.0; double pval = 1.0;
    double tv_ref = 0.0; // TV of an iid sample of the same size drawn straight from p (the noise floor)
    double tok_per_round = 0.0; double rows = 0.0;
    common_spec_xtree_rate rate; double rate_ref = 0.0; long n_branch = 0; // case S
    long fixed_hits = 0, suffix_hits = 0, extra_drawn_hits = 0, rej = 0, acc = 0;
};

// upper tail of chi-square (Wilson-Hilferty)
double chi2_sf(double x, int k) {
    if (k <= 0) return 1.0;
    const double z = (std::cbrt(x / k) - (1.0 - 2.0 / (9.0 * k))) / std::sqrt(2.0 / (9.0 * k));
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

stats run(const run_cfg & rc, uint32_t seed) {
    const toy & tg = rc.tg;
    std::mt19937 rng_t(seed), rng_d(seed ^ 0x5bd1e995u), rng_l(seed ^ 0x1b873593u);
    common_sampler_pq_stats pqs;
    // a repetitive history for the prompt-match candidates
    common_spec_xtree_suffix sfx;
    std::vector<llama_token> hist;
    {
        std::mt19937 rh(seed + 7);
        std::uniform_int_distribution<int> ud(0, tg.V - 1);
        std::vector<llama_token> motif;
        for (int i = 0; i < 12; ++i) motif.push_back(ud(rh));
        for (int r = 0; r < 40; ++r) {
            for (auto t : motif) hist.push_back(t);
            hist.push_back(ud(rh));
        }
        hist.push_back(motif[0]);
    }
    const llama_token start = hist.back();
    hist.pop_back();
    sfx.sync(hist.data(), hist.size());
    common_spec_xtree_calib cal;

    std::map<std::vector<llama_token>, long> counts;
    stats st;
    long n_rounds = 0, n_tok = 0, n_rows = 0;
    double rate_w = 0.0;
    st.rate.last = 1;
    for (int g = 0; g < rc.n_gen; ++g) {
        std::vector<llama_token> gen;
        llama_token last = start;
        int pos = 0;
        while ((int) gen.size() < rc.T) {
            std::vector<float> lat;
            size_t stride = 0;
            tg.lattice(last, pos, rc.n_pos, rng_l, lat, stride);
            common_spec_xtree_lattice L;
            L.data = lat.data(); L.stride = stride; L.k = tg.K; L.n_pos = rc.n_pos;
            common_spec_xtree_params prm;
            prm.temp = 1.0f;
            prm.f_top_k = rc.f_top_k;
            prm.f_top_p = rc.f_top_p;
            prm.max_depth = rc.n_pos;
            prm.calib = &cal;
            prm.sfx = rc.suffix ? &sfx : nullptr;
            prm.ts_fixed = rc.ts_fixed;
            prm.trim_fixed = rc.trim_fixed;
            prm.max_drawn_override = rc.max_drawn;
            // the suffix index sees the generation so far as history (as the server's prompt does)
            std::vector<llama_token> h2 = hist;
            h2.insert(h2.end(), gen.begin(), gen.end());
            if (!gen.empty()) h2.pop_back(); // the anchor is not in the history yet
            if (rc.suffix) sfx.sync(h2.data(), h2.size());
            const common_spec_xtree xt = common_spec_xtree_build(L, last, prm, rng_d);
            CHECK(xt.size() >= 2);
            CHECK((int32_t) xt.size() <= common_spec_xtree_get_cfg().max_rows);
            CHECK(common_tree1seq_valid(xt.tree, xt.chain.size()));
            for (size_t c = 0; c < xt.size(); ++c) {
                if (xt.drawn[c] >= 0) {
                    CHECK(xt.tree.parent[xt.drawn[c]] == (int32_t) c);
                    CHECK(!xt.q[c].empty());
                }
            }
            for (size_t i = 0; i < xt.chain.size(); ++i) {
                CHECK(xt.tree.tok[i + 1] == xt.chain[i]);
                CHECK(xt.drawn[i] == (int32_t) i + 1);
            }
            n_rows += (long) xt.size();
            // columns' contexts: path tokens from the anchor
            auto col_last = [&](int32_t col) { return xt.tree.tok[col]; };
            const auto w = common_spec_xtree_walk(xt,
                [&](int32_t col, const std::vector<llama_token_data> * q, llama_token d) {
                    std::vector<llama_token_data> p;
                    tg.law(col_last(col), pos + xt.tree.depth[col], p);
                    const llama_token x = draw(p, rng_t);
                    llama_token y = x;
                    if (q) {
                        if (rc.lossy) {
                            bool in_p = false;
                            for (const auto & c : p) in_p = in_p || (c.id == d && c.p > 0.0f);
                            y = in_p ? d : x;
                        } else if ((size_t) col < xt.drawn_cols.size() && xt.drawn_cols[col].size() >= 2 &&
                                xt.drawn_q[col].size() == xt.drawn_cols[col].size()) {
                            llama_token_data_array pa = { p.data(), p.size(), -1, false };
                            std::vector<llama_token> ds;
                            ds.reserve(xt.drawn_cols[col].size());
                            for (const int32_t dc : xt.drawn_cols[col]) {
                                ds.push_back(xt.tree.tok[dc]);
                            }
                            y = common_sampler_verify_pq_multi(pa, xt.drawn_q[col], ds, x, rng_t, pqs).id;
                        } else {
                            llama_token_data_array pa = { p.data(), p.size(), -1, false };
                            y = common_sampler_verify_pq(pa, *q, d, x, rng_t, false, pqs).id;
                        }
                        common_spec_xtree_observe(cal, xt, col, p.data(), p.size());
                    }
                    return y;
                },
                [](llama_token) { return false; });
            CHECK(!w.tokens.empty());
            CHECK(w.cols.size() + 1 == w.tokens.size());
            for (size_t j = 0; j < w.cols.size(); ++j) {
                CHECK(xt.tree.tok[w.cols[j]] == w.tokens[j]);
                CHECK(xt.tree.parent[w.cols[j]] == (j == 0 ? 0 : w.cols[j - 1]));
            }
            st.fixed_hits       += w.n_fixed_hit;
            st.suffix_hits      += w.n_suffix_hit;
            st.extra_drawn_hits += w.n_drawn_extra_hit;
            st.acc += w.n_drawn_acc;
            st.rej += w.n_drawn_rej;
            n_rounds++;
            n_tok += (long) w.tokens.size();
            {   // report the round as the server does: the chain's part and the branch after it, one ms a round
                const size_t k = w.n_chain_accepted(xt.chain.size());
                const int32_t n_branch = (int32_t) (w.cols.size() - k);
                st.rate.observe((int32_t) k + 1, n_branch, 1.0f);
                st.n_branch += n_branch;
                st.rate_ref  = st.rate_ref * 0.995 + (double) w.tokens.size();
                rate_w       = rate_w * 0.995 + 1.0;
            }
            for (auto t : w.tokens) {
                gen.push_back(t);
            }
            pos += (int) w.tokens.size();
            last = gen.back();
        }
        gen.resize(rc.T);
        counts[gen]++;
    }
    st.tok_per_round = (double) n_tok / n_rounds;
    st.rate_ref /= rate_w;
    st.rows = (double) n_rows / n_rounds;

    // exact law of the first T tokens
    std::map<std::vector<llama_token>, double> expect;
    std::vector<std::pair<std::vector<llama_token>, double>> frontier = { { {}, 1.0 } };
    for (int t = 0; t < rc.T; ++t) {
        std::vector<std::pair<std::vector<llama_token>, double>> next;
        for (const auto & [pre, pr] : frontier) {
            std::vector<llama_token_data> p;
            tg.law(pre.empty() ? start : pre.back(), (int) pre.size(), p);
            for (const auto & c : p) {
                if (c.p <= 0.0f) continue;
                auto v = pre; v.push_back(c.id);
                next.push_back({ v, pr * c.p });
            }
        }
        frontier = std::move(next);
    }
    double other_e = 0.0; long other_o = 0;
    long seen_in_support = 0;
    for (const auto & [seqv, pr] : frontier) {
        const double e = pr * rc.n_gen;
        const long   o = counts.count(seqv) ? counts[seqv] : 0;
        seen_in_support += o;
        st.tv += std::fabs((double) o / rc.n_gen - pr);
        if (e >= 5.0) {
            st.chi2 += (o - e) * (o - e) / e;
            st.df++;
        } else {
            other_e += e;
            other_o += o;
        }
    }
    // anything outside the support counts against the test with expectation ~0
    const long outside = rc.n_gen - seen_in_support;
    st.tv += (double) outside / rc.n_gen;
    other_o += outside;
    if (other_e > 0.0) {
        st.chi2 += (other_o - other_e) * (other_o - other_e) / std::max(other_e, 1e-9);
        st.df++;
    } else if (other_o > 0) {
        st.chi2 += 1e9;
    }
    st.tv *= 0.5;
    st.df = std::max(1, st.df - 1);
    {
        // reference: n_gen generations drawn token by token from p, same TV statistic
        std::mt19937 rr(seed ^ 0xabcdef01u);
        std::map<std::vector<llama_token>, long> rc_counts;
        for (int g = 0; g < rc.n_gen; ++g) {
            std::vector<llama_token> pre;
            for (int t = 0; t < rc.T; ++t) {
                std::vector<llama_token_data> p;
                tg.law(pre.empty() ? start : pre.back(), (int) pre.size(), p);
                pre.push_back(draw(p, rr));
            }
            rc_counts[pre]++;
        }
        for (const auto & [seqv, pr] : frontier) {
            const long o = rc_counts.count(seqv) ? rc_counts[seqv] : 0;
            st.tv_ref += std::fabs((double) o / rc.n_gen - pr);
        }
        st.tv_ref *= 0.5;
    }
    st.pval = chi2_sf(st.chi2, st.df);
    return st;
}

} // namespace

int main() {
    // growth thresholds that open most trees to 16..32 rows, so wide trees are what is tested
    set_env("LLAMA_SPEC_XTREE_GROW", "0.002,0.05,0.1,0.002");
    set_env("LLAMA_SPEC_XTREE_FIXED", "4");
    set_env("LLAMA_SPEC_XTREE_SUFFIX_SCAN", "64");

    const int n_big = std::getenv("XTREE_TEST_N") ? std::atoi(std::getenv("XTREE_TEST_N")) : 100000;

    std::vector<run_cfg> runs = {
        { "A small vocab, joint t1..t3, suffix on",          { 9, 6, false, 0.8f, 1.3f }, 3, n_big,     7, true,  false, -1.0f, -1.0f, 0, 1.0f },
        { "B vocab 200, temp1/top_k64/top_p0.95, joint t1..t2", { 200, 32, true, 1.0f, 1.0f }, 2, n_big, 7, true,  false, -1.0f, -1.0f, 64, 0.95f },
        { "C suffix-heavy, q ts 0.6 trim 0.05",              { 7, 5, false, 2.0f, 0.5f }, 3, n_big,     8, true,  false, 0.6f, 0.05f, 0, 1.0f },
        // fitted q table + ranked fixed children + prompt-match children outside the lattice (predecessor-mixture rows)
        { "D suffix-heavy, fitted q table",                  { 7, 5, false, 2.0f, 0.5f }, 3, n_big,     8, true,  false, -1.0f, -1.0f, 0, 1.0f },
    };
    bool ok = true;
    for (const auto & rc : runs) {
        const stats s = run(rc, 1234);
        const bool pass = s.pval > 1e-4 && s.tv < 1.25 * s.tv_ref + 0.003;
        printf("%-52s n=%d chi2=%.1f df=%d p=%.4f TV=%.4f (iid ref %.4f) tok/round=%.2f rows=%.1f acc=%ld rej=%ld fixed_hits=%ld suffix_hits=%ld %s\n",
               rc.name, rc.n_gen, s.chi2, s.df, s.pval, s.tv, s.tv_ref, s.tok_per_round, s.rows, s.acc, s.rej, s.fixed_hits, s.suffix_hits,
               pass ? "PASS" : "FAIL");
        ok = ok && pass && s.fixed_hits > 0;
        if (rc.suffix && (std::string(rc.name).rfind("C", 0) == 0 || std::string(rc.name).rfind("D", 0) == 0)) {
            ok = ok && s.suffix_hits > 0;
        }
    }
    // negative control: the test must catch a biased accept rule
    {
        run_cfg rc = runs[0];
        rc.name  = "N negative control (lossy accept)";
        rc.lossy = true;
        rc.n_gen = std::min(n_big, 60000);
        const stats s = run(rc, 99);
        const bool caught = s.pval < 1e-6 && s.tv > 1.25 * s.tv_ref + 0.003;
        printf("%-52s n=%d chi2=%.1f df=%d p=%.2g TV=%.4f (iid ref %.4f) -> %s\n", rc.name, rc.n_gen, s.chi2, s.df, s.pval, s.tv, s.tv_ref,
               caught ? "CAUGHT (expected)" : "NOT CAUGHT");
        ok = ok && caught;
    }
    // Multi-user (2u and 4u) uniform 8-row XTREE exactness & isolation check:
    // verifies min_rows_override=max_rows_override=8 produces exact 8-row trees per user, exact target law,
    // and bit-identical tokens for user 0 vs user 0 run solo.
    {
        CHECK(!common_spec_xtree_mu_on()); // opt-in for v0.9.4.1 (LLAMA_SPEC_XTREE_MU=1)
        CHECK(common_spec_xtree_mu_rows() == 8);
        const toy tg = { 9, 6, false, 0.8f, 1.3f };
        const int n_mu_gen = std::min(n_big, 25000);
        auto run_mu_user = [&](int n_users, uint32_t base_seed, std::vector<std::vector<llama_token>> & user0_trace, stats & st0) {
            std::vector<std::mt19937> rng_t, rng_d, rng_l;
            std::vector<common_spec_xtree_calib> cal((size_t) n_users);
            std::vector<common_spec_xtree_suffix> sfx((size_t) n_users);
            std::vector<std::vector<llama_token>> hist((size_t) n_users);
            std::vector<llama_token> start((size_t) n_users);
            common_sampler_pq_stats pqs;
            for (int u = 0; u < n_users; ++u) {
                const uint32_t su = base_seed + (uint32_t) u * 7919u;
                rng_t.emplace_back(su);
                rng_d.emplace_back(su ^ 0x5bd1e995u);
                rng_l.emplace_back(su ^ 0x1b873593u);
                std::mt19937 rh(su + 7);
                std::uniform_int_distribution<int> ud(0, tg.V - 1);
                std::vector<llama_token> motif;
                for (int i = 0; i < 10; ++i) motif.push_back(ud(rh));
                for (int r = 0; r < 20; ++r) {
                    for (auto t : motif) hist[u].push_back(t);
                    hist[u].push_back(ud(rh));
                }
                start[u] = hist[u].back();
                hist[u].pop_back();
                sfx[u].sync(hist[u].data(), hist[u].size());
            }
            std::map<std::vector<llama_token>, long> counts0;
            user0_trace.clear();
            long n_rounds = 0, n_tok = 0, n_rows = 0;
            for (int g = 0; g < n_mu_gen; ++g) {
                std::vector<std::vector<llama_token>> gens((size_t) n_users);
                std::vector<llama_token> last = start;
                std::vector<int> pos((size_t) n_users, 0);
                while (true) {
                    bool any_left = false;
                    for (int u = 0; u < n_users; ++u) {
                        if ((int) gens[u].size() < 3) any_left = true;
                    }
                    if (!any_left) break;
                    // Build all active users' 8-row trees concurrently
                    for (int u = 0; u < n_users; ++u) {
                        if ((int) gens[u].size() >= 3) continue;
                        std::vector<float> lat;
                        size_t stride = 0;
                        tg.lattice(last[u], pos[u], 7, rng_l[u], lat, stride);
                        common_spec_xtree_lattice L{ lat.data(), stride, tg.K, 7 };
                        common_spec_xtree_params prm;
                        prm.temp = 1.0f;
                        prm.max_depth = 7;
                        prm.calib = &cal[u];
                        prm.sfx = &sfx[u];
                        prm.min_rows_override = 8;
                        prm.max_rows_override = 8;
                        std::vector<llama_token> h2 = hist[u];
                        h2.insert(h2.end(), gens[u].begin(), gens[u].end());
                        if (!gens[u].empty()) h2.pop_back();
                        sfx[u].sync(h2.data(), h2.size());
                        const common_spec_xtree xt = common_spec_xtree_build(L, last[u], prm, rng_d[u]);
                        CHECK(xt.size() == 8);
                        CHECK(common_tree1seq_valid(xt.tree, xt.chain.size()));
                        const auto w = common_spec_xtree_walk(xt,
                            [&](int32_t col, const std::vector<llama_token_data> * q, llama_token d) {
                                std::vector<llama_token_data> p;
                                tg.law(xt.tree.tok[col], pos[u] + xt.tree.depth[col], p);
                                const llama_token x = draw(p, rng_t[u]);
                                llama_token y = x;
                                if (q != nullptr && !q->empty() && d != LLAMA_TOKEN_NULL) {
                                    llama_token_data_array pa = { p.data(), p.size(), -1, false };
                                    if ((size_t) col < xt.drawn_cols.size() && xt.drawn_cols[col].size() >= 2 &&
                                            xt.drawn_q[col].size() == xt.drawn_cols[col].size()) {
                                        std::vector<llama_token> ds;
                                        ds.reserve(xt.drawn_cols[col].size());
                                        for (const int32_t dc : xt.drawn_cols[col]) {
                                            ds.push_back(xt.tree.tok[dc]);
                                        }
                                        y = common_sampler_verify_pq_multi(pa, xt.drawn_q[col], ds, x, rng_t[u], pqs).id;
                                    } else {
                                        y = common_sampler_verify_pq(pa, *q, d, x, rng_t[u], false, pqs, nullptr, {}).id;
                                    }
                                }
                                common_spec_xtree_observe(cal[u], xt, col, p.data(), p.size());
                                return y;
                            },
                            [&](llama_token) { return false; });
                        if (u == 0) {
                            n_rounds++;
                            n_tok += (long) w.tokens.size();
                            n_rows += (long) xt.size();
                            st0.acc += w.n_drawn_acc;
                            st0.rej += w.n_drawn_rej;
                            st0.fixed_hits += w.n_fixed_hit;
                            st0.suffix_hits += w.n_suffix_hit;
                        }
                        for (llama_token y : w.tokens) {
                            if ((int) gens[u].size() < 3) gens[u].push_back(y);
                            last[u] = y;
                            pos[u]++;
                        }
                    }
                }
                counts0[gens[0]]++;
                if (g < 256) user0_trace.push_back(gens[0]);
            }
            st0.tok_per_round = (double) n_tok / std::max(1L, n_rounds);
            st0.rows = (double) n_rows / std::max(1L, n_rounds);
            // Exact joint law check for user 0
            std::map<std::vector<llama_token>, double> frontier;
            frontier[{}] = 1.0;
            for (int t = 0; t < 3; ++t) {
                std::map<std::vector<llama_token>, double> next;
                for (const auto & [pre, pr] : frontier) {
                    std::vector<llama_token_data> p;
                    tg.law(pre.empty() ? start[0] : pre.back(), t, p);
                    for (const auto & c : p) {
                        auto v = pre; v.push_back(c.id); next[v] += pr * c.p;
                    }
                }
                frontier = std::move(next);
            }
            double other_e = 0.0; long other_o = 0;
            for (const auto & [seqv, pr] : frontier) {
                const double e = pr * n_mu_gen;
                const long o = counts0.count(seqv) ? counts0[seqv] : 0;
                st0.tv += std::fabs((double) o / n_mu_gen - pr);
                if (e >= 5.0) { st0.chi2 += (o - e) * (o - e) / e; st0.df++; }
                else { other_e += e; other_o += o; }
            }
            if (other_e > 0.0) { st0.chi2 += (other_o - other_e) * (other_o - other_e) / std::max(other_e, 1e-9); st0.df++; }
            st0.tv *= 0.5;
            st0.df = std::max(1, st0.df - 1);
            st0.pval = chi2_sf(st0.chi2, st0.df);
        };
        std::vector<std::vector<llama_token>> t_solo, t_2u, t_4u;
        stats s_solo, s_2u, s_4u;
        run_mu_user(1, 5678, t_solo, s_solo);
        run_mu_user(2, 5678, t_2u,   s_2u);
        run_mu_user(4, 5678, t_4u,   s_4u);
        const bool pass_iso = (t_solo == t_2u) && (t_solo == t_4u);
        const bool pass_law = s_4u.pval > 1e-4 && s_4u.rows == 8.0 && s_4u.fixed_hits > 0;
        printf("%-52s n=%d chi2=%.1f df=%d p=%.4f TV=%.4f rows=%.1f tok/r=%.2f iso(1u==2u==4u)=%s %s\n",
               "M multi-user 2u/4u 8-row XTREE exactness+isolation", n_mu_gen, s_4u.chi2, s_4u.df, s_4u.pval, s_4u.tv,
               s_4u.rows, s_4u.tok_per_round, pass_iso ? "EXACT" : "DIFF", (pass_iso && pass_law) ? "PASS" : "FAIL");
        ok = ok && pass_iso && pass_law;
    }
    // Case X: Multi-drawn (4 sequential without-replacement drawn children) vs Single-drawn (v5) 100K exactness + gain check
    {
        run_cfg rc0 = { "X0 single-drawn v5 baseline (max_drawn=0)",    { 12, 8, false, 0.7f, 1.1f }, 3, n_big, 7, true, false, -1.0f, -1.0f, 0, 1.0f, 0 };
        run_cfg rc4 = { "X4 multi-drawn v6 exact (max_drawn=4)",        { 12, 8, false, 0.7f, 1.1f }, 3, n_big, 7, true, false, -1.0f, -1.0f, 0, 1.0f, 4 };
        const stats s0 = run(rc0, 7777);
        const stats s4 = run(rc4, 7777);
        const bool p0 = s0.pval > 1e-4 && s0.tv < 1.25 * s0.tv_ref + 0.003;
        const bool p4 = s4.pval > 1e-4 && s4.tv < 1.25 * s4.tv_ref + 0.003 && s4.extra_drawn_hits > 0 && s4.tok_per_round > s0.tok_per_round;
        printf("%-52s n=%d chi2=%.1f df=%d p=%.4f TV=%.4f tok/r=%.3f rows=%.1f %s\n",
               rc0.name, rc0.n_gen, s0.chi2, s0.df, s0.pval, s0.tv, s0.tok_per_round, s0.rows, p0 ? "PASS" : "FAIL");
        printf("%-52s n=%d chi2=%.1f df=%d p=%.4f TV=%.4f tok/r=%.3f rows=%.1f extra_drawn_hits=%ld %s\n",
               rc4.name, rc4.n_gen, s4.chi2, s4.df, s4.pval, s4.tv, s4.tok_per_round, s4.rows, s4.extra_drawn_hits, p4 ? "PASS" : "FAIL");
        ok = ok && p0 && p4;
        // Case S: the tree-or-chain choice must be told every token of a tree round, those won on a branch too
        const bool ps = s0.n_branch > 0 && s0.rate.n[0] == 0 && std::fabs(s0.rate.tpm[1] - s0.rate_ref) < 1e-6 * s0.rate_ref;
        printf("%-52s branch tokens=%ld reported tok/r=%.4f committed tok/r=%.4f %s\n", "S tree rounds report all tokens to the selector",
               s0.n_branch, s0.rate.tpm[1], s0.rate_ref, ps ? "PASS" : "FAIL");
        ok = ok && ps;
    }
    printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
