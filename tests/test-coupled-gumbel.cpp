// Noise-coupled speculation (LLAMA_SPEC_COUPLED_GUMBEL): pure CPU checks, no model.
//
// The target is a toy law (a function of the last token and the position) behind a real llama sampler chain that ends in the
// keyed Gumbel-max sampler. Plain decoding is compared token for token with rounds of coupled trees / chains built from a
// deliberately mismatched toy drafter. Also: hash parity with the CUDA header, tie rule, tree layout, block growth, prompt
// match, and that the coupling raises acceptance over the same scores with noise the target does not use.

#include "llama.h"
#include "sampling-hash.h"
#include "sampling.h"
#include "spec-lattice.h"
#include "spec-xtree.h"

#include "../ggml/src/ggml-cuda/coupled-gumbel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

namespace {

struct filter {
    float   temp;
    int32_t top_k;
    float   top_p;
    float   min_p;
};

llama_sampler_ptr make_chain(const filter & f, uint64_t seed) {
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(f.top_k));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(f.top_p, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(f.min_p, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp_ext(f.temp, 0.0f, 1.0f));
    llama_sampler_chain_add(chain.get(), common_sampler_init_keyed_dist(seed));
    return chain;
}

struct toy {
    static constexpr int V = 200;
    static constexpr int K = 16;
    static constexpr size_t STRIDE = K + K * K;

    float draft_noise = 0.8f; // logit error of the drafter

    static float logit(llama_token last, int pos, int i) {
        const double u = rtb::hash_uniform(77, (uint64_t) pos * 1000 + last, i);
        return (float) (12.0 * std::pow(u, 6.0));
    }

    static llama_token sample(llama_sampler * chain, llama_token last, int pos) {
        std::vector<llama_token_data> cur(V);
        for (int i = 0; i < V; ++i) {
            cur[i] = { i, logit(last, pos, i), 0.0f };
        }
        llama_token_data_array a = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(chain, &a);
        CHECK(a.selected >= 0);
        const llama_token t = a.data[a.selected].id;
        llama_sampler_accept(chain, t);
        return t;
    }

    // rows 1..n_pos after `last` at position pos: the K best tokens of a noisy view of the target, noisy K x K scores
    std::vector<float> lattice(llama_token last, int pos, int n_pos, std::mt19937 & rng) const {
        std::vector<float> buf(STRIDE * (n_pos + 1), 0.0f);
        std::normal_distribution<float> nd(0.0f, draft_noise);
        std::vector<llama_token> prev = { last };
        for (int i = 1; i <= n_pos; ++i) {
            float * row = buf.data() + STRIDE * i;
            std::vector<std::pair<float, int>> best(V);
            for (int t = 0; t < V; ++t) {
                float m = -INFINITY;
                for (size_t j = 0; j < std::min<size_t>(prev.size(), 3); ++j) {
                    m = std::max(m, logit(prev[j], pos + i - 1, t));
                }
                best[t] = { -(m + nd(rng)), t };
            }
            std::sort(best.begin(), best.end());
            std::vector<llama_token> ids(K);
            for (int c = 0; c < K; ++c) {
                ids[c] = best[c].second;
                row[c] = (float) ids[c];
            }
            for (int j = 0; j < K; ++j) {
                for (int c = 0; c < K; ++c) {
                    row[K + j * K + c] = logit(prev[i == 1 ? 0 : j], pos + i - 1, ids[c]) + nd(rng);
                }
            }
            prev = ids;
        }
        return buf;
    }
};

struct run_stats {
    int64_t rounds = 0, drawn_acc = 0, drawn_all = 0;
    std::vector<llama_token> out;
};

const std::vector<llama_token> k_prompt = { 5, 9, 5, 9, 5, 9, 11, 3, 5, 9 };

std::vector<llama_token> decode_plain(const filter & f, uint64_t seed, int n) {
    auto chain = make_chain(f, seed);
    for (const llama_token t : k_prompt) {
        llama_sampler_accept(chain.get(), t);
    }
    std::vector<llama_token> h = k_prompt;
    while ((int) h.size() < n) {
        h.push_back(toy::sample(chain.get(), h.back(), (int) h.size()));
    }
    return h;
}

enum draft_mode {
    DRAFT_TREE,
    DRAFT_CHAIN,
    DRAFT_ARGMAX, // the uncoupled control: the drafter's most likely path
};

// wrong_noise: the drafter scores with a key the target does not use
run_stats decode_spec(const toy & t, const filter & f, uint64_t seed, int n, draft_mode mode, bool wrong_noise, bool suffix) {
    std::mt19937 rng(1);
    run_stats st;
    auto chain = make_chain(f, seed);
    for (const llama_token x : k_prompt) {
        llama_sampler_accept(chain.get(), x);
    }
    auto & h = st.out;
    h = k_prompt;
    common_spec_xtree_suffix sfx;
    common_spec_xtree_calib  cal;
    while ((int) h.size() < n) {
        const int  pos = (int) h.size();
        const auto buf = t.lattice(h.back(), pos, 7, rng);
        const common_spec_xtree_lattice lat = { buf.data(), toy::STRIDE, toy::K, 7 };
        common_spec_xtree_params prm;
        prm.temp    = f.temp;
        prm.f_top_k = f.top_k;
        prm.f_top_p = f.top_p;
        prm.f_min_p = f.min_p;
        prm.calib   = &cal;
        prm.round   = (uint64_t) st.rounds;
        CHECK(common_sampler_chain_keyed_state(chain.get(), prm.noise_seed, prm.noise_pos));
        CHECK(prm.noise_seed == seed && prm.noise_pos == h.size()); // the prompt is counted
        if (wrong_noise) {
            prm.noise_seed += 1;
        }
        if (suffix) {
            sfx.sync(h.data(), h.size() - 1); // as the server: without the pending token
            prm.sfx = &sfx;
        }
        st.rounds++;
        if (mode == DRAFT_TREE) {
            const auto xt = common_spec_coupled_build(lat, h.back(), prm);
            CHECK(xt.coupled && xt.size() == 32 && common_tree1seq_valid(xt.tree, xt.chain.size()));
            const auto w = common_spec_xtree_walk(xt, [&](int32_t col, const std::vector<llama_token_data> * q, llama_token) {
                CHECK(q == nullptr);
                return toy::sample(chain.get(), xt.tree.tok[col], pos + xt.tree.depth[col]);
            }, nullptr);
            common_spec_xtree_observe_walk(cal, xt, w);
            st.drawn_acc += w.n_drawn_acc;
            st.drawn_all += w.n_drawn_acc + w.n_drawn_rej;
            h.insert(h.end(), w.tokens.begin(), w.tokens.end());
        } else {
            std::vector<llama_token> draft;
            std::vector<float>       take;
            if (mode == DRAFT_CHAIN) {
                common_spec_coupled_chain(lat, h.back(), prm, draft, take);
                CHECK(take.size() == draft.size());
            }
            for (int i = 1, slot = 0; mode == DRAFT_ARGMAX && i <= 7; ++i) {
                const float * row = buf.data() + toy::STRIDE * i;
                const float * sc  = row + toy::K + slot * toy::K;
                slot = (int) (std::max_element(sc, sc + toy::K) - sc);
                draft.push_back((llama_token) row[slot]);
            }
            CHECK(draft.size() == 7);
            for (size_t i = 0; i <= draft.size(); ++i) {
                const llama_token y = toy::sample(chain.get(), h.back(), (int) h.size());
                h.push_back(y);
                if (i == draft.size()) {
                    break;
                }
                st.drawn_all++;
                if (y != draft[i]) {
                    break;
                }
                st.drawn_acc++;
            }
        }
    }
    h.resize(n);
    return st;
}

void test_hash_parity() {
    std::mt19937_64 rng(42);
    int64_t n = 0;
    auto one = [&](uint64_t seed, uint64_t pos, int32_t id) {
        const uint64_t key = coupled_gumbel_row_key(seed, pos);
        const double ua = rtb::hash_uniform(seed, pos, id), ub = coupled_gumbel_uniform(key, id);
        const double ga = rtb::hash_gumbel(seed, pos, id),  gb = coupled_gumbel_noise(key, id);
        CHECK(std::memcmp(&ua, &ub, sizeof(ua)) == 0 && std::memcmp(&ga, &gb, sizeof(ga)) == 0);
        CHECK(ua > 0.0 && ua < 1.0 && std::isfinite(ga));
        n++;
    };
    for (const uint64_t seed : { (uint64_t) 0, (uint64_t) 1, (uint64_t) LLAMA_DEFAULT_SEED, UINT64_MAX }) {
        for (const uint64_t pos : { (uint64_t) 0, (uint64_t) 1, (uint64_t) 95600, UINT64_MAX }) {
            for (const int32_t id : { 0, 1, 262143, INT32_MAX }) {
                one(seed, pos, id);
            }
        }
    }
    for (int i = 0; i < 500000; ++i) {
        one(rng(), rng() % 200000, (int32_t) (rng() % 300000));
    }
    printf("hash parity: %lld keys bit-exact\n", (long long) n);
}

void test_ties() {
    // at |logit| = 1e18 a double cannot hold the noise, so equal logits tie exactly: the lowest id wins in any order
    std::vector<llama_token_data> cur = { { 40, 1e18f, 0 }, { 7, 1e18f, 0 }, { 19, 1e18f, 0 }, { 3, 1.0f, 0 }, { 1, -INFINITY, 0 } };
    std::mt19937 rng(3);
    for (int i = 0; i < 50; ++i) {
        std::shuffle(cur.begin(), cur.end(), rng);
        auto c = cur;
        llama_sampler_ptr s(common_sampler_init_keyed_dist(i));
        llama_token_data_array a = { c.data(), c.size(), -1, false };
        llama_sampler_apply(s.get(), &a);
        CHECK(a.data[a.selected].id == 7);
    }
    // drafter candidates with the same estimate: lowest id first
    const float row[6] = { 9.0f, 4.0f, -INFINITY, -INFINITY, 0.0f, 0.0f };
    std::vector<common_spec_coupled_cand> out;
    common_spec_coupled_row(row, 2, 0, 1, {}, LLAMA_TOKEN_NULL, 0, out);
    CHECK(out.empty()); // no finite score
}

void test_keyed_state() {
    uint64_t seed = 0, n = 0;
    auto a = make_chain({ 1.0f, 20, 0.95f, 0.0f }, 1234);
    for (int i = 0; i < 10; ++i) {
        llama_sampler_accept(a.get(), i);
    }
    llama_sampler_ptr b(llama_sampler_clone(a.get()));
    llama_sampler_accept(a.get(), 1);
    CHECK(common_sampler_chain_keyed_state(a.get(), seed, n) && seed == 1234 && n == 11);
    CHECK(common_sampler_chain_keyed_state(b.get(), seed, n) && seed == 1234 && n == 10);
    llama_sampler_ptr g(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    CHECK(!common_sampler_chain_keyed_state(g.get(), seed, n));
    llama_sampler_chain_add(g.get(), llama_sampler_init_greedy());
    CHECK(!common_sampler_chain_keyed_state(g.get(), seed, n) && !common_sampler_chain_keyed_state(nullptr, seed, n));
}

void test_identity() {
    int64_t n_cmp = 0;
    for (const float temp : { 0.0f, 0.3f, 0.7f, 1.0f, 1.5f, 2.0f }) {
        for (const filter & f : { filter{ temp, 20, 0.95f, 0.0f }, filter{ temp, 0, 1.0f, 0.0f }, filter{ temp, 64, 0.9f, 0.05f } }) {
            for (const float err : { 0.3f, 3.0f }) {
                toy t;
                t.draft_noise = err;
                const uint64_t seed = 100 + (uint64_t) (temp * 10);
                const auto ref = decode_plain(f, seed, 260);
                for (const bool wrong : { false, true }) {
                    CHECK(decode_spec(t, f, seed, 260, DRAFT_TREE,  wrong, true ).out == ref);
                    CHECK(decode_spec(t, f, seed, 260, DRAFT_CHAIN, wrong, false).out == ref);
                    n_cmp += 2 * 250;
                }
            }
        }
    }
    CHECK(decode_plain({ 1.0f, 20, 0.95f, 0.0f }, 1, 200) != decode_plain({ 1.0f, 20, 0.95f, 0.0f }, 2, 200));
    printf("identity: %lld tokens equal to plain decoding\n", (long long) n_cmp);
}

void test_lift() {
    const filter f = { 1.0f, 20, 0.95f, 0.0f };
    const toy t;
    const int n = 6000;
    const auto run = [&](const char * name, draft_mode mode, bool wrong) {
        const auto s = decode_spec(t, f, 9, n, mode, wrong, false);
        const double acc = (double) s.drawn_acc / (double) s.drawn_all;
        const double tpr = (double) (n - k_prompt.size()) / (double) s.rounds;
        printf("T=1 %-22s first-child acceptance %.3f, tokens/round %.2f\n", name, acc, tpr);
        return std::make_pair(acc, tpr);
    };
    const auto argmax  = run("uncoupled argmax chain", DRAFT_ARGMAX, false);
    const auto chain   = run("coupled chain",          DRAFT_CHAIN,  false);
    const auto tree    = run("coupled tree",           DRAFT_TREE,   false);
    const auto chain_w = run("chain, foreign noise",   DRAFT_CHAIN,  true);
    const auto tree_w  = run("tree, foreign noise",    DRAFT_TREE,   true);
    CHECK(chain.first > argmax.first + 0.03 && chain.second > argmax.second);
    CHECK(chain.first > chain_w.first + 0.03 && tree.second > tree_w.second);
    CHECK(tree.second > chain.second);
}

void test_layout() {
    std::mt19937 rng(5);
    const toy t;
    const auto buf = t.lattice(3, 50, 7, rng);
    const common_spec_xtree_lattice lat = { buf.data(), toy::STRIDE, toy::K, 7 };
    common_spec_xtree_params prm;
    prm.noise_seed = 8;
    prm.noise_pos  = 50;
    const auto a = common_spec_coupled_build(lat, 3, prm);
    const auto b = common_spec_coupled_build(lat, 3, prm);
    CHECK(a.size() == 32 && a.tree.tok == b.tree.tok && a.tree.parent == b.tree.parent && a.reach == b.reach);
    CHECK(common_tree1seq_valid(a.tree, a.chain.size()));
    for (size_t c = 1; c < a.size(); ++c) {
        const int32_t p = a.tree.parent[c];
        CHECK(a.reach[c] <= a.reach[p] && a.q[c].empty());
        CHECK(a.reach[a.drawn[p]] >= a.reach[c]); // the first child is the best one
    }
    CHECK(a.drawn[0] == 1 && a.chain[0] == a.tree.tok[1]);

    // the chain is the tree's leading path
    std::vector<llama_token> chain;
    std::vector<float> take;
    common_spec_coupled_chain(lat, 3, prm, chain, take);
    CHECK(chain.size() == 7 && std::equal(a.chain.begin(), a.chain.end(), chain.begin()));

    // verify cost picks the block size: free rows open all, dear rows stay at the first block
    common_lattice_cost flat, steep;
    flat.pts  = { { 8, 20.0f }, { 16, 20.0f }, { 24, 20.0f }, { 32, 20.0f } };
    flat.ema_count.assign(4, 1); // measured, so the prior cost per extra row does not apply
    steep.pts = { { 8, 20.0f }, { 32, 200.0f } };
    prm.cost = &steep;
    CHECK(common_spec_coupled_build(lat, 3, prm).size() == 8);
    prm.cost = &flat;
    CHECK(common_spec_coupled_build(lat, 3, prm).size() == 32);
    prm.cost  = &steep;
    prm.round = (uint64_t) common_spec_xtree_get_cfg().explore / 2; // scheduled exploration opens one more block
    CHECK(common_spec_coupled_build(lat, 3, prm).size() == 16);
}

void test_edges() {
    common_spec_xtree_params prm;
    prm.noise_seed = 4;
    CHECK(common_spec_coupled_build({}, 1, prm).size() == 0);
    std::vector<llama_token> chain;
    std::vector<float> take;
    common_spec_coupled_chain({}, 1, prm, chain, take);
    CHECK(chain.empty() && take.empty());

    // one candidate per row: a chain plus padding at the root
    const std::vector<float> one = { 0, 0, 21, 0.5f, 22, 0.5f, 23, 0.5f };
    prm.max_depth = 3;
    const common_spec_xtree_lattice l1 = { one.data(), 2, 1, 3 };
    const auto xt = common_spec_coupled_build(l1, 1, prm);
    CHECK(xt.chain == std::vector<llama_token>({ 21, 22, 23 }) && xt.size() == 8 && xt.n_pad == 4 && common_tree1seq_valid(xt.tree, 3));

    // nothing is drafted after an end-of-generation token
    prm.is_eog = [](llama_token t) { return t == 22; };
    CHECK(common_spec_coupled_build(l1, 1, prm).chain == std::vector<llama_token>({ 21, 22 }));
    common_spec_coupled_chain(l1, 1, prm, chain, take);
    CHECK(chain == std::vector<llama_token>({ 21, 22 }) && take.size() == 2);
    prm.is_eog = nullptr;

    // the depth cap of the single-sequence tree
    std::mt19937 rng(6);
    const auto buf = toy().lattice(3, 0, 12, rng);
    prm.max_depth = 8;
    const auto deep = common_spec_coupled_build({ buf.data(), toy::STRIDE, toy::K, 12 }, 3, prm);
    CHECK(*std::max_element(deep.tree.depth.begin(), deep.tree.depth.end()) <= 8);

    // a non-finite score never becomes a candidate
    const float row[6] = { 30, 31, NAN, 1.0f, 0.0f, 0.0f };
    std::vector<common_spec_coupled_cand> out;
    common_spec_coupled_row(row, 2, 0, 1, prm, LLAMA_TOKEN_NULL, 0, out);
    CHECK(out.size() == 1 && out[0].id == 31 && out[0].take > 0.0f && out[0].take < 1.0f);
}

void test_scores() {
    // the noise of a token far outside the drafter's nucleus is damped, the estimates leave room for unlisted tokens
    const int K = 4;
    std::vector<float> row = { 10, 11, 12, 13 };
    for (int j = 0; j < K; ++j) {
        row.insert(row.end(), { 5.0f, 4.0f, -8.0f, -9.0f });
    }
    common_spec_xtree_params full, cut;
    cut.f_top_p = 0.9f;
    double sum_full = 0.0, sum_cut = 0.0;
    std::vector<common_spec_coupled_cand> out;
    for (int s = 0; s < 2000; ++s) {
        for (auto * p : { &full, &cut }) {
            p->noise_seed = (uint64_t) s;
            common_spec_coupled_row(row.data(), K, 0, 1, *p, LLAMA_TOKEN_NULL, 0, out);
            CHECK(out.size() == 4);
            float z = 0.0f;
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(i == 0 || out[i].take <= out[i - 1].take);
                z += out[i].take;
                if (out[i].id == 12) {
                    (p == &full ? sum_full : sum_cut) += out[i].take;
                }
            }
            CHECK(z < 1.0f);
        }
    }
    CHECK(sum_cut < sum_full);

    // the prompt-match token: inside the lattice its estimate rises, outside it joins with slot -1
    common_spec_coupled_row(row.data(), K, 0, 1, full, 12, 10, out);
    CHECK(out.size() == 4 && std::count_if(out.begin(), out.end(), [](const auto & c) { return c.sfx && c.id == 12 && c.slot == 2; }) == 1);
    common_spec_coupled_row(row.data(), K, 0, 1, full, 99, 10, out);
    CHECK(out.size() == 5 && std::count_if(out.begin(), out.end(), [](const auto & c) { return c.sfx && c.id == 99 && c.slot == -1; }) == 1);
}

void test_suffix_and_calib() {
    // the history repeats 1 2 3 4 5; the drafter never lists those tokens, so the tree can only follow the prompt match
    std::vector<llama_token> hist;
    for (int i = 0; i < 40; ++i) {
        hist.push_back(1 + i % 5);
    }
    common_spec_xtree_suffix sfx;
    sfx.sync(hist.data(), hist.size() - 1); // the last one is the anchor
    std::vector<float> buf(toy::STRIDE * 8, 0.0f);
    for (int i = 1; i <= 7; ++i) {
        for (int c = 0; c < toy::K; ++c) {
            buf[toy::STRIDE * i + c] = (float) (100 + c);
        }
    }
    common_spec_xtree_params prm;
    prm.sfx = &sfx;
    int n_found = 0;
    for (prm.noise_seed = 0; prm.noise_seed < 100; ++prm.noise_seed) {
        const auto t = common_spec_coupled_build({ buf.data(), toy::STRIDE, toy::K, 7 }, hist.back(), prm);
        int32_t c = 0;
        for (int d = 0; d < 3 && c >= 0; ++d) {
            c = t.tree.child(c, 1 + d);
            CHECK(c < 0 || (t.pslot[c] == -1 && t.sfx_len[c] > 8));
        }
        n_found += c > 0;
    }
    printf("prompt match: a 3-token copy outside the lattice is in %d of 100 trees\n", n_found);
    CHECK(n_found >= 50);
    const auto xt = common_spec_coupled_build({ buf.data(), toy::STRIDE, toy::K, 7 }, hist.back(), prm);

    // the walk teaches the accept model: a target that never emits the best child pulls beta down
    common_spec_xtree_calib cal;
    for (int i = 0; i < 200; ++i) {
        const auto w = common_spec_xtree_walk(xt, [](int32_t, const std::vector<llama_token_data> *, llama_token) { return (llama_token) 777; }, nullptr);
        CHECK(w.tokens.size() == 1 && w.n_drawn_acc == 0 && w.n_drawn_rej == 1);
        common_spec_xtree_observe_walk(cal, xt, w);
    }
    CHECK(cal.beta(1) < 0.5f && cal.beta(3) == 1.0f);
}

} // namespace

int main() {
    test_hash_parity();
    test_ties();
    test_keyed_state();
    test_scores();
    test_layout();
    test_edges();
    test_suffix_and_calib();
    test_identity();
    test_lift();
    printf("test-coupled-gumbel: all OK\n");
    return 0;
}
