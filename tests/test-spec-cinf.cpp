// CINF (calibrated copy gate) + LLAMA_SPEC_SUFFIX (suffix-automaton match finder) for the hybrid copy relay.
// Pure tests, no model: automaton vs brute force, rebuild on rollback, recency, the off path, the gate's decisions.
#undef NDEBUG

#include "speculative-cinf.h"
#include "speculative-hybrid-ngram.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

typedef std::vector<llama_token> toks;

// longest L such that (hist[n-L+1, n) ++ id_last) also ends at some e <= n-1 inside hist
static int32_t brute_len(const toks & h, llama_token id_last) {
    const int32_t n = (int32_t) h.size();
    int32_t best = 0;
    for (int32_t e = 0; e < n; ++e) {
        if (h[e] != id_last) {
            continue;
        }
        int32_t L = 1;
        while (e - L >= 0 && n - L >= 0 && h[e - L] == h[n - L]) {
            ++L;
        }
        best = std::max(best, L);
    }
    return best;
}

static bool occurs_at(const toks & h, llama_token id_last, int32_t L, int32_t e) {
    const int32_t n = (int32_t) h.size();
    if (e < 0 || e >= n || e - L + 1 < 0 || h[e] != id_last) {
        return false;
    }
    for (int32_t j = 1; j < L; ++j) {
        if (h[e - j] != h[n - j]) {
            return false;
        }
    }
    return true;
}

static void test_automaton_brute() {
    std::mt19937 rng(1234);
    for (int alpha : { 2, 3, 5, 50 }) {
        for (int rep = 0; rep < 6; ++rep) {
            toks h;
            common_spec_suffix_automaton sam;
            const int n_max = 300;
            for (int n = 0; n < n_max; ++n) {
                assert(sam.update(h.data(), (int32_t) h.size(), 1 << 20));
                for (int q = 0; q < 3; ++q) {
                    const llama_token c = (llama_token) (rng() % alpha);
                    int32_t next = -1;
                    const int32_t L = sam.match(c, &next);
                    const int32_t B = brute_len(h, c);
                    assert(L == B);
                    if (L > 0) {
                        assert(next >= 1 && next <= (int32_t) h.size());
                        assert(occurs_at(h, c, L, next - 1));
                    } else {
                        assert(next == -1);
                    }
                }
                h.push_back((llama_token) (rng() % alpha));
            }
        }
    }
    printf("  automaton == brute force: OK\n");
}

static void test_automaton_rollback() {
    std::mt19937 rng(99);
    toks h;
    for (int i = 0; i < 200; ++i) {
        h.push_back((llama_token) (rng() % 4));
    }
    common_spec_suffix_automaton sam;
    assert(sam.update(h.data(), 200, 1 << 20));
    // shrink (context shift / new request with a shared prefix): rebuild must equal a fresh build
    toks h2(h.begin(), h.begin() + 120);
    for (int i = 0; i < 60; ++i) {
        h2.push_back((llama_token) (rng() % 4));
    }
    assert(sam.update(h2.data(), (int32_t) h2.size(), 1 << 20));
    common_spec_suffix_automaton fresh;
    assert(fresh.update(h2.data(), (int32_t) h2.size(), 1 << 20));
    for (llama_token c = 0; c < 4; ++c) {
        int32_t n1 = -1, n2 = -1;
        assert(sam.match(c, &n1) == fresh.match(c, &n2));
        assert(sam.match(c, &n1) == brute_len(h2, c));
    }
    // same length, changed last token
    toks h3 = h2;
    h3.back() = (llama_token) ((h3.back() + 1) % 4);
    assert(sam.update(h3.data(), (int32_t) h3.size(), 1 << 20));
    for (llama_token c = 0; c < 4; ++c) {
        int32_t n1 = -1;
        assert(sam.match(c, &n1) == brute_len(h3, c));
    }
    // over the bound: no answers, and the caller falls back
    common_spec_suffix_automaton small;
    assert(!small.update(h.data(), 200, 100));
    assert(!small.update(h.data(), 200, 100));
    printf("  automaton rollback / rebuild / bound: OK\n");
}

static void test_automaton_recency() {
    // A B C x A B C y A B | id_last C  -> the newest occurrence continues with y
    const toks h = { 1, 2, 3, 10, 1, 2, 3, 11, 1, 2 };
    common_spec_suffix_automaton sam;
    assert(sam.update(h.data(), (int32_t) h.size(), 1 << 20));
    int32_t next = -1;
    const int32_t L = sam.match(3, &next);
    assert(L == 3);
    assert(next == 7 && h[(size_t) next] == 11);
    printf("  automaton prefers the newest occurrence: OK\n");
}

static common_spec_hybrid_ngram_params hcfg() {
    common_spec_hybrid_ngram_params p;
    p.enabled = true;
    return p;
}

// off path: cx == nullptr and cx with both flags off give the same spans and controller state
static void test_off_identical() {
    std::mt19937 rng(7);
    toks base;
    for (int i = 0; i < 600; ++i) {
        base.push_back((llama_token) (rng() % 30));
    }
    // copy-heavy tail: repeat chunks of the base
    toks h = base;
    for (int r = 0; r < 20; ++r) {
        const int s = rng() % 500;
        for (int j = 0; j < 40; ++j) {
            h.push_back(base[(size_t) (s + j)]);
        }
    }
    const auto cfg = hcfg();
    common_spec_cinf_params off;
    common_spec_hybrid_ngram_state a, b;
    a.reset();
    b.reset();
    for (int32_t n = 600; n + 1 < (int32_t) h.size(); n += 3) {
        const auto sa = a.propose(cfg, h.data(), n, h[(size_t) n], 31, -1);
        const auto sb = b.propose(cfg, h.data(), n, h[(size_t) n], 31, -1, &off);
        assert(sa == sb);
        int32_t acc = 0;
        while (acc < (int32_t) sa.size() && n + 1 + acc < (int32_t) h.size() && sa[(size_t) acc] == h[(size_t) (n + 1 + acc)]) {
            ++acc;
        }
        a.on_draft((int32_t) sa.size());
        b.on_draft((int32_t) sb.size());
        a.on_accept(cfg, acc, (int32_t) sa.size());
        b.on_accept(cfg, acc, (int32_t) sb.size());
        assert(a.k_cur == b.k_cur && a.cool == b.cool && a.hot == b.hot && a.n_hits == b.n_hits);
    }
    printf("  flags off == no flags (spans + controller): OK\n");
}

// the automaton as the finder finds matches the 4-gram index measures only up to MAX_LEN
static void test_suffix_longer() {
    std::mt19937 rng(11);
    toks h;
    for (int i = 0; i < 300; ++i) {
        h.push_back((llama_token) (rng() % 1000));
    }
    // repeat 100 tokens of it
    for (int j = 0; j < 100; ++j) {
        h.push_back(h[(size_t) (50 + j)]);
    }
    const int32_t n = (int32_t) h.size() - 1;
    common_spec_suffix_automaton sam;
    assert(sam.update(h.data(), n, 1 << 20));
    int32_t next = -1;
    const int32_t L = sam.match(h[(size_t) n], &next);
    assert(L == 100);
    assert(next == 150);
    common_spec_hybrid_ngram_index idx;
    idx.update(h.data(), n);
    const auto m = idx.find(h.data(), n, h[(size_t) n], 4);
    assert(m.len == common_spec_hybrid_ngram_index::MAX_LEN && m.next == 150);

    // through the relay with only LLAMA_SPEC_SUFFIX: same AIMD span, from the automaton
    common_spec_cinf_params cx;
    cx.suffix = true;
    const auto cfg = hcfg();
    common_spec_hybrid_ngram_state st;
    st.reset();
    const auto span = st.propose(cfg, h.data(), n, h[(size_t) n], 31, -1, &cx);
    assert((int32_t) span.size() == cfg.k_start);
    for (int32_t j = 0; j < (int32_t) span.size(); ++j) {
        assert(span[(size_t) j] == h[(size_t) (150 + j)]);
    }
    assert(st.cinf.n_sam == 1 && st.cinf.max_len == 100);
    printf("  suffix finder: longest match 100 (4-gram index caps at %d): OK\n", common_spec_hybrid_ngram_index::MAX_LEN);
}

static void test_gate() {
    common_spec_cinf_params cx;
    cx.on = true;
    common_spec_cinf_state cs;
    // priors only: a long match (bucket 64+, c = 0.85) against the drafter prior (2.5 of 4)
    double s = 0;
    const int32_t W0 = cs.width(cx, common_spec_cinf_params::len_bucket(80), 64, 31, -1, &s);
    // a short match (c = 0.35) should not beat the drafter prior
    const int32_t Ws = cs.width(cx, common_spec_cinf_params::len_bucket(5), 64, 31, -1);
    assert(Ws == 0);
    printf("  prior gate: long match W=%d (score %.3f vs drafter %.3f), short match W=%d\n", W0, s, cs.model_score(cx), Ws);

    // train bucket 1 (8-15) to near-perfect: the gate copies wide
    for (int i = 0; i < 200; ++i) {
        cs.rate[1].add(20, false, cx.decay);
    }
    const int32_t Wh = cs.width(cx, 1, 64, 31, -1);
    assert(Wh >= 16);
    // a span past the rollback cap pays rs_pen: never wider than without the cap
    const int32_t Wr = cs.width(cx, 1, 64, 31, 7);
    assert(Wr > 0 && Wr <= Wh);
    // train bucket 1 to coin flips: no copy against a strong drafter
    for (int i = 0; i < 200; ++i) {
        cs.rate[1].add(1, true, cx.decay);
        cs.on_model_round(cx, 4, 5);
    }
    assert(cs.width(cx, 1, 64, 31, -1) == 0);
    // margin: a huge margin turns every copy off
    common_spec_cinf_params big = cx;
    big.margin = 10.0;
    assert(cs.width(big, 1 + common_spec_cinf_params::NLEN, 64, 31, -1) == 0);
    printf("  trained gate: sure W=%d (rs-capped W=%d), coin-flip W=0: OK\n", Wh, Wr);
}

static void test_shadow_score() {
    common_spec_cinf_params cx;
    cx.on = true;
    common_spec_cinf_state cs;
    toks h = { 5, 6, 7, 8, 9 };
    // proposal at n=5 after id_last 1: chain 2 3 4 99
    cs.set_pending(5, 1, 0, { 2, 3, 4, 99 });
    // committed: 1 (now in hist), 2 3 4, then id_last 50 -> 3 hits, 1 miss
    toks h2 = h;
    h2.insert(h2.end(), { 1, 2, 3, 4 });
    cs.score(cx, h2.data(), (int32_t) h2.size(), 50);
    assert(cs.n_tok_ok == 3 && cs.n_tok_ck == 4 && !cs.run);
    assert(cs.rate[0].hits == 3.0 && cs.rate[0].trials == 4.0);
    // censored: only 2 tokens committed so far, both right -> 2 hits, no miss, run on
    cs.set_pending(9, 4, 2, { 7, 7, 7 });
    toks h3 = h2;
    h3.push_back(4);
    h3.push_back(7);
    cs.score(cx, h3.data(), (int32_t) h3.size(), 7);
    assert(cs.n_tok_ok == 5 && cs.n_tok_ck == 6 && cs.run);
    assert(cs.bucket_of(10) == 1 + common_spec_cinf_params::NLEN);
    // rolled back (hist shorter than the proposal point): discarded, nothing learned
    cs.set_pending(20, 4, 2, { 1 });
    cs.score(cx, h3.data(), (int32_t) h3.size(), 7);
    assert(cs.n_scored == 2 && cs.pend.empty() && !cs.run); // a rollback also ends the run
    // no prior weight and no data: the prior, never 0/0
    common_spec_cinf_params z = cx;
    z.prior_n = 0.0;
    common_spec_cinf_state fresh;
    assert(fresh.conf(z, 3) == z.prior[3]);
    assert(std::isfinite(fresh.model_score(z)));
    printf("  shadow scoring (hit / miss / censored / rollback): OK\n");
}

// end to end: a copy-heavy stream through the relay with the gate on copies, a random stream does not
static void test_relay_gate() {
    std::mt19937 rng(5);
    const auto cfg = hcfg();
    common_spec_cinf_params cx;
    cx.on     = true;
    cx.suffix = true;
    cx.min_len = 4; // short matches on purpose: the low-copy stream must give the gate many chances to copy badly
    toks base;
    for (int i = 0; i < 2000; ++i) {
        base.push_back((llama_token) (rng() % 500));
    }
    auto run = [&](const toks & h, int32_t start, uint64_t * copied_tok, uint64_t * acc_tok) {
        common_spec_hybrid_ngram_state st;
        st.reset();
        int32_t n = start;
        while (n + 1 < (int32_t) h.size()) {
            const auto span = st.propose(cfg, h.data(), n, h[(size_t) n], 31, -1, &cx);
            int32_t acc = 0;
            if (!span.empty()) {
                while (acc < (int32_t) span.size() && n + 1 + acc < (int32_t) h.size() &&
                        span[(size_t) acc] == h[(size_t) (n + 1 + acc)]) {
                    ++acc;
                }
                *copied_tok += span.size();
                *acc_tok    += acc;
                st.on_draft((int32_t) span.size());
                st.on_accept(cfg, acc, (int32_t) span.size());
            } else {
                // the drafter: 3 of 4 accepted
                st.cinf.on_model_round(cx, 3, 4);
                acc = 3;
            }
            n += acc + 1;
        }
        return st.cinf;
    };
    // copy-heavy: the reply repeats 60-token chunks of the prompt
    toks hc = base;
    for (int r = 0; r < 40; ++r) {
        const int s = rng() % 1900;
        for (int j = 0; j < 60; ++j) {
            hc.push_back(base[(size_t) (s + j)]);
        }
    }
    uint64_t c1 = 0, a1 = 0;
    const auto s1 = run(hc, 2000, &c1, &a1);
    assert(s1.n_copy > 0 && a1 * 10 >= c1 * 7);
    // low copy: a 4-token alphabet, so short matches are everywhere but their continuations are coin flips
    toks hl;
    for (int i = 0; i < 6000; ++i) {
        hl.push_back((llama_token) (rng() % 4));
    }
    uint64_t c2 = 0, a2 = 0;
    const auto s2 = run(hl, 3000, &c2, &a2);
    printf("  relay: copy-heavy copied %llu tok (%.1f%% right, %llu rounds); low-copy copied %llu tok (%.1f%% right) in %llu of %llu matches\n",
            (unsigned long long) c1, c1 ? 100.0 * a1 / c1 : 0.0, (unsigned long long) s1.n_copy,
            (unsigned long long) c2, c2 ? 100.0 * a2 / c2 : 0.0, (unsigned long long) s2.n_copy, (unsigned long long) s2.n_match);
    assert(s2.n_match > 100);          // the finder matched often ...
    assert(s2.n_copy * 10 <= s2.n_match); // ... and the gate copied on at most 10% of them
}

int main() {
    printf("test-spec-cinf\n");
    test_automaton_brute();
    test_automaton_rollback();
    test_automaton_recency();
    test_off_identical();
    test_suffix_longer();
    test_gate();
    test_shadow_score();
    test_relay_gate();
    printf("all OK\n");
    return 0;
}
