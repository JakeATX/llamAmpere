// Fixed-width multi-user draft cohort (common/speculative-cohort.h): pass model against a reference of the
// split-equal ubatch rule, width choice, floors, hysteresis. Pure logic, no model.
#include "speculative-cohort.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

using spec_cohort::member;

// reference: llama_batch_allocr::split_equal with every sequence in one set group, no keep-tail / grid / ragged:
// each ubatch takes the same number of rows from every sequence that still has rows, as many as the shortest one has
// left, while (rows_per_seq + 1) * n_seqs <= n_ubatch (at least one row per sequence)
static int32_t ref_split_equal(std::vector<int32_t> rows, int32_t n_ubatch) {
    int32_t passes = 0;
    while (true) {
        std::vector<int32_t *> live;
        for (auto & r : rows) {
            if (r > 0) {
                live.push_back(&r);
            }
        }
        if (live.empty()) {
            return passes;
        }
        const int32_t n_seqs = (int32_t) live.size();
        int32_t take = 0;
        while (true) {
            bool can = true;
            for (int32_t * r : live) {
                can = can && *r > take;
            }
            if (!can) {
                break;
            }
            ++take;
            if ((take + 1) * n_seqs > n_ubatch) {
                break;
            }
        }
        for (int32_t * r : live) {
            *r -= take;
        }
        ++passes;
    }
}

static member mk(int32_t w, bool cut, double p) {
    member m;
    m.width = w;
    m.cut   = cut;
    m.p.assign(8, p);
    return m;
}

static spec_cohort::cfg mkcfg(double row_cost = 0.03, double hyst = 0.02) {
    spec_cohort::cfg c;
    c.enabled  = true;
    c.row_cost = row_cost;
    c.hyst     = hyst;
    return c;
}

struct lcg {
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); }
};

int main() {
    const int32_t UB = 512;

    // 1. pass model == reference split for every batch that fits the ubatch (distinct row counts)
    {
        lcg r{12345};
        for (int t = 0; t < 20000; ++t) {
            const int n = 2 + (int) (r.next() % 7);
            std::vector<int32_t> rows(n);
            for (auto & x : rows) {
                x = 1 + (int32_t) (r.next() % 9);
            }
            CHECK(spec_cohort::count_passes(rows, UB) == ref_split_equal(rows, UB));
        }
        // a small ubatch: the model is a lower bound of the reference, and exact for equal rows
        for (int t = 0; t < 5000; ++t) {
            const int n = 2 + (int) (r.next() % 4);
            std::vector<int32_t> rows(n);
            for (auto & x : rows) {
                x = 1 + (int32_t) (r.next() % 9);
            }
            const int32_t ub = 8 + (int32_t) (r.next() % 16);
            CHECK(spec_cohort::count_passes(rows, ub) <= ref_split_equal(rows, ub));
            std::vector<int32_t> eq(n, rows[0]);
            CHECK(spec_cohort::count_passes(eq, ub) == ref_split_equal(eq, ub) || rows[0] * n > ub);
        }
    }

    // 2. equal widths: one ubatch already, nothing changes
    {
        const auto pl = spec_cohort::choose({mk(5, true, 0.8), mk(5, true, 0.8)}, UB, mkcfg());
        CHECK(!pl.changed && pl.width == -1 && pl.passes0 == 1);
    }

    // 3. one slot: never touched
    {
        const auto pl = spec_cohort::choose({mk(5, true, 0.8)}, UB, mkcfg());
        CHECK(!pl.changed);
    }

    // 4. ragged 5 / 3 at typical acceptance: cut to 3, two ubatches -> one
    {
        std::vector<member> ms{mk(5, true, 0.75), mk(3, true, 0.75)};
        const auto pl = spec_cohort::choose(ms, UB, mkcfg());
        CHECK(pl.changed && pl.width == 3 && pl.passes0 == 2 && pl.passes == 1 && pl.score > pl.score0);
        CHECK(spec_cohort::eff_width(ms[0], pl.width) == 3 && spec_cohort::eff_width(ms[1], pl.width) == 3);
    }

    // 5. a retained (not cuttable) width sets the level: 6 / 6 / 2(retained) -> cut both to 2
    {
        std::vector<member> ms{mk(6, true, 0.7), mk(6, true, 0.7), mk(2, false, 0.7)};
        const auto pl = spec_cohort::choose(ms, UB, mkcfg());
        CHECK(pl.changed && pl.width == 2 && pl.passes == 1);
        CHECK(spec_cohort::eff_width(ms[2], pl.width) == 2);
    }

    // 6. a slot that does not draft (width 0, not cut): a drafting slot keeps >= 1 row, so the round stays 2 ubatches
    //    whatever the width -> no change (the floor keeps every drafting slot on its accept path)
    {
        std::vector<member> ms{mk(5, true, 0.8), mk(0, false, 0.8)};
        const auto pl = spec_cohort::choose(ms, UB, mkcfg());
        CHECK(!pl.changed);
        CHECK(spec_cohort::eff_width(ms[0], 0) == 1);
    }

    // 7. near-certain acceptance and no row cost: a 7 / 1 round is worth its second ubatch (10 tokens / 2 > 4 / 1)
    {
        const auto pl = spec_cohort::choose({mk(7, true, 1.0), mk(1, true, 1.0)}, UB, mkcfg(0.0));
        CHECK(!pl.changed);
    }

    // 8. low acceptance: the deep tail is worth little, cut to the short width
    {
        const auto pl = spec_cohort::choose({mk(7, true, 0.4), mk(1, true, 0.4)}, UB, mkcfg());
        CHECK(pl.changed && pl.width == 1 && pl.passes == 1);
    }

    // 9. hysteresis: a gain under the threshold keeps the uncut round
    {
        std::vector<member> ms{mk(5, true, 0.75), mk(3, true, 0.75)};
        const auto pl_lo = spec_cohort::choose(ms, UB, mkcfg(0.03, 0.0));
        CHECK(pl_lo.changed);
        const double gain = pl_lo.score / pl_lo.score0 - 1.0;
        const auto pl_hi = spec_cohort::choose(ms, UB, mkcfg(0.03, gain + 0.01));
        CHECK(!pl_hi.changed);
    }

    // 10. three levels 6 / 4 / 2: best single level at mid acceptance; the result is never worse than uncut
    {
        std::vector<member> ms{mk(6, true, 0.7), mk(4, true, 0.7), mk(2, true, 0.7)};
        const auto pl = spec_cohort::choose(ms, UB, mkcfg());
        CHECK(pl.changed && pl.passes == 1 && pl.score >= pl.score0);
        std::fprintf(stderr, "6/4/2 @0.7: width %d, %d -> %d ubatches, score %.3f -> %.3f\n",
                pl.width, pl.passes0, pl.passes, pl.score0, pl.score);
    }

    // 11. random rounds: the plan never lowers the modelled score, never cuts a retained draft, never goes under 1 row
    {
        lcg r{777};
        for (int t = 0; t < 20000; ++t) {
            const int n = 2 + (int) (r.next() % 6);
            std::vector<member> ms;
            for (int i = 0; i < n; ++i) {
                const int32_t w   = (int32_t) (r.next() % 8);
                const bool    cut = w > 0 && (r.next() % 5) != 0;
                member m = mk(w, cut, 0.3 + 0.7 * (double) (r.next() % 1000) / 1000.0);
                ms.push_back(m);
            }
            const auto pl = spec_cohort::choose(ms, UB, mkcfg());
            CHECK(pl.score + 1e-12 >= pl.score0);
            if (pl.changed) {
                for (const auto & m : ms) {
                    const int32_t w = spec_cohort::eff_width(m, pl.width);
                    CHECK(w <= m.width);
                    CHECK(m.cut || w == m.width);
                    CHECK(!m.cut || w >= 1);
                }
                CHECK(pl.passes <= pl.passes0);
            }
        }
    }

    // 12. missing acceptance entries use p_default; expected tokens are monotone in width
    {
        member m;
        m.width = 4;
        m.cut   = true;
        double prev = 0.0;
        for (int32_t w = 0; w <= 6; ++w) {
            const double e = spec_cohort::expected_tokens(m, w, 0.8);
            CHECK(e >= prev);
            prev = e;
        }
        CHECK(spec_cohort::expected_tokens(m, 0, 0.8) == 1.0);
    }

    // 13. the shared width must not depend on the drafted tokens. User 1 drafts x1, x2 from q = { a 0.5, r 0.5 }; the target
    // law is { a 0.5, b 0.5 }; the grammar refuses r, which ends the draft but stays in it. User 2 verifies one row.
    // The law of the second token, given that the first was an accepted a, must be a = 0.5.
    for (const bool planned : { true, false }) {
        double p_a = 0.0, p_all = 0.0;
        for (const bool a1 : { true, false }) {
            for (const bool a2 : { true, false }) {
                const int32_t len = !a1 ? 1 : !a2 ? 2 : 7; // a refused token is the last one; none is refused after a, a
                std::vector<member> ms{mk(planned ? spec_cohort::planned_width(len, 7, 7) : len, true, 0.95), mk(1, true, 0.95)};
                const auto    pl = spec_cohort::choose(ms, UB, mkcfg());
                const int32_t w  = pl.changed ? std::min(len, spec_cohort::eff_width(ms[0], pl.width)) : len;
                if (!a1) {
                    continue; // refused at once: no second position
                }
                // tested: a kept with min(1, p/q) = 1, r refused and b taken; cut: a fresh draw from the target law
                p_a   += 0.25 * (w >= 2 ? (a2 ? 1.0 : 0.0) : 0.5);
                p_all += 0.25;
            }
        }
        std::fprintf(stderr, "second token a: %.3f with the %s width (law 0.500)\n", p_a / p_all, planned ? "planned" : "drafted");
        CHECK(!planned || std::fabs(p_a / p_all - 0.5) < 1e-12);
        CHECK(planned || std::fabs(p_a / p_all - 0.5) > 0.1); // the case does tell the two apart
    }
    CHECK(spec_cohort::planned_width(0, 5, 7) == 0 && spec_cohort::planned_width(2, 5, 7) == 5 && spec_cohort::planned_width(2, 9, 7) == 7);

    // LLAMA_SPEC_USERS_EVEN: the shortest fresh draft is the width of all (rows per user = 1 + width)
    {
        const auto even = [](std::vector<int32_t> w) {
            std::vector<member> ms;
            for (const int32_t x : w) {
                ms.push_back(mk(x, x > 0, 0.6));
            }
            return spec_cohort::choose_even(ms, UB);
        };
        CHECK(!even({4, 4, 4, 4}).changed);                            // even already
        CHECK(even({4, 4, 4, 3}).changed && even({4, 4, 4, 3}).width == 3 && even({4, 4, 4, 3}).passes == 1);
        CHECK(even({4, 4, 4, 1}).width == 1 && even({4, 4, 4, 1}).passes == 1); // limit 1 / near the end
        CHECK(!even({4, 4, 4, 0}).changed);                            // limit 0: cannot be padded, nothing to save
        CHECK(even({4, 4, 3, 0}).width == 3 && even({4, 4, 3, 0}).passes == 2);
        CHECK(!even({0, 0, 0, 0}).changed && !even({4}).changed);
        CHECK(!even({4, 4, 4}).changed);                               // one user finished: three even ones
        CHECK(even({4, 4, 2}).width == 2);
        // a draft that cannot be cut (replay) keeps its width and does not set the width of the others
        std::vector<member> ms{mk(4, true, 0.6), mk(3, true, 0.6), mk(1, false, 0.6)};
        CHECK(spec_cohort::choose_even(ms, UB).width == 3);
        CHECK(spec_cohort::eff_width(ms[2], 3) == 1 && spec_cohort::eff_width(mk(0, true, 0.6), 3) == 0);
        // the law of the second token stays 0.5 with drafted lengths: the cut is the shorter of two stops
        for (const int32_t other : { 1, 2, 7 }) {
            double p_a = 0.0, p_all = 0.0;
            for (const bool a2 : { true, false }) {
                const int32_t len = !a2 ? 2 : 7;
                std::vector<member> m2{mk(len, true, 0.95), mk(other, true, 0.95)};
                const auto    pl = spec_cohort::choose_even(m2, UB);
                const int32_t w  = pl.changed ? spec_cohort::eff_width(m2[0], pl.width) : len;
                p_a   += 0.5 * (w >= 2 ? (a2 ? 1.0 : 0.0) : 0.5);
                p_all += 0.5;
            }
            CHECK(std::fabs(p_a / p_all - 0.5) < 1e-12);
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "test-spec-cohort: %d FAILED\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "test-spec-cohort: OK\n");
    return 0;
}
