// asserts must stay live in Release builds: undefine NDEBUG before <cassert>
#undef NDEBUG

#include "speculative-adaptive.h"
#include "speculative.h"

#include <cassert>
#include <cstdio>

static void test_reset(void) {
    common_speculative_adaptive ctrl;

    // cold start at the floor max(1, n_min_adaptive)
    ctrl.reset(8, 1);
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_climb == 0);
    assert(ctrl.n_drop == 0);

    // the default adaptive floor of 3 starts the controller at depth 3
    ctrl.reset(8, 3);
    assert(ctrl.n_cur == 3);

    // the ceiling clamps the cold start to n_max
    ctrl.reset(1, 3);
    assert(ctrl.n_cur == 1);
}

static void test_climb(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1); // ceiling 8, cold start at the floor 1

    // depth 1 climbs after 2 consecutive full accepts
    ctrl.update(1, 1, 8, 1);
    assert(ctrl.n_cur == 1);
    ctrl.update(1, 1, 8, 1);
    assert(ctrl.n_cur == 2);

    // a miss resets the climb streak
    ctrl.update(2, 1, 8, 1); // near miss
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_climb == 0);

    // depth 2 climbs after 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(2, 2, 8, 1);
        assert(ctrl.n_cur == 2);
    }
    ctrl.update(2, 2, 8, 1);
    assert(ctrl.n_cur == 3);

    // depth 3 is the barrier: 6 consecutive full accepts to reach depth 4
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 3, 8, 1);
        assert(ctrl.n_cur == 3);
    }
    ctrl.update(3, 3, 8, 1);
    assert(ctrl.n_cur == 4);

    // a full accept of a draft truncated below the depth (e.g. clamped by the
    // server context bound) counts as a full accept, not as a miss
    ctrl.update(3, 3, 8, 1); // depth 4, only 3 tokens drafted, all accepted
    assert(ctrl.n_climb == 1);
    assert(ctrl.n_drop == 0);

    // depth 4-5 need 5 consecutive full accepts
    for (int i = 0; i < 4; ++i) {
        ctrl.update(4, 4, 8, 1);
    }
    assert(ctrl.n_cur == 5);

    // depth 5 needs 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(5, 5, 8, 1);
        assert(ctrl.n_cur == 5);
    }
    ctrl.update(5, 5, 8, 1);
    assert(ctrl.n_cur == 6);

    // depth 6 needs 3 consecutive full accepts
    for (int i = 0; i < 2; ++i) {
        ctrl.update(6, 6, 8, 1);
        assert(ctrl.n_cur == 6);
    }
    ctrl.update(6, 6, 8, 1);
    assert(ctrl.n_cur == 7);

    // depth 7+ needs 2 consecutive full accepts
    ctrl.update(7, 7, 8, 1);
    assert(ctrl.n_cur == 7);
    ctrl.update(7, 7, 8, 1);
    assert(ctrl.n_cur == 8);

    // the ceiling blocks further climbs
    for (int i = 0; i < 8; ++i) {
        ctrl.update(8, 8, 8, 1);
    }
    assert(ctrl.n_cur == 8);

    // no feedback for a zero-length draft
    ctrl.update(0, 0, 8, 1);
    assert(ctrl.n_cur == 8);
    assert(ctrl.n_climb == 0);
}

static void test_drop(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1); // cold start at the floor

    // at the floor no pressure accumulates at all
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0, 8, 1);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // climb to depth 3 (2 + 4 full accepts)
    for (int i = 0; i < 2; ++i) {
        ctrl.update(1, 1, 8, 1);
    }
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2, 8, 1);
    }
    assert(ctrl.n_cur == 3);

    // at depth 3 the drop budget is floored at 20: a total miss adds 3, so
    // 7 misses drop one step
    for (int i = 0; i < 6; ++i) {
        ctrl.update(3, 0, 8, 1);
        assert(ctrl.n_cur == 3);
    }
    assert(ctrl.n_drop == 18);
    ctrl.update(3, 0, 8, 1);
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // at depth 2 the budget is floored at 20: a near miss adds 1, so 20 near
    // misses drop one step (the depth-1 collapse needs real sustained failure)
    for (int i = 0; i < 19; ++i) {
        ctrl.update(2, 1, 8, 1);
        assert(ctrl.n_cur == 2);
    }
    assert(ctrl.n_drop == 19);
    ctrl.update(2, 1, 8, 1);
    assert(ctrl.n_cur == 1);

    // back at the floor, misses no longer accumulate pressure
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0, 8, 1);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // deep depths hold a little longer: at depth 5 the budget is 25, a total
    // miss adds 5, so 5 misses drop one step
    ctrl.reset(8, 1);
    ctrl.n_cur = 5; // simulate a controller that already climbed to 5
    for (int i = 0; i < 4; ++i) {
        ctrl.update(5, 0, 8, 1);
        assert(ctrl.n_cur == 5);
    }
    assert(ctrl.n_drop == 20);
    ctrl.update(5, 0, 8, 1); // 20 + 5 = 25 -> drop
    assert(ctrl.n_cur == 4);
    assert(ctrl.n_drop == 0);
}

static void test_full_accept_resets_pressure(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1);
    ctrl.n_cur = 3;

    // accumulate pressure, then a full accept wipes it out
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 1, 8, 1); // near miss: +2 pressure at depth 3
    }
    assert(ctrl.n_drop == 10);
    ctrl.update(3, 3, 8, 1);
    assert(ctrl.n_drop == 0);

    // the miss pressure uses the drafted count, not the depth: a truncated
    // draft (2 tokens at depth 3) with 1 accepted adds 1, not 2
    ctrl.update(2, 1, 8, 1);
    assert(ctrl.n_drop == 1);
}

static void test_floor(void) {
    common_speculative_adaptive ctrl;

    // with the floor at 2 the depth never drops below 2, no matter how bad
    // the content gets
    ctrl.reset(8, 2);
    for (int i = 0; i < 1000; ++i) {
        ctrl.update(2, 0, 8, 2);
    }
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // climbs still work from the floor
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2, 8, 2);
    }
    assert(ctrl.n_cur == 3);

    // and drops stop at the floor, not below it
    for (int i = 0; i < 100; ++i) {
        ctrl.update(3, 0, 8, 2);
    }
    assert(ctrl.n_cur == 2);
}

static void test_row_budget(void) {
    auto plan = [](std::vector<int32_t> wants, std::vector<int32_t> retained, int cap, size_t first) {
        return common_speculative_row_budget(wants, retained, cap, first);
    };
    assert(plan({4, 4}, {-1, -1}, 6, 0) == std::vector<int32_t>({2, 2}));
    assert(plan({4, 4}, {-1, -1}, 8, 0) == std::vector<int32_t>({3, 3}));
    assert(plan({4, 4}, {-1, -1}, 5, 0) == std::vector<int32_t>({2, 1}));
    assert(plan({4, 4}, {-1, -1}, 5, 1) == std::vector<int32_t>({1, 2}));
    assert(plan({0, 4}, {-1, -1}, 6, 0) == std::vector<int32_t>({0, 4}));
    assert(plan({4, 4}, {4, -1}, 6, 0) == std::vector<int32_t>({4, 0}));
    assert(plan({4, 4}, {4, 4}, 6, 0) == std::vector<int32_t>({4, -1}));
    assert(plan({4, 4}, {4, 4}, 6, 1) == std::vector<int32_t>({-1, 4}));
    assert(plan({4, 4, 4}, {-1, -1, -1}, 2, 1) == std::vector<int32_t>({-1, 0, 0}));
    assert(plan({8}, {-1}, 6, 0) == std::vector<int32_t>({8}));
    assert(plan({8, 8}, {8, 8}, 6, 1) == std::vector<int32_t>({-1, 8}));
    assert(plan({8, 4}, {8, -1}, 6, 0) == std::vector<int32_t>({8, -1}));
    assert(plan({8, 4}, {8, -1}, 6, 1) == std::vector<int32_t>({-1, 4}));
    assert(plan({}, {}, 6, 0).empty());
    for (int cap = 1; cap <= 8; ++cap) {
        for (size_t first = 0; first < 4; ++first) {
            const auto budget = plan({4, 3, 0, 2}, {-1, -1, -1, -1}, cap, first);
            int rows = 0;
            for (auto n : budget) { if (n >= 0) { rows += n + 1; } }
            assert(rows <= cap && rows > 0);
        }
    }
    assert(common_speculative_row_budget({4, 4}, {-1, -1}, 6, 0, {{.99, .99, .99, .99}, {.1, .1, .1, .1}}) == std::vector<int32_t>({4, 0}));
    assert(common_speculative_row_budget({4, 4}, {-1, -1}, 6, 0, {{.1}, {.99, .99, .99, .99}}) == std::vector<int32_t>({0, 4}));
    assert(common_speculative_row_budget({4, 4}, {-1, -1}, 8, 0, {{0}, {0}}) == std::vector<int32_t>({0, 0}));
    for (int g = 1; g <= 3; ++g) {
        for (int a = 0; a <= 4; ++a) {
            for (int b = 0; b <= 4; ++b) {
                std::vector<int32_t> wishes(g, a), retained(g, -1);
                wishes.back() = b;
                for (int first = 0; first < g; ++first) {
                    for (double p : {0.0, 0.5, 1.0}) {
                        const auto rows = common_speculative_row_budget(wishes, retained, 8, first, std::vector<std::vector<double>>(g, std::vector<double>(4, p)));
                        int total = 0;
                        for (int i = 0; i < g; ++i) {
                            assert(rows[i] >= 0 && rows[i] <= wishes[i]);
                            total += 1 + rows[i];
                        }
                        assert(total <= 8);
                        if (g == 1) { assert(rows == wishes); }
                    }
                }
            }
        }
    }
    printf("test-speculative-adaptive: row budget OK\n");
}

// n-gram drafter wrapper (--spec-ngram-cache-adaptive)

static void test_ngram_reset(void) {
    common_speculative_ngram_depth d;

    d.reset(7, 3);
    assert(d.cap() == 3);
    assert(d.n_max == 7 && d.n_min == 3);

    // a floor above the ceiling is clamped to the ceiling
    d.reset(2, 3);
    assert(d.cap() == 2);
    assert(d.n_min == 2);

    // degenerate values are lifted to 1
    d.reset(0, 0);
    assert(d.cap() == 1);
}

static void test_ngram_neutral(void) {
    common_speculative_ngram_depth d;
    d.reset(7, 3);

    // empty drafts are not fed
    assert(!d.update(3, 0, 0));

    // a short draft (stopped below the cap) that was fully accepted is neutral:
    // no climb, and the climb streak is not broken either
    for (int i = 0; i < 5; ++i) {
        assert(d.update(3, 3, 3)); // full accept at the cap
    }
    assert(d.ctrl.n_climb == 5);
    for (int i = 0; i < 100; ++i) {
        assert(!d.update(3, 2, 2)); // short, fully accepted
        assert(!d.update(3, 1, 1));
    }
    assert(d.cap() == 3);
    assert(d.ctrl.n_climb == 5);

    // the sixth full accept at the cap climbs from 3 to 4 (climb threshold 6 at depth 3)
    assert(d.update(3, 3, 3));
    assert(d.cap() == 4);
    assert(d.ctrl.n_climb == 0);
}

static void test_ngram_miss_below_cap(void) {
    common_speculative_ngram_depth d;
    d.reset(7, 3);

    // climb to 4
    for (int i = 0; i < 6; ++i) {
        d.update(3, 3, 3);
    }
    assert(d.cap() == 4);

    // a miss in a draft that stopped below the cap is neutral: the cap did not limit it
    for (int i = 0; i < 100; ++i) {
        assert(!d.update(4, 2, 0));
        assert(!d.update(4, 3, 1));
    }
    assert(d.cap() == 4);

    // a miss in a draft that reached the cap is drop pressure (budget at depth 4 = 20): 4 per total miss
    for (int i = 0; i < 4; ++i) {
        assert(d.update(4, 4, 0));
        assert(d.cap() == 4);
    }
    assert(d.update(4, 4, 0)); // pressure reaches 20
    assert(d.cap() == 3);

    // a round drafted under a server clamp below the controller's cap (n_draft < n_cap) is neutral too
    assert(!d.update(3, 2, 2));
    assert(!d.update(3, 2, 0));
    assert(d.cap() == 3);

    // never below the floor
    for (int i = 0; i < 1000; ++i) {
        d.update(3, 3, 0);
    }
    assert(d.cap() == 3);

    // n_accepted above n_draft is clamped (a full accept at the cap)
    for (int i = 0; i < 6; ++i) {
        assert(d.update(3, 3, 9));
    }
    assert(d.cap() == 4);
}

static void test_ngram_ceiling(void) {
    common_speculative_ngram_depth d;
    d.reset(5, 3);

    // a long streak of full accepts at the cap climbs to the ceiling and stays there
    for (int i = 0; i < 1000; ++i) {
        const int cap = d.cap();
        d.update(cap, cap, cap);
        assert(d.cap() <= 5);
    }
    assert(d.cap() == 5);

    // drafts are never longer than the cap, but a defensive caller value above it does not break the bound
    d.update(5, 8, 8);
    assert(d.cap() == 5);
}

static void test_mtp_confidence_prefix() {
    common_speculative_draft_params dp = {};
    llama_tokens tokens;
    std::vector<std::vector<llama_token_data>> q;
    dp.result = &tokens;
    dp.result_q = &q;
    for (bool batch : { false, true }) {
        for (bool confidence : { false, true }) {
            tokens = { 7 };
            q = { { { 7, 0.0f, 0.75f }, { 8, 0.0f, 0.25f } } };
            dp.apply_mtp_min(2, batch, confidence);
            assert(tokens.size() == size_t(batch || confidence));
            assert(q.size() == tokens.size());
            if (!tokens.empty()) {
                assert(tokens[0] == 7 && q[0].size() == 2 && q[0][0].p == 0.75f);
            }
        }
    }
    q = { {} }; // identity verification
    dp.apply_mtp_min(2, false, true);
    assert(tokens.empty() && q.empty());
    dp.n_min = 1;
    tokens = { 7 };
    dp.result_q = nullptr;
    dp.apply_mtp_min(2, false, true);
    assert(tokens.size() == 1);
}

int main(void) {
    test_mtp_confidence_prefix();
    test_ngram_reset();
    test_ngram_neutral();
    test_ngram_miss_below_cap();
    test_ngram_ceiling();

    test_row_budget();
    test_reset();
    test_climb();
    test_drop();
    test_full_accept_resets_pressure();
    test_floor();

    printf("test-speculative-adaptive: all tests OK\n\n");

    return 0;
}
