// Unit tests for server-draft-cap (multi-user concurrent draft-slot cap & verify-token scheduler).
// Pure host unit tests: env parsing, kill switch, 1u/2u/4u/8u batch bounding, acceptance priority,
// fairness aging & round-robin rotation, retained partial draft preservation, and upstream cap respect.

#include "server-draft-cap.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

static int g_fail = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } \
} while (0)

static void set_env_var(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

static void clear_env_vars() {
    set_env_var("LLAMA_SERVER_MAX_DRAFT_SLOTS", nullptr);
    set_env_var("LLAMA_SERVER_MAX_VERIFY_TOKENS", nullptr);
    set_env_var("LLAMA_SERVER_DRAFT_CAP_POLICY", nullptr);
}

static std::vector<server_draft_cap_slot_req> make_uniform_reqs(
        int n_slots, int wish, double p_accept = 0.85) {
    std::vector<server_draft_cap_slot_req> reqs;
    reqs.reserve(static_cast<size_t>(n_slots));
    for (int i = 0; i < n_slots; ++i) {
        server_draft_cap_slot_req r;
        r.slot_id         = i;
        r.requested_draft = wish;
        r.retained_draft  = -1;
        r.existing_cap    = -1;
        r.accept_prob.assign(static_cast<size_t>(std::max(1, wish)), p_accept);
        reqs.push_back(std::move(r));
    }
    return reqs;
}

static void test_env_and_kill_switch() {
    clear_env_vars();
    {
        auto s = server_draft_cap::from_env();
        CHECK(!s.cfg.kill_switch);
        CHECK(!s.cfg.explicit_slot_cap);
        CHECK(s.cfg.max_draft_slots == 0);
        CHECK(s.cfg.policy == server_draft_cap_policy::HYBRID);

        // Non-MoE default (auto_moe_sweet_spot=false): inactive when unset
        const auto p_off = s.plan(make_uniform_reqs(4, 3), false);
        CHECK(!p_off.engaged);
        CHECK(p_off.draft_limits == std::vector<int32_t>({-1, -1, -1, -1}));

        // Auto MoE sweet spot (auto_moe_sweet_spot=true): engages with slot_cap=2, token_cap=8
        const auto p_auto = s.plan(make_uniform_reqs(4, 3), true);
        CHECK(p_auto.engaged);
        CHECK(p_auto.effective_slot_cap == 2);
        CHECK(p_auto.effective_token_cap == 8);
        CHECK(p_auto.n_drafting_slots == 2);
        CHECK(p_auto.total_verify_tokens == 8);
    }

    // Kill switch via 0 / off / false / unlimited disables even auto_moe_sweet_spot
    for (const char * off_val : {"0", "off", "OFF", "false", "unlimited"}) {
        clear_env_vars();
        set_env_var("LLAMA_SERVER_MAX_DRAFT_SLOTS", off_val);
        auto s = server_draft_cap::from_env();
        CHECK(s.cfg.kill_switch);
        const auto p = s.plan(make_uniform_reqs(4, 5), true);
        CHECK(!p.engaged);
        CHECK(p.draft_limits == std::vector<int32_t>({-1, -1, -1, -1}));
    }

    // Explicit env values
    clear_env_vars();
    set_env_var("LLAMA_SERVER_MAX_DRAFT_SLOTS", "3");
    set_env_var("LLAMA_SERVER_MAX_VERIFY_TOKENS", "10");
    set_env_var("LLAMA_SERVER_DRAFT_CAP_POLICY", "round_robin");
    {
        auto s = server_draft_cap::from_env();
        CHECK(!s.cfg.kill_switch);
        CHECK(s.cfg.explicit_slot_cap && s.cfg.max_draft_slots == 3);
        CHECK(s.cfg.explicit_token_cap && s.cfg.max_verify_tokens == 10);
        CHECK(s.cfg.policy == server_draft_cap_policy::ROUND_ROBIN);
    }

    clear_env_vars();
}

static void test_batch_bounding_1u_2u_4u_8u() {
    clear_env_vars();
    auto sched = server_draft_cap::from_env();

    // 1u: always unconstrained (full T=8 verify window untouched)
    {
        const auto p = sched.plan(make_uniform_reqs(1, 7), true);
        CHECK(!p.engaged);
        CHECK(p.draft_limits.size() == 1 && p.draft_limits[0] == -1);
    }

    // 2u: both draft, total verify rows bounded to 8 (2 * (1 + 3) = 8)
    {
        sched.reset_state();
        const auto p = sched.plan(make_uniform_reqs(2, 7), true);
        CHECK(p.engaged);
        CHECK(p.n_drafting_slots == 2);
        CHECK(p.total_verify_tokens == 8);
        CHECK(p.draft_limits == std::vector<int32_t>({3, 3}));
    }

    // 4u: at most 2 slots draft, total verify rows bounded to 8 (2 * (1 + 2) + 2 * 1 = 8)
    {
        sched.reset_state();
        const auto p = sched.plan(make_uniform_reqs(4, 5), true);
        CHECK(p.engaged);
        CHECK(p.n_drafting_slots == 2);
        CHECK(p.total_verify_tokens == 8);
        int n_plain = 0;
        int n_draft = 0;
        for (int32_t lim : p.draft_limits) {
            CHECK(lim >= 0);
            if (lim == 0) ++n_plain;
            else ++n_draft;
        }
        CHECK(n_draft == 2 && n_plain == 2);
    }

    // 8u: 8 active slots need 8 base rows -> all 8 run compact 0-draft plain steps (total = 8, drafting = 0)
    {
        sched.reset_state();
        const auto p = sched.plan(make_uniform_reqs(8, 4), true);
        CHECK(p.engaged);
        CHECK(p.n_drafting_slots == 0);
        CHECK(p.total_verify_tokens == 8);
        for (int32_t lim : p.draft_limits) {
            CHECK(lim == 0);
        }
    }

    // 8u with higher explicit token cap (12) and slot cap (2): 2 slots get 2 drafts each, 6 get plain steps
    {
        server_draft_cap_config cfg;
        cfg.explicit_slot_cap  = true;
        cfg.max_draft_slots    = 2;
        cfg.explicit_token_cap = true;
        cfg.max_verify_tokens  = 12;
        auto s = server_draft_cap::from_config(cfg);
        const auto p = s.plan(make_uniform_reqs(8, 5), false);
        CHECK(p.engaged);
        CHECK(p.n_drafting_slots == 2);
        CHECK(p.total_verify_tokens == 12);
    }
}

static void test_fairness_rotation_hybrid_and_rr() {
    // HYBRID policy with equal acceptance across 4u over 100 rounds -> exact 50/50/50/50 split!
    {
        auto sched = server_draft_cap::from_env();
        std::vector<int> draft_rounds(4, 0);
        std::vector<int> draft_tokens(4, 0);
        const auto reqs = make_uniform_reqs(4, 4, 0.85);
        for (int r = 0; r < 100; ++r) {
            const auto p = sched.plan(reqs, true);
            CHECK(p.n_drafting_slots <= 2);
            CHECK(p.total_verify_tokens <= 8);
            for (int i = 0; i < 4; ++i) {
                if (p.draft_limits[i] > 0) {
                    ++draft_rounds[i];
                    draft_tokens[i] += p.draft_limits[i];
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(draft_rounds[i] == 50);
            CHECK(draft_tokens[i] == 100);
        }
    }

    // ROUND_ROBIN policy across 4u (slot_cap=1, token_cap=8) over 40 rounds -> exact 10 each!
    {
        server_draft_cap_config cfg;
        cfg.explicit_slot_cap  = true;
        cfg.max_draft_slots    = 1;
        cfg.explicit_token_cap = true;
        cfg.max_verify_tokens  = 8;
        cfg.policy             = server_draft_cap_policy::ROUND_ROBIN;
        auto sched = server_draft_cap::from_config(cfg);

        std::vector<int> draft_rounds(4, 0);
        const auto reqs = make_uniform_reqs(4, 5, 0.85);
        for (int r = 0; r < 40; ++r) {
            const auto p = sched.plan(reqs, false);
            CHECK(p.n_drafting_slots == 1);
            CHECK(p.total_verify_tokens == 8); // 1*(1+4) + 3*1 = 8
            for (int i = 0; i < 4; ++i) {
                if (p.draft_limits[i] > 0) {
                    CHECK(p.draft_limits[i] == 4);
                    ++draft_rounds[i];
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(draft_rounds[i] == 10);
        }
    }
}

static void test_acceptance_priority_and_no_starvation() {
    auto sched = server_draft_cap::from_env();

    // Skewed acceptance: slots 0 & 1 are high-acceptance code (0.95), slot 2 moderate (0.60), slot 3 dead (0.0)
    std::vector<server_draft_cap_slot_req> reqs(4);
    const double probs[4] = {0.95, 0.92, 0.60, 0.0};
    for (int i = 0; i < 4; ++i) {
        reqs[i].slot_id         = i;
        reqs[i].requested_draft = 4;
        reqs[i].retained_draft  = -1;
        reqs[i].existing_cap    = -1;
        reqs[i].accept_prob.assign(4, probs[i]);
    }

    std::vector<int> wins(4, 0);
    for (int r = 0; r < 80; ++r) {
        const auto p = sched.plan(reqs, true);
        CHECK(p.n_drafting_slots <= 2);
        CHECK(p.total_verify_tokens <= 8);
        CHECK(p.draft_limits[3] == 0); // zero-acceptance slot must never waste a draft slot
        for (int i = 0; i < 4; ++i) {
            if (p.draft_limits[i] > 0) {
                ++wins[i];
            }
        }
    }
    // High-acceptance slots get more turns than moderate slot, but moderate slot is NOT starved!
    CHECK(wins[0] > wins[2]);
    CHECK(wins[1] > wins[2]);
    CHECK(wins[2] >= 10);
    CHECK(wins[3] == 0);
}

static void test_retained_draft_and_existing_cap() {
    auto sched = server_draft_cap::from_env();

    // Slot 0 holds a retained partial draft of 3 tokens; slots 1, 2, 3 are fresh.
    // Total token cap = 8, slot cap = 2:
    //   base + retained = (1+3) + 1 + 1 + 1 = 7 rows used, 1 draft slot left, 1 token left.
    auto reqs = make_uniform_reqs(4, 4, 0.90);
    reqs[0].retained_draft = 3;
    const auto p = sched.plan(reqs, true);
    CHECK(p.engaged);
    CHECK(p.draft_limits[0] == 3); // retained draft NEVER truncated
    CHECK(p.n_drafting_slots == 2);
    CHECK(p.total_verify_tokens == 8);

    // Existing upstream cap respected: if slot 1 has existing_cap=1, scheduler never grants >1
    sched.reset_state();
    auto reqs2 = make_uniform_reqs(2, 6, 0.90);
    reqs2[0].existing_cap = 1;
    reqs2[1].existing_cap = 2;
    const auto p2 = sched.plan(reqs2, true);
    CHECK(p2.engaged);
    CHECK(p2.draft_limits[0] == 1);
    CHECK(p2.draft_limits[1] == 2);
    CHECK(p2.total_verify_tokens == 5);
}

static void test_all_or_plain_policy() {
    server_draft_cap_config cfg;
    cfg.explicit_slot_cap  = true;
    cfg.max_draft_slots    = 2;
    cfg.explicit_token_cap = true;
    cfg.max_verify_tokens  = 8;
    cfg.policy             = server_draft_cap_policy::ALL_OR_PLAIN;
    auto sched = server_draft_cap::from_config(cfg);

    // 2u <= 2 -> both draft
    const auto p2 = sched.plan(make_uniform_reqs(2, 4), false);
    CHECK(p2.engaged);
    CHECK(p2.n_drafting_slots == 2);
    CHECK(p2.total_verify_tokens == 8);

    // 3u > 2 -> all fresh slots switch to plain 0-draft batched step
    const auto p3 = sched.plan(make_uniform_reqs(3, 4), false);
    CHECK(p3.engaged);
    CHECK(p3.n_drafting_slots == 0);
    CHECK(p3.total_verify_tokens == 3);
    CHECK(p3.draft_limits == std::vector<int32_t>({0, 0, 0}));

    // 4u > 2 with one retained draft -> retained kept untouched, fresh slots plain
    auto r4 = make_uniform_reqs(4, 4);
    r4[1].retained_draft = 2;
    const auto p4 = sched.plan(r4, false);
    CHECK(p4.draft_limits == std::vector<int32_t>({0, 2, 0, 0}));
    CHECK(p4.n_drafting_slots == 1);
    CHECK(p4.total_verify_tokens == 6);
}

int main() {
    test_env_and_kill_switch();
    test_batch_bounding_1u_2u_4u_8u();
    test_fairness_rotation_hybrid_and_rr();
    test_acceptance_priority_and_no_starvation();
    test_retained_draft_and_existing_cap();
    test_all_or_plain_policy();

    if (g_fail > 0) {
        std::fprintf(stderr, "test-server-draft-cap: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-server-draft-cap: PASS\n");
    return 0;
}
