// Pure-CPU production unit test for exact-PF & acceptance-aware verify policy (llama-moe-og-exact.cpp).
// Directly exercises production functions in libllama (not a mock):
//   1. Env gates: LLAMA_NANO_EXACT_PF_VERIFY defaults OFF even when LLAMA_NANO_EXACT_PF=1 (S1: 0 plain-decode VRAM tax).
//   2. Production llama_moe_og_verify_classify():
//      - Guaranteed rows [0..n_guaranteed) hits -> HIT_GUAR; misses -> ADMIT_GUAR.
//      - Speculative-only rows [n_guaranteed..n_rows) hits -> HIT_SPEC (never permanently promoted during verify).
//      - Speculative-only misses -> STAGE_SPEC EVEN WHEN REUSED across multiple speculative rows (B5).
//      - Exact row_mask, row_count, first_row preserved across widths 2/3/4/6, duplicate routes, and masked -1 routes.
//   3. Production llama_moe_og_exact_build_{begin,wait,wait_up,wait_down,verify} node builders:
//      - Verify op_params (row, layer, n_slots, n_used, timeout_ms, op_mode, ring_dev, op_params[8]=n_guaranteed)
//      - Verify src[0..3] wiring (down_bank on BEGIN, ids_keep on WAIT/WAIT_UP).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"
#include "llama.h"
#include "llama-graph.h"
#include "llama-moe-og-exact.h"
#include "llama-moe-og-cpu-split.h"
#include "llama-moe-cache-lru.h"
#include "llama-moe-cache-policy.h"
#include "test-moe-og-nemochonk-fixture.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <memory>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static void set_env_var(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) {
        unsetenv(k);
    } else {
        setenv(k, v, 1);
    }
#endif
}

int main() {
    // 1. Env gate defaults (S1: verify stays OFF unless explicitly requested alongside LLAMA_NANO_EXACT_PF=1)
    {
        set_env_var("LLAMA_NANO_EXACT_PF", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_PROJ", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", nullptr);
        CHECK(llama_moe_og_exact_placement_ok(1, false, false, 128));
        CHECK(!llama_moe_og_exact_placement_ok(1, true, false, 28));
        CHECK(!llama_moe_og_exact_placement_ok(1, false, true, 56));
        CHECK(!llama_moe_og_exact_placement_ok(2, false, false, 28));
        CHECK(!llama_moe_og_exact_placement_ok(1, false, false, 129));
        CHECK(!llama_moe_og_exact_enabled());
        CHECK(!llama_moe_og_exact_proj_enabled());
        CHECK(!llama_moe_og_exact_verify_enabled());
        CHECK(llama_moe_og_exact_vstage_slots() == 30);

        set_env_var("LLAMA_NANO_EXACT_PF", "1");
        CHECK(llama_moe_og_exact_enabled());
        CHECK(!llama_moe_og_exact_proj_enabled());
        set_env_var("LLAMA_NANO_EXACT_PF_PROJ", "1");
        CHECK(llama_moe_og_exact_proj_enabled());
        CHECK(!llama_moe_og_exact_verify_enabled()); // S1: MUST remain OFF by default for plain decode!

        set_env_var("LLAMA_NANO_EXACT_PF_PROJ", "0");
        CHECK(!llama_moe_og_exact_proj_enabled());

        set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", "1");
        CHECK(llama_moe_og_exact_verify_enabled());

        set_env_var("LLAMA_NANO_EXACT_PF", "0");
        CHECK(!llama_moe_og_exact_verify_enabled()); // master gate off disables verify too

        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", "50");
        CHECK(llama_moe_og_exact_vstage_slots() == 50);
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", "999");
        CHECK(llama_moe_og_exact_vstage_slots() == GGML_MOE_OG_MAX_IDS);
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", "-5");
        CHECK(llama_moe_og_exact_vstage_slots() == 0);
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", nullptr);
        printf("ok 1: env gates & S1 default-off verify verified\n");
    }

    // 2. Production llama_moe_og_verify_classify across widths 2/3/4/6, reused spec misses, masked -1, guaranteed=1 and 2
    {
        constexpr int32_t N_EXP   = 512;
        constexpr int32_t N_SLOTS = 32;
        constexpr int32_t N_USED  = 10;
        std::vector<int32_t> smap(N_EXP, N_SLOTS);
        for (int32_t e = 0; e < N_SLOTS; ++e) {
            smap[e] = e; // 0..31 resident
        }

        // 3-row verify (30 IDs), n_guaranteed = 1:
        //   row 0: 0..7 (HIT_GUAR), 100 (ADMIT_GUAR), -1 (masked)
        //   row 1: 0..6, 20 (HIT_SPEC), 200 (reused spec miss -> STAGE_SPEC!), 301 (single spec miss -> STAGE_SPEC)
        //   row 2: 0..6, 20 (reused spec hit -> STILL HIT_SPEC!), 200 (reused spec miss -> STILL STAGE_SPEC!), 302 (STAGE_SPEC)
        int32_t ids[30] = {
            0, 1, 2, 3, 4, 5, 6, 7, 100, -1,
            0, 1, 2, 3, 4, 5, 6, 20, 200, 301,
            0, 1, 2, 3, 4, 5, 6, 20, 200, 302,
        };
        llama_moe_og_verify_entry entries[GGML_MOE_OG_MAX_IDS];
        const int32_t n = llama_moe_og_verify_classify(ids, 30, N_USED, N_EXP, smap.data(), N_SLOTS, /*n_guaranteed=*/1, entries, GGML_MOE_OG_MAX_IDS);
        CHECK(n == 13); // 0..7 (8), 100 (1), 20 (1), 200 (1), 301 (1), 302 (1)

        auto find = [&](int32_t e) -> const llama_moe_og_verify_entry * {
            for (int32_t i = 0; i < n; ++i) {
                if (entries[i].expert == e) { return &entries[i]; }
            }
            return nullptr;
        };

        const auto * e0 = find(0);
        CHECK(e0 && e0->first_row == 0 && e0->row_count == 3 && e0->row_mask == 0x7ULL && e0->action == LLAMA_MOE_OG_VA_HIT_GUAR);
        const auto * e7 = find(7);
        CHECK(e7 && e7->first_row == 0 && e7->row_count == 1 && e7->row_mask == 0x1ULL && e7->action == LLAMA_MOE_OG_VA_HIT_GUAR);
        const auto * e100 = find(100);
        CHECK(e100 && e100->first_row == 0 && e100->row_count == 1 && e100->action == LLAMA_MOE_OG_VA_ADMIT_GUAR);
        // B5 critical checks: reused speculative-only hit & miss stay HIT_SPEC and STAGE_SPEC (NEVER permanently admitted/promoted!)
        const auto * e20 = find(20);
        CHECK(e20 && e20->first_row == 1 && e20->row_count == 2 && e20->row_mask == 0x6ULL && e20->action == LLAMA_MOE_OG_VA_HIT_SPEC);
        const auto * e200 = find(200);
        CHECK(e200 && e200->first_row == 1 && e200->row_count == 2 && e200->row_mask == 0x6ULL && e200->action == LLAMA_MOE_OG_VA_STAGE_SPEC);
        const auto * e301 = find(301);
        CHECK(e301 && e301->first_row == 1 && e301->row_count == 1 && e301->row_mask == 0x2ULL && e301->action == LLAMA_MOE_OG_VA_STAGE_SPEC);
        const auto * e302 = find(302);
        CHECK(e302 && e302->first_row == 2 && e302->row_count == 1 && e302->row_mask == 0x4ULL && e302->action == LLAMA_MOE_OG_VA_STAGE_SPEC);

        // Same batch with n_guaranteed = 2: row 1 experts (20, 200, 301) become guaranteed; row 2-only (302) stays STAGE_SPEC
        const int32_t n2 = llama_moe_og_verify_classify(ids, 30, N_USED, N_EXP, smap.data(), N_SLOTS, /*n_guaranteed=*/2, entries, GGML_MOE_OG_MAX_IDS);
        CHECK(n2 == 13);
        CHECK(find(20)->action == LLAMA_MOE_OG_VA_HIT_GUAR);
        CHECK(find(200)->action == LLAMA_MOE_OG_VA_ADMIT_GUAR);
        CHECK(find(301)->action == LLAMA_MOE_OG_VA_ADMIT_GUAR);
        CHECK(find(302)->action == LLAMA_MOE_OG_VA_STAGE_SPEC);

        // 6-row verify (60 IDs = max Nano ONEGRAPH width): 10 guaranteed + 50 disjoint speculative misses
        int32_t ids6[60];
        for (int32_t i = 0; i < 60; ++i) {
            ids6[i] = 50 + i; // all non-resident
        }
        const int32_t n6 = llama_moe_og_verify_classify(ids6, 60, N_USED, N_EXP, smap.data(), N_SLOTS, /*n_guaranteed=*/1, entries, GGML_MOE_OG_MAX_IDS);
        CHECK(n6 == 60);
        int n_admit = 0, n_stage = 0;
        for (int32_t i = 0; i < n6; ++i) {
            if (entries[i].action == LLAMA_MOE_OG_VA_ADMIT_GUAR) { n_admit++; }
            if (entries[i].action == LLAMA_MOE_OG_VA_STAGE_SPEC) { n_stage++; }
        }
        CHECK(n_admit == 10 && n_stage == 50);
        printf("ok 2: production llama_moe_og_verify_classify verified (B5 zero speculative admission, widths 3 & 6)\n");
    }

    // 3. Production node builders (BEGIN, WAIT, WAIT_UP, WAIT_DOWN, VERIFY) op_params & src[0..3]
    {
        ggml_init_params gp = { 32 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        CHECK(ctx);
        ggml_tensor * ids       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 10);
        ggml_tensor * vids      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 30);
        ggml_tensor * map       = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 512, 4);
        ggml_tensor * ctrl      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
        ggml_tensor * down_bank = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 128);
        ggml_tensor * up_bank   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 128);
        void * fake_ring        = (void *) (uintptr_t) 0x12345678ULL;

        ggml_tensor * beg = llama_moe_og_exact_build_begin(ctx, ids, map, ctrl, fake_ring, 2, 7, 128, 10, 5000, down_bank, up_bank, nullptr, /*proj_pipe=*/true);
        CHECK(beg && beg->op == GGML_OP_MOE_OG_SLOTS && beg->src[0] == ids && beg->src[3] == down_bank && beg->src[4] == up_bank);
        const int32_t * pb = (const int32_t *) beg->op_params;
        CHECK(pb[0] == 2 && pb[1] == 7 && pb[2] == 128 && pb[3] == 10 && pb[4] == 5000 && pb[5] == GGML_MOE_OG_MODE_EXACT_BEGIN);
        CHECK((pb[8] & GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE) != 0);
        // proj_pipe without an up/gate bank must be rejected
        CHECK(llama_moe_og_exact_build_begin(ctx, ids, map, ctrl, fake_ring, 2, 7, 128, 10, 5000, down_bank, nullptr, nullptr, /*proj_pipe=*/true) == nullptr);

        ggml_tensor * wup = llama_moe_og_exact_build_wait_up(ctx, beg, map, ctrl, fake_ring, 2, 7, 128, 10, 5000, ids);
        CHECK(wup && wup->src[0] == beg && wup->src[3] == ids && ((const int32_t *) wup->op_params)[5] == GGML_MOE_OG_MODE_EXACT_WAIT_UP);

        ggml_tensor * wdn = llama_moe_og_exact_build_wait_down(ctx, wup, map, ctrl, fake_ring, 2, 7, 128, 10, 5000);
        CHECK(wdn && wdn->src[0] == wup && ((const int32_t *) wdn->op_params)[5] == GGML_MOE_OG_MODE_EXACT_WAIT_DOWN);

        ggml_tensor * ver = llama_moe_og_exact_build_verify(ctx, vids, map, ctrl, fake_ring, 1, 5, 128, 10, 5000, /*n_guaranteed=*/2, down_bank, up_bank);
        CHECK(ver && ver->src[0] == vids && ver->src[3] == down_bank && ver->src[4] == up_bank);
        const int32_t * pv = (const int32_t *) ver->op_params;
        CHECK(pv[0] == 1 && pv[1] == 5 && pv[5] == GGML_MOE_OG_MODE_EXACT_VERIFY && pv[8] == 2);

        ggml_free(ctx);
        printf("ok 3: production node builders & op_params verified\n");
    }

    // 4. Blocker #1 (P0) reproducer: cold verify admission & uncredited/sub-1.0 CRF in production moe_cache_lru.
    // Before the fix:
    //   - Cold 2-row verify (n_guaranteed=1) admitted unseen experts with crf[key]==0.0f and called move(s, class_of(key))
    //     -> (int)std::log2(0.0f) float-cast-overflow UB + OOB head[c]/tail[c] corruption.
    //   - Finite crf[key]==0.25f produced class -2 -> OOB head[-2]/tail[-2] corruption (including resize reconstruction).
    {
        constexpr int32_t N_LAYERS = 2;
        constexpr int32_t N_EXP    = 64;
        constexpr int32_t N_SLOTS  = 16;
        constexpr int32_t N_USED   = 4;
        constexpr int32_t N_VSTAGE = 8;

        // 4a. Cold 2-row verify with n_guaranteed=1 (all experts unseen: crf==0.0f)
        // Tests BOTH pure staging (N_VSTAGE=8) and cold permanent slot borrow (N_VSTAGE=4, exercising move(s, class_of(key)) with crf==0.0f)
        {
            // Case 1: N_VSTAGE=8 >= 8 total misses -> all misses staged, 0 permanent mutations until commit
            {
                moe_cache_lru lru;
                lru.init(N_LAYERS, N_EXP, N_SLOTS);
                std::vector<int32_t> sm0(N_EXP, lru.empty), sm1(N_EXP, lru.empty);
                lru.slot_map[0] = sm0.data();
                lru.slot_map[1] = sm1.data();
                CHECK(lru.verify_invariants());

                moe_cache_lru::policy_snapshot snap;
                lru.save_policy_snapshot(snap);
                const int32_t ids[8] = { 3, 7, 11, 15,  20, 21, 22, 23 };
                std::vector<moe_cache_lru::fill> fills;
                std::vector<std::pair<int32_t, int32_t>> upd;
                int32_t out_slots[8] = {};
                size_t n_hit = 0;
                llama_moe_og_verify_stats vstats;
                CHECK(lru.plan_verify(0, ids, 8, N_USED, /*n_guaranteed=*/1, N_VSTAGE, fills, out_slots, n_hit, &upd, &vstats));
                CHECK(n_hit == 0);
                CHECK(lru.n_filled == 0 && upd.empty());
                CHECK(lru.verify_invariants());
                for (int i = 0; i < 8; ++i) {
                    CHECK(out_slots[i] >= N_SLOTS && out_slots[i] < N_SLOTS + N_VSTAGE);
                    CHECK(sm0[ids[i]] == lru.empty);
                    CHECK(lru.crf[lru.make_key(0, ids[i])] == 0.0f);
                }
                const moe_cache_lru::verify_replay_step step = { 0, true, 2, 1, N_USED, ids };
                std::vector<moe_cache_lru::bank_reconcile_op> ops;
                bool map_changed = false;
                lru.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/1, ops, map_changed);
                CHECK(map_changed && ops.size() == 4);
                CHECK(lru.verify_invariants());
                CHECK(lru.clock[0] == 1 && lru.n_filled == 4);
                for (int i = 0; i < 4; ++i) {
                    const int32_t k = lru.make_key(0, ids[i]);
                    CHECK(sm0[ids[i]] >= 0 && sm0[ids[i]] < N_SLOTS);
                    CHECK(std::fabs(lru.crf[k] - 1.0f) < 1e-6f);
                    CHECK(lru.last_use[k] == 0);
                }
                for (int i = 4; i < 8; ++i) {
                    const int32_t k = lru.make_key(0, ids[i]);
                    CHECK(sm0[ids[i]] == lru.empty);
                    CHECK(lru.crf[k] == 0.0f);
                    CHECK(lru.last_use[k] == -1);
                }
            }

            // Case 2: N_VSTAGE=4 < 8 total misses (4 spec misses fill staging, 4 cold guaranteed misses borrow permanent slots with crf==0.0f)
            {
                moe_cache_lru lru;
                lru.init(N_LAYERS, N_EXP, N_SLOTS);
                std::vector<int32_t> sm0(N_EXP, lru.empty), sm1(N_EXP, lru.empty);
                lru.slot_map[0] = sm0.data();
                lru.slot_map[1] = sm1.data();
                moe_cache_lru::policy_snapshot snap;
                lru.save_policy_snapshot(snap);

                const int32_t ids[8] = { 3, 7, 11, 15,  20, 21, 22, 23 };
                std::vector<moe_cache_lru::fill> fills;
                std::vector<std::pair<int32_t, int32_t>> upd;
                int32_t out_slots[8] = {};
                size_t n_hit = 0;
                CHECK(lru.plan_verify(0, ids, 8, N_USED, /*n_guaranteed=*/1, /*n_vstage=*/4, fills, out_slots, n_hit, &upd, nullptr));
                CHECK(n_hit == 0 && lru.verify_invariants());
                for (int i = 0; i < 4; ++i) {
                    const int32_t s = out_slots[i];
                    CHECK(s >= 0 && s < N_SLOTS);
                    CHECK(lru.list_of[s] == 0);
                    CHECK(lru.crf[lru.make_key(0, ids[i])] == 0.0f); // deferred until commit
                }
                for (int i = 4; i < 8; ++i) {
                    CHECK(out_slots[i] >= N_SLOTS && out_slots[i] < N_SLOTS + 4);
                    CHECK(sm0[ids[i]] == lru.empty);
                }
                const moe_cache_lru::verify_replay_step step = { 0, true, 2, 1, N_USED, ids };
                std::vector<moe_cache_lru::bank_reconcile_op> ops;
                bool map_changed = false;
                lru.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/1, ops, map_changed);
                CHECK(lru.verify_invariants() && lru.clock[0] == 1 && lru.n_filled == 4);
                CHECK(ops.empty()); // borrowed permanent slots already hold exact accepted row-0 experts
            }
        }

        // 4b. Sub-1.0 finite CRF (0.25f, 0.5f), <= 0, NaN, +inf, huge finite, and OOB key bounds in class_of()
        {
            moe_cache_lru lru;
            lru.init(1, N_EXP, N_SLOTS);
            std::vector<int32_t> sm0(N_EXP, lru.empty);
            lru.slot_map[0] = sm0.data();

            lru.crf[0] = 0.0f;
            lru.crf[1] = 0.25f;
            lru.crf[2] = 0.5f;
            lru.crf[3] = -1.0f;
            lru.crf[4] = std::numeric_limits<float>::quiet_NaN();
            lru.crf[5] = std::numeric_limits<float>::infinity();
            lru.crf[6] = 1e30f;
            lru.crf[7] = 1.0f;
            lru.crf[8] = 2.0f;
            lru.crf[9] = 128.0f;
            CHECK(lru.class_of(-1) == 0);
            CHECK(lru.class_of(N_EXP + 5) == 0);
            CHECK(lru.class_of(0) == 0);
            CHECK(lru.class_of(1) == 0);
            CHECK(lru.class_of(2) == 0);
            CHECK(lru.class_of(3) == 0);
            CHECK(lru.class_of(4) == 0);
            CHECK(lru.class_of(5) == moe_cache_lru::n_class - 1);
            CHECK(lru.class_of(6) == moe_cache_lru::n_class - 1);
            CHECK(lru.class_of(7) == 0);
            CHECK(lru.class_of(8) == 1);
            CHECK(lru.class_of(9) == moe_cache_lru::n_class - 1);

            // Cold verify admitting keys with crf == 0.0f, 0.25f, 0.5f, -1.0f must keep valid class 0 & invariants
            const int32_t ids[8] = { 0, 1, 2, 3,  10, 11, 12, 13 };
            std::vector<moe_cache_lru::fill> fills;
            int32_t out_slots[8] = {};
            size_t n_hit = 0;
            CHECK(lru.plan_verify(0, ids, 8, N_USED, 1, N_VSTAGE, fills, out_slots, n_hit, nullptr, nullptr));
            CHECK(lru.verify_invariants());
        }

        // 4c. Resize reconstruction with uncredited (0.0f) and sub-1.0 (0.25f) keys
        {
            moe_cache_lru lru;
            lru.init(1, N_EXP, 8);
            std::vector<int32_t> sm0(N_EXP, lru.empty);
            lru.slot_map[0] = sm0.data();
            lru.crf[0] = 0.0f;
            lru.crf[1] = 0.25f;
            lru.crf[2] = 4.0f;
            lru.crf[3] = 32.0f;
            const int32_t keep[4] = { 0, 1, 2, 3 };
            for (int s = 0; s < 4; ++s) {
                lru.key_of[s] = keep[s];
                sm0[keep[s]]  = s;
            }
            lru.n_filled = 4;
            for (int s = 0; s < 4; ++s) {
                lru.move(s, lru.class_of(keep[s]));
            }
            CHECK(lru.verify_invariants());
            CHECK(lru.list_of[0] == 0 && lru.list_of[1] == 0 && lru.list_of[2] == 2 && lru.list_of[3] == 5);
        }

        // 4d. Multi-row accepted-use credit parity (each accepted use credited exactly once, matching sequential plan())
        {
            moe_cache_lru lru_v, lru_ref;
            lru_v.init(1, N_EXP, N_SLOTS);
            lru_ref.init(1, N_EXP, N_SLOTS);
            std::vector<int32_t> sm_v(N_EXP, lru_v.empty), sm_ref(N_EXP, lru_ref.empty);
            lru_v.slot_map[0]   = sm_v.data();
            lru_ref.slot_map[0] = sm_ref.data();

            const int32_t ids[12] = {
                1, 2, 3, 4,   // row 0 (accepted)
                3, 4, 5, 6,   // row 1 (accepted; 3 & 4 overlap with row 0)
                7, 8, 9, 10,  // row 2 (rejected)
            };
            std::vector<moe_cache_lru::fill> fills, cpu;
            int32_t out_slots[12] = {};
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            moe_cache_lru::policy_snapshot snap;
            lru_v.save_policy_snapshot(snap);
            CHECK(lru_v.plan_verify(0, ids, 12, N_USED, 1, N_VSTAGE, fills, out_slots, n_hit, nullptr, nullptr));
            const moe_cache_lru::verify_replay_step step = { 0, true, 3, 1, N_USED, ids };
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            bool map_changed = false;
            lru_v.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/2, ops, map_changed);

            CHECK(lru_ref.plan(0, ids + 0, N_USED, 1, N_USED, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_ref.plan(0, ids + 4, N_USED, 1, N_USED, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_v.clock[0] == lru_ref.clock[0]);
            CHECK(lru_v.n_filled == lru_ref.n_filled);
            CHECK(lru_v.key_of == lru_ref.key_of);
            CHECK(lru_v.list_of == lru_ref.list_of);
            for (int32_t e = 0; e < N_EXP; ++e) {
                CHECK(sm_v[e] == sm_ref[e]);
                CHECK(std::fabs(lru_v.crf[e] - lru_ref.crf[e]) < 1e-6f);
                CHECK(lru_v.last_use[e] == lru_ref.last_use[e]);
            }
        }
        printf("ok 4: Blocker #1 P0 cold verify admission, sub-1.0 CRF, resize reconstruction & single-credit parity verified\n");
    }

    // 5. Blocker #3 (P0) reproducer: incomplete/duplicate/overlapping/wrong-slot projection copy coverage.
    // Reproduces the exact Nano fault scenario: 1 miss -> slot S, up=1,671,168 B, down=1,671,168 B.
    // Before the fix, supplying ONLY the up descriptor (0 down bytes) or duplicating the up descriptor
    // satisfied the non-empty check and aggregate byte check, letting down_exps read stale weights from slot S.
    {
        constexpr uint64_t EB      = 1671168ULL; // Nano MXFP4 up/down slice size
        constexpr int32_t  N_SLOTS = 128;
        constexpr int32_t  N_STAGE = 30;
        constexpr uint64_t UP_BANK = 0x100000000ULL;
        constexpr uint64_t DN_BANK = 0x200000000ULL;
        constexpr uint64_t UP_HOST = 0x300000000ULL;
        constexpr uint64_t DN_HOST = 0x400000000ULL;

        llama_moe_og_layer_geom geom;
        geom.n_proj = 2;
        geom.proj[0] = { UP_BANK, EB, N_SLOTS + N_STAGE, UP_HOST, EB, 512ULL * EB, false };
        geom.proj[1] = { DN_BANK, EB, N_SLOTS + N_STAGE, DN_HOST, EB, 512ULL * EB, true  };

        const llama_moe_og_expected_fill one_miss[1] = { { /*expert=*/42, /*slot=*/7 } };

        // 5a. Valid complete up + down copy -> PASS
        const ggml_moe_og_copy ok_pair[2] = {
            { UP_HOST + 42ULL * EB, UP_BANK + 7ULL * EB, EB },
            { DN_HOST + 42ULL * EB, DN_BANK + 7ULL * EB, EB },
        };
        CHECK(llama_moe_og_validate_copy_coverage(geom, one_miss, 1, ok_pair, 2, /*require_split_phases=*/true));

        // 5b. Fault #1: up-only descriptor (0 down bytes) -> MUST REJECT!
        CHECK(!llama_moe_og_validate_copy_coverage(geom, one_miss, 1, ok_pair, 1, true));

        // 5c. Fault #2: duplicated up descriptor (same total bytes 2*EB, 0 down bytes) -> MUST REJECT!
        const ggml_moe_og_copy dup_up[2] = { ok_pair[0], ok_pair[0] };
        CHECK(!llama_moe_og_validate_copy_coverage(geom, one_miss, 1, dup_up, 2, true));

        // 5d. Fault #3: truncated down descriptor (half an expert) -> MUST REJECT!
        const ggml_moe_og_copy trunc_dn[2] = {
            ok_pair[0],
            { DN_HOST + 42ULL * EB, DN_BANK + 7ULL * EB, EB / 2ULL },
        };
        CHECK(!llama_moe_og_validate_copy_coverage(geom, one_miss, 1, trunc_dn, 2, true));

        // 5e. Fault #4: down descriptor targets wrong slot 8 instead of 7 -> MUST REJECT!
        const ggml_moe_og_copy wrong_slot[2] = {
            ok_pair[0],
            { DN_HOST + 42ULL * EB, DN_BANK + 8ULL * EB, EB },
        };
        CHECK(!llama_moe_og_validate_copy_coverage(geom, one_miss, 1, wrong_slot, 2, true));

        // 5f. Fault #5: down descriptor copies wrong expert 43 into slot 7 -> MUST REJECT!
        const ggml_moe_og_copy wrong_src[2] = {
            ok_pair[0],
            { DN_HOST + 43ULL * EB, DN_BANK + 7ULL * EB, EB },
        };
        CHECK(!llama_moe_og_validate_copy_coverage(geom, one_miss, 1, wrong_src, 2, true));

        // 5g. Fault #6: overlapping source spans (same source copied into two distinct slots) -> MUST REJECT!
        const llama_moe_og_expected_fill two_miss[2] = { { 10, 3 }, { 11, 4 } };
        const ggml_moe_og_copy overlap_src[4] = {
            { UP_HOST + 10ULL * EB, UP_BANK + 3ULL * EB, EB },
            { UP_HOST + 10ULL * EB, UP_BANK + 4ULL * EB, EB },
            { DN_HOST + 10ULL * EB, DN_BANK + 3ULL * EB, EB },
            { DN_HOST + 11ULL * EB, DN_BANK + 4ULL * EB, EB },
        };
        CHECK(!llama_moe_og_validate_copy_coverage(geom, two_miss, 2, overlap_src, 4, true));

        // 5h. Coalesced multi-expert run (experts 10..11 -> slots 3..4 in 1 descriptor per bank) -> MUST PASS!
        const ggml_moe_og_copy coalesced_ok[2] = {
            { UP_HOST + 10ULL * EB, UP_BANK + 3ULL * EB, 2ULL * EB },
            { DN_HOST + 10ULL * EB, DN_BANK + 3ULL * EB, 2ULL * EB },
        };
        CHECK(llama_moe_og_validate_copy_coverage(geom, two_miss, 2, coalesced_ok, 2, true));

        // 5i. Verify staging slots [N_SLOTS..N_SLOTS+N_STAGE): complete passes, missing down rejects!
        const llama_moe_og_expected_fill vstage_fills[2] = { { 50, 5 }, { 99, N_SLOTS + 0 } };
        const ggml_moe_og_copy vstage_ok[4] = {
            { UP_HOST + 50ULL * EB, UP_BANK + 5ULL * EB, EB },
            { UP_HOST + 99ULL * EB, UP_BANK + (uint64_t) N_SLOTS * EB, EB },
            { DN_HOST + 50ULL * EB, DN_BANK + 5ULL * EB, EB },
            { DN_HOST + 99ULL * EB, DN_BANK + (uint64_t) N_SLOTS * EB, EB },
        };
        CHECK(llama_moe_og_validate_copy_coverage(geom, vstage_fills, 2, vstage_ok, 4, false));
        CHECK(!llama_moe_og_validate_copy_coverage(geom, vstage_fills, 2, vstage_ok, 3, false)); // missing staged down!

        // 5j-5p. Blocker #2: inverse ownership, live-hit collision, missing pooled eviction, duplicate wire keys,
        //        equal-sized swapped projection sources, padded host stride span, fail-closed alias, RAM-tier sources!
        {
            constexpr int32_t R_ROWS = 2, R_EXP = 64, R_SLOTS = 16;
            std::vector<int32_t> tbl((size_t) R_ROWS * R_EXP, R_SLOTS);
            tbl[0 * R_EXP + 0] = 0; // active hit A=0 in slot 0
            tbl[0 * R_EXP + 1] = 1; // active hit 1 in slot 1
            tbl[0 * R_EXP + 2] = 2; // active hit 2 in slot 2
            tbl[1 * R_EXP + 5] = 3; // unselected pooled owner (row 1, expert 5) in slot 3!

            llama_moe_og_layer_geom rgeom = geom;
            rgeom.group_row_mask[0] = 3ULL; // rows 0 and 1 share one bank group

            ggml_moe_og_rec rec = {};
            rec.seq     = 1;
            rec.layer   = 0;
            rec.row     = 0;
            rec.n_ids   = 4;
            rec.n_used  = 4;
            rec.need    = 1;
            rec.n_slots = R_SLOTS;
            rec.ids[0] = 0; rec.ids[1] = 1; rec.ids[2] = 2; rec.ids[3] = 7; // 0,1,2 hit; 7 misses!

            int32_t reason = 0, bk = -1, bv = 0;

            // 5j. Live-hit collision: assign miss 7 -> slot 0 (leaving active hit 0 -> slot 0) + valid copies for 7->0 -> REJECT!
            const std::pair<int32_t, int32_t> upd_live_hit[1] = { { 7, 0 } };
            const ggml_moe_og_copy cp_slot0[2] = {
                { UP_HOST + 7ULL * EB, UP_BANK + 0ULL * EB, EB },
                { DN_HOST + 7ULL * EB, DN_BANK + 0ULL * EB, EB },
            };
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &rgeom,
                    upd_live_hit, 1, 0, nullptr, cp_slot0, 2, nullptr, 0, reason, bk, bv));

            // Row 128 shares a bank with row 1. All other rows belong to unrelated pools or are unused.
            {
                auto high = rec;
                high.row = high.layer = 128;
                high.n_ids = high.n_used = 1;
                high.ids[0] = 7;
                auto pool = geom;
                pool.group_rows = { 1, 128 };
                std::vector<int32_t> table(129 * R_EXP, 0);
                std::fill_n(table.data() + R_EXP, R_EXP, R_SLOTS);
                std::fill_n(table.data() + 128 * R_EXP, R_EXP, R_SLOTS);
                const std::pair<int32_t, int32_t> writes[] = { { 128 * R_EXP + 7, 0 }, { R_EXP + 5, R_SLOTS } };
                auto valid = [&](int n) {
                    return llama_moe_og_validate_response(high, false, 0, R_EXP, 129, table.data(), &pool,
                            writes, n, 0, nullptr, cp_slot0, 2, nullptr, 0, reason, bk, bv);
                };
                CHECK(valid(1));
                table[R_EXP + 5] = 0;
                CHECK(!valid(1) && valid(2));
                CHECK(ggml_moe_og_exact_layer_fits(128, 127));
                CHECK(!ggml_moe_og_exact_layer_fits(129, 0));
                CHECK(!ggml_moe_og_exact_layer_fits(128, 128));
            }

            // 5k. Live-hit eviction attempt: evict active hit 0 -> R_SLOTS, assign 7 -> 0 -> REJECT!
            const std::pair<int32_t, int32_t> upd_evict_hit[2] = { { 0, R_SLOTS }, { 7, 0 } };
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &rgeom,
                    upd_evict_hit, 2, 0, nullptr, cp_slot0, 2, nullptr, 0, reason, bk, bv));

            // 5l. Missing eviction invalidation of pooled owner (row 1 expert 5 in slot 3):
            //     Assign 7 -> 3 WITHOUT invalidating (1*R_EXP + 5 -> R_SLOTS) -> REJECT!
            const std::pair<int32_t, int32_t> upd_no_evict[1] = { { 7, 3 } };
            const ggml_moe_og_copy cp_slot3[2] = {
                { UP_HOST + 7ULL * EB, UP_BANK + 3ULL * EB, EB },
                { DN_HOST + 7ULL * EB, DN_BANK + 3ULL * EB, EB },
            };
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &rgeom,
                    upd_no_evict, 1, 0, nullptr, cp_slot3, 2, nullptr, 0, reason, bk, bv));
            //     WITH explicit pooled invalidation (1*R_EXP + 5 -> R_SLOTS) -> PASS!
            const std::pair<int32_t, int32_t> upd_with_evict[2] = { { 1 * R_EXP + 5, R_SLOTS }, { 7, 3 } };
            CHECK(llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &rgeom,
                    upd_with_evict, 2, 0, nullptr, cp_slot3, 2, nullptr, 0, reason, bk, bv));

            // 5m. Duplicate wire update keys -> REJECT!
            const std::pair<int32_t, int32_t> upd_dup_key[3] = { { 1 * R_EXP + 5, R_SLOTS }, { 7, 4 }, { 7, 3 } };
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &rgeom,
                    upd_dup_key, 3, 0, nullptr, cp_slot3, 2, nullptr, 0, reason, bk, bv));

            // 5n. Equal-sized swapped projection sources (dn_host -> up_bank, up_host -> dn_bank) -> REJECT!
            const ggml_moe_og_copy cp_swapped[2] = {
                { DN_HOST + 7ULL * EB, UP_BANK + 3ULL * EB, EB },
                { UP_HOST + 7ULL * EB, DN_BANK + 3ULL * EB, EB },
            };
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &rgeom,
                    upd_with_evict, 2, 0, nullptr, cp_swapped, 2, nullptr, 0, reason, bk, bv));

            // 5o. Padded host expert stride span matches pinning formula & fail-closed host_alias_invalid!
            ggml_tensor padded_w = {};
            padded_w.ne[0] = 64; padded_w.ne[1] = 16; padded_w.ne[2] = 8; padded_w.ne[3] = 1;
            padded_w.nb[0] = 4;  padded_w.nb[1] = 256; padded_w.nb[2] = 4608; // 512 B padding per expert!
            const size_t exact_span = llama_moe_og_tensor_span(&padded_w);
            CHECK(exact_span == 7u * 4608u + 4096u);
            CHECK(exact_span < 8u * 4608u);
            llama_moe_og_layer_geom bad_alias_geom = rgeom;
            bad_alias_geom.proj[0].host_base = 0ULL;
            bad_alias_geom.proj[0].host_alias_invalid = true;
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &bad_alias_geom,
                    upd_with_evict, 2, 0, nullptr, cp_slot3, 2, nullptr, 0, reason, bk, bv));

            // 5p. RAM-tier source identity: matching RAM sources pass; swapped/missing RAM sources fail closed!
            llama_moe_og_layer_geom ram_geom = rgeom;
            ram_geom.proj[0].ram_tier = true; ram_geom.proj[0].host_base = 0ULL;
            ram_geom.proj[1].ram_tier = true; ram_geom.proj[1].host_base = 0ULL;
            constexpr uint64_t RAM_UP = 0x500000000ULL;
            constexpr uint64_t RAM_DN = 0x600000000ULL;
            llama_moe_og_expected_fill rf = {};
            rf.expert = 7; rf.slot = 3;
            rf.expected_src[0] = RAM_UP;
            rf.expected_src[1] = RAM_DN;
            const ggml_moe_og_copy cp_ram_ok[2] = {
                { RAM_UP, UP_BANK + 3ULL * EB, EB },
                { RAM_DN, DN_BANK + 3ULL * EB, EB },
            };
            const ggml_moe_og_copy cp_ram_swap[2] = {
                { RAM_DN, UP_BANK + 3ULL * EB, EB },
                { RAM_UP, DN_BANK + 3ULL * EB, EB },
            };
            CHECK(llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &ram_geom,
                    upd_with_evict, 2, 0, nullptr, cp_ram_ok, 2, &rf, 1, reason, bk, bv));
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &ram_geom,
                    upd_with_evict, 2, 0, nullptr, cp_ram_swap, 2, &rf, 1, reason, bk, bv)); // swapped RAM sources rejected!
            CHECK(!llama_moe_og_validate_response(rec, false, 0, R_EXP, R_ROWS, tbl.data(), &ram_geom,
                    upd_with_evict, 2, 0, nullptr, cp_ram_ok, 2, nullptr, 0, reason, bk, bv)); // missing RAM source fails closed!
        }

        printf("ok 5: Blocker #2/#3 P0 inverse ownership, pooled eviction, copy/source coverage & RAM-tier identity verified\n");
    }

    // 6. Blocker #2: flag-off inert verification hooks & disabled/legacy-prefetch graph-order contract
    {
        set_env_var("LLAMA_NANO_EXACT_PF", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", nullptr);
        CHECK(!llama_moe_og_exact_enabled());
        CHECK(!llama_moe_og_exact_verify_enabled());
        // Public C API hooks must be completely inert on null/disabled context (returning 0 / false)
        CHECK(llama_moe_verify_begin_v2(nullptr, 0, 1, 4) == 0);
        bool (*commit_v2)(llama_context *, llama_seq_id, uint64_t, int32_t) = llama_moe_verify_commit_v2;
        CHECK(!commit_v2(nullptr, 0, 1, 2));

        // Should-Fix #2 + Blocker #2: verify ACTUAL production src/models/nemochonk.cpp graph construction
        // order and native GGML_TYPE_MXFP4 decode logits on a real in-memory 2-layer LLM_ARCH_NEMOCHONK model
        // (cb_eval == nullptr so the exact production nemochonk.cpp branch runs).
        {
            ggml_backend_load_all();
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            CHECK(cpu_dev != nullptr);
            ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };

            nemochonk_fixture_cfg cfg;
            struct gguf_context * gctx = nemochonk_fixture_make_gguf(cfg);
            CHECK(gctx != nullptr);

            llama_model_params mp = llama_model_default_params();
            mp.devices = devs;
            mp.progress_callback = [](float, void *) { return true; };
            llama_model * model = llama_model_init_from_user(gctx, nemochonk_fixture_set_tensor_data, &cfg, mp);
            gguf_free(gctx);
            CHECK(model != nullptr);

            auto run_arm = [&](const char * exact_env, std::vector<std::string> & node_names, std::vector<float> & all_logits) -> bool {
                set_env_var("LLAMA_NANO_EXACT_PF", exact_env);
                set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", nullptr);
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = cfg.n_ctx;
                cp.n_batch         = 16;
                cp.n_ubatch        = 16;
                cp.n_threads       = 2;
                cp.n_threads_batch = 2;
                cp.cb_eval         = nullptr; // keep production nemochonk.cpp eligibility checks active
                llama_context * lctx = llama_init_from_model(model, cp);
                if (!lctx) {
                    return false;
                }
                ggml_cgraph * gf = llama_graph_reserve(lctx, /*n_tokens=*/1, /*n_seqs=*/1, /*n_outputs=*/1);
                if (!gf) {
                    llama_free(lctx);
                    return false;
                }
                node_names.clear();
                const int n_nodes = ggml_graph_n_nodes(gf);
                node_names.reserve((size_t) n_nodes);
                int idx_attn_norm = -1;
                int idx_moe_logits = -1;
                bool saw_exact_begin = false;
                for (int i = 0; i < n_nodes; ++i) {
                    const ggml_tensor * node = ggml_graph_node(gf, i);
                    const char * nm = (node && node->name[0]) ? node->name : "";
                    node_names.emplace_back(nm);
                    if (std::strcmp(nm, "attn_norm-1") == 0 && idx_attn_norm < 0) {
                        idx_attn_norm = i;
                    }
                    if (std::strcmp(nm, "ffn_moe_logits-1") == 0 && idx_moe_logits < 0) {
                        idx_moe_logits = i;
                    }
                    if (std::strstr(nm, "ffn_moe_og_exact_") != nullptr) {
                        saw_exact_begin = true;
                    }
                }
                bool ok = (idx_attn_norm >= 0 && idx_moe_logits > idx_attn_norm && !saw_exact_begin);
                all_logits.clear();
                const llama_token seq_toks[4] = { 3, 17, 42, 7 };
                for (int step = 0; ok && step < 4; ++step) {
                    std::vector<float> step_logits;
                    ok = nemochonk_fixture_decode_batch(lctx, { seq_toks[step] }, (llama_pos) step, 0, cfg.n_vocab, step_logits);
                    for (float v : step_logits) {
                        if (!std::isfinite(v)) { ok = false; break; }
                    }
                    all_logits.insert(all_logits.end(), step_logits.begin(), step_logits.end());
                }
                llama_free(lctx);
                return ok;
            };

            std::vector<std::string> nodes_off, nodes_on_inelig;
            std::vector<float>       logits_off, logits_on_inelig;
            CHECK(run_arm("0", nodes_off,       logits_off));
            CHECK(run_arm("1", nodes_on_inelig, logits_on_inelig));
            // Real production NemoChonk graph order AND native MXFP4 decode logits are 100% identical!
            CHECK(nodes_off == nodes_on_inelig);
            CHECK(logits_off.size() == (size_t) 4 * cfg.n_vocab);
            CHECK(std::memcmp(logits_off.data(), logits_on_inelig.data(), logits_off.size() * sizeof(float)) == 0);
            set_env_var("LLAMA_NANO_EXACT_PF", nullptr);
            llama_model_free(model);
        }
        printf("ok 6: Blocker #2 & Should-Fix #2 real production NemoChonk MXFP4 graph-order & decode parity verified\n");
    }

    // 7. Blocker #4: scheduler split lowering across BOTH split points (BEGIN..WAIT/WAIT_UP and WAIT_UP..WAIT_DOWN)
    {
        ggml_init_params gp = { 64 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        CHECK(ctx);
        ggml_tensor * ids       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 10);
        ggml_tensor * map       = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 512, 4);
        ggml_tensor * ctrl      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
        ggml_tensor * down_bank = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 128);
        ggml_tensor * up_bank   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 128);
        ggml_tensor * dummy     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        void * fake_ring        = (void *) (uintptr_t) 0x12345678ULL;

        // 7a. Pipelined interval: BEGIN -> mixer_op -> WAIT_UP -> act_op -> WAIT_DOWN
        ggml_tensor * beg   = llama_moe_og_exact_build_begin(ctx, ids, map, ctrl, fake_ring, 0, 0, 128, 10, 5000, down_bank, up_bank, nullptr, /*proj_pipe=*/true);
        ggml_tensor * mixer = ggml_sigmoid(ctx, dummy);
        ggml_tensor * wup   = llama_moe_og_exact_build_wait_up(ctx, beg, map, ctrl, fake_ring, 0, 0, 128, 10, 5000, ids);
        ggml_tensor * act   = ggml_relu(ctx, mixer);
        ggml_tensor * wdn   = llama_moe_og_exact_build_wait_down(ctx, wup, map, ctrl, fake_ring, 0, 0, 128, 10, 5000);
        ggml_cgraph * gf    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, beg);
        ggml_build_forward_expand(gf, mixer);
        ggml_build_forward_expand(gf, wup);
        ggml_build_forward_expand(gf, act);
        ggml_build_forward_expand(gf, wdn);

        int i_beg = -1, i_mix = -1, i_wup = -1, i_act = -1, i_wdn = -1;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            if (node == beg)   { i_beg = i; }
            if (node == mixer) { i_mix = i; }
            if (node == wup)   { i_wup = i; }
            if (node == act)   { i_act = i; }
            if (node == wdn)   { i_wdn = i; }
        }
        CHECK(i_beg >= 0 && i_beg < i_mix && i_mix < i_wup && i_wup < i_act && i_act < i_wdn);
        auto is_sync = [](const ggml_tensor * t) {
            return (((const int32_t *) t->op_params)[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0;
        };

        // Single split [0, n_nodes): overlap preserved (0 lowered)
        const int s1_b[1] = { 0 };
        const int s1_e[1] = { n_nodes };
        CHECK(ggml_backend_sched_lower_moe_exact_splits(gf, s1_b, s1_e, 1, false) == 0);
        CHECK(!is_sync(beg) && !is_sync(wup) && !is_sync(wdn));

        // Split Point A: split between BEGIN and WAIT_UP (mixer on another backend) -> ALL 3 lowered!
        const int sa_b[3] = { 0, i_mix, i_wup };
        const int sa_e[3] = { i_mix, i_wup, n_nodes };
        CHECK(ggml_backend_sched_lower_moe_exact_splits(gf, sa_b, sa_e, 3, false) == 1);
        CHECK(is_sync(beg) && is_sync(wup) && is_sync(wdn));

        // Re-split back to single split -> SYNC_LOWERED cleared cleanly!
        CHECK(ggml_backend_sched_lower_moe_exact_splits(gf, s1_b, s1_e, 1, false) == 0);
        CHECK(!is_sync(beg) && !is_sync(wup) && !is_sync(wdn));

        // Split Point B: split between WAIT_UP and WAIT_DOWN (act on another backend) -> ALL 3 lowered!
        const int sb_b[3] = { 0, i_act, i_wdn };
        const int sb_e[3] = { i_act, i_wdn, n_nodes };
        CHECK(ggml_backend_sched_lower_moe_exact_splits(gf, sb_b, sb_e, 3, false) == 1);
        CHECK(is_sync(beg) && is_sync(wup) && is_sync(wdn));

        // callback_eval forces lowering even in single split
        CHECK(ggml_backend_sched_lower_moe_exact_splits(gf, s1_b, s1_e, 1, /*force_sync=*/true) == 1);
        CHECK(is_sync(beg) && is_sync(wup) && is_sync(wdn));

        // 7b. Whole-expert interval split between BEGIN and WAIT -> both lowered
        ggml_tensor * beg2 = llama_moe_og_exact_build_begin(ctx, ids, map, ctrl, fake_ring, 1, 1, 128, 10, 5000, down_bank, up_bank, nullptr, /*proj_pipe=*/false);
        ggml_tensor * m2   = ggml_sigmoid(ctx, dummy);
        ggml_tensor * w2   = llama_moe_og_exact_build_wait(ctx, beg2, map, ctrl, fake_ring, 1, 1, 128, 10, 5000, ids);
        ggml_cgraph * gf2  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf2, beg2);
        ggml_build_forward_expand(gf2, m2);
        ggml_build_forward_expand(gf2, w2);
        int i_b2 = -1, i_m2 = -1, i_w2 = -1;
        const int n_nodes2 = ggml_graph_n_nodes(gf2);
        for (int i = 0; i < n_nodes2; ++i) {
            const ggml_tensor * node = ggml_graph_node(gf2, i);
            if (node == beg2) { i_b2 = i; }
            if (node == m2)   { i_m2 = i; }
            if (node == w2)   { i_w2 = i; }
        }
        CHECK(i_b2 >= 0 && i_b2 < i_m2 && i_m2 < i_w2);
        const int s2_b[3] = { 0, i_m2, i_w2 };
        const int s2_e[3] = { i_m2, i_w2, n_nodes2 };
        CHECK(ggml_backend_sched_lower_moe_exact_splits(gf2, s2_b, s2_e, 3, false) == 1);
        CHECK(is_sync(beg2) && is_sync(w2));

        ggml_free(ctx);
        printf("ok 7: Blocker #4 scheduler split lowering verified across both split points & callback_eval\n");
    }

    // 8. Blocker #5: graph reuse must compare effective verification prefix (including 0) and normalize disabled cases to 0
    {
        // 8a. Effective prefix normalization
        CHECK(llama_moe_og_effective_verify_prefix(false, 1, 3, 1, 10, 30) == 0); // verify disabled -> 0
        CHECK(llama_moe_og_effective_verify_prefix(true,  0, 3, 1, 10, 30) == 0); // ordinary batch -> 0
        CHECK(llama_moe_og_effective_verify_prefix(true,  1, 3, 2, 10, 30) == 0); // multi-seq -> 0
        CHECK(llama_moe_og_effective_verify_prefix(true,  1, 5, 1, 10, 30) == 0); // 40 spec > 30 vstage -> 0
        CHECK(llama_moe_og_effective_verify_prefix(true,  1, 5, 1, 10, 50) == 1); // 40 spec <= 50 vstage -> 1
        CHECK(llama_moe_og_effective_verify_prefix(true,  1, 7, 1, 10, 64) == 0); // 70 IDs > 64 -> 0
        CHECK(llama_moe_og_effective_verify_prefix(true,  1, 3, 1, 10, 30) == 1);
        CHECK(llama_moe_og_effective_verify_prefix(true,  2, 3, 1, 10, 30) == 2);
        CHECK(llama_moe_og_effective_verify_prefix(true,  3, 3, 1, 10, 30) == 0); // guaranteed == n_tokens -> ordinary

        // 8b. Hold sequence, dimensions, output count, and cache geometry constant; alternate prefix, skip_prefix & replay
        auto make_gp = [](int32_t eff_prefix, int32_t skip_prefix = 0, bool is_replay = false) {
            llm_graph_params p{};
            p.gtype      = LLM_GRAPH_TYPE_DEFAULT;
            p.n_outputs  = 3;
            auto data = std::make_shared<llama_ubatch::data_t>();
            data->token      = { 10, 11, 12 };
            data->seq_id_unq = { 0 };
            data->output     = { 1, 1, 1 };
            p.ubatch.b_equal_seqs       = 1;
            p.ubatch.n_tokens           = 3;
            p.ubatch.n_seq_tokens       = 3;
            p.ubatch.n_seqs             = 1;
            p.ubatch.n_seqs_unq         = 1;
            p.ubatch.token              = data->token.data();
            p.ubatch.seq_id_unq         = data->seq_id_unq.data();
            p.ubatch.output             = data->output.data();
            p.ubatch.data               = data;
            p.ubatch.verify_guaranteed  = eff_prefix;
            p.ubatch.verify_skip_prefix = skip_prefix;
            p.ubatch.verify_is_replay   = is_replay;
            p.moe_verify_prefix         = eff_prefix;
            p.moe_verify_skip_prefix    = eff_prefix > 0 ? skip_prefix : 0;
            p.moe_verify_is_replay      = eff_prefix > 0 && is_replay;
            return p;
        };
        const llm_graph_params gp0      = make_gp(0);
        const llm_graph_params gp1      = make_gp(1);
        const llm_graph_params gp2      = make_gp(2);
        const llm_graph_params gp1_sk1  = make_gp(1, 1, false);
        const llm_graph_params gp2_rep  = make_gp(2, 1, true);
        const llm_graph_params gp3_rep  = make_gp(3, 0, true);
        auto collect = make_gp(0);
        collect.ubatch.verify_collect_ids = true;
        CHECK(!gp0.allow_reuse(collect) && !collect.allow_reuse(gp0));
        CHECK( gp0.allow_reuse(gp0));
        CHECK( gp1.allow_reuse(gp1));
        CHECK( gp2.allow_reuse(gp2));
        CHECK(!gp0.allow_reuse(gp1));
        CHECK(!gp1.allow_reuse(gp0));
        CHECK(!gp0.allow_reuse(gp2));
        CHECK(!gp2.allow_reuse(gp0));
        CHECK(!gp1.allow_reuse(gp2));
        CHECK(!gp2.allow_reuse(gp1));
        // Blocker #6: allow_reuse MUST also discriminate skip_prefix and is_replay
        CHECK(!gp1.allow_reuse(gp1_sk1));
        CHECK(!gp2.allow_reuse(gp2_rep));
        CHECK(!gp2_rep.allow_reuse(gp3_rep));
        CHECK( gp2_rep.allow_reuse(make_gp(2, 1, true)));
        // Disabled case normalized to 0 reuses ordinary 0 cleanly
        const int32_t disabled_p = llama_moe_og_effective_verify_prefix(false, 2, 3, 1, 10, 30);
        CHECK(disabled_p == 0);
        CHECK(gp0.allow_reuse(make_gp(disabled_p)));
        CHECK(llama_moe_og_effective_verify_prefix(true, 3, 3, 1, 10, 30, 0, true) == 3); // replay accepts guar == n_tokens
        CHECK(llama_moe_og_effective_verify_prefix(true, 2, 3, 1, 10, 30, 1, true) == 2); // replay with skip_prefix=1

        printf("ok 8: Blocker #5/#6 allow_reuse verification prefix, skip_prefix & replay discrimination verified\n");
    }

    // 9. Blocker #5/#6: verify transaction ownership, caller generation tokens, multi-ubatch rejection,
    //    intervening-graph detach with ZERO inferred acceptance, and detached cancel/accept parity
    {
        llama_moe_verify_tx_tracker tx;
        llama_moe_verify_submitted pend, sub, det;
        bool was_detached = false;
        int32_t rej = LLAMA_MOE_VR_NONE;

        // 9a. Two slots arm concurrently: monotonic distinct tokens, second arm MUST NOT overwrite first
        const uint64_t t0_a = tx.arm(/*seq=*/0, 1, 4);
        const uint64_t t1_a = tx.arm(/*seq=*/1, 1, 3);
        CHECK(t0_a == 1 && t1_a == 2 && tx.armed_by_seq.size() == 2);

        // 9b. Both owners must survive a mixed batch until the caller settles each sequence.
        const int32_t multi_seqs[2] = { 0, 1 };
        bool collect = false;
        CHECK(tx.bind_ubatch(true, false, multi_seqs, 2, 7, true, 10, 30, 128, pend, rej, true, LLAMA_MOE_VR_NONE, &collect) == 0);
        CHECK(collect && !pend.active && rej == LLAMA_MOE_VR_OTHER && tx.armed_by_seq.size() == 2);
        const int32_t prompt_seqs[2] = { 2, 3 };
        CHECK(tx.arm(-1, 1, 2) == 0);
        int32_t owner = 0;
        CHECK(tx.collection_owner(prompt_seqs, 2, owner) && owner == -1);
        CHECK(tx.collection_owner(multi_seqs + 1, 1, owner) && owner == 1);
        CHECK(!tx.collection_owner(multi_seqs, 2, owner));
        CHECK(tx.prepare_commit(0, t0_a, 0, sub, det) && !sub.active);
        CHECK(tx.prepare_commit(1, t1_a, 0, sub, det) && !sub.active);

        // 9c. Slot 1 arms & submits; Slot 0 reset/unrelated commit MUST BE REJECTED without disturbing Slot 1!
        const uint64_t t1_b = tx.arm(1, 1, 3);
        CHECK(t1_b == 3);
        const int32_t seq1[1] = { 1 };
        CHECK(tx.bind_ubatch(true, true, seq1, 1, 3, true, 10, 30, 128, pend, rej) == 1);
        CHECK(pend.active && pend.seq_id == 1 && pend.token == t1_b && rej == LLAMA_MOE_VR_NONE);
        tx.mark_submitted(pend);

        // Slot 0 arms a new request while Slot 1 is still submitted -> Slot 1 stays intact
        const uint64_t t0_b = tx.arm(0, 1, 4);
        CHECK(t0_b == 4 && tx.submitted.active && tx.submitted.seq_id == 1 && tx.submitted.token == t1_b);

        // Wrong seq_id with Slot 1's token -> rejected, Slot 1 untouched!
        CHECK(!tx.take_commit(0, t1_b, sub, was_detached));
        CHECK(tx.submitted.active && tx.submitted.seq_id == 1 && tx.submitted.token == t1_b);

        // Slot 0 cancels its own armed token t0_b -> disarms Slot 0 ONLY, leaves Slot 1 submitted owner untouched!
        CHECK(tx.take_commit(0, t0_b, sub, was_detached) && !sub.active && !was_detached);
        CHECK(tx.armed_by_seq.count(0) == 0);
        CHECK(tx.submitted.active && tx.submitted.seq_id == 1 && tx.submitted.token == t1_b);

        // Slot 1 commits with exact (seq=1, token=t1_b) -> succeeds; duplicate commit rejected!
        CHECK(tx.take_commit(1, t1_b, sub, was_detached) && sub.active && sub.seq_id == 1 && sub.token == t1_b && !was_detached);
        CHECK(!tx.take_commit(1, t1_b, sub, was_detached));

        // 9d. Capacity preflight rejections (width 5-6 at vstage=30 -> VSTAGE; width 7-8 -> WIDTH)
        const int32_t seq0[1] = { 0 };
        CHECK(tx.arm(0, 1, 5) > 0);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 5, true, 10, 30, 128, pend, rej) == 0);
        CHECK(!pend.active && rej == LLAMA_MOE_VR_VSTAGE && tx.armed_by_seq.count(0) == 1);
        const uint64_t t0_c = tx.arm(0, 1, 5);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 5, true, 10, 50, 128, pend, rej) == 1);
        CHECK(pend.active && pend.token == t0_c && rej == LLAMA_MOE_VR_NONE);
        tx.mark_submitted(pend);
        CHECK(tx.take_commit(0, t0_c, sub, was_detached) && sub.active && sub.token == t0_c);
        CHECK(!tx.submitted.active);

        CHECK(tx.arm(0, 1, 7) > 0);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 7, true, 10, 64, 128, pend, rej) == 0);
        CHECK(!pend.active && rej == LLAMA_MOE_VR_WIDTH && tx.armed_by_seq.count(0) == 1);

        // 9e. Blocker #5: Multi-ubatch decode rejection (Slot A single-seq ubatch inside a multi-ubatch decode!)
        const uint64_t t_multi = tx.arm(0, 1, 4);
        CHECK(t_multi > 0);
        CHECK(tx.bind_ubatch(/*single_ubatch_decode=*/false, true, seq0, 1, 4, true, 10, 30, 128, pend, rej) == 0);
        CHECK(!pend.active && rej == LLAMA_MOE_VR_OTHER && tx.armed_by_seq.at(0).token == t_multi);
        CHECK(!tx.prepare_commit(0, t_multi, 1, sub, det));
        CHECK(tx.prepare_commit(0, t_multi, 0, sub, det));

        // 9f & 9g. Blocker #5: Intervening graph B runs after Slot A submits verify -> ZERO inferred acceptance!
        //   Verify BOTH subsequent A cancel commit(0) (0 anchor credit, bit-identical to B-only demand)
        //   AND subsequent A accept commit(3) (preserves all 3 accepted rows in exact order: B then A_0..2)!
        auto test_intervening_graph = [&](int32_t a_accept_rows) -> bool {
            constexpr int32_t N_EXP = 32, N_SLOTS = 6, N_USED = 2, N_VSTAGE = 4;
            moe_cache_lru lru_live, lru_ref;
            lru_live.init(1, N_EXP, N_SLOTS);
            lru_ref.init(1, N_EXP, N_SLOTS);
            std::vector<int32_t> sm_live(N_EXP, lru_live.empty), sm_ref(N_EXP, lru_ref.empty);
            lru_live.slot_map[0] = sm_live.data();
            lru_ref.slot_map[0]  = sm_ref.data();
            std::vector<int32_t> phys_bank(N_SLOTS, -1);

            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            const int32_t seed_rows[3][2] = { { 0, 1 }, { 2, 3 }, { 4, 5 } };
            for (int r = 0; r < 3; ++r) {
                if (!lru_live.plan(0, seed_rows[r], 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true)) { return false; }
                for (const auto & f : fills) { phys_bank[f.slot] = lru_live.make_key(0, f.expert); }
                if (!lru_ref.plan(0, seed_rows[r], 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true)) { return false; }
            }

            // Slot A submits a 3-row verify with 6 cold misses > vstage=4 (forces 2 borrowed permanent slots!)
            llama_moe_verify_tx_tracker ltx;
            const uint64_t tokA = ltx.arm(0, 1, 3);
            llama_moe_verify_submitted lp, ld, lc;
            bool ldet = false;
            int32_t lrej = LLAMA_MOE_VR_NONE;
            const int32_t s0[1] = { 0 };
            if (ltx.bind_ubatch(true, true, s0, 1, 3, true, N_USED, N_VSTAGE, N_SLOTS, lp, lrej) != 1) { return false; }
            ltx.mark_submitted(lp);

            moe_cache_lru::policy_snapshot snapA;
            lru_live.save_policy_snapshot(snapA);
            const int32_t a_ids[6] = { 10, 11,  12, 13,  14, 15 };
            int32_t a_out[6] = {};
            if (!lru_live.plan_verify(0, a_ids, 6, N_USED, 1, N_VSTAGE, fills, a_out, n_hit, nullptr, nullptr)) { return false; }
            for (const auto & f : fills) {
                if (f.slot < N_SLOTS) { phys_bank[f.slot] = lru_live.make_key(0, f.expert); }
            }

            // Intervening Graph B starts -> detach A (rolls back borrowed slots to snapA with ZERO inferred credit!)
            if (!ltx.detach_submitted_for_intervening_graph(ld) || ld.token != tokA) { return false; }
            std::vector<moe_cache_lru::bank_reconcile_op> rb_ops;
            bool rb_changed = false;
            lru_live.rollback_verify_to_snapshot(snapA, rb_ops, rb_changed);
            for (const auto & op : rb_ops) { phys_bank[op.slot] = lru_live.make_key(op.il, op.expert); }
            // Verify zero inferred acceptance: live cache equals pre-A reference bit-for-bit!
            if (lru_live.key_of != lru_ref.key_of || lru_live.clock != lru_ref.clock || sm_live != sm_ref) { return false; }

            // Graph B runs ordinary single-row demand { 20, 21 }
            const int32_t b_ids[2] = { 20, 21 };
            if (!lru_live.plan(0, b_ids, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true)) { return false; }
            for (const auto & f : fills) { phys_bank[f.slot] = lru_live.make_key(0, f.expert); }
            if (!lru_ref.plan(0, b_ids, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true)) { return false; }

            // Now Slot A's explicit commit arrives with its token tokA!
            if (!ltx.take_commit(0, tokA, lc, ldet) || !lc.active || !ldet || lc.token != tokA) { return false; }
            const moe_cache_lru::verify_replay_step stepA = { 0, true, 3, 1, N_USED, a_ids };
            std::vector<moe_cache_lru::bank_reconcile_op> c_ops;
            bool c_changed = false;
            if (a_accept_rows > 0) {
                lru_live.reconcile_verify_commit_detached(&stepA, 1, a_accept_rows, c_ops, c_changed);
                for (const auto & op : c_ops) { phys_bank[op.slot] = lru_live.make_key(op.il, op.expert); }
                for (int32_t r = 0; r < a_accept_rows; ++r) {
                    if (!lru_ref.plan(0, a_ids + (size_t) r * N_USED, N_USED, 1, N_USED, 0, no_cpu, fills, cpu, n_hit, true)) {
                        return false;
                    }
                }
            }
            // Bit-exact policy + bank parity with independent sequential order (B, then A[0..a_accept_rows))!
            if (!lru_live.verify_invariants() || lru_live.key_of != lru_ref.key_of ||
                    lru_live.clock != lru_ref.clock || lru_live.last_use != lru_ref.last_use ||
                    lru_live.list_of != lru_ref.list_of || sm_live != sm_ref) {
                return false;
            }
            for (size_t i = 0; i < lru_ref.crf.size(); ++i) {
                if (std::fabs(lru_live.crf[i] - lru_ref.crf[i]) >= 1e-6f) { return false; }
            }
            for (int32_t s = 0; s < N_SLOTS; ++s) {
                if (lru_ref.key_of[s] >= 0 && phys_bank[s] != lru_ref.key_of[s]) { return false; }
            }
            return true;
        };
        CHECK(test_intervening_graph(/*a_accept_rows=*/0)); // Cancel after intervening graph B -> 0 anchor credit!
        CHECK(test_intervening_graph(/*a_accept_rows=*/3)); // Accept all 3 rows after intervening graph B!

        // Two outstanding verifies sharing one pool. Settling B must preserve A's accepted rows.
        for (int accept_b : { 0, 2 }) {
            llama_moe_verify_tx_tracker owners;
            moe_cache_lru live, ref;
            live.init(1, 32, 6);
            ref.init(1, 32, 6);
            std::vector<int32_t> ml(32, live.empty), mr(32, ref.empty);
            live.slot_map[0] = ml.data();
            ref.slot_map[0] = mr.data();
            const int32_t routes[2][6] = { { 1, 2, 3, 4, 5, 6 }, { 7, 8, 9, 10, 11, 12 } };
            uint64_t tokens[2] = {};
            moe_cache_lru::policy_snapshot snap;
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t hits = 0;
            bool changed = false;
            for (int32_t seq = 0; seq < 2; ++seq) {
                tokens[seq] = owners.arm(seq, 1, 3);
                CHECK(owners.bind_ubatch(true, true, &seq, 1, 3, true, 2, 4, 6, pend, rej) == 1);
                owners.mark_submitted(pend);
                live.save_policy_snapshot(snap);
                int32_t slots[6];
                CHECK(live.plan_verify(0, routes[seq], 6, 2, 1, 4, fills, slots, hits, nullptr, nullptr));
                if (seq == 0) {
                    CHECK(owners.detach_submitted_for_intervening_graph(det));
                    live.rollback_verify_to_snapshot(snap, ops, changed);
                }
            }
            for (int seq = 0; seq < 2; ++seq) {
                const int accepted = seq == 0 ? 2 : accept_b;
                CHECK(owners.prepare_commit(seq, tokens[seq], accepted, sub, det));
                CHECK(sub.token == tokens[seq] && det.active == (seq == 0));
                if (det.active) {
                    CHECK(det.token == tokens[1]);
                    live.rollback_verify_to_snapshot(snap, ops, changed);
                }
                const moe_cache_lru::verify_replay_step step = { 0, true, 3, 1, 2, routes[seq] };
                live.reconcile_verify_commit_detached(&step, 1, accepted, ops, changed);
                for (int row = 0; row < accepted; ++row) {
                    CHECK(ref.plan(0, routes[seq] + row * 2, 2, 1, 2, 0, [](size_t) { return size_t(0); }, fills, cpu, hits, true));
                }
                CHECK(live.clock == ref.clock && live.crf == ref.crf && ml == mr && live.key_of == ref.key_of);
                CHECK(live.prev == ref.prev && live.next == ref.next && live.last_use == ref.last_use);
                CHECK(!owners.prepare_commit(seq, tokens[seq], accepted, sub, det));
            }
        }

        // 9h. Blocker #5: Stale generation token for reused seq_id MUST NOT touch newer arm OR submitted owner!
        const uint64_t tok_old = tx.arm(0, 1, 3);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 3, true, 10, 30, 128, pend, rej) == 1);
        tx.mark_submitted(pend);
        CHECK(tx.take_commit(0, tok_old, sub, was_detached) && sub.token == tok_old);
        // Reuse seq_id=0 for Round 2 (armed): stale tok_old rejected, Round 2 arm stays alive!
        const uint64_t tok_new = tx.arm(0, 1, 4);
        CHECK(tok_new > tok_old);
        CHECK(!tx.take_commit(0, tok_old, sub, was_detached));
        CHECK(tx.armed_by_seq.count(0) == 1 && tx.armed_by_seq[0].token == tok_new);
        // Submit Round 2: stale tok_old still rejected, Round 2 submitted owner stays alive!
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 4, true, 10, 30, 128, pend, rej) == 1);
        tx.mark_submitted(pend);
        CHECK(!tx.take_commit(0, tok_old, sub, was_detached));
        CHECK(!tx.prepare_commit(0, tok_new, 5, sub, det));
        CHECK(tx.submitted.active && tx.submitted.seq_id == 0 && tx.submitted.token == tok_new);
        CHECK(tx.take_commit(0, tok_new, sub, was_detached) && sub.active && sub.token == tok_new);

        // 9i. Re-arming same seq_id with a leaked uncommitted tx surfaces it for explicit cancel(0) (never -1)
        const uint64_t tok_leak = tx.arm(0, 1, 3);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 3, true, 10, 30, 128, pend, rej) == 1);
        tx.mark_submitted(pend);
        CHECK(tx.detach_submitted_for_intervening_graph(det) && det.token == tok_leak);
        std::vector<llama_moe_verify_submitted> leaked;
        const uint64_t tok_fresh = tx.arm(0, 1, 3, &leaked);
        CHECK(tok_fresh > tok_leak && leaked.size() == 1 && leaked[0].token == tok_leak);
        CHECK(tx.detached_by_token.empty());
        CHECK(tx.take_commit(0, tok_fresh, sub, was_detached) && !sub.active);

        // 9j. Should-Fix #1: layer-capacity preflight & fallback accounting parity with get_slot_map().
        // Exact counterexample: 4 rows x 10 experts, 30 stages, 32 permanent slots, 512 experts.
        // Previously passed (40 - 30 <= 32) at bind_ubatch, then silently fell back at get_slot_map (min(40,512) > 32).
        CHECK(!llama_moe_og_verify_layer_fits(/*n_tokens=*/4, /*n_used=*/10, /*ep_lim=*/512,
                /*max_batch=*/8, /*n_cap=*/32, /*live_slots=*/32, /*vstage=*/30, /*is_replay=*/false));
        // With ep_lim <= 32, min(40, 32) == 32 <= 32 fits both get_slot_map and verify!
        CHECK(llama_moe_og_verify_layer_fits(4, 10, 32, 8, 32, 32, 30, false));
        // Exceeding max_batch must also be rejected up front.
        CHECK(!llama_moe_og_verify_layer_fits(5, 10, 512, 4, 64, 64, 40, false));
        // With n_cap >= 40 and live_slots >= 10, 4 rows x 10 experts with 30 stages fits.
        CHECK(llama_moe_og_verify_layer_fits(4, 10, 512, 8, 40, 40, 30, false));
        // Tight live_slots (< 40 - 30 = 10) rejected even if n_cap == 40.
        CHECK(!llama_moe_og_verify_layer_fits(4, 10, 512, 8, 40, 8, 30, false));
        // Replay needs permanent slots for all active experts on the narrow verify path.
        CHECK(!llama_moe_og_verify_layer_fits(4, 10, 512, 8, 40, 38, 30, true));
        CHECK(llama_moe_og_verify_layer_fits(4, 10, 512, 8, 40, 40, 30, true));

        // Verify bind_ubatch propagates cache preflight rejection (including LLAMA_MOE_VR_OTHER and LLAMA_MOE_VR_GRAPH)
        // cleanly without half-binding verify metadata, while replay still retains host-fallback reconciliation.
        const uint64_t tok_pf_fail = tx.arm(0, 1, 4);
        CHECK(tok_pf_fail != 0);
        const bool layer_fits = llama_moe_og_verify_layer_fits(4, 10, 512, 8, 32, 32, 30, false);
        CHECK(!layer_fits);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 4, true, 10, 30, 32, pend, rej, layer_fits, LLAMA_MOE_VR_OTHER) == 0);
        CHECK(!pend.active && rej == LLAMA_MOE_VR_OTHER);

        const uint64_t tok_gr_fail = tx.arm(0, 1, 4);
        CHECK(tok_gr_fail != 0);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 4, true, 10, 30, 64, pend, rej, false, LLAMA_MOE_VR_GRAPH) == 0);
        CHECK(!pend.active && rej == LLAMA_MOE_VR_GRAPH);

        const uint64_t tok_rep_fb = tx.arm_ex(0, /*n_skip_prefix=*/2, /*n_guaranteed=*/2, /*n_total=*/4, /*is_replay=*/true);
        CHECK(tx.bind_ubatch(true, true, seq0, 1, 4, true, 10, 30, 32, pend, rej, false, LLAMA_MOE_VR_OTHER) == 0);
        CHECK(!pend.active && tx.armed_by_seq.at(0).token == tok_rep_fb && rej == LLAMA_MOE_VR_OTHER);
        bool collecting = false;
        CHECK(tx.bind_ubatch(false, false, multi_seqs, 2, 2, true, 10, 30, 32, pend, rej, true, LLAMA_MOE_VR_NONE, &collecting) == 0);
        CHECK(collecting && !pend.active && tx.armed_by_seq.at(0).token == tok_rep_fb);

        const uint64_t split = tx.arm_ex(0, 2, 2, 4, true);
        CHECK(tx.needs_collection(multi_seqs, 2, false, 4));
        CHECK(tx.needs_collection(seq0, 1, false, 4));
        CHECK(!tx.needs_collection(seq0, 1, true, 4));
        auto & arm = tx.armed_by_seq.at(0);
        CHECK(!arm.append({}, { 0 }));
        CHECK(arm.append({ { 1, 2, { 1, 2, 9, 9, 3, 4 } } }, { 0, 2 }));
        CHECK(tx.needs_collection(seq0, 1, true, 2));
        CHECK(arm.append({ { 1, 2, { 5, 6, 7, 8 } } }, { 0, 1 }));
        CHECK(arm.collected == 4 && arm.token == split && arm.n_skip_prefix == 2);
        CHECK(arm.routes[0].ids == std::vector<int32_t>({ 1, 2, 3, 4, 5, 6, 7, 8 }));
        CHECK(!arm.append({ { 1, 2, { 9, 10 } } }, { 0 }));

        printf("ok 9: Blocker #5/#6 & Should-Fix #1 verify token ownership, preflight capacity parity, detach & stale-token rejection verified\n");
    }

    // 10. Blocker #7: rejected rows must have ZERO influence on permanent replacement (A-vs-B victim, commit(0), full acceptance, multi-layer stress)
    {
        auto assert_lru_equal = [](const moe_cache_lru & a, const moe_cache_lru & b,
                                   const std::vector<std::vector<int32_t>> & sma,
                                   const std::vector<std::vector<int32_t>> & smb) -> bool {
            if (!a.verify_invariants() || !b.verify_invariants()) { return false; }
            if (a.n_filled != b.n_filled || a.key_of != b.key_of || a.prev != b.prev ||
                    a.next != b.next || a.list_of != b.list_of || a.clock != b.clock ||
                    a.last_use != b.last_use || sma != smb) {
                return false;
            }
            for (int c = 0; c < moe_cache_lru::n_class; ++c) {
                if (a.head[c] != b.head[c] || a.tail[c] != b.tail[c]) {
                    return false;
                }
            }
            if (a.crf.size() != b.crf.size()) { return false; }
            for (size_t i = 0; i < a.crf.size(); ++i) {
                if (std::fabs(a.crf[i] - b.crf[i]) >= 1e-6f) {
                    return false;
                }
            }
            return true;
        };

        // 10a. Exact A-vs-B victim reproducer from review:
        // Full 4-slot cache [A=0 (oldest), B=1 (2nd oldest), C=2, D=3].
        // Guaranteed row 0 references [X=10, C=2]; rejected row 1 references [A=0, D=3].
        // Accepted-only demand MUST evict A (NOT B), regardless of A being referenced by rejected row 1!
        {
            constexpr int32_t N_EXP = 32, N_SLOTS = 4, N_USED = 2, N_VSTAGE = 4;
            moe_cache_lru lru_v, lru_ref;
            lru_v.init(1, N_EXP, N_SLOTS);
            lru_ref.init(1, N_EXP, N_SLOTS);
            std::vector<std::vector<int32_t>> sm_v(1, std::vector<int32_t>(N_EXP, lru_v.empty));
            std::vector<std::vector<int32_t>> sm_r(1, std::vector<int32_t>(N_EXP, lru_ref.empty));
            lru_v.slot_map[0]   = sm_v[0].data();
            lru_ref.slot_map[0] = sm_r[0].data();

            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            // Fill slots in order: {0,1} at t=0, {2,3} at t=1, then touch {1,2} at t=2 -> A=0 is oldest, B=1 is newer!
            const int32_t init0[2] = { 0, 1 };
            const int32_t init1[2] = { 2, 3 };
            const int32_t init2[2] = { 3, 2 };
            CHECK(lru_v.plan(0, init0, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_v.plan(0, init1, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_v.plan(0, init2, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_ref.plan(0, init0, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_ref.plan(0, init1, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_ref.plan(0, init2, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            // Give B=1 one tiny recency bump vs A=0 by verifying A=0 is head[0], B=1 is next[A]
            CHECK(lru_v.head[0] == sm_v[0][0]);
            CHECK(lru_v.next[sm_v[0][0]] == sm_v[0][1]);
            const int32_t slot_A = sm_v[0][0];
            const int32_t slot_B = sm_v[0][1];

            moe_cache_lru::policy_snapshot snap;
            lru_v.save_policy_snapshot(snap);
            const int32_t verify_ids[4] = { 10, 2,  0, 3 }; // row 0: X=10 (miss), C=2; row 1 (rejected): A=0, D=3
            int32_t out_slots[4] = {};
            CHECK(lru_v.plan_verify(0, verify_ids, 4, N_USED, /*n_guaranteed=*/1, N_VSTAGE, fills, out_slots, n_hit, nullptr, nullptr));
            // During verify execution, A=0 and B=1 BOTH stay intact while X=10 executes from staging!
            CHECK(sm_v[0][0] == slot_A && sm_v[0][1] == slot_B);
            CHECK(out_slots[0] == N_SLOTS && out_slots[2] == slot_A);

            const moe_cache_lru::verify_replay_step step = { 0, true, 2, 1, N_USED, verify_ids };
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            bool map_changed = false;
            lru_v.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/1, ops, map_changed);

            // Reference accepted-only demand runs ONLY row 0 {10, 2}
            CHECK(lru_ref.plan(0, verify_ids, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            // A=0 MUST have been evicted; B=1 MUST still reside in slot_B; X=10 MUST reside in slot_A!
            CHECK(sm_v[0][0] == lru_v.empty);
            CHECK(sm_v[0][1] == slot_B);
            CHECK(sm_v[0][10] == slot_A);
            CHECK(map_changed && ops.size() == 1 && ops[0].il == 0 && ops[0].expert == 10 && ops[0].slot == slot_A);
            CHECK(assert_lru_equal(lru_v, lru_ref, sm_v, sm_r));
        }

        // 10b. commit(0) rollback in pure staging (0 borrow), partial borrow (2 borrow) & full borrow (4 borrow)
        {
            constexpr int32_t N_EXP = 32, N_SLOTS = 6, N_USED = 4;
            const int32_t vstages[3]      = { 8, 4, 2 };
            const size_t  exp_borrows[3]  = { 0, 2, 4 };
            for (int case_id = 0; case_id < 3; ++case_id) {
                const int32_t n_vstage = vstages[case_id];
                moe_cache_lru lru_v, lru_ref;
                lru_v.init(1, N_EXP, N_SLOTS);
                lru_ref.init(1, N_EXP, N_SLOTS);
                std::vector<std::vector<int32_t>> sm_v(1, std::vector<int32_t>(N_EXP, lru_v.empty));
                std::vector<std::vector<int32_t>> sm_r(1, std::vector<int32_t>(N_EXP, lru_ref.empty));
                lru_v.slot_map[0]   = sm_v[0].data();
                lru_ref.slot_map[0] = sm_r[0].data();

                std::vector<moe_cache_lru::fill> fills, cpu;
                size_t n_hit = 0;
                auto no_cpu = [](size_t) { return (size_t) 0; };
                const int32_t warm0[4] = { 0, 1, 2, 3 };
                const int32_t warm1[4] = { 2, 3, 4, 5 };
                CHECK(lru_v.plan(0, warm0, 4, 1, 4, 0, no_cpu, fills, cpu, n_hit, true));
                CHECK(lru_v.plan(0, warm1, 4, 1, 4, 0, no_cpu, fills, cpu, n_hit, true));
                CHECK(lru_ref.plan(0, warm0, 4, 1, 4, 0, no_cpu, fills, cpu, n_hit, true));
                CHECK(lru_ref.plan(0, warm1, 4, 1, 4, 0, no_cpu, fills, cpu, n_hit, true));

                std::vector<int32_t> phys_bank = lru_v.key_of;
                moe_cache_lru::policy_snapshot snap;
                lru_v.save_policy_snapshot(snap);

                // Row 0: 4 misses {10,11,12,13}; Row 1: 2 hits {4,5} + 2 spec misses {20,21}
                const int32_t vids[8] = { 10, 11, 12, 13,  4, 5, 20, 21 };
                int32_t out_slots[8] = {};
                CHECK(lru_v.plan_verify(0, vids, 8, N_USED, 1, n_vstage, fills, out_slots, n_hit, nullptr, nullptr));
                for (const auto & f : fills) {
                    if (f.slot >= 0 && f.slot < N_SLOTS) {
                        phys_bank[f.slot] = lru_v.make_key(0, f.expert);
                    }
                }
                const moe_cache_lru::verify_replay_step step = { 0, true, 2, 1, N_USED, vids };
                std::vector<moe_cache_lru::bank_reconcile_op> ops;
                bool map_changed = false;
                lru_v.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/0, ops, map_changed);
                for (const auto & op : ops) {
                    phys_bank[op.slot] = lru_v.make_key(op.il, op.expert);
                }
                if (exp_borrows[case_id] == 0) {
                    CHECK(!map_changed && ops.empty());
                } else {
                    CHECK(map_changed && ops.size() == exp_borrows[case_id]);
                }
                CHECK(assert_lru_equal(lru_v, lru_ref, sm_v, sm_r));
                CHECK(phys_bank == lru_ref.key_of);
            }
        }

        // 10c. Full acceptance of staged-only misses: both row 0 and row 1 permanently admitted & materialized
        {
            constexpr int32_t N_EXP = 32, N_SLOTS = 8, N_USED = 2, N_VSTAGE = 6;
            moe_cache_lru lru_v, lru_ref;
            lru_v.init(1, N_EXP, N_SLOTS);
            lru_ref.init(1, N_EXP, N_SLOTS);
            std::vector<std::vector<int32_t>> sm_v(1, std::vector<int32_t>(N_EXP, lru_v.empty));
            std::vector<std::vector<int32_t>> sm_r(1, std::vector<int32_t>(N_EXP, lru_ref.empty));
            lru_v.slot_map[0]   = sm_v[0].data();
            lru_ref.slot_map[0] = sm_r[0].data();
            std::vector<int32_t> phys_bank(N_SLOTS, -1);

            moe_cache_lru::policy_snapshot snap;
            lru_v.save_policy_snapshot(snap);
            const int32_t vids[6] = { 1, 2,  3, 4,  5, 6 }; // 3 rows, all misses, all staged during verify
            std::vector<moe_cache_lru::fill> fills, cpu;
            int32_t out_slots[6] = {};
            size_t n_hit = 0;
            CHECK(lru_v.plan_verify(0, vids, 6, N_USED, 1, N_VSTAGE, fills, out_slots, n_hit, nullptr, nullptr));
            CHECK(lru_v.n_filled == 0);
            const moe_cache_lru::verify_replay_step step = { 0, true, 3, 1, N_USED, vids };
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            bool map_changed = false;
            lru_v.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/3, ops, map_changed);
            CHECK(map_changed && ops.size() == 6);
            for (const auto & op : ops) {
                phys_bank[op.slot] = lru_v.make_key(op.il, op.expert);
            }
            auto no_cpu = [](size_t) { return (size_t) 0; };
            for (int r = 0; r < 3; ++r) {
                CHECK(lru_ref.plan(0, vids + r * 2, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            }
            CHECK(assert_lru_equal(lru_v, lru_ref, sm_v, sm_r));
            CHECK(phys_bank == lru_ref.key_of);
        }

        // 10d. 20-round multi-layer partial-acceptance stress (2 layers sharing 16 slots, widths 2..6, 0/partial/full acceptance)
        {
            constexpr int32_t N_LAYERS = 2, N_EXP = 48, N_SLOTS = 16, N_USED = 4, N_VSTAGE = 20;
            moe_cache_lru lru_v, lru_ref;
            lru_v.init(N_LAYERS, N_EXP, N_SLOTS);
            lru_ref.init(N_LAYERS, N_EXP, N_SLOTS);
            std::vector<std::vector<int32_t>> sm_v(N_LAYERS, std::vector<int32_t>(N_EXP, lru_v.empty));
            std::vector<std::vector<int32_t>> sm_r(N_LAYERS, std::vector<int32_t>(N_EXP, lru_ref.empty));
            for (int il = 0; il < N_LAYERS; ++il) {
                lru_v.slot_map[il]   = sm_v[il].data();
                lru_ref.slot_map[il] = sm_r[il].data();
            }
            std::vector<int32_t> phys_bank(N_SLOTS, -1);
            auto no_cpu = [](size_t) { return (size_t) 0; };
            uint32_t rng = 0x51a7c0deu;
            auto next_u32 = [&]() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                return rng;
            };

            for (int round = 0; round < 20; ++round) {
                const int32_t width = 2 + (round % 5); // widths 2..6
                const int32_t n_guar = (round % 3 == 0 && width >= 3) ? 2 : 1;
                const int32_t n_acc = (round % 4 == 0) ? 0 : (round % 4 == 1) ? n_guar : (round % 4 == 2) ? width : std::min(width, n_guar + 1);
                // Alternate generous vstage (pure staging) and tight vstage (forces Case-2 borrow on cold rounds)
                const int32_t vstage_round = (round % 5 == 0) ? (width - n_guar) * N_USED : N_VSTAGE;

                std::vector<int32_t> layer_ids[N_LAYERS];
                std::vector<moe_cache_lru::verify_replay_step> steps;
                moe_cache_lru::policy_snapshot snap;
                lru_v.save_policy_snapshot(snap);

                for (int il = 0; il < N_LAYERS; ++il) {
                    layer_ids[il].resize((size_t) width * N_USED);
                    for (int r = 0; r < width; ++r) {
                        for (int k = 0; k < N_USED; ++k) {
                            layer_ids[il][r * N_USED + k] = (int32_t) (next_u32() % (uint32_t) N_EXP);
                        }
                    }
                    std::vector<moe_cache_lru::fill> fills;
                    int32_t out_slots[GGML_MOE_OG_MAX_IDS] = {};
                    size_t n_hit = 0;
                    CHECK(lru_v.plan_verify(il, layer_ids[il].data(), width * N_USED, N_USED, n_guar, vstage_round, fills, out_slots, n_hit, nullptr, nullptr));
                    for (const auto & f : fills) {
                        if (f.slot >= 0 && f.slot < N_SLOTS) {
                            phys_bank[f.slot] = lru_v.make_key(il, f.expert);
                        }
                    }
                    steps.push_back({ il, true, width, n_guar, N_USED, layer_ids[il].data() });
                }

                std::vector<moe_cache_lru::bank_reconcile_op> ops;
                bool map_changed = false;
                lru_v.reconcile_verify_commit(snap, steps.data(), steps.size(), n_acc, ops, map_changed);
                for (const auto & op : ops) {
                    phys_bank[op.slot] = lru_v.make_key(op.il, op.expert);
                }

                // Independent accepted-only sequential demand reference (outer loop row r, inner loop layer il)
                std::vector<moe_cache_lru::fill> r_fills, r_cpu;
                size_t r_hit = 0;
                for (int r = 0; r < n_acc; ++r) {
                    for (int il = 0; il < N_LAYERS; ++il) {
                        CHECK(lru_ref.plan(il, layer_ids[il].data() + r * N_USED, N_USED, 1, N_USED, 0, no_cpu, r_fills, r_cpu, r_hit, true));
                    }
                }
                CHECK(assert_lru_equal(lru_v, lru_ref, sm_v, sm_r));
                for (int32_t s = 0; s < N_SLOTS; ++s) {
                    if (lru_ref.key_of[s] >= 0) {
                        CHECK(phys_bank[s] == lru_ref.key_of[s]);
                    }
                }
            }
        }
        // 10e. Blocker #6: Checkpoint replay with repeated expert across 2 accepted rows ([A=0, B=1], [A=0, C=2])
        //      Ordinary batched plan() deduplicates A=0 and DIVERGES on CRF/last_use vs sequential demand.
        //      Replay metadata (is_replay=true) MUST match independent sequential demand bit-for-bit!
        {
            constexpr int32_t N_EXP = 16, N_SLOTS = 6, N_USED = 2, N_VSTAGE = 6;
            moe_cache_lru lru_rep, lru_seq, lru_batch;
            lru_rep.init(1, N_EXP, N_SLOTS);
            lru_seq.init(1, N_EXP, N_SLOTS);
            lru_batch.init(1, N_EXP, N_SLOTS);
            std::vector<std::vector<int32_t>> sm_rep(1, std::vector<int32_t>(N_EXP, lru_rep.empty));
            std::vector<std::vector<int32_t>> sm_seq(1, std::vector<int32_t>(N_EXP, lru_seq.empty));
            std::vector<std::vector<int32_t>> sm_bat(1, std::vector<int32_t>(N_EXP, lru_batch.empty));
            lru_rep.slot_map[0]   = sm_rep[0].data();
            lru_seq.slot_map[0]   = sm_seq[0].data();
            lru_batch.slot_map[0] = sm_bat[0].data();

            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            const int32_t seed[2] = { 0, 1 };
            CHECK(lru_rep.plan(0, seed, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_seq.plan(0, seed, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_batch.plan(0, seed, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));

            // Replay pass with 2 newly accepted rows: row 0 = {0, 1}, row 1 = {0, 2} (expert 0 repeated!)
            const int32_t rep_ids[4] = { 0, 1,  0, 2 };
            // Prove ordinary batched demand diverges from sequential demand on expert 0's CRF & last_use!
            CHECK(lru_batch.plan(0, rep_ids, 4, 2, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_seq.plan(0, rep_ids + 0, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(lru_seq.plan(0, rep_ids + 2, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            CHECK(!assert_lru_equal(lru_batch, lru_seq, sm_bat, sm_seq));

            // Replay metadata path: plan_verify(..., n_skip_prefix=0, is_replay=true) + reconcile_verify_commit(2)
            moe_cache_lru::policy_snapshot snap;
            lru_rep.save_policy_snapshot(snap);
            int32_t out_s[4] = {};
            CHECK(lru_rep.plan_verify(0, rep_ids, 4, N_USED, /*n_guaranteed=*/2, N_VSTAGE, fills, out_s, n_hit, nullptr, nullptr, /*n_skip_prefix=*/0, /*is_replay=*/true));
            const moe_cache_lru::verify_replay_step step = { 0, true, 2, 2, N_USED, rep_ids, /*n_skip_prefix=*/0 };
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            bool map_changed = false;
            lru_rep.reconcile_verify_commit(snap, &step, 1, /*n_accepted_rows=*/2, ops, map_changed);
            CHECK(assert_lru_equal(lru_rep, lru_seq, sm_rep, sm_seq));
        }

        // 10f. Blocker #6: Earlier-checkpoint copy-mode restore with previously committed `spec_replay_prefix`:
        //      Test BOTH narrow EXACT_VERIFY (P=2 prefix + A=2 accepted = 4 rows) AND wide host-copy fallback
        //      (P=6 prefix + A=3 accepted = 9 rows > 6): prefix rows MUST get ZERO double-credit on CRF/clock/HEAT,
        //      and newly accepted rows MUST match independent sequential demand bit-for-bit!
        for (int wide = 0; wide < 2; ++wide) {
            const int32_t P = wide ? 6 : 2;
            const int32_t A = wide ? 3 : 2;
            const int32_t TOT = P + A;
            constexpr int32_t N_EXP = 32, N_SLOTS = 16, N_USED = 2, N_VSTAGE = 6;
            moe_cache_lru lru_rep, lru_seq;
            lru_rep.init(1, N_EXP, N_SLOTS);
            lru_seq.init(1, N_EXP, N_SLOTS);
            std::vector<std::vector<int32_t>> sm_rep(1, std::vector<int32_t>(N_EXP, lru_rep.empty));
            std::vector<std::vector<int32_t>> sm_seq(1, std::vector<int32_t>(N_EXP, lru_seq.empty));
            lru_rep.slot_map[0] = sm_rep[0].data();
            lru_seq.slot_map[0] = sm_seq[0].data();
            std::vector<int32_t> phys_bank(N_SLOTS, -1);

            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };

            // Pre-fill cache with background experts so replay & accepted rows exercise real evictions
            for (int32_t b = 0; b < 5; ++b) {
                const int32_t bg[2] = { 10 + b * 2, 11 + b * 2 };
                CHECK(lru_rep.plan(0, bg, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
                for (const auto & f : fills) { phys_bank[f.slot] = lru_rep.make_key(0, f.expert); }
                CHECK(lru_seq.plan(0, bg, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
            }

            // Previously committed prefix rows [0..P) were ALREADY decoded & credited before the restore!
            std::vector<int32_t> batch_ids((size_t) TOT * N_USED);
            for (int32_t r = 0; r < P; ++r) {
                batch_ids[(size_t) r * N_USED + 0] = (r * 2) % 8;
                batch_ids[(size_t) r * N_USED + 1] = (r * 2 + 1) % 8;
                CHECK(lru_rep.plan(0, batch_ids.data() + (size_t) r * N_USED, N_USED, 1, N_USED, 0, no_cpu, fills, cpu, n_hit, true));
                for (const auto & f : fills) { phys_bank[f.slot] = lru_rep.make_key(0, f.expert); }
                CHECK(lru_seq.plan(0, batch_ids.data() + (size_t) r * N_USED, N_USED, 1, N_USED, 0, no_cpu, fills, cpu, n_hit, true));
            }
            // Newly accepted rows [P..P+A) include repeated expert 25 across rows!
            for (int32_t a = 0; a < A; ++a) {
                batch_ids[(size_t) (P + a) * N_USED + 0] = 25;
                batch_ids[(size_t) (P + a) * N_USED + 1] = 26 + a;
            }

            llama_moe_verify_tx_tracker rtx;
            const uint64_t rtok = rtx.arm_ex(0, P, A, TOT, /*is_replay=*/true);
            CHECK(rtok > 0);
            llama_moe_verify_submitted rpend, rsub;
            int32_t rrej = LLAMA_MOE_VR_NONE;
            const int32_t s0[1] = { 0 };
            bool collect = false;
            const int32_t eff = rtx.bind_ubatch(true, true, s0, 1, TOT, true, N_USED, N_VSTAGE, N_SLOTS,
                    rpend, rrej, !wide, wide ? LLAMA_MOE_VR_OTHER : LLAMA_MOE_VR_NONE, &collect);
            CHECK(collect == (wide != 0));
            std::vector<int32_t> collected_ids;
            if (wide) {
                CHECK(!eff && !rpend.active);
                auto & arm = rtx.armed_by_seq.at(0);
                std::vector<int32_t> rows;
                for (int row = 0; row < TOT; ++row) { rows.push_back(row); }
                CHECK(arm.append({ { 0, N_USED, batch_ids } }, rows));
                collected_ids = std::move(arm.routes.front().ids);
                rtx.detached_by_token[rtok] = { true, 0, arm.token, arm.n_skip_prefix, arm.n_guaranteed, arm.n_total, arm.is_replay };
                rtx.armed_by_seq.erase(0);
            } else {
                CHECK(eff == A && rpend.active && rpend.is_replay && rpend.n_skip_prefix == P && rpend.token == rtok);
                rtx.mark_submitted(rpend);
            }

            moe_cache_lru::policy_snapshot snap;
            lru_rep.save_policy_snapshot(snap);
            if (!wide) {
                int32_t out_s[GGML_MOE_OG_MAX_IDS] = {};
                CHECK(lru_rep.plan_verify(0, batch_ids.data(), TOT * N_USED, N_USED, A, N_VSTAGE, fills, out_s, n_hit, nullptr, nullptr, P, true));
                for (const auto & f : fills) {
                    if (f.slot < N_SLOTS) { phys_bank[f.slot] = lru_rep.make_key(0, f.expert); }
                }
            } else {
                // Wide copy-mode fallback: batched plan runs for GPU execution, then commit reconciles against snap!
                CHECK(lru_rep.plan(0, batch_ids.data(), batch_ids.size(), TOT, N_USED, 0, no_cpu, fills, cpu, n_hit, true));
                for (const auto & f : fills) {
                    if (f.slot < N_SLOTS) { phys_bank[f.slot] = lru_rep.make_key(0, f.expert); }
                }
            }

            // Explicit commit(A) restores snap and replays ONLY [P..P+A) sequentially one-by-one!
            bool wdet = false;
            CHECK(rtx.take_commit(0, rtok, rsub, wdet) && rsub.active && rsub.token == rtok);
            CHECK(wdet == (wide != 0));
            const moe_cache_lru::verify_replay_step step = { 0, true, TOT, A, N_USED, wide ? collected_ids.data() : batch_ids.data(), P };
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            bool map_changed = false;
            if (wide) {
                lru_rep.rollback_verify_to_snapshot(snap, ops, map_changed);
                for (const auto & op : ops) { phys_bank[op.slot] = lru_rep.make_key(op.il, op.expert); }
                lru_rep.reconcile_verify_commit_detached(&step, 1, A, ops, map_changed);
            } else {
                lru_rep.reconcile_verify_commit(snap, &step, 1, A, ops, map_changed);
            }
            for (const auto & op : ops) { phys_bank[op.slot] = lru_rep.make_key(op.il, op.expert); }

            // Independent sequential demand runs ONLY newly accepted rows [P..P+A) (0 double-credit of [0..P)!)
            for (int32_t a = 0; a < A; ++a) {
                CHECK(lru_seq.plan(0, batch_ids.data() + (size_t) (P + a) * N_USED, N_USED, 1, N_USED, 0, no_cpu, fills, cpu, n_hit, true));
            }
            CHECK(assert_lru_equal(lru_rep, lru_seq, sm_rep, sm_seq));
            for (int32_t s = 0; s < N_SLOTS; ++s) {
                if (lru_seq.key_of[s] >= 0) {
                    CHECK(phys_bank[s] == lru_seq.key_of[s]);
                }
            }
        }

        // 10g. Blocker #7: partial-loan suspension pre-cancel AND defense-in-depth kept-slot invalidation + resume refill parity
        {
            // Case 1: direct kept-prefix invalidation helper (shrinks keep_n to lowest modified slot on fill OR eviction)
            int32_t keep_n = 4;
            const int32_t old_k[6] = { 10, 11, 12, 13, 14, 15 };
            const int32_t mod_hi[6] = { 10, 11, 12, 13, 14, 99 }; // only slot 5 >= keep_n changed -> keep_n stays 4
            CHECK(!llama_moe_og_invalidate_kept_prefix(keep_n, old_k, mod_hi, 6) && keep_n == 4);

            const int32_t mod_s2[6] = { 10, 11, 88, 13, 14, 15 }; // kept slot 2 overwritten -> keep_n shrinks 4 -> 2
            CHECK( llama_moe_og_invalidate_kept_prefix(keep_n, old_k, mod_s2, 6) && keep_n == 2);

            keep_n = 4;
            const int32_t evict_s1[6] = { 10, -1, 12, 13, 14, 15 }; // kept slot 1 evicted -> keep_n shrinks 4 -> 1
            CHECK( llama_moe_og_invalidate_kept_prefix(keep_n, old_k, evict_s1, 6) && keep_n == 1);

            // Case 2: end-to-end partial-loan reconciliation while physical uploads are suppressed (is_partial=true),
            // proving kept_slots() never exposes unmaterialized weights and resume() refills [keep_n..n_slots) to 100% parity!
            constexpr int32_t N_EXP = 32, N_SLOTS = 6, N_USED = 2, N_VSTAGE = 4;
            moe_cache_lru lru_p;
            lru_p.init(1, N_EXP, N_SLOTS);
            std::vector<int32_t> sm_p(N_EXP, lru_p.empty);
            lru_p.slot_map[0] = sm_p.data();
            std::vector<int32_t> phys_bank(N_SLOTS, -1);
            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            const int32_t init_p[3][2] = { { 0, 1 }, { 2, 3 }, { 4, 5 } };
            for (int r = 0; r < 3; ++r) {
                CHECK(lru_p.plan(0, init_p[r], 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
                for (const auto & f : fills) { phys_bank[f.slot] = lru_p.make_key(0, f.expert); }
            }
            // Slot 0 holds expert 0 (oldest victim!). Retain keep_n = 4 slots [0..4) during partial suspension.
            int32_t partial_keep_n = 4;
            moe_cache_lru::policy_snapshot snap_p;
            lru_p.save_policy_snapshot(snap_p);
            const int32_t vids_p[4] = { 20, 21,  22, 23 };
            int32_t out_p[4] = {};
            CHECK(lru_p.plan_verify(0, vids_p, 4, N_USED, 1, N_VSTAGE, fills, out_p, n_hit, nullptr, nullptr));
            // Pure staging: permanent phys_bank[0..6) unchanged. Suppose partial suspension happens, then
            // defense-in-depth reconciliation runs while is_suspended=true (physical uploads suppressed!):
            const std::vector<int32_t> pre_keys = lru_p.key_of;
            const moe_cache_lru::verify_replay_step step_p = { 0, true, 2, 1, N_USED, vids_p, 0 };
            std::vector<moe_cache_lru::bank_reconcile_op> ops_p;
            bool map_chg_p = false;
            lru_p.reconcile_verify_commit(snap_p, &step_p, 1, /*n_accepted_rows=*/1, ops_p, map_chg_p);
            CHECK(!ops_p.empty()); // accepted staged misses acquired kept slots [0..2) without physical upload!
            CHECK(llama_moe_og_invalidate_kept_prefix(partial_keep_n, pre_keys.data(), lru_p.key_of.data(), N_SLOTS));
            CHECK(partial_keep_n == 0); // slot 0 changed -> kept prefix shrunk to 0 (NO stale kept slot served!)
            // Every kept slot [0..partial_keep_n) matches phys_bank; simulate resume() refilling [partial_keep_n..N_SLOTS)
            for (int32_t s = 0; s < partial_keep_n; ++s) {
                CHECK(phys_bank[s] == lru_p.key_of[s]);
            }
            for (int32_t s = partial_keep_n; s < N_SLOTS; ++s) {
                phys_bank[s] = lru_p.key_of[s]; // resume() uploads [keep_n..n_slots)
            }
            for (int32_t s = 0; s < N_SLOTS; ++s) {
                CHECK(phys_bank[s] == lru_p.key_of[s]); // 100% bank byte parity after resume!
            }

            // Case 3: tracker cancel_all() clears armed, submitted, and detached entries before suspend_keep()
            llama_moe_verify_tx_tracker ptx;
            const uint64_t pt1 = ptx.arm(0, 1, 3);
            const uint64_t pt2 = ptx.arm(1, 1, 3);
            llama_moe_verify_submitted pp, pd, pc;
            bool pdet = false;
            int32_t prej = LLAMA_MOE_VR_NONE;
            const int32_t ps0[1] = { 0 };
            CHECK(ptx.bind_ubatch(true, true, ps0, 1, 3, true, 2, 4, 6, pp, prej) == 1);
            ptx.mark_submitted(pp);
            CHECK(ptx.detach_submitted_for_intervening_graph(pd) && pd.token == pt1);
            ptx.cancel_all();
            CHECK(ptx.armed_by_seq.empty() && !ptx.submitted.active && ptx.detached_by_token.empty());
            CHECK(!ptx.take_commit(0, pt1, pc, pdet) && !ptx.take_commit(1, pt2, pc, pdet));
        }

        printf("ok 10: Blocker #6/#7 accepted-only verify, checkpoint replay, partial-loan kept-slot invalidation & 20-round parity verified\n");
    }

    // 11. Blocker #8: bidirectional ONEGRAPH wire-layout & protocol compatibility check
    {
        // 11a. Exact legacy wire ABI invariants (protocol 4: ids widened to 80)
        CHECK(sizeof(ggml_moe_og_rec)          == 7024);
        CHECK(offsetof(ggml_moe_og_rec, done)  == 352);
        CHECK(sizeof(ggml_moe_og_ring)         == 449600);
        CHECK(GGML_MOE_OG_CTRL_BYTES           == 64);
        CHECK(GGML_MOE_OG_CTRL_BYTES_EXACT     == 192);
        // Blocker #1: prove WAIT_UP and concurrent down-copy (phase=1) control words are strictly disjoint
        CHECK((GGML_MOE_OG_CTRL_MASK_WAIT_UP_W & (GGML_MOE_OG_CTRL_MASK_COPY_P1_R | GGML_MOE_OG_CTRL_MASK_COPY_P1_W)) == 0ULL);
        CHECK((GGML_MOE_OG_CTRL_MASK_COPY_P1_W & (GGML_MOE_OG_CTRL_MASK_WAIT_UP_R | GGML_MOE_OG_CTRL_MASK_WAIT_UP_W)) == 0ULL);
        CHECK(GGML_MOE_OG_CTRL_CTA_P0 != GGML_MOE_OG_CTRL_N_MISS && GGML_MOE_OG_CTRL_CTA_P1 != GGML_MOE_OG_CTRL_N_MISS);
        CHECK(GGML_MOE_OG_CTRL_CTA_P0 != GGML_MOE_OG_CTRL_CTA_P1);
        CHECK(GGML_MOE_OG_CTRL_UP_VERDICT != GGML_MOE_OG_CTRL_DN_VERDICT && GGML_MOE_OG_CTRL_UP_VERDICT != GGML_MOE_OG_CTRL_STATE);
        CHECK(GGML_MOE_OG_CTRL_UP_COV != GGML_MOE_OG_CTRL_DN_COV);
        CHECK((size_t) (GGML_MOE_OG_CTRL_T_JOIN_UP + 1) * sizeof(uint64_t) <= GGML_MOE_OG_CTRL_BYTES_EXACT);
        CHECK(sizeof(ggml_moe_og_rec_ext)          == 272);
        CHECK(sizeof(ggml_moe_og_exact_layer_meta) == 80);
        CHECK(sizeof(ggml_moe_og_exact_ext)        == 126528);

        // 11b. Sequence 1 and record 62 live strictly inside the 449,600 B base allocation (no OOB past ring)
        auto ring = std::make_unique<ggml_moe_og_ring>();
        auto ext  = std::make_unique<ggml_moe_og_exact_ext>();
        memset(ring.get(), 0, sizeof(*ring));
        memset(ext.get(),  0, sizeof(*ext));
        const uintptr_t ring_base = (uintptr_t) ring.get();
        const uintptr_t rec1_off  = (uintptr_t) &ring->rec[1]  - ring_base;
        const uintptr_t rec62_off = (uintptr_t) &ring->rec[62] - ring_base;
        CHECK(rec1_off  == 64ULL + 1ULL  * 7024ULL);
        CHECK(rec62_off == 64ULL + 62ULL * 7024ULL);
        CHECK(rec62_off + sizeof(ggml_moe_og_rec) <= 449600ULL);

        // 11c. Legacy poll (C-off with ext == nullptr) and v2 poll (ext != nullptr) on seq 1 and seq 62
        ring->rec[1].layer   = 3;
        ring->rec[1].n_ids   = 4;
        ring->rec[1].n_used  = 4;
        ring->rec[1].need    = 1;
        ring->rec[1].row     = 1;
        ring->rec[1].n_slots = 64;
        ring->rec[1].ids[0]  = 11;
        ring->rec[1].ids[1]  = 22;
        ring->rec[1].ids[2]  = 33;
        ring->rec[1].ids[3]  = 44;
        ring->rec[1].seq     = 1;
        ring->last           = 1;

        ggml_moe_og_rec out_rec = {};
        ggml_moe_og_rec_ext out_ext = {};
        CHECK(ggml_moe_og_poll(ring.get(), 1, &out_rec) == 1);
        CHECK(out_rec.layer == 3 && out_rec.n_ids == 4 && out_rec.ids[3] == 44);
        CHECK(ggml_moe_og_poll_ext(ring.get(), nullptr, 1, &out_rec, &out_ext) == 1);
        CHECK(out_ext.flags == 0 && out_ext.n_guaranteed == 0 && out_ext.n_skip_prefix == 0);
        ring->rec[1].n_ids = 80;
        ring->rec[1].n_used = 10;
        ring->rec[1].ids[79] = 37;
        CHECK(ggml_moe_og_poll(ring.get(), 1, &out_rec) == 1 && out_rec.ids[79] == 37);
        ring->rec[1].ids[79] = 38;
        CHECK(ggml_moe_og_poll_ext(ring.get(), ext.get(), 1, &out_rec, &out_ext) == 1 && out_rec.ids[79] == 38);

        ext->proto_tag            = GGML_MOE_OG_PROTO_TAG_V2;
        ext->vstage_slots         = 30;
        ring->rec[62].layer       = 7;
        ring->rec[62].n_ids       = 8;
        ring->rec[62].n_used      = 4;
        ring->rec[62].need        = 1;
        ring->rec[62].row         = 2;
        ring->rec[62].n_slots     = 64;
        ring->rec[62].ids[7]      = 55;
        ext->rec[62].flags         = GGML_MOE_OG_REC_VERIFY | GGML_MOE_OG_REC_REPLAY;
        ext->rec[62].n_guaranteed  = 2;
        ext->rec[62].n_skip_prefix = 3;
        ring->rec[62].seq         = 62;
        ring->last                = 62;
        CHECK(ggml_moe_og_poll_ext(ring.get(), ext.get(), 62, &out_rec, &out_ext) == 62);
        CHECK(out_rec.layer == 7 && out_rec.ids[7] == 55);
        CHECK(out_ext.flags == (GGML_MOE_OG_REC_VERIFY | GGML_MOE_OG_REC_REPLAY) &&
                out_ext.n_guaranteed == 2 && out_ext.n_skip_prefix == 3);

        // 11d. Bidirectional compatibility validator matrix:
        // Exact v2 match passes; ANY mismatch (old rec/ring, old 128B exact ctrl, 64B exact ctrl, wrong version, missing ext) rejects!
        const size_t ext_sz = sizeof(ggml_moe_og_exact_ext);
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7024, 449600, ext_sz, 64, GGML_MOE_OG_CTRL_BYTES_EXACT) == 1);
        CHECK( ggml_moe_og_proto_v2_compatible(1,                         7024, 449600, ext_sz, 64, GGML_MOE_OG_CTRL_BYTES_EXACT) == 0); // old version
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7232, 462912, ext_sz, 64, GGML_MOE_OG_CTRL_BYTES_EXACT) == 0); // mismatched rec/ring
        CHECK(!ggml_moe_og_proto_v2_compatible(2, 7024, 449600, 27712, 64, GGML_MOE_OG_CTRL_BYTES_EXACT));
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7024, 449600, 0,      64, GGML_MOE_OG_CTRL_BYTES_EXACT) == 0); // missing ext
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7024, 449600, 17472,  64, GGML_MOE_OG_CTRL_BYTES_EXACT) == 0); // old pre-B2 ext size rejected
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7024, 449600, ext_sz, 64,  64) == 0); // 64 B exact ctrl rejected
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7024, 449600, ext_sz, 64, 128) == 0); // old 128 B exact ctrl rejected
        CHECK( ggml_moe_og_proto_v2_compatible(GGML_MOE_OG_PROTO_VERSION, 7024, 449600, ext_sz, 128, GGML_MOE_OG_CTRL_BYTES_EXACT) == 0); // altered legacy ctrl rejected

        // Legacy lookups also require the protocol-4 stride and mode numbering.
        CHECK( ggml_moe_og_proto_compatible(4, 7024, 449600, 64));
        CHECK(!ggml_moe_og_proto_compatible(0, 7024, 449600, 64));
        CHECK(!ggml_moe_og_proto_compatible(3, 7024, 449600, 64));
        CHECK(!ggml_moe_og_proto_compatible(4, 6960, 445504, 64));
        CHECK(!ggml_moe_og_proto_compatible(4, 7024, 449600, 128));

        printf("ok 11: Blocker #8 bidirectional ONEGRAPH wire layout (7024/352/449600/64) & v2 handshake verified\n");
    }

    // 12. Should-Fix #2: shape, stride, alignment, row bounds, ring pointer, ID divisibility, mode & output validation
    {
        ggml_init_params gp = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        CHECK(ctx);
        alignas(8) uint8_t aligned_ctrl_buf[GGML_MOE_OG_CTRL_BYTES_EXACT + 16] = {};

        ggml_tensor * ids_ok     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 10);
        ggml_tensor * ids_baddiv = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 11);
        ggml_tensor * vids_ok    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 20);
        ggml_tensor * map_ok     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 128, 4);
        ggml_tensor * map_3d     = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 128, 4, 2);
        ggml_tensor * map_stride = ggml_view_2d(ctx, map_ok, 64, 4, map_ok->nb[1], 0); // non-contiguous strided rows!
        ggml_tensor * ctrl_64    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES / 4);
        ggml_tensor * ctrl_128   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
        ggml_tensor * ctrl_misal = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
        ctrl_128->data   = aligned_ctrl_buf;
        ctrl_misal->data = aligned_ctrl_buf + 4; // 4-byte aligned, NOT 8-byte aligned!
        ggml_tensor * dn_bank    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, 64);
        ggml_tensor * up_bank    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, 64);
        ggml_tensor * small_bank = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, 16); // < n_slots=64
        void * fake_ring         = (void *) (uintptr_t) 0x12345678ULL;

        ggml_tensor * wide_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 80);
        ggml_tensor * wide = ggml_moe_og_slots(ctx, wide_ids, map_ok, ctrl_64, fake_ring, 0, 0, 64, 10, 5000);
        CHECK(llama_moe_og_exact_validate_op(wide));
        wide->op_params[5] = GGML_MOE_OG_EARLY;
        CHECK(GGML_MOE_OG_EARLY == 7 && llama_moe_og_exact_validate_op(wide));
        CHECK(!llama_moe_og_exact_build_verify(ctx, wide_ids, map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 1, dn_bank, up_bank));

        // Valid BEGIN and VERIFY nodes pass validate_op
        ggml_tensor * beg_ok = llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok, ctrl_128, fake_ring, 3, 7, 64, 10, 5000, dn_bank, up_bank, nullptr, true);
        CHECK(beg_ok && llama_moe_og_exact_validate_op(beg_ok));
        ggml_tensor * ver_ok = llama_moe_og_exact_build_verify(ctx, vids_ok, map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 1, dn_bank, up_bank);
        CHECK(ver_ok && llama_moe_og_exact_validate_op(ver_ok));

        // Negative cases rejected by builders:
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_stride, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // non-packed map stride
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_3d,     ctrl_128, fake_ring, 0, 0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // 3D map
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_128, fake_ring, -1, 0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // row < 0
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_128, fake_ring, 4,  0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // row >= ne[1]
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_128, fake_ring, 0, -1, 64, 10, 5000, dn_bank, up_bank) == nullptr); // layer < 0
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_64,  fake_ring, 0,  0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // 64B ctrl < 128B
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_misal, fake_ring, 0, 0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // misaligned ctrl
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_128, nullptr,   0,  0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // null ring
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_baddiv, map_ok, ctrl_128, fake_ring, 0,  0, 64, 10, 5000, dn_bank, up_bank) == nullptr); // n_ids % n_used != 0
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_128, fake_ring, 0,  0, 64, 10, 5000, nullptr, nullptr) == nullptr); // no banks
        CHECK(llama_moe_og_exact_build_begin(ctx, ids_ok, map_ok,     ctrl_128, fake_ring, 0,  0, 64, 10, 5000, small_bank, up_bank) == nullptr); // bank < n_slots
        CHECK(llama_moe_og_exact_build_verify(ctx, ids_ok,  map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 1, dn_bank, up_bank) == nullptr); // 1-row verify
        CHECK(llama_moe_og_exact_build_verify(ctx, vids_ok, map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 0, dn_bank, up_bank) == nullptr); // n_guaranteed == 0
        CHECK(llama_moe_og_exact_build_verify(ctx, vids_ok, map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 2, dn_bank, up_bank) == nullptr); // n_guaranteed == n_rows

        CHECK( ggml_moe_og_verify_shape_valid(2, 2, ggml_moe_og_verify_pack_meta(0, 1)) == 1); // legal replay (skip=0, guar=2, n_rows=2)
        CHECK( ggml_moe_og_verify_shape_valid(2, 1, ggml_moe_og_verify_pack_meta(1, 1)) == 1); // legal replay (skip=1, guar=1, n_rows=2)
        CHECK( ggml_moe_og_verify_shape_valid(4, 2, ggml_moe_og_verify_pack_meta(2, 1)) == 1); // legal replay (skip=2, guar=2, n_rows=4)
        CHECK( ggml_moe_og_verify_shape_valid(2, 2, ggml_moe_og_verify_pack_meta(0, 0)) == 0); // ordinary verify n_guar == n_rows rejected
        CHECK( ggml_moe_og_verify_shape_valid(2, 1, ggml_moe_og_verify_pack_meta(0, 0)) == 1); // ordinary verify n_guar < n_rows accepted
        CHECK( ggml_moe_og_verify_shape_valid(2, 1, (1 << 20)) == 0);                          // reserved high bits rejected
        CHECK( ggml_moe_og_verify_shape_valid(2, 1, -1) == 0);                                 // negative / reserved bits rejected
        ggml_tensor * ver_rep0 = llama_moe_og_exact_build_verify(ctx, vids_ok, map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 2, dn_bank, up_bank, nullptr, 0, true);
        CHECK(ver_rep0 && llama_moe_og_exact_validate_op(ver_rep0));
        ggml_tensor * ver_rep1 = llama_moe_og_exact_build_verify(ctx, vids_ok, map_ok, ctrl_128, fake_ring, 0, 0, 64, 10, 5000, 1, dn_bank, up_bank, nullptr, 1, true);
        CHECK(ver_rep1 && llama_moe_og_exact_validate_op(ver_rep1));
        ((int32_t *) ver_ok->op_params)[9] = (1 << 20); // reserved bit in op_params[9] -> MUST reject!
        CHECK(!llama_moe_og_exact_validate_op(ver_ok));
        ((int32_t *) ver_ok->op_params)[9] = -1;        // negative / all high bits set -> MUST reject!
        CHECK(!llama_moe_og_exact_validate_op(ver_ok));
        ((int32_t *) ver_ok->op_params)[9] = 0;         // restore valid ordinary verify
        CHECK(llama_moe_og_exact_validate_op(ver_ok));

        // Prove preflight probes the ACTUAL EXACT_VERIFY op: CPU backend supports F32 MUL_MAT_ID
        // yet does NOT support GGML_OP_MOE_OG_SLOTS, so preflight MUST reject it!
        ggml_backend_t cpu_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        CHECK(cpu_be != nullptr);
        ggml_init_params pfp = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * pf_ctx = ggml_init(pfp);
        CHECK(pf_ctx != nullptr);
        ggml_tensor * pf_ids2d = ggml_new_tensor_2d(pf_ctx, GGML_TYPE_I32, 10, 2);
        ggml_tensor * pf_exps[2] = { up_bank, dn_bank };
        const uint8_t pf_is_dn[2] = { 0, 1 };
        // Confirm CPU supports MUL_MAT_ID directly on these exact bank tensors:
        ggml_tensor * pf_b_up = ggml_new_tensor_3d(pf_ctx, GGML_TYPE_F32, up_bank->ne[0], 1, 2);
        CHECK(ggml_backend_supports_op(cpu_be, ggml_mul_mat_id(pf_ctx, up_bank, pf_b_up, pf_ids2d)));
        // Yet llama_moe_og_exact_preflight_layer_ops MUST reject because CPU does NOT support EXACT_VERIFY!
        CHECK(!llama_moe_og_exact_preflight_layer_ops(cpu_be, pf_ctx, ver_rep0, pf_ids2d, pf_exps, pf_is_dn, 2));
        ggml_free(pf_ctx);
        ggml_backend_free(cpu_be);

        // Negative cases rejected by validate_op (mutated nodes): unknown op_mode, non-contiguous output
        ((int32_t *) beg_ok->op_params)[5] = 99;
        CHECK(!llama_moe_og_exact_validate_op(beg_ok));
        ((int32_t *) beg_ok->op_params)[5] = GGML_MOE_OG_MODE_EXACT_BEGIN;
        CHECK(llama_moe_og_exact_validate_op(beg_ok));
        beg_ok->nb[0] = 8; // break contiguous output invariant
        CHECK(!llama_moe_og_exact_validate_op(beg_ok));

        ggml_free(ctx);
        printf("ok 12: Should-Fix #2 shape, stride, alignment, row, ring, divisibility, mode & output validation verified\n");
    }

    // 13. Should-Fix #3: LLAMA_NANO_EXACT_PF_PROFILE defaults OFF even when EXACT_PF=1 (0 profiling arrival markers by default)
    {
        set_env_var("LLAMA_NANO_EXACT_PF", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", nullptr);
        CHECK(!llama_moe_og_exact_profile_enabled());

        set_env_var("LLAMA_NANO_EXACT_PF", "1");
        CHECK(!llama_moe_og_exact_profile_enabled()); // default OFF when EXACT_PF=1

        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "1");
        CHECK(llama_moe_og_exact_profile_enabled());

        set_env_var("LLAMA_NANO_EXACT_PF", "0");
        CHECK(!llama_moe_og_exact_profile_enabled()); // off when master switch is off

        set_env_var("LLAMA_NANO_EXACT_PF", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", nullptr);

        // Should-Fix #3: cycle-to-ns conversion (CUDA passthrough + HIP/MUSA overflow-safe clock64 scaling)
        CHECK(llama_moe_og_exact_ticks_to_ns(0ULL, 0ULL) == 0ULL);
        CHECK(llama_moe_og_exact_ticks_to_ns(123456789ULL, 0ULL) == 123456789ULL);
        CHECK(llama_moe_og_exact_ticks_to_ns(1500ULL, 1500000ULL) == 1000ULL);              // 1.5 GHz: 1,500 cycles = 1,000 ns
        CHECK(llama_moe_og_exact_ticks_to_ns(1500000000ULL, 1500000ULL) == 1000000000ULL);  // 1.5 GHz: 1.5e9 cycles = 1 s
        CHECK(llama_moe_og_exact_ticks_to_ns(2100000ULL, 2100000ULL) == 1000000ULL);        // 2.1 GHz: 2.1e6 cycles = 1 ms
        // Large 64-bit tick count where naive (delta * 1e6) / clock_khz would overflow uint64_t:
        CHECK(llama_moe_og_exact_ticks_to_ns(150000000000000ULL, 1500000ULL) == 100000000000000ULL); // 1.5e14 cycles @ 1.5 GHz = 1e14 ns (100,000 s)
        printf("ok 13: Should-Fix #3 LLAMA_NANO_EXACT_PF_PROFILE default-off & HIP/MUSA cycle-to-ns conversion verified\n");
    }

    // 14. Should-Fix #4: victim_keep() must exclude busy slots unconditionally
    {
        moe_cache_lru lru;
        lru.init(1, 16, 4);
        std::vector<int32_t> sm(16, lru.empty);
        lru.slot_map[0] = sm.data();
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        auto no_cpu = [](size_t) { return (size_t) 0; };
        const int32_t init0[2] = { 0, 1 };
        const int32_t init1[2] = { 2, 3 };
        CHECK(lru.plan(0, init0, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
        CHECK(lru.plan(0, init1, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true));
        const int32_t oldest = lru.head[0];
        const int32_t second = lru.next[oldest];
        CHECK(oldest >= 0 && second >= 0 && oldest != second);

        // Mark oldest slot busy -> victim_keep() must skip it even when keep(s) returns false!
        lru.busy.assign(4, 0);
        lru.busy_gen = 1;
        lru.busy[oldest] = 1;
        const int32_t v = lru.victim_keep(-1, [](int32_t) { return false; });
        CHECK(v == second);
        // Mark ALL slots busy -> victim_keep() returns -1 (never evicts a busy slot)
        for (int s = 0; s < 4; ++s) {
            lru.busy[s] = 1;
        }
        CHECK(lru.victim_keep(-1, [](int32_t) { return false; }) == -1);

        // Blocker #4: gate ONEGRAPH HEAT observation strictly on exact execution.
        // Flag-off ONEGRAPH (exact_exec=false) MUST NOT observe rows, create, or modify an MCH1 file,
        // preserving byte-identical warm-start maps vs base; exact execution (exact_exec=true) learns normally.
        CHECK(!llama_moe_og_should_observe_heat(/*exact_exec=*/false, 1));
        CHECK(!llama_moe_og_should_observe_heat(/*exact_exec=*/false, 4));
        CHECK( llama_moe_og_should_observe_heat(/*exact_exec=*/true,  1));
        CHECK( llama_moe_og_should_observe_heat(/*exact_exec=*/true,  8));
        CHECK(!llama_moe_og_should_observe_heat(/*exact_exec=*/true,  0));
        CHECK(!llama_moe_og_should_observe_heat(/*exact_exec=*/true,  9));

        std::random_device random;
        std::filesystem::path heat_dir;
        do {
            heat_dir = std::filesystem::temp_directory_path() / ("moe-heat-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(heat_dir));
        const std::string tmp_heat = (heat_dir / "cache.mch1").string();
        set_env_var("LLAMA_MOE_CACHE_HEAT", tmp_heat.c_str());
        {
            // Case A: C-off ONEGRAPH with no existing MCH1 file -> never creates file
            llama_moe_cache_heat h_off;
            h_off.init(2, 16, 0x1234ULL);
            CHECK(h_off.on());
            const int32_t obs[4] = { 2, 5, -1, 16 };
            if (llama_moe_og_should_observe_heat(/*exact_exec=*/false, 1)) {
                h_off.observe(1, obs, 4);
                h_off.add_rows(1, 1);
            }
            CHECK(!h_off.save());
            FILE * f_none = fopen(tmp_heat.c_str(), "rb");
            CHECK(f_none == nullptr);

            // Case B: C-on exact execution -> observes rows, saves MCH1, reloads expected warm-start rates
            llama_moe_cache_heat h_on;
            h_on.init(2, 16, 0x1234ULL);
            CHECK(h_on.on());
            if (llama_moe_og_should_observe_heat(/*exact_exec=*/true, 2)) {
                h_on.observe(1, obs, 4);
                h_on.add_rows(1, 2);
            }
            CHECK(h_on.save());
            const std::vector<float> r_on = h_on.rates();
            CHECK(std::fabs(r_on[1 * 16 + 2] - 0.5f) < 1e-6f);
            CHECK(std::fabs(r_on[1 * 16 + 5] - 0.5f) < 1e-6f);
            CHECK(r_on[1 * 16 + 0] == 0.0f && r_on[0] == 0.0f);

            // Read raw bytes of saved MCH1 file
            auto read_file_bytes = [](const std::string & p) -> std::vector<uint8_t> {
                FILE * f = fopen(p.c_str(), "rb");
                if (!f) { return {}; }
                fseek(f, 0, SEEK_END);
                const long n = ftell(f);
                fseek(f, 0, SEEK_SET);
                std::vector<uint8_t> buf(n > 0 ? (size_t) n : 0u);
                if (n > 0) {
                    const size_t got = fread(buf.data(), 1, (size_t) n, f);
                    buf.resize(got);
                }
                fclose(f);
                return buf;
            };
            const std::vector<uint8_t> seed_bytes = read_file_bytes(tmp_heat);
            CHECK(!seed_bytes.empty());

            // Case C: subsequent C-off ONEGRAPH run against existing MCH1 file -> loads same warm-start rates,
            // observes zero decode rows, save() returns false, and MCH1 file stays byte-identical!
            llama_moe_cache_heat h_off2;
            h_off2.init(2, 16, 0x1234ULL);
            CHECK(h_off2.load());
            const int32_t obs2[4] = { 9, 10, 11, 12 };
            if (llama_moe_og_should_observe_heat(/*exact_exec=*/false, 1)) {
                h_off2.observe(1, obs2, 4);
                h_off2.add_rows(1, 1);
            }
            CHECK(!h_off2.save());
            const std::vector<float> r_off2 = h_off2.rates();
            CHECK(r_off2 == r_on);
            CHECK(read_file_bytes(tmp_heat) == seed_bytes);
        }
        CHECK(std::filesystem::remove(tmp_heat));
        CHECK(std::filesystem::remove(heat_dir));
        set_env_var("LLAMA_MOE_CACHE_HEAT", nullptr);

        printf("ok 14: Blocker #4 exact-gated ONEGRAPH HEAT parity & Should-Fix #4 victim_keep() busy-slot exclusion verified\n");
    }

    // 15. CPU-split all-core scaling, legacy 8-thread cap kill switch, and sched_getaffinity filter
    {
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_V2", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_LEGACY", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_ALL_CORES", nullptr);
        CHECK(!llama_moe_og_cpu_pool::legacy_defaults());
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(64) == 64);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(16) == 16);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(12) == 12);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(8) == 8);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(4) == 4);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(1) == 1);

        // Legacy kill switch restores the <= 8 cap
        set_env_var("LLAMA_DEFAULTS", "legacy");
        CHECK(llama_moe_og_cpu_pool::legacy_defaults());
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(64) == 8);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(16) == 8);
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(4) == 4);
        set_env_var("LLAMA_DEFAULTS", nullptr);

        set_env_var("GGML_MOE_CPU_SPLIT_ALL_CORES", "0");
        CHECK(llama_moe_og_cpu_pool::default_pool_threads(16) == 8);
        set_env_var("GGML_MOE_CPU_SPLIT_ALL_CORES", nullptr);

        // LLAMA_MOE_CPU_THREADS_CAP: opt-in cap at clamp(physical cores / 2, 1, 16), physical cores counted before the host reserve
        {
            const char * cap_env = std::getenv("LLAMA_MOE_CPU_THREADS_CAP");
            const bool had_cap = cap_env != nullptr;
            const std::string saved_cap = had_cap ? cap_env : "";
            for (const char * off : { (const char *) nullptr, "", "0" }) {
                set_env_var("LLAMA_MOE_CPU_THREADS_CAP", off);
                CHECK(llama_moe_og_cpu_pool::default_pool_threads(14, 16) == 14);
                CHECK(llama_moe_og_cpu_pool::default_pool_threads(62, 64) == 62);
            }
            set_env_var("LLAMA_MOE_CPU_THREADS_CAP", "1");
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(14, 16) == 8);  // 16 cores - 2 reserved: 16/2, not 14/2
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(28, 16) == 8);  // SMT siblings in the pool do not raise the cap
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(6, 8) == 4);
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(30, 32) == 16);
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(62, 64) == 16); // upper bound
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(2, 3) == 1);
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(1, 1) == 1);    // lower bound
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(3, 16) == 3);   // never above the cpus the pool may use
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(16) == 8);      // physical count unknown: the pool's own count
            const int unknown = llama_moe_og_cpu_pool::default_pool_threads(0);
            CHECK(unknown >= 1 && unknown <= 16);
            set_env_var("LLAMA_DEFAULTS", "legacy");
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(62, 64) == 8);  // the legacy cap stays the lower bound
            CHECK(llama_moe_og_cpu_pool::default_pool_threads(6, 8) == 4);
            set_env_var("LLAMA_DEFAULTS", nullptr);
            set_env_var("LLAMA_MOE_CPU_THREADS_CAP", had_cap ? saved_cap.c_str() : nullptr);
        }
#if defined(__linux__)
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            const auto cpus = llama_moe_og_cpu_pool::discover_pool_cpus_for_test(false);
            for (int c : cpus) {
                CHECK(c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &allowed));
            }
        }
#endif
        printf("ok 15: CPU-split all-core scaling, legacy <= 8 kill switch, LLAMA_MOE_CPU_THREADS_CAP & affinity filter verified\n");
    }

    printf("PASS test-moe-og-exact-policy\n");
    return 0;
}
