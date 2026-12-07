#include "server-replica.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort(); \
        } \
    } while (0)

static llama_tokens make_seq(int start, int count) {
    llama_tokens out;
    out.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        out.push_back((llama_token) (start + i));
    }
    return out;
}

static void test_cold_spread_with_shared_prompt() {
    std::vector<server_replica_route_view> views(2);
    const llama_tokens sys_prompt = make_seq(1000, 128);

    views[0].cap = 1;
    views[0].http_in_flight = 0;
    views[0].slots = { { false, -1, {} } };

    views[1].cap = 1;
    views[1].http_in_flight = 0;
    views[1].slots = { { false, -1, {} } };

    // First cold request picks replica 0 (rr_cursor = 0)
    const int r0 = server_replica_select_best(views, sys_prompt, 0);
    CHECK(r0 == 0);

    // Replica 0 is now busy with sys_prompt; second request with IDENTICAL prompt MUST spread to GPU 1!
    views[0].http_in_flight = 1;
    views[0].slots[0] = { true, 100, sys_prompt };

    const int r1 = server_replica_select_best(views, sys_prompt, 1);
    CHECK(r1 == 1);
}

static void test_multi_turn_prefix_affinity() {
    std::vector<server_replica_route_view> views(2);
    const llama_tokens user_a_t1 = make_seq(100, 128);
    const llama_tokens user_b_t1 = make_seq(5000, 128);

    llama_tokens user_a_t2 = user_a_t1;
    user_a_t2.push_back(9991);
    llama_tokens user_b_t2 = user_b_t1;
    user_b_t2.push_back(9992);

    views[0].cap = 1;
    views[0].http_in_flight = 0;
    views[0].slots = { { false, 200, user_a_t1 } };

    views[1].cap = 1;
    views[1].http_in_flight = 0;
    views[1].slots = { { false, 300, user_b_t1 } };

    // Even with rr_cursor pointing to the opposite GPU, prefix match pins Turn 2 to the warm replica!
    CHECK(server_replica_select_best(views, user_a_t2, 1) == 0);
    CHECK(server_replica_select_best(views, user_b_t2, 0) == 1);
}

static void test_preserve_warm_slot_on_cold_arrival() {
    std::vector<server_replica_route_view> views(2);
    const llama_tokens warm_user = make_seq(2000, 64);
    const llama_tokens cold_user = make_seq(9000, 64);

    // GPU 0 holds a warm prompt, GPU 1 still has an empty slot -> cold arrival must prefer GPU 1's empty slot.
    views[0].cap = 1;
    views[0].http_in_flight = 0;
    views[0].slots = { { false, 500, warm_user } };

    views[1].cap = 1;
    views[1].http_in_flight = 0;
    views[1].slots = { { false, -1, {} } };

    CHECK(server_replica_select_best(views, cold_user, 0) == 1);

    // If neither has empty slots, oldest-used idle slot (LRU) wins.
    views[1].slots[0] = { false, 100, make_seq(3000, 64) }; // older than GPU 0 (t_last_used=500)
    CHECK(server_replica_select_best(views, cold_user, 0) == 1);
}

static void test_multi_slot_spread_vs_strong_warm_hit() {
    std::vector<server_replica_route_view> views(2);
    const llama_tokens small_prefix = make_seq(100, 64);
    const llama_tokens big_prefix   = make_seq(4000, 512);

    // GPU 0 has cap=2, slot 0 busy, slot 1 warm idle; GPU 1 is completely idle (http_in_flight=0)
    views[0].cap = 2;
    views[0].http_in_flight = 1;
    views[0].slots = {
        { true, 200, make_seq(7000, 128) },
        { false, 150, big_prefix },
    };

    views[1].cap = 2;
    views[1].http_in_flight = 0;
    views[1].slots = {
        { false, -1, {} },
        { false, -1, {} },
    };

    // Cold/short hit (< 256) prefers completely idle GPU 1 to avoid unnecessary multi-user contention on GPU 0.
    CHECK(server_replica_select_best(views, make_seq(8000, 64), 0) == 1);
    views[0].slots[1].tokens = small_prefix;
    CHECK(server_replica_select_best(views, small_prefix, 0) == 1);

    // Huge multi-turn prefix hit (>= 256 tokens better than idle GPUs) hits GPU 0's warm idle slot to skip reprefill!
    views[0].slots[1].tokens = big_prefix;
    llama_tokens turn2 = big_prefix;
    turn2.push_back(42);
    CHECK(server_replica_select_best(views, turn2, 1) == 0);
}

static void test_ram_cache_affinity_and_saturation() {
    std::vector<server_replica_route_view> views(2);
    const llama_tokens ram_prompt = make_seq(6000, 128);

    views[0].cap = 1;
    views[0].http_in_flight = 0;
    views[0].slots = { { false, 100, make_seq(10, 64) } };

    views[1].cap = 1;
    views[1].http_in_flight = 0;
    views[1].slots = { { false, 100, make_seq(20, 64) } };
    views[1].ram_prompts.push_back(ram_prompt);

    llama_tokens req = ram_prompt;
    req.push_back(77);
    CHECK(server_replica_select_best(views, req, 0) == 1);

    // Saturated backlog picks shorter queue first.
    views[0].http_in_flight = 3;
    views[1].http_in_flight = 1;
    CHECK(server_replica_select_best(views, req, 0) == 1);
    views[0].http_in_flight = 1;
    views[1].http_in_flight = 3;
    CHECK(server_replica_select_best(views, req, 0) == 0);
}

static void test_shared_header_does_not_evict_empty_replica() {
    // 1. Sequential User B sharing a 54-token template prefix with User A (4094 tok total) MUST NOT evict User A
    //    when Replica 1 has an empty slot!
    std::vector<server_replica_route_view> views(2);
    llama_tokens header = make_seq(1, 54);
    llama_tokens user_a = header;
    auto a_tail = make_seq(1000, 4040);
    user_a.insert(user_a.end(), a_tail.begin(), a_tail.end());
    llama_tokens user_b = header;
    auto b_tail = make_seq(9000, 4040);
    user_b.insert(user_b.end(), b_tail.begin(), b_tail.end());

    views[0].cap = 1;
    views[0].slots = { { false, 100, user_a } };
    views[1].cap = 1;
    views[1].slots = { { false, -1, {} } };

    // Even with rr_cursor pointing at 0, User B MUST go to empty Replica 1!
    CHECK(server_replica_select_best(views, user_b, 0) == 1);

    // 2. Same check on 2x2-slot replicas: 4 sequential warmups with shared 54-tok header MUST spread [0, 1, 0, 1] across replicas!
    views[0].cap = 2;
    views[0].slots = { { false, 100, user_a }, { false, -1, {} } };
    views[1].cap = 2;
    views[1].slots = { { false, 200, user_b }, { false, -1, {} } };
    llama_tokens user_c = header;
    auto c_tail = make_seq(20000, 4040);
    user_c.insert(user_c.end(), c_tail.begin(), c_tail.end());
    CHECK(server_replica_select_best(views, user_c, 0) == 0);
    views[0].slots[1] = { false, 300, user_c };
    CHECK(server_replica_select_best(views, user_c, 1) == 0); // User C Turn 2 continuation hits Replica 0!
    CHECK(server_replica_select_best(views, user_b, 0) == 1); // User B Turn 2 continuation hits Replica 1!
}

static void test_capacity_and_slot_ctx_routing() {
    // 1. Asymmetric slot count + required_slots (e.g. n_cmpl = 2 must avoid cap=1 idle replica)
    {
        std::vector<server_replica_route_view> views(2);
        views[0].cap = 2;
        views[0].http_in_flight = 0;
        views[0].slots = { { false, -1, {}, 4096 }, { false, -1, {}, 4096 } };
        views[0].max_slot_n_ctx = 4096;

        views[1].cap = 1;
        views[1].http_in_flight = 0;
        views[1].slots = { { false, -1, {}, 4096 } };
        views[1].max_slot_n_ctx = 4096;

        const llama_tokens req = make_seq(1, 64);
        // Even with rr_cursor pointing at replica 1, n_cmpl=2 MUST route to replica 0.
        CHECK(server_replica_select_best(views, req, 1, 2) == 0);
    }

    // 2. Context capacity routing: long prompt must skip idle replica whose slots are too small.
    {
        std::vector<server_replica_route_view> views(2);
        views[0].cap = 1;
        views[0].http_in_flight = 0;
        views[0].slots = { { false, -1, {}, 128 } };
        views[0].max_slot_n_ctx = 128;

        views[1].cap = 1;
        views[1].http_in_flight = 0;
        views[1].slots = { { false, -1, {}, 4096 } };
        views[1].max_slot_n_ctx = 4096;

        const llama_tokens long_req = make_seq(10, 512);
        CHECK(server_replica_select_best(views, long_req, 0, 1) == 1);
    }
}

static void test_plan_flags() {
    {
        common_params p;
        p.split_mode = LLAMA_SPLIT_MODE_REPLICA;
        p.replicas   = 0;
        auto plan = server_replica_plan::build(p);
        CHECK(!plan.ok);
    }
    {
        common_params p;
        p.split_mode = LLAMA_SPLIT_MODE_REPLICA;
        p.replicas   = 1;
        auto plan = server_replica_plan::build(p);
        CHECK(!plan.ok);
    }
    {
        common_params p;
        p.split_mode       = LLAMA_SPLIT_MODE_REPLICA;
        p.replicas         = 2;
        p.eval_cache_build = true;
        auto plan = server_replica_plan::build(p);
        CHECK(!plan.ok);
    }
    {
        common_params p;
        p.n_parallel       = 4;
        p.eval_cache_build = true;
        auto plan = server_replica_plan::build(p);
        CHECK(plan.ok && !plan.use_replica);
    }
    {
        common_params p;
        p.n_parallel = 4;
        p.replicas   = 0;
        auto plan = server_replica_plan::build(p);
        CHECK(plan.ok && !plan.use_replica);
    }
    {
        common_params p;
        p.n_parallel          = 4;
        p.split_mode          = LLAMA_SPLIT_MODE_LAYER;
        p.split_mode_explicit = true;
        auto plan = server_replica_plan::build(p);
        CHECK(plan.ok && !plan.use_replica);
    }
    {
        common_params p;
        p.n_parallel = 1;
        auto plan = server_replica_plan::build(p);
        CHECK(plan.ok && !plan.use_replica);
    }
}

int main() {
    test_cold_spread_with_shared_prompt();
    test_multi_turn_prefix_affinity();
    test_preserve_warm_slot_on_cold_arrival();
    test_multi_slot_spread_vs_strong_warm_hit();
    test_ram_cache_affinity_and_saturation();
    test_shared_header_does_not_evict_empty_replica();
    test_capacity_and_slot_ctx_routing();
    test_plan_flags();

    std::printf("test-server-replica: ALL TESTS PASSED\n");
    return 0;
}
