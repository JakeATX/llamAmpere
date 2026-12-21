#include "server-replica.h"

#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <system_error>
#include <string>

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

// MCARD083 TSPAUTO1: every negative case keeps the current behaviour (no auto -sm tensor)
static std::string write_meta_gguf(const std::string & name, const char * arch, int expert_count, bool hadamard, uint32_t n_embd = 5120) {
    const std::string path = (std::filesystem::temp_directory_path() / ("test-tsplit-auto1-" + name + ".gguf")).string();
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    if (expert_count >= 0) {
        gguf_set_val_u32(g, (std::string(arch) + ".expert_count").c_str(), (uint32_t) expert_count);
    }
    if (n_embd > 0) {
        gguf_set_val_u32(g, (std::string(arch) + ".embedding_length").c_str(), n_embd);
    }
    if (hadamard) {
        gguf_set_val_u32(g, "prism.hadamard.version", 1);
    }
    CHECK(gguf_write_to_file(g, path.c_str(), /*only_meta =*/ true));
    gguf_free(g);
    return path;
}

static void test_tsplit_auto1_eligibility() {
    // params: the base case is eligible, every pinned flag or tensor-incompatible setting is not
    common_params base;
    base.n_parallel = 1;
    CHECK(server_tsplit_auto1_params_ok(base));
    { common_params p = base; p.devices = { nullptr };                               CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.n_parallel = 2;                                       CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.n_parallel = 4;                                       CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;     CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;      CHECK( server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.split_mode_explicit = true;                           CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.tensor_split[1] = 1.0f;                               CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.main_gpu = 1;                                         CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.no_kv_offload = true;                                 CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.n_gpu_layers = 0;                                     CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.n_cpu_moe_set = true;                                 CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.mmproj.path = "mmproj.gguf";                          CHECK(!server_tsplit_auto1_params_ok(p)); }
    { common_params p = base; p.speculative.draft.mparams.path = "draft.gguf";        CHECK(!server_tsplit_auto1_params_ok(p)); }

    // GPUs: two identical cards only
    const server_tsplit_auto1_gpu g24 = { "NVIDIA GeForce RTX 3090", 24ull << 30 };
    CHECK( server_tsplit_auto1_gpus_matched({ g24, g24 }));

    CHECK(!server_tsplit_auto1_gpus_matched({ g24 }));
    CHECK(!server_tsplit_auto1_gpus_matched({ g24, g24, g24 }));   // only 2 cards were measured
    { server_tsplit_auto1_gpu r = g24; r.local = false;              // RPC devices: never split over the network
      CHECK(!server_tsplit_auto1_gpus_matched({ r, r }));
      CHECK(!server_tsplit_auto1_gpus_matched({ g24, r })); }
    CHECK(!server_tsplit_auto1_gpus_matched({ g24, { "NVIDIA GeForce RTX 3090 Ti", 24ull << 30 } }));
    CHECK(!server_tsplit_auto1_gpus_matched({ g24, { "NVIDIA GeForce RTX 3090", 12ull << 30 } }));

    // model file: dense + supported arch only
    std::string arch;
    const std::string dense    = write_meta_gguf("dense",    "qwen35",     -1, false);
    const std::string dense0   = write_meta_gguf("dense0",   "qwen35",      0, false);
    const std::string moe      = write_meta_gguf("moe",      "qwen35",      8, false);
    const std::string moe4     = write_meta_gguf("moe4",     "qwen4exp",  256, false);
    const std::string q4dense  = write_meta_gguf("q4dense",  "qwen4exp",   -1, false); // coming Qwen4 27B dense: same arch, no experts
    const std::string q4dense0 = write_meta_gguf("q4dense0", "qwen4exp",    0, false);
    const std::string hadamard = write_meta_gguf("hadamard", "qwen35",     -1, true);
    const std::string unsup    = write_meta_gguf("unsup",    "mpt",        -1, false);
    const std::string llama    = write_meta_gguf("llama",    "llama",      -1, false);   // supports -sm tensor, not measured
    const std::string small    = write_meta_gguf("small",    "qwen35",     -1, false, 4096); // 9B class: AllReduce share too high
    const std::string noembd   = write_meta_gguf("noembd",   "qwen35",     -1, false, 0);
    const std::string unknown  = write_meta_gguf("unknown",  "nosucharch", -1, false);
    CHECK( server_tsplit_auto1_model_ok(dense,  arch) && arch == "qwen35");
    CHECK( server_tsplit_auto1_model_ok(dense0, arch));
    CHECK(!server_tsplit_auto1_model_ok(moe,      arch));
    CHECK(!server_tsplit_auto1_model_ok(moe4,     arch));
    CHECK( server_tsplit_auto1_model_ok(q4dense,  arch) && arch == "qwen4exp");
    CHECK( server_tsplit_auto1_model_ok(q4dense0, arch));
    CHECK(!server_tsplit_auto1_model_ok(hadamard, arch));
    CHECK(!server_tsplit_auto1_model_ok(unsup,    arch));
    CHECK(!server_tsplit_auto1_model_ok(llama,    arch));
    CHECK(!server_tsplit_auto1_model_ok(small,    arch));
    CHECK(!server_tsplit_auto1_model_ok(noembd,   arch));
    CHECK(!server_tsplit_auto1_model_ok(unknown,  arch));
    CHECK(!server_tsplit_auto1_model_ok((std::filesystem::temp_directory_path() / "test-tsplit-auto1-missing.gguf").string(), arch));
    // looped-core files: more than one pass is not tensor-split (looped flag set so the server runs them on one GPU)
    auto write_loop = [](const std::string & name, const char * a, int count) {
        const std::string path = (std::filesystem::temp_directory_path() / ("test-tsplit-auto1-" + name + ".gguf")).string();
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", a);
        gguf_set_val_u32(g, (std::string(a) + ".embedding_length").c_str(), 5120);
        gguf_set_val_u32(g, (std::string(a) + ".loop.start").c_str(), 16);
        if (count >= 0) {
            gguf_set_val_u32(g, (std::string(a) + ".loop.count").c_str(), (uint32_t) count);
        }
        CHECK(gguf_write_to_file(g, path.c_str(), /*only_meta =*/ true));
        gguf_free(g);
        return path;
    };
    const std::string loop3   = write_loop("loop3",   "qwen35",   3);
    const std::string loop1   = write_loop("loop1",   "qwen35",   1);
    const std::string loopdef = write_loop("loopdef", "qwen35",  -1); // no count key: treated as > 1 pass
    const std::string loop4x  = write_loop("loop4x",  "qwen4exp", 3);
    bool looped = false;
    CHECK(!server_tsplit_auto1_model_ok(loop3,   arch, &looped) && looped);
    CHECK( server_tsplit_auto1_model_ok(loop1,   arch, &looped) && !looped);
    CHECK(!server_tsplit_auto1_model_ok(loopdef, arch, &looped) && looped);
    CHECK(!server_tsplit_auto1_model_ok(loop4x,  arch, &looped) && looped);
    CHECK( server_tsplit_auto1_model_ok(dense,   arch, &looped) && !looped);
    CHECK(!server_tsplit_auto1_model_ok(moe,     arch, &looped) && !looped);
#ifdef _WIN32
    _putenv_s("LLAMA_LOOP_PASSES", "1");
#else
    setenv("LLAMA_LOOP_PASSES", "1", 1);
#endif
    CHECK( server_tsplit_auto1_model_ok(loop3,   arch, &looped) && !looped);
#ifdef _WIN32
    _putenv_s("LLAMA_LOOP_PASSES", "");
#else
    unsetenv("LLAMA_LOOP_PASSES");
#endif
    for (const auto & f : { loop3, loop1, loopdef, loop4x }) {
        std::filesystem::remove(f);
    }
    for (const auto & f : { dense, dense0, moe, moe4, q4dense, q4dense0, hadamard, unsup, llama, small, noembd, unknown }) {
        std::filesystem::remove(f);
    }
}

// LLAMA_TSPLIT_AUTO1: default ON (Jake 12-09); 0 / off / false / no in any case is the kill switch
static void auto1_setenv(const char * v) {
#ifdef _WIN32
    _putenv_s("LLAMA_TSPLIT_AUTO1", v ? v : "");
#else
    if (v) { setenv("LLAMA_TSPLIT_AUTO1", v, 1); } else { unsetenv("LLAMA_TSPLIT_AUTO1"); }
#endif
}

static void test_tsplit_auto1_env() {
    auto1_setenv(nullptr); CHECK( server_tsplit_auto1_env_enabled());
    auto1_setenv("1");     CHECK( server_tsplit_auto1_env_enabled());
    auto1_setenv("on");    CHECK( server_tsplit_auto1_env_enabled());
    for (const char * off : { "0", "off", "OFF", "false", "False", "no", "NO" }) {
        auto1_setenv(off); CHECK(!server_tsplit_auto1_env_enabled());
    }
    auto1_setenv(nullptr);
}

// TSP35 ONEGPU: only 1-slot qwen4exp MoE files with nothing pinned move to one GPU
static void test_onegpu_eligibility() {
    common_params base;
    base.n_parallel = 1;
    CHECK(server_onegpu_params_ok(base));
    { common_params p = base; p.n_parallel = 2;                CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.split_mode_explicit = true;    CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.tensor_split[1] = 1.0f;        CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.main_gpu = 1;                  CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.no_kv_offload = true;          CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.n_gpu_layers = 0;              CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.n_cpu_moe_set = true;          CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.devices = { nullptr };         CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; CHECK(server_onegpu_params_ok(p)); }
    { common_params p = base; p.mmproj.path = "x.gguf";        CHECK(server_onegpu_params_ok(p)); }
    { common_params p = base; p.n_cpu_moe_auto = true;         CHECK(!server_onegpu_params_ok(p)); }
    { common_params p = base; p.mmproj_device = (ggml_backend_dev_t) &p; CHECK(!server_onegpu_params_ok(p)); } // -mmdev (any non-null)
    { common_params p = base; p.speculative.draft.devices = { nullptr }; CHECK(!server_onegpu_params_ok(p)); } // -devd
    { common_params p = base; p.speculative.draft.n_gpu_layers = 10;      CHECK(!server_onegpu_params_ok(p)); } // -ngld
    {   // -ot: any tensor buffer override pins placement
        static ggml_backend_buffer_type_t dummy = nullptr;
        common_params p = base;
        p.tensor_buft_overrides.push_back({ "exps", dummy });
        p.tensor_buft_overrides.push_back({ nullptr, nullptr });
        CHECK(!server_onegpu_params_ok(p));
    }
    CHECK( server_onegpu_ngl_ok(-1, 40));
    CHECK( server_onegpu_ngl_ok(-2, 40));
    CHECK( server_onegpu_ngl_ok(99, 40));
    CHECK( server_onegpu_ngl_ok(41, 40));
    CHECK(!server_onegpu_ngl_ok(40, 40));   // block count only: output layer stays off the GPU
    CHECK(!server_onegpu_ngl_ok(20, 40));   // partial offload
    CHECK(!server_onegpu_ngl_ok(99, 0));    // unknown block count: only auto passes
    CHECK( server_onegpu_ngl_ok(-1, 0));
    std::string arch;
    const std::string moe4    = write_meta_gguf("og-moe4",    "qwen4exp", 256, false);
    const std::string q4dense = write_meta_gguf("og-q4dense", "qwen4exp",  -1, false);
    const std::string q4zero  = write_meta_gguf("og-q4zero",  "qwen4exp",   0, false);
    const std::string moe35   = write_meta_gguf("og-moe35",   "qwen35",     8, false);
    CHECK( server_onegpu_moe_model_ok(moe4,    arch) && arch == "qwen4exp");
    CHECK(!server_onegpu_moe_model_ok(q4dense, arch));
    CHECK(!server_onegpu_moe_model_ok(q4zero,  arch));
    CHECK(!server_onegpu_moe_model_ok(moe35,   arch));
    CHECK(!server_onegpu_moe_model_ok((std::filesystem::temp_directory_path() / "test-onegpu-missing.gguf").string(), arch));
    {   // INT32 expert_count and the block count used to tell a partial -ngl N from all layers
        const std::string path = (std::filesystem::temp_directory_path() / "test-onegpu-i32.gguf").string();
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen4exp");
        gguf_set_val_i32(g, "qwen4exp.expert_count", 256);
        gguf_set_val_u32(g, "qwen4exp.block_count", 40);
        CHECK(gguf_write_to_file(g, path.c_str(), /*only_meta =*/ true));
        gguf_free(g);
        uint32_t n_layer = 0;
        CHECK(server_onegpu_moe_model_ok(path, arch, &n_layer) && n_layer == 40);
        std::filesystem::remove(path);
    }
    for (const auto & f : { moe4, q4dense, q4zero, moe35 }) {
        std::filesystem::remove(f);
    }
    auto og_setenv = [](const char * v) {
#ifdef _WIN32
        _putenv_s("LLAMA_ONEGPU_AUTO", v ? v : "");
#else
        if (v) { setenv("LLAMA_ONEGPU_AUTO", v, 1); } else { unsetenv("LLAMA_ONEGPU_AUTO"); }
#endif
    };
    og_setenv(nullptr); CHECK( server_onegpu_auto_env_enabled());
    og_setenv("1");     CHECK( server_onegpu_auto_env_enabled());
    for (const char * off : { "0", "off", "OFF", "false", "No" }) {
        og_setenv(off); CHECK(!server_onegpu_auto_env_enabled());
    }
    og_setenv(nullptr);
    {   // env snapshot/restore: a variable the probe added is removed, a changed one comes back (empty value kept on POSIX)
        auto put = [](const char * k, const char * v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
        };
        put("TSP35_OG_KEEP", "a"); put("TSP35_OG_NEW", nullptr);
#ifndef _WIN32
        put("TSP35_OG_EMPTY", "");
#endif
        const auto snap = server_onegpu_env_snapshot();
        put("TSP35_OG_KEEP", "b"); put("TSP35_OG_NEW", "x");
#ifndef _WIN32
        put("TSP35_OG_EMPTY", "y");
#endif
        server_onegpu_env_restore(snap);
        CHECK(getenv("TSP35_OG_KEEP") && std::string(getenv("TSP35_OG_KEEP")) == "a");
        CHECK(getenv("TSP35_OG_NEW") == nullptr);
#ifndef _WIN32
        CHECK(getenv("TSP35_OG_EMPTY") && std::string(getenv("TSP35_OG_EMPTY")).empty());
        put("TSP35_OG_EMPTY", nullptr);
#endif
        put("TSP35_OG_KEEP", nullptr);
    }
    {   // probe sequence: pre -> table var (dropped) -> spec snapshot -> load sets/clears vars (kept) -> restore + delta
        auto put = [](const char * k, const char * v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
        };
        put("TSP35_OG_TABLE", nullptr); put("TSP35_OG_LOAD", nullptr); put("TSP35_OG_GONE", "g");
        const auto pre = server_onegpu_env_snapshot();
        put("TSP35_OG_TABLE", "4");
        const auto spec = server_onegpu_env_snapshot();
        put("TSP35_OG_LOAD", "1"); put("TSP35_OG_GONE", nullptr);
        const auto probe = server_onegpu_env_snapshot();
        server_onegpu_env_restore(pre);
        server_onegpu_env_reapply_delta(spec, probe);
        CHECK(getenv("TSP35_OG_TABLE") == nullptr);
        CHECK(getenv("TSP35_OG_LOAD") && std::string(getenv("TSP35_OG_LOAD")) == "1");
        CHECK(getenv("TSP35_OG_GONE") == nullptr);
        put("TSP35_OG_LOAD", nullptr);
    }
    {   // an explicit -md drafter keeps the old path
        common_params p; p.n_parallel = 1; p.speculative.draft.mparams.path = "draft.gguf";
        CHECK(!server_onegpu_params_ok(p));
    }
}

static std::string write_mmproj_meta_gguf(const std::string & name, bool has_vision, bool has_audio) {
    const std::string path = (std::filesystem::temp_directory_path() / ("test-replica-mmproj-" + name + ".gguf")).string();
    gguf_context * g = gguf_init_empty();
    gguf_set_val_bool(g, "clip.has_vision_encoder", has_vision);
    gguf_set_val_bool(g, "clip.has_audio_encoder", has_audio);
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", false);
    CHECK(gguf_write_to_file(g, path.c_str(), /*only_meta =*/ true));
    gguf_free(g);
    return path;
}

static void test_replica_mmproj_placement() {
    const char * prev_dyn = std::getenv("LLAMA_VISION_DYNAMIC");
    const bool had_dyn = prev_dyn != nullptr;
    const std::string saved_dyn = had_dyn ? std::string(prev_dyn) : std::string();
    auto set_dyn = [](const char * v) {
#if defined(_WIN32)
        _putenv_s("LLAMA_VISION_DYNAMIC", v ? v : "");
#else
        if (v) { setenv("LLAMA_VISION_DYNAMIC", v, 1); } else { unsetenv("LLAMA_VISION_DYNAMIC"); }
#endif
    };
    struct dyn_env_guard {
        bool had;
        std::string saved;
        decltype(set_dyn) fn;
        ~dyn_env_guard() { fn(had ? saved.c_str() : nullptr); }
    } env_guard { had_dyn, saved_dyn, set_dyn };
    set_dyn(nullptr);

    const std::string vis_path = write_mmproj_meta_gguf("visonly", true, false);
    const std::string aud_path = write_mmproj_meta_gguf("visaud",  true, true);
    int dummy0 = 0, dummy1 = 1;
    ggml_backend_dev_t dev0 = reinterpret_cast<ggml_backend_dev_t>(&dummy0);
    ggml_backend_dev_t dev1 = reinterpret_cast<ggml_backend_dev_t>(&dummy1);

    // 1. Explicit -mmdev none + --mmproj-vram-swap must rebind each replica to its own local GPU
    {
        common_params base;
        base.mmproj.path            = vis_path;
        base.mmproj_use_gpu         = false;
        base.mmproj_vram_swap       = true;
        base.mmproj_device          = nullptr;
        base.mmproj_device_explicit = true;
        CHECK(server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1.mmproj_device == dev1);
    }

    // 2. Explicit non-dynamic -mmdev dev0 must block auto-replica and keep dev0 in explicit replica params
    {
        common_params base;
        base.mmproj.path            = vis_path;
        base.mmproj_use_gpu         = true;
        base.mmproj_dynamic         = false;
        base.mmproj_device          = dev0;
        base.mmproj_device_explicit = true;
        CHECK(!server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1.mmproj_device == dev0);
    }

    // 3. Explicit -mmdev dev0 + --mmproj-dynamic on an audio-capable projector must stay non-dynamic and preserve dev0
    {
        common_params base;
        base.mmproj.path            = aud_path;
        base.mmproj_use_gpu         = true;
        base.mmproj_dynamic         = true;
        base.mmproj_device          = dev0;
        base.mmproj_device_explicit = true;
        CHECK(!server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1.mmproj_device == dev0);
    }

    // 4. Explicit -mmdev dev0 + --mmproj-dynamic on a vision-only projector rebinds each replica to its own GPU
    {
        common_params base;
        base.mmproj.path            = vis_path;
        base.mmproj_use_gpu         = true;
        base.mmproj_dynamic         = true;
        base.mmproj_device          = dev0;
        base.mmproj_device_explicit = true;
        CHECK(server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1.mmproj_device == dev1);
    }

    // 5. Inherited (non-explicit) dev0 rebinds each replica to its own GPU
    {
        common_params base;
        base.mmproj.path            = vis_path;
        base.mmproj_use_gpu         = true;
        base.mmproj_dynamic         = false;
        base.mmproj_device          = dev0;
        base.mmproj_device_explicit = false;
        CHECK(server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1.mmproj_device == dev1);
    }

    // 6. Default-ON mmproj_dynamic on vision-only projector rebinds each replica; LLAMA_VISION_DYNAMIC=0 opts out
    {
        common_params base;
        CHECK(base.mmproj_dynamic);
        base.mmproj.path            = vis_path;
        base.mmproj_use_gpu         = true;
        base.mmproj_device          = dev0;
        base.mmproj_device_explicit = true;
        CHECK(common_mmproj_dynamic_effective(base));
        CHECK(server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1.mmproj_device == dev1);

        // Env kill switch LLAMA_VISION_DYNAMIC=0 pins explicit dev0 and blocks auto-replica rebind
        set_dyn("0");
        CHECK(!common_mmproj_dynamic_effective(base));
        CHECK(!server_replica_auto_mmproj_allowed(base, dev0));
        common_params rp1_off = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 1, 2);
        CHECK(rp1_off.mmproj_device == dev0);
        set_dyn(nullptr);
    }

    std::filesystem::remove(vis_path);
    std::filesystem::remove(aud_path);
}

static void test_asym_slot_ctx_partition_and_routing() {
    constexpr int32_t k_1m   = 1048576;
    constexpr int32_t k_300k = 307200;

    // 1. Auto-replica param eligibility allows --slot-ctx while still rejecting explicit device/offload pins.
    {
        common_params p;
        p.n_parallel = 4;
        p.kv_unified = true;
        p.slot_ctx   = { k_1m, k_300k, k_300k, k_300k };
        CHECK(server_replica_auto_params_ok(p));

        { common_params q = p; q.tensor_split[0] = 1.0f; CHECK(!server_replica_auto_params_ok(q)); }
        { common_params q = p; q.main_gpu = 1;           CHECK(!server_replica_auto_params_ok(q)); }
        { common_params q = p; q.n_cpu_moe_set = true;   CHECK(!server_replica_auto_params_ok(q)); }
        { common_params q = p; q.n_cpu_moe_auto = true;  CHECK(!server_replica_auto_params_ok(q)); }
        { common_params q = p; q.no_kv_offload = true;   CHECK(!server_replica_auto_params_ok(q)); }
        { common_params q = p; q.n_gpu_layers = 0;       CHECK(!server_replica_auto_params_ok(q)); }
    }

    // 2. Context-balanced contiguous slot partitioning.
    {
        const std::vector<int32_t> asym = { k_1m, k_300k, k_300k, k_300k };
        const std::vector<int> counts = server_replica_partition_slots(asym, k_1m + 3 * k_300k, 4, 2);
        CHECK(counts.size() == 2 && counts[0] == 1 && counts[1] == 3);

        // Verify per-replica params for the [1, 3] split.
        common_params base;
        base.n_parallel = 4;
        base.kv_unified = true;
        base.slot_ctx   = asym;
        base.n_ctx      = k_1m + 3 * k_300k;
        int d0 = 0, d1 = 1;
        ggml_backend_dev_t dev0 = reinterpret_cast<ggml_backend_dev_t>(&d0);
        ggml_backend_dev_t dev1 = reinterpret_cast<ggml_backend_dev_t>(&d1);
        common_params rp0 = server_replica_make_params_for_test(base, dev0, 0, 0, 2, counts[0], 4);
        common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, counts[0], 2, counts[1], 4);
        CHECK(rp0.n_parallel == 1 && rp0.n_ctx == k_1m && rp0.slot_ctx.size() == 1 && rp0.slot_ctx[0] == k_1m);
        CHECK(rp1.n_parallel == 3 && rp1.n_ctx == 3 * k_300k && rp1.slot_ctx.size() == 3 &&
              rp1.slot_ctx[0] == k_300k && rp1.slot_ctx[1] == k_300k && rp1.slot_ctx[2] == k_300k);

        // Verify resolve_global_slot maps 0,1,2,3 -> (0,0), (1,0), (1,1), (1,2).
        server_replica_plan plan;
        plan.use_replica    = true;
        plan.total_slots    = 4;
        plan.slot_offsets   = { 0, 1 };
        plan.replica_params = { rp0, rp1 };
        server_replica_pool pool(std::move(plan));
        int rep = -1, loc = -1;
        CHECK(pool.resolve_global_slot(0, rep, loc) && rep == 0 && loc == 0);
        CHECK(pool.resolve_global_slot(1, rep, loc) && rep == 1 && loc == 0);
        CHECK(pool.resolve_global_slot(2, rep, loc) && rep == 1 && loc == 1);
        CHECK(pool.resolve_global_slot(3, rep, loc) && rep == 1 && loc == 2);
    }
    {
        // Reversed asymmetric order: [300K, 300K, 300K, 1M] -> [3, 1].
        const std::vector<int> counts = server_replica_partition_slots(
                { k_300k, k_300k, k_300k, k_1m }, k_1m + 3 * k_300k, 4, 2);
        CHECK(counts.size() == 2 && counts[0] == 3 && counts[1] == 1);
    }
    {
        // Symmetric 300K x 4 on 2 replicas -> still [2, 2].
        const std::vector<int> counts = server_replica_partition_slots(
                { k_300k, k_300k, k_300k, k_300k }, 4 * k_300k, 4, 2);
        CHECK(counts.size() == 2 && counts[0] == 2 && counts[1] == 2);
    }
    {
        // Symmetric 5 slots on 2 replicas -> [3, 2] (front-loaded tie-break).
        const std::vector<int> counts = server_replica_partition_slots(
                { k_300k, k_300k, k_300k, k_300k, k_300k }, 5 * k_300k, 5, 2);
        CHECK(counts.size() == 2 && counts[0] == 3 && counts[1] == 2);
    }
    {
        // Mixed fixed + shared (0) slots: [1M, 0, 0, 0] with total_n_ctx = 1M + 900K -> [1, 3].
        const std::vector<int> counts = server_replica_partition_slots(
                { k_1m, 0, 0, 0 }, k_1m + 3 * k_300k, 4, 2);
        CHECK(counts.size() == 2 && counts[0] == 1 && counts[1] == 3);
    }
    {
        // 3 replicas with [1M, 300K, 300K, 300K, 300K] -> [1, 2, 2].
        const std::vector<int> counts = server_replica_partition_slots(
                { k_1m, k_300k, k_300k, k_300k, k_300k }, k_1m + 4 * k_300k, 5, 3);
        CHECK(counts.size() == 3 && counts[0] == 1 && counts[1] == 2 && counts[2] == 2);
    }

    // 3. Tightest-fit routing protection for oversized slots.
    {
        std::vector<server_replica_route_view> views(2);
        // GPU 0: dedicated 1M main-chat slot
        views[0].cap            = 1;
        views[0].http_in_flight = 0;
        views[0].max_slot_n_ctx = k_1m;
        views[0].slots          = { { false, -1, {}, k_1m } };

        // GPU 1: 3 x 300K subagent slots
        views[1].cap            = 3;
        views[1].http_in_flight = 0;
        views[1].max_slot_n_ctx = k_300k;
        views[1].slots          = {
            { false, -1, {}, k_300k },
            { false, -1, {}, k_300k },
            { false, -1, {}, k_300k },
        };

        const llama_tokens subagent_50k = make_seq(1000, 50000);
        const llama_tokens main_600k    = make_seq(200000, 600000);
        const llama_tokens main_100k    = make_seq(500000, 100000);

        // (a) Cold 50K subagent routes to GPU 1 (300K replica) even with rr_cursor pointing at idle GPU 0.
        CHECK(server_replica_select_best(views, subagent_50k, 0) == 1);

        // (b) With 1 and 2 subagents already busy on GPU 1, next cold 50K subagent STILL goes to GPU 1
        //     rather than stealing idle GPU 0's 1M slot.
        views[1].http_in_flight = 1;
        views[1].slots[0]       = { true, 100, subagent_50k, k_300k };
        CHECK(server_replica_select_best(views, make_seq(70000, 50000), 0) == 1);

        views[1].http_in_flight = 2;
        views[1].slots[1]       = { true, 101, make_seq(70000, 50000), k_300k };
        CHECK(server_replica_select_best(views, make_seq(130000, 50000), 0) == 1);

        // (c) 600K main chat routes strictly to GPU 0 (only replica with >= 600K slot).
        CHECK(server_replica_select_best(views, main_600k, 1) == 0);

        // (d) Warm continuation of a 100K chat on GPU 0 returns straight to GPU 0 even when GPU 1 is idle.
        views[0].http_in_flight = 0;
        views[0].slots[0]       = { false, 200, main_100k, k_1m };
        views[1].http_in_flight = 0;
        views[1].slots          = {
            { false, -1, {}, k_300k },
            { false, -1, {}, k_300k },
            { false, -1, {}, k_300k },
        };
        llama_tokens main_100k_t2 = main_100k;
        main_100k_t2.push_back(999999);
        CHECK(server_replica_select_best(views, main_100k_t2, 1) == 0);

        // (e) Cold 50K subagent sharing a 54-token header with the 100K main chat on GPU 0 still goes to GPU 1.
        llama_tokens subagent_shared_hdr(main_100k.begin(), main_100k.begin() + 54);
        auto tail = make_seq(900000, 49946);
        subagent_shared_hdr.insert(subagent_shared_hdr.end(), tail.begin(), tail.end());
        CHECK(server_replica_select_best(views, subagent_shared_hdr, 0) == 1);

        // (f) When all 3 slots on GPU 1 are busy, a 4th 50K request spills cleanly onto idle GPU 0.
        views[1].http_in_flight = 3;
        views[1].slots[0].busy  = true;
        views[1].slots[1].busy  = true;
        views[1].slots[2].busy  = true;
        CHECK(server_replica_select_best(views, subagent_50k, 1) == 0);

        // (g) Busy oversized slot on GPU 1 must NOT make GPU 1 win tightest-fit over idle GPU 0 when GPU 1's only idle slot is too small.
        {
            std::vector<server_replica_route_view> busy_views(2);
            busy_views[0].cap            = 1;
            busy_views[0].http_in_flight = 0;
            busy_views[0].max_slot_n_ctx = k_1m;
            busy_views[0].slots          = { { false, -1, {}, k_1m } };

            busy_views[1].cap            = 2;
            busy_views[1].http_in_flight = 1;
            busy_views[1].max_slot_n_ctx = k_300k;
            busy_views[1].slots          = {
                { true,  100, subagent_50k, k_300k }, // busy fitting slot
                { false, -1,  {},           65536  }, // idle slot too small for 150K
            };
            const llama_tokens mid_150k = make_seq(300000, 150000);
            CHECK(server_replica_select_best(busy_views, mid_150k, 1) == 0);
        }

        // (h) Fixed --slot-ctx with base.n_ctx == 0 (-c 0) still computes rp.n_ctx = sum_r cleanly.
        {
            common_params base;
            base.n_parallel = 4;
            base.kv_unified = true;
            base.slot_ctx   = { k_1m, k_300k, k_300k, k_300k };
            base.n_ctx      = 0;
            int d0 = 0, d1 = 1;
            ggml_backend_dev_t dev0 = reinterpret_cast<ggml_backend_dev_t>(&d0);
            ggml_backend_dev_t dev1 = reinterpret_cast<ggml_backend_dev_t>(&d1);
            common_params rp0 = server_replica_make_params_for_test(base, dev0, 0, 0, 2, 1, 4);
            common_params rp1 = server_replica_make_params_for_test(base, dev1, 1, 1, 2, 3, 4);
            CHECK(rp0.n_ctx == k_1m && rp1.n_ctx == 3 * k_300k);
        }

        // (i) Exhausted D-share slot (slot.n_ctx == 0 while max_slot_n_ctx > 0) must NOT count as idle fit or steal from idle replica.
        {
            std::vector<server_replica_route_view> share_views(2);
            share_views[0].cap            = 1;
            share_views[0].http_in_flight = 0;
            share_views[0].max_slot_n_ctx = k_1m;
            share_views[0].slots          = { { false, -1, {}, k_1m } };

            share_views[1].cap            = 2;
            share_views[1].http_in_flight = 1;
            share_views[1].max_slot_n_ctx = k_300k;
            share_views[1].slots          = {
                { true,  100, make_seq(1, 290000), k_300k }, // busy shared slot holding budget
                { false, -1,  {},                  0      }, // exhausted idle shared slot (0 tokens free)
            };
            const llama_tokens req_50k = make_seq(500000, 50000);
            CHECK(server_replica_select_best(share_views, req_50k, 1) == 0);
        }
    }
}

static void ram_env(const char * name, const char * value) { // value nullptr = unset
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void write_ram_gguf(const std::string & path, const char * arch, const std::vector<std::pair<std::string, int64_t>> & ts,
                           uint32_t n_layer, uint32_t n_mtp, int split_no = -1, int split_count = 0) {
    ggml_init_params ip = { /*.mem_size =*/ 64 * 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_u32(g, (std::string(arch) + ".block_count").c_str(), n_layer);
    if (n_mtp) {
        gguf_set_val_u32(g, (std::string(arch) + ".nextn_predict_layers").c_str(), n_mtp);
    }
    if (split_count > 0) {
        gguf_set_val_u16(g, "split.no", (uint16_t) split_no);
        gguf_set_val_u16(g, "split.count", (uint16_t) split_count);
    }
    for (const auto & t : ts) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, t.second);
        ggml_set_name(x, t.first.c_str());
        std::memset(x->data, 0, (size_t) t.second);
        gguf_add_tensor(g, x);
    }
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
}

// a per-run scratch dir (concurrent ctest runs do not collide), removed on scope exit
struct ram_tmpdir {
    std::filesystem::path dir;
    ram_tmpdir() {
        const auto t = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("test-server-replica-ram-" + std::to_string((unsigned long long) t) + "-" +
               std::to_string((unsigned long long) (uintptr_t) this));
        std::filesystem::create_directories(dir);
    }
    ~ram_tmpdir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string & name) const { return (dir / name).string(); }
};

static void test_replica_ram_guard() {
    const uint64_t MiB = 1024 * 1024, GiB = 1024 * MiB;
    ram_env("LLAMA_REPLICA_RAM_CHECK", nullptr);
    ram_env("LLAMA_REPLICA_RAM_OVERHEAD_MIB", nullptr);
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", nullptr);

    // P0: env MiB -> bytes, and the defaults are MiB too (unset used to return 4096 / 8192 *bytes*)
    CHECK(server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_OVERHEAD_MIB", 4096) == 4096 * MiB);
    CHECK(server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_MARGIN_MIB", 8192) == 8 * GiB);
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", "");
    CHECK(server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_MARGIN_MIB", 8192) == 8 * GiB);
    for (const char * bad : { "-5", "abc", "12x", " 7", "99999999999", "18446744073709551615" }) {
        ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", bad);
        CHECK(server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_MARGIN_MIB", 8192) == 8 * GiB);
    }
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", "0");
    CHECK(server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_MARGIN_MIB", 8192) == 0);
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", "1024");
    CHECK(server_replica_ram_env_bytes("LLAMA_REPLICA_RAM_MARGIN_MIB", 8192) == 1 * GiB);
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", nullptr);

    // the kill switch, any case
    CHECK(server_replica_ram_check_enabled());
    for (const char * off : { "0", "off", "OFF", "False", "no", "NO" }) {
        ram_env("LLAMA_REPLICA_RAM_CHECK", off);
        CHECK(!server_replica_ram_check_enabled());
    }
    ram_env("LLAMA_REPLICA_RAM_CHECK", "1");
    CHECK(server_replica_ram_check_enabled());
    ram_env("LLAMA_REPLICA_RAM_CHECK", nullptr);

    std::vector<server_replica_ram_tensor> ts;
    for (int i = 0; i < 4; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        ts.push_back({ b + "attn_q.weight", 1 * MiB });
        ts.push_back({ b + "ffn_up_exps_cold.weight", 3 * MiB });
        ts.push_back({ b + "ffn_up_exps_hot.weight", 2 * MiB });
    }
    ts.push_back({ "blk.4.ffn_up_exps.weight", 5 * MiB }); // MTP block (n_mtp = 1 of 5)
    ts.push_back({ "token_embd.weight", 7 * MiB });
    const std::vector<server_replica_ram_override> cpu_moe = { { LLM_FFN_EXPS_REGEX, true } };
    int n = 0;
    // nemochonk: hot follows cold, MTP block stays on the GPU
    CHECK(server_replica_host_bytes(ts, cpu_moe, "nemochonk", 5, 1, -1, &n) == 4 * 5 * MiB && n == 8);
    // other archs: _exps_hot. is an always-resident GPU bucket
    CHECK(server_replica_host_bytes(ts, cpu_moe, "qwen35moe", 5, 1, -1) == 4 * 3 * MiB);
    // no MTP metadata: blk.4 is a trunk block and follows the blanket override
    CHECK(server_replica_host_bytes(ts, cpu_moe, "nemochonk", 5, 0, -1) == 4 * 5 * MiB + 5 * MiB);
    // an override that names the MTP block moves it; a wider block id or a wildcard id does not name it
    CHECK(server_replica_host_bytes(ts, { { "blk\\.4\\.ffn", true } }, "nemochonk", 5, 1, -1) == 5 * MiB);
    CHECK(server_replica_host_bytes(ts, { { "blk\\.4*\\.ffn_up_exps\\.", true } }, "nemochonk", 5, 1, -1) == 0);
    CHECK(server_replica_host_bytes(ts, { { "blk\\.[0-9]+\\.ffn_up_exps\\.", true } }, "nemochonk", 5, 1, -1) == 0);
    CHECK(server_replica_host_bytes(ts, { { "nextn|blk\\.4\\.", true } }, "nemochonk", 5, 1, -1) == 5 * MiB);
    // first match wins: a device override before the host one keeps the tensors on the GPU
    CHECK(server_replica_host_bytes(ts, { { "exps_cold", false }, { LLM_FFN_EXPS_REGEX, true } }, "nemochonk", 5, 1, -1)
          == 0);
    // a malformed pattern is skipped here (the loader reports it), never throws during the plan
    CHECK(server_replica_host_bytes(ts, { { "exps(", true } }, "nemochonk", 5, 1, -1) == 0);
    // nothing pinned, all layers on the GPU
    CHECK(server_replica_host_bytes(ts, {}, "nemochonk", 5, 1, 99) == 0);
    CHECK(server_replica_host_bytes(ts, {}, "nemochonk", 5, 1, 6) == 0);
    // -ngl counts the output layer: ngl 2 of 5 blocks -> i_gpu_start = 5 + 1 - 2 = 4, blocks 0..3 on the host
    CHECK(server_replica_host_bytes(ts, {}, "nemochonk", 5, 1, 2) == 4 * 6 * MiB);
    // ngl 5 -> only block 0 on the host
    CHECK(server_replica_host_bytes(ts, {}, "nemochonk", 5, 1, 5) == 6 * MiB);
    // ngl 0: every block and the output layer on the host (token_embd is an input tensor, not counted)
    std::vector<server_replica_ram_tensor> ts_out = ts;
    ts_out.push_back({ "output.weight", 11 * MiB });
    ts_out.push_back({ "output_norm.weight", 1 * MiB });
    CHECK(server_replica_host_bytes(ts_out, {}, "nemochonk", 5, 1, 0) == 4 * 6 * MiB + 5 * MiB + 12 * MiB);
    CHECK(server_replica_host_bytes(ts_out, {}, "nemochonk", 5, 1, 1) == 4 * 6 * MiB + 5 * MiB);
    // a device override on a CPU block wins over the layer placement (the loader checks overrides first)
    CHECK(server_replica_host_bytes(ts, { { "exps_(cold|hot)", false } }, "nemochonk", 5, 1, 2) == 4 * 1 * MiB);

    // verdicts: Nano nano-3.4 --cpu-moe (32.72 GiB host experts) x2 on a Taichi-like 68 GiB free host is refused;
    // the same with a 0-byte replica (27B, all on GPU) or unknown free RAM is not checked
    const uint64_t nano = (uint64_t) (32.72 * GiB);
    const std::string r = server_replica_ram_verdict(nano, 2, 4 * GiB, 68 * GiB, 8 * GiB);
    CHECK(!r.empty() && r.find("LLAMA_REPLICA_RAM_CHECK=0") != std::string::npos && r.find("-sm tensor") != std::string::npos);
    CHECK(server_replica_ram_verdict(0, 2, 4 * GiB, 10 * GiB, 8 * GiB).empty());
    CHECK(server_replica_ram_verdict(nano, 2, 4 * GiB, 0, 8 * GiB).empty());
    CHECK(server_replica_ram_verdict(nano, 1, 4 * GiB, 1 * GiB, 8 * GiB).empty());
    CHECK(server_replica_ram_verdict(nano, 2, 4 * GiB, 200 * GiB, 8 * GiB).empty());
    CHECK(server_replica_ram_verdict(10 * GiB, 2, 4 * GiB, 36 * GiB, 8 * GiB).empty());  // need 28 = budget 28: fits
    CHECK(!server_replica_ram_verdict(10 * GiB, 2, 4 * GiB, 35 * GiB, 8 * GiB).empty()); // need 28 > budget 27
    CHECK(!server_replica_ram_verdict(UINT64_MAX / 2, 4, UINT64_MAX / 2, UINT64_MAX / 2, 0).empty()); // saturates, no wrap to a small need
#if defined(__linux__) || defined(_WIN32)
    CHECK(server_replica_available_ram() > 0);
#endif

    // whole path from params: header read, overrides, env switches
    ram_tmpdir tmp;
    const std::string path = tmp.file("single.gguf");
    std::vector<std::pair<std::string, int64_t>> gts;
    for (int i = 0; i < 4; ++i) {
        gts.push_back({ "blk." + std::to_string(i) + ".ffn_up_exps_cold.weight", 3 * (int64_t) MiB });
        gts.push_back({ "blk." + std::to_string(i) + ".ffn_up_exps_hot.weight", 2 * (int64_t) MiB });
    }
    gts.push_back({ "blk.4.ffn_up_exps.weight", 1 * (int64_t) MiB });
    write_ram_gguf(path, "nemochonk", gts, 5, 1);
    common_params p;
    p.model.path = path;
    p.n_gpu_layers = 99;
    p.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
    p.tensor_buft_overrides.push_back({ nullptr, nullptr });
    ram_env("LLAMA_REPLICA_RAM_OVERHEAD_MIB", "0");
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", "0");
    CHECK(server_replica_ram_check(p, 2).empty());                              // 2 x 20 MiB fits any host
#if defined(__linux__) || defined(_WIN32) // free RAM is unknown elsewhere: the check passes
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", "100000000");                     // margin above any real RAM
    CHECK(server_replica_ram_check(p, 2).find("2 replicas") != std::string::npos);
    ram_env("LLAMA_REPLICA_RAM_OVERHEAD_MIB", nullptr);                       // P0 end to end: default overhead is 4 GiB
    CHECK(server_replica_ram_check(p, 2).find("+ 4.0 GiB overhead") != std::string::npos);
    ram_env("LLAMA_REPLICA_RAM_CHECK", "Off");
    CHECK(server_replica_ram_check(p, 2).empty());
    ram_env("LLAMA_REPLICA_RAM_CHECK", nullptr);
    // CPU extra buffer types (CPU_REPACK) report is_host = false but are host RAM: they count
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_backend_dev_get_extra_bufts");
        for (ggml_backend_buffer_type_t * e = get_extra ? get_extra(cpu) : nullptr; e && *e; ++e) {
            if (ggml_backend_buft_is_host(*e)) {
                continue;
            }
            common_params p_rp = p;
            p_rp.tensor_buft_overrides = { { p.tensor_buft_overrides[0].pattern, *e }, { nullptr, nullptr } };
            CHECK(server_replica_ram_check(p_rp, 2).find("2 replicas") != std::string::npos);
            std::fprintf(stderr, "replica RAM guard: %s override counted as host\n", ggml_backend_buft_name(*e));
        }
    }
#endif
    common_params p_gpu = p;                                                     // nothing pinned: never checked
    p_gpu.tensor_buft_overrides.clear();
    p_gpu.n_gpu_layers = -1;
    CHECK(server_replica_ram_check(p_gpu, 2).empty());

    // split GGUF: tensors from every shard count (shard 1 alone holds 2 of the 4 expert blocks)
    const std::string prefix = tmp.file("split");
    char s1[1024], s2[1024];
    llama_split_path(s1, sizeof(s1), prefix.c_str(), 0, 2);
    llama_split_path(s2, sizeof(s2), prefix.c_str(), 1, 2);
    write_ram_gguf(s1, "nemochonk", { gts.begin(), gts.begin() + 4 }, 5, 1, 0, 2);
    write_ram_gguf(s2, "nemochonk", { gts.begin() + 4, gts.end() }, 5, 1, 1, 2);
    std::string arch;
    uint32_t n_layer = 0, n_mtp = 0;
    std::vector<server_replica_ram_tensor> sts;
    CHECK(server_replica_model_tensors(s1, arch, n_layer, n_mtp, sts));
    CHECK(arch == "nemochonk" && n_layer == 5 && n_mtp == 1 && sts.size() == gts.size());
    std::vector<server_replica_ram_override> sov = { { LLM_FFN_EXPS_REGEX, true } };
    CHECK(server_replica_host_bytes(sts, sov, arch, n_layer, n_mtp, 99) == 4 * 5 * MiB); // was 2 * 5 MiB from shard 1 only
    CHECK(!server_replica_model_tensors(s2, arch, n_layer, n_mtp, sts));                // -m must name shard 1
    std::filesystem::remove(s2);
    CHECK(!server_replica_model_tensors(s1, arch, n_layer, n_mtp, sts));                // missing shard: not checked
    ram_env("LLAMA_REPLICA_RAM_OVERHEAD_MIB", nullptr);
    ram_env("LLAMA_REPLICA_RAM_MARGIN_MIB", nullptr);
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
    test_tsplit_auto1_eligibility();
    test_tsplit_auto1_env();
    test_onegpu_eligibility();
    test_replica_mmproj_placement();
    test_asym_slot_ctx_partition_and_routing();
    test_replica_ram_guard();

    std::printf("test-server-replica: ALL TESTS PASSED\n");
    return 0;
}
