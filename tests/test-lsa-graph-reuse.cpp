// LSA graph reuse eligibility, step-state invariants, and invalidation tests (CPU-only).
// Each env-dependent mode runs in a fresh re-exec'd child process so static llama_lsa_cfg()
// is never latched in the parent before fork().
#include "../src/llama-lsa.h"
#include "../src/llama-batch.h"
#include "ggml-cpu.h"
#include "gguf.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static void make_map(const std::string & path) {
    auto * ctx = ggml_init({ 2*ggml_tensor_overhead() + 2048, nullptr, false });
    assert(ctx);
    auto * meta = gguf_init_empty();
    gguf_set_val_u32(meta, "lsa.index_dim", 2);
    for (const char * name : { "lsa.0.wq", "lsa.0.wk" }) {
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
        ggml_set_name(t, name);
        for (int i = 0; i < 4; ++i) { ((float *) t->data)[i] = 1.0f; }
        gguf_add_tensor(meta, t);
    }
    assert(gguf_write_to_file(meta, path.c_str(), false));
    gguf_free(meta);
    ggml_free(ctx);
}

static void test_pure_eligibility_and_step_state() {
    llama_lsa_config c;
    c.mode        = llama_lsa_config::KEY;
    c.idx_cache   = true;
    c.graph_reuse = true;

    // Default eligible for both Case A (on-card, has_resident=false) and Case B (active resident, has_resident=true)
    assert(llama_lsa_graph_reuse_eligible(c, false));
    assert(llama_lsa_graph_reuse_eligible(c, true));

    // Kill switch disables both
    c.graph_reuse = false;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));
    c.graph_reuse = true;

    // Missing index cache disables both
    c.idx_cache = false;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));
    c.idx_cache = true;

    // Pick reuse / check
    c.pick_every = 2;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));
    c.pick_every = 1;
    c.pick_check = true;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));
    c.pick_check = false;

    // Position-gated dense/sparse
    c.min_pos = 1024;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));
    c.min_pos = 0;

    // Diagnostic dump / score_log / spec_recall
    c.dump = "/tmp/d";
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    c.dump.clear();
    c.score_log = "/tmp/s";
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    c.score_log.clear();
    c.spec_recall = true;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));
    c.spec_recall = false;

    // J3 side-stream prefetch excluded
    c.j3 = true;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    assert(!llama_lsa_graph_reuse_eligible(c, true));

    // The cross-layer predictor replaces the other J3 sources and has a fixed graph: eligible, unless another setting forbids it
    c.j3_xlayer = true;
    assert(llama_lsa_graph_reuse_eligible(c, false));
    assert(llama_lsa_graph_reuse_eligible(c, true));
    c.pick_every = 4;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    c.pick_every = 1;
    c.spec_recall = true;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    c.spec_recall = false;
    c.graph_reuse = false;
    assert(!llama_lsa_graph_reuse_eligible(c, false));
    c.graph_reuse = true;
    c.j3 = false;
    assert(llama_lsa_graph_reuse_eligible(c, false));
    c.j3_xlayer = false;

    // Resident config flags alone do not block reuse (Case A and Case B)
    c.resident_auto = true;
    c.resident      = 100.0;
    assert(llama_lsa_graph_reuse_eligible(c, false));
    assert(llama_lsa_graph_reuse_eligible(c, true));
    c.resident_mib  = 300.0;
    assert(llama_lsa_graph_reuse_eligible(c, false));
    assert(llama_lsa_graph_reuse_eligible(c, true));

    // Multi-stream reuse: level 1 allows on-card (!has_resident) even if resident_auto is set,
    // refuses active resident (has_resident=true); level 2 allows both; j3 and spec_recall always refused
    c.multi       = true;
    c.multi_reuse = 1;
    assert(llama_lsa_multi_reuse_eligible(c, false));
    assert(!llama_lsa_multi_reuse_eligible(c, true));
    c.multi_reuse = 2;
    assert(llama_lsa_multi_reuse_eligible(c, false));
    assert(llama_lsa_multi_reuse_eligible(c, true));
    c.spec_recall = true;
    assert(!llama_lsa_multi_reuse_eligible(c, false));
    assert(!llama_lsa_multi_reuse_eligible(c, true));
    c.spec_recall = false;
    c.j3 = true;
    assert(!llama_lsa_multi_reuse_eligible(c, false));
    assert(!llama_lsa_multi_reuse_eligible(c, true));
    c.j3 = false;
    c.multi = false;

    // Step-state invariants (production llama_lsa_reuse_step_ok used by lsa_graph_reusable)
    llama_lsa_reuse_state st;
    st.has_cell_pos    = true;
    st.is_sj_kvarn     = true;
    st.built_resident  = false;
    st.cur_resident    = false;
    st.built_seq       = 0;
    st.cur_seq         = 0;
    st.built_pos0      = 1024;
    st.cur_pos0_nz     = true;
    st.built_n_kv      = 65536;
    st.cur_n_kv        = 65536;
    st.built_graph_gen = 7;
    st.cur_graph_gen   = 7;
    st.commits_empty   = true;

    // Case A settled decode: reusable
    assert(llama_lsa_reuse_step_ok(c, st));

    // J3: a settled step is kept with the cross-layer predictor only, and still rebuilt when the graph shape changes
    c.j3 = true;
    assert(!llama_lsa_reuse_step_ok(c, st));
    c.j3_xlayer = true;
    assert(llama_lsa_reuse_step_ok(c, st));
    st.cur_n_kv = 65600;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_n_kv = 65536;
    st.cur_graph_gen = 8;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_graph_gen = 7;
    c.j3 = false;
    c.j3_xlayer = false;

    // Case B active resident settled decode: reusable when both built and current are resident
    st.built_resident = true;
    st.cur_resident   = true;
    assert(llama_lsa_reuse_step_ok(c, st));

    // Resident mode mismatch between built and current: must rebuild
    st.built_resident = false;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_resident = false;

    // Sequence identity change or mixed ubatch (-1): must rebuild so llama_lsa_seq_guard runs
    st.cur_seq = 1;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_seq = -1;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.built_seq = -1;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.built_seq = 0;
    st.cur_seq   = 0;

    // Position 0 (new sequence / restart) or reserve graph (built_pos0 == 0): must rebuild
    st.cur_pos0_nz = false;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_pos0_nz = true;
    st.built_pos0  = 0;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.built_pos0  = 1024;

    // n_kv change: must rebuild
    st.cur_n_kv = 65600;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_n_kv = 65536;

    // graph_gen bump (invalidate / keep_cap / restore): must rebuild
    st.cur_graph_gen = 8;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_graph_gen = 7;

    // Uncommitted cache build graph: must rebuild into settled form
    st.commits_empty = false;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.commits_empty = true;

    // Adaptive keep (c.adapt=true): reusable iff both built and current snapshots are valid and match
    c.adapt = true;
    assert(llama_lsa_graph_reuse_eligible(c, false));
    assert(llama_lsa_graph_reuse_eligible(c, true));
    st.built_adapt_valid   = true;
    st.cur_adapt_valid     = true;
    st.built_adapt_keep_lr = 51072;
    st.cur_adapt_keep_lr   = 51072;
    st.built_adapt_dense   = false;
    st.cur_adapt_dense     = false;
    assert(llama_lsa_reuse_step_ok(c, st));
    st.cur_adapt_keep_lr = 49152;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_adapt_keep_lr = 51072;
    st.cur_adapt_dense = true;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.cur_adapt_dense = false;
    st.built_adapt_valid = false;
    assert(!llama_lsa_reuse_step_ok(c, st));
    st.built_adapt_valid = true;
    st.cur_adapt_valid = false;
    assert(!llama_lsa_reuse_step_ok(c, st));
    c.adapt = false;

    // Dense fallback graph (has_cell_pos == false) on SJ-KVaRN with LSA active:
    // must NOT blindly reuse (prevents skipping llama_lsa_seq_guard or trapping MULTI dense)
    st.has_cell_pos = false;
    assert(!llama_lsa_reuse_step_ok(c, st));

    // Dense graph with training, tree1seq_live, non-SJ-KVaRN, or LSA OFF: reusable
    st.training = true;
    assert(llama_lsa_reuse_step_ok(c, st));
    st.training = false;
    st.tree1seq_live = true;
    assert(llama_lsa_reuse_step_ok(c, st));
    st.tree1seq_live = false;
    st.is_sj_kvarn = false;
    assert(llama_lsa_reuse_step_ok(c, st));
    st.is_sj_kvarn = true;
    c.mode = llama_lsa_config::OFF;
    assert(llama_lsa_reuse_step_ok(c, st));

    // llama_lsa_ubatch_seq() invariants
    int32_t s0 = 0, s1 = 1;
    int32_t nsi_one[3] = { 1, 1, 1 };
    int32_t * sid_same[3] = { &s0, &s0, &s0 };
    int32_t * sid_mix[3]  = { &s0, &s1, &s0 };
    llama_ubatch ub{};
    ub.n_tokens = 3;
    ub.n_seq_id = nsi_one;
    ub.seq_id   = sid_same;
    assert(llama_lsa_ubatch_seq(&ub) == 0);
    ub.seq_id = sid_mix;
    assert(llama_lsa_ubatch_seq(&ub) == -1);
    int32_t nsi_two[3] = { 1, 2, 1 };
    ub.seq_id   = sid_same;
    ub.n_seq_id = nsi_two;
    assert(llama_lsa_ubatch_seq(&ub) == -1);
    ub.n_tokens = 0;
    ub.n_seq_id = nsi_one;
    assert(llama_lsa_ubatch_seq(&ub) == -1);
    assert(llama_lsa_ubatch_seq(nullptr) == -1);
}

static int exercise_env(const std::string & dir, const std::string & mode) {
    for (const char * name : { "LLAMA_LSA_GRAPH_REUSE", "LLAMA_LSA_ADAPT", "LLAMA_LSA_KEEP_MIN_CELLS",
                               "LLAMA_LSA_KEEP_MAX_CELLS", "LLAMA_LSA_RESIDENT", "LLAMA_LSA_RESIDENT_MIB",
                               "LLAMA_LSA_J3", "LLAMA_LSA_J3_A1", "LLAMA_LSA_J3_A3", "GGML_CUDA_LSA_PREFETCH", "LLAMA_KV_TIER",
                               "LLAMA_LSA_J3_XLAYER", "LLAMA_LSA_J3_XLAYER_K", "LLAMA_LSA_J3_XLAYER_SAFETY", "LLAMA_LSA_J3_XLAYER_MARGIN",
                               "LLAMA_LSA_SPEC_RECALL", "LLAMA_LSA_PICK_EVERY", "LLAMA_LSA_PICK_CHECK",
                               "LLAMA_LSA_MIN_POS", "LLAMA_LSA_DUMP", "LLAMA_LSA_SCORE_LOG", "LLAMA_LSA_FAST",
                               "LLAMA_LSA_COMP", "LLAMA_LSA_MULTI", "LLAMA_LSA_MULTI_REUSE",
                               "LLAMA_LSA_IDX_TEST_SKIP_INVALIDATE" }) {
        unsetenv(name);
    }
    setenv("LLAMA_LSA_MODE", "key", 1);
    setenv("LLAMA_LSA_MAP", (dir + "/a.gguf").c_str(), 1);
    setenv("LLAMA_LSA_IDX_CACHE", "1", 1);
    if (mode == "adapt_default") {
        // LLAMA_LSA_ADAPT defaults ON when LSA is enabled (51K floor) and now allows adaptive-checked graph reuse
        const auto & cfg = llama_lsa_cfg();
        assert(cfg.adapt);
        assert(cfg.keep_min_cells == 51072);
        assert(llama_lsa_graph_reuse_on(false));
        assert(llama_lsa_graph_reuse_on(true));
        // Adaptive multi-stream reuse stays rejected
        llama_lsa_config mc = cfg;
        mc.multi = true;
        mc.multi_reuse = 2;
        assert(!llama_lsa_multi_reuse_eligible(mc, false));
        assert(!llama_lsa_multi_reuse_eligible(mc, true));

        // Uninitialized context must fail closed in llama_lsa_adapt_peek
        int ctx_a = 1, ctx_b = 2;
        int64_t klr = -1;
        bool dense = false;
        {
            llama_lsa_ctx_scope sc(&ctx_a);
            assert(!llama_lsa_adapt_peek(cfg, 100000, &klr, &dense));
        }

        // Initialized context: peek must match eval across dense->sparse, VRAM pressure shrink, and context isolation
        constexpr int64_t MiB = 1024LL * 1024LL;
        setenv("LLAMA_LSA_ADAPT_FREE_MIB", "6000", 1);
        llama_lsa_adapt_init(&ctx_a, 262144, 131072, 1024 * MiB, 2048 * MiB, nullptr, 0);
        llama_lsa_adapt_init(&ctx_b, 262144, 65536,  1024 * MiB, 2048 * MiB, nullptr, 0);
        int64_t pk_hi = -1;
        {
            llama_lsa_ctx_scope sc(&ctx_a);
            llama_lsa_adapt_begin_graph(false);
            int64_t pk_dense = -1; bool is_dense = false;
            assert(llama_lsa_adapt_peek(cfg, 32768, &pk_dense, &is_dense));
            assert(is_dense);
            assert(pk_dense == llama_lsa_adapt_eval(cfg, 32768, false));

            bool is_dense_hi = true;
            assert(llama_lsa_adapt_peek(cfg, 160000, &pk_hi, &is_dense_hi));
            assert(!is_dense_hi);
            assert(pk_hi > 51072);
            assert(pk_hi == llama_lsa_adapt_eval(cfg, 160000, false));

            // Simulate VRAM pressure drop -> begin_graph refreshes cached_free and peek sees smaller keep_lr
            setenv("LLAMA_LSA_ADAPT_FREE_MIB", "1024", 1);
            llama_lsa_adapt_begin_graph(false);
            int64_t pk_lo = -1; bool is_dense_lo = true;
            assert(llama_lsa_adapt_peek(cfg, 160000, &pk_lo, &is_dense_lo));
            assert(!is_dense_lo);
            assert(pk_lo < pk_hi);
            assert(pk_lo == llama_lsa_adapt_eval(cfg, 160000, false));

            // Step-state check: reuse accepted when snapshot matches, rejected when VRAM drop shrinks keep_lr
            llama_lsa_reuse_state st;
            st.has_cell_pos = true; st.is_sj_kvarn = true;
            st.built_seq = 0; st.cur_seq = 0; st.built_pos0 = 1024; st.cur_pos0_nz = true;
            st.built_n_kv = 160000; st.cur_n_kv = 160000;
            st.built_graph_gen = 1; st.cur_graph_gen = 1; st.commits_empty = true;
            st.built_adapt_valid = true; st.cur_adapt_valid = true;
            st.built_adapt_keep_lr = pk_hi; st.cur_adapt_keep_lr = pk_hi;
            st.built_adapt_dense = false; st.cur_adapt_dense = false;
            assert(llama_lsa_reuse_step_ok(cfg, st));
            st.cur_adapt_keep_lr = pk_lo;
            assert(!llama_lsa_reuse_step_ok(cfg, st));
        }
        {
            // Independent ctx_b must keep its own resident_tokens (65536 -> 51072 floor) and not collide with ctx_a
            setenv("LLAMA_LSA_ADAPT_FREE_MIB", "6000", 1);
            llama_lsa_ctx_scope sc(&ctx_b);
            llama_lsa_adapt_begin_graph(false);
            int64_t pk_b = -1; bool is_dense_b = true;
            assert(llama_lsa_adapt_peek(cfg, 160000, &pk_b, &is_dense_b));
            assert(!is_dense_b);
            assert(pk_b == 51072);
            assert(pk_b < pk_hi);
            assert(pk_b == llama_lsa_adapt_eval(cfg, 160000, false));
        }
        {
            // Switch back to ctx_a at high VRAM and verify it restores its distinct high-VRAM keep
            setenv("LLAMA_LSA_ADAPT_FREE_MIB", "6000", 1);
            llama_lsa_ctx_scope sc(&ctx_a);
            llama_lsa_adapt_begin_graph(false);
            int64_t pk_a2 = -1; bool is_dense_a2 = true;
            assert(llama_lsa_adapt_peek(cfg, 160000, &pk_a2, &is_dense_a2));
            assert(!is_dense_a2);
            assert(pk_a2 == pk_hi);
            assert(pk_a2 == llama_lsa_adapt_eval(cfg, 160000, false));
        }
        llama_lsa_ctx_forget(&ctx_a);
        llama_lsa_ctx_forget(&ctx_b);
        unsetenv("LLAMA_LSA_ADAPT_FREE_MIB");
        return 0;
    }
    setenv("LLAMA_LSA_ADAPT", "0", 1);

    if (mode == "invalidation") {
        setenv("LLAMA_LSA_COMP", "2", 1);
        // Keep-cap updates bump llama_lsa_graph_gen() only when the value actually changes
        const uint64_t g0 = llama_lsa_graph_gen();
        llama_lsa_set_keep_cap(0.0, 0);
        assert(llama_lsa_graph_gen() == g0);

        llama_lsa_set_keep_cap(0.35, 32768);
        const uint64_t g1 = llama_lsa_graph_gen();
        assert(g1 > g0);

        llama_lsa_set_keep_cap(0.35, 32768);
        assert(llama_lsa_graph_gen() == g1);

        llama_lsa_set_keep_cap(0.25, 24576);
        const uint64_t g2 = llama_lsa_graph_gen();
        assert(g2 > g1);

        llama_lsa_set_keep_cap(0.0, 0);
        const uint64_t g3 = llama_lsa_graph_gen();
        assert(g3 > g2);

        // Index cache invalidation bumps llama_lsa_graph_gen() when idx_cache=1
        assert(llama_lsa_cfg().idx_cache);
        llama_lsa_idx_invalidate(nullptr, 0, "test_graph_reuse");
        const uint64_t g4 = llama_lsa_graph_gen();
        assert(g4 > g3);

        // Cross-plan regression (H1): A owns caches -> fresh B takes ownership -> retained plan A must invalidate
        llama_lsa_seq_guard(0, true, false, false);
        const uint64_t g_a = llama_lsa_graph_gen();
        assert(g_a > g4);
        // Steady-state same owner does NOT bump generation
        llama_lsa_seq_guard(0, false, false, false);
        assert(llama_lsa_graph_gen() == g_a);
        // Fresh sequence B takes ownership from A -> bumps generation so retained plan A cannot reuse
        llama_lsa_seq_guard(1, true, false, false);
        const uint64_t g_b = llama_lsa_graph_gen();
        assert(g_b > g_a);
        llama_lsa_reuse_state plan_a;
        plan_a.has_cell_pos    = true;
        plan_a.is_sj_kvarn     = true;
        plan_a.built_seq       = 0;
        plan_a.cur_seq         = 0;
        plan_a.built_pos0      = 512;
        plan_a.cur_pos0_nz     = true;
        plan_a.built_n_kv      = 4096;
        plan_a.cur_n_kv        = 4096;
        plan_a.built_graph_gen = g_a;
        plan_a.cur_graph_gen   = g_b;
        plan_a.commits_empty   = true;
        assert(!llama_lsa_reuse_step_ok(llama_lsa_cfg(), plan_a));

        // Cross-plan regression (H2): invalidation -> retained stale dense graph -> fresh rebuild commit
        // must bump generation on invalid->valid transition for both index and mean caches
        auto * ctx = ggml_init({ ggml_tensor_overhead(), nullptr, true });
        assert(ctx);
        auto * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2, 4);
        ggml_set_name(k, "cache_k_l0");
        const ggml_tensor * caches[] = { k };

        llama_lsa_idx_slot islot;
        assert(llama_lsa_idx_get(k, 2, ggml_backend_cpu_buffer_type(), &islot));
        assert(!islot.valid);
        const uint64_t g_stale_idx = llama_lsa_graph_gen();
        llama_lsa_idx_commit(k, islot.epoch);
        const uint64_t g_valid_idx = llama_lsa_graph_gen();
        assert(g_valid_idx > g_stale_idx);
        // Redundant commit of already-valid epoch does NOT bump generation
        llama_lsa_idx_commit(k, islot.epoch);
        assert(llama_lsa_graph_gen() == g_valid_idx);

        ggml_tensor * km = nullptr, * vm = nullptr;
        bool mvalid = false;
        uint64_t mepoch = 0;
        assert(llama_lsa_mean_get(k, 4, 4, 2, ggml_backend_cpu_buffer_type(), &km, &vm, &mvalid, &mepoch));
        assert(!mvalid);
        const uint64_t g_stale_mean = llama_lsa_graph_gen();
        llama_lsa_mean_commit(k, mepoch);
        const uint64_t g_valid_mean = llama_lsa_graph_gen();
        assert(g_valid_mean > g_stale_mean);
        llama_lsa_mean_commit(k, mepoch);
        assert(llama_lsa_graph_gen() == g_valid_mean);

        llama_lsa_idx_forget(caches, 1);
        ggml_free(ctx);
        return 0;
    }
    if (mode == "default_on") {
        assert(llama_lsa_cfg().graph_reuse);
        assert(!llama_lsa_cfg().j3_xlayer);
        assert(llama_lsa_graph_reuse_on(false));
        assert(llama_lsa_graph_reuse_on(true));
        assert(llama_lsa_describe().find("graph_reuse=1") != std::string::npos);
        return 0;
    }
    if (mode == "kill_switch") {
        setenv("LLAMA_LSA_GRAPH_REUSE", "0", 1);
        assert(!llama_lsa_cfg().graph_reuse);
        assert(!llama_lsa_graph_reuse_on(false));
        assert(!llama_lsa_graph_reuse_on(true));
        assert(llama_lsa_describe().find("graph_reuse=0") != std::string::npos);
        return 0;
    }
    if (mode == "res_auto") {
        setenv("LLAMA_LSA_RESIDENT", "auto", 1);
        assert(llama_lsa_cfg().resident_auto);
        assert(llama_lsa_cfg().graph_reuse);
        assert(llama_lsa_graph_reuse_on(false)); // Case A: bodies kept on card
        assert(llama_lsa_graph_reuse_on(true));  // Case B: active resident slots
        return 0;
    }
    if (mode == "res_mib_j3") {
        setenv("LLAMA_LSA_RESIDENT_MIB", "300.0", 1);
        setenv("LLAMA_LSA_J3", "1", 1);
        assert(llama_lsa_cfg().j3);
        assert(!llama_lsa_graph_reuse_on(false));
        assert(!llama_lsa_graph_reuse_on(true));
        return 0;
    }
    if (mode == "xlayer") {
        setenv("LLAMA_KV_TIER", "auto", 1);
        setenv("LLAMA_LSA_J3", "1", 1);
        setenv("LLAMA_LSA_J3_XLAYER", "1", 1);
        setenv("LLAMA_LSA_J3_XLAYER_K", "1000", 1);
        setenv("LLAMA_LSA_J3_XLAYER_MARGIN", "-2", 1);
        const auto & c = llama_lsa_cfg();
        assert(c.j3_xlayer);
        assert(c.j3_xlayer_k == 256 && c.j3_xlayer_safety == 32 && c.j3_xlayer_margin == 0.0);
        assert(llama_lsa_graph_reuse_on(false));
        return 0;
    }
    if (mode == "xlayer_no_tier" || mode == "xlayer_multi") {
        setenv("LLAMA_KV_TIER", mode == "xlayer_multi" ? "auto" : "off", 1);
        setenv("LLAMA_LSA_MULTI", mode == "xlayer_multi" ? "1" : "0", 1);
        setenv("LLAMA_LSA_J3_XLAYER", "1", 1);
        assert(!llama_lsa_cfg().j3_xlayer);
        return 0;
    }
    if (mode == "res_mib_spec_recall") {
        setenv("LLAMA_LSA_RESIDENT_MIB", "300.0", 1);
        setenv("LLAMA_LSA_SPEC_RECALL", "1", 1);
        assert(llama_lsa_cfg().spec_recall);
        assert(!llama_lsa_graph_reuse_on(false));
        assert(!llama_lsa_graph_reuse_on(true));
        return 0;
    }
    if (mode == "multi_res_auto") {
        setenv("LLAMA_LSA_MULTI", "1", 1);
        setenv("LLAMA_LSA_MULTI_REUSE", "1", 1);
        setenv("LLAMA_LSA_RESIDENT", "auto", 1);
        assert(!llama_lsa_multi_reuse_on());       // config-level conservative check
        assert(llama_lsa_multi_reuse_on(false));   // Case A: bodies on card -> eligible
        assert(!llama_lsa_multi_reuse_on(true));   // active resident -> needs level 2
        return 0;
    }
    return 1;
}

int main(int argc, char ** argv) {
    if (argc == 3) {
        return exercise_env(argv[1], argv[2]);
    }

    // Pure checks never touch static llama_lsa_cfg()
    test_pure_eligibility_and_step_state();

    char tmpl[] = "/tmp/test-lsa-greuse-XXXXXX";
    char * dir = mkdtemp(tmpl);
    assert(dir);
    make_map(std::string(dir) + "/a.gguf");

    for (const char * mode : { "adapt_default", "invalidation", "default_on", "kill_switch", "res_auto",
                               "res_mib_j3", "xlayer", "xlayer_no_tier", "xlayer_multi", "res_mib_spec_recall", "multi_res_auto" }) {
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            execl(argv[0], argv[0], dir, mode, (char *) nullptr);
            _exit(127);
        }
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "test-lsa-graph-reuse failed in mode %s (status=%d)\n", mode, status);
            unlink((std::string(dir) + "/a.gguf").c_str());
            rmdir(dir);
            return 1;
        }
    }

    unlink((std::string(dir) + "/a.gguf").c_str());
    rmdir(dir);
    printf("test-lsa-graph-reuse: PASS\n");
    return 0;
}
