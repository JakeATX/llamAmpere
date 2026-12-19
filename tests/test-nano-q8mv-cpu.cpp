// Pure-CPU unit & regression tests for NANO-CLIMB unit A (LLAMA_NANO_Q8MV).
// Runs without a GPU device.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "ggml-nano-q8mv.h"
#include "server-prompt-cache-disk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define NANO_CHECK(cond) do {                                                        \
    if (cond) {                                                                      \
        ++g_pass;                                                                    \
    } else {                                                                         \
        ++g_fail;                                                                    \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
    }                                                                                \
} while (0)

static bool tensor_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// BLOCKER 1 reproduction: direct ggml_gallocr allocation of two RMS_NORM+MUL pairs followed by
// y0 = W0 * n0, y1 = W1 * n1, concat(y0, y1) legally reuses n0's buffer for y1.
static void test_normq_gallocr_alias_repro() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    NANO_CHECK(cpu != nullptr);
    if (!cpu) {
        return;
    }

    const int64_t K = 3072;
    const int64_t M = 3072;

    ggml_init_params wp = { ggml_tensor_overhead() * 8,  nullptr, true };
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context_ptr wctx(ggml_init(wp));
    ggml_context_ptr ictx(ggml_init(ip));
    ggml_context_ptr gctx(ggml_init(gp));
    NANO_CHECK(wctx && ictx && gctx);

    ggml_tensor * w0 = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, K, M);
    ggml_tensor * w1 = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, K, M);
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), cpu));
    NANO_CHECK(wbuf != nullptr);
    if (wbuf) {
        ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    ggml_tensor * x0 = ggml_new_tensor_2d(ictx.get(), GGML_TYPE_F32, K, 1);
    ggml_tensor * g0 = ggml_new_tensor_1d(ictx.get(), GGML_TYPE_F32, K);
    ggml_tensor * x1 = ggml_new_tensor_2d(ictx.get(), GGML_TYPE_F32, K, 1);
    ggml_tensor * g1 = ggml_new_tensor_1d(ictx.get(), GGML_TYPE_F32, K);
    ggml_backend_buffer_ptr ibuf(ggml_backend_alloc_ctx_tensors(ictx.get(), cpu));
    NANO_CHECK(ibuf != nullptr);

    ggml_tensor * r0  = ggml_rms_norm(gctx.get(), x0, 1e-5f);
    ggml_tensor * n0  = ggml_mul(gctx.get(), r0, g0);
    ggml_tensor * r1  = ggml_rms_norm(gctx.get(), x1, 1e-5f);
    ggml_tensor * n1  = ggml_mul(gctx.get(), r1, g1);
    ggml_tensor * y0  = ggml_mul_mat(gctx.get(), w0, n0);
    ggml_tensor * y1  = ggml_mul_mat(gctx.get(), w1, n1);
    ggml_tensor * out = ggml_concat(gctx.get(), y0, y1, 0);

    ggml_cgraph * cg = ggml_new_graph_custom(gctx.get(), 32, false);
    ggml_build_forward_expand(cg, n0);
    ggml_build_forward_expand(cg, n1);
    ggml_build_forward_expand(cg, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    NANO_CHECK(galloc != nullptr);
    if (galloc) {
        NANO_CHECK(ggml_gallocr_alloc_graph(galloc, cg));
        // Confirm exact NORMQ node ordering and legal gallocr storage reuse (y1 overlaps n0).
        NANO_CHECK(ggml_graph_n_nodes(cg) == 7);
        NANO_CHECK(ggml_graph_node(cg, 0) == r0 && ggml_graph_node(cg, 1) == n0);
        NANO_CHECK(ggml_graph_node(cg, 2) == r1 && ggml_graph_node(cg, 3) == n1);
        NANO_CHECK(ggml_graph_node(cg, 4) == y0 && ggml_graph_node(cg, 5) == y1 && ggml_graph_node(cg, 6) == out);
        NANO_CHECK(tensor_ranges_overlap(y1, n0) || tensor_ranges_overlap(y0, n1));
        ggml_gallocr_free(galloc);
    }

    ggml_backend_free(cpu);
}

// SHOULD-FIX 2: verify the lock-free [lo, hi) envelope invariant used by ggml_cuda_q8p_classify
// so non-planar compute buffers outside the Q8P weight span skip mutex acquisition while every
// live entry (including views whose root is inside the span) is always covered across inserts/erases.
static void test_q8p_envelope_invariants() {
    std::map<uintptr_t, size_t> reg;
    uintptr_t lo = 0;
    uintptr_t hi = 0;

    auto update_bounds = [&]() {
        if (reg.empty()) {
            hi = 0;
            lo = 0;
            return;
        }
        lo = reg.begin()->first;
        hi = 0;
        for (const auto & kv : reg) {
            const uintptr_t end = kv.first + kv.second;
            if (end > hi) {
                hi = end;
            }
        }
    };
    auto maybe_in_range = [&](uintptr_t ptr) -> bool {
        return ptr != 0 && hi != 0 && ptr >= lo && ptr < hi;
    };

    // Empty registry: never hits.
    NANO_CHECK(!maybe_in_range(0x10000));

    // Insert middle range [0x20000, 0x24000).
    reg[0x20000] = 0x4000;
    update_bounds();
    NANO_CHECK(!maybe_in_range(0x1FFFF));
    NANO_CHECK( maybe_in_range(0x20000));
    NANO_CHECK( maybe_in_range(0x20110)); // +272 B incompatible view inside planar range
    NANO_CHECK( maybe_in_range(0x23FFF));
    NANO_CHECK(!maybe_in_range(0x24000));
    NANO_CHECK(!maybe_in_range(0x80000)); // compute buffer above weight allocation skips lock

    // Expand downward [0x10000, 0x12000) and upward [0x40000, 0x48000).
    reg[0x10000] = 0x2000;
    update_bounds();
    NANO_CHECK(lo == 0x10000 && hi == 0x24000);
    NANO_CHECK(maybe_in_range(0x10000) && maybe_in_range(0x20000));
    reg[0x40000] = 0x8000;
    update_bounds();
    NANO_CHECK(lo == 0x10000 && hi == 0x48000);
    NANO_CHECK(!maybe_in_range(0x0FFFF) && !maybe_in_range(0x48000));

    // Erase lower and upper entries: remaining middle entry stays covered.
    reg.erase(0x10000);
    update_bounds();
    NANO_CHECK(lo == 0x20000 && hi == 0x48000);
    NANO_CHECK(!maybe_in_range(0x10000) && maybe_in_range(0x20000) && maybe_in_range(0x47FFF));
    reg.erase(0x40000);
    update_bounds();
    NANO_CHECK(lo == 0x20000 && hi == 0x24000);
    NANO_CHECK(maybe_in_range(0x20000) && !maybe_in_range(0x40000));

    // Erase last entry: returns to empty (0 locks).
    reg.erase(0x20000);
    update_bounds();
    NANO_CHECK(lo == 0 && hi == 0 && !maybe_in_range(0x20000));
}

// BLOCKER 3: verify shared backend env parsing, A+Q8P rejection, legacy key identity when A is off,
// and cross-process-style server_prompt_disk_tier isolation with no numerics probe.
static std::string build_mock_prompt_cache_key(const ggml_nano_q8mv_env_inputs & in) {
    std::string k = "model=nano-q8dense;ctx=4096;kv=sjkvarn44;";
    auto add = [&](const char * name, const char * val) {
        k += name;
        k += "=";
        k += val;
        k += ";";
    };
    const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
    if (st.active) {
        add("LLAMA_NANO_Q8MV", "1");
        if (st.splitk) {
            add("LLAMA_NANO_Q8MV_SPLITK", "1");
        }
        char eff_buf[192];
        if (ggml_nano_q8mv_format_eff_key(&st, eff_buf, sizeof(eff_buf)) > 0) {
            add("nano_q8mv_eff", eff_buf);
        }
    }
    return k;
}

static void test_env_and_prompt_cache_isolation() {
    ggml_nano_q8mv_env_inputs base{};
    const std::string legacy_key = build_mock_prompt_cache_key(base);

    // Flag-off variants preserve the legacy key byte-for-byte.
    for (const char * off_val : { (const char *) nullptr, "", "   ", "0", "false", "FALSE", "off", "NO" }) {
        ggml_nano_q8mv_env_inputs in{};
        in.nano_q8mv = off_val;
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(!st.active);
        NANO_CHECK(build_mock_prompt_cache_key(in) == legacy_key);
    }

    // Simultaneous LLAMA_NANO_Q8MV=1 + GGML_CUDA_Q8P=1 is rejected and preserves legacy key.
    {
        ggml_nano_q8mv_env_inputs in{};
        in.nano_q8mv = "1";
        in.q8p       = "1";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(st.requested && st.q8p_blocked && !st.active);
        NANO_CHECK(!ggml_nano_q8mv_active_from_env("1", "1"));
        NANO_CHECK( ggml_nano_q8mv_active_from_env("1", "0"));
        NANO_CHECK( ggml_nano_q8mv_active_from_env("1", ""));
        NANO_CHECK( ggml_nano_q8mv_active_from_env("1", nullptr));
        NANO_CHECK(build_mock_prompt_cache_key(in) == legacy_key);
    }

    // Active A default key vs routing/empty-string/NK/Q8A16_MAXT/GRAPH_OPT overrides.
    ggml_nano_q8mv_env_inputs a_def{};
    a_def.nano_q8mv = "1";
    const std::string key_a_def = build_mock_prompt_cache_key(a_def);
    NANO_CHECK(key_a_def != legacy_key);

    // Equivalent "true" / " 1 " / "0" explicit defaults normalize to identical active key.
    {
        ggml_nano_q8mv_env_inputs a_eq{};
        a_eq.nano_q8mv = " true ";
        a_eq.q8p       = "0";
        a_eq.nk_min_rows = "16385";
        a_eq.q8a16_maxt  = "8";
        NANO_CHECK(build_mock_prompt_cache_key(a_eq) == key_a_def);
    }

    // Empty strings match backend inkglue.cuh / q8a16.cu semantics (!e || atoi(e) != 0 -> "" is OFF).
    {
        ggml_nano_q8mv_env_inputs in = a_def;
        in.q8a16 = "";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(!st.q8a16_on && st.q8a16_maxt == 0);
        NANO_CHECK(build_mock_prompt_cache_key(in) != key_a_def);
    }
    {
        ggml_nano_q8mv_env_inputs in = a_def;
        in.inkglue = "";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(!st.inkg_on && !st.mmg_eff && !st.nq_eff);
        NANO_CHECK(build_mock_prompt_cache_key(in) != key_a_def);
    }
    {
        ggml_nano_q8mv_env_inputs in = a_def;
        in.inkglue_normq = "";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(st.inkg_on && st.mmg_eff && !st.nq_eff);
        NANO_CHECK(build_mock_prompt_cache_key(in) != key_a_def);
    }

    // NK layout/threshold changes, Q8A16_MAXT changes, SPLITK, and concurrent-event GRAPH_OPT veto
    // must all yield distinct keys.
    ggml_nano_q8mv_env_inputs in_nk_min = a_def;   in_nk_min.nk_min_rows = "3072";
    ggml_nano_q8mv_env_inputs in_nk_max = a_def;   in_nk_max.nk_max_rows = "65536";
    ggml_nano_q8mv_env_inputs in_nk_off = a_def;   in_nk_off.nk_dense_tc = "0";
    ggml_nano_q8mv_env_inputs in_nk_mt  = a_def;   in_nk_mt.nk_mint      = "1";
    ggml_nano_q8mv_env_inputs in_a16t   = a_def;   in_a16t.q8a16_maxt    = "1";
    ggml_nano_q8mv_env_inputs in_sk     = a_def;   in_sk.nano_q8mv_splitk = "1";
    ggml_nano_q8mv_env_inputs in_gopt   = a_def;   in_gopt.graph_opt     = "1";
    ggml_nano_q8mv_env_inputs in_gopt_ng = in_gopt; in_gopt_ng.disable_graphs = "1";

    const ggml_nano_q8mv_effective_state st_gopt    = ggml_nano_q8mv_eval_env(&in_gopt);
    const ggml_nano_q8mv_effective_state st_gopt_ng = ggml_nano_q8mv_eval_env(&in_gopt_ng);
    NANO_CHECK(st_gopt.gopt_eff && !st_gopt.inkg_on && !st_gopt.mmg_eff && !st_gopt.nq_eff);
    NANO_CHECK(!st_gopt_ng.gopt_eff && st_gopt_ng.inkg_on);

    const std::vector<std::string> distinct_keys = {
        legacy_key,
        build_mock_prompt_cache_key(in_nk_min),
        build_mock_prompt_cache_key(in_nk_max),
        build_mock_prompt_cache_key(in_nk_off),
        build_mock_prompt_cache_key(in_nk_mt),
        build_mock_prompt_cache_key(in_a16t),
        build_mock_prompt_cache_key(in_sk),
        build_mock_prompt_cache_key(in_gopt),
    };
    for (const std::string & dk : distinct_keys) {
        NANO_CHECK(dk != key_a_def);
    }

    // Cross-process-style disk tier restoration with no numerics probe:
    // process 1 writes a prefix containing single-token updates under key_a_def;
    // fresh tier instances simulating separate processes must hit only on exact matching config.
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() /
        ("test-nano-q8mv-pc-" + std::to_string((unsigned long long)
#ifdef _WIN32
            0
#else
            getpid()
#endif
        ));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    auto mock_space = [](const std::string &, uint64_t & cap, uint64_t & avail) -> bool {
        cap   = 100ull * 1024ull * 1024ull * 1024ull;
        avail = 80ull  * 1024ull * 1024ull * 1024ull;
        return true;
    };

    const llama_tokens prompt_toks = { 1, 42, 100, 200, 300, 301, 302, 303 };
    const std::vector<uint8_t> payload = { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    {
        server_prompt_disk_tier writer;
        writer.space_fn = mock_space;
        std::string err;
        NANO_CHECK(writer.open(tmp_dir.string(), key_a_def, 64ull * 1024ull * 1024ull, err));
        NANO_CHECK(writer.write(prompt_toks, payload, {}, {}));
        NANO_CHECK(writer.n_match() == 1);
    }

    // Matching separate process restores exact payload bytes.
    {
        server_prompt_disk_tier reader_same;
        reader_same.space_fn = mock_space;
        std::string err;
        NANO_CHECK(reader_same.open(tmp_dir.string(), key_a_def, 64ull * 1024ull * 1024ull, err));
        NANO_CHECK(reader_same.n_match() == 1);
        server_prompt_disk_record rec;
        bool restored = false;
        for (auto it = reader_same.entries.begin(); it != reader_same.entries.end(); ++it) {
            if (it->match) {
                restored = reader_same.read(it, rec);
                break;
            }
        }
        NANO_CHECK(restored && rec.tokens == prompt_toks && rec.main == payload);
    }

    // Foreign processes (A off, A+Q8P rejected, NK_MIN_ROWS=3072, Q8A16="", INKGLUE="", GRAPH_OPT=1,
    // Q8A16_MAXT=1, SPLITK=1) must NEVER match or restore the A-on prefix entry.
    for (const std::string & foreign_key : distinct_keys) {
        server_prompt_disk_tier reader_foreign;
        reader_foreign.space_fn = mock_space;
        std::string err;
        NANO_CHECK(reader_foreign.open(tmp_dir.string(), foreign_key, 64ull * 1024ull * 1024ull, err));
        NANO_CHECK(reader_foreign.n_match() == 0);
    }

    fs::remove_all(tmp_dir, ec);
}

// BLOCKER 4: positive per-op permission for shared output head weights (insufficient alone;
// survives arbitrary LoRA / output-scale wrapper depth without any depth-limited skip walk).
static void test_shared_head_positive_permission() {
    ggml_init_params p = { ggml_tensor_overhead() * 128, nullptr, true };
    ggml_context_ptr ctx(ggml_init(p));
    NANO_CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    ggml_tensor * w_unmarked = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 4096);
    ggml_tensor * w_trunk    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 4096);
    ggml_tensor * w_head     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 4096);
    ggml_tensor * w_both     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 4096);
    ggml_set_nano_q8mv_weight(w_trunk);
    ggml_set_nano_q8mv_head_weight(w_head);
    ggml_set_nano_q8mv_weight(w_both);
    ggml_set_nano_q8mv_head_weight(w_both);

    ggml_tensor * w_head_view = ggml_view_2d(ctx.get(), w_head, 3072, 2048, w_head->nb[1], 0);
    ggml_tensor * x           = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3072, 1);

    ggml_tensor * mm_unmarked = ggml_mul_mat(ctx.get(), w_unmarked, x);
    ggml_tensor * mm_trunk    = ggml_mul_mat(ctx.get(), w_trunk, x);
    ggml_tensor * mm_head_no  = ggml_mul_mat(ctx.get(), w_head, x);
    ggml_tensor * mm_head_yes = ggml_mul_mat(ctx.get(), w_head, x);
    ggml_tensor * mm_both_no  = ggml_mul_mat(ctx.get(), w_both, x);
    ggml_tensor * mm_view_no  = ggml_mul_mat(ctx.get(), w_head_view, x);
    ggml_tensor * mm_view_yes = ggml_mul_mat(ctx.get(), w_head_view, x);
    ggml_set_nano_q8mv_allow(mm_head_yes);
    ggml_set_nano_q8mv_allow(mm_view_yes);

    NANO_CHECK(!ggml_nano_q8mv_op_allowed(w_unmarked, mm_unmarked));
    NANO_CHECK( ggml_nano_q8mv_op_allowed(w_trunk,    mm_trunk));
    NANO_CHECK( ggml_nano_q8mv_op_allowed(w_trunk,    nullptr));
    // Shared head marker alone is insufficient (even if WEIGHT flag is also set or via a view).
    NANO_CHECK(!ggml_nano_q8mv_op_allowed(w_head,      nullptr));
    NANO_CHECK(!ggml_nano_q8mv_op_allowed(w_head,      mm_head_no));
    NANO_CHECK( ggml_nano_q8mv_op_allowed(w_head,      mm_head_yes));
    NANO_CHECK(!ggml_nano_q8mv_op_allowed(w_both,      mm_both_no));
    NANO_CHECK(!ggml_nano_q8mv_op_allowed(w_head_view, mm_view_no));
    NANO_CHECK( ggml_nano_q8mv_op_allowed(w_head_view, mm_view_yes));

    // Stamping ALLOW on a non-MUL_MAT node must be a no-op; wrapping mm_head_yes in scale + 24
    // LoRA ADD layers preserves ALLOW directly on mm_head_yes with zero wrapper-depth limit.
    ggml_tensor * wrapped = ggml_scale(ctx.get(), mm_head_yes, 0.5f);
    ggml_set_nano_q8mv_allow(wrapped);
    NANO_CHECK(!ggml_is_nano_q8mv_allow(wrapped));
    ggml_tensor * delta = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4096, 1);
    for (int d = 0; d < 24; ++d) {
        wrapped = ggml_add(ctx.get(), wrapped, delta);
    }
    NANO_CHECK(ggml_nano_q8mv_op_allowed(w_head, mm_head_yes));
    NANO_CHECK(!ggml_nano_q8mv_op_allowed(w_head, wrapped));
}

// SHOULD-FIX 1: compiled-architecture guard rejects sm_86 hardware running pre-Ampere PTX.
static void test_compiled_arch_guard() {
    // sm_86 GPU with pre-Ampere PTX (Turing 750 or no compatible arch -1) must be rejected.
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(860, 750, 32));
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(860, 700, 32));
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(860,  -1, 32));
    // Pre-Ampere GPU even with Ampere PTX must be rejected.
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(750, 750, 32));
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(750, 860, 32));
    // Valid Ampere/Ada/Hopper/Blackwell with Ampere+ compiled code pass.
    NANO_CHECK( ggml_nano_q8mv_arch_ok(800, 800, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(860, 800, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(860, 860, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(890, 860, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(900, 860, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(1200, 860, 32));
    // Non-32 warp size and non-NVIDIA CC offsets (MThreads 0x100000, AMD 0x1000000) rejected.
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(860, 860, 64));
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(0x100000 + 860, 860, 32));
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(0x1000000 + 0x90a, 860, 32));
}

// SHOULD-FIX 3: verify SM-derived small-M route expectations across GPU sizes.
static void test_sm_derived_route_expectations() {
    auto eq = [](const char * a, const char * b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    // M=1536, K=3072 takes cta_sk ONLY above 64 SMs (24*64 = 1536 is not strictly greater than 1536).
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(1536, 3072, 48, false), "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(1536, 3072, 64, false), "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(1536, 3072, 65, false), "nano_q8mv_cta_sk"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(1536, 3072, 82, false), "nano_q8mv_cta_sk"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(1536, 3072, 64, true),  "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(1536, 3072, 82, true),  "nano_q8mv_splitk"));
    // M=768, K=3072 boundary is at 32 SMs (24*32 = 768).
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(768,  3072, 32, false), "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(768,  3072, 33, false), "nano_q8mv_cta_sk"));
    // K=256 (nb=8 < 16) never takes cta_sk or splitk; K=768 (nb=24 < 32) never takes 2-pass splitk.
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(17,   256,  82, false), "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(17,   256,  82, true),  "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(257,  768,  82, false), "nano_q8mv_cta_sk"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(257,  768,  82, true),  "nano_q8mv_cta_sk"));
    // Huge-K 3072x12288 takes splitk only when splitk_on=true, else single.
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(3072, 12288, 82, false), "nano_q8mv_single"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(3072, 12288, 82, true),  "nano_q8mv_splitk"));
    // Tall output head > 65536 rows takes persistent.
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(66565, 3072, 82, false), "nano_q8mv_persistent"));
    NANO_CHECK(eq(ggml_nano_q8mv_expected_single_route(262144, 3072, 64, true), "nano_q8mv_persistent"));
}

// BLOCKER 5 / SHOULD-FIX 5 documentation guard: verify exact int8 activation quantization rounding
// difference vs Q8A16 FP32 activations (bit identity is ruled out by construction; same-file KLD is required).
static void test_activation_quant_non_bit_identity() {
    // 32-element activation block: x[0] = 1.0f, x[1] = 1/512, others 0; weight scale = 1, w[1] = 1, others 0.
    // Q8A16 (FP32 activation) yields 1/512 = 0.001953125; int8 activation quantization rounds 127/512 -> 0.
    const float x0 = 1.0f;
    const float x1 = 1.0f / 512.0f;
    const float m  = std::fmax(std::fabs(x0), std::fabs(x1));
    const float dx = m * (1.0f / 127.0f);
    const float inv_dx = 127.0f / m;
    const int   q1 = (int) std::nearbyintf(x1 * inv_dx);
    const float q8a16_dot = x1 * 1.0f;
    const float q8mv_dot  = (float) q1 * dx;
    NANO_CHECK(q1 == 0);
    NANO_CHECK(q8a16_dot == 0.001953125f);
    NANO_CHECK(q8mv_dot == 0.0f);
    NANO_CHECK(q8mv_dot != q8a16_dot);
}

// BLOCKER 1 (Astra round 5): exact planar Q8_0 view counterexample vs BF16_DET.
// Base K=3072, M=512 (>256 row BF16_DET repack exclusion) is repacked to planar Q8P;
// a contiguous K=3072, M=64 view at +272 B (16B-aligned, non-row-aligned) must classify as
// INCOMPAT and be rejected by BF16_DET modes 3/8/9 (using q8p_touches, not !q8p_is_planar),
// while a non-planar M=64 control remains eligible for BF16_DET modes 8/9.
static void test_blocker1_planar_q8p_bf16_det_counterexample() {
    ggml_init_params p = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context_ptr ctx(ggml_init(p));
    NANO_CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    const int64_t K         = 3072;
    const int64_t M_base    = 512;
    const int64_t M_view    = 64;
    const int64_t nb        = K / 32;
    const size_t  row_bytes = (size_t) nb * ggml_type_size(GGML_TYPE_Q8_0);
    const size_t  nbytes    = (size_t) M_base * row_bytes;
    const uintptr_t base_ptr = 0x100000000ull;

    ggml_tensor * w_base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, K, M_base);
    ggml_set_name(w_base, "blk.0.attn_k.weight");
    w_base->data = (void *) base_ptr;

    // Step 1: M=512 exceeds BF16_DET's 256-row limit, so BF16_DET repack exclusion does not protect w_base.
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(8, w_base, GGML_Q8P_GEOM_NONE));
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(9, w_base, GGML_Q8P_GEOM_NONE));
    NANO_CHECK(ggml_q8p_classify_matched_entry(w_base, true, false, base_ptr, nbytes, nb, row_bytes) == GGML_Q8P_GEOM_PLANAR);

    // Step 2: Contiguous K=3072, M=64 view at +272 B (8 * 34 B, 16B-aligned, partway into row 0).
    const size_t off272 = 8u * ggml_type_size(GGML_TYPE_Q8_0);
    NANO_CHECK(off272 == 272u && (off272 % 16u) == 0u && (off272 % row_bytes) != 0u);
    ggml_tensor * w_bad = ggml_view_2d(ctx.get(), w_base, K, M_view, row_bytes, off272);
    ggml_set_name(w_bad, "blk.0.ssm_alpha.weight"); // even a gated-scope name must be rejected
    w_bad->data = (void *) (base_ptr + off272);

    const ggml_q8p_geom_state st_bad = ggml_q8p_classify_matched_entry(
        w_bad, true, false, base_ptr, nbytes, nb, row_bytes);
    NANO_CHECK(st_bad == GGML_Q8P_GEOM_INCOMPAT);
    // Demonstrate why the old !is_planar predicate failed while the fixed touches-based predicate rejects it.
    NANO_CHECK(st_bad != GGML_Q8P_GEOM_PLANAR);
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(3, w_bad, st_bad));
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(8, w_bad, st_bad));
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(9, w_bad, st_bad));

    // Pointer-only alias (view_src == nullptr) at +272 B inside the planar base.
    ggml_tensor w_alias = *w_bad;
    w_alias.view_src  = nullptr;
    w_alias.view_offs = 0;
    const ggml_q8p_geom_state st_alias = ggml_q8p_classify_matched_entry(
        &w_alias, true, false, base_ptr, nbytes, nb, row_bytes);
    NANO_CHECK(st_alias == GGML_Q8P_GEOM_INCOMPAT);
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(8, &w_alias, st_alias));
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(9, &w_alias, st_alias));

    // Valid whole-row control view at +1 row (+3264 B): PLANAR, rejected by BF16_DET (stays on planar path).
    ggml_tensor * w_good = ggml_view_2d(ctx.get(), w_base, K, M_view, row_bytes, row_bytes);
    w_good->data = (void *) (base_ptr + row_bytes);
    const ggml_q8p_geom_state st_good = ggml_q8p_classify_matched_entry(
        w_good, true, false, base_ptr, nbytes, nb, row_bytes);
    NANO_CHECK(st_good == GGML_Q8P_GEOM_PLANAR);
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(8, w_good, st_good));
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(9, w_good, st_good));

    // Root-in-planar view whose data pointer fell outside the entry range -> INCOMPAT, rejected by BF16_DET.
    ggml_tensor * w_oob = ggml_view_2d(ctx.get(), w_base, K, M_view, row_bytes, 0);
    w_oob->data = (void *) (base_ptr + nbytes + 64u);
    const ggml_q8p_geom_state st_oob = ggml_q8p_classify_matched_entry(
        w_oob, false, true, 0, 0, 0, 0);
    NANO_CHECK(st_oob == GGML_Q8P_GEOM_INCOMPAT);
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(8, w_oob, st_oob));

    // Non-planar M=64 control outside planar registry -> NONE, accepted by BF16_DET modes 8/9 (and mode 3 if GDN gate).
    ggml_tensor * w_plain = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, K, M_view);
    ggml_set_name(w_plain, "blk.0.ffn_down.weight");
    w_plain->data = (void *) (base_ptr + nbytes + 0x100000ull);
    const ggml_q8p_geom_state st_plain = ggml_q8p_classify_matched_entry(
        w_plain, false, false, 0, 0, 0, 0);
    NANO_CHECK(st_plain == GGML_Q8P_GEOM_NONE);
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(0, w_plain, st_plain));
    NANO_CHECK(!ggml_bf16_det_q8_weight_allowed(3, w_plain, st_plain));
    NANO_CHECK( ggml_bf16_det_q8_weight_allowed(8, w_plain, st_plain));
    NANO_CHECK( ggml_bf16_det_q8_weight_allowed(9, w_plain, st_plain));
    ggml_set_name(w_plain, "blk.0.ssm_alpha.weight");
    NANO_CHECK( ggml_bf16_det_q8_weight_allowed(3, w_plain, st_plain));
}

// BLOCKER 2 (Astra round 5): generic linear ggml_can_fuse() fails on {MUL_MAT, MUL_MAT, GLU}
// because mu does not consume mg; the production matcher uses ggml_can_fuse_subgraph() with
// output {start + 2}, which accepts the branching GLU topology.
static void test_blocker2_glu_branching_subgraph_matcher() {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context_ptr ctx(ggml_init(p));
    NANO_CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    ggml_tensor * w_gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 64);
    ggml_tensor * w_up   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 64);
    ggml_tensor * x      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32,  3072, 1);
    ggml_tensor * mg     = ggml_mul_mat(ctx.get(), w_gate, x);
    ggml_tensor * mu     = ggml_mul_mat(ctx.get(), w_up,   x);
    ggml_tensor * glu    = ggml_swiglu_split(ctx.get(), mg, mu);

    ggml_cgraph * cg = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(cg, glu);

    int start = -1;
    for (int idx = 0; idx < ggml_graph_n_nodes(cg); ++idx) {
        if (ggml_graph_node(cg, idx)->op == GGML_OP_MUL_MAT) {
            start = idx;
            break;
        }
    }
    NANO_CHECK(start >= 0 && start + 2 < ggml_graph_n_nodes(cg));
    if (start < 0 || start + 2 >= ggml_graph_n_nodes(cg)) {
        return;
    }
    NANO_CHECK(ggml_graph_node(cg, start + 0) == mg);
    NANO_CHECK(ggml_graph_node(cg, start + 1) == mu);
    NANO_CHECK(ggml_graph_node(cg, start + 2) == glu);

    // Linear chain matcher rejects branching {MUL_MAT, MUL_MAT, GLU}; subgraph matcher accepts it.
    NANO_CHECK(!ggml_can_fuse(cg, start, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }));
    NANO_CHECK( ggml_can_fuse_subgraph(cg, start, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { start + 2 }));
}

int main() {
    ggml_backend_load_all();
    test_normq_gallocr_alias_repro();
    test_q8p_envelope_invariants();
    test_blocker1_planar_q8p_bf16_det_counterexample();
    test_blocker2_glu_branching_subgraph_matcher();
    test_env_and_prompt_cache_isolation();
    test_shared_head_positive_permission();
    test_compiled_arch_guard();
    test_sm_derived_route_expectations();
    test_activation_quant_non_bit_identity();

    if (g_fail > 0) {
        std::fprintf(stderr, "test-nano-q8mv-cpu: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::printf("test-nano-q8mv-cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
