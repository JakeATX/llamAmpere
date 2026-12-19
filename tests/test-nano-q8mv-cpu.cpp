// Pure-CPU unit & regression tests for NANO-CLIMB unit A (LLAMA_NANO_Q8MV).
// Runs without a GPU device unless --split-gpu is explicitly requested.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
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

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <cerrno>
#include <chrono>
#include <csignal>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#elif defined(__FreeBSD__)
#include <sys/sysctl.h>
#endif
#endif

static std::string g_self_exe_path;

static std::string resolve_self_executable(const char * argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto accept = [&](const fs::path & p) -> std::string {
        if (p.empty()) {
            return {};
        }
        const fs::path canon = fs::weakly_canonical(p, ec);
        const fs::path & chosen = (!ec && !canon.empty()) ? canon : p;
        ec.clear();
        if (fs::is_regular_file(chosen, ec)) {
            return chosen.string();
        }
        return {};
    };

#if defined(_WIN32)
    std::vector<char> buf(32768, '\0');
    const DWORD n = GetModuleFileNameA(nullptr, buf.data(), (DWORD) buf.size());
    if (n > 0 && n < buf.size()) {
        std::string s = accept(fs::path(std::string(buf.data(), (size_t) n)));
        if (!s.empty()) {
            return s;
        }
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::vector<char> buf((size_t) sz + 1, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::string s = accept(fs::path(buf.data()));
            if (!s.empty()) {
                return s;
            }
        }
    }
#elif defined(__FreeBSD__)
    int mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PATHNAME, -1 };
    size_t sz = 0;
    if (sysctl(mib, 4, nullptr, &sz, nullptr, 0) == 0 && sz > 0) {
        std::vector<char> buf(sz + 1, '\0');
        if (sysctl(mib, 4, buf.data(), &sz, nullptr, 0) == 0) {
            std::string s = accept(fs::path(buf.data()));
            if (!s.empty()) {
                return s;
            }
        }
    }
#elif defined(__linux__)
    std::vector<char> buf(4096, '\0');
    for (;;) {
        const ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size());
        if (n <= 0) {
            break;
        }
        if ((size_t) n < buf.size()) {
            std::string s = accept(fs::path(std::string(buf.data(), (size_t) n)));
            if (!s.empty()) {
                return s;
            }
            break;
        }
        if (buf.size() >= (1u << 20)) {
            break;
        }
        buf.resize(buf.size() * 2, '\0');
    }
#endif

    // Portable argv[0] / PATH fallback.
    if (argv0 != nullptr && argv0[0] != '\0') {
        const std::string a0(argv0);
        if (a0.find('/') != std::string::npos || a0.find('\\') != std::string::npos) {
            std::string s = accept(fs::path(a0));
            if (!s.empty()) {
                return s;
            }
        } else if (const char * path_env = getenv("PATH")) {
#ifdef _WIN32
            const char sep = ';';
#else
            const char sep = ':';
#endif
            const char * p = path_env;
            while (*p != '\0') {
                const char * next = std::strchr(p, sep);
                const std::string dir = next ? std::string(p, (size_t) (next - p)) : std::string(p);
                if (!dir.empty()) {
                    std::string s = accept(fs::path(dir) / a0);
                    if (!s.empty()) {
                        return s;
                    }
                }
                if (!next) {
                    break;
                }
                p = next + 1;
            }
        }
    }
    return {};
}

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

    // SHOULD-FIX 1: verify decoupled stage-2 reference graph using independent FP32 leaves
    // contains ONLY the 2 MUL_MATs and CONCAT (3 nodes, zero norm producers), unlike feeding
    // n0/n1 directly which recursively re-pulls their RMS_NORM+MUL producers (7 nodes).
    {
        ggml_init_params s2p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
        ggml_context_ptr s2ctx(ggml_init(s2p));
        NANO_CHECK(s2ctx != nullptr);
        ggml_tensor * ln0  = ggml_new_tensor_2d(s2ctx.get(), GGML_TYPE_F32, K, 1);
        ggml_tensor * ln1  = ggml_new_tensor_2d(s2ctx.get(), GGML_TYPE_F32, K, 1);
        ggml_tensor * ry0  = ggml_mul_mat(s2ctx.get(), w0, ln0);
        ggml_tensor * ry1  = ggml_mul_mat(s2ctx.get(), w1, ln1);
        ggml_tensor * rout = ggml_concat(s2ctx.get(), ry0, ry1, 0);
        ggml_cgraph * cg2  = ggml_new_graph_custom(s2ctx.get(), 16, false);
        ggml_build_forward_expand(cg2, rout);
        NANO_CHECK(ggml_graph_n_nodes(cg2) == 3);
        NANO_CHECK(ggml_graph_node(cg2, 0) == ry0 && ggml_graph_node(cg2, 1) == ry1 && ggml_graph_node(cg2, 2) == rout);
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
    // Addresses in gaps inside [lo, hi) conservatively hit the envelope and acquire g_q8p_mu
    // (counted via q8p_classify_locks); only addresses outside [lo, hi) skip the lock.
    NANO_CHECK(maybe_in_range(0x18000));
    NANO_CHECK(maybe_in_range(0x30000));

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

// BLOCKER 3: verify shared backend env parsing (preserving independent switches under GRAPH_OPT=1),
// BF16_DET / INKGLUE_DEPS / physical ubatch width / device routing in the REAL production server
// prompt-cache key builders, legacy inactive key byte identity, and real cross-process disk-tier
// restarts via fork()+execv() with LLAMA_PROMPT_CACHE_NUMERICS_PROBE=0.
static std::string build_eff_key_str(const ggml_nano_q8mv_env_inputs & in) {
    const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
    char eff_buf[768];
    const int n = ggml_nano_q8mv_format_eff_key(&st, eff_buf, sizeof(eff_buf));
    if (n <= 0) {
        return {};
    }
    NANO_CHECK(n < (int) sizeof(eff_buf));
    return std::string(eff_buf);
}

static std::string build_real_server_cache_key(
        const common_params & params,
        int32_t n_ubatch_tgt,
        int32_t n_batch_tgt,
        int32_t n_ubatch_dft,
        const std::string & device_sig,
        const std::string & placement_sig = "",
        bool nano_key_only = false) {
    std::string k = "fmt=llamampere-prompt-cache;model=nano-q8dense;ctx=4096;kv=sjkvarn44;";
    if (!nano_key_only) {
        k += server_prompt_cache_routing_key(params.moe_cache);
    }
    k += server_prompt_cache_nano_q8mv_key(
        params, n_ubatch_tgt, n_batch_tgt, n_ubatch_dft,
        nullptr, nullptr, device_sig, placement_sig);
    return k;
}

static int run_prompt_cache_child() {
    const char * role   = getenv("NANO_Q8MV_PC_CHILD_ROLE");
    const char * dir    = getenv("NANO_Q8MV_PC_CHILD_DIR");
    const char * ub_s   = getenv("NANO_Q8MV_PC_CHILD_UB");
    const char * dev    = getenv("NANO_Q8MV_PC_CHILD_DEV");
    const char * ngl    = getenv("NANO_Q8MV_PC_CHILD_NGL");
    const char * exp    = getenv("NANO_Q8MV_PC_CHILD_EXPECT");
    const char * ts_s   = getenv("NANO_Q8MV_PC_CHILD_TSPLIT");
    const char * ot_s   = getenv("NANO_Q8MV_PC_CHILD_OT");
    const char * pl_s   = getenv("NANO_Q8MV_PC_CHILD_PLACE");
    if (!role || !dir) {
        return 2;
    }
    // Verify numerics probe is explicitly disabled as required by Gate 7.
    const char * np = getenv("LLAMA_PROMPT_CACHE_NUMERICS_PROBE");
    if (!np || std::strcmp(np, "0") != 0) {
        std::fprintf(stderr, "pc_child: LLAMA_PROMPT_CACHE_NUMERICS_PROBE != 0\n");
        return 3;
    }
    common_params params;
    params.n_ubatch     = ub_s ? std::atoi(ub_s) : 1;
    params.n_batch      = std::max<int32_t>(params.n_ubatch, 512);
    params.n_gpu_layers = ngl ? std::atoi(ngl) : 99;
    if (ts_s && ts_s[0] != '\0') {
        int idx = 0;
        const char * p = ts_s;
        while (*p != '\0' && idx < 128) {
            char * end = nullptr;
            params.tensor_split[idx++] = std::strtof(p, &end);
            if (end == p) {
                break;
            }
            p = end;
            if (*p == ',') {
                ++p;
            }
        }
    }
    if (ot_s && ot_s[0] != '\0') {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        params.tensor_buft_overrides.push_back({ ot_s, cpu_buft });
        params.tensor_buft_overrides.push_back({ nullptr, nullptr });
    }
    const std::string dev_sig = dev ? std::string(dev) : std::string("CUDA0(cc=860,comp=860,sm=82,ws=32,ok=1,cg=1)");
    const std::string place_sig = pl_s ? std::string(pl_s) : std::string();
    const char * key_only_s = getenv("NANO_Q8MV_PC_CHILD_KEY_ONLY");
    const bool nano_key_only = key_only_s != nullptr && std::strcmp(key_only_s, "1") == 0;
    const std::string key = build_real_server_cache_key(
        params, params.n_ubatch, params.n_batch, 0, dev_sig, place_sig, nano_key_only);

    auto mock_space = [](const std::string &, uint64_t & cap, uint64_t & avail) -> bool {
        cap   = 100ull * 1024ull * 1024ull * 1024ull;
        avail = 80ull  * 1024ull * 1024ull * 1024ull;
        return true;
    };
    const llama_tokens prompt_toks = { 1, 42, 100, 200, 300, 301, 302, 303 };
    const std::vector<uint8_t> payload = { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };

    server_prompt_disk_tier tier;
    tier.space_fn = mock_space;
    std::string err;
    if (!tier.open(dir, key, 64ull * 1024ull * 1024ull, err)) {
        std::fprintf(stderr, "pc_child: open failed: %s\n", err.c_str());
        return 4;
    }
    if (std::strcmp(role, "write") == 0) {
        if (!tier.write(prompt_toks, payload, {}, {}) || tier.n_match() != 1) {
            std::fprintf(stderr, "pc_child: write failed\n");
            return 5;
        }
        return 0;
    }
    const bool expect_hit = (exp != nullptr && std::strcmp(exp, "hit") == 0);
    const size_t n_match = tier.n_match();
    if (expect_hit) {
        if (n_match != 1) {
            std::fprintf(stderr, "pc_child: expected HIT, got %zu matches (key=%s)\n", n_match, key.c_str());
            return 6;
        }
        server_prompt_disk_record rec;
        bool restored = false;
        for (auto it = tier.entries.begin(); it != tier.entries.end(); ++it) {
            if (it->match) {
                restored = tier.read(it, rec);
                break;
            }
        }
        if (!restored || rec.tokens != prompt_toks || rec.main != payload) {
            std::fprintf(stderr, "pc_child: restore payload mismatch\n");
            return 7;
        }
        return 0;
    }
    if (n_match != 0) {
        std::fprintf(stderr, "pc_child: expected MISS, got %zu matches (key=%s)\n", n_match, key.c_str());
        return 8;
    }
    return 0;
}

static void test_env_and_prompt_cache_isolation() {
    ggml_nano_q8mv_env_inputs base{};
    NANO_CHECK(build_eff_key_str(base).empty());

    // Flag-off variants emit zero effective key bytes.
    for (const char * off_val : { (const char *) nullptr, "", "   ", "0", "false", "FALSE", "off", "NO" }) {
        ggml_nano_q8mv_env_inputs in{};
        in.nano_q8mv = off_val;
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(!st.active);
        NANO_CHECK(build_eff_key_str(in).empty());
    }

    // Simultaneous LLAMA_NANO_Q8MV=1 + GGML_CUDA_Q8P=1 is rejected and emits zero active key bytes.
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
        NANO_CHECK(build_eff_key_str(in).empty());
    }

    // Active A default key vs independent switches.
    ggml_nano_q8mv_env_inputs a_def{};
    a_def.nano_q8mv = "1";
    const std::string eff_a_def = build_eff_key_str(a_def);
    NANO_CHECK(!eff_a_def.empty());

    // Equivalent "true" / "0" explicit defaults normalize to identical effective state.
    {
        ggml_nano_q8mv_env_inputs a_eq{};
        a_eq.nano_q8mv    = " true ";
        a_eq.q8p          = "0";
        a_eq.nk_min_rows  = "16385";
        a_eq.q8a16_maxt   = "8";
        a_eq.bf16_det     = "off";
        NANO_CHECK(build_eff_key_str(a_eq) == eff_a_def);
    }

    // Empty strings match backend inkglue.cuh / q8a16.cu semantics (!e || atoi(e) != 0 -> "" is OFF).
    {
        ggml_nano_q8mv_env_inputs in = a_def;
        in.q8a16 = "";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(!st.q8a16_on && st.q8a16_maxt == 0);
        NANO_CHECK(build_eff_key_str(in) != eff_a_def);
    }
    {
        ggml_nano_q8mv_env_inputs in = a_def;
        in.inkglue = "";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(!st.inkg_on && !st.mmg_eff && !st.nq_eff && !st.inkg_deps);
        NANO_CHECK(build_eff_key_str(in) != eff_a_def);
    }
    {
        ggml_nano_q8mv_env_inputs in = a_def;
        in.inkglue_normq = "";
        const ggml_nano_q8mv_effective_state st = ggml_nano_q8mv_eval_env(&in);
        NANO_CHECK(st.inkg_on && st.mmg_eff && !st.nq_eff && st.inkg_deps);
        NANO_CHECK(build_eff_key_str(in) != eff_a_def);
    }

    // BLOCKER 3 Case 1: GRAPH_OPT=1 MUST NOT collapse independent INKGLUE / MMG / NORMQ / DEPS switches
    // because graph_optimize can return without concurrent_events (e.g. borrowed scratch, GDN state_dst,
    // or linear subgraphs).
    {
        ggml_nano_q8mv_env_inputs g1_nq1 = a_def;
        g1_nq1.graph_opt = "1";
        ggml_nano_q8mv_env_inputs g1_nq0 = g1_nq1;
        g1_nq0.inkglue_normq = "0";
        ggml_nano_q8mv_env_inputs g1_mmg0 = g1_nq1;
        g1_mmg0.inkglue_mmg = "0";
        ggml_nano_q8mv_env_inputs g1_ink0 = g1_nq1;
        g1_ink0.inkglue = "0";
        ggml_nano_q8mv_env_inputs g1_deps0 = g1_nq1;
        g1_deps0.inkglue_deps = "0";
        ggml_nano_q8mv_env_inputs g1_ng1 = g1_nq1;
        g1_ng1.disable_graphs = "1";

        const ggml_nano_q8mv_effective_state st_g1 = ggml_nano_q8mv_eval_env(&g1_nq1);
        NANO_CHECK(st_g1.gopt_eff && st_g1.inkg_on && st_g1.mmg_eff && st_g1.nq_eff && st_g1.inkg_deps);
        const std::string k_g1 = build_eff_key_str(g1_nq1);
        NANO_CHECK(k_g1 != eff_a_def);
        NANO_CHECK(build_eff_key_str(g1_nq0)   != k_g1);
        NANO_CHECK(build_eff_key_str(g1_mmg0)  != k_g1);
        NANO_CHECK(build_eff_key_str(g1_ink0)  != k_g1);
        NANO_CHECK(build_eff_key_str(g1_deps0) != k_g1);
        NANO_CHECK(build_eff_key_str(g1_ng1)   != k_g1);
    }

    // BLOCKER 3 Case 3: Competing arithmetic routes (BF16_DET mode & MIN_N, INKGLUE_DEPS, RMS_NORM_VEC,
    // Q8TC, Q8A16_MAXT, NK thresholds) must all produce distinct effective keys.
    {
        ggml_nano_q8mv_env_inputs in_bdet8  = a_def; in_bdet8.bf16_det       = "8";
        ggml_nano_q8mv_env_inputs in_bdet81 = in_bdet8; in_bdet81.bf16_det_min_n = "1";
        ggml_nano_q8mv_env_inputs in_bdet91 = a_def; in_bdet91.bf16_det = "9"; in_bdet91.bf16_det_min_n = "1";
        ggml_nano_q8mv_env_inputs in_bdet3  = a_def; in_bdet3.bf16_det       = "on";
        ggml_nano_q8mv_env_inputs in_deps0  = a_def; in_deps0.inkglue_deps   = "0";
        ggml_nano_q8mv_env_inputs in_rmsv1  = a_def; in_rmsv1.rms_norm_vec   = "1";
        ggml_nano_q8mv_env_inputs in_q8tc2  = a_def; in_q8tc2.q8tc           = "2";
        ggml_nano_q8mv_env_inputs in_nk_min = a_def; in_nk_min.nk_min_rows   = "3072";
        ggml_nano_q8mv_env_inputs in_nk_max = a_def; in_nk_max.nk_max_rows   = "65536";
        ggml_nano_q8mv_env_inputs in_nk_off = a_def; in_nk_off.nk_dense_tc   = "0";
        ggml_nano_q8mv_env_inputs in_nk_mt  = a_def; in_nk_mt.nk_mint        = "1";
        ggml_nano_q8mv_env_inputs in_a16t   = a_def; in_a16t.q8a16_maxt      = "1";

        NANO_CHECK(ggml_nano_q8mv_eval_env(&in_bdet8).bf16_det_mode  == 8);
        NANO_CHECK(ggml_nano_q8mv_eval_env(&in_bdet8).bf16_det_min_n == 9);
        NANO_CHECK(ggml_nano_q8mv_eval_env(&in_bdet81).bf16_det_min_n == 1);
        NANO_CHECK(ggml_nano_q8mv_eval_env(&in_bdet3).bf16_det_mode  == 3);

        const std::vector<std::string> distinct_eff = {
            build_eff_key_str(in_bdet8),
            build_eff_key_str(in_bdet81),
            build_eff_key_str(in_bdet91),
            build_eff_key_str(in_bdet3),
            build_eff_key_str(in_deps0),
            build_eff_key_str(in_rmsv1),
            build_eff_key_str(in_q8tc2),
            build_eff_key_str(in_nk_min),
            build_eff_key_str(in_nk_max),
            build_eff_key_str(in_nk_off),
            build_eff_key_str(in_nk_mt),
            build_eff_key_str(in_a16t),
        };
        for (const std::string & dk : distinct_eff) {
            NANO_CHECK(dk != eff_a_def);
        }
        NANO_CHECK(build_eff_key_str(in_bdet81) != build_eff_key_str(in_bdet8));
        NANO_CHECK(build_eff_key_str(in_bdet81) != build_eff_key_str(in_bdet91));
    }

    // Q8TC per-tensor / independent-accumulator selectors (GGML_CUDA_Q8TC_M1, GGML_CUDA_Q8TC_IA,
    // SK/DB/MU/W32/FUSEWO) and NK head path / WSTABLE / Q8A16_MOE / INKGLUE_V selectors must all
    // distinguish active effective keys without colliding.
    {
        ggml_nano_q8mv_env_inputs q8tc_base = a_def;
        q8tc_base.q8tc      = "2";
        q8tc_base.q8tc_mint = "4";
        q8tc_base.q8tc_m1   = "0";
        const std::string k_q8tc_0 = build_eff_key_str(q8tc_base);

        // "0" and unset/empty parse 0 valid selectors -> identical; "q" and "g" and "q0-10" differ.
        ggml_nano_q8mv_env_inputs q8tc_unset = q8tc_base; q8tc_unset.q8tc_m1 = nullptr;
        ggml_nano_q8mv_env_inputs q8tc_m1_q  = q8tc_base; q8tc_m1_q.q8tc_m1  = "q";
        ggml_nano_q8mv_env_inputs q8tc_m1_g  = q8tc_base; q8tc_m1_g.q8tc_m1  = "g";
        ggml_nano_q8mv_env_inputs q8tc_m1_gq = q8tc_base; q8tc_m1_gq.q8tc_m1 = "g,q";
        ggml_nano_q8mv_env_inputs q8tc_m1_qg = q8tc_base; q8tc_m1_qg.q8tc_m1 = "q, g";
        ggml_nano_q8mv_env_inputs q8tc_m1_r0 = q8tc_base; q8tc_m1_r0.q8tc_m1 = "q0-10";
        ggml_nano_q8mv_env_inputs q8tc_m1_r1 = q8tc_base; q8tc_m1_r1.q8tc_m1 = "q0-11";
        ggml_nano_q8mv_env_inputs q8tc_ia    = q8tc_base; q8tc_ia.q8tc_ia    = "1";
        ggml_nano_q8mv_env_inputs q8tc_sk    = q8tc_base; q8tc_sk.q8tc_sk    = "1";
        ggml_nano_q8mv_env_inputs q8tc_db    = q8tc_base; q8tc_db.q8tc_db    = "1";
        ggml_nano_q8mv_env_inputs q8tc_dbia  = q8tc_db;   q8tc_dbia.q8tc_ia  = "1"; q8tc_dbia.q8tc_db_ia = "1";
        ggml_nano_q8mv_env_inputs q8tc_mu    = q8tc_base; q8tc_mu.q8tc_mu    = "1";
        ggml_nano_q8mv_env_inputs q8tc_w32   = q8tc_base; q8tc_w32.q8tc_w32  = "1";
        ggml_nano_q8mv_env_inputs q8tc_fwo   = q8tc_base; q8tc_fwo.q8tc_fusewo = "1";
        ggml_nano_q8mv_env_inputs nk_tc      = a_def;     nk_tc.nk_head_path = "tc";
        ggml_nano_q8mv_env_inputs nk_grid    = a_def;     nk_grid.nk_head_path = "grid";
        ggml_nano_q8mv_env_inputs wst_1      = a_def;     wst_1.wstable      = "0x101";
        ggml_nano_q8mv_env_inputs a16_moe    = a_def;     a16_moe.q8a16_moe  = "1";
        ggml_nano_q8mv_env_inputs mmgv0      = a_def;     mmgv0.inkglue_mmgv = "0";
        ggml_nano_q8mv_env_inputs nqv0       = a_def;     nqv0.inkglue_normqv = "0";

        NANO_CHECK(build_eff_key_str(q8tc_unset) == k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_m1_q)  != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_m1_g)  != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_m1_q)  != build_eff_key_str(q8tc_m1_g));
        NANO_CHECK(build_eff_key_str(q8tc_m1_gq) == build_eff_key_str(q8tc_m1_qg));
        NANO_CHECK(build_eff_key_str(q8tc_m1_r0) != build_eff_key_str(q8tc_m1_r1));
        NANO_CHECK(build_eff_key_str(q8tc_ia)    != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_sk)    != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_db)    != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_dbia)  != build_eff_key_str(q8tc_db));
        NANO_CHECK(build_eff_key_str(q8tc_mu)    != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_w32)   != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(q8tc_fwo)   != k_q8tc_0);
        NANO_CHECK(build_eff_key_str(nk_tc)      != eff_a_def);
        NANO_CHECK(build_eff_key_str(nk_grid)    != eff_a_def);
        NANO_CHECK(build_eff_key_str(nk_tc)      != build_eff_key_str(nk_grid));
        NANO_CHECK(build_eff_key_str(wst_1)      != eff_a_def);
        NANO_CHECK(build_eff_key_str(a16_moe)    != eff_a_def);
        NANO_CHECK(build_eff_key_str(mmgv0)      != eff_a_def);
        NANO_CHECK(build_eff_key_str(nqv0)       != eff_a_def);

        // GGML_CUDA_Q8TC_M1 is ignored when GGML_CUDA_Q8TC=1, but raw GGML_CUDA_Q8TC_IA MUST NOT
        // be dropped in mode 1 because raw Q8TC_IA disables Q8TC split-K (q8tc-sk.cu:92) and
        // Q8TC-W32 (q8tc.cu:248) even when Q8TC=1.
        ggml_nano_q8mv_env_inputs q8tc1_a  = a_def;   q8tc1_a.q8tc  = "1";
        ggml_nano_q8mv_env_inputs q8tc1_m1 = q8tc1_a; q8tc1_m1.q8tc_m1 = "q";
        NANO_CHECK(build_eff_key_str(q8tc1_a) == build_eff_key_str(q8tc1_m1));

        // P1-1 counterexample: N=4, Q8A16=1 Q8TC=1 Q8TC_MINT=4 Q8TC_SK=1 Q8TC_DB=0 Q8TC_PIPE=0,
        // toggle Q8TC_IA=0/1 -> Split-K vs ordinary Q8TC on 4096x3072 must produce distinct keys.
        ggml_nano_q8mv_env_inputs sk_ia0 = a_def;
        sk_ia0.q8p       = "0";
        sk_ia0.q8a16     = "1";
        sk_ia0.q8tc      = "1";
        sk_ia0.q8tc_mint = "4";
        sk_ia0.q8tc_sk   = "1";
        sk_ia0.q8tc_db   = "0";
        sk_ia0.q8tc_pipe = "0";
        sk_ia0.q8tc_ia   = "0";
        ggml_nano_q8mv_env_inputs sk_ia1 = sk_ia0;
        sk_ia1.q8tc_ia   = "1";
        const ggml_nano_q8mv_effective_state st_sk0 = ggml_nano_q8mv_eval_env(&sk_ia0);
        const ggml_nano_q8mv_effective_state st_sk1 = ggml_nano_q8mv_eval_env(&sk_ia1);
        NANO_CHECK(ggml_nano_q8mv_q8tc_sk_splits(&st_sk0, 4, 4096, 3072, 82) == 2);
        NANO_CHECK(ggml_nano_q8mv_q8tc_sk_splits(&st_sk0, 4, 4096, 3072, 84) == 2);
        NANO_CHECK(ggml_nano_q8mv_q8tc_sk_splits(&st_sk1, 4, 4096, 3072, 82) == 0);
        NANO_CHECK(ggml_nano_q8mv_q8tc_sk_splits(&st_sk1, 4, 4096, 3072, 84) == 0);
        NANO_CHECK(build_eff_key_str(sk_ia0) != build_eff_key_str(sk_ia1));

        // P1-2 counterexample 2: Q8A16=0 MUST NOT erase Q8TC selectors because wide Q8TC-W32
        // and Q8TC-MU remain independently available at width 16.
        ggml_nano_q8mv_env_inputs w32_off = a_def;
        w32_off.q8p = "0"; w32_off.q8a16 = "0"; w32_off.q8tc = "2"; w32_off.q8tc_mint = "4";
        w32_off.q8tc_mu = "0"; w32_off.q8tc_ia = "0"; w32_off.q8tc_pipe = "0"; w32_off.wstable = "0";
        w32_off.q8tc_w32 = "0";
        ggml_nano_q8mv_env_inputs w32_on = w32_off;
        w32_on.q8tc_w32 = "1";
        const ggml_nano_q8mv_effective_state st_w32_off = ggml_nano_q8mv_eval_env(&w32_off);
        const ggml_nano_q8mv_effective_state st_w32_on  = ggml_nano_q8mv_eval_env(&w32_on);
        NANO_CHECK(!ggml_nano_q8mv_q8tc_w32_takes(&st_w32_off, 16));
        NANO_CHECK( ggml_nano_q8mv_q8tc_w32_takes(&st_w32_on,  16));
        NANO_CHECK(build_eff_key_str(w32_off) != build_eff_key_str(w32_on));

        // P1-2 counterexample 3: MU_GROUPS and MU_GROUPS_DRAFT at width 16 (MMQ vs two 8-col groups).
        ggml_nano_q8mv_env_inputs mug0 = a_def;
        mug0.q8p = "0"; mug0.q8a16 = "1"; mug0.q8tc = "0"; mug0.wstable = "0"; mug0.mu_groups = "0";
        ggml_nano_q8mv_env_inputs mug2 = mug0; mug2.mu_groups = "2";
        ggml_nano_q8mv_env_inputs mugd2 = mug0; mugd2.mu_groups_draft = "2";
        NANO_CHECK(ggml_nano_q8mv_mu_group_count(ggml_nano_q8mv_eval_env(&mug0).mu_groups, 16, 1) == 0);
        NANO_CHECK(ggml_nano_q8mv_mu_group_count(ggml_nano_q8mv_eval_env(&mug2).mu_groups, 16, 1) == 2);
        NANO_CHECK(build_eff_key_str(mug0) != build_eff_key_str(mug2));
        NANO_CHECK(build_eff_key_str(mug0) != build_eff_key_str(mugd2));
        NANO_CHECK(build_eff_key_str(mug2) != build_eff_key_str(mugd2));

        // P1-2: GGML_MMVQ_NMAX changes verify route at N=4 (q8_0=3 -> MMQ vs unset -> MMVQ).
        ggml_nano_q8mv_env_inputs nm_def = a_def;
        ggml_nano_q8mv_env_inputs nm_q83 = a_def; nm_q83.mmvq_nmax = "q8_0=3";
        ggml_nano_q8mv_env_inputs nm_q84 = a_def; nm_q84.mmvq_nmax = "q8_0=4";
        ggml_nano_q8mv_env_inputs nm_ord1 = a_def; nm_ord1.mmvq_nmax = "q8_0=3,q6_K=5";
        ggml_nano_q8mv_env_inputs nm_ord2 = a_def; nm_ord2.mmvq_nmax = "q6_K=5,q8_0=3";
        ggml_nano_q8mv_env_inputs nm_dup  = a_def; nm_dup.mmvq_nmax  = "q8_0=3,q8_0=8";
        NANO_CHECK( ggml_nano_q8mv_mmvq_allows_q8(nm_def.mmvq_nmax, 4));
        NANO_CHECK(!ggml_nano_q8mv_mmvq_allows_q8(nm_q83.mmvq_nmax, 4));
        NANO_CHECK( ggml_nano_q8mv_mmvq_allows_q8(nm_q84.mmvq_nmax, 4));
        NANO_CHECK(!ggml_nano_q8mv_mmvq_allows_q8(nm_dup.mmvq_nmax, 4)); // first match wins
        NANO_CHECK(build_eff_key_str(nm_def)  != build_eff_key_str(nm_q83));
        NANO_CHECK(build_eff_key_str(nm_q83)  != build_eff_key_str(nm_q84));
        NANO_CHECK(build_eff_key_str(nm_ord1) == build_eff_key_str(nm_ord2));
        NANO_CHECK(build_eff_key_str(nm_dup)  == build_eff_key_str(nm_q83));

        // Proactive coverage: MMQ_FEW and MMQ_EXACT selectors also distinguish active keys.
        ggml_nano_q8mv_env_inputs mmqf1 = a_def; mmqf1.mmq_few   = "1";
        ggml_nano_q8mv_env_inputs mmqfd = a_def; mmqfd.mmq_few   = "draft";
        ggml_nano_q8mv_env_inputs mmqe1 = a_def; mmqe1.mmq_exact = "1";
        NANO_CHECK(build_eff_key_str(mmqf1) != eff_a_def);
        NANO_CHECK(build_eff_key_str(mmqfd) != build_eff_key_str(mmqf1));
        NANO_CHECK(build_eff_key_str(mmqe1) != eff_a_def);
    }

    // Null/unallocated model placement digest must fail closed (-1).
    {
        char pbuf[128] = {};
        NANO_CHECK(llama_model_placement_digest(nullptr, pbuf, sizeof(pbuf)) < 0);
    }

    // Real cross-process restart verification using portable self-executable discovery with
    // LLAMA_PROMPT_CACHE_NUMERICS_PROBE=0 and the REAL production server_prompt_cache_routing_key +
    // server_prompt_cache_nano_q8mv_key builders.
    namespace fs = std::filesystem;
    std::error_code ec;
    NANO_CHECK(!g_self_exe_path.empty());
    NANO_CHECK(fs::is_regular_file(g_self_exe_path, ec));
    if (g_self_exe_path.empty()) {
        return;
    }
#ifdef _WIN32
    const unsigned long long self_pid = (unsigned long long) _getpid();
#else
    const unsigned long long self_pid = (unsigned long long) getpid();
#endif
    const fs::path tmp_dir = fs::temp_directory_path() /
        ("test-nano-q8mv-pc-" + std::to_string(self_pid));
    fs::remove_all(tmp_dir, ec);

    struct env_kv { const char * k; const char * v; };
    const char * clear_vars[] = {
        "LLAMA_NANO_Q8MV", "LLAMA_NANO_Q8MV_SPLITK", "GGML_CUDA_Q8P",
        "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_INKGLUE", "GGML_CUDA_INKGLUE_MMG",
        "GGML_CUDA_INKGLUE_MMGV", "GGML_CUDA_INKGLUE_NORMQ", "GGML_CUDA_INKGLUE_NORMQV",
        "GGML_CUDA_INKGLUE_DEPS", "GGML_CUDA_RMS_NORM_VEC",
        "GGML_CUDA_GRAPH_OPT", "GGML_CUDA_DISABLE_GRAPHS",
        "GGML_CUDA_BF16_DET", "GGML_CUDA_BF16_DET_MIN_N",
        "GGML_CUDA_Q8A16", "GGML_CUDA_Q8A16_MAXT", "GGML_CUDA_Q8A16_MOE",
        "GGML_CUDA_Q8TC", "GGML_CUDA_Q8TC_MINT", "GGML_CUDA_Q8TC_M1",
        "GGML_CUDA_Q8TC_IA", "GGML_CUDA_Q8TC_PIPE", "GGML_CUDA_Q8TC_DB",
        "GGML_CUDA_Q8TC_DB_IA", "GGML_CUDA_Q8TC_DB_HEAD", "GGML_CUDA_Q8TC_SK",
        "GGML_CUDA_Q8TC_MU", "GGML_CUDA_Q8TC_W32", "GGML_CUDA_Q8TC_FUSEWO",
        "GGML_CUDA_NK_DENSE_TC", "GGML_CUDA_NK_DENSE_TC_MIN_ROWS",
        "GGML_CUDA_NK_DENSE_TC_MAX_ROWS", "GGML_CUDA_NK_DENSE_TC_MINT",
        "GGML_CUDA_NK_DENSE_TC_HEAD_PATH", "GGML_CUDA_WSTABLE",
        "GGML_CUDA_MU_GROUPS", "GGML_CUDA_MU_GROUPS_DRAFT", "GGML_MMVQ_NMAX",
        "GGML_CUDA_MMQ_FEW", "GGML_CUDA_MMQ_EXACT",
        "LLAMA_UBDEFAULT", "LLAMA_DEEPCTX_LADDER",
        "NANO_Q8MV_PC_CHILD_TSPLIT", "NANO_Q8MV_PC_CHILD_OT", "NANO_Q8MV_PC_CHILD_PLACE",
        "NANO_Q8MV_PC_CHILD_KEY_ONLY"
    };
    auto run_child = [&](const char * role, const char * expect, int ub, const char * dev_sig, int ngl,
                         const std::vector<env_kv> & envs) -> bool {
        const std::string tmp_dir_s = tmp_dir.string();
        const std::string ub_str    = std::to_string(ub);
        const std::string ngl_str   = std::to_string(ngl);
        constexpr int timeout_ms = 90000;
#ifdef _WIN32
        auto env_key = [](const std::string & s) {
            std::string u = s;
            for (char & c : u) {
                if (c >= 'a' && c <= 'z') { c = (char) (c - 'a' + 'A'); }
            }
            return u;
        };
        std::map<std::string, std::pair<std::string, std::string>> env_map;
        if (LPCH raw = GetEnvironmentStringsA()) {
            for (const char * p = raw; *p != '\0'; p += std::strlen(p) + 1) {
                const char * eq = std::strchr(p, '=');
                if (eq && eq != p) {
                    const std::string k(p, (size_t) (eq - p));
                    env_map[env_key(k)] = { k, std::string(eq + 1) };
                }
            }
            FreeEnvironmentStringsA(raw);
        }
#else
        auto env_key = [](const std::string & s) { return s; };
        std::map<std::string, std::pair<std::string, std::string>> env_map;
#ifdef __APPLE__
        char ** inherited = *_NSGetEnviron();
#else
        char ** inherited = environ;
#endif
        for (char ** it = inherited; *it; ++it) {
            const char * eq = std::strchr(*it, '=');
            if (eq && eq != *it) {
                const std::string k(*it, (size_t) (eq - *it));
                env_map[k] = { k, std::string(eq + 1) };
            }
        }
#endif
        for (const char * cv : clear_vars) {
            env_map.erase(env_key(cv));
        }
        auto set_child_env = [&](const char * k, const char * v) {
            if (v == nullptr) {
                env_map.erase(env_key(k));
            } else {
                env_map[env_key(k)] = { std::string(k), std::string(v) };
            }
        };
        set_child_env("LLAMA_PROMPT_CACHE_NUMERICS_PROBE", "0");
        set_child_env("NANO_Q8MV_PC_CHILD_ROLE", role);
        set_child_env("NANO_Q8MV_PC_CHILD_DIR", tmp_dir_s.c_str());
        set_child_env("NANO_Q8MV_PC_CHILD_UB", ub_str.c_str());
        set_child_env("NANO_Q8MV_PC_CHILD_DEV", dev_sig);
        set_child_env("NANO_Q8MV_PC_CHILD_NGL", ngl_str.c_str());
        set_child_env("NANO_Q8MV_PC_CHILD_EXPECT", expect);
        for (const auto & kv : envs) {
            set_child_env(kv.k, kv.v);
        }
#ifdef _WIN32
        std::string env_block;
        for (const auto & kv : env_map) {
            env_block += kv.second.first;
            env_block += '=';
            env_block += kv.second.second;
            env_block.push_back('\0');
        }
        env_block.push_back('\0');
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        std::string cmd = "\"" + g_self_exe_path + "\"";
        std::vector<char> cmd_buf(cmd.begin(), cmd.end());
        cmd_buf.push_back('\0');
        if (!CreateProcessA(g_self_exe_path.c_str(), cmd_buf.data(), nullptr, nullptr, FALSE, 0,
                            (LPVOID) env_block.data(), nullptr, &si, &pi)) {
            return false;
        }
        const bool done = WaitForSingleObject(pi.hProcess, timeout_ms) == WAIT_OBJECT_0;
        if (!done) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 5000);
        }
        DWORD exit_code = 1;
        const BOOL got_code = GetExitCodeProcess(pi.hProcess, &exit_code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return done && got_code && exit_code == 0;
#else
        std::vector<std::string> vars;
        for (const auto & kv : env_map) {
            vars.push_back(kv.first + "=" + kv.second.second);
        }
        std::vector<char *> envp;
        for (auto & v : vars) {
            envp.push_back(v.data());
        }
        envp.push_back(nullptr);
        char * argv[] = { g_self_exe_path.data(), nullptr };
        pid_t pid;
        if (posix_spawn(&pid, argv[0], nullptr, nullptr, argv, envp.data()) != 0) {
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            int status;
            const pid_t result = waitpid(pid, &status, WNOHANG);
            if (result == pid) {
                return WIFEXITED(status) && WEXITSTATUS(status) == 0;
            }
            if (result < 0 && errno != EINTR) {
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                kill(pid, SIGKILL);
                while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
#endif
    };

    const char * dev_3090_82 = "CUDA0(cc=860,comp=860,sm=82,ws=32,ok=1,cg=1)";
    const char * dev_64sm    = "CUDA0(cc=860,comp=860,sm=64,ws=32,ok=1,cg=1)";
    const char * dev_sm75    = "CUDA0(cc=750,comp=750,sm=68,ws=32,ok=0,cg=1)";
    const char * dev_hetero  = "CUDA0(cc=860,comp=860,sm=82,ws=32,ok=1,cg=1),CUDA1(cc=860,comp=860,sm=64,ws=32,ok=1,cg=1)";

    // Dir 1: Writer runs with LLAMA_NANO_Q8MV=1, -ub 1, sm=82.
    NANO_CHECK(run_child("write", nullptr, 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"} }));
    // Matching restarts (exact and normalized " true ") MUST HIT.
    NANO_CHECK(run_child("read", "hit", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"} }));
    NANO_CHECK(run_child("read", "hit", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", " true "} }));
    // Incompatible restarts MUST MISS:
    // - A off / false
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, {}));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "0"} }));
    // - A blocked by Q8P
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "1"} }));
    // - SPLITK on
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"LLAMA_NANO_Q8MV_SPLITK", "1"} }));
    // - Physical microbatch width -ub 2 vs -ub 1 (BLOCKER 3 Case 2)
    NANO_CHECK(run_child("read", "miss", 2, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"} }));
    // - Competing arithmetic routes (BF16_DET, INKGLUE_DEPS, NORMQ, GRAPH_OPT, Q8A16, NK, RMS_NORM_VEC, DISABLE_GRAPHS)
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_BF16_DET", "8"}, {"GGML_CUDA_BF16_DET_MIN_N", "1"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_INKGLUE_DEPS", "0"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_INKGLUE_NORMQ", "0"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_GRAPH_OPT", "1"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8A16", ""} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8A16_MAXT", "1"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_NK_DENSE_TC_MIN_ROWS", "3072"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_DISABLE_GRAPHS", "1"} }));
    // - Device SM-count & eligibility differences (82 SM vs 64 SM vs sm_75 vs CPU-only)
    NANO_CHECK(run_child("read", "miss", 1, dev_64sm,    99, { {"LLAMA_NANO_Q8MV", "1"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_sm75,    99, { {"LLAMA_NANO_Q8MV", "1"} }));
    NANO_CHECK(run_child("read", "miss", 1, dev_3090_82,  0, { {"LLAMA_NANO_Q8MV", "1"} }));

    // Dir 2: GRAPH_OPT=1 + NORMQ=1 writer vs GRAPH_OPT=1 + NORMQ=0 reader MUST MISS.
    fs::remove_all(tmp_dir, ec);
    NANO_CHECK(run_child("write", nullptr, 1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_GRAPH_OPT", "1"} }));
    NANO_CHECK(run_child("read",  "hit",   1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_GRAPH_OPT", "1"} }));
    NANO_CHECK(run_child("read",  "miss",  1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_GRAPH_OPT", "1"}, {"GGML_CUDA_INKGLUE_NORMQ", "0"} }));
    NANO_CHECK(run_child("read",  "miss",  1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_GRAPH_OPT", "1"}, {"GGML_CUDA_INKGLUE_DEPS", "0"} }));

    // Dir 3: Legacy inactive key byte identity (A off vs A=false vs A=0 across -ub 1 and -ub 2 MUST HIT;
    // A=1 MUST MISS).
    fs::remove_all(tmp_dir, ec);
    NANO_CHECK(run_child("write", nullptr, 1, dev_3090_82, 99, {}));
    NANO_CHECK(run_child("read",  "hit",   1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "0"} }));
    NANO_CHECK(run_child("read",  "hit",   1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "false"} }));
    NANO_CHECK(run_child("read",  "hit",   2, dev_64sm,    99, { {"LLAMA_NANO_Q8MV", "off"} }));
    NANO_CHECK(run_child("read",  "miss",  1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"} }));

    // Dir 4: Q8P=1 with A off vs Q8P=1 with A=1 (blocked) MUST HIT each other (identical legacy Q8P key).
    fs::remove_all(tmp_dir, ec);
    NANO_CHECK(run_child("write", nullptr, 1, dev_3090_82, 99, { {"GGML_CUDA_Q8P", "1"} }));
    NANO_CHECK(run_child("read",  "hit",   1, dev_3090_82, 99, { {"GGML_CUDA_Q8P", "1"}, {"LLAMA_NANO_Q8MV", "1"} }));
    NANO_CHECK(run_child("read",  "miss",  1, dev_3090_82, 99, { {"LLAMA_NANO_Q8MV", "1"} }));

    // Dir 5: Q8TC_M1 and Q8TC_IA collisions (GGML_CUDA_Q8TC=2, MINT=4: M1=0 vs q, IA=0 vs 1 MUST MISS).
    fs::remove_all(tmp_dir, ec);
    NANO_CHECK(run_child("write", nullptr, 4, dev_3090_82, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
        {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_M1", "0"}
    }));
    NANO_CHECK(run_child("read", "hit", 4, dev_3090_82, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
        {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_M1", "0"}
    }));
    NANO_CHECK(run_child("read", "miss", 4, dev_3090_82, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
        {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_M1", "q"}
    }));
    NANO_CHECK(run_child("read", "miss", 4, dev_3090_82, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
        {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_M1", "0"}, {"GGML_CUDA_Q8TC_IA", "1"}
    }));

    // Dir 5b (P1-1): N=4 Mode-1 Q8TC_SK=1 with Q8TC_IA=0 vs 1 in BOTH cross-process restart directions
    // (tested both with full server key and with nano_q8mv_key alone so routing_key cannot mask collisions).
    for (const char * ko : { "0", "1" }) {
        fs::remove_all(tmp_dir, ec);
        NANO_CHECK(run_child("write", nullptr, 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
            {"GGML_CUDA_Q8TC", "1"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_SK", "1"},
            {"GGML_CUDA_Q8TC_DB", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_Q8TC_IA", "0"}
        }));
        NANO_CHECK(run_child("read", "hit", 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
            {"GGML_CUDA_Q8TC", "1"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_SK", "1"},
            {"GGML_CUDA_Q8TC_DB", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_Q8TC_IA", "0"}
        }));
        NANO_CHECK(run_child("read", "miss", 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
            {"GGML_CUDA_Q8TC", "1"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_SK", "1"},
            {"GGML_CUDA_Q8TC_DB", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_Q8TC_IA", "1"}
        }));
        fs::remove_all(tmp_dir, ec);
        NANO_CHECK(run_child("write", nullptr, 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
            {"GGML_CUDA_Q8TC", "1"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_SK", "1"},
            {"GGML_CUDA_Q8TC_DB", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_Q8TC_IA", "1"}
        }));
        NANO_CHECK(run_child("read", "hit", 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
            {"GGML_CUDA_Q8TC", "1"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_SK", "1"},
            {"GGML_CUDA_Q8TC_DB", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_Q8TC_IA", "1"}
        }));
        NANO_CHECK(run_child("read", "miss", 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "1"},
            {"GGML_CUDA_Q8TC", "1"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_SK", "1"},
            {"GGML_CUDA_Q8TC_DB", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_Q8TC_IA", "0"}
        }));
    }

    // Dir 5c (P1-2): Counterexample 2 (Width 16, Q8A16=0 Q8TC=2 W32=0/1 -> MMQ vs Q8TC-W32),
    // Counterexample 3 (Width 16, Q8A16=1 Q8TC=0 MU_GROUPS=0/2), MU_GROUPS_DRAFT=0/2, and
    // Width 4 GGML_MMVQ_NMAX=q8_0=3 vs unset (MMQ vs MMVQ) in BOTH cross-process restart directions.
    for (const char * ko : { "0", "1" }) {
        // Counterexample 2: Q8A16=0 Q8TC=2 Q8TC_MINT=4 Q8TC_MU=0 Q8TC_IA=0 Q8TC_PIPE=0 WSTABLE=0, W32=0 vs 1
        fs::remove_all(tmp_dir, ec);
        NANO_CHECK(run_child("write", nullptr, 16, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "0"},
            {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_MU", "0"},
            {"GGML_CUDA_Q8TC_IA", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_WSTABLE", "0"},
            {"GGML_CUDA_Q8TC_W32", "0"}
        }));
        NANO_CHECK(run_child("read", "miss", 16, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "0"},
            {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_MU", "0"},
            {"GGML_CUDA_Q8TC_IA", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_WSTABLE", "0"},
            {"GGML_CUDA_Q8TC_W32", "1"}
        }));
        fs::remove_all(tmp_dir, ec);
        NANO_CHECK(run_child("write", nullptr, 16, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "0"},
            {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_MU", "0"},
            {"GGML_CUDA_Q8TC_IA", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_WSTABLE", "0"},
            {"GGML_CUDA_Q8TC_W32", "1"}
        }));
        NANO_CHECK(run_child("read", "miss", 16, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_CUDA_Q8A16", "0"},
            {"GGML_CUDA_Q8TC", "2"}, {"GGML_CUDA_Q8TC_MINT", "4"}, {"GGML_CUDA_Q8TC_MU", "0"},
            {"GGML_CUDA_Q8TC_IA", "0"}, {"GGML_CUDA_Q8TC_PIPE", "0"}, {"GGML_CUDA_WSTABLE", "0"},
            {"GGML_CUDA_Q8TC_W32", "0"}
        }));

        for (const char * key : { "GGML_CUDA_MU_GROUPS", "GGML_CUDA_MU_GROUPS_DRAFT" }) {
            for (const char * mode : { "0", "2" }) {
                fs::remove_all(tmp_dir, ec);
                std::vector<env_kv> settings = {
                    {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko}, {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"},
                    {"GGML_CUDA_Q8A16", "1"}, {"GGML_CUDA_Q8TC", "0"}, {"GGML_CUDA_WSTABLE", "0"}, {key, mode}
                };
                NANO_CHECK(run_child("write", nullptr, 16, dev_3090_82, 99, settings));
                NANO_CHECK(run_child("read", "hit", 16, dev_3090_82, 99, settings));
                settings.back().v = mode[0] == '0' ? "2" : "0";
                NANO_CHECK(run_child("read", "miss", 16, dev_3090_82, 99, settings));
            }
        }

        // GGML_MMVQ_NMAX=q8_0=3 vs unset at N=4 (both directions)
        fs::remove_all(tmp_dir, ec);
        NANO_CHECK(run_child("write", nullptr, 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}
        }));
        NANO_CHECK(run_child("read", "miss", 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_MMVQ_NMAX", "q8_0=3"}
        }));
        fs::remove_all(tmp_dir, ec);
        NANO_CHECK(run_child("write", nullptr, 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}, {"GGML_MMVQ_NMAX", "q8_0=3"}
        }));
        NANO_CHECK(run_child("read", "miss", 4, dev_3090_82, 99, {
            {"NANO_Q8MV_PC_CHILD_KEY_ONLY", ko},
            {"LLAMA_NANO_Q8MV", "1"}, {"GGML_CUDA_Q8P", "0"}
        }));
    }

    // Dir 6: Lossless tensor_split precision (1,1 vs 1.000001,1), tensor_buft_overrides (-ot),
    // and resolved placement digest differences MUST MISS across restart.
    fs::remove_all(tmp_dir, ec);
    NANO_CHECK(run_child("write", nullptr, 1, dev_hetero, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"NANO_Q8MV_PC_CHILD_TSPLIT", "1,1"}, {"NANO_Q8MV_PC_CHILD_PLACE", "p_even_50_50"}
    }));
    NANO_CHECK(run_child("read", "hit", 1, dev_hetero, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"NANO_Q8MV_PC_CHILD_TSPLIT", "1,1"}, {"NANO_Q8MV_PC_CHILD_PLACE", "p_even_50_50"}
    }));
    NANO_CHECK(run_child("read", "miss", 1, dev_hetero, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"NANO_Q8MV_PC_CHILD_TSPLIT", "1.000001,1"}, {"NANO_Q8MV_PC_CHILD_PLACE", "p_even_50_50"}
    }));
    NANO_CHECK(run_child("read", "miss", 1, dev_hetero, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"NANO_Q8MV_PC_CHILD_TSPLIT", "1,1"},
        {"NANO_Q8MV_PC_CHILD_OT", "blk\\.0\\.attn_q\\.weight"}, {"NANO_Q8MV_PC_CHILD_PLACE", "p_even_50_50"}
    }));
    NANO_CHECK(run_child("read", "miss", 1, dev_hetero, 99, {
        {"LLAMA_NANO_Q8MV", "1"}, {"NANO_Q8MV_PC_CHILD_TSPLIT", "1,1"}, {"NANO_Q8MV_PC_CHILD_PLACE", "p_shifted_layer"}
    }));

    // Dir 7: Unresolved multi-GPU automatic free-memory placement (no tensor_split, no loaded model
    // placement digest) MUST disable persistent cross-process reuse (MISS on restart).
    fs::remove_all(tmp_dir, ec);
    NANO_CHECK(run_child("write", nullptr, 1, dev_hetero, 99, { {"LLAMA_NANO_Q8MV", "1"} }));
    NANO_CHECK(run_child("read",  "miss",  1, dev_hetero, 99, { {"LLAMA_NANO_Q8MV", "1"} }));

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

static void test_f32_decode_contract() {
    ggml_nano_q8mv_env_inputs in{};
    in.nano_q8mv = "1";
    auto enabled = [&]() {
        const auto st = ggml_nano_q8mv_eval_env(&in);
        return ggml_nano_q8mv_f32_decode(&st);
    };
    NANO_CHECK(enabled());
    NANO_CHECK(build_eff_key_str(in).find("act=f32,") == 0);
    in.q8a16 = "0";
    NANO_CHECK(!enabled());
    in.q8a16 = "1";
    in.q8a16_maxt = "0";
    NANO_CHECK(!enabled());
    in.q8a16_maxt = "1";
    in.nk_mint = "1";
    NANO_CHECK(!enabled());
    in.nk_dense_tc = "0";
    NANO_CHECK(enabled());
    in.bf16_det = "8";
    in.bf16_det_min_n = "1";
    NANO_CHECK(!enabled());
}

// Exact planar Q8_0 view counterexample vs BF16_DET (K=3072, M=512 base -> +272 B, M=64 view).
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

    ggml_tensor span = *w_good;
    auto classify_span = [&]() {
        return ggml_q8p_classify_matched_entry(&span, true, false, base_ptr, nbytes, nb, row_bytes);
    };
    span.ne[1] = M_base - 1;
    NANO_CHECK(classify_span() == GGML_Q8P_GEOM_PLANAR);
    span.ne[1]++;
    NANO_CHECK(classify_span() == GGML_Q8P_GEOM_INCOMPAT);
    for (int dim : { 2, 3 }) {
        span = *w_good;
        span.ne[1] = 1;
        span.ne[dim] = 2;
        span.nb[dim] = SIZE_MAX - SIZE_MAX % row_bytes - row_bytes;
        NANO_CHECK(classify_span() == GGML_Q8P_GEOM_INCOMPAT); // offset + span wraps
        span.nb[dim] += row_bytes;
        NANO_CHECK(classify_span() == GGML_Q8P_GEOM_INCOMPAT); // span wraps
        span.ne[dim] = 3;
        span.nb[dim] = (SIZE_MAX / 2 / row_bytes + 1) * row_bytes;
        NANO_CHECK(classify_span() == GGML_Q8P_GEOM_INCOMPAT); // stride product wraps
    }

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

// Generic linear ggml_can_fuse() fails on {MUL_MAT, MUL_MAT, GLU}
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

// Resolved Nano provenance fingerprint for CUDA graph / whole-graph reuse.
// Verifies every provenance mutation at unchanged tensor addresses changes the provenance byte:
// interior <-> shared head without ALLOW <-> shared head with ALLOW <-> unmarked <-> view_src root
// mutation <-> buffer usage (WEIGHTS vs COMPUTE) <-> weight type change.
static void test_blocker4_graph_provenance_fingerprint() {
    ggml_init_params p = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context_ptr ctx(ggml_init(p));
    NANO_CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    ggml_tensor * w_root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 256, 16);
    ggml_tensor * w_view = ggml_view_2d(ctx.get(), w_root, 256, 16, w_root->nb[1], 0);
    ggml_tensor * x      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 1);
    ggml_tensor * mm     = ggml_mul_mat(ctx.get(), w_root, x);
    ggml_tensor * mm_v   = ggml_mul_mat(ctx.get(), w_view, x);
    ggml_tensor * add_n  = ggml_add(ctx.get(), x, x);

    // Non-MUL_MAT nodes always report 0.
    NANO_CHECK(ggml_nano_q8mv_node_provenance_bits(add_n, true, false, false) == 0u);

    auto clear_flags = [](ggml_tensor * t) {
        t->flags &= ~(GGML_WEIGHT_FLAG_NANO_Q8MV | GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD | GGML_OP_FLAG_NANO_Q8MV_ALLOW);
    };

    // Direct weight transitions at unchanged addresses:
    clear_flags(w_root);
    clear_flags(mm);
    const uint8_t p_unmarked = ggml_nano_q8mv_node_provenance_bits(mm, true, false, false);

    ggml_set_nano_q8mv_weight(w_root);
    const uint8_t p_interior = ggml_nano_q8mv_node_provenance_bits(mm, true, false, false);

    clear_flags(w_root);
    ggml_set_nano_q8mv_head_weight(w_root);
    const uint8_t p_head_no  = ggml_nano_q8mv_node_provenance_bits(mm, true, false, false);

    ggml_set_nano_q8mv_allow(mm);
    const uint8_t p_head_yes = ggml_nano_q8mv_node_provenance_bits(mm, true, false, false);

    // Every pair among the 4 states must be strictly distinct.
    NANO_CHECK(p_unmarked != p_interior);
    NANO_CHECK(p_unmarked != p_head_no);
    NANO_CHECK(p_unmarked != p_head_yes);
    NANO_CHECK(p_interior != p_head_no);
    NANO_CHECK(p_interior != p_head_yes);
    NANO_CHECK(p_head_no  != p_head_yes);

    // Buffer usage mutation (WEIGHTS -> COMPUTE) and missing buffer must change provenance.
    clear_flags(w_root);
    clear_flags(mm);
    ggml_set_nano_q8mv_weight(w_root);
    const uint8_t p_int_comp   = ggml_nano_q8mv_node_provenance_bits(mm, true, true, true);
    const uint8_t p_int_nobuf  = ggml_nano_q8mv_node_provenance_bits(mm, false, false, false);
    NANO_CHECK(p_int_comp  != p_interior);
    NANO_CHECK(p_int_nobuf != p_interior);

    // View-root flag mutation at unchanged w_view address must propagate into mm_v provenance.
    clear_flags(w_root);
    clear_flags(w_view);
    clear_flags(mm_v);
    const uint8_t pv_unmarked = ggml_nano_q8mv_node_provenance_bits(mm_v, true, false, false);
    ggml_set_nano_q8mv_weight(w_root);
    const uint8_t pv_interior = ggml_nano_q8mv_node_provenance_bits(mm_v, true, false, false);
    clear_flags(w_root);
    ggml_set_nano_q8mv_head_weight(w_root);
    const uint8_t pv_head_no  = ggml_nano_q8mv_node_provenance_bits(mm_v, true, false, false);
    ggml_set_nano_q8mv_allow(mm_v);
    const uint8_t pv_head_yes = ggml_nano_q8mv_node_provenance_bits(mm_v, true, false, false);
    NANO_CHECK(pv_unmarked != pv_interior);
    NANO_CHECK(pv_interior != pv_head_no);
    NANO_CHECK(pv_head_no  != pv_head_yes);
    NANO_CHECK(pv_head_yes != pv_unmarked);

    // View-root compute-buffer mutation also changes provenance.
    const uint8_t pv_root_comp = ggml_nano_q8mv_node_provenance_bits(mm_v, true, false, true);
    NANO_CHECK(pv_root_comp != pv_head_yes);

    // Type mutation (Q8_0 -> F16) at unchanged address also changes provenance.
    w_root->type = GGML_TYPE_F16;
    const uint8_t p_f16 = ggml_nano_q8mv_node_provenance_bits(mm, true, false, false);
    w_root->type = GGML_TYPE_Q8_0;
    NANO_CHECK(p_f16 != p_interior);

    // Flag-off shared-backend provenance: ggml_mm_node_provenance_bits tracks buffer usage
    // transitions (WEIGHTS <-> ANY <-> COMPUTE <-> NONE) on direct weight, view_src root,
    // src1, and MUL_MAT_ID even when nano_on is false, while masking Nano flags when off.
    clear_flags(w_root);
    clear_flags(mm);
    const uint16_t off_w  = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t off_a  = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_ANY,     GGML_MM_BUF_USAGE_ANY,     GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t off_c  = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t off_n  = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_NONE,    GGML_MM_BUF_USAGE_NONE,    GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t off_rc = ggml_mm_node_provenance_bits(
        mm_v, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t off_s1 = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, false);
    NANO_CHECK(off_w != off_a && off_w != off_c && off_w != off_n && off_a != off_c);
    NANO_CHECK(off_rc != off_w && off_s1 != off_w);

    // When nano_on == false, mutating Nano flags alone does not disturb flag-off provenance;
    // when nano_on == true, Nano flags are included alongside buffer usage.
    ggml_set_nano_q8mv_weight(w_root);
    const uint16_t off_w_marked = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t on_w_marked  = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_COMPUTE, true);
    const uint16_t on_c_marked  = ggml_mm_node_provenance_bits(
        mm, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, true);
    NANO_CHECK(off_w_marked == off_w);
    NANO_CHECK(on_w_marked != off_w && on_w_marked != on_c_marked);

    // MUL_MAT_ID also tracks buffer-usage provenance independently of Nano activation.
    ggml_tensor * w_3d = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, 256, 16, 2);
    ggml_tensor * x_3d = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32,  256, 1,  1);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32,  1,   1);
    ggml_tensor * mmid = ggml_mul_mat_id(ctx.get(), w_3d, x_3d, ids);
    const uint16_t id_w = ggml_mm_node_provenance_bits(
        mmid, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_COMPUTE, false);
    const uint16_t id_c = ggml_mm_node_provenance_bits(
        mmid, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, GGML_MM_BUF_USAGE_COMPUTE, false);
    NANO_CHECK(id_w != 0u && id_w != id_c && id_w != off_w);
    NANO_CHECK(ggml_mm_node_provenance_bits(add_n, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_WEIGHTS, GGML_MM_BUF_USAGE_COMPUTE, true) == 0u);
}

// Natural FP32 alignment contract for raw dst/partials (keeping odd-row
// concat offsets legal) and fail-closed compiled-arch guard when __CUDA_ARCH_LIST__ is unavailable.
static void test_shouldfix5_alignment_and_compiled_arch_contract() {
    static_assert(alignof(float) == 4, "expected 4-byte float alignment");
    const uintptr_t base = 0x100000u;
    // Odd-row concat offsets remain 4-byte aligned for scalar FP32 stores.
    NANO_CHECK(((base + 1u * sizeof(float)) % alignof(float)) == 0u);
    NANO_CHECK(((base + 17u * sizeof(float)) % alignof(float)) == 0u);
    NANO_CHECK(((base + 257u * sizeof(float)) % alignof(float)) == 0u);
    // Unaligned +1/+2/+3 byte offsets violate the natural FP32 alignment contract.
    NANO_CHECK(((base + 1u) % alignof(float)) != 0u);
    NANO_CHECK(((base + 2u) % alignof(float)) != 0u);
    NANO_CHECK(((base + 3u) % alignof(float)) != 0u);
    // Fail-closed compiled architecture: missing __CUDA_ARCH_LIST__ (-1) or pre-Ampere PTX (750) rejected on sm_86.
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(860, -1,  32));
    NANO_CHECK(!ggml_nano_q8mv_arch_ok(860, 750, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(860, 800, 32));
    NANO_CHECK( ggml_nano_q8mv_arch_ok(860, 860, 32));
    // Occupancy cache state encoding distinguishes genuine measurement (>0) from cached fallback (<0) and uncached (0).
    const int enc_meas = ggml_nano_q8mv_occ_encode(10, true);
    const int enc_fb   = ggml_nano_q8mv_occ_encode(8,  false);
    const int enc_zero = ggml_nano_q8mv_occ_encode(0,  true);
    NANO_CHECK(enc_meas == 10 && ggml_nano_q8mv_occ_decode(enc_meas) == 10 &&  ggml_nano_q8mv_occ_is_measured(enc_meas));
    NANO_CHECK(enc_fb   == -8 && ggml_nano_q8mv_occ_decode(enc_fb)   == 8  && !ggml_nano_q8mv_occ_is_measured(enc_fb));
    NANO_CHECK(enc_zero == 0  && ggml_nano_q8mv_occ_decode(enc_zero) == 0  && !ggml_nano_q8mv_occ_is_measured(enc_zero));
}

// Pure-CPU topology verification for the GRAPH_OPT 3-branch regression:
// verifies exact node schedule [RMS_NORM, MUL("attn_norm-0"), MUL_MAT x3, MUL, MUL],
// fan-out == 3 on attn_norm-0, join_idx - fork_idx - 1 == 3, and non-ADD/non-GLU immediate consumer
// so both GRAPH_OPT concurrent streams and NORMQ / grouped fallback fusions match.
static void test_graph_opt_three_branch_topology() {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context_ptr ctx(ggml_init(p));
    NANO_CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    ggml_tensor * w0   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 1024);
    ggml_tensor * w1   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 1024);
    ggml_tensor * w2   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 3072, 1024);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32,  3072, 1);
    ggml_tensor * g    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32,  3072);
    ggml_tensor * norm = ggml_rms_norm(ctx.get(), x, 1e-5f);
    ggml_tensor * xn   = ggml_mul(ctx.get(), norm, g);
    ggml_set_name(xn, "attn_norm-0");
    ggml_tensor * y0   = ggml_mul_mat(ctx.get(), w0, xn);
    ggml_tensor * y1   = ggml_mul_mat(ctx.get(), w1, xn);
    ggml_tensor * y2   = ggml_mul_mat(ctx.get(), w2, xn);
    ggml_tensor * m01  = ggml_mul(ctx.get(), y0, y1);
    ggml_tensor * out  = ggml_mul(ctx.get(), m01, y2);

    ggml_cgraph * cg = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(cg, y0);
    ggml_build_forward_expand(cg, y1);
    ggml_build_forward_expand(cg, y2);
    ggml_build_forward_expand(cg, out);

    NANO_CHECK(ggml_graph_n_nodes(cg) == 7);
    if (ggml_graph_n_nodes(cg) != 7) {
        return;
    }
    NANO_CHECK(ggml_graph_node(cg, 0) == norm && ggml_graph_node(cg, 0)->op == GGML_OP_RMS_NORM);
    NANO_CHECK(ggml_graph_node(cg, 1) == xn   && std::strstr(xn->name, "attn_norm") != nullptr);
    NANO_CHECK(ggml_graph_node(cg, 2) == y0   && ggml_graph_node(cg, 2)->op == GGML_OP_MUL_MAT);
    NANO_CHECK(ggml_graph_node(cg, 3) == y1   && ggml_graph_node(cg, 3)->op == GGML_OP_MUL_MAT);
    NANO_CHECK(ggml_graph_node(cg, 4) == y2   && ggml_graph_node(cg, 4)->op == GGML_OP_MUL_MAT);
    NANO_CHECK(ggml_graph_node(cg, 5) == m01  && m01->op == GGML_OP_MUL && m01->op != GGML_OP_ADD && m01->op != GGML_OP_GLU);
    NANO_CHECK(ggml_graph_node(cg, 6) == out  && out->op == GGML_OP_MUL);

    int fan_out_xn = 0;
    for (int i = 0; i < ggml_graph_n_nodes(cg); ++i) {
        ggml_tensor * n = ggml_graph_node(cg, i);
        if (ggml_nrows(n) <= 1) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] == xn) {
                    ++fan_out_xn;
                }
            }
        }
    }
    NANO_CHECK(fan_out_xn == 3);
    // fork_idx=1, join_idx=5 -> 5 - 1 - 1 == 3 == total branch nodes.
    NANO_CHECK(5 - 1 - 1 == fan_out_xn);
}

// Borrowed-scratch device/cuBLAS support contract: supported on Ampere NVIDIA (sm_80..sm_87)
// with cuBLAS >= 11.2, explicitly unsupported on Turing, Ada, Blackwell (RTX 5090), HIP/MUSA,
// or older cuBLAS so test-backend-ops reports NOT_SUPPORTED on unsupported GPUs without masking
// regressions on sm_86.
static void test_borrowed_scratch_arch_contract() {
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(750,  false, 12, 0)); // Turing
    NANO_CHECK( ggml_nano_q8mv_borrowed_scratch_arch_ok(800,  false, 11, 2)); // Ampere A100
    NANO_CHECK( ggml_nano_q8mv_borrowed_scratch_arch_ok(860,  false, 12, 4)); // Ampere RTX 3090
    NANO_CHECK( ggml_nano_q8mv_borrowed_scratch_arch_ok(870,  false, 12, 0)); // Ampere Orin
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(890,  false, 12, 4)); // Ada
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(900,  false, 12, 4)); // Hopper
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(1200, false, 12, 8)); // Blackwell (RTX 5090)
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(860,  true,  12, 4)); // HIP / MUSA
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(860,  false, 11, 1)); // cuBLAS < 11.2
    NANO_CHECK(!ggml_nano_q8mv_borrowed_scratch_arch_ok(860,  false, 10, 2)); // cuBLAS 10.x
}

// P0-1 regression: verifies the shared 5-parameter ggml_cuda_nk_dense_tc_run_fn ABI
// survives void* proc-address round-trip with every argument slot intact.
struct nk_abi_probe_state {
    uintptr_t be     = 0;
    bool      use_nk = false;
    uintptr_t src0   = 0;
    uintptr_t src1   = 0;
    uintptr_t dst    = 0;
};
static nk_abi_probe_state g_nk_abi_state;

static bool nk_abi_probe_impl(
        ggml_backend_t      be,
        bool                use_nk,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst) {
    g_nk_abi_state = { (uintptr_t) be, use_nk, (uintptr_t) src0, (uintptr_t) src1, (uintptr_t) dst };
    return use_nk && src0 != nullptr && src1 != nullptr && dst != nullptr;
}

static void test_nk_run_abi_contract() {
    static_assert(std::is_same<decltype(&nk_abi_probe_impl), ggml_cuda_nk_dense_tc_run_fn>::value,
                  "nk_abi_probe_impl must match ggml_cuda_nk_dense_tc_run_fn");
    void * raw = (void *) &nk_abi_probe_impl;
    auto fn = (ggml_cuda_nk_dense_tc_run_fn) raw;
    ggml_tensor w{}, x{}, y{};
    ggml_backend_t fake_be = (ggml_backend_t) (uintptr_t) 0x12340;
    g_nk_abi_state = {};
    NANO_CHECK(fn(fake_be, true, &w, &x, &y));
    NANO_CHECK(g_nk_abi_state.be     == (uintptr_t) fake_be);
    NANO_CHECK(g_nk_abi_state.use_nk == true);
    NANO_CHECK(g_nk_abi_state.src0   == (uintptr_t) &w);
    NANO_CHECK(g_nk_abi_state.src1   == (uintptr_t) &x);
    NANO_CHECK(g_nk_abi_state.dst    == (uintptr_t) &y);
    NANO_CHECK(!fn(fake_be, false, &w, &x, &y));
    NANO_CHECK(g_nk_abi_state.use_nk == false);
    g_nk_abi_state = {};
}

static ggml_backend_meta_split_state nano_split_state(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state ss{};
    ss.n_segments = 1;
    ss.nr[0] = 1;
    if (t->type == GGML_TYPE_Q8_0 || t->op == GGML_OP_MUL_MAT) {
        ss.axis = t->type == GGML_TYPE_Q8_0 ? GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0;
        ss.ne[0] = ss.ne[1] = t->ne[ss.axis] / 2;
    } else {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    return ss;
}

static void test_tensor_split_two_device_flag_transition(bool gpu) {
#ifdef _WIN32
    _putenv_s("LLAMA_NANO_Q8MV", "1");
    _putenv_s("GGML_CUDA_Q8P", "0");
#else
    setenv("LLAMA_NANO_Q8MV", "1", 1);
    setenv("GGML_CUDA_Q8P", "0", 1);
#endif
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { gpu ? ggml_backend_dev_by_name("CUDA0") : cpu,
                                  gpu ? ggml_backend_dev_by_name("CUDA1") : cpu };
    NANO_CHECK(devs[0] && devs[1]);
    if (!devs[0] || !devs[1]) {
        return;
    }
    using counter_fn = int64_t (*)(ggml_backend_t, const char *);
    using replay_fn = uint64_t (*)();
    counter_fn counter = nullptr;
    replay_fn replays = nullptr;
    const bool whole = gpu && ggml_nano_q8mv_parse_env(getenv("GGML_CUDA_WHOLE_GRAPH"));
    if (gpu) {
        auto reg = ggml_backend_dev_backend_reg(devs[0]);
        counter = (counter_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fusion_count");
        replays = (replay_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_whole_graph_replay_count");
        NANO_CHECK(counter && (!whole || replays));
        if (!counter || (whole && !replays)) {
            return;
        }
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_meta_device(devs, 2, nano_split_state, nullptr), nullptr));
    NANO_CHECK(backend != nullptr);
    if (!backend) {
        return;
    }

    ggml_context_ptr ctx(ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true }));
    constexpr int K = 512, M = 32;
    ggml_tensor * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, K, M);
    ggml_tensor * view = ggml_view_2d(ctx.get(), root, K, M, root->nb[1], 0);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, 1);
    // The meta backend only offers graphs with multiple subgraphs for whole-graph capture.
    ggml_tensor * boundary = ggml_scale(ctx.get(), x, 1.0f);
    if (whole) {
        ggml_set_name(boundary, "hydra_brk-0");
    }
    ggml_tensor * mm = ggml_mul_mat(ctx.get(), view, boundary);
    ggml_cgraph * cg   = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(cg, mm);
    cg->uid = 0x55AA1234;
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    NANO_CHECK(buf != nullptr);
    if (!buf) {
        return;
    }
    ggml_backend_buffer_clear(buf.get(), 0);

    ggml_backend_t simple[2] = {};
    if (gpu) {
        std::vector<uint8_t> weights(ggml_nbytes(root), 0);
        const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
        for (int r = 0; r < M; ++r) {
            uint8_t * row = weights.data() + r*root->nb[1];
            memcpy(row, &one, sizeof(one));
            row[sizeof(one) + 1] = r < M / 2 ? 1 : 2;
        }
        ggml_backend_tensor_set(root, weights.data(), 0, weights.size());
        for (int d = 0; d < 2; ++d) {
            simple[d] = ggml_backend_meta_simple_backend(backend.get(), d);
        }
    }

    const int32_t head = GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD;
    const int32_t allow = GGML_OP_FLAG_NANO_Q8MV_ALLOW;
    const int32_t weight = GGML_WEIGHT_FLAG_NANO_Q8MV;
    const int32_t mm_flags = mm->flags;
    struct phase { int32_t root, view, mm; bool allowed, compute; };
    const phase phases[] = {
        { 0, 0, 0, false, false }, { weight, 0, 0, true, false }, { head, 0, 0, false, false },
        { head, 0, allow, true, false }, { head, 0, 0, false, false }, { 0, weight, 0, true, false },
        { 0, weight, 0, true, true }, { 0, weight, 0, true, false }, { 0, 0, 0, false, false },
    };
    for (const phase & ph : phases) {
        root->flags = (root->flags & ~GGML_NANO_Q8MV_FLAG_MASK) | ph.root;
        view->flags = (view->flags & ~GGML_NANO_Q8MV_FLAG_MASK) | ph.view;
        mm->flags = mm_flags | ph.mm;
        int64_t before[2] = {}, replay_before[2] = {};
        const uint64_t wg_before = whole ? replays() : 0;
        if (gpu) {
            ggml_backend_buffer_set_usage(buf.get(), ph.compute ? GGML_BACKEND_BUFFER_USAGE_COMPUTE : GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (int d = 0; d < 2; ++d) {
                before[d] = counter(simple[d], "nano_q8mv_single");
                replay_before[d] = counter(simple[d], "cuda_graph_replays");
                NANO_CHECK(before[d] >= 0 && replay_before[d] >= 0);
            }
        }
        for (int r = 0; r < (gpu ? 6 : 1); ++r) {
            const float sign = r % 2 ? -1.0f : 1.0f;
            if (gpu) {
                float input[K] = { 127.0f, sign * 0.5f };
                for (int d = 0; d < 2; ++d) {
                    ggml_tensor * sx = ggml_backend_meta_buffer_get_simple_tensor(x, d, false);
                    NANO_CHECK(sx && sx->ne[0] == K);
                    if (!sx || sx->ne[0] != K) {
                        return;
                    }
                    ggml_backend_tensor_set(sx, input, 0, sizeof(input));
                }
            }
            NANO_CHECK(ggml_backend_graph_compute(backend.get(), cg) == GGML_STATUS_SUCCESS);
            if (gpu) {
                if (whole && r == 0) {
                    NANO_CHECK(replays() == wg_before);
                }
                for (int d = 0; d < 2; ++d) {
                    const ggml_tensor * sm = ggml_backend_meta_buffer_get_simple_tensor(mm, d, false);
                    NANO_CHECK(sm && sm->ne[0] == M / 2);
                    if (!sm || sm->ne[0] != M / 2) {
                        return;
                    }
                    float got[M / 2];
                    ggml_backend_tensor_get(sm, got, 0, sizeof(got));
                    for (float v : got) {
                        NANO_CHECK(v == (d + 1) * sign * (ph.compute ? 1.0f : 0.5f));
                    }
                    if (r == 0) {
                        NANO_CHECK((counter(simple[d], "nano_q8mv_single") > before[d]) == (ph.allowed && !ph.compute));
                    }
                }
            }
        }
        if (whole) {
            NANO_CHECK(replays() > wg_before);
        }
        for (int d = 0; d < 2; ++d) {
            const ggml_tensor * sm = ggml_backend_meta_buffer_get_simple_tensor(mm, d, false);
            if (gpu && !whole) {
                NANO_CHECK(counter(simple[d], "cuda_graph_replays") > replay_before[d]);
            }
            NANO_CHECK(sm && sm->ne[0] == M / 2 && sm->src[0] && sm->src[0]->view_src);
            if (!sm || !sm->src[0] || !sm->src[0]->view_src) {
                return;
            }
            NANO_CHECK(sm->flags == mm->flags);
            NANO_CHECK((sm->src[0]->flags & GGML_NANO_Q8MV_FLAG_MASK) == ph.view);
            NANO_CHECK((sm->src[0]->view_src->flags & GGML_NANO_Q8MV_FLAG_MASK) == ph.root);
            NANO_CHECK(ggml_nano_q8mv_op_allowed(sm->src[0], sm) == ph.allowed);
        }
    }
}

int main(int argc, char ** argv) {
    g_self_exe_path = resolve_self_executable(argc > 0 ? argv[0] : nullptr);
    ggml_backend_load_all();
    if (argc == 2 && strcmp(argv[1], "--split-gpu") == 0) {
        test_tensor_split_two_device_flag_transition(true);
        std::printf("Nano two-device replay: %d passed, %d failed\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }
    if (getenv("NANO_Q8MV_PC_CHILD_ROLE") != nullptr) {
        return run_prompt_cache_child();
    }
    test_normq_gallocr_alias_repro();
    test_q8p_envelope_invariants();
    test_blocker1_planar_q8p_bf16_det_counterexample();
    test_blocker2_glu_branching_subgraph_matcher();
    test_env_and_prompt_cache_isolation();
    test_shared_head_positive_permission();
    test_blocker4_graph_provenance_fingerprint();
    test_compiled_arch_guard();
    test_sm_derived_route_expectations();
    test_f32_decode_contract();
    test_shouldfix5_alignment_and_compiled_arch_contract();
    test_graph_opt_three_branch_topology();
    test_borrowed_scratch_arch_contract();
    test_nk_run_abi_contract();
    test_tensor_split_two_device_flag_transition(false);

    if (g_fail > 0) {
        std::fprintf(stderr, "test-nano-q8mv-cpu: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::printf("test-nano-q8mv-cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
