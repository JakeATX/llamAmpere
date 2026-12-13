// Unit & bit-identity test for whole-window per-card CUDA graph capture (GGML_CUDA_WHOLE_GRAPH=1).
// Tests:
//   1. Independent eager references for two distinct inputs per width (T=3 and T=5), verifying outputs differ.
//   2. Whole-graph capture & replay across alternating widths (T=3, T=5) with changing inputs (0-ULP bit-exact).
//   3. Back-to-back async graph-to-graph replays (no intervening host sync) under a 10s AR timeout watchdog.
//   4. 1-fused-norm-AR boundary graph (ring3==1 -> mapped AR fallback) warmup, capture, and bit-exact replay.
//   5. Alternating widths + dynamic new-width builds (stc_compute reset / plan_cache flush) reuse cached graphs with 0 spurious wipes.
//   6. Meta-buffer free invalidation (ggml_backend_buffer_free invalidates cached whole graphs safely).
//   7. Device graph-reset recovery (ggml_backend_cuda_graph_reset invalidates live whole graphs and re-captures cleanly).
//   8. In-place cudaGraphExecUpdate across KV-pad UID steps + anti-ping-pong promotion for live alternating pairs.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

// Exported GGML_BACKEND_API counters from ggml-cuda/allreduce.cu (no CUDA headers needed).
GGML_BACKEND_API uint64_t ggml_cuda_ar_fuse_norm_launch_count();
GGML_BACKEND_API void     ggml_cuda_ar_fuse_norm_reset_launch_count();

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void set_env_var(const char * name, const char * val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

static constexpr int TEST_H = 512;
static constexpr int TEST_F = 1024;

static ggml_backend_meta_split_state test_split_cb(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state ss = {};
    ss.n_segments = 1;
    ss.nr[0]      = 1;
    if (std::strncmp(t->name, "w_up_", 5) == 0) {
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_1;
        ss.ne[0] = TEST_F / 2;
        ss.ne[1] = TEST_F / 2;
        return ss;
    }
    if (std::strncmp(t->name, "w_dn_", 5) == 0) {
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_0;
        ss.ne[0] = TEST_F / 2;
        ss.ne[1] = TEST_F / 2;
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

struct GraphInstance {
    int                   T        = 0;
    uint64_t              uid      = 0;
    ggml_context        * xctx     = nullptr;
    ggml_backend_buffer_t xbuf     = nullptr;
    ggml_tensor         * x_in     = nullptr;
    ggml_context        * gctx     = nullptr;
    ggml_cgraph         * gf       = nullptr;
    ggml_gallocr_t        allocr   = nullptr;
    ggml_tensor         * out      = nullptr;

    void free_all() {
        if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
        if (gctx)   { ggml_free(gctx);           gctx   = nullptr; }
        if (xbuf)   { ggml_backend_buffer_free(xbuf); xbuf = nullptr; }
        if (xctx)   { ggml_free(xctx);           xctx   = nullptr; }
    }
};

static GraphInstance build_mlp_graph(
        ggml_backend_t mbe,
        int            H,
        int            T,
        int            n_layers,
        ggml_tensor ** w_up,
        ggml_tensor ** w_dn,
        ggml_tensor ** gamma,
        bool           disable_fuse_norm = false) {
    GraphInstance gi;
    gi.T = T;

    ggml_init_params xip = { 8 * ggml_tensor_overhead(), nullptr, true };
    gi.xctx = ggml_init(xip);
    gi.x_in = ggml_new_tensor_2d(gi.xctx, GGML_TYPE_F32, H, T);
    gi.xbuf = ggml_backend_alloc_ctx_tensors(gi.xctx, mbe);

    ggml_init_params gip = { 128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    gi.gctx = ggml_init(gip);

    ggml_tensor * cur_res = gi.x_in;
    ggml_tensor * cur_act = gi.x_in;
    const float eps = 1e-6f;
    for (int l = 0; l < n_layers; ++l) {
        ggml_tensor * up = ggml_mul_mat(gi.gctx, w_up[l], cur_act);
        ggml_tensor * dn = ggml_mul_mat(gi.gctx, w_dn[l], up);
        ggml_tensor * r  = ggml_add(gi.gctx, cur_res, dn);
        cur_res = r;
        if (l + 1 < n_layers) {
            ggml_tensor * rn = ggml_rms_norm(gi.gctx, r, eps);
            cur_act = ggml_mul(gi.gctx, rn, disable_fuse_norm ? rn : gamma[l]);
        } else {
            cur_act = r;
        }
    }
    ggml_set_output(cur_act);
    gi.out = cur_act;
    gi.gf  = ggml_new_graph(gi.gctx);
    ggml_build_forward_expand(gi.gf, cur_act);

    gi.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(mbe));
    if (!ggml_gallocr_alloc_graph(gi.allocr, gi.gf)) {
        std::fprintf(stderr, "FAIL: ggml_gallocr_alloc_graph failed (T=%d, layers=%d)\n", T, n_layers);
        std::exit(1);
    }
    static uint64_t s_next_uid = 0x770000u;
    gi.uid     = ++s_next_uid;
    gi.gf->uid = gi.uid;
    return gi;
}

static bool vectors_differ(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return true;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > 1e-3f) {
            return true;
        }
    }
    return false;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t gpus[2] = {
        ggml_backend_dev_by_name("CUDA0"),
        ggml_backend_dev_by_name("CUDA1"),
    };
    if (!gpus[0] || !gpus[1]) {
        std::printf("test-whole-graph: <2 CUDA GPUs found, skipping (exit 77)\n");
        return 77;
    }

    ggml_backend_reg_t reg0 = ggml_backend_dev_backend_reg(gpus[0]);
    typedef uint64_t (*u64_fn_t)();
    typedef void (*void_fn_t)();
    typedef bool (*graph_reset_fn_t)(ggml_backend_t);
    typedef bool (*has_active_fn_t)(int);
    typedef int (*active_count_fn_t)(int);
    typedef void (*inject_fail_fn_t)(int);
    typedef void * (*comm_init_fn_t)(ggml_backend_t *, size_t);
    typedef void (*comm_free_fn_t)(void *);
    typedef void * (*wg_init_fn_t)(ggml_backend_t *, size_t, void *);
    typedef void (*wg_free_fn_t)(void *);
    typedef enum ggml_status (*wg_eval_fn_t)(void *, bool, bool);
    typedef int (*wg_try_compute_fn_t)(
        void *, const struct ggml_cgraph *, struct ggml_cgraph * const * const *,
        const uint8_t *, const uint8_t *, const int *, size_t,
        uint64_t, uint64_t, uint64_t, wg_eval_fn_t, void *);
    auto get_replays       = (u64_fn_t)            ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_replay_count");
    auto get_captures      = (u64_fn_t)            ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_capture_count");
    auto get_exec_updates  = (u64_fn_t)            ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_exec_update_count");
    auto reset_counts      = (void_fn_t)           ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_reset_counts");
    auto graph_reset       = (graph_reset_fn_t)    ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_graph_reset");
    auto has_active_graphs = (has_active_fn_t)     ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_has_active_graphs");
    auto active_graph_cnt  = (active_count_fn_t)   ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_active_graph_count");
    auto inject_fail       = (inject_fail_fn_t)    ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_test_inject_fail");
    auto comm_init         = (comm_init_fn_t)      ggml_backend_reg_get_proc_address(reg0, "ggml_backend_comm_init");
    auto comm_free         = (comm_free_fn_t)      ggml_backend_reg_get_proc_address(reg0, "ggml_backend_comm_free");
    auto wg_init           = (wg_init_fn_t)        ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_whole_graph_init");
    auto wg_free           = (wg_free_fn_t)        ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_whole_graph_free");
    auto wg_try_compute    = (wg_try_compute_fn_t) ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_whole_graph_try_compute");
    if (!get_replays || !get_captures || !get_exec_updates || !reset_counts ||
        !graph_reset || !has_active_graphs || !active_graph_cnt || !inject_fail ||
        !comm_init || !comm_free || !wg_init || !wg_free || !wg_try_compute) {
        std::fprintf(stderr, "FAIL: whole-graph/comm proc addresses not found in CUDA backend\n");
        return 1;
    }

    // Enable whole-window per-card graph capture + fused AR+ADD+RMSNorm + 10s hang watchdog.
    // Explicitly configure cache limits and warmup count for deterministic test execution.
    set_env_var("GGML_CUDA_WHOLE_GRAPH", "1");
    set_env_var("GGML_CUDA_WHOLE_GRAPH_MAX", "32");
    set_env_var("GGML_CUDA_WHOLE_GRAPH_MAX_ROWS", "32");
    set_env_var("GGML_CUDA_GRAPH_MAX_ROWS", "0");
    set_env_var("GGML_CUDA_GRAPH_WARMUP", "2");
    set_env_var("GGML_CUDA_AR_FUSE_NORM", "1");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_AR_TAG3", "0");
    set_env_var("GGML_CUDA_AR_P2P", "0");
    set_env_var("GGML_CUDA_AR_TIMEOUT_MS", "10000");
    reset_counts();

    ggml_backend_dev_t mdev = ggml_backend_meta_device(gpus, 2, test_split_cb, nullptr);
    ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
    if (!mbe) {
        std::fprintf(stderr, "FAIL: ggml_backend_dev_init(meta) failed\n");
        return 1;
    }

    const int H = TEST_H;
    const int F = TEST_F;
    const int N_LAYERS = 4;

    ggml_init_params wip = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * w_up[N_LAYERS], * w_dn[N_LAYERS], * gamma[N_LAYERS - 1];
    for (int l = 0; l < N_LAYERS; ++l) {
        w_up[l] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, H, F);
        ggml_set_name(w_up[l], ("w_up_" + std::to_string(l)).c_str());
        w_dn[l] = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, F, H);
        ggml_set_name(w_dn[l], ("w_dn_" + std::to_string(l)).c_str());
        if (l + 1 < N_LAYERS) {
            gamma[l] = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            ggml_set_name(gamma[l], ("gamma_" + std::to_string(l)).c_str());
        }
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, mbe);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(0x20261213u);
    std::uniform_real_distribution<float> dw(-0.04f, 0.04f);
    std::uniform_real_distribution<float> dg(0.8f, 1.2f);
    std::uniform_real_distribution<float> dx(-1.0f, 1.0f);

    std::vector<float> hw((size_t) H * F), hg(H);
    for (int l = 0; l < N_LAYERS; ++l) {
        for (auto & v : hw) { v = dw(rng); }
        ggml_backend_tensor_set(w_up[l], hw.data(), 0, hw.size() * sizeof(float));
        for (auto & v : hw) { v = dw(rng); }
        ggml_backend_tensor_set(w_dn[l], hw.data(), 0, hw.size() * sizeof(float));
        if (l + 1 < N_LAYERS) {
            for (auto & v : hg) { v = dg(rng); }
            ggml_backend_tensor_set(gamma[l], hg.data(), 0, hg.size() * sizeof(float));
        }
    }

    GraphInstance g3   = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
    GraphInstance g5   = build_mlp_graph(mbe, H, 5, N_LAYERS, w_up, w_dn, gamma);
    GraphInstance g1ar = build_mlp_graph(mbe, H, 2, 2,        w_up, w_dn, gamma);

    auto run_and_read = [&](GraphInstance & gi, const std::vector<float> & x) -> std::vector<float> {
        ggml_backend_tensor_set(gi.x_in, x.data(), 0, x.size() * sizeof(float));
        if (ggml_backend_graph_compute(mbe, gi.gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: ggml_backend_graph_compute failed (T=%d)\n", gi.T);
            std::exit(1);
        }
        std::vector<float> y((size_t) H * gi.T);
        ggml_backend_tensor_get(gi.out, y.data(), 0, y.size() * sizeof(float));
        return y;
    };

    // Independent eager reference using uid == 0 (never enters whole-graph capture).
    auto run_eager_ref = [&](GraphInstance & gi, const std::vector<float> & x) -> std::vector<float> {
        const uint64_t saved_uid = gi.gf->uid;
        gi.gf->uid = 0;
        std::vector<float> y = run_and_read(gi, x);
        gi.gf->uid = saved_uid;
        return y;
    };

    auto check_exact = [](const char * label, const std::vector<float> & ref, const std::vector<float> & got) {
        if (ref.size() != got.size()) {
            std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, ref.size(), got.size());
            std::exit(1);
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            if (std::isnan(got[i]) || std::isinf(got[i])) {
                std::fprintf(stderr, "FAIL [%s]: NaN/Inf at %zu\n", label, i);
                std::exit(1);
            }
            if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                const float diff = std::fabs(ref[i] - got[i]);
                std::fprintf(stderr, "FAIL [%s]: mismatch at %zu: ref=%.8g got=%.8g diff=%.8g\n",
                             label, i, ref[i], got[i], diff);
                std::exit(1);
            }
        }
    };

    std::vector<float> x3_a((size_t) H * 3), x3_b((size_t) H * 3);
    std::vector<float> x5_a((size_t) H * 5), x5_b((size_t) H * 5);
    std::vector<float> x2_a((size_t) H * 2);
    for (auto & v : x3_a) { v = dx(rng); }
    for (auto & v : x3_b) { v = dx(rng); }
    for (auto & v : x5_a) { v = dx(rng); }
    for (auto & v : x5_b) { v = dx(rng); }
    for (auto & v : x2_a) { v = dx(rng); }

    // 1. Compute independent eager references for BOTH input sets BEFORE any capture.
    const auto y3_a_ref = run_eager_ref(g3, x3_a);
    const auto y3_b_ref = run_eager_ref(g3, x3_b);
    const auto y5_a_ref = run_eager_ref(g5, x5_a);
    const auto y5_b_ref = run_eager_ref(g5, x5_b);
    const auto y2_a_ref = run_eager_ref(g1ar, x2_a);
    if (!vectors_differ(y3_a_ref, y3_b_ref) || !vectors_differ(y5_a_ref, y5_b_ref)) {
        std::fprintf(stderr, "FAIL: distinct inputs produced identical eager outputs\n");
        return 1;
    }
    if (get_captures() != 0 || get_replays() != 0) {
        std::fprintf(stderr, "FAIL: uid==0 eager ref unexpectedly triggered capture/replay\n");
        return 1;
    }

    // 2. Warmup (#1) -> Capture (#2) -> Replay (#3) for both T=3 and T=5.
    ggml_cuda_ar_fuse_norm_reset_launch_count();
    const auto y3_warm = run_and_read(g3, x3_a);
    const auto y3_cap  = run_and_read(g3, x3_a);
    const uint64_t fn_after_g3_cap = ggml_cuda_ar_fuse_norm_launch_count();
    const auto y3_rep1 = run_and_read(g3, x3_a);
    const uint64_t fn_after_g3_rep = ggml_cuda_ar_fuse_norm_launch_count();
    check_exact("T=3 warm vs eager", y3_a_ref, y3_warm);
    check_exact("T=3 cap  vs eager", y3_a_ref, y3_cap);
    check_exact("T=3 rep1 vs eager", y3_a_ref, y3_rep1);
    if (fn_after_g3_cap < 6) {
        std::fprintf(stderr, "FAIL: expected fused AR+ADD+RMSNorm to fire during g3 warmup+capture (>=6), got %llu\n",
                     (unsigned long long) fn_after_g3_cap);
        return 1;
    }
    if (fn_after_g3_rep != fn_after_g3_cap) {
        std::fprintf(stderr, "FAIL: expected 0 host fused-norm dispatches during g3 replay, got +%llu\n",
                     (unsigned long long) (fn_after_g3_rep - fn_after_g3_cap));
        return 1;
    }

    const auto y5_warm = run_and_read(g5, x5_a);
    const auto y5_cap  = run_and_read(g5, x5_a);
    const auto y5_rep1 = run_and_read(g5, x5_a);
    check_exact("T=5 warm vs eager", y5_a_ref, y5_warm);
    check_exact("T=5 cap  vs eager", y5_a_ref, y5_cap);
    check_exact("T=5 rep1 vs eager", y5_a_ref, y5_rep1);

    // 3. Alternate T=3 and T=5 with changing inputs against independent eager references.
    for (int iter = 0; iter < 4; ++iter) {
        check_exact("T=3 alt-a", y3_a_ref, run_and_read(g3, x3_a));
        check_exact("T=5 alt-a", y5_a_ref, run_and_read(g5, x5_a));
        check_exact("T=3 alt-b", y3_b_ref, run_and_read(g3, x3_b));
        check_exact("T=5 alt-b", y5_b_ref, run_and_read(g5, x5_b));
    }

    // 4. Async back-to-back graph-to-graph replays without intervening host synchronization.
    ggml_backend_tensor_set(g3.x_in, x3_b.data(), 0, x3_b.size() * sizeof(float));
    ggml_backend_tensor_set(g5.x_in, x5_b.data(), 0, x5_b.size() * sizeof(float));
    for (int iter = 0; iter < 4; ++iter) {
        if (ggml_backend_graph_compute_async(mbe, g3.gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute_async(mbe, g5.gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: async back-to-back replay failed at iter %d\n", iter);
            return 1;
        }
    }
    ggml_backend_synchronize(mbe);
    std::vector<float> y3_async((size_t) H * 3), y5_async((size_t) H * 5);
    ggml_backend_tensor_get(g3.out, y3_async.data(), 0, y3_async.size() * sizeof(float));
    ggml_backend_tensor_get(g5.out, y5_async.data(), 0, y5_async.size() * sizeof(float));
    check_exact("T=3 async back-to-back", y3_b_ref, y3_async);
    check_exact("T=5 async back-to-back", y5_b_ref, y5_async);

    // 5. 1-fused-norm-AR graph (ring3==1 -> mapped fallback, warms unfused, captures & replays).
    ggml_cuda_ar_fuse_norm_reset_launch_count();
    const auto y2_warm = run_and_read(g1ar, x2_a);
    const auto y2_cap  = run_and_read(g1ar, x2_a);
    const auto y2_rep  = run_and_read(g1ar, x2_a);
    if (ggml_cuda_ar_fuse_norm_launch_count() != 0) {
        std::fprintf(stderr, "FAIL: 1-AR fallback graph should not invoke fused-norm AR (got %llu)\n",
                     (unsigned long long) ggml_cuda_ar_fuse_norm_launch_count());
        return 1;
    }
    check_exact("1-AR cap vs warm", y2_warm, y2_cap);
    check_exact("1-AR rep vs cap",  y2_cap,  y2_rep);
    for (size_t i = 0; i < y2_a_ref.size(); ++i) {
        if (std::fabs(y2_a_ref[i] - y2_cap[i]) > 1e-4f) {
            std::fprintf(stderr, "FAIL [1-AR vs fused eager]: diff=%.8g at %zu\n",
                         std::fabs(y2_a_ref[i] - y2_cap[i]), i);
            return 1;
        }
    }

    const uint64_t cap_before_reset = get_captures();
    const uint64_t rep_before_reset = get_replays();
    if (cap_before_reset != 3) {
        std::fprintf(stderr, "FAIL: expected 3 captures (T=3, T=5, 1-AR), got %llu\n",
                     (unsigned long long) cap_before_reset);
        return 1;
    }
    if (rep_before_reset < 27) {
        std::fprintf(stderr, "FAIL: expected >= 27 replays, got %llu\n",
                     (unsigned long long) rep_before_reset);
        return 1;
    }

    // 6. Regression test: building & allocating new widths AFTER g3/g5 are captured triggers
    //    stc_compute resets + plan_cache flushes + host plan rebuilds; cached g3/g5 graphs
    //    must revalidate and replay with 0 spurious re-captures and 0-ULP bit-exact outputs.
    {
        GraphInstance g4 = build_mlp_graph(mbe, H, 4, N_LAYERS, w_up, w_dn, gamma);
        std::vector<float> x4_a((size_t) H * 4);
        for (auto & v : x4_a) { v = dx(rng); }
        const auto y4_a_ref = run_eager_ref(g4, x4_a);

        // Warmup + capture + replay g4 (+1 capture).
        check_exact("T=4 warm vs eager", y4_a_ref, run_and_read(g4, x4_a));
        check_exact("T=4 cap  vs eager", y4_a_ref, run_and_read(g4, x4_a));
        check_exact("T=4 rep  vs eager", y4_a_ref, run_and_read(g4, x4_a));

        const uint64_t cap_after_g4 = get_captures();
        const uint64_t rep_after_g4 = get_replays();
        if (cap_after_g4 != cap_before_reset + 1) {
            std::fprintf(stderr, "FAIL: expected exactly +1 capture for g4 (%llu -> %llu)\n",
                         (unsigned long long) cap_before_reset, (unsigned long long) cap_after_g4);
            return 1;
        }

        // Now build a second new width g6 (another stc_compute reset) and interleave g3/g5/g4/g6.
        GraphInstance g6 = build_mlp_graph(mbe, H, 6, N_LAYERS, w_up, w_dn, gamma);
        std::vector<float> x6_a((size_t) H * 6);
        for (auto & v : x6_a) { v = dx(rng); }
        const auto y6_a_ref = run_eager_ref(g6, x6_a);

        // g3 and g5 must revalidate and replay immediately with 0 new captures!
        check_exact("T=3 post-stc-reset alt-a", y3_a_ref, run_and_read(g3, x3_a));
        check_exact("T=5 post-stc-reset alt-a", y5_a_ref, run_and_read(g5, x5_a));
        check_exact("T=3 post-stc-reset alt-b", y3_b_ref, run_and_read(g3, x3_b));
        check_exact("T=5 post-stc-reset alt-b", y5_b_ref, run_and_read(g5, x5_b));
        if (get_captures() != cap_after_g4) {
            std::fprintf(stderr, "FAIL: spurious re-capture of g3/g5 after stc_compute reset (%llu -> %llu)\n",
                         (unsigned long long) cap_after_g4, (unsigned long long) get_captures());
            return 1;
        }
        if (get_replays() != rep_after_g4 + 4) {
            std::fprintf(stderr, "FAIL: expected 4 immediate replays of g3/g5 after stc_compute reset (got +%llu)\n",
                         (unsigned long long) (get_replays() - rep_after_g4));
            return 1;
        }

        // Warmup + capture + replay g6 (+1 capture), then verify g3/g4/g5 still replay with 0 wipes.
        check_exact("T=6 warm vs eager", y6_a_ref, run_and_read(g6, x6_a));
        check_exact("T=6 cap  vs eager", y6_a_ref, run_and_read(g6, x6_a));
        check_exact("T=6 rep  vs eager", y6_a_ref, run_and_read(g6, x6_a));
        const uint64_t cap_after_g6 = get_captures();
        const uint64_t rep_after_g6 = get_replays();
        if (cap_after_g6 != cap_after_g4 + 1) {
            std::fprintf(stderr, "FAIL: expected exactly +1 capture for g6 (%llu -> %llu)\n",
                         (unsigned long long) cap_after_g4, (unsigned long long) cap_after_g6);
            return 1;
        }

        check_exact("T=3 post-g6", y3_a_ref, run_and_read(g3, x3_a));
        check_exact("T=4 post-g6", y4_a_ref, run_and_read(g4, x4_a));
        check_exact("T=5 post-g6", y5_b_ref, run_and_read(g5, x5_b));
        check_exact("T=6 post-g6", y6_a_ref, run_and_read(g6, x6_a));
        if (get_captures() != cap_after_g6 || get_replays() != rep_after_g6 + 4) {
            std::fprintf(stderr, "FAIL: expected 0 wipes and +4 replays across T=3/4/5/6 (cap %llu->%llu, rep +%llu)\n",
                         (unsigned long long) cap_after_g6, (unsigned long long) get_captures(),
                         (unsigned long long) (get_replays() - rep_after_g6));
            return 1;
        }

        // 7. Meta-buffer free invalidation safety: freeing g4/g6 meta buffers must invalidate cached whole graphs.
        // Verify exact warm -> capture -> replay counter progression with alternating inputs.
        g6.free_all();
        g4.free_all();
        const uint64_t cap_pre_free = get_captures();
        const uint64_t rep_pre_free = get_replays();
        check_exact("T=3 post-buf-free warm", y3_a_ref, run_and_read(g3, x3_a));
        if (get_captures() != cap_pre_free || get_replays() != rep_pre_free) {
            std::fprintf(stderr, "FAIL: post-buf-free call #1 should warm only (cap %llu->%llu, rep %llu->%llu)\n",
                         (unsigned long long) cap_pre_free, (unsigned long long) get_captures(),
                         (unsigned long long) rep_pre_free, (unsigned long long) get_replays());
            return 1;
        }
        check_exact("T=3 post-buf-free cap", y3_b_ref, run_and_read(g3, x3_b));
        if (get_captures() != cap_pre_free + 1 || get_replays() != rep_pre_free) {
            std::fprintf(stderr, "FAIL: post-buf-free call #2 should capture (cap %llu->%llu, rep %llu->%llu)\n",
                         (unsigned long long) cap_pre_free, (unsigned long long) get_captures(),
                         (unsigned long long) rep_pre_free, (unsigned long long) get_replays());
            return 1;
        }
        check_exact("T=3 post-buf-free rep", y3_a_ref, run_and_read(g3, x3_a));
        if (get_captures() != cap_pre_free + 1 || get_replays() != rep_pre_free + 1) {
            std::fprintf(stderr, "FAIL: post-buf-free call #3 should replay (cap %llu->%llu, rep %llu->%llu)\n",
                         (unsigned long long) cap_pre_free, (unsigned long long) get_captures(),
                         (unsigned long long) rep_pre_free, (unsigned long long) get_replays());
            return 1;
        }
    }

    // 8. Negative revalidation tests: rebuilt plans retaining the same UID with mutated
    //    op_params, device addresses, or AR fusion eligibility (with identical node/subgraph counts)
    //    must reject replay and cleanly recapture; mutations during incomplete warmup must restart warmup.
    {
        auto set_first_rms_eps_and_reinit = [](GraphInstance & gi, float eps) -> bool {
            bool found = false;
            for (int i = 0; i < gi.gf->n_nodes; ++i) {
                if (gi.gf->nodes[i]->op == GGML_OP_RMS_NORM) {
                    std::memcpy(gi.gf->nodes[i]->op_params, &eps, sizeof(float));
                    found = true;
                    break;
                }
            }
            if (!found) {
                return false;
            }
            // Re-initialize every graph-owned meta tensor in place so ggml_backend_meta_buffer_init_tensor
            // copies the updated op_params into the per-device simple tensors while preserving
            // the exact same device addresses.
            for (int i = 0; i < gi.gf->n_nodes; ++i) {
                ggml_tensor * t = gi.gf->nodes[i];
                if (t->buffer != nullptr) {
                    void * saved_data = t->data;
                    if (ggml_backend_buffer_init_tensor(t->buffer, t) != GGML_STATUS_SUCCESS) {
                        return false;
                    }
                    if (t->data != saved_data) {
                        return false;
                    }
                }
            }
            return true;
        };

        // 8a. Isolated logical+device op_params mutation (RMSNorm eps 1e-6 -> 1.0) on captured g3.
        // Same UID, same n_nodes/n_subgraphs, same buffers/addresses; only op_params changes.
        if (!set_first_rms_eps_and_reinit(g3, 1.0f)) {
            std::fprintf(stderr, "FAIL: set_first_rms_eps_and_reinit(1.0f) failed for g3\n");
            return 1;
        }
        const auto y3_eps_a_ref = run_eager_ref(g3, x3_a);
        const auto y3_eps_b_ref = run_eager_ref(g3, x3_b);
        if (!vectors_differ(y3_a_ref, y3_eps_a_ref)) {
            std::fprintf(stderr, "FAIL: mutating RMSNorm eps did not change eager output\n");
            return 1;
        }
        const uint64_t cap0 = get_captures();
        const uint64_t rep0 = get_replays();
        check_exact("T=3 op_params-mut reject/warm", y3_eps_a_ref, run_and_read(g3, x3_a));
        if (get_captures() != cap0 || get_replays() != rep0) {
            std::fprintf(stderr, "FAIL: op_params mutation was not rejected on call #1 (cap %llu->%llu, rep %llu->%llu)\n",
                         (unsigned long long) cap0, (unsigned long long) get_captures(),
                         (unsigned long long) rep0, (unsigned long long) get_replays());
            return 1;
        }
        check_exact("T=3 op_params-mut cap", y3_eps_a_ref, run_and_read(g3, x3_a));
        if (get_captures() != cap0 + 1 || get_replays() != rep0) {
            std::fprintf(stderr, "FAIL: op_params mutation did not recapture on call #2\n");
            return 1;
        }
        check_exact("T=3 op_params-mut rep", y3_eps_b_ref, run_and_read(g3, x3_b));
        if (get_captures() != cap0 + 1 || get_replays() != rep0 + 1) {
            std::fprintf(stderr, "FAIL: op_params mutation did not replay on call #3\n");
            return 1;
        }

        // Restore original eps=1e-6f on g3 and re-establish a live captured g3 before Test 8b
        // so Test 8b isolates device-address changes with identical eps=1e-6f and topology.
        if (!set_first_rms_eps_and_reinit(g3, 1e-6f)) {
            std::fprintf(stderr, "FAIL: set_first_rms_eps_and_reinit(1e-6f) failed for g3\n");
            return 1;
        }
        (void) run_eager_ref(g3, x3_a);
        const uint64_t cap_restore = get_captures();
        const uint64_t rep_restore = get_replays();
        check_exact("T=3 restore warm", y3_a_ref, run_and_read(g3, x3_a));
        check_exact("T=3 restore cap",  y3_a_ref, run_and_read(g3, x3_a));
        check_exact("T=3 restore rep",  y3_b_ref, run_and_read(g3, x3_b));
        if (get_captures() != cap_restore + 1 || get_replays() != rep_restore + 1) {
            std::fprintf(stderr, "FAIL: expected restored g3 to capture (+1) and replay (+1) before Test 8b\n");
            return 1;
        }

        // 8b. Isolated device-address mismatch: same UID, same eps=1e-6f, same n_nodes/n_subgraphs/AR plan,
        //     only new buffers/device addresses.
        GraphInstance g3_alt = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        g3_alt.gf->uid = g3.uid;
        (void) run_eager_ref(g3_alt, x3_b);
        const uint64_t cap1 = get_captures();
        const uint64_t rep1 = get_replays();
        check_exact("T=3 addr-mut reject/warm", y3_b_ref, run_and_read(g3_alt, x3_b));
        if (get_captures() != cap1 || get_replays() != rep1) {
            std::fprintf(stderr, "FAIL: device-address mutation was not rejected on call #1\n");
            return 1;
        }
        check_exact("T=3 addr-mut cap", y3_b_ref, run_and_read(g3_alt, x3_b));
        if (get_captures() != cap1 + 1 || get_replays() != rep1) {
            std::fprintf(stderr, "FAIL: device-address mutation did not recapture on call #2\n");
            return 1;
        }
        check_exact("T=3 addr-mut rep", y3_a_ref, run_and_read(g3_alt, x3_a));
        if (get_captures() != cap1 + 1 || get_replays() != rep1 + 1) {
            std::fprintf(stderr, "FAIL: device-address mutation did not replay on call #3\n");
            return 1;
        }

        // 8c. Changed AR fusion eligibility (fuse_skip 3 -> 0, ring3_ar 3 -> 0) with IDENTICAL
        //     n_nodes and n_subgraphs (same 4 layers, T=3, eps=1e-6f) reusing g3's UID.
        GraphInstance g_ar_mut = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma, /*disable_fuse_norm=*/ true);
        if (g_ar_mut.gf->n_nodes != g3.gf->n_nodes) {
            std::fprintf(stderr, "FAIL: g_ar_mut n_nodes (%d) != g3 n_nodes (%d)\n",
                         g_ar_mut.gf->n_nodes, g3.gf->n_nodes);
            return 1;
        }
        g_ar_mut.gf->uid = g3.uid;
        const auto y3_nofuse_ref = run_eager_ref(g_ar_mut, x3_a);
        const uint64_t cap2 = get_captures();
        const uint64_t rep2 = get_replays();
        check_exact("T=3 ar-mut reject/warm", y3_nofuse_ref, run_and_read(g_ar_mut, x3_a));
        if (get_captures() != cap2 || get_replays() != rep2) {
            std::fprintf(stderr, "FAIL: AR-fusion mutation was not rejected on call #1\n");
            return 1;
        }
        check_exact("T=3 ar-mut cap", y3_nofuse_ref, run_and_read(g_ar_mut, x3_a));
        if (get_captures() != cap2 + 1 || get_replays() != rep2) {
            std::fprintf(stderr, "FAIL: AR-fusion mutation did not recapture on call #2\n");
            return 1;
        }
        check_exact("T=3 ar-mut rep", y3_nofuse_ref, run_and_read(g_ar_mut, x3_a));
        if (get_captures() != cap2 + 1 || get_replays() != rep2 + 1) {
            std::fprintf(stderr, "FAIL: AR-fusion mutation did not replay on call #3\n");
            return 1;
        }

        // 8c-isolated. Direct AR-metadata revalidation test with 100% identical logical & per-device
        //              tensor snapshots: only post_allreduce / fuse_skip metadata changes on plan_build_gen bump.
        {
            ggml_backend_t bes[2] = {
                ggml_backend_dev_init(gpus[0], nullptr),
                ggml_backend_dev_init(gpus[1], nullptr),
            };
            void * cctx = (bes[0] && bes[1]) ? comm_init(bes, 2) : nullptr;
            void * wctx_iso = cctx ? wg_init(bes, 2, cctx) : nullptr;
            if (!bes[0] || !bes[1] || !cctx || !wctx_iso) {
                std::fprintf(stderr, "FAIL: 8c-isolated backend/comm/whole-graph init failed\n");
                return 1;
            }
            {
                ggml_init_params dip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
                ggml_context * dctx0 = ggml_init(dip);
                ggml_context * dctx1 = ggml_init(dip);
                ggml_tensor * a0 = ggml_new_tensor_1d(dctx0, GGML_TYPE_F32, 64);
                ggml_tensor * b0 = ggml_new_tensor_1d(dctx0, GGML_TYPE_F32, 64);
                ggml_tensor * c0 = ggml_add(dctx0, a0, b0);
                ggml_tensor * d0 = ggml_add(dctx0, c0, b0);
                ggml_backend_buffer_t dbuf0 = ggml_backend_alloc_ctx_tensors(dctx0, bes[0]);

                ggml_tensor * a1 = ggml_new_tensor_1d(dctx1, GGML_TYPE_F32, 64);
                ggml_tensor * b1 = ggml_new_tensor_1d(dctx1, GGML_TYPE_F32, 64);
                ggml_tensor * c1 = ggml_add(dctx1, a1, b1);
                ggml_tensor * d1 = ggml_add(dctx1, c1, b1);
                ggml_backend_buffer_t dbuf1 = ggml_backend_alloc_ctx_tensors(dctx1, bes[1]);

                ggml_cgraph * lg  = ggml_new_graph(dctx0);
                ggml_build_forward_expand(lg, d0);
                lg->uid = 0x990001u;

                ggml_cgraph * sg0a = ggml_new_graph(dctx0);
                ggml_build_forward_expand(sg0a, c0);
                ggml_cgraph * sg0b = ggml_new_graph(dctx0);
                ggml_build_forward_expand(sg0b, d0);

                ggml_cgraph * sg1a = ggml_new_graph(dctx1);
                ggml_build_forward_expand(sg1a, c1);
                ggml_cgraph * sg1b = ggml_new_graph(dctx1);
                ggml_build_forward_expand(sg1b, d1);

                ggml_cgraph * sg_dev0[2] = { sg0a, sg0b };
                ggml_cgraph * sg_dev1[2] = { sg1a, sg1b };
                ggml_cgraph * const * sg_ptrs[2] = { sg_dev0, sg_dev1 };

                uint8_t post_ar_a[2] = { 1, 1 };
                uint8_t post_ar_b[2] = { 1, 0 };
                uint8_t pre_g[2]     = { 0, 0 };
                int     fskip_a[2]   = { 0, 0 };
                int     fskip_b[2]   = { 3, 0 };
                auto noop_eval = [](void *, bool, bool) -> enum ggml_status { return GGML_STATUS_SUCCESS; };

                const uint64_t cap_iso0 = get_captures();
                const uint64_t rep_iso0 = get_replays();
                // Warmup + capture + replay with post_ar_a, fskip_a, plan_build_gen=1.
                if (wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_a, pre_g, fskip_a, 2, 0, 0, 1, noop_eval, nullptr) != 0 ||
                    wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_a, pre_g, fskip_a, 2, 0, 0, 1, noop_eval, nullptr) != 1 ||
                    wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_a, pre_g, fskip_a, 2, 0, 0, 1, noop_eval, nullptr) != 1 ||
                    get_captures() != cap_iso0 + 1 || get_replays() != rep_iso0 + 1) {
                    std::fprintf(stderr, "FAIL: 8c-isolated initial capture/replay failed\n");
                    return 1;
                }
                // Identical tensors & subgraphs, plan_build_gen=2, ONLY post_allreduce changed -> must reject replay!
                const int rc_ar_chg = wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_b, pre_g, fskip_a, 2, 0, 0, 2, noop_eval, nullptr);
                if (rc_ar_chg != 0 || get_captures() != cap_iso0 + 1 || get_replays() != rep_iso0 + 1) {
                    std::fprintf(stderr, "FAIL: 8c-isolated post_allreduce change was not rejected (rc=%d)\n", rc_ar_chg);
                    return 1;
                }
                // Complete recapture + replay with post_ar_b.
                if (wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_b, pre_g, fskip_a, 2, 0, 0, 2, noop_eval, nullptr) != 1 ||
                    wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_b, pre_g, fskip_a, 2, 0, 0, 2, noop_eval, nullptr) != 1 ||
                    get_captures() != cap_iso0 + 2 || get_replays() != rep_iso0 + 2) {
                    std::fprintf(stderr, "FAIL: 8c-isolated post_allreduce recapture failed\n");
                    return 1;
                }
                // Identical tensors & subgraphs, plan_build_gen=3, ONLY fuse_skip changed -> must reject replay!
                const int rc_fs_chg = wg_try_compute(wctx_iso, lg, sg_ptrs, post_ar_b, pre_g, fskip_b, 2, 0, 0, 3, noop_eval, nullptr);
                if (rc_fs_chg != 0 || get_captures() != cap_iso0 + 2 || get_replays() != rep_iso0 + 2) {
                    std::fprintf(stderr, "FAIL: 8c-isolated fuse_skip change was not rejected (rc=%d)\n", rc_fs_chg);
                    return 1;
                }

                wg_free(wctx_iso);
                ggml_backend_buffer_free(dbuf1);
                ggml_backend_buffer_free(dbuf0);
                ggml_free(dctx1);
                ggml_free(dctx0);
            }
            if (cctx)   { comm_free(cctx); }
            if (bes[1]) { ggml_backend_free(bes[1]); }
            if (bes[0]) { ggml_backend_free(bes[0]); }
        }

        // 8d. Property change during incomplete warmup must restart warmup (no premature capture on call #2).
        GraphInstance g_mut = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        const uint64_t cap3 = get_captures();
        const uint64_t rep3 = get_replays();
        check_exact("T=3 mid-warmup call #1", y3_a_ref, run_and_read(g_mut, x3_a));
        if (get_captures() != cap3 || get_replays() != rep3) {
            std::fprintf(stderr, "FAIL: mid-warmup call #1 should not capture/replay\n");
            return 1;
        }
        if (!set_first_rms_eps_and_reinit(g_mut, 1.0f)) {
            std::fprintf(stderr, "FAIL: set_first_rms_eps_and_reinit(1.0f) failed for g_mut\n");
            return 1;
        }
        check_exact("T=3 mid-warmup mut call #2", y3_eps_a_ref, run_and_read(g_mut, x3_a));
        if (get_captures() != cap3 || get_replays() != rep3) {
            std::fprintf(stderr, "FAIL: mid-warmup mutation captured prematurely on call #2\n");
            return 1;
        }
        check_exact("T=3 mid-warmup mut call #3 (cap)", y3_eps_a_ref, run_and_read(g_mut, x3_a));
        if (get_captures() != cap3 + 1 || get_replays() != rep3) {
            std::fprintf(stderr, "FAIL: mid-warmup mutation did not capture on call #3\n");
            return 1;
        }
        check_exact("T=3 mid-warmup mut call #4 (rep)", y3_eps_b_ref, run_and_read(g_mut, x3_b));
        if (get_captures() != cap3 + 1 || get_replays() != rep3 + 1) {
            std::fprintf(stderr, "FAIL: mid-warmup mutation did not replay on call #4\n");
            return 1;
        }

        g_mut.free_all();
        g_ar_mut.free_all();
        g3_alt.free_all();
    }

    // 9. Device graph-reset recovery: first re-establish a live, replaying g3 capture AFTER
    //    the meta-buffer frees in Test 8, then reset CUDA0 graphs and verify g3 cleanly
    //    invalidates and re-warms -> re-captures -> replays.
    if (graph_reset != nullptr) {
        check_exact("T=3 pre-reset warm", y3_a_ref, run_and_read(g3, x3_a));
        check_exact("T=3 pre-reset cap",  y3_a_ref, run_and_read(g3, x3_a));
        const uint64_t rep_pre_reset = get_replays();
        check_exact("T=3 pre-reset rep",  y3_b_ref, run_and_read(g3, x3_b));
        if (get_replays() != rep_pre_reset + 1) {
            std::fprintf(stderr, "FAIL: expected live g3 replay before graph_reset\n");
            return 1;
        }
        const uint64_t cap_before_dev_reset = get_captures();
        const uint64_t rep_before_dev_reset = get_replays();

        ggml_backend_t be0 = ggml_backend_dev_init(gpus[0], nullptr);
        if (be0 != nullptr) {
            graph_reset(be0);
            ggml_backend_free(be0);
            check_exact("T=3 post-reset warm", y3_a_ref, run_and_read(g3, x3_a));
            if (get_captures() != cap_before_dev_reset || get_replays() != rep_before_dev_reset) {
                std::fprintf(stderr, "FAIL: post-reset call #1 should warm only\n");
                return 1;
            }
            check_exact("T=3 post-reset cap",  y3_b_ref, run_and_read(g3, x3_b));
            if (get_captures() != cap_before_dev_reset + 1 || get_replays() != rep_before_dev_reset) {
                std::fprintf(stderr, "FAIL: expected re-capture after graph_reset (%llu -> %llu)\n",
                             (unsigned long long) cap_before_dev_reset, (unsigned long long) get_captures());
                return 1;
            }
            check_exact("T=3 post-reset rep",  y3_a_ref, run_and_read(g3, x3_a));
            if (get_replays() != rep_before_dev_reset + 1) {
                std::fprintf(stderr, "FAIL: expected replay on post-reset call #3\n");
                return 1;
            }
        }
    }

    // 10. In-place cudaGraphExecUpdate across simulated KV-pad UID transitions (U1 -> U2 -> U3),
    //     async in-flight update with changed kernel args, anti-ping-pong promotion, and
    //     deterministic partial multi-GPU failure recovery / active-graph accounting.
    {
        // Explicitly verify live g3 donor is active before starting Test 10.
        const uint64_t rep_verify_donor = get_replays();
        check_exact("T=3 verify live donor", y3_b_ref, run_and_read(g3, x3_b));
        if (get_replays() != rep_verify_donor + 1 || !has_active_graphs(0) || !has_active_graphs(1)) {
            std::fprintf(stderr, "FAIL: expected live g3 donor with active graphs on both GPUs before Test 10\n");
            return 1;
        }

        GraphInstance g3_pad1 = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        GraphInstance g3_pad2 = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        // Mutate RMSNorm eps on g3_pad2 so Test 10a verifies kernel-arg update (not just pointer swap).
        for (int i = 0; i < g3_pad2.gf->n_nodes; ++i) {
            if (g3_pad2.gf->nodes[i]->op == GGML_OP_RMS_NORM) {
                const float eps_new = 1.0f;
                std::memcpy(g3_pad2.gf->nodes[i]->op_params, &eps_new, sizeof(float));
                break;
            }
        }
        for (int i = 0; i < g3_pad2.gf->n_nodes; ++i) {
            if (g3_pad2.gf->nodes[i]->buffer != nullptr &&
                ggml_backend_buffer_init_tensor(g3_pad2.gf->nodes[i]->buffer, g3_pad2.gf->nodes[i]) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "FAIL: reinit g3_pad2 failed\n");
                return 1;
            }
        }
        const auto y3_pad2_a_ref = run_eager_ref(g3_pad2, x3_a);
        const auto y3_pad2_b_ref = run_eager_ref(g3_pad2, x3_b);
        if (!vectors_differ(y3_a_ref, y3_pad2_a_ref)) {
            std::fprintf(stderr, "FAIL: g3_pad2 eps mutation did not change eager output\n");
            return 1;
        }

        const uint64_t cap0 = get_captures();
        const uint64_t upd0 = get_exec_updates();
        const uint64_t rep0 = get_replays();

        // 10a. Call #1 of g3_pad1 (same topology as live g3 donor): in-place cudaGraphExecUpdate on call #1!
        check_exact("T=3 pad1 exec_update", y3_a_ref, run_and_read(g3_pad1, x3_a));
        if (get_exec_updates() != upd0 + 1 || get_captures() != cap0 || get_replays() != rep0) {
            std::fprintf(stderr, "FAIL: expected in-place exec_update on g3_pad1 call #1 (upd %llu->%llu, cap %llu->%llu, rep %llu->%llu)\n",
                         (unsigned long long) upd0, (unsigned long long) get_exec_updates(),
                         (unsigned long long) cap0, (unsigned long long) get_captures(),
                         (unsigned long long) rep0, (unsigned long long) get_replays());
            return 1;
        }

        // Async in-flight update: poison g3_pad2.out first so stale eager output can never mask a missed launch,
        // queue 4 back-to-back async g3_pad1 replays without host sync so the GPU stream stays busy, then
        // immediately submit g3_pad2 (different buffers + different RMSNorm eps) to run cudaGraphExecUpdate in flight!
        std::vector<float> poison((size_t) H * 3, -999.0f);
        ggml_backend_tensor_set(g3_pad2.out, poison.data(), 0, poison.size() * sizeof(float));
        ggml_backend_tensor_set(g3_pad1.x_in, x3_b.data(), 0, x3_b.size() * sizeof(float));
        ggml_backend_tensor_set(g3_pad2.x_in, x3_b.data(), 0, x3_b.size() * sizeof(float));
        for (int iter = 0; iter < 4; ++iter) {
            if (ggml_backend_graph_compute_async(mbe, g3_pad1.gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "FAIL: async pre-update g3_pad1 replay failed at iter %d\n", iter);
                return 1;
            }
        }
        if (ggml_backend_graph_compute_async(mbe, g3_pad2.gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: async in-flight g3_pad2 exec_update failed\n");
            return 1;
        }
        ggml_backend_synchronize(mbe);
        std::vector<float> y_pad1_async((size_t) H * 3), y_pad2_async((size_t) H * 3);
        ggml_backend_tensor_get(g3_pad1.out, y_pad1_async.data(), 0, y_pad1_async.size() * sizeof(float));
        ggml_backend_tensor_get(g3_pad2.out, y_pad2_async.data(), 0, y_pad2_async.size() * sizeof(float));
        check_exact("T=3 pad1 async pre-update", y3_b_ref,      y_pad1_async);
        check_exact("T=3 pad2 async in-flight",  y3_pad2_b_ref, y_pad2_async);
        if (get_replays() != rep0 + 4 || get_exec_updates() != upd0 + 2 || get_captures() != cap0) {
            std::fprintf(stderr, "FAIL: async in-flight update counters wrong (rep +%llu, upd +%llu, cap +%llu)\n",
                         (unsigned long long) (get_replays() - rep0),
                         (unsigned long long) (get_exec_updates() - upd0),
                         (unsigned long long) (get_captures() - cap0));
            return 1;
        }
        check_exact("T=3 pad2 replay", y3_pad2_a_ref, run_and_read(g3_pad2, x3_a));
        if (get_replays() != rep0 + 5 || get_exec_updates() != upd0 + 2 || get_captures() != cap0) {
            std::fprintf(stderr, "FAIL: expected replay on g3_pad2 call #2\n");
            return 1;
        }

        // 10b. Anti-ping-pong: g3_pad1 returns after being re-keyed out by g3_pad2 -> must promote to its
        //      own dedicated slot (warm -> capture) instead of stealing g3_pad2's donor slot.
        const uint64_t cap_pp = get_captures();
        const uint64_t upd_pp = get_exec_updates();
        const uint64_t rep_pp = get_replays();
        check_exact("T=3 pad1 return warm", y3_a_ref, run_and_read(g3_pad1, x3_a));
        if (get_exec_updates() != upd_pp || get_captures() != cap_pp || get_replays() != rep_pp) {
            std::fprintf(stderr, "FAIL: returning re-keyed UID stole donor instead of warming dedicated slot\n");
            return 1;
        }
        check_exact("T=3 pad1 return cap", y3_b_ref, run_and_read(g3_pad1, x3_b));
        if (get_exec_updates() != upd_pp || get_captures() != cap_pp + 1 || get_replays() != rep_pp) {
            std::fprintf(stderr, "FAIL: returning re-keyed UID did not capture dedicated slot on call #2\n");
            return 1;
        }

        // Both g3_pad1 and g3_pad2 now coexist: alternating 3x each must yield +6 replays, 0 updates, 0 captures.
        const uint64_t cap_alt = get_captures();
        const uint64_t upd_alt = get_exec_updates();
        const uint64_t rep_alt = get_replays();
        for (int iter = 0; iter < 3; ++iter) {
            check_exact("T=3 pad1 alt", y3_a_ref,      run_and_read(g3_pad1, x3_a));
            check_exact("T=3 pad2 alt", y3_pad2_b_ref, run_and_read(g3_pad2, x3_b));
        }
        if (get_captures() != cap_alt || get_exec_updates() != upd_alt || get_replays() != rep_alt + 6) {
            std::fprintf(stderr, "FAIL: live alternating pair did not stabilize (cap %llu->%llu, upd %llu->%llu, rep %llu->%llu)\n",
                         (unsigned long long) cap_alt, (unsigned long long) get_captures(),
                         (unsigned long long) upd_alt, (unsigned long long) get_exec_updates(),
                         (unsigned long long) rep_alt, (unsigned long long) get_replays());
            return 1;
        }

        // 10c. Fault injection mode 1: GPU 0 update succeeds, GPU 1 returns cudaErrorGraphExecUpdateFailure
        //      -> must cleanly fall back to fresh cudaGraphInstantiate (+1 capture, +0 exec_update, 0-ULP exact).
        GraphInstance g3_fi1 = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        GraphInstance g3_fi2 = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        GraphInstance g3_fi3 = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
        const uint64_t cap_fi1 = get_captures();
        const uint64_t upd_fi1 = get_exec_updates();
        inject_fail(1);
        check_exact("T=3 fi1 fallback-instantiate", y3_a_ref, run_and_read(g3_fi1, x3_a));
        if (get_captures() != cap_fi1 + 1 || get_exec_updates() != upd_fi1 ||
            !has_active_graphs(0) || !has_active_graphs(1)) {
            std::fprintf(stderr, "FAIL: fi1 partial-update fallback instantiate failed (cap +%llu, upd +%llu)\n",
                         (unsigned long long) (get_captures() - cap_fi1),
                         (unsigned long long) (get_exec_updates() - upd_fi1));
            return 1;
        }

        // 10d. Fault injection mode 2: GPU 0 update succeeds, GPU 1 fails BOTH update and instantiate
        //      -> must evict mutated donor, fall back cleanly to eager (0-ULP exact), and route next call through warmup.
        const uint64_t cap_fi2 = get_captures();
        const uint64_t upd_fi2 = get_exec_updates();
        const uint64_t rep_fi2 = get_replays();
        inject_fail(2);
        check_exact("T=3 fi2 evict-donor eager", y3_b_ref, run_and_read(g3_fi2, x3_b));
        if (get_captures() != cap_fi2 || get_exec_updates() != upd_fi2 || get_replays() != rep_fi2) {
            std::fprintf(stderr, "FAIL: fi2 should fall back to eager after evicting mutated donor\n");
            return 1;
        }
        // Next call for g3_fi2 must warm (not retry donor update infinitely).
        check_exact("T=3 fi2 post-evict warm", y3_a_ref, run_and_read(g3_fi2, x3_a));
        if (get_captures() != cap_fi2 || get_exec_updates() != upd_fi2) {
            std::fprintf(stderr, "FAIL: fi2 retried donor update instead of routing to normal warmup\n");
            return 1;
        }

        // 10e. Fault injection mode 3: GPU 0 update succeeds, GPU 1 returns unexpected CUDA error
        //      -> must evict mutated donor and return GGML_STATUS_FAILED (never suppress as topology mismatch).
        ggml_backend_tensor_set(g3_fi3.x_in, x3_a.data(), 0, x3_a.size() * sizeof(float));
        inject_fail(3);
        const enum ggml_status st_fi3 = ggml_backend_graph_compute(mbe, g3_fi3.gf);
        if (st_fi3 != GGML_STATUS_FAILED) {
            std::fprintf(stderr, "FAIL: fi3 expected GGML_STATUS_FAILED on unexpected CUDA error, got %d\n", (int) st_fi3);
            return 1;
        }
        // Both T=3 donors were evicted by fi2/fi3; verify signed active_graphs refcount returned cleanly to exactly 0.
        if (active_graph_cnt(0) != 0 || active_graph_cnt(1) != 0) {
            std::fprintf(stderr, "FAIL: expected exact 0 active graphs after fi2/fi3 evicted all live donors (got %d, %d)\n",
                         active_graph_cnt(0), active_graph_cnt(1));
            return 1;
        }

        g3_fi3.free_all();
        g3_fi2.free_all();
        g3_fi1.free_all();
        g3_pad2.free_all();
        g3_pad1.free_all();
    }

    std::printf("test-whole-graph: PASS (captures=%llu exec_updates=%llu replays=%llu)\n",
                (unsigned long long) get_captures(),
                (unsigned long long) get_exec_updates(),
                (unsigned long long) get_replays());

    g1ar.free_all();
    g5.free_all();
    g3.free_all();
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(mbe);
    return 0;
}
