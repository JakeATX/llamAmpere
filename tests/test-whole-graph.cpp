// Unit & bit-identity test for whole-window per-card CUDA graph capture (GGML_CUDA_WHOLE_GRAPH=1).
// Builds 2-GPU -sm tensor multi-layer graphs (MUL_MAT -> AllReduce -> ADD -> RMS_NORM -> MUL),
// warms up eagerly, captures whole-step per-card CUDA graphs across alternating verify widths
// (T=3 and T=5) and a 1-AR boundary graph (ring3=1 fallback to mapped AR), replays them with
// changing input activations, and checks bit-exactness against eager warmup + replay counters.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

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

static ggml_backend_meta_split_state test_split_cb(const ggml_tensor * t, void *) {
    if (std::strncmp(t->name, "w_up_", 5) == 0) {
        return { GGML_BACKEND_SPLIT_AXIS_1, { 0 }, { 1 }, 1 };
    }
    if (std::strncmp(t->name, "w_dn_", 5) == 0) {
        return { GGML_BACKEND_SPLIT_AXIS_0, { 0 }, { 1 }, 1 };
    }
    return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, { 0 }, { 1 }, 1 };
}

struct GraphInstance {
    int                   T        = 0;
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
        ggml_tensor ** gamma) {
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
            cur_act = ggml_mul(gi.gctx, rn, gamma[l]);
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
    return gi;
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
    auto get_replays  = (u64_fn_t)  ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_replay_count");
    auto get_captures = (u64_fn_t)  ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_capture_count");
    auto reset_counts = (void_fn_t) ggml_backend_reg_get_proc_address(reg0, "ggml_cuda_whole_graph_reset_counts");
    if (!get_replays || !get_captures || !reset_counts) {
        std::fprintf(stderr, "FAIL: whole-graph proc addresses not found in CUDA backend\n");
        return 1;
    }

    // Enable whole-window per-card graph capture + fused AR+ADD+RMSNorm.
    set_env_var("GGML_CUDA_WHOLE_GRAPH", "1");
    set_env_var("GGML_CUDA_AR_FUSE_NORM", "1");
    set_env_var("GGML_CUDA_AR_BF16_THRESHOLD", "1");
    set_env_var("GGML_CUDA_AR_TAG3", "0");
    set_env_var("GGML_CUDA_AR_P2P", "0");
    reset_counts();

    ggml_backend_dev_t mdev = ggml_backend_meta_device(gpus, 2, test_split_cb, nullptr);
    ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
    if (!mbe) {
        std::fprintf(stderr, "FAIL: ggml_backend_dev_init(meta) failed\n");
        return 1;
    }

    const int H = 512;
    const int F = 1024;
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

    // Build two 4-layer graphs (simulating adaptive verify widths T=3 and T=5)
    // plus one 2-layer graph (1 fused-norm boundary -> tests ring3==1 mapped fallback).
    GraphInstance g3 = build_mlp_graph(mbe, H, 3, N_LAYERS, w_up, w_dn, gamma);
    GraphInstance g5 = build_mlp_graph(mbe, H, 5, N_LAYERS, w_up, w_dn, gamma);
    GraphInstance g1ar = build_mlp_graph(mbe, H, 2, 2, w_up, w_dn, gamma);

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

    // 1. Warmup call #1 (eager per-subgraph) -> capture call #2 (whole-graph) -> replay call #3
    const auto y3_eager   = run_and_read(g3, x3_a);
    const auto y3_capture = run_and_read(g3, x3_a);
    const auto y3_replay1 = run_and_read(g3, x3_a);
    check_exact("T=3 capture vs eager", y3_eager, y3_capture);
    check_exact("T=3 replay1 vs eager", y3_eager, y3_replay1);

    const auto y5_eager   = run_and_read(g5, x5_a);
    const auto y5_capture = run_and_read(g5, x5_a);
    const auto y5_replay1 = run_and_read(g5, x5_a);
    check_exact("T=5 capture vs eager", y5_eager, y5_capture);
    check_exact("T=5 replay1 vs eager", y5_eager, y5_replay1);

    // 2. Alternate T=3 and T=5 with changing inputs (exercises LRU hit + ring3 slot wraparound)
    const auto y3_b_ref = run_and_read(g3, x3_b);
    const auto y5_b_ref = run_and_read(g5, x5_b);
    for (int iter = 0; iter < 6; ++iter) {
        const auto y3_a_got = run_and_read(g3, x3_a);
        const auto y5_a_got = run_and_read(g5, x5_a);
        const auto y3_b_got = run_and_read(g3, x3_b);
        const auto y5_b_got = run_and_read(g5, x5_b);
        check_exact("T=3 alt-a", y3_eager, y3_a_got);
        check_exact("T=5 alt-a", y5_eager, y5_a_got);
        check_exact("T=3 alt-b", y3_b_ref, y3_b_got);
        check_exact("T=5 alt-b", y5_b_ref, y5_b_got);
    }

    // 3. Test 1-fused-norm-AR graph (ring3==1 -> mapped fallback, should still capture & replay cleanly!)
    const auto y2_eager   = run_and_read(g1ar, x2_a);
    const auto y2_capture = run_and_read(g1ar, x2_a);
    const auto y2_replay  = run_and_read(g1ar, x2_a);
    // Note: eager warmup ran fused AR+ADD+RMSNorm while 1-AR capture fell back to mapped AR + separate ADD/RMSNorm,
    // so check max_abs_diff <= 1e-4 for the 1-AR graph and bit-exact between capture and replay.
    check_exact("1-AR replay vs capture", y2_capture, y2_replay);
    for (size_t i = 0; i < y2_eager.size(); ++i) {
        if (std::fabs(y2_eager[i] - y2_capture[i]) > 1e-4f) {
            std::fprintf(stderr, "FAIL [1-AR vs eager]: diff=%.8g at %zu\n",
                         std::fabs(y2_eager[i] - y2_capture[i]), i);
            return 1;
        }
    }

    const uint64_t n_cap = get_captures();
    const uint64_t n_rep = get_replays();
    std::printf("test-whole-graph: captures=%llu replays=%llu\n",
                (unsigned long long) n_cap, (unsigned long long) n_rep);

    if (n_cap != 3) {
        std::fprintf(stderr, "FAIL: expected 3 captures (T=3, T=5, 1-AR), got %llu\n",
                     (unsigned long long) n_cap);
        return 1;
    }
    if (n_rep < 28) {
        std::fprintf(stderr, "FAIL: expected >= 28 replays, got %llu\n",
                     (unsigned long long) n_rep);
        return 1;
    }

    g1ar.free_all();
    g5.free_all();
    g3.free_all();
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(mbe);

    std::printf("test-whole-graph: PASS\n");
    return 0;
}
