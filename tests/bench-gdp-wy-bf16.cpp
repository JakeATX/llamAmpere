// Parity and timing of the GDP_NET prefill arithmetics on one CUDA device (D=128, DV=64, R=3).
//
// Every case builds one GDP_NET graph and runs it once per arithmetic, switching paths through the backend's
// override hook (the env knobs are read once per process):
//   seq     GGML_CUDA_GDP_WY_PREFILL=0, the token-sequential kernel (reference)
//   wy-f32  WY two-stage, exact FP32 (GGML_CUDA_GDP_WY_TF32=0, BF16=0)
//   wy-tf32 WY two-stage, 2-slice TF32 (TF32=1, BF16=0)
//   bf16-3  split-BF16 WY, 3 products (GGML_CUDA_GDP_WY_BF16=1)
//   bf16-4  split-BF16 WY, 4 products (GGML_CUDA_GDP_WY_BF16=2)
//
// usage: bench-gdp-wy-bf16 [parity|timing|all] [device]   (default: all, device 0)
// parity: rel_l2 of the attention rows and of the snapshot slots against seq (and of bf16 against wy-tf32) must be
// <= 1e-4 with no NaN/Inf; the output is pre-filled with NaN so unwritten rows fail. Exit code 1 on any FAIL.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t D  = 128;
constexpr int64_t DV = 64;
constexpr int64_t R  = 3;

constexpr double REL_MAX = 1e-4;

typedef void (*set_override_fn)(int, int, int);
typedef int64_t (*count_fn)(ggml_backend_t, const char *);

struct path_desc {
    const char * name;
    int prefill, tf32, bf16;
    const char * counter; // launch counter that must advance, nullptr = none
};

const path_desc PATHS[] = {
    { "seq",     0, -1, -1, nullptr       },
    { "wy-f32",  1,  0,  0, "gdp_wy"      },
    { "wy-tf32", 1,  1,  0, "gdp_wy"      },
    { "bf16-3",  1, -1,  1, "gdp_wy_bf16" },
    { "bf16-4",  1, -1,  2, "gdp_wy_bf16" },
};
constexpr int P_SEQ = 0, P_TF32 = 2, P_BF3 = 3, P_BF4 = 4;
constexpr int N_PATHS = 5;

struct gdp_case {
    int64_t H, T, S, n_snap;
    float g_spike; // 0 = none, else every 5th token (from token 3) gets this log decay
};

struct runner {
    ggml_backend_t backend = nullptr;
    set_override_fn set_override = nullptr;
    count_fn count = nullptr;
};

// the path the dispatcher is expected to take for this shape (mirrors the try functions)
bool bf16_engages(const gdp_case & c) {
    const int64_t t_end = c.n_snap <= 1 ? c.T : ((c.T - c.n_snap) / 16) * 16;
    return t_end >= 16;
}

bool wy_engages(const gdp_case & c) {
    const int64_t avail = c.n_snap <= 1 ? c.T : c.T - c.n_snap;
    return avail >= 32;
}

struct graph_run {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * out = nullptr;
    size_t n_attn = 0;
    size_t n_out = 0;

    ~graph_run() {
        if (buf) { ggml_backend_buffer_free(buf); }
        if (ctx) { ggml_free(ctx); }
    }
};

void fill_uniform(std::vector<float> & x, std::mt19937 & rng, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    for (float & v : x) { v = u(rng); }
}

void l2_rows(std::vector<float> & x, int64_t row) {
    for (size_t r = 0; r < x.size() / row; ++r) {
        double s = 0.0;
        for (int64_t i = 0; i < row; ++i) { s += (double) x[r * row + i] * x[r * row + i]; }
        const float inv = (float) (1.0 / std::sqrt(s + 1e-12));
        for (int64_t i = 0; i < row; ++i) { x[r * row + i] *= inv; }
    }
}

bool build(graph_run & g, const runner & rn, const gdp_case & c, uint32_t seed) {
    const int64_t N = c.T * c.S;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    ggml_tensor * q     = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, D,  c.H, N);
    ggml_tensor * k     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, D,  c.H, R, N);
    ggml_tensor * v     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, DV, c.H, R, N);
    ggml_tensor * beta  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, c.H, R, N);
    ggml_tensor * decay = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c.H, N);
    ggml_tensor * state = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, D, DV, c.H, c.S);
    g.out = ggml_gdp_net(g.ctx, q, k, v, beta, decay, state, c.n_snap);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, rn.backend);
    if (g.buf == nullptr) {
        fprintf(stderr, "allocation failed for H=%lld T=%lld S=%lld\n", (long long) c.H, (long long) c.T, (long long) c.S);
        return false;
    }
    g.n_attn = (size_t) (DV * c.H * N);
    g.n_out  = (size_t) ggml_nelements(g.out);

    std::mt19937 rng(seed);
    std::vector<float> h;
    h.resize(ggml_nelements(q));     fill_uniform(h, rng, -1.0f, 1.0f);     l2_rows(h, D); ggml_backend_tensor_set(q, h.data(), 0, ggml_nbytes(q));
    h.resize(ggml_nelements(k));     fill_uniform(h, rng, -1.0f, 1.0f);     l2_rows(h, D); ggml_backend_tensor_set(k, h.data(), 0, ggml_nbytes(k));
    h.resize(ggml_nelements(v));     fill_uniform(h, rng, -1.0f, 1.0f);     ggml_backend_tensor_set(v, h.data(), 0, ggml_nbytes(v));
    h.resize(ggml_nelements(beta));  fill_uniform(h, rng, 0.05f, 0.98f);    ggml_backend_tensor_set(beta, h.data(), 0, ggml_nbytes(beta));
    h.resize(ggml_nelements(state)); fill_uniform(h, rng, -0.5f, 0.5f);     ggml_backend_tensor_set(state, h.data(), 0, ggml_nbytes(state));
    h.resize(ggml_nelements(decay)); fill_uniform(h, rng, -3.0f, -1e-3f);
    if (c.g_spike != 0.0f) {
        for (int64_t n = 0; n < N; ++n) {
            if ((n % c.T) % 5 == 3) {
                for (int64_t hh = 0; hh < c.H; ++hh) { h[n * c.H + hh] = c.g_spike; }
            }
        }
    }
    ggml_backend_tensor_set(decay, h.data(), 0, ggml_nbytes(decay));
    return true;
}

// runs the graph with the given path; returns false if the expected kernel family did not launch
bool run_path(const runner & rn, graph_run & g, int p, std::vector<float> * result) {
    const path_desc & pd = PATHS[p];
    if (result) {
        std::vector<uint32_t> nan_fill(g.n_out, 0x7fc00000u);
        ggml_backend_tensor_set(g.out, nan_fill.data(), 0, ggml_nbytes(g.out));
    }
    rn.set_override(pd.prefill, pd.tf32, pd.bf16);
    const int64_t before = pd.counter ? rn.count(rn.backend, pd.counter) : 0;
    const ggml_status st = ggml_backend_graph_compute(rn.backend, g.gf);
    ggml_backend_synchronize(rn.backend);
    const int64_t after = pd.counter ? rn.count(rn.backend, pd.counter) : 0;
    rn.set_override(-1, -1, -1);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed (%d) for path %s\n", (int) st, pd.name);
        return false;
    }
    if (result) {
        result->resize(g.n_out);
        ggml_backend_tensor_get(g.out, result->data(), 0, ggml_nbytes(g.out));
    }
    return pd.counter == nullptr || after > before;
}

struct cmp_result {
    double rel_attn = 0.0;
    double rel_state = 0.0;
    size_t nonfinite = 0;
};

cmp_result compare(const std::vector<float> & a, const std::vector<float> & ref, size_t n_attn) {
    cmp_result r;
    double num[2] = { 0.0, 0.0 }, den[2] = { 0.0, 0.0 };
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { ++r.nonfinite; continue; }
        const int s = i < n_attn ? 0 : 1;
        const double d = (double) a[i] - ref[i];
        num[s] += d * d;
        den[s] += (double) ref[i] * ref[i];
    }
    r.rel_attn  = std::sqrt(num[0] / std::max(den[0], 1e-300));
    r.rel_state = std::sqrt(num[1] / std::max(den[1], 1e-300));
    return r;
}

size_t count_nonfinite(const std::vector<float> & a) {
    size_t n = 0;
    for (float x : a) { n += !std::isfinite(x); }
    return n;
}

int run_parity(const runner & rn) {
    std::vector<gdp_case> cases;
    for (int64_t T : { 16, 17, 31, 32, 48, 63, 64, 512, 2048, 4096 }) {
        for (int64_t H : { 8, 24 }) {
            for (int64_t S : { 1, 2 }) {
                for (int64_t n_snap : { 1, 5 }) {
                    cases.push_back({ H, T, S, n_snap, 0.0f });
                }
            }
        }
    }
    for (float g : { -50.0f, -100.0f }) {
        for (int64_t T : { 17, 63, 512 }) {
            cases.push_back({ 24, T, 2, 1, g });
            cases.push_back({ 24, T, 1, 5, g });
        }
    }

    int n_fail = 0;
    uint32_t seed = 1234;
    printf("%-30s %-8s %11s %11s %11s %11s %6s  %s\n", "case", "path", "rel_attn", "rel_state", "rel_tf32_a", "rel_tf32_s", "nan", "verdict");
    for (const gdp_case & c : cases) {
        graph_run g;
        if (!build(g, rn, c, seed++)) { ++n_fail; continue; }
        char name[64];
        snprintf(name, sizeof(name), "H=%lld T=%lld S=%lld snap=%lld%s%s", (long long) c.H, (long long) c.T, (long long) c.S,
                (long long) c.n_snap, c.g_spike != 0.0f ? " g=" : "", c.g_spike != 0.0f ? std::to_string((int) c.g_spike).c_str() : "");

        std::vector<float> ref, tf32, out;
        if (!run_path(rn, g, P_SEQ, &ref) || count_nonfinite(ref) != 0) {
            printf("%-30s %-8s reference has %zu non-finite values  FAIL\n", name, "seq", count_nonfinite(ref));
            ++n_fail;
            continue;
        }
        const bool want_wy = wy_engages(c);
        const bool have_tf32 = run_path(rn, g, P_TF32, &tf32);
        for (int p : { P_TF32, P_BF3, P_BF4 }) {
            bool took = true;
            if (p == P_TF32) {
                out = tf32;
                took = have_tf32;
            } else {
                took = run_path(rn, g, p, &out);
            }
            const bool want = p == P_TF32 ? want_wy : bf16_engages(c);
            const cmp_result r = compare(out, ref, g.n_attn);
            cmp_result rt;
            const bool cmp_tf32 = p != P_TF32 && have_tf32 && want_wy;
            if (cmp_tf32) { rt = compare(out, tf32, g.n_attn); }
            bool ok = r.nonfinite == 0 && r.rel_attn <= REL_MAX && r.rel_state <= REL_MAX &&
                      (!cmp_tf32 || (rt.rel_attn <= REL_MAX && rt.rel_state <= REL_MAX));
            const char * why = "";
            if (took != want) {
                ok = false;
                why = want ? " (path not taken)" : " (path taken unexpectedly)";
            }
            n_fail += !ok;
            if (cmp_tf32) {
                printf("%-30s %-8s %11.3e %11.3e %11.3e %11.3e %6zu  %s%s\n", name, PATHS[p].name, r.rel_attn, r.rel_state,
                        rt.rel_attn, rt.rel_state, r.nonfinite, ok ? "PASS" : "FAIL", why);
            } else {
                printf("%-30s %-8s %11.3e %11.3e %11s %11s %6zu  %s%s%s\n", name, PATHS[p].name, r.rel_attn, r.rel_state,
                        "-", "-", r.nonfinite, ok ? "PASS" : "FAIL", why, took ? "" : " [fallback path]");
            }
        }
    }
    printf("parity: %s (%d failures)\n", n_fail == 0 ? "PASS" : "FAIL", n_fail);
    return n_fail;
}

void run_timing(const runner & rn) {
    constexpr int WARMUP = 3;
    constexpr int ITERS  = 20;
    printf("\n%-24s %-8s %10s %10s %12s\n", "shape (H=24 DV=64 S=1)", "path", "median_ms", "min_ms", "tok/s");
    for (int64_t T : { 512, 2048, 4096 }) {
        const gdp_case c = { 24, T, 1, 1, 0.0f };
        graph_run g;
        if (!build(g, rn, c, 99)) { continue; }
        for (int p = 0; p < N_PATHS; ++p) {
            bool took = true;
            for (int i = 0; i < WARMUP; ++i) { took = run_path(rn, g, p, nullptr) && took; }
            std::vector<double> ms;
            for (int i = 0; i < ITERS; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                run_path(rn, g, p, nullptr);
                const auto t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2];
            char shape[32];
            snprintf(shape, sizeof(shape), "T=%lld", (long long) T);
            printf("%-24s %-8s %10.3f %10.3f %12.0f%s\n", shape, PATHS[p].name, med, ms[0], (double) T / (med * 1e-3),
                    took ? "" : "  [path not taken]");
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int device = argc > 2 ? std::atoi(argv[2]) : 0;
    if (mode != "all" && mode != "parity" && mode != "timing") {
        fprintf(stderr, "usage: %s [parity|timing|all] [device]\n", argv[0]);
        return 2;
    }

    // one eager dispatch per compute, so every run reads the current override
#ifdef _WIN32
    _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
#endif

    runner rn;
    rn.backend = ggml_backend_cuda_init(device);
    if (rn.backend == nullptr) {
        fprintf(stderr, "no CUDA device %d\n", device);
        return 77;
    }
    ggml_backend_reg_t reg = ggml_backend_cuda_reg();
    rn.set_override = (set_override_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdp_wy_set_override");
    rn.count        = (count_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fusion_count");
    if (rn.set_override == nullptr || rn.count == nullptr) {
        fprintf(stderr, "CUDA backend lacks ggml_backend_cuda_gdp_wy_set_override / ggml_backend_cuda_fusion_count\n");
        ggml_backend_free(rn.backend);
        return 1;
    }

    int n_fail = 0;
    if (mode != "timing") {
        n_fail = run_parity(rn);
    }
    if (mode != "parity") {
        run_timing(rn);
    }

    rn.set_override(-1, -1, -1);
    ggml_backend_free(rn.backend);
    return n_fail == 0 ? 0 : 1;
}
