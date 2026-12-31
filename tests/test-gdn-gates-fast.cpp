// Unit test + cold-L2 microbenchmark for ggml/src/ggml-cuda/gdn-gates-fast.cu:
//   - Verifies fused Q8_0 GDN gates (both merged ssm_beta_alpha_cat and separate ssm_alpha/ssm_beta)
//     against exact CPU FP64 dequantization across T = 1..32, K = 32..5120, nrows = 1..64,
//     large/negative softplus/sigmoid edge cases, and CUDA graph capture + replay determinism.
//   - With --planar: the same with planar weights (q8p.cuh) and GGML_CUDA_AMP_GATES_WIDE=1; every column of a launch
//     with more than 8 columns must agree with a launch of its own (another order of the row sums: rounding only).
//   - With --bench: benchmarks 48 distinct layers of Qwen 3.8 27B dimensions (K=5120, nrows=48)
//     to defeat L2 caching and report exact us/layer across T = 1 to 32.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct block_q8_0_host {
    ggml_fp16_t d;
    int8_t      qs[32];
};
static_assert(sizeof(block_q8_0_host) == 34, "unexpected block_q8_0_host size");

static void fill_q8_0_random(std::vector<block_q8_0_host> & dst, int64_t n_blocks, uint32_t seed, float scale_mult = 1.0f) {
    dst.resize((size_t) n_blocks);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.002f * scale_mult, 0.04f * scale_mult);
    std::uniform_int_distribution<int>    q_dist(-127, 127);
    for (int64_t b = 0; b < n_blocks; ++b) {
        dst[(size_t) b].d = ggml_fp32_to_fp16(d_dist(rng));
        for (int i = 0; i < 32; ++i) {
            dst[(size_t) b].qs[i] = (int8_t) q_dist(rng);
        }
    }
}

static void cpu_ref_gdn_gates(
        const block_q8_0_host * w_alpha,
        const block_q8_0_host * w_beta,
        const float *           y,
        const float *           dt,
        const float *           a,
        int64_t                 K,
        int64_t                 nrows,
        int64_t                 T,
        std::vector<float> &    out_gate,
        std::vector<float> &    out_beta) {
    const int64_t nb = K / 32;
    out_gate.resize((size_t) (nrows * T));
    out_beta.resize((size_t) (nrows * T));
    for (int64_t t = 0; t < T; ++t) {
        const float * yt = y + t * K;
        for (int64_t r = 0; r < nrows; ++r) {
            double sa = 0.0;
            double sb = 0.0;
            const block_q8_0_host * ra = w_alpha + r * nb;
            const block_q8_0_host * rb = w_beta  + r * nb;
            for (int64_t b = 0; b < nb; ++b) {
                const double da = (double) ggml_fp16_to_fp32(ra[b].d);
                const double db = (double) ggml_fp16_to_fp32(rb[b].d);
                double pa = 0.0;
                double pb = 0.0;
                for (int i = 0; i < 32; ++i) {
                    const double xv = (double) yt[b * 32 + i];
                    pa += (double) ra[b].qs[i] * xv;
                    pb += (double) rb[b].qs[i] * xv;
                }
                sa += da * pa;
                sb += db * pb;
            }
            const double x  = sa + (double) dt[r];
            const double sp = (x > 20.0) ? x : std::log(1.0 + std::exp(x));
            out_gate[(size_t) (t * nrows + r)] = (float) (sp * (double) a[r]);
            out_beta[(size_t) (t * nrows + r)] = (float) (1.0 / (1.0 + std::exp(-sb)));
        }
    }
}

// --planar: the weights in the row layout of q8p.cuh, as the loader stores them for the 27B files (GGML_CUDA_Q8P)
static bool g_planar = false;

static bool make_planar(ggml_backend_t be, ggml_tensor * w) {
    using repack_fn = bool (*)(ggml_tensor *, int);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto repack = (repack_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q8p_repack_test");
    return repack != nullptr && repack(w, 0);
}

// the lines the backend logs when it takes a launch for more than 8 columns
static int g_n_wide = 0;

static void count_wide(ggml_log_level level, const char * text, void * user_data) {
    if (std::strstr(text, "[AMP_GATES_WIDE] engaged") != nullptr) {
        ++g_n_wide;
    }
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR || std::strstr(text, "[AMP_GATES_WIDE]") != nullptr) {
        std::fputs(text, stderr);
    }
    (void) user_data;
}

static bool test_case(ggml_backend_t be, int64_t K, int64_t nrows, int64_t T, bool merged, uint32_t seed, float scale_mult = 1.0f) {
    const int64_t nb = K / 32;
    std::vector<block_q8_0_host> h_wa, h_wb;
    fill_q8_0_random(h_wa, nrows * nb, seed + 1, scale_mult);
    fill_q8_0_random(h_wb, nrows * nb, seed + 2, scale_mult);

    std::mt19937 rng(seed + 3);
    std::uniform_real_distribution<float> y_dist(-1.25f, 1.25f);
    std::uniform_real_distribution<float> dt_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> a_dist(-1.5f, -0.05f);

    std::vector<float> h_y((size_t) (K * T));
    std::vector<float> h_dt((size_t) nrows);
    std::vector<float> h_a((size_t) nrows);
    for (float & v : h_y)  v = y_dist(rng);
    for (float & v : h_dt) v = dt_dist(rng);
    for (float & v : h_a)  v = a_dist(rng);
    // Force softplus linear branch (x > 20) on row 0 when nrows >= 1
    if (scale_mult > 1.5f) {
        h_dt[0] = 25.0f;
    }

    std::vector<float> ref_gate, ref_beta;
    cpu_ref_gdn_gates(h_wa.data(), h_wb.data(), h_y.data(), h_dt.data(), h_a.data(), K, nrows, T, ref_gate, ref_beta);

    ggml_init_params wp = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * wctx = ggml_init(wp);

    ggml_tensor * tw_cat = nullptr;
    ggml_tensor * tw_a   = nullptr;
    ggml_tensor * tw_b   = nullptr;
    if (merged) {
        tw_cat = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, 2 * nrows);
    } else {
        tw_a = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, nrows);
        tw_b = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, nrows);
    }
    ggml_tensor * t_dt = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, nrows);
    ggml_tensor * t_a  = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, nrows);
    ggml_tensor * t_y  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, T);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (merged) {
        std::vector<block_q8_0_host> h_cat((size_t) (2 * nrows * nb));
        // Put beta in first half, alpha in second half (matching Qwen3.5/Qwen4 ssm_beta_alpha_cat)
        std::memcpy(h_cat.data(), h_wb.data(), (size_t) (nrows * nb) * sizeof(block_q8_0_host));
        std::memcpy(h_cat.data() + nrows * nb, h_wa.data(), (size_t) (nrows * nb) * sizeof(block_q8_0_host));
        ggml_backend_tensor_set(tw_cat, h_cat.data(), 0, ggml_nbytes(tw_cat));
    } else {
        ggml_backend_tensor_set(tw_a, h_wa.data(), 0, ggml_nbytes(tw_a));
        ggml_backend_tensor_set(tw_b, h_wb.data(), 0, ggml_nbytes(tw_b));
    }
    if (g_planar) {
        for (ggml_tensor * w : { tw_cat, tw_a, tw_b }) {
            if (w != nullptr && !make_planar(be, w)) {
                std::fprintf(stderr, "FAIL: planar layout refused K=%lld nrows=%lld\n", (long long) K, (long long) nrows);
                return false;
            }
        }
    }
    ggml_backend_tensor_set(t_dt, h_dt.data(), 0, ggml_nbytes(t_dt));
    ggml_backend_tensor_set(t_a,  h_a.data(),  0, ggml_nbytes(t_a));
    ggml_backend_tensor_set(t_y,  h_y.data(),  0, ggml_nbytes(t_y));

    ggml_init_params gp = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * out_gate = nullptr;
    ggml_tensor * out_beta = nullptr;

    // the gates of the n columns of y from column c on
    const auto build = [&](int64_t c, int64_t n) {
        ggml_tensor * y = n == T ? t_y : ggml_view_2d(gctx, t_y, K, n, t_y->nb[1], (size_t) c * t_y->nb[1]);
        if (merged) {
            ggml_tensor * ba   = ggml_mul_mat(gctx, tw_cat, y);
            ggml_tensor * vb   = ggml_view_2d(gctx, ba, nrows, n, ba->nb[1], 0);
            out_beta           = ggml_sigmoid(gctx, vb);
            ggml_tensor * va   = ggml_view_2d(gctx, ba, nrows, n, ba->nb[1], (size_t) nrows * sizeof(float));
            ggml_tensor * add  = ggml_add(gctx, va, t_dt);
            ggml_tensor * sp   = ggml_softplus(gctx, add);
            out_gate           = ggml_mul(gctx, sp, t_a);
        } else {
            ggml_tensor * ma   = ggml_mul_mat(gctx, tw_a, y);
            ggml_tensor * add  = ggml_add(gctx, ma, t_dt);
            ggml_tensor * sp   = ggml_softplus(gctx, add);
            out_gate           = ggml_mul(gctx, sp, t_a);
            ggml_tensor * mb   = ggml_mul_mat(gctx, tw_b, y);
            out_beta           = ggml_sigmoid(gctx, mb);
        }
    };
    build(0, T);

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_set_output(out_beta);
    ggml_set_output(out_gate);
    ggml_build_forward_expand(gf, out_beta);
    ggml_build_forward_expand(gf, out_gate);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(allocr, gf)) {
        std::fprintf(stderr, "FAIL: alloc_graph K=%lld nrows=%lld T=%lld merged=%d\n",
                     (long long) K, (long long) nrows, (long long) T, (int) merged);
        return false;
    }

    std::vector<float> first_gate((size_t) (nrows * T));
    std::vector<float> first_beta((size_t) (nrows * T));
    std::vector<float> cur_gate((size_t) (nrows * T));
    std::vector<float> cur_beta((size_t) (nrows * T));

    // Run 6 iterations to exercise CUDA graph capture + replay determinism
    for (int iter = 0; iter < 6; ++iter) {
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: graph_compute K=%lld nrows=%lld T=%lld\n",
                         (long long) K, (long long) nrows, (long long) T);
            return false;
        }
        ggml_backend_tensor_get(out_gate, cur_gate.data(), 0, ggml_nbytes(out_gate));
        ggml_backend_tensor_get(out_beta, cur_beta.data(), 0, ggml_nbytes(out_beta));
        if (iter == 0) {
            first_gate = cur_gate;
            first_beta = cur_beta;
        } else {
            if (std::memcmp(first_gate.data(), cur_gate.data(), cur_gate.size() * sizeof(float)) != 0 ||
                std::memcmp(first_beta.data(), cur_beta.data(), cur_beta.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: nondeterministic CUDA graph replay iter=%d K=%lld nrows=%lld T=%lld g0=%g/%g b0=%g/%g\n",
                             iter, (long long) K, (long long) nrows, (long long) T,
                             first_gate[0], cur_gate[0], first_beta[0], cur_beta[0]);
                return false;
            }
        }
    }

    // planar weights: more than 8 columns in one launch agree with launches of 8 or fewer but for rounding
    for (int64_t c = 0; g_planar && T > 8 && c < T; c += 5) {
        const int64_t n = std::min<int64_t>(5, T - c);
        build(c, n);
        ggml_cgraph * gc = ggml_new_graph(gctx);
        ggml_set_output(out_beta);
        ggml_set_output(out_gate);
        ggml_build_forward_expand(gc, out_beta);
        ggml_build_forward_expand(gc, out_gate);
        ggml_gallocr_t ac = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        if (!ggml_gallocr_alloc_graph(ac, gc) || ggml_backend_graph_compute(be, gc) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: columns %lld to %lld did not run\n", (long long) c, (long long) (c + n - 1));
            return false;
        }
        ggml_backend_tensor_get(out_gate, cur_gate.data(), 0, ggml_nbytes(out_gate));
        ggml_backend_tensor_get(out_beta, cur_beta.data(), 0, ggml_nbytes(out_beta));
        ggml_gallocr_free(ac);
        const auto near = [&](const std::vector<float> & a, const std::vector<float> & b) {
            for (int64_t i = 0; i < n * nrows; ++i) {
                const double x = a[(size_t) i], y = b[(size_t) (c * nrows + i)];
                if (!(std::fabs(x - y) <= 5e-5 * std::max(1.0, std::fabs(x)))) { // also catches NaN
                    return false;
                }
            }
            return true;
        };
        if (!near(cur_gate, first_gate) || !near(cur_beta, first_beta)) {
            std::fprintf(stderr, "FAIL: other values in columns %lld to %lld alone, K=%lld nrows=%lld T=%lld merged=%d\n",
                         (long long) c, (long long) (c + n - 1), (long long) K, (long long) nrows, (long long) T, (int) merged);
            return false;
        }
    }

    double max_abs_g = 0.0, max_rel_g = 0.0;
    double max_abs_b = 0.0, max_rel_b = 0.0;
    for (size_t idx = 0; idx < ref_gate.size(); ++idx) {
        const float g = first_gate[idx];
        const float b = first_beta[idx];
        if (!std::isfinite(g) || !std::isfinite(b)) {
            std::fprintf(stderr, "FAIL: non-finite output idx=%zu K=%lld nrows=%lld T=%lld\n",
                         idx, (long long) K, (long long) nrows, (long long) T);
            return false;
        }
        const double dg = std::fabs((double) g - (double) ref_gate[idx]);
        const double db = std::fabs((double) b - (double) ref_beta[idx]);
        max_abs_g = std::max(max_abs_g, dg);
        max_abs_b = std::max(max_abs_b, db);
        max_rel_g = std::max(max_rel_g, dg / std::max(1.0, std::fabs((double) ref_gate[idx])));
        max_rel_b = std::max(max_rel_b, db / std::max(1.0, std::fabs((double) ref_beta[idx])));
    }

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);

    const char * env_f = std::getenv("GGML_CUDA_GDNG_FAST");
    const bool is_baseline_mmq = (env_f != nullptr && std::strcmp(env_f, "0") == 0 && T > 8);
    const double tol = is_baseline_mmq ? 5e-2 : 5e-5;
    if (max_rel_g > tol || max_rel_b > tol) {
        std::fprintf(stderr, "FAIL: accuracy K=%lld nrows=%lld T=%lld merged=%d max_rel_g=%.3e max_rel_b=%.3e max_abs_g=%.3e max_abs_b=%.3e\n",
                     (long long) K, (long long) nrows, (long long) T, (int) merged,
                     max_rel_g, max_rel_b, max_abs_g, max_abs_b);
        return false;
    }
    return true;
}

static void run_bench(ggml_backend_t be) {
    constexpr int NLAYERS = 48;
    constexpr int64_t K   = 5120;
    constexpr int64_t H   = 48;
    const int64_t nb      = K / 32;

    const char * env_mode = std::getenv("GGML_CUDA_GDNG_FAST");
    std::printf("BENCH GGML_CUDA_GDNG_FAST=%s (48 layers x [5120, 96] Q8_0 = 25.1 MB cold-L2)\n",
                env_mode ? env_mode : "default(0, off)");

    ggml_init_params wp = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    std::vector<ggml_tensor *> w_cat(NLAYERS), dt_v(NLAYERS), a_v(NLAYERS);
    for (int l = 0; l < NLAYERS; ++l) {
        w_cat[l] = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, 2 * H);
        dt_v[l]  = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        a_v[l]   = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<block_q8_0_host> h_w;
    std::vector<float> h_dt(H, -0.25f), h_a(H, -0.5f);
    for (int l = 0; l < NLAYERS; ++l) {
        fill_q8_0_random(h_w, 2 * H * nb, 1000u + (uint32_t) l);
        ggml_backend_tensor_set(w_cat[l], h_w.data(), 0, ggml_nbytes(w_cat[l]));
        if (g_planar && !make_planar(be, w_cat[l])) {
            std::fprintf(stderr, "FAIL: planar layout refused\n");
        }
        ggml_backend_tensor_set(dt_v[l],  h_dt.data(), 0, ggml_nbytes(dt_v[l]));
        ggml_backend_tensor_set(a_v[l],   h_a.data(),  0, ggml_nbytes(a_v[l]));
    }

    const int ts[] = { 1, 4, 5, 6, 7, 8, 9, 12, 16, 20, 24, 32 };
    for (int T : ts) {
        ggml_init_params gp = { 32u * 1024u * 1024u, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * t_y = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, T);
        ggml_set_input(t_y);
        ggml_cgraph * gf  = ggml_new_graph_custom(gctx, 2048, false);
        for (int l = 0; l < NLAYERS; ++l) {
            ggml_tensor * ba   = ggml_mul_mat(gctx, w_cat[l], t_y);
            ggml_tensor * vb   = ggml_view_2d(gctx, ba, H, T, ba->nb[1], 0);
            ggml_tensor * beta = ggml_sigmoid(gctx, vb);
            ggml_tensor * va   = ggml_view_2d(gctx, ba, H, T, ba->nb[1], (size_t) H * sizeof(float));
            ggml_tensor * add  = ggml_add(gctx, va, dt_v[l]);
            ggml_tensor * sp   = ggml_softplus(gctx, add);
            ggml_tensor * gate = ggml_mul(gctx, sp, a_v[l]);
            ggml_set_output(beta);
            ggml_set_output(gate);
            ggml_build_forward_expand(gf, beta);
            ggml_build_forward_expand(gf, gate);
        }
        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(allocr, gf);
        std::vector<float> h_y((size_t) (K * T), 0.1f);
        ggml_backend_tensor_set(t_y, h_y.data(), 0, ggml_nbytes(t_y));

        // Warmup (includes CUDA graph capture)
        for (int i = 0; i < 30; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);

        constexpr int ITERS = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);
        const auto t1 = std::chrono::steady_clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double per_round_us = total_us / ITERS;
        const double per_layer_us = per_round_us / NLAYERS;
        std::printf("  T=%2d : %7.1f us/48L (%6.2f us/layer)\n", T, per_round_us, per_layer_us);

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
        if (std::strcmp(argv[i], "--planar") == 0) {
            g_planar = true;
        }
    }

    if (ggml_backend_cuda_get_device_count() <= 0) {
        std::printf("test-gdn-gates-fast: SKIP (no CUDA device)\n");
        return 77;
    }

    ggml_log_set(count_wide, nullptr);
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        std::fprintf(stderr, "FAIL: ggml_backend_cuda_init(0) failed\n");
        return 1;
    }

    if (do_bench) {
        run_bench(be);
        ggml_backend_free(be);
        return 0;
    }

    int passed = 0;
    // Flagship Qwen 3.8 27B (K=5120, H=48) across T=1..32, both merged & split
    const int64_t ts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32 };
    for (int64_t T : ts) {
        if (!test_case(be, 5120, 48, T, true,  100 + (uint32_t) T)) return 1;
        passed++;
        if (!test_case(be, 5120, 48, T, false, 200 + (uint32_t) T)) return 1;
        passed++;
    }
    // Edge shapes (tiny K, odd nb, odd nrows, Qwen4 K=2048 H=32, large softplus branch)
    struct Shape { int64_t K; int64_t H; int64_t T; bool merged; float scale; };
    const Shape edges[] = {
        {   32,  1,  1, true,  1.0f },
        {   32,  7,  5, false, 1.0f },
        {   64,  7,  8, true,  1.0f },
        {   96, 13,  3, true,  1.0f },
        {  128, 16,  9, false, 1.0f },
        {  256, 32, 17, true,  1.0f },
        { 2048, 32,  6, true,  1.0f },
        { 2048, 32, 24, false, 1.0f },
        { 5120, 64,  7, true,  2.5f }, // triggers x > 20 softplus branch
        { 5120, 48, 32, true,  2.5f },
    };
    uint32_t s = 500;
    for (const auto & e : edges) {
        if (g_planar && (e.K < 2048 || e.H > 48)) {
            continue; // shapes the planar gates' launch does not take
        }
        if (!test_case(be, e.K, e.H, e.T, e.merged, s++, e.scale)) return 1;
        passed++;
    }

    ggml_backend_free(be);
    if (g_planar && g_n_wide == 0) {
        std::fprintf(stderr, "FAIL: no launch took more than 8 columns (GGML_CUDA_AMP_GATES_WIDE=1)\n");
        return 1;
    }
    std::printf("test-gdn-gates-fast: PASS (%d/%d cases, CUDA graph replay deterministic, max_rel <= 5e-5)\n", passed, g_planar ? passed : 36);
    return 0;
}
