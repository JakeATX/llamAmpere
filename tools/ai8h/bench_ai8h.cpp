#include "bwref_flush.cuh"
#include "ggml.h"
#include "ggml-ai8h.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-cuda/ai8a16.cuh"
#include "ggml-cuda/ai8-coop128.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void set_ai8h_env(const char * a16, const char * a16_id, const char * coop128, const char * act128 = nullptr) {
    setenv("GGML_CUDA_AI8H_A16", a16, 1);
    setenv("GGML_CUDA_AI8H_A16_ID", a16_id, 1);
    setenv("GGML_CUDA_AI8H_COOP128", coop128, 1);
    if (act128) {
        setenv("GGML_CUDA_AI8H_ACT128", act128, 1);
    } else {
        unsetenv("GGML_CUDA_AI8H_ACT128");
    }
}

static void fill_rand_normal(std::vector<float> & v, uint32_t seed, float stddev = 0.05f, bool outl100x = false) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, stddev);
    for (float & x : v) {
        x = nd(rng);
    }
    if (outl100x && !v.empty()) {
        const int stride = std::max(1, (int) (v.size() / 64));
        for (size_t i = 7; i < v.size(); i += (size_t) stride) {
            v[i] *= 100.0f;
        }
    }
}

static double sqnr_db(const std::vector<float> & ref, const std::vector<float> & got) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = r - (double) got[i];
        sig += r * r;
        err += d * d;
    }
    if (err == 0.0) return 120.0;
    return 10.0 * std::log10(sig / err);
}

static double max_abs_diff(const std::vector<float> & ref, const std::vector<float> & got) {
    double mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::fabs((double) ref[i] - (double) got[i]));
    }
    return mx;
}

static std::vector<uint8_t> quantize_pattern(enum ggml_type wtype, int64_t K, int64_t M_total, int64_t n_exp, uint32_t seed) {
    const size_t row_bytes = ggml_row_size(wtype, K);
    const size_t total_rows = (size_t) M_total * (size_t) n_exp;
    std::vector<uint8_t> out(total_rows * row_bytes);

    // Quantize up to 256 realistic distinct rows (multiple of 16) quickly and cycle across giant matrices.
    const int64_t seed_rows = std::min<int64_t>(total_rows, 256);
    std::vector<float> f32((size_t) seed_rows * K);
    fill_rand_normal(f32, seed, 1.0f / std::sqrt((float) K), false);

    std::vector<uint8_t> seed_q((size_t) seed_rows * row_bytes);
    ggml_quantize_chunk(wtype, f32.data(), seed_q.data(), 0, seed_rows, K, nullptr);

    const size_t chunk_bytes = seed_q.size();
    const size_t total_bytes = out.size();
    for (size_t off = 0; off < total_bytes; off += chunk_bytes) {
        const size_t n = std::min(chunk_bytes, total_bytes - off);
        std::memcpy(out.data() + off, seed_q.data(), n);
    }
    return out;
}

static bool run_dense_check(ggml_backend_t cpu, ggml_backend_t gpu, int M, int K, int N, uint32_t seed, bool exact_mode, const char * tag) {
    std::vector<float> wf((size_t) M * K);
    std::vector<float> xf((size_t) N * K);
    fill_rand_normal(wf, seed, 1.0f / std::sqrt((float) K), false);
    fill_rand_normal(xf, seed + 17, 1.0f, !exact_mode);

    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_AI8H, K) * (size_t) M);
    ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data(), wq.data(), 0, M, K, nullptr);

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, N);
        ggml_tensor * d = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> y((size_t) N * M);
        ggml_backend_tensor_get(d, y.data(), 0, y.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return y;
    };

    const std::vector<float> y_cpu = run_on(cpu);
    const std::vector<float> y_gpu = run_on(gpu);
    const double err  = max_abs_diff(y_cpu, y_gpu);
    const double sqnr = sqnr_db(y_cpu, y_gpu);
    const bool ok = exact_mode ? (err < 5e-4 && sqnr > 70.0) : (sqnr >= 39.5);
    std::printf("  [check %-18s] %dx%dx%d | max_abs=%.3e | SQNR=%.2f dB -> %s\n",
                tag, M, K, N, err, sqnr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_id_check(ggml_backend_t cpu, ggml_backend_t gpu, int M, int K, int n_exp, int n_ids, int n_tok, int ne11, uint32_t seed, bool exact_mode, const char * tag) {
    std::vector<float> wf((size_t) n_exp * M * K);
    std::vector<float> xf((size_t) ne11 * n_tok * K);
    fill_rand_normal(wf, seed, 1.0f / std::sqrt((float) K), false);
    fill_rand_normal(xf, seed + 31, 1.0f, !exact_mode);

    std::vector<int32_t> ids_host((size_t) n_ids * n_tok);
    std::mt19937 rng(seed + 99);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<int> pool(n_exp);
        for (int e = 0; e < n_exp; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int s = 0; s < n_ids; ++s) {
            ids_host[(size_t) t * n_ids + s] = (s == n_ids - 1 && (t % 3 == 1)) ? -1 : pool[s % n_exp];
        }
    }

    const size_t exp_bytes = ggml_row_size(GGML_TYPE_AI8H, K) * (size_t) M;
    std::vector<uint8_t> wq((size_t) n_exp * exp_bytes);
    for (int e = 0; e < n_exp; ++e) {
        ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data() + (size_t) e * M * K, wq.data() + (size_t) e * exp_bytes, 0, M, K, nullptr);
    }

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_AI8H, K, M, n_exp);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  K, ne11, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  n_ids, n_tok);
        ggml_tensor * d   = ggml_mul_mat_id(ctx, a, b, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> y((size_t) n_ids * n_tok * M);
        ggml_backend_tensor_get(d, y.data(), 0, y.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return y;
    };

    const std::vector<float> y_cpu = run_on(cpu);
    const std::vector<float> y_gpu = run_on(gpu);
    const double err  = max_abs_diff(y_cpu, y_gpu);
    const double sqnr = sqnr_db(y_cpu, y_gpu);
    const bool ok = exact_mode ? (err < 5e-4 && sqnr > 70.0) : (sqnr >= 39.5);
    std::printf("  [check %-18s] %dx%d E=%d K_top=%d T=%d ne11=%d | max_abs=%.3e | SQNR=%.2f dB -> %s\n",
                tag, M, K, n_exp, n_ids, n_tok, ne11, err, sqnr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_swiglu_and_bias_check(ggml_backend_t cpu, ggml_backend_t gpu, int M, int K, int N, uint32_t seed, bool exact_mode, const char * tag) {
    std::vector<float> wg_f((size_t) M * K);
    std::vector<float> wu_f((size_t) M * K);
    std::vector<float> xf((size_t) N * K);
    std::vector<float> bias_f((size_t) M);
    fill_rand_normal(wg_f, seed,      1.0f / std::sqrt((float) K), false);
    fill_rand_normal(wu_f, seed + 11, 1.0f / std::sqrt((float) K), false);
    fill_rand_normal(xf,   seed + 23, 1.0f, !exact_mode);
    fill_rand_normal(bias_f, seed + 37, 0.1f, false);

    const size_t wbytes = ggml_row_size(GGML_TYPE_AI8H, K) * (size_t) M;
    std::vector<uint8_t> wg_q(wbytes), wu_q(wbytes);
    ggml_quantize_chunk(GGML_TYPE_AI8H, wg_f.data(), wg_q.data(), 0, M, K, nullptr);
    ggml_quantize_chunk(GGML_TYPE_AI8H, wu_f.data(), wu_q.data(), 0, M, K, nullptr);

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 2048, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * wg   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, M);
        ggml_tensor * wu   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, M);
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, N);
        ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  M);
        // Pattern 1: MUL_MAT(gate) + MUL_MAT(up) + SWIGLU (exact pattern that previously triggered mmvq fusion abort)
        ggml_tensor * g_mm = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * u_mm = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * glu  = ggml_swiglu_split(ctx, g_mm, u_mm);
        // Pattern 2: MUL_MAT + ADD (bias fusion pattern)
        ggml_tensor * u_b  = ggml_add(ctx, ggml_mul_mat(ctx, wu, x), bias);
        ggml_tensor * out  = ggml_add(ctx, glu, u_b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(wg,   wg_q.data(),   0, wg_q.size());
        ggml_backend_tensor_set(wu,   wu_q.data(),   0, wu_q.size());
        ggml_backend_tensor_set(x,    xf.data(),     0, xf.size() * sizeof(float));
        ggml_backend_tensor_set(bias, bias_f.data(), 0, bias_f.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> y((size_t) N * M);
        ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return y;
    };

    const std::vector<float> y_cpu = run_on(cpu);
    const std::vector<float> y_gpu = run_on(gpu);
    const double err  = max_abs_diff(y_cpu, y_gpu);
    const double sqnr = sqnr_db(y_cpu, y_gpu);
    const bool ok = exact_mode ? (err < 5e-4 && sqnr > 70.0) : (sqnr >= 39.5);
    std::printf("  [check %-18s] %dx%dx%d | max_abs=%.3e | SQNR=%.2f dB -> %s\n",
                tag, M, K, N, err, sqnr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_dense_3d_check(ggml_backend_t cpu, ggml_backend_t gpu, int M, int K, int ne11, int ne12, int ne13, uint32_t seed, bool exact_mode, const char * tag) {
    const int N = ne11 * ne12 * ne13;
    std::vector<float> wf((size_t) M * K);
    std::vector<float> xf((size_t) N * K);
    fill_rand_normal(wf, seed, 1.0f / std::sqrt((float) K), false);
    fill_rand_normal(xf, seed + 19, 1.0f, !exact_mode);

    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_AI8H, K) * (size_t) M);
    ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data(), wq.data(), 0, M, K, nullptr);

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, M);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  K, ne11, ne12, ne13);
        ggml_tensor * d = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> y((size_t) N * M);
        ggml_backend_tensor_get(d, y.data(), 0, y.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return y;
    };

    const std::vector<float> y_cpu = run_on(cpu);
    const std::vector<float> y_gpu = run_on(gpu);
    const double err  = max_abs_diff(y_cpu, y_gpu);
    const double sqnr = sqnr_db(y_cpu, y_gpu);
    const bool ok = exact_mode ? (err < 5e-4 && sqnr > 70.0) : (sqnr >= 39.5);
    std::printf("  [check %-20s] %dx%dx(%d,%d,%d) | max_abs=%.3e | SQNR=%.2f dB -> %s\n",
                tag, M, K, ne11, ne12, ne13, err, sqnr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_group_check(
        ggml_backend_t cpu,
        ggml_backend_t gpu,
        const std::vector<int> & Ms,
        int K,
        uint32_t seed,
        const char * tag) {
    const int n = (int) Ms.size();
    std::vector<float> xf((size_t) K);
    fill_rand_normal(xf, seed + 13, 1.0f, false);

    std::vector<std::vector<uint8_t>> wqs(n);
    for (int k = 0; k < n; ++k) {
        std::vector<float> wf((size_t) Ms[k] * K);
        fill_rand_normal(wf, seed + 100 * (k + 1), 1.0f / std::sqrt((float) K), false);
        wqs[k].resize(ggml_row_size(GGML_TYPE_AI8H, K) * (size_t) Ms[k]);
        ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data(), wqs[k].data(), 0, Ms[k], K, nullptr);
    }

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * (size_t) (4 * n + 8) + ggml_graph_overhead() + 2048, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        std::vector<ggml_tensor *> ws(n), ys(n);
        for (int k = 0; k < n; ++k) {
            ws[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, Ms[k]);
            ys[k] = ggml_mul_mat(ctx, ws[k], x);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
        for (int k = 0; k < n; ++k) {
            ggml_backend_tensor_set(ws[k], wqs[k].data(), 0, wqs[k].size());
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int k = 0; k < n; ++k) {
            ggml_build_forward_expand(gf, ys[k]);
        }
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> all_y;
        for (int k = 0; k < n; ++k) {
            const size_t off = all_y.size();
            all_y.resize(off + (size_t) Ms[k]);
            ggml_backend_tensor_get(ys[k], all_y.data() + off, 0, (size_t) Ms[k] * sizeof(float));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return all_y;
    };

    const std::vector<float> y_cpu = run_on(cpu);
    const std::vector<float> y_gpu = run_on(gpu);
    const double err  = max_abs_diff(y_cpu, y_gpu);
    const double sqnr = sqnr_db(y_cpu, y_gpu);
    const bool ok = (err < 5e-4 && sqnr > 70.0);
    std::printf("  [check %-20s] n=%d K=%d total_M=%zu | max_abs=%.3e | SQNR=%.2f dB -> %s\n",
                tag, n, K, y_cpu.size(), err, sqnr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_all_checks(ggml_backend_t cpu, ggml_backend_t gpu) {
    std::printf("\n=== GPU vs CPU Correctness & Fire-Counter Checks ===\n");
    bool ok = true;

    // 1. Kill-switch reference mode (all switches explicitly 0)
    set_ai8h_env("0", "0", "0");
    unsetenv("GGML_CUDA_AI8H_INLINE_WHT");
    unsetenv("GGML_CUDA_AI8H_A16_DENSE_MAXT");
    unsetenv("GGML_CUDA_AI8H_A16_ID_MAXT");
    unsetenv("GGML_CUDA_AI8H_A16_MAXT");
    unsetenv("GGML_CUDA_AI8H_SPLITK");
    unsetenv("GGML_CUDA_AI8H_GROUP");
    unsetenv("GGML_CUDA_AI8H_SWIGLU");
    ggml_cuda_ai8a16_reset_fire_count();
    ggml_cuda_ai8_coop128_reset_fire_count();
    ok &= run_dense_check(cpu, gpu, 64, 1152, 5, 1001, true, "ref_dense_1152");
    ok &= run_id_check(cpu, gpu, 64, 1152, 8, 4, 3, 1, 1002, true, "ref_id_1152");
    const uint64_t ref_f = ggml_cuda_ai8a16_fire_count(2);
    if (ref_f != 2 || ggml_cuda_ai8a16_fire_count(0) != 0 || ggml_cuda_ai8a16_fire_count(1) != 0) {
        std::fprintf(stderr, "[FAIL] ref mode fire counts wrong: dense=%llu id=%llu ref=%llu\n",
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(0),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(1),
                     (unsigned long long) ref_f);
        ok = false;
    }

    // 2. Fast decode AI8A16 inline-WHT (T=1 balanced RW=1/2/4 & KW=2/3/4, plus fallback T=2..8 via DENSE_MAXT=8)
    set_ai8h_env("1", "1", "0");
    setenv("GGML_CUDA_AI8H_INLINE_WHT", "1", 1);
    setenv("GGML_CUDA_AI8H_A16_DENSE_MAXT", "8", 1);
    ggml_cuda_ai8a16_reset_fire_count();
    ggml_cuda_ai8_coop128_reset_fire_count();
    ok &= run_dense_check(cpu, gpu,  256, 1152, 1, 2001, true, "inl_d_1152_T1");
    ok &= run_dense_check(cpu, gpu, 2304, 2304, 1, 2002, true, "inl_d_2304_KW3_T1");
    ok &= run_dense_check(cpu, gpu, 2560, 2560, 1, 2003, true, "inl_d_2560_KW2_T1");
    ok &= run_dense_check(cpu, gpu, 4096, 2560, 1, 2004, true, "inl_d_4096_KW2_T1");
    ok &= run_dense_check(cpu, gpu, 9216, 2560, 1, 2005, true, "inl_d_9216_RW4_T1");
    ok &= run_dense_check(cpu, gpu, 4096, 2560, 4, 2006, true, "inl_d_q35_KW2_T4");
    ok &= run_dense_check(cpu, gpu,  256, 2304, 5, 2007, true, "inl_d_2304_T5");
    ok &= run_dense_check(cpu, gpu,  256, 1152, 7, 2008, true, "inl_d_1152_T7");
    ok &= run_dense_check(cpu, gpu, 4096, 1152, 8, 2009, true, "inl_d_M4096_T8");
    ok &= run_dense_check(cpu, gpu, 4096, 2304, 8, 2010, true, "inl_d_2304_T8");
    ok &= run_dense_3d_check(cpu, gpu, 256, 2304, 2, 3, 1, 2011, true, "inl_d_3d_2x3");
    ok &= run_dense_3d_check(cpu, gpu, 256, 1152, 2, 2, 2, 2012, true, "inl_d_4d_2x2x2");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8, 1, 1, 2013, true, "inl_id_1152_T1");
    ok &= run_id_check(cpu, gpu, 256, 2304, 16, 8, 1, 1, 2014, true, "inl_id_2304_T1");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8, 5, 8, 2015, true, "inl_id_1152_T5d");
    ok &= run_id_check(cpu, gpu, 256, 2304, 16, 8, 8, 1, 2016, true, "inl_id_2304_T8u");
    if (ggml_cuda_ai8a16_fire_count(0) != 12 || ggml_cuda_ai8a16_fire_count(1) != 4 || ggml_cuda_ai8a16_fire_count(2) != 0) {
        std::fprintf(stderr, "[FAIL] AI8A16 inline fire counts unexpected: d=%llu id=%llu ref=%llu\n",
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(0),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(1),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(2));
        ok = false;
    }

    // 2b. Inline-WHT kill switch (GGML_CUDA_AI8H_INLINE_WHT=0 -> separate k_ai8h_rotate_fp32)
    setenv("GGML_CUDA_AI8H_INLINE_WHT", "0", 1);
    ok &= run_dense_check(cpu, gpu, 256, 2304, 1, 2021, true, "sep_d_2304_T1");
    ok &= run_dense_check(cpu, gpu, 256, 2304, 5, 2022, true, "sep_d_2304_T5");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8, 5, 8, 2023, true, "sep_id_1152_T5");
    unsetenv("GGML_CUDA_AI8H_INLINE_WHT");
    unsetenv("GGML_CUDA_AI8H_A16_DENSE_MAXT");

    // 3. Production defaults:
    //    - Dense T=1 -> inline AI8A16 (plus fused SwiGLU & grouped QKV/Gate)
    //    - Dense T>=2 -> coop128 (TILE_32x16 for T=2..16, TILE_64x64 for large-W T=33..64, etc.)
    //    - MoE T=1..8 -> inline AI8A16_ID, MoE T>=9 -> coop128_id
    unsetenv("GGML_CUDA_AI8H_A16");
    unsetenv("GGML_CUDA_AI8H_A16_ID");
    unsetenv("GGML_CUDA_AI8H_COOP128");
    unsetenv("GGML_CUDA_AI8H_ACT128");
    ggml_cuda_ai8a16_reset_fire_count();
    ggml_cuda_ai8_coop128_reset_fire_count();
    ok &= run_dense_check(cpu, gpu,  256, 1152,   2, 3000, false, "coop_s128_T2");
    ok &= run_dense_check(cpu, gpu,  256, 2304,   3, 3001, false, "coop_s128_T3");
    ok &= run_dense_check(cpu, gpu,  256, 2560,   5, 3002, false, "coop_s128_T5");
    ok &= run_dense_check(cpu, gpu,  512, 2560,   8, 3003, false, "coop_s128_T8");
    ok &= run_dense_check(cpu, gpu,  256, 1152,  16, 3004, false, "coop_s128_T16");
    ok &= run_dense_check(cpu, gpu,  256, 2304,  32, 3005, false, "coop_s128_T32");
    ok &= run_dense_check(cpu, gpu,  512, 2304,  48, 3006, false, "coop_s128_T48");
    ok &= run_dense_check(cpu, gpu, 2560, 9216,  48, 3007, false, "coop_64x64_T48");
    ok &= run_dense_check(cpu, gpu, 2560, 9216,  64, 3008, false, "coop_64x64_T64");
    ok &= run_dense_check(cpu, gpu,  512, 2304,  80, 3009, false, "coop_s128_T80");
    ok &= run_dense_check(cpu, gpu,  512, 2304,  96, 3010, false, "coop_s128_T96");
    ok &= run_dense_check(cpu, gpu,  512, 2304, 128, 3011, false, "coop_s128_T128");
    ok &= run_dense_check(cpu, gpu, 2560, 2560, 512, 3012, false, "coop_128x64_q35");
    ok &= run_dense_3d_check(cpu, gpu, 256, 2304, 12, 4, 1, 3013, false, "coop_3d_12x4");
    ok &= run_dense_3d_check(cpu, gpu, 256, 1152, 12, 4, 2, 3014, false, "coop_4d_12x4x2");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8,  16, 1, 3015, false, "coop_id_T16");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8,  48, 1, 3016, false, "coop_id_T48");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8,  64, 8, 3017, false, "coop_id_T64_d");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8,  96, 1, 3018, false, "coop_id_T96");
    ok &= run_id_check(cpu, gpu, 256, 1152, 16, 8, 128, 8, 3019, false, "coop_id_T128_d");
    ok &= run_swiglu_and_bias_check(cpu, gpu,  256, 1152, 1,  3020, true,  "swiglu_bias_T1");
    ok &= run_swiglu_and_bias_check(cpu, gpu, 1024, 2560, 1,  3021, true,  "swiglu_q35_T1");
    ok &= run_swiglu_and_bias_check(cpu, gpu,  256, 1152, 16, 3022, false, "swiglu_bias_T16");
    ok &= run_group_check(cpu, gpu, { 8192, 4096, 32, 32 }, 2560, 3023, "grp_qkv_gate_ab");
    ok &= run_group_check(cpu, gpu, { 8192, 1024, 1024 },   2560, 3024, "grp_q_k_v");
    ok &= run_group_check(cpu, gpu, { 256, 256 },           1152, 3025, "grp_rb128_pair");
    // Expected default fires:
    //   coop_d  = 15 dense checks + 3 matmuls in swiglu_bias_T16 = 18
    //   coop_id = 5 MoE checks
    //   a16_d   = 2 standalone u_b matmuls in swiglu_*_T1 (1 each)
    //   a16_grp = 3 group checks
    //   a16_glu = 2 fused SwiGLU checks (swiglu_bias_T1 & swiglu_q35_T1)
    if (ggml_cuda_ai8_coop128_fire_count(0) != 18 || ggml_cuda_ai8_coop128_fire_count(1) != 5 ||
            ggml_cuda_ai8a16_fire_count(0) != 2 || ggml_cuda_ai8a16_fire_count(2) != 0 ||
            ggml_cuda_ai8a16_fire_count(3) != 3 || ggml_cuda_ai8a16_fire_count(4) != 2) {
        std::fprintf(stderr, "[FAIL] Default fire counts unexpected: coop_d=%llu coop_id=%llu a16_d=%llu ref=%llu grp=%llu glu=%llu\n",
                     (unsigned long long) ggml_cuda_ai8_coop128_fire_count(0),
                     (unsigned long long) ggml_cuda_ai8_coop128_fire_count(1),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(0),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(2),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(3),
                     (unsigned long long) ggml_cuda_ai8a16_fire_count(4));
        ok = false;
    }

    // 4. Split-K non-divisible n_units regression (n_units=5, split_k=4) + optional A8_H_s32 override
    setenv("GGML_CUDA_AI8H_SPLITK", "4", 1);
    ok &= run_dense_check(cpu, gpu, 144, 640, 29, 3026, false, "coop_splitk_5u4s");
    unsetenv("GGML_CUDA_AI8H_SPLITK");

    set_ai8h_env("1", "1", "1", "0");
    ok &= run_dense_check(cpu, gpu, 256, 2304, 128, 3027, false, "coop_s32_T128");
    set_ai8h_env("1", "1", "1", nullptr);
    return ok;
}

static double median_of(std::vector<double> & v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct BenchMetrics {
    double us;
    double gbps;
    double tops;
    uint64_t fires;
};

static BenchMetrics bench_dense(
        ggml_backend_t gpu,
        bwref_ctx * br,
        enum ggml_type wtype,
        int M,
        int K,
        int T,
        int iters,
        bool is_ai8h) {
    ggml_backend_buffer_type_t w_buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_init_params gp_w = { ggml_tensor_overhead() * 4 + 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(gp_w);
    ggml_tensor * a = ggml_new_tensor_2d(ctx_w, wtype, K, M);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, w_buft);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> w_bytes = quantize_pattern(wtype, K, M, 1, 5001 + (uint32_t) wtype);
    ggml_backend_tensor_set(a, w_bytes.data(), 0, w_bytes.size());

    ggml_init_params gp_c = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
    ggml_context * ctx_c = ggml_init(gp_c);
    ggml_tensor * b = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K, T);
    ggml_tensor * d = ggml_mul_mat(ctx_c, a, b);
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, gpu);

    std::vector<float> xf((size_t) T * K);
    fill_rand_normal(xf, 6001, 1.0f, true);
    ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx_c);
    ggml_build_forward_expand(gf, d);

    void * stream = ggml_cuda_ai8h_backend_stream(gpu);
    for (int w = 0; w < 3; ++w) {
        bwref_flush_l2(br);
        ggml_backend_graph_compute(gpu, gf);
    }
    ggml_backend_synchronize(gpu);

    ggml_cuda_ai8a16_reset_fire_count();
    ggml_cuda_ai8_coop128_reset_fire_count();

    std::vector<double> times(iters);
    for (int it = 0; it < iters; ++it) {
        bwref_flush_l2(br);
        bwref_timer_start(br, stream);
        ggml_backend_graph_compute(gpu, gf);
        times[it] = bwref_timer_stop_us(br, stream);
    }

    const uint64_t fires = is_ai8h
        ? (ggml_cuda_ai8a16_fire_count(0) + ggml_cuda_ai8_coop128_fire_count(0))
        : 0;

    const double us = median_of(times);
    const double bytes = (double) ggml_nbytes(a) + (double) T * K * 4.0 + (double) T * M * 4.0;
    const double flops = 2.0 * (double) M * (double) K * (double) T;
    const double gbps = (bytes / 1e9) / (us / 1e6);
    const double tops = (flops / 1e12) / (us / 1e6);

    ggml_backend_buffer_free(buf_c);
    ggml_free(ctx_c);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return { us, gbps, tops, fires };
}

static BenchMetrics bench_moe(
        ggml_backend_t gpu,
        bwref_ctx * br,
        enum ggml_type wtype,
        int M,
        int K,
        int n_exp,
        int n_ids,
        int T,
        int ne11,
        int iters,
        bool is_ai8h) {
    ggml_backend_buffer_type_t w_buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_init_params gp_w = { ggml_tensor_overhead() * 4 + 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(gp_w);
    ggml_tensor * a = ggml_new_tensor_3d(ctx_w, wtype, K, M, n_exp);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, w_buft);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> w_bytes = quantize_pattern(wtype, K, M, n_exp, 7001 + (uint32_t) wtype);
    ggml_backend_tensor_set(a, w_bytes.data(), 0, w_bytes.size());

    ggml_init_params gp_c = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
    ggml_context * ctx_c = ggml_init(gp_c);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, K, ne11, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, n_ids, T);
    ggml_tensor * d   = ggml_mul_mat_id(ctx_c, a, b, ids);
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, gpu);

    std::vector<float> xf((size_t) ne11 * T * K);
    fill_rand_normal(xf, 8001, 1.0f, true);
    ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));

    std::vector<int32_t> ids_host((size_t) n_ids * T);
    std::mt19937 rng(9001);
    std::vector<bool> used_exp(n_exp, false);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pool(n_exp);
        for (int e = 0; e < n_exp; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int s = 0; s < n_ids; ++s) {
            ids_host[(size_t) t * n_ids + s] = pool[s];
            used_exp[pool[s]] = true;
        }
    }
    int unique_e = 0;
    for (bool u : used_exp) if (u) ++unique_e;
    ggml_backend_tensor_set(ids, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx_c);
    ggml_build_forward_expand(gf, d);

    void * stream = ggml_cuda_ai8h_backend_stream(gpu);
    for (int w = 0; w < 3; ++w) {
        bwref_flush_l2(br);
        ggml_backend_graph_compute(gpu, gf);
    }
    ggml_backend_synchronize(gpu);

    ggml_cuda_ai8a16_reset_fire_count();
    ggml_cuda_ai8_coop128_reset_fire_count();

    std::vector<double> times(iters);
    for (int it = 0; it < iters; ++it) {
        bwref_flush_l2(br);
        bwref_timer_start(br, stream);
        ggml_backend_graph_compute(gpu, gf);
        times[it] = bwref_timer_stop_us(br, stream);
    }

    const uint64_t fires = is_ai8h
        ? (ggml_cuda_ai8a16_fire_count(1) + ggml_cuda_ai8_coop128_fire_count(1))
        : 0;

    const double us = median_of(times);
    const size_t exp_bytes = (size_t) M * ggml_row_size(wtype, K);
    const double bytes = (double) unique_e * (double) exp_bytes + (double) (ne11 * T) * K * 4.0 + (double) (n_ids * T) * M * 4.0;
    const double flops = 2.0 * (double) M * (double) K * (double) (n_ids * T);
    const double gbps = (bytes / 1e9) / (us / 1e6);
    const double tops = (flops / 1e12) / (us / 1e6);

    ggml_backend_buffer_free(buf_c);
    ggml_free(ctx_c);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return { us, gbps, tops, fires };
}

static BenchMetrics bench_swiglu_t1(
        ggml_backend_t gpu,
        bwref_ctx * br,
        enum ggml_type wtype,
        int M,
        int K,
        int iters) {
    ggml_backend_buffer_type_t w_buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_init_params gp_w = { ggml_tensor_overhead() * 6 + 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(gp_w);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx_w, wtype, K, M);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx_w, wtype, K, M);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, w_buft);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> wg_b = quantize_pattern(wtype, K, M, 1, 5101 + (uint32_t) wtype);
    std::vector<uint8_t> wu_b = quantize_pattern(wtype, K, M, 1, 5201 + (uint32_t) wtype);
    ggml_backend_tensor_set(wg, wg_b.data(), 0, wg_b.size());
    ggml_backend_tensor_set(wu, wu_b.data(), 0, wu_b.size());

    ggml_init_params gp_c = { ggml_tensor_overhead() * 12 + ggml_graph_overhead() + 1024, nullptr, true };
    ggml_context * ctx_c = ggml_init(gp_c);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K, 1);
    ggml_tensor * g_mm = ggml_mul_mat(ctx_c, wg, x);
    ggml_tensor * u_mm = ggml_mul_mat(ctx_c, wu, x);
    ggml_tensor * glu  = ggml_swiglu_split(ctx_c, g_mm, u_mm);
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, gpu);

    std::vector<float> xf((size_t) K);
    fill_rand_normal(xf, 6101, 1.0f, true);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx_c);
    ggml_build_forward_expand(gf, glu);

    void * stream = ggml_cuda_ai8h_backend_stream(gpu);
    for (int w = 0; w < 3; ++w) {
        bwref_flush_l2(br);
        ggml_backend_graph_compute(gpu, gf);
    }
    ggml_backend_synchronize(gpu);

    std::vector<double> times(iters);
    for (int it = 0; it < iters; ++it) {
        bwref_flush_l2(br);
        bwref_timer_start(br, stream);
        ggml_backend_graph_compute(gpu, gf);
        times[it] = bwref_timer_stop_us(br, stream);
    }

    const double us = median_of(times);
    const double bytes = 2.0 * (double) ggml_nbytes(wg) + (double) K * 4.0 + (double) M * 4.0;
    const double flops = 4.0 * (double) M * (double) K;
    const double gbps = (bytes / 1e9) / (us / 1e6);
    const double tops = (flops / 1e12) / (us / 1e6);

    ggml_backend_buffer_free(buf_c);
    ggml_free(ctx_c);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return { us, gbps, tops, 0 };
}

static BenchMetrics bench_group_t1(
        ggml_backend_t gpu,
        bwref_ctx * br,
        enum ggml_type wtype,
        const std::vector<int> & Ms,
        int K,
        int iters) {
    const int n = (int) Ms.size();
    ggml_backend_buffer_type_t w_buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_init_params gp_w = { ggml_tensor_overhead() * (size_t) (n + 4) + 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(gp_w);
    std::vector<ggml_tensor *> ws(n);
    for (int k = 0; k < n; ++k) {
        ws[k] = ggml_new_tensor_2d(ctx_w, wtype, K, Ms[k]);
    }
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, w_buft);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    double w_bytes_total = 0.0;
    int64_t M_total = 0;
    for (int k = 0; k < n; ++k) {
        std::vector<uint8_t> wb = quantize_pattern(wtype, K, Ms[k], 1, 5301 + 17 * k + (uint32_t) wtype);
        ggml_backend_tensor_set(ws[k], wb.data(), 0, wb.size());
        w_bytes_total += (double) ggml_nbytes(ws[k]);
        M_total += Ms[k];
    }

    ggml_init_params gp_c = { ggml_tensor_overhead() * (size_t) (2 * n + 8) + ggml_graph_overhead() + 1024, nullptr, true };
    ggml_context * ctx_c = ggml_init(gp_c);
    ggml_tensor * x = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K, 1);
    std::vector<ggml_tensor *> ys(n);
    for (int k = 0; k < n; ++k) {
        ys[k] = ggml_mul_mat(ctx_c, ws[k], x);
    }
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, gpu);

    std::vector<float> xf((size_t) K);
    fill_rand_normal(xf, 6201, 1.0f, true);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx_c);
    for (int k = 0; k < n; ++k) {
        ggml_build_forward_expand(gf, ys[k]);
    }

    void * stream = ggml_cuda_ai8h_backend_stream(gpu);
    for (int w = 0; w < 3; ++w) {
        bwref_flush_l2(br);
        ggml_backend_graph_compute(gpu, gf);
    }
    ggml_backend_synchronize(gpu);

    std::vector<double> times(iters);
    for (int it = 0; it < iters; ++it) {
        bwref_flush_l2(br);
        bwref_timer_start(br, stream);
        ggml_backend_graph_compute(gpu, gf);
        times[it] = bwref_timer_stop_us(br, stream);
    }

    const double us = median_of(times);
    const double bytes = w_bytes_total + (double) K * 4.0 + (double) M_total * 4.0;
    const double flops = 2.0 * (double) M_total * (double) K;
    const double gbps = (bytes / 1e9) / (us / 1e6);
    const double tops = (flops / 1e12) / (us / 1e6);

    ggml_backend_buffer_free(buf_c);
    ggml_free(ctx_c);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return { us, gbps, tops, 0 };
}

int main(int argc, char ** argv) {
    bool check_only = false;
    int iters = 15;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-only") == 0) check_only = true;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!gpu) {
        std::fprintf(stderr, "Failed to init CUDA backend 0\n");
        return 1;
    }

    bwref_print_device(0);
    bwref_ctx * br = bwref_init(0);
    const double bwref = bwref_measure_gbps(br, 20);
    std::printf("L2-flushed BWREF (read-only HBM ceiling): %.1f GB/s\n", bwref);

    if (!run_all_checks(cpu, gpu)) {
        std::fprintf(stderr, "CORRECTNESS CHECKS FAILED!\n");
        bwref_free(br);
        ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return 1;
    }
    if (check_only) {
        bwref_free(br);
        ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return 0;
    }

    set_ai8h_env("1", "1", "1", nullptr);

    std::printf("\n=== Dense L2-Flushed Benchmark: AI8H vs Q8_0 ===\n");
    std::printf("%-14s %5s | %9s %7s %6s %6s | %9s %7s %6s | %7s\n",
                "Shape (MxK)", "T", "AI8H us", "GB/s", "%BW", "TOPS", "Q8_0 us", "GB/s", "TOPS", "Speedup");
    struct DenseShape { int M; int K; std::vector<int> Ts; };
    const std::vector<DenseShape> dense_shapes = {
        {   8192, 8192, { 1, 4, 5, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 256, 512, 2048 } },
        {   2304, 2304, { 1, 4, 5, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 256, 512, 2048 } },
        {   2560, 2560, { 1, 4, 5, 8, 16, 32, 48, 64, 96, 128 } },
        {   9216, 2560, { 1, 4, 5, 8, 16, 32, 48, 64, 96, 128 } },
        {   2560, 9216, { 1, 4, 5, 8, 16, 32, 48, 64, 96, 128, 512 } },
        { 248320, 2304, { 1, 4, 5, 8, 16, 32, 48, 64, 96, 128, 512 } },
    };
    for (const auto & sh : dense_shapes) {
        for (int T : sh.Ts) {
            const auto ai = bench_dense(gpu, br, GGML_TYPE_AI8H, sh.M, sh.K, T, iters, true);
            const auto q8 = bench_dense(gpu, br, GGML_TYPE_Q8_0, sh.M, sh.K, T, iters, false);
            // Note: CUDA graph replay does not increment host-side fire counters;
            // dispatch is already verified in the ungraphed check suite above.
            char sname[32];
            std::snprintf(sname, sizeof(sname), "%dx%d", sh.M, sh.K);
            std::printf("%-14s %5d | %9.1f %7.1f %5.1f%% %6.1f | %9.1f %7.1f %6.1f | %6.2fx\n",
                        sname, T, ai.us, ai.gbps, 100.0 * ai.gbps / bwref, ai.tops,
                        q8.us, q8.gbps, q8.tops, q8.us / ai.us);
        }
    }

    std::printf("\n=== Qwen3.5-4B Decode T=1 Fused/Grouped Patterns: AI8H vs Q8_0 ===\n");
    std::printf("%-22s | %9s %7s %6s | %9s %7s | %7s\n",
                "Pattern (T=1)", "AI8H us", "GB/s", "%BW", "Q8_0 us", "GB/s", "Speedup");
    {
        const auto ai = bench_swiglu_t1(gpu, br, GGML_TYPE_AI8H, 9216, 2560, iters);
        const auto q8 = bench_swiglu_t1(gpu, br, GGML_TYPE_Q8_0, 9216, 2560, iters);
        std::printf("%-22s | %9.1f %7.1f %5.1f%% | %9.1f %7.1f | %6.2fx\n",
                    "SwiGLU 9216x2560 x2", ai.us, ai.gbps, 100.0 * ai.gbps / bwref, q8.us, q8.gbps, q8.us / ai.us);
    }
    {
        const auto ai = bench_group_t1(gpu, br, GGML_TYPE_AI8H, { 8192, 4096 }, 2560, iters);
        const auto q8 = bench_group_t1(gpu, br, GGML_TYPE_Q8_0, { 8192, 4096 }, 2560, iters);
        std::printf("%-22s | %9.1f %7.1f %5.1f%% | %9.1f %7.1f | %6.2fx\n",
                    "Grp QKV+Gate 8192+4096", ai.us, ai.gbps, 100.0 * ai.gbps / bwref, q8.us, q8.gbps, q8.us / ai.us);
    }
    {
        const auto ai = bench_group_t1(gpu, br, GGML_TYPE_AI8H, { 8192, 1024, 1024 }, 2560, iters);
        const auto q8 = bench_group_t1(gpu, br, GGML_TYPE_Q8_0, { 8192, 1024, 1024 }, 2560, iters);
        std::printf("%-22s | %9.1f %7.1f %5.1f%% | %9.1f %7.1f | %6.2fx\n",
                    "Grp Q+K+V 8192+1K+1K", ai.us, ai.gbps, 100.0 * ai.gbps / bwref, q8.us, q8.gbps, q8.us / ai.us);
    }

    std::printf("\n=== MoE K=1152 L2-Flushed Benchmark: 2304x1152 128e top-8 (AI8H vs Q8_0) ===\n");
    std::printf("%-16s %5s | %9s %7s %6s %6s | %9s %7s %6s | %7s\n",
                "Mode", "T", "AI8H us", "GB/s", "%BW", "TOPS", "Q8_0 us", "GB/s", "TOPS", "Speedup");
    for (int ne11 : { 1, 8 }) {
        for (int T : { 1, 4, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 512 }) {
            const auto ai = bench_moe(gpu, br, GGML_TYPE_AI8H, 2304, 1152, 128, 8, T, ne11, iters, true);
            const auto q8 = bench_moe(gpu, br, GGML_TYPE_Q8_0, 2304, 1152, 128, 8, T, ne11, iters, false);
            std::printf("%-16s %5d | %9.1f %7.1f %5.1f%% %6.1f | %9.1f %7.1f %6.1f | %6.2fx\n",
                        (ne11 == 1 ? "Up/Gate (ne11=1)" : "Down (ne11=8)"),
                        T, ai.us, ai.gbps, 100.0 * ai.gbps / bwref, ai.tops,
                        q8.us, q8.gbps, q8.tops, q8.us / ai.us);
        }
    }

    bwref_free(br);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
