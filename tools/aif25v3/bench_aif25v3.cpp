// Standalone RTX 3090 Verification & L2-Flushed Microbenchmark for GGML_TYPE_AIF25_V3 (2.5625 bpw) & AIF25_V3_128 (2.6250 bpw)
// PART A: GPU accuracy & fire-counter self-checks across ALL dense & MoE paths, odd slabs, 4D GQA, and all kill switches.
// PART B: L2-flushed dense microbench directly comparing AIF25_V3 vs AIF25_U2 / AIF25_U2_512 vs AIT3_U.
// PART C: L2-flushed MoE MUL_MAT_ID microbench directly comparing AIF25_V3_128 vs AIT3_U.

#include "bwref_flush.cuh"
#include "ggml.h"
#include "ggml-aif25v3.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-cuda/aif25v3.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void fill_rand_normal(std::vector<float> & v, uint32_t seed, float stddev = 1.0f, bool outl100x = false) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, stddev);
    for (float & x : v) x = nd(rng);
    if (outl100x && !v.empty()) {
        for (size_t i = 0; i < v.size(); i += 64) v[i] *= 100.0f;
    }
}

static double sqnr_db(const std::vector<float> & ref, const std::vector<float> & got) {
    double s2 = 0.0, e2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = r - (double) got[i];
        s2 += r * r;
        e2 += d * d;
    }
    if (e2 == 0.0) return 160.0;
    return 10.0 * std::log10(std::max(1e-30, s2) / e2);
}

static double max_abs_diff(const std::vector<float> & ref, const std::vector<float> & got) {
    double mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::fabs((double) ref[i] - (double) got[i]));
    }
    return mx;
}

// Fast realistic random valid weight buffer for AIF25_V3, AIF25_V3_128, AIF25_U2, AIF25_U2_512, AIT3_U
static std::vector<uint8_t> make_random_weights(ggml_type wtype, int64_t K, int64_t M_total, int64_t n_exp, uint32_t seed) {
    const size_t total_rows  = (size_t) M_total * (size_t) n_exp;
    const size_t row_bytes   = ggml_row_size(wtype, K);
    const size_t total_bytes = total_rows * row_bytes;
    std::vector<uint8_t> out(total_bytes, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);

    if (wtype == GGML_TYPE_AI65NL) {
        const size_t nk = (size_t) (K / 128);
        const size_t nslabs = total_rows / 16u;
        constexpr size_t UB = 1696u;
        GGML_ASSERT(total_bytes == nslabs * nk * UB);
        for (size_t s = 0; s < nslabs; ++s) {
            for (size_t u = 0; u < nk; ++u) {
                uint8_t * ptr = out.data() + (s * nk + u) * UB;
                const size_t d_off = (u & 1u) ? 0u : 1664u;
                const size_t w_off = (u & 1u) ? 32u : 0u;
                ggml_fp16_t * d = (ggml_fp16_t *) (ptr + d_off);
                for (int i = 0; i < 16; ++i) d[i] = ggml_fp32_to_fp16(ud(rng));
                uint32_t * w = (uint32_t *) (ptr + w_off);
                for (size_t i = 0; i < 1664u / 4u; ++i) w[i] = rng();
            }
        }
        return out;
    }

    const size_t unit =
        (wtype == GGML_TYPE_AIF25_V3)     ? 1312u :
        (wtype == GGML_TYPE_AIF25_V3_128) ?  672u :
        (wtype == GGML_TYPE_AIF25_U2)     ? 3232u :
        (wtype == GGML_TYPE_AIF25_U2_512) ? 2592u :
        (wtype == GGML_TYPE_AIT3_U)       ?  800u :
        (wtype == GGML_TYPE_AIT3_U2)      ? 3872u :
        (wtype == GGML_TYPE_AIT3_U2_512)  ? 3104u :
        (wtype == GGML_TYPE_AIT4_U2)      ? 5152u :
        (wtype == GGML_TYPE_AIT4_U2_512)  ? 4128u : 0u;
    GGML_ASSERT(unit != 0u && total_bytes % unit == 0u);

    for (size_t b = 0; b + unit <= total_bytes; b += unit) {
        ggml_fp16_t * d = (ggml_fp16_t *) (out.data() + b);
        for (int i = 0; i < 16; ++i) d[i] = ggml_fp32_to_fp16(ud(rng));
        uint32_t * w = (uint32_t *) (out.data() + b + 32u);
        for (size_t i = 0; i < (unit - 32u) / 4u; ++i) w[i] = rng();
    }
    return out;
}

static bool run_dense_check(
        ggml_backend_t cpu, ggml_backend_t gpu, ggml_type wtype,
        int M, int K, int ne02, int ne03, int ne11, int ne12, int ne13,
        uint32_t seed, int expected_fire_idx, uint64_t expected_fires, const char * tag) {
    const int N_tot = ne11 * ne12 * ne13;
    auto wq = make_random_weights(wtype, K, (int64_t) M * ne02 * ne03, 1, seed);
    std::vector<float> xf((size_t) N_tot * (size_t) K);
    fill_rand_normal(xf, seed + 17u, 1.0f, true);

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_4d(ctx, wtype, K, M, ne02, ne03);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, ne11, ne12, ne13);
        ggml_tensor * d = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> y((size_t) N_tot * (size_t) M);
        ggml_backend_tensor_get(d, y.data(), 0, y.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return y;
    };

    setenv("GGML_CPU_AIF25_V3_AVX2", "1", 1);
    const auto y_cpu_q8 = run_on(cpu);
    setenv("GGML_CPU_AIF25_V3_AVX2", "0", 1);
    const auto y_cpu_f32 = run_on(cpu);
    unsetenv("GGML_CPU_AIF25_V3_AVX2");

    ggml_cuda_aif25_v3_reset_fire_count();
    const auto y_gpu = run_on(gpu);
    const uint64_t fires = ggml_cuda_aif25_v3_fire_count(expected_fire_idx);

    const double err_q8   = max_abs_diff(y_cpu_q8, y_gpu);
    const double sqnr_q8  = sqnr_db(y_cpu_q8, y_gpu);
    const double sqnr_f32 = sqnr_db(y_cpu_f32, y_gpu);
    const bool ok = (fires == expected_fires) && (sqnr_q8 >= 80.0) && (sqnr_f32 >= 42.0);
    std::printf("  [dense %-18s] %-12s %dx%dx(%d,%d,%d) | fire[%d]=%llu | vsQ8=%.2fdB (max=%.2e) | vsF32=%.2fdB -> %s\n",
                tag, ggml_type_name(wtype), M, K, ne11, ne12, ne13,
                expected_fire_idx, (unsigned long long) fires,
                sqnr_q8, err_q8, sqnr_f32, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_moe_check(
        ggml_backend_t cpu, ggml_backend_t gpu, ggml_type wtype,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11, bool with_ids_offset,
        uint32_t seed, int expected_fire_idx, const char * tag) {
    auto wq = make_random_weights(wtype, K, M, n_exp, seed);
    std::vector<float> xf((size_t) ne11 * (size_t) n_tok * (size_t) K);
    fill_rand_normal(xf, seed + 31u, 1.0f, true);

    const int ids_stride0 = with_ids_offset ? (n_ids + 3) : n_ids;
    std::vector<int32_t> ids_full((size_t) ids_stride0 * (size_t) n_tok, -99);
    std::mt19937 rng(seed + 99u);
    for (int t = 0; t < n_tok; ++t) {
        for (int s = 0; s < n_ids; ++s) {
            const size_t idx = (size_t) t * (size_t) ids_stride0 + (size_t) s;
            if (s == n_ids - 1 && (t % 3 == 1)) {
                ids_full[idx] = -1; // skipped route (< 0)
            } else if (s == n_ids - 2 && (t % 5 == 2)) {
                ids_full[idx] = n_exp; // skipped route (>= n_exp)
            } else if (s == 1 && (t % 4 == 0)) {
                ids_full[idx] = ids_full[(size_t) t * (size_t) ids_stride0 + 0]; // duplicate route
            } else {
                ids_full[idx] = (int32_t) (rng() % (unsigned) n_exp);
            }
        }
    }

    auto run_on = [&](ggml_backend_t bk) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 12 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_3d(ctx, wtype, K, M, n_exp);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
        ggml_tensor * i_base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_stride0, n_tok);
        ggml_tensor * i = with_ids_offset
            ? ggml_view_2d(ctx, i_base, n_ids, n_tok, (size_t) ids_stride0 * sizeof(int32_t), 0)
            : i_base;
        ggml_tensor * d = ggml_mul_mat_id(ctx, a, b, i);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_backend_tensor_set(i_base, ids_full.data(), 0, ids_full.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> y((size_t) n_ids * (size_t) n_tok * (size_t) M);
        ggml_backend_tensor_get(d, y.data(), 0, y.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return y;
    };

    setenv("GGML_CPU_AIF25_V3_AVX2", "1", 1);
    const auto y_cpu_q8 = run_on(cpu);
    setenv("GGML_CPU_AIF25_V3_AVX2", "0", 1);
    const auto y_cpu_f32 = run_on(cpu);
    unsetenv("GGML_CPU_AIF25_V3_AVX2");

    ggml_cuda_aif25_v3_reset_fire_count();
    const auto y_gpu = run_on(gpu);
    const uint64_t fires = ggml_cuda_aif25_v3_fire_count(expected_fire_idx);

    const double err_q8   = max_abs_diff(y_cpu_q8, y_gpu);
    const double sqnr_q8  = sqnr_db(y_cpu_q8, y_gpu);
    const double sqnr_f32 = sqnr_db(y_cpu_f32, y_gpu);
    const bool ok = (fires == 1) && (sqnr_q8 >= 80.0) && (sqnr_f32 >= 42.0);
    std::printf("  [moe   %-18s] %-12s %dx%d E=%d top=%d T=%-3d ne11=%d off=%d | fire[%d]=%llu | vsQ8=%.2fdB (max=%.2e) | vsF32=%.2fdB -> %s\n",
                tag, ggml_type_name(wtype), M, K, n_exp, n_ids, n_tok, ne11, (int) with_ids_offset,
                expected_fire_idx, (unsigned long long) fires,
                sqnr_q8, err_q8, sqnr_f32, ok ? "PASS" : "FAIL");
    return ok;
}

struct BenchRes {
    bool   supported = false;
    double med_us    = 0.0;
    double gbps      = 0.0;
    double tops      = 0.0;
};

static BenchRes bench_dense_one(
        ggml_backend_t gpu, bwref_ctx * bw, ggml_type wtype,
        int M, int K, int N, int warmup, int iters) {
    BenchRes res{};
    ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    if (K % ggml_blck_size(wtype) != 0) {
        ggml_free(ctx);
        return res;
    }
    ggml_tensor * a = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * d = ggml_mul_mat(ctx, a, b);
    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(gpu), d)) {
        ggml_free(ctx);
        return res;
    }

    auto wq = make_random_weights(wtype, K, M, 1, 7001u + (uint32_t) wtype);
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, 8001u + (uint32_t) N, 1.0f, false);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    void * stream = ggml_cuda_aif25_v3_backend_stream(gpu);

    for (int i = 0; i < warmup; ++i) {
        bwref_flush_l2(bw);
        ggml_backend_graph_compute(gpu, gf);
    }

    std::vector<double> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute(gpu, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    std::sort(us.begin(), us.end());
    res.supported = true;
    res.med_us    = us[us.size() / 2];
    const double w_bytes = (double) ggml_nbytes(a);
    res.gbps      = (w_bytes / (res.med_us * 1e-6)) / 1e9;
    res.tops      = (2.0 * (double) M * (double) K * (double) N) / (res.med_us * 1e-6) / 1e12;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static BenchRes bench_moe_one(
        ggml_backend_t gpu, bwref_ctx * bw, ggml_type wtype,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int warmup, int iters) {
    BenchRes res{};
    ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    if (K % ggml_blck_size(wtype) != 0) {
        ggml_free(ctx);
        return res;
    }
    ggml_tensor * a   = ggml_new_tensor_3d(ctx, wtype, K, M, n_exp);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tok);
    ggml_tensor * d   = ggml_mul_mat_id(ctx, a, b, ids);
    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(gpu), d)) {
        ggml_free(ctx);
        return res;
    }

    auto wq = make_random_weights(wtype, K, M, n_exp, 9001u + (uint32_t) wtype);
    std::vector<float> xf((size_t) ne11 * (size_t) n_tok * (size_t) K);
    fill_rand_normal(xf, 9101u + (uint32_t) n_tok, 1.0f, false);
    std::vector<int32_t> id_host((size_t) n_ids * (size_t) n_tok);
    std::mt19937 rng(9201u + (uint32_t) n_tok);
    std::vector<bool> seen((size_t) n_exp, false);
    int n_unique_exp = 0;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<int> pool(n_exp);
        for (int e = 0; e < n_exp; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int s = 0; s < n_ids; ++s) {
            const int e = pool[s % n_exp];
            id_host[(size_t) t * n_ids + s] = e;
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = true;
                ++n_unique_exp;
            }
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(ids, id_host.data(), 0, id_host.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    void * stream = ggml_cuda_aif25_v3_backend_stream(gpu);

    for (int i = 0; i < warmup; ++i) {
        bwref_flush_l2(bw);
        ggml_backend_graph_compute(gpu, gf);
    }

    std::vector<double> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute(gpu, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    std::sort(us.begin(), us.end());
    res.supported = true;
    res.med_us    = us[us.size() / 2];
    const double exp_bytes = (double) ggml_row_size(wtype, K) * (double) M;
    res.gbps      = ((double) n_unique_exp * exp_bytes / (res.med_us * 1e-6)) / 1e9;
    res.tops      = (2.0 * (double) M * (double) K * (double) (n_ids * n_tok)) / (res.med_us * 1e-6) / 1e12;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static bool run_dense_glu_check(
        ggml_backend_t cpu, ggml_backend_t gpu,
        ggml_type wtype, int M, int K, int N, ggml_glu_op glu_op, uint32_t seed, const char * label) {
    auto wg_q = make_random_weights(wtype, K, M, 1, seed);
    auto wu_q = make_random_weights(wtype, K, M, 1, seed + 17u);
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, seed + 33u, 0.5f, false);

    auto run_on = [&](ggml_backend_t dev, bool check_fire) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 2048, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, wtype, K, M);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, wtype, K, M);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * g  = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * u  = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * y  = nullptr;
        if (glu_op == GGML_GLU_OP_SWIGLU) {
            y = ggml_swiglu_split(ctx, g, u);
        } else if (glu_op == GGML_GLU_OP_GEGLU) {
            y = ggml_geglu_split(ctx, g, u);
        } else if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
            y = ggml_swiglu_oai(ctx, g, u, 1.702f, 7.0f);
        } else {
            y = ggml_swiglu_split(ctx, g, u);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(wg, wg_q.data(), 0, wg_q.size());
        ggml_backend_tensor_set(wu, wu_q.data(), 0, wu_q.size());
        ggml_backend_tensor_set(x,  xf.data(),   0, xf.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        if (check_fire) ggml_cuda_aif25_v3_reset_fire_count();
        ggml_backend_graph_compute(dev, gf);
        std::vector<float> out((size_t) M * (size_t) N);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    const auto ref = run_on(cpu, false);
    const auto got = run_on(gpu, true);
    const uint64_t f12 = ggml_cuda_aif25_v3_fire_count(12);
    const double db = sqnr_db(ref, got);
    const double md = max_abs_diff(ref, got);
    const bool ok = (db > 30.0) && (f12 == 1);
    std::printf("  [GLU %-16s] %dx%d T=%d SQNR=%5.2fdB maxDiff=%.3e fire[12]=%llu -> %s\n",
                label, M, K, N, db, md, (unsigned long long) f12, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_ai65_verify_check(
        ggml_backend_t cpu, ggml_backend_t gpu,
        int M, int K, int N, bool with_ait4_prefix, uint32_t seed, const char * label) {
    auto w65 = make_random_weights(GGML_TYPE_AI65NL, K, M, 1, seed);
    std::vector<uint8_t> w4;
    if (with_ait4_prefix) {
        w4 = make_random_weights(GGML_TYPE_AIT4_U2, K, 256, 1, seed + 55u);
    }
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, seed + 11u, 0.5f, false);

    auto run_on = [&](ggml_backend_t dev) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 2048, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * q  = nullptr;
        ggml_tensor * wq = nullptr;
        if (with_ait4_prefix) {
            wq = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT4_U2, K, 256);
            q  = ggml_mul_mat(ctx, wq, x);
        }
        ggml_tensor * y  = ggml_mul_mat(ctx, a, x);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(a, w65.data(), 0, w65.size());
        if (with_ait4_prefix) ggml_backend_tensor_set(wq, w4.data(), 0, w4.size());
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        if (q) ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, y);
        ggml_backend_graph_compute(dev, gf);
        std::vector<float> out((size_t) M * (size_t) N);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    const auto ref = run_on(cpu);
    const auto got = run_on(gpu);
    const double db = sqnr_db(ref, got);
    const double md = max_abs_diff(ref, got);
    const bool ok = (db > 38.0);
    std::printf("  [AI65 %-15s] %dx%d T=%d SQNR=%5.2fdB maxDiff=%.3e -> %s\n",
                label, M, K, N, db, md, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_ai65_group_check(ggml_backend_t cpu, ggml_backend_t gpu, int K, int N, uint32_t seed) {
    const int Ms[5] = { 3072, 3072, 1024, 1024, 384 };
    std::vector<std::vector<uint8_t>> ws(5);
    for (int j = 0; j < 5; ++j) ws[j] = make_random_weights(GGML_TYPE_AI65NL, K, Ms[j], 1, seed + j * 13u);
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, seed + 99u, 0.5f, false);

    auto run_on = [&](ggml_backend_t dev) -> std::vector<float> {
        ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 4096, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * w[5], * y[5];
        for (int j = 0; j < 5; ++j) {
            w[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, Ms[j]);
            y[j] = ggml_mul_mat(ctx, w[j], x);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
        for (int j = 0; j < 5; ++j) ggml_backend_tensor_set(w[j], ws[j].data(), 0, ws[j].size());
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int j = 0; j < 5; ++j) ggml_build_forward_expand(gf, y[j]);
        ggml_backend_graph_compute(dev, gf);
        std::vector<float> all;
        for (int j = 0; j < 5; ++j) {
            std::vector<float> tmp((size_t) Ms[j] * (size_t) N);
            ggml_backend_tensor_get(y[j], tmp.data(), 0, tmp.size() * sizeof(float));
            all.insert(all.end(), tmp.begin(), tmp.end());
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return all;
    };

    const auto ref = run_on(cpu);
    const auto got = run_on(gpu);
    const double db = sqnr_db(ref, got);
    const bool ok = (db > 38.0);
    std::printf("  [AI65 grp-5proj    ] K=%d T=%d SQNR=%5.2fdB -> %s\n", K, N, db, ok ? "PASS" : "FAIL");
    return ok;
}

static double bench_dense_glu_us(
        ggml_backend_t gpu, bwref_ctx * bw, ggml_type wtype, int M, int K, int N, int warmup, int iters) {
    ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 2048, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * g  = ggml_mul_mat(ctx, wg, x);
    ggml_tensor * u  = ggml_mul_mat(ctx, wu, x);
    ggml_tensor * y  = ggml_swiglu_split(ctx, g, u);
    auto wg_q = make_random_weights(wtype, K, M, 1, 7001u);
    auto wu_q = make_random_weights(wtype, K, M, 1, 7002u);
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, 7003u, 0.5f, false);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    ggml_backend_tensor_set(wg, wg_q.data(), 0, wg_q.size());
    ggml_backend_tensor_set(wu, wu_q.data(), 0, wu_q.size());
    ggml_backend_tensor_set(x,  xf.data(),   0, xf.size() * sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    void * stream = ggml_cuda_aif25_v3_backend_stream(gpu);
    for (int i = 0; i < warmup; ++i) { bwref_flush_l2(bw); ggml_backend_graph_compute(gpu, gf); }
    std::vector<double> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute(gpu, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    std::sort(us.begin(), us.end());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return us[us.size() / 2];
}

static double bench_ai65_ink_group_us(
        ggml_backend_t gpu, bwref_ctx * bw, int K, int N, int warmup, int iters) {
    const int Ms[5] = { 3072, 3072, 1024, 1024, 384 };
    ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * w[5], * y[5];
    for (int j = 0; j < 5; ++j) {
        w[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, Ms[j]);
        y[j] = ggml_mul_mat(ctx, w[j], x);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, 8001u, 0.5f, false);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
    for (int j = 0; j < 5; ++j) {
        auto wq = make_random_weights(GGML_TYPE_AI65NL, K, Ms[j], 1, 8010u + j);
        ggml_backend_tensor_set(w[j], wq.data(), 0, wq.size());
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int j = 0; j < 5; ++j) ggml_build_forward_expand(gf, y[j]);
    void * stream = ggml_cuda_aif25_v3_backend_stream(gpu);
    for (int i = 0; i < warmup; ++i) { bwref_flush_l2(bw); ggml_backend_graph_compute(gpu, gf); }
    std::vector<double> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute(gpu, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    std::sort(us.begin(), us.end());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return us[us.size() / 2];
}

static double bench_qkv_mixed_us(
        ggml_backend_t gpu, bwref_ctx * bw, int M_v, int K, int N, int warmup, int iters) {
    // Models Qwen 27B blk.3..63: attn_q(AIT4_U2 12288) + attn_k(AIT3_U2 1024) + attn_v(AI65NL M_v)
    // Measures attn_v AFTER attn_q+attn_k populated ai_prep_cache (and total Q+K+V time!)
    ggml_init_params gp = { ggml_tensor_overhead() * 24 + ggml_graph_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT4_U2, K, 256); // tiny prefix to warm ai_prep_cache
    ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL,  K, M_v);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,     K, N);
    ggml_tensor * yq = ggml_mul_mat(ctx, wq, x);
    ggml_tensor * yv = ggml_mul_mat(ctx, wv, x);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    auto bq = make_random_weights(GGML_TYPE_AIT4_U2, K, 256, 1, 8101u);
    auto bv = make_random_weights(GGML_TYPE_AI65NL,  K, M_v, 1, 8102u);
    std::vector<float> xf((size_t) N * (size_t) K);
    fill_rand_normal(xf, 8103u, 0.5f, false);
    ggml_backend_tensor_set(wq, bq.data(), 0, bq.size());
    ggml_backend_tensor_set(wv, bv.data(), 0, bv.size());
    ggml_backend_tensor_set(x,  xf.data(), 0, xf.size() * sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, yq);
    ggml_build_forward_expand(gf, yv);
    void * stream = ggml_cuda_aif25_v3_backend_stream(gpu);
    for (int i = 0; i < warmup; ++i) { bwref_flush_l2(bw); ggml_backend_graph_compute(gpu, gf); }
    std::vector<double> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(bw);
        bwref_timer_start(bw, stream);
        ggml_backend_graph_compute(gpu, gf);
        us.push_back(bwref_timer_stop_us(bw, stream));
    }
    std::sort(us.begin(), us.end());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return us[us.size() / 2];
}

int main(int argc, char ** argv) {
    bool do_check = true;
    bool do_bench = true;
    bool do_vfast = false;
    int device = 0;
    int base_iters = 15;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-only") == 0) do_bench = false;
        else if (std::strcmp(argv[i], "--bench-only") == 0) do_check = false;
        else if (std::strcmp(argv[i], "--verify-fast") == 0) { do_vfast = true; do_check = false; do_bench = false; }
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) base_iters = std::atoi(argv[++i]);
    }

    bwref_print_device(device);
    bwref_ctx * bw = bwref_init(device);
    const double ref_gbps = bwref_measure_gbps(bw, 15);
    std::printf("L2-flushed RO LDG.128 bwref ceiling: %.1f GB/s\n\n", ref_gbps);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);
    ggml_backend_t gpu = ggml_backend_cuda_init(device);
    if (!gpu) {
        std::fprintf(stderr, "ERROR: failed to initialize CUDA device %d\n", device);
        bwref_free(bw);
        ggml_backend_free(cpu);
        return 1;
    }

    int failures = 0;
    if (do_check) {
        std::printf("=== PART A: GPU Accuracy & Fire-Counter Self-Checks ===\n");
        unsetenv("GGML_CUDA_AIF25_V3");
        unsetenv("GGML_CUDA_AIF25_V3_SPLITK");
        unsetenv("GGML_CUDA_AIF25_V3_PREFILL_BN128");
        unsetenv("GGML_CUDA_AIF25_V3_MOE_BALLOT");

        // Master kill-switch =0 check
        {
            setenv("GGML_CUDA_AIF25_V3", "0", 1);
            ggml_init_params gp = { ggml_tensor_overhead() * 8 + 512, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_AIF25_V3, 512, 16);
            auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1);
            auto * d = ggml_mul_mat(ctx, a, b);
            const bool sup = ggml_backend_dev_supports_op(ggml_backend_get_device(gpu), d);
            std::printf("  [killswitch OFF    ] supports_op=%d -> %s\n", (int) sup, !sup ? "PASS" : "FAIL");
            if (sup) ++failures;
            ggml_free(ctx);
            unsetenv("GGML_CUDA_AIF25_V3");
        }

        // Odd slabs (16x256, 48x512, 80x512, 112x512) & H128/H256 T=1 + SPLITK=0/1
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     16,  256,  1, 1, 1, 1, 1, 100, 0, 1, "T=1 odd 16x256"))  ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     48,  512,  1, 1, 1, 1, 1, 101, 0, 1, "T=1 odd 48x512"))  ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512,  1, 1, 1, 1, 1, 102, 0, 1, "T=1 odd 80x512"))  ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,    112,  512,  1, 1, 1, 1, 1, 103, 0, 1, "T=1 odd 112x512")) ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 48,  640,  1, 1, 1, 1, 1, 104, 0, 1, "T=1 H128 48x640")) ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,    128, 5120,  1, 1, 1, 1, 1, 105, 1, 1, "T=1 SPLITK=1"))    ++failures;
        setenv("GGML_CUDA_AIF25_V3_SPLITK", "0", 1);
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,    128, 5120,  1, 1, 1, 1, 1, 105, 0, 1, "T=1 SPLITK=0"))    ++failures;
        unsetenv("GGML_CUDA_AIF25_V3_SPLITK");

        // Also verify wide-warp WARPS=8 (M=3072) and WARPS=16 (M=2048) zero-memset T=1 & T=8 paths!
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   2048, 4096,  1, 1, 1, 1, 1, 106, 1, 1, "T=1 W16 2048"))    ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   3072, 4096,  1, 1, 1, 1, 1, 107, 1, 1, "T=1 W8 3072"))     ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   2048, 4096,  1, 1, 8, 1, 1, 108, 3, 1, "T=8 W16 2048"))    ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   3072, 4096,  1, 1, 8, 1, 1, 109, 3, 1, "T=8 W8 3072"))     ++failures;

        // T=2..8 IMMA t8_imma (non-splitk & splitk + H128)
        for (int n : { 2, 4, 5, 8 }) {
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "T=%d t8_imma", n);
            if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80, 1152, 1, 1, n, 1, 1, 110 + n, 2, 1, lbl)) ++failures;
        }
        for (int n : { 2, 4, 8 }) {
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "T=%d t8 SPLITK", n);
            if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3, 128, 5120, 1, 1, n, 1, 1, 120 + n, 3, 1, lbl)) ++failures;
        }

        // T=12..2048 IMMA tiles (smM t8, BN16/32 SK2, BN64, BN128 + BN128=0 kill switch)
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512,  1, 1, 12,   1, 1, 130, 2, 1, "T=12 smM t8"))     ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512,  1, 1, 16,   1, 1, 131, 2, 1, "T=16 smM t8"))     ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   4224, 4096,  1, 1, 12,   1, 1, 132, 4, 1, "T=12 BN16 SK2"))   ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   6400,  512,  1, 1, 16,   1, 1, 133, 4, 1, "T=16 BN16"))       ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,    128, 4096,  1, 1, 32,   1, 1, 134, 4, 1, "T=32 BN32 SK2"))   ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80, 1152,  1, 1, 32,   1, 1, 135, 4, 1, "T=32 H128 BN32"))  ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512,  1, 1, 48,   1, 1, 136, 4, 1, "T=48 smM BN32"))   ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512,  1, 1, 64,   1, 1, 137, 4, 1, "T=64 smM BN32"))   ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   4224,  512,  1, 1, 64,   1, 1, 138, 5, 1, "T=64 lgM BN64"))   ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512,  1, 1, 128,  1, 1, 139, 5, 1, "T=128 smM BN64"))  ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   4224,  512,  1, 1, 128,  1, 1, 140, 6, 1, "T=128 lgM BN128")) ++failures;
        setenv("GGML_CUDA_AIF25_V3_PREFILL_BN128", "0", 1);
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,   4224,  512,  1, 1, 128,  1, 1, 140, 5, 1, "T=128 BN128=0"))   ++failures;
        unsetenv("GGML_CUDA_AIF25_V3_PREFILL_BN128");
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3,     48,  512,  1, 1, 512,  1, 1, 141, 6, 1, "T=512 BN128"))     ++failures;
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 48,  640,  1, 1, 2048, 1, 1, 142, 6, 1, "T=2048 H128"))     ++failures;

        // 4D GQA broadcast dense (ne02=2, ne12=4, ne03=2, ne13=2 -> 4 slices of ne11*r2=6 -> fire[2]=4)
        if (!run_dense_check(cpu, gpu, GGML_TYPE_AIF25_V3, 48, 512, 2, 2, 3, 4, 2, 150, 2, 4, "4D GQA 2x2->4x2")) ++failures;

        // MoE MUL_MAT_ID checks (ne11=1 & ne11=8, dup=1, skip=1, ids_offset, MOE_BALLOT=0/1)
        for (int ne11 : { 1, 8 }) {
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80, 1152, 16, 8,  1, ne11, false, 200 + ne11,  7, "T=1 direct"))   ++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80, 1152, 16, 8,  4, ne11, true,  210 + ne11,  8, "T=4 ballot+o")) ++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512, 16, 8,  5, ne11, false, 215 + ne11,  8, "T=5 ballot"))   ++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512, 16, 8,  8, ne11, false, 220 + ne11,  9, "T=8 tileIMMA")) ++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80,  640, 16, 8, 12, ne11, false, 230 + ne11,  9, "T=12 tileIMMA"))++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80,  640, 16, 8, 20, ne11, true,  235 + ne11, 10, "T=20 BN16+o"))  ++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80,  640, 16, 8, 32, ne11, false, 240 + ne11, 10, "T=32 BN32"))    ++failures;
            if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3,     80,  512, 16, 8, 96, ne11, false, 250 + ne11, 11, "T=96 BN64"))    ++failures;
        }
        setenv("GGML_CUDA_AIF25_V3_MOE_BALLOT", "0", 1);
        if (!run_moe_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 80, 1152, 16, 8, 4, 8, false, 260, 9, "T=4 BALLOT=0")) ++failures;
        unsetenv("GGML_CUDA_AIF25_V3_MOE_BALLOT");

        std::printf("PART A Self-Check Status: %s (failures=%d)\n\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
    }

    if (do_bench) {
        std::printf("=== PART B: L2-Flushed Dense Microbenchmark (AIF25_V3 vs AIF25_U2/512 vs AIT3_U) ===\n");
        std::printf("%-22s | %-5s | %-18s | %-20s | %-18s | %s\n",
                    "Shape (MxK)", "T", "AIF25_V3 (2.56b)", "AIF25_U2/512 (2.53b)", "AIT3_U (3.13b)", "V3 vs U2");
        struct DenseShape { const char * name; int M, K; };
        const std::vector<DenseShape> dense_shapes = {
            { "Qwen27B 5120x5120",   5120,  5120  },
            { "Qwen27B 17408x5120",  17408, 5120  },
            { "Qwen27B 5120x17408",  5120,  17408 },
            { "Qwen3.5 2560x9216",   2560,  9216  },
            { "Qwen3.5 9216x2560",   9216,  2560  },
        };
        const std::vector<int> dense_ts = { 1, 2, 4, 5, 8, 12, 16, 32, 64, 128, 512, 2048 };
        for (const auto & s : dense_shapes) {
            const ggml_type u2_type = (s.K % 640 == 0) ? GGML_TYPE_AIF25_U2 : GGML_TYPE_AIF25_U2_512;
            const char * u2_tag     = (s.K % 640 == 0) ? "" : "*";
            for (int T : dense_ts) {
                const int iters = (T >= 512) ? std::min(7, base_iters) : base_iters;
                auto r_v3 = bench_dense_one(gpu, bw, GGML_TYPE_AIF25_V3, s.M, s.K, T, 3, iters);
                auto r_u2 = bench_dense_one(gpu, bw, u2_type,            s.M, s.K, T, 3, iters);
                auto r_t3 = bench_dense_one(gpu, bw, GGML_TYPE_AIT3_U,   s.M, s.K, T, 3, iters);
                char b_v3[32], b_u2[32], b_t3[32], spd[24];
                if (T >= 64) {
                    std::snprintf(b_v3, sizeof(b_v3), "%6.1fus %5.1fT", r_v3.med_us, r_v3.tops);
                    if (r_u2.supported) std::snprintf(b_u2, sizeof(b_u2), "%6.1fus %5.1fT%s", r_u2.med_us, r_u2.tops, u2_tag);
                    else std::snprintf(b_u2, sizeof(b_u2), "N/A");
                    if (r_t3.supported) std::snprintf(b_t3, sizeof(b_t3), "%6.1fus %5.1fT", r_t3.med_us, r_t3.tops);
                    else std::snprintf(b_t3, sizeof(b_t3), "N/A");
                } else {
                    std::snprintf(b_v3, sizeof(b_v3), "%6.1fus %5.0fG", r_v3.med_us, r_v3.gbps);
                    if (r_u2.supported) std::snprintf(b_u2, sizeof(b_u2), "%6.1fus %5.0fG%s", r_u2.med_us, r_u2.gbps, u2_tag);
                    else std::snprintf(b_u2, sizeof(b_u2), "N/A");
                    if (r_t3.supported) std::snprintf(b_t3, sizeof(b_t3), "%6.1fus %5.0fG", r_t3.med_us, r_t3.gbps);
                    else std::snprintf(b_t3, sizeof(b_t3), "N/A");
                }
                if (r_u2.supported) std::snprintf(spd, sizeof(spd), "%.2fx", r_u2.med_us / r_v3.med_us);
                else if (r_t3.supported) std::snprintf(spd, sizeof(spd), "%.2fx(T3)", r_t3.med_us / r_v3.med_us);
                else std::snprintf(spd, sizeof(spd), "-");
                std::printf("%-22s | %-5d | %-18s | %-20s | %-18s | %s\n",
                            s.name, T, b_v3, b_u2, b_t3, spd);
            }
        }
        std::printf("(* = AIF25_U2_512 baseline where K %% 640 != 0)\n");

        std::printf("\n=== PART C: L2-Flushed MoE MUL_MAT_ID Microbenchmark (AIF25_V3_128 vs AIT3_U) ===\n");
        std::printf("%-26s | %-5s | %-18s | %-18s | %s\n",
                    "MoE Shape (MxK E/top)", "T", "AIF25_V3_128(2.63)", "AIT3_U (3.13b)", "Speedup");
        struct MoeShape { const char * name; int M, K, E, topk, ne11; };
        const std::vector<MoeShape> moe_shapes = {
            { "Inkling 2304x1152 128e/8",  2304, 1152, 128, 8,  8  },
            { "Inkling 2304x2304 128e/8",  2304, 2304, 128, 8,  1  },
            { "FlashN  2560x640  512e/10", 2560, 640,  512, 10, 10 },
        };
        const std::vector<int> moe_ts = { 1, 2, 4, 5, 8, 16, 32, 64, 512 };
        for (const auto & s : moe_shapes) {
            for (int T : moe_ts) {
                const int iters = (T >= 64) ? std::min(7, base_iters) : base_iters;
                auto r_v3 = bench_moe_one(gpu, bw, GGML_TYPE_AIF25_V3_128, s.M, s.K, s.E, s.topk, T, s.ne11, 3, iters);
                auto r_t3 = bench_moe_one(gpu, bw, GGML_TYPE_AIT3_U,       s.M, s.K, s.E, s.topk, T, s.ne11, 3, iters);
                char b_v3[32], b_t3[32], spd[24];
                if (T >= 64) {
                    std::snprintf(b_v3, sizeof(b_v3), "%6.1fus %5.1fT", r_v3.med_us, r_v3.tops);
                    if (r_t3.supported) std::snprintf(b_t3, sizeof(b_t3), "%6.1fus %5.1fT", r_t3.med_us, r_t3.tops);
                    else std::snprintf(b_t3, sizeof(b_t3), "N/A");
                } else {
                    std::snprintf(b_v3, sizeof(b_v3), "%6.1fus %5.0fG", r_v3.med_us, r_v3.gbps);
                    if (r_t3.supported) std::snprintf(b_t3, sizeof(b_t3), "%6.1fus %5.0fG", r_t3.med_us, r_t3.gbps);
                    else std::snprintf(b_t3, sizeof(b_t3), "N/A");
                }
                if (r_t3.supported) std::snprintf(spd, sizeof(spd), "%.2fx", r_t3.med_us / r_v3.med_us);
                else std::snprintf(spd, sizeof(spd), "-");
                std::printf("%-26s | %-5d | %-18s | %-18s | %s\n",
                            s.name, T, b_v3, b_t3, spd);
            }
        }
    }

    if (do_vfast) {
        std::printf("=== VERIFY-FAST SELF-CHECKS (AIF25_V3 dense_glu + AI65NL dp4a/IMMA/SK2/group) ===\n");
        for (int n : { 1, 2, 4, 5, 8, 12 }) {
            if (!run_dense_glu_check(cpu, gpu, GGML_TYPE_AIF25_V3,     256, 5120, n, GGML_GLU_OP_SWIGLU,     300 + n, "V3 SWIGLU")) ++failures;
            if (!run_dense_glu_check(cpu, gpu, GGML_TYPE_AIF25_V3_128, 256, 1152, n, GGML_GLU_OP_SWIGLU,     320 + n, "V3_128 SWIGLU")) ++failures;
        }
        if (!run_dense_glu_check(cpu, gpu, GGML_TYPE_AIF25_V3, 256, 5120, 5, GGML_GLU_OP_GEGLU,      340, "V3 GEGLU")) ++failures;
        if (!run_dense_glu_check(cpu, gpu, GGML_TYPE_AIF25_V3, 256, 5120, 5, GGML_GLU_OP_SWIGLU_OAI, 341, "V3 OAI"))   ++failures;

        for (int n : { 2, 3, 4, 5, 6, 7, 8 }) {
            if (!run_ai65_verify_check(cpu, gpu, 1024, 5120, n, false, 400 + n, "1024x5120 miss")) ++failures;
            if (!run_ai65_verify_check(cpu, gpu, 1024, 5120, n, true,  410 + n, "1024x5120 hit"))  ++failures;
            if (!run_ai65_verify_check(cpu, gpu, 640,  1152, n, false, 420 + n, "H128 640x1152"))  ++failures;
        }
        if (!run_ai65_verify_check(cpu, gpu, 2048, 5120, 5, false, 430, "2048x5120 miss")) ++failures;
        if (!run_ai65_verify_check(cpu, gpu, 384,  2304, 5, false, 431, "384x2304 miss"))  ++failures;
        if (!run_ai65_verify_check(cpu, gpu, 2304, 3072, 5, false, 432, "2304x3072 miss")) ++failures;
        for (int n : { 2, 4, 5, 8 }) {
            if (!run_ai65_group_check(cpu, gpu, 2304, n, 450 + n)) ++failures;
        }
        std::printf("Verify-Fast Self-Check Status: %s (failures=%d)\n\n", failures == 0 ? "ALL PASS" : "FAILED", failures);

        std::printf("=== VERIFY-FAST L2-FLUSHED MICROBENCHMARKS (T = 1, 2, 4, 5, 8) ===\n");
        const std::vector<int> ts = { 1, 2, 4, 5, 8 };
        std::printf("%-30s | %-3s | %-10s | %-10s\n", "Kernel / Shape", "T", "Med (us)", "Eff GB/s");
        struct VShape { const char * name; ggml_type t; int M, K; };
        const std::vector<VShape> shapes = {
            { "Qwen attn_v  AI65NL 1024x5120",  GGML_TYPE_AI65NL,   1024,  5120  },
            { "Qwen attn_v  AI65NL 2048x5120",  GGML_TYPE_AI65NL,   2048,  5120  },
            { "Qwen attn_v  AIT4U2 1024x5120",  GGML_TYPE_AIT4_U2,  1024,  5120  },
            { "Qwen ffn_gu  AIF25V3 17408x5120",GGML_TYPE_AIF25_V3, 17408, 5120  },
            { "Qwen ffn_gu  AIT3U2 17408x5120", GGML_TYPE_AIT3_U2,  17408, 5120  },
            { "Qwen ffn_dn  AIF25V3 5120x17408",GGML_TYPE_AIF25_V3, 5120,  17408 },
            { "Qwen ffn_dn  AIT3U2_512 5120x17k",GGML_TYPE_AIT3_U2_512, 5120, 17408 },
            { "Ink  attn_rel AI65NL 384x2304",  GGML_TYPE_AI65NL,   384,   2304  },
            { "Ink  attn_kv  AI65NL 1024x2304", GGML_TYPE_AI65NL,   1024,  2304  },
            { "Ink  attn_out AI65NL 2304x3072", GGML_TYPE_AI65NL,   2304,  3072  },
            { "Ink  attn_qg  AI65NL 3072x2304", GGML_TYPE_AI65NL,   3072,  2304  },
        };
        for (const auto & s : shapes) {
            for (int T : ts) {
                auto r = bench_dense_one(gpu, bw, s.t, s.M, s.K, T, 5, base_iters);
                std::printf("%-30s | %-3d | %8.2f us | %6.1f GB/s\n", s.name, T, r.med_us, r.gbps);
            }
        }
        std::printf("\n--- Compound Verify Graphs (Fused GLU, Cached Q+V, Grouped Inkling) ---\n");
        for (int T : ts) {
            const double us_v3 = bench_dense_glu_us(gpu, bw, GGML_TYPE_AIF25_V3, 17408, 5120, T, 5, base_iters);
            const double us_t3 = bench_dense_glu_us(gpu, bw, GGML_TYPE_AIT3_U2,  17408, 5120, T, 5, base_iters);
            const double us_qv = bench_qkv_mixed_us(gpu, bw, 1024, 5120, T, 5, base_iters);
            const double us_ig = bench_ai65_ink_group_us(gpu, bw, 2304, T, 5, base_iters);
            std::printf("T=%d | Qwen GLU 17408x5120: AIF25V3=%7.2f us vs AIT3U2=%7.2f us (%.2fx) | AIT4+AI65(1024x5120)=%6.2f us | Ink5grp=%6.2f us\n",
                        T, us_v3, us_t3, us_t3 / us_v3, us_qv, us_ig);
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    bwref_free(bw);
    return failures == 0 ? 0 : 1;
}
