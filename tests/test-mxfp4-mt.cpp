// Multi-token rows (MXFP4: GGML_CPU_MXFP4_MT=1; IQ1_S / IQ1_M: GGML_CPU_IQ1_MT=1; IQ2_XXS: GGML_CPU_IQ2_MT=1) against the one-row kernel, bit for bit, on the CPU backend's MUL_MAT_ID
// and (CUDA builds; no GPU is used) on the host expert pool.
//   test-mxfp4-mt                 identity checks
//   test-mxfp4-mt <reps> <threads> time old / new in ABBA order at 1, 2, 4, 8 tokens over 400 MB of experts (cold)
#include "ggml.h"
#include "ggml-cpu.h"
#ifdef TEST_MOE_CS
#include "../ggml/src/ggml-cuda/moe-cpu-split.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(20261223);

static void set_env(const char * name, const char * v) {
#ifdef _WIN32
    _putenv_s(name, v);
#else
    setenv(name, v, 1);
#endif
}

static bool g_extreme = false;   // block scales at the ends of their ranges, outlier and zero activations

static void fill_mx(uint8_t * p, size_t nbytes) {   // blocks of 1 exponent byte + 16 code bytes
    static const uint8_t ends[6] = { 0, 1, 2, 253, 254, 255 };
    for (size_t i = 0; i < nbytes; ++i) {
        p[i] = i % 17 != 0 ? (uint8_t) rng() : g_extreme && rng() % 97 == 0 ? ends[rng() % 6] : (uint8_t) (121 + rng() % 7);
    }
}

static ggml_type g_type = GGML_TYPE_MXFP4;

static const char * flag() { return g_type == GGML_TYPE_MXFP4 ? "GGML_CPU_MXFP4_MT" : g_type == GGML_TYPE_IQ2_XXS ? "GGML_CPU_IQ2_MT" : "GGML_CPU_IQ1_MT"; }

// weights of g_type: MXFP4 blocks have 32 values, IQ1 blocks 256
static void fill_weights(void * p, size_t nbytes) {
    if (g_type == GGML_TYPE_MXFP4) { fill_mx((uint8_t *) p, nbytes); return; }
    uint8_t * b = (uint8_t *) p;
    for (size_t i = 0; i < nbytes; ++i) { b[i] = (uint8_t) rng(); }
    const size_t bs = ggml_type_size(g_type);
    for (size_t off = 0; off + bs <= nbytes; off += bs) {   // keep the block scale finite and small
        uint16_t d = ggml_fp32_to_fp16(0.001f + 0.00001f*(float) (rng() % 1000));
        if (g_extreme && rng() % 11 == 0) {
            const uint16_t ends[5] = { 0x0000, 0x0001, 0x7bff, 0xfbff, 0x7c00 };   // 0, subnormal, +-max, inf
            d = ends[rng() % 5];
        }
        if (g_type == GGML_TYPE_IQ1_S || g_type == GGML_TYPE_IQ2_XXS) {   // leading fp16 scale
            memcpy(b + off, &d, 2);
        } else {   // IQ1_M: the fp16 is split over the top nibbles of the four scale words (last 8 bytes)
            for (int j = 0; j < 4; ++j) {
                uint16_t sc;
                memcpy(&sc, b + off + bs - 8 + 2*j, 2);
                sc = (uint16_t) ((sc & 0x0fff) | (((d >> (4*j)) & 15) << 12));
                memcpy(b + off + bs - 8 + 2*j, &sc, 2);
            }
        }
    }
}

static void fill_f32(float * d, size_t n) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) { d[i] = u(rng); }
    if (g_extreme) {
        for (size_t i = 5; i < n; i += 997) { d[i] = (i & 1) ? 1.0e6f : -1.0e6f; }
    }
}

// equal bytes, or both NaN (the payload of inf * 0 style results depends on operand order)
static bool same(const float * a, const float * b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], 4) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]))) { return false; }
    }
    return true;
}

// Scalar reference: every weight dequantized, the activation row quantized as the backend does it and dequantized, one
// dot product in double. Both kernels must be within float rounding of it (relative to the sum of |terms|).
static bool scalar_case(int64_t K, int64_t M, int threads) {
    ggml_init_params ip = { (size_t) 128 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, g_type, K, M, 2);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 3);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 3);
    fill_weights(w->data, ggml_nbytes(w));
    fill_f32((float *) x->data, ggml_nelements(x));
    memset((char *) x->data + x->nb[2], 0, K*sizeof(float));   // an all-zero token
    for (int t = 0; t < 3; ++t) { ((int32_t *) ids->data)[t] = t == 2; }
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    const ggml_type qt = g_type == GGML_TYPE_MXFP4 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
    bool ok = true;
    double worst = 0.0;
    for (int on = 0; on < 2; ++on) {
        set_env(flag(), on ? "1" : "0");
        if (ggml_graph_compute_with_ctx(ctx, gf, threads) != GGML_STATUS_SUCCESS) { exit(1); }
        std::vector<float> wf(K), xf(K);
        std::vector<uint8_t> q(ggml_row_size(qt, K));
        for (int t = 0; t < 3; ++t) {
            ggml_get_type_traits_cpu(qt)->from_float((const float *) ((char *) x->data + t*x->nb[2]), q.data(), K);
            const size_t bs = ggml_type_size(qt), nq = ggml_blck_size(qt);
            for (int64_t b = 0; b < K/(int64_t) nq; ++b) {
                const uint8_t * blk = q.data() + b*bs;
                if (qt == GGML_TYPE_Q8_0) {   // fp16 d, 32 int8: value = q * d
                    ggml_fp16_t d;
                    memcpy(&d, blk, 2);
                    for (int j = 0; j < 32; ++j) { xf[b*32 + j] = (float) (int8_t) blk[2 + j]*ggml_fp16_to_fp32(d); }
                } else {                      // fp32 d, 256 int8, sums: value = q * d
                    float d;
                    memcpy(&d, blk, 4);
                    for (int j = 0; j < 256; ++j) { xf[b*256 + j] = (float) (int8_t) blk[4 + j]*d; }
                }
            }
            for (int64_t r = 0; r < M; ++r) {
                const int e = t == 2;
                ggml_get_type_traits(g_type)->to_float((const char *) w->data + e*w->nb[2] + r*w->nb[1], wf.data(), K);
                double sum = 0.0, abs = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    sum += (double) wf[k]*xf[k];
                    abs += std::fabs((double) wf[k]*xf[k]);
                }
                const double got = ((const float *) ((char *) y->data + t*y->nb[2]))[r];
                const double err = std::fabs(got - sum);
                ok = ok && err <= 1e-5*abs + 1e-30;
                if (abs > 0) { worst = std::max(worst, err/abs); }
            }
        }
    }
    printf("%-6s scalar K=%lld M=%lld off and on: worst err / sum|terms| = %.3g %s\n", ggml_type_name(g_type), (long long) K,
           (long long) M, worst, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok;
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- CPU backend: 4 experts, every token routed to all 4 ----
static bool cpu_case(int64_t K, int64_t M, int n_tok, int threads, int reps) {
    const int n_exp = 4;
    ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, g_type, K, M, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_exp, n_tok);
    fill_weights(w->data, ggml_nbytes(w));
    fill_f32((float *) x->data, ggml_nelements(x));
    for (int t = 0; t < n_tok; ++t) {
        for (int s = 0; s < n_exp; ++s) { ((int32_t *) ids->data)[t*n_exp + s] = (s + t) % n_exp; }
    }
    if (n_tok > 2) { ((int32_t *) ids->data)[1] = -1; }
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_cplan plan = ggml_graph_plan(gf, threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);   // persistent: no thread start per compute
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    plan.threadpool = tp;
    plan.work_data = work.data();
    auto run = [&](bool on) {
        set_env(flag(), on ? "1" : "0");
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) { exit(1); }
    };
    float * out = (float *) y->data;
    const size_t ne = ggml_nelements(y);
    std::fill(out, out + ne, NAN);
    run(false);
    const std::vector<float> ref(out, out + ne);
    std::fill(out, out + ne, NAN);
    run(true);
    const bool ok = same(ref.data(), out, ne);
    if (!ok || reps == 0) {
        printf("%-6s cpu  K=%-5lld M=%-4lld tokens=%d %s\n", ggml_type_name(g_type), (long long) K, (long long) M, n_tok, ok ? "bit-identical OK" : "FAIL");
    }
    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return ok;
}

#ifdef TEST_MOE_CS
// ---- host expert pool: up / gate (K -> M), SiLU, down (M -> K); a job is posted the way the card posts it ----
struct pool {
    static const int64_t KMAX = 4096, MMAX = 768;
    int64_t K = 2048, M = 768;
    int n_exp = 4;
    moe_cs_job * job = new moe_cs_job();
    std::vector<float> x, out;
    std::vector<std::vector<uint8_t>> w[3];
    std::vector<const void *> src[3];
    moe_cs_role roles[3];
    pool() : x((size_t) MOE_CS_MAX_ROUTES*KMAX), out((size_t) MOE_CS_MAX_ROUTES*KMAX) { memset((void *) job, 0, sizeof(*job)); }
    void weights(int64_t K_, int64_t M_, int n_exp_) {
        K = K_; M = M_; n_exp = n_exp_;
        for (int k = 0; k < 3; ++k) {
            const int64_t n_in = k < 2 ? K : M, n_out = k < 2 ? M : K;
            w[k].assign(n_exp, {});
            src[k].assign(n_exp, nullptr);
            for (int e = 0; e < n_exp; ++e) {
                w[k][e].resize(ggml_row_size(g_type, n_in)*n_out);
                fill_weights(w[k][e].data(), w[k][e].size());
                src[k][e] = w[k][e].data();
            }
            roles[k].type = g_type;
            roles[k].n_in = n_in;
            roles[k].n_out = n_out;
            roles[k].n_expert = n_exp;
            roles[k].row_bytes = ggml_row_size(g_type, n_in);
            roles[k].src = src[k].data();
        }
    }
    void use(bool on) {
        set_env(flag(), on ? "1" : "0");
        if (!moe_cs_register_layer(0, roles)) { printf("register failed\n"); exit(1); }
    }
    // expert e[i] serves count[i] routes, route j of it for token j
    void run(const std::vector<int> & e, const std::vector<int> & count) {
        job->layer = 0;
        job->n_exp = (int) e.size();
        int q = 0;
        for (size_t i = 0; i < e.size(); ++i) {
            job->expert[i] = e[i];
            job->first[i] = q;
            for (int t = 0; t < count[i]; ++t) { job->input_row[q++] = t; }
        }
        job->first[e.size()] = q;
        job->n_route = q;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const unsigned long long want = job->seq + 1;
        job->seq = want;
        while (job->done < want) { }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    // the card gives routes of one token equal x rows
    void inputs(const std::vector<int> & count) {
        std::vector<float> tok((size_t) MOE_CS_MAX_ROUTES*KMAX);
        fill_f32(tok.data(), tok.size());
        if (g_extreme) { std::fill(tok.begin() + KMAX, tok.begin() + 2*KMAX, 0.0f); }
        size_t q = 0;
        for (int c : count) {
            for (int t = 0; t < c; ++t, ++q) { memcpy(&x[q*KMAX], &tok[(size_t) t*KMAX], KMAX*sizeof(float)); }
        }
    }
};

static bool pool_case(pool & p, const std::vector<int> & count, const char * what) {
    std::vector<int> e;
    for (size_t i = 0; i < count.size(); ++i) { e.push_back((int) i); }
    p.inputs(count);
    int routes = 0;
    for (int c : count) { routes += c; }
    auto once = [&](bool on) {
        p.use(on);
        std::fill(p.out.begin(), p.out.end(), NAN);
        p.run(e, count);
        std::vector<float> r;
        for (int q = 0; q < routes; ++q) { r.insert(r.end(), &p.out[(size_t) q*pool::KMAX], &p.out[(size_t) q*pool::KMAX] + p.K); }
        return r;
    };
    const auto ref = once(false);
    const auto got = once(true);
    bool ok = same(ref.data(), got.data(), ref.size());
    if (!g_extreme) {
        for (float v : ref) { ok = ok && std::isfinite(v); }
    }
    printf("%-6s pool K=%-5lld M=%-4lld %-22s %s\n", ggml_type_name(g_type), (long long) p.K, (long long) p.M, what,
           ok ? "bit-identical OK" : "FAIL");
    return ok;
}

static bool pool_checks(pool & p) {
    bool ok = true;
    const bool mx = g_type == GGML_TYPE_MXFP4;
    // K and M are multiples of the block size by construction (M is the down projection's row length); the tile
    // remainders come from GGML_MOE_CPU_SPLIT_ROWS_UG / _DOWN set before the pool starts
    const std::vector<std::pair<int, int>> shapes = mx
        ? std::vector<std::pair<int, int>>{{2048, 768}, {2048, 32}, {2080, 96}, {4096, 256}}
        : std::vector<std::pair<int, int>>{{2048, 768}, {2048, 256}, {4096, 256}};
    for (auto km : shapes) {
        p.weights(km.first, km.second, 4);
        ok &= pool_case(p, {1, 1, 1, 1}, "1 token");
        ok &= pool_case(p, {8, 8, 8, 8}, "8 tokens");
        ok &= pool_case(p, {11, 1, 17, 3}, "tokens 11,1,17,3");
    }
    p.weights(2048, 768, 4);
    for (int k = 0; k < 3; ++k) { p.src[k][1] = nullptr; }
    p.src[1][2] = nullptr;   // gate only
    p.src[2][3] = nullptr;   // down only
    ok &= pool_case(p, {5, 2, 9, 4}, "null experts");
    g_extreme = true;
    p.weights(2048, 768, 4);
    ok &= pool_case(p, {9, 2, 3, 1}, "extreme scales");
    g_extreme = false;
    return ok;
}

#endif

// ---- cold benches: several hundred MB of experts, 4 new random ones per step, ABBA rounds, median of 6 per side ----
static const size_t COLD_BYTES = (size_t) 384 << 20;

template <class F> static void abba(F && step, int reps, double us[2]) {
    std::vector<double> v[2];
    for (int pass = 0; pass < 12; ++pass) {
        const bool on = pass % 4 == 1 || pass % 4 == 2;
        const double t0 = now_us();
        for (int r = 0; r < reps; ++r) { step(on); }
        v[on].push_back((now_us() - t0)/reps);
    }
    for (int i = 0; i < 2; ++i) {
        std::sort(v[i].begin(), v[i].end());
        us[i] = (v[i][2] + v[i][3])/2;
    }
}

static std::vector<int> shuffled(int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) { v[i] = i; }
    std::shuffle(v.begin(), v.end(), rng);
    return v;
}

static void cpu_cold(int64_t K, int64_t M, int n_tok, int threads, int reps) {
    const int n_used = 4;
    const int n_exp = (int) (COLD_BYTES/(ggml_row_size(g_type, K)*M)) + 1;
    ggml_init_params ip = { (size_t) 768 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, g_type, K, M, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    fill_weights(w->data, ggml_nbytes(w));
    fill_f32((float *) x->data, ggml_nelements(x));
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    ggml_cplan plan = ggml_graph_plan(gf, threads, tp);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    const std::vector<int> order = shuffled(n_exp);
    size_t at = 0;
    double us[2];
    abba([&](bool on) {
        for (int s = 0; s < n_used; ++s) {
            const int e = order[at++ % n_exp];
            for (int t = 0; t < n_tok; ++t) { ((int32_t *) ids->data)[t*n_used + s] = e; }
        }
        set_env(flag(), on ? "1" : "0");
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) { exit(1); }
    }, reps, us);
    const double bytes = (double) ggml_row_size(g_type, K)*M*n_used;
    printf("COLD %-6s cpu  tokens=%d threads=%d MB=%.0f: per expert %.4f -> %.4f ms, weights %.2f -> %.2f GB/s\n",
           ggml_type_name(g_type), n_tok, threads, ggml_nbytes(w)/1e6, us[0]/1e3/n_used, us[1]/1e3/n_used,
           bytes/us[0]/1e3, bytes/us[1]/1e3);
    ggml_threadpool_free(tp);
    ggml_free(ctx);
}

#ifdef TEST_MOE_CS
static void pool_cold(pool & p, int threads, int reps) {
    const size_t per = 3*ggml_row_size(g_type, 2048)*768;
    p.weights(2048, 768, (int) (COLD_BYTES/per) + 1);
    const std::vector<int> order = shuffled(p.n_exp);
    for (int n_tok : {1, 2, 4, 8}) {
        const std::vector<int> count(4, n_tok);
        p.inputs(count);
        size_t at = 0;
        std::vector<int> e(4);
        double us[2];
        p.use(false);
        int cur = 0;
        abba([&](bool on) {
            if ((int) on != cur) { p.use(on); cur = on; }
            for (int i = 0; i < 4; ++i) { e[i] = order[at++ % p.n_exp]; }
            p.run(e, count);
        }, reps, us);
        const double bytes = (double) per*4;
        printf("COLD %-6s pool tokens=%d threads=%d MB=%.0f: per expert (up+gate+down) %.4f -> %.4f ms, weights %.2f -> "
               "%.2f GB/s\n", ggml_type_name(g_type), n_tok, threads, per*p.n_exp/1e6, us[0]/4e3, us[1]/4e3,
               bytes/us[0]/1e3, bytes/us[1]/1e3);
    }
}
#endif

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::max(1, atoi(argv[1])) : 0;
    const int threads = argc > 2 ? std::max(1, atoi(argv[2])) : 4;
    ggml_cpu_init();
    bool ok = true;
    const std::vector<ggml_type> types = { GGML_TYPE_MXFP4, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS };
    for (ggml_type type : types) {
        g_type = type;
        if (!reps) {
            // row counts off the 2-, 4- and 16-row tiles, token counts past one group of 4 and 8; MXFP4 also odd block
            // counts
            const std::vector<std::pair<int, int>> shapes = type == GGML_TYPE_MXFP4
                ? std::vector<std::pair<int, int>>{{32, 1}, {96, 13}, {2048, 70}, {16384, 5}, {16416, 5}}
                : std::vector<std::pair<int, int>>{{256, 1}, {768, 13}, {2048, 70}, {16384, 5}, {16640, 3}};
            for (int extreme = 0; extreme < 2; ++extreme) {
                g_extreme = extreme;
                for (auto km : shapes) {
                    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) { ok &= cpu_case(km.first, km.second, n, threads, 0); }
                }
                g_extreme = false;
            }
            ok &= scalar_case(2048, 64, threads);
        } else {
            for (int n : {1, 2, 4, 8}) { cpu_cold(2048, 768, n, threads, reps); }
        }
    }
#ifdef TEST_MOE_CS
    set_env("GGML_MOE_CPU_SPLIT_THREADS", std::to_string(threads).c_str());
    if (!reps) {
        set_env("GGML_MOE_CPU_SPLIT_ROWS_UG", "13");
        set_env("GGML_MOE_CPU_SPLIT_ROWS_DOWN", "37");
    }
    {
        pool * p = new pool();   // lives as long as the pool threads
        if (!moe_cs_start(p->job, p->x.data(), pool::KMAX, p->out.data(), pool::KMAX, pool::MMAX, pool::KMAX)) {
            printf("pool start failed\n");
            return 1;
        }
        for (ggml_type type : types) {
            g_type = type;
            if (type == GGML_TYPE_IQ2_XXS) { continue; }   // CPU backend only: the pool has its own grouped IQ2 rows
            if (reps) { pool_cold(*p, threads, reps); } else { ok &= pool_checks(*p); }
        }
    }
#endif
    printf("test-mxfp4-mt: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
