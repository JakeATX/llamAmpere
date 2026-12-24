// Multi-token rows (MXFP4: GGML_CPU_MXFP4_MT=1; IQ1_S / IQ1_M: GGML_CPU_IQ1_MT=1) against the one-row kernel, bit for bit, on the CPU backend's MUL_MAT_ID
// and (CUDA builds; no GPU is used) on the host expert pool.
//   test-mxfp4-mt                 identity checks
//   test-mxfp4-mt <reps> <threads> also time old / new in ABBA order at 1, 2, 4, 8 tokens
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

static void fill_mx(uint8_t * p, size_t nbytes) {   // blocks of 1 exponent byte + 16 code bytes
    for (size_t i = 0; i < nbytes; ++i) { p[i] = i % 17 == 0 ? (uint8_t) (121 + rng() % 7) : (uint8_t) rng(); }
}

static ggml_type g_type = GGML_TYPE_MXFP4;

static const char * flag() { return g_type == GGML_TYPE_MXFP4 ? "GGML_CPU_MXFP4_MT" : "GGML_CPU_IQ1_MT"; }

// weights of g_type: MXFP4 blocks have 32 values, IQ1 blocks 256
static void fill_weights(void * p, size_t nbytes) {
    if (g_type == GGML_TYPE_MXFP4) { fill_mx((uint8_t *) p, nbytes); return; }
    uint8_t * b = (uint8_t *) p;
    for (size_t i = 0; i < nbytes; ++i) { b[i] = (uint8_t) rng(); }
    const size_t bs = ggml_type_size(g_type);
    for (size_t off = 0; off + bs <= nbytes; off += bs) {   // keep the block scale finite and small
        const uint16_t d = ggml_fp32_to_fp16(0.001f + 0.00001f*(float) (rng() % 1000));
        if (g_type == GGML_TYPE_IQ1_S) {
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
    const bool ok = memcmp(ref.data(), out, ne*sizeof(float)) == 0;
    if (!ok || reps == 0) {
        printf("%-6s cpu  K=%-5lld M=%-4lld tokens=%d %s\n", ggml_type_name(g_type), (long long) K, (long long) M, n_tok, ok ? "bit-identical OK" : "FAIL");
    }
    if (reps) {
        double us[2] = { 1e30, 1e30 };   // best of 9 ABBA rounds per side
        for (int pass = 0; pass < 36; ++pass) {
            const bool on = (pass % 4) == 1 || (pass % 4) == 2;
            run(on);
            const double t0 = now_us();
            for (int r = 0; r < reps; ++r) { run(on); }
            us[on] = std::min(us[on], (now_us() - t0)/reps);
        }
        const double bytes = (double) ggml_row_size(g_type, K)*M*n_exp;
        printf("BENCH %s cpu  K=%lld M=%lld tokens=%d threads=%d: per expert %.4f -> %.4f ms, weights %.2f -> %.2f GB/s, "
               "%.2fx\n", ggml_type_name(g_type), (long long) K, (long long) M, n_tok, threads, us[0]/1e3/n_exp, us[1]/1e3/n_exp, bytes/us[0]/1e3,
               bytes/us[1]/1e3, us[0]/us[1]);
    }
    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return ok;
}

#ifdef TEST_MOE_CS
// ---- host expert pool: up / gate (K -> M), SiLU, down (M -> K); a job is posted the way the card posts it ----
struct pool {
    static const int n_exp = 4;
    int64_t K, M;
    moe_cs_job * job = new moe_cs_job();
    std::vector<float> x, out;
    pool(int64_t K_, int64_t M_) : K(K_), M(M_), x((size_t) MOE_CS_MAX_ROUTES*K_), out((size_t) MOE_CS_MAX_ROUTES*K_) {
        memset((void *) job, 0, sizeof(*job));
    }
    std::vector<uint8_t> w[3][n_exp];
    const void * src[3][n_exp];
    moe_cs_role roles[3];
    void weights() {
        for (int k = 0; k < 3; ++k) {
            const int64_t n_in = k < 2 ? K : M, n_out = k < 2 ? M : K;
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
            roles[k].src = src[k];
        }
    }
    void use(bool on) {
        set_env(flag(), on ? "1" : "0");
        if (!moe_cs_register_layer(0, roles)) { printf("register failed\n"); exit(1); }
    }
    void run(int n_tok) {
        job->layer = 0;
        job->n_exp = n_exp;
        job->n_route = n_exp*n_tok;
        for (int i = 0; i < n_exp; ++i) {
            job->expert[i] = i;
            job->first[i] = i*n_tok;
            for (int t = 0; t < n_tok; ++t) { job->input_row[i*n_tok + t] = t; }
        }
        job->first[n_exp] = n_exp*n_tok;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const unsigned long long want = job->seq + 1;
        job->seq = want;
        while (job->done < want) { }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
};

static bool pool_case(pool & p, int n_tok, int threads, int reps) {
    // the card gives routes of one token equal input_row ids and equal x rows
    for (int i = 0; i < pool::n_exp; ++i) {
        for (int t = 0; t < n_tok; ++t) {
            if (i > 0) { memcpy(&p.x[(size_t) (i*n_tok + t)*p.K], &p.x[(size_t) t*p.K], p.K*sizeof(float)); }
        }
    }
    const size_t ne = (size_t) pool::n_exp*n_tok*p.K;
    p.use(false);
    std::fill(p.out.begin(), p.out.end(), NAN);
    p.run(n_tok);
    const std::vector<float> ref(p.out.begin(), p.out.begin() + ne);
    p.use(true);
    std::fill(p.out.begin(), p.out.end(), NAN);
    p.run(n_tok);
    bool ok = memcmp(ref.data(), p.out.data(), ne*sizeof(float)) == 0;
    for (size_t i = 0; i < ne; ++i) { ok = ok && std::isfinite(ref[i]); }
    if (!ok || reps == 0) {
        printf("%-6s pool K=%-5lld M=%-4lld tokens=%d %s\n", ggml_type_name(g_type), (long long) p.K, (long long) p.M, n_tok, ok ? "bit-identical OK" : "FAIL");
    }
    if (reps) {
        double us[2] = { 1e30, 1e30 };   // best of 9 ABBA rounds per side
        for (int pass = 0; pass < 36; ++pass) {
            const bool on = (pass % 4) == 1 || (pass % 4) == 2;
            p.use(on);
            p.run(n_tok);
            const double t0 = now_us();
            for (int r = 0; r < reps; ++r) { p.run(n_tok); }
            us[on] = std::min(us[on], (now_us() - t0)/reps);
        }
        double bytes = 0;
        for (int k = 0; k < 3; ++k) { bytes += (double) p.w[k][0].size()*pool::n_exp; }
        printf("BENCH %s pool K=%lld M=%lld tokens=%d threads=%d: per expert (up+gate+down) %.4f -> %.4f ms, weights "
               "%.2f -> %.2f GB/s, %.2fx\n", ggml_type_name(g_type), (long long) p.K, (long long) p.M, n_tok, threads, us[0]/1e3/pool::n_exp,
               us[1]/1e3/pool::n_exp, bytes/us[0]/1e3, bytes/us[1]/1e3, us[0]/us[1]);
    }
    return ok;
}
#endif

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::max(1, atoi(argv[1])) : 0;
    const int threads = argc > 2 ? std::max(1, atoi(argv[2])) : 4;
    ggml_cpu_init();
    bool ok = true;
    const std::vector<ggml_type> types = { GGML_TYPE_MXFP4, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M };
    for (ggml_type type : types) {
        g_type = type;
        if (!reps) {
            // row counts off the 2-, 4- and 16-row tiles, token counts past one group of 8; MXFP4 also odd block counts
            const std::vector<std::pair<int, int>> shapes = type == GGML_TYPE_MXFP4
                ? std::vector<std::pair<int, int>>{{32, 1}, {96, 13}, {2048, 70}, {16384, 5}, {16416, 5}}
                : std::vector<std::pair<int, int>>{{256, 1}, {768, 13}, {2048, 70}, {16384, 5}, {16640, 3}};
            for (auto km : shapes) {
                for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) { ok &= cpu_case(km.first, km.second, n, threads, 0); }
            }
        } else {
            for (int n : {1, 2, 4, 8}) { cpu_case(2048, 768, n, threads, reps); }
        }
    }
#ifdef TEST_MOE_CS
    set_env("GGML_MOE_CPU_SPLIT_THREADS", std::to_string(threads).c_str());
    {
        pool * p = new pool(2048, 768);   // lives as long as the pool threads
        if (!moe_cs_start(p->job, p->x.data(), 2048, p->out.data(), 2048, 768, 2048)) { printf("pool start failed\n"); return 1; }
        for (ggml_type type : types) {
            g_type = type;
            p->weights();
            fill_f32(p->x.data(), p->x.size());
            for (int n : {1, 2, 4, 8}) { ok &= pool_case(*p, n, threads, reps); }
        }
    }
#endif
    printf("test-mxfp4-mt: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
