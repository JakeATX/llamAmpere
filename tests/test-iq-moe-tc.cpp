// MUL_MAT_ID with low-bit grid experts on CUDA: the tensor-core path (GGML_CUDA_IQ_MOE_TC=1) against the existing
// path (switch off) and an FP32 reference built from the dequantized weights.
//
//   test-iq-moe-tc          correctness: every type, empty experts, very uneven routing, NaN-prefilled output
//   test-iq-moe-tc bench    kernel-level timing, existing path vs tensor-core path

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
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

enum routing { ROUTE_RANDOM, ROUTE_SAME, ROUTE_HOT, ROUTE_SKIP };
static const char * routing_name[] = { "random", "same", "hot", "skip" };

static const ggml_type types[] = {
    GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_Q1_0, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
};

struct shape {
    int k, m, n_experts, n_used, n_tokens;
    bool broadcast; // one activation row per token (gate / up)
    routing route;
};

struct problem {
    shape s;
    ggml_type type;
    std::vector<uint8_t> weights;     // quantized experts
    std::vector<float>   weights_f32; // their dequantized values (correctness runs only)
    std::vector<float>   x;
    std::vector<int32_t> ids;
};

static problem make_problem(const ggml_type type, const shape & s, const bool need_f32, const int n_distinct) {
    problem p;
    p.s = s;
    p.type = type;
    std::mt19937 rng(1234 + s.k + s.m * 7 + s.n_tokens * 13 + (int) type);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    const size_t row_bytes = ggml_row_size(type, s.k);
    const size_t exp_bytes = row_bytes * s.m;
    p.weights.resize(exp_bytes * s.n_experts);
    const int nd = std::min(n_distinct, s.n_experts);
    std::vector<float> src((size_t) s.k * s.m);
    std::vector<float> imatrix(s.k, 1.0f);
    ggml_quantize_init(type);
    for (int e = 0; e < nd; ++e) {
        for (float & v : src) {
            v = 0.02f * normal(rng);
        }
        ggml_quantize_chunk(type, src.data(), p.weights.data() + e * exp_bytes, 0, s.m, s.k, imatrix.data());
    }
    for (int e = nd; e < s.n_experts; ++e) {
        memcpy(p.weights.data() + e * exp_bytes, p.weights.data() + (e % nd) * exp_bytes, exp_bytes);
    }
    if (need_f32) {
        p.weights_f32.resize((size_t) s.k * s.m * s.n_experts);
        const auto * traits = ggml_get_type_traits(type);
        for (int64_t r = 0; r < (int64_t) s.m * s.n_experts; ++r) {
            traits->to_float(p.weights.data() + r * row_bytes, p.weights_f32.data() + r * s.k, s.k);
        }
    }
    p.x.resize((size_t) s.k * (s.broadcast ? 1 : s.n_used) * s.n_tokens);
    for (float & v : p.x) {
        v = normal(rng);
    }
    p.ids.resize((size_t) s.n_used * s.n_tokens);
    std::vector<int32_t> perm(s.n_experts);
    for (int t = 0; t < s.n_tokens; ++t) {
        for (int e = 0; e < s.n_experts; ++e) {
            perm[e] = e;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int u = 0; u < s.n_used; ++u) {
            int32_t id = perm[u];
            if (s.route == ROUTE_SAME) {
                id = s.n_experts - 1 - u; // every token on the same experts, all others empty
            } else if (s.route == ROUTE_HOT && u == 0) {
                id = perm[0] == 1 || perm[0] == 0 ? perm[0] : 0; // slot 0 piles onto two experts
                for (int v = 1; v < s.n_used; ++v) {
                    if (perm[v] == id) {
                        std::swap(perm[v], perm[0]);
                    }
                }
            } else if (s.route == ROUTE_SKIP && (t + u) % 5 == 0) {
                id = -1;
            }
            p.ids[(size_t) t * s.n_used + u] = id;
        }
    }
    return p;
}

static std::vector<float> reference(const problem & p) {
    const shape & s = p.s;
    std::vector<float> out((size_t) s.m * s.n_used * s.n_tokens, 0.0f);
    for (int t = 0; t < s.n_tokens; ++t) {
        for (int u = 0; u < s.n_used; ++u) {
            const int id = p.ids[(size_t) t * s.n_used + u];
            if (id < 0) {
                continue;
            }
            const float * x = p.x.data() + ((size_t) t * (s.broadcast ? 1 : s.n_used) + (s.broadcast ? 0 : u)) * s.k;
            const float * w = p.weights_f32.data() + (size_t) id * s.m * s.k;
            float * o = out.data() + ((size_t) t * s.n_used + u) * s.m;
            for (int r = 0; r < s.m; ++r) {
                double sum = 0.0;
                for (int i = 0; i < s.k; ++i) {
                    sum += (double) w[(size_t) r * s.k + i] * x[i];
                }
                o[r] = (float) sum;
            }
        }
    }
    return out;
}

struct graph {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * out = nullptr;

    graph(ggml_backend_t backend, const problem & p) {
        const shape & s = p.s;
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, p.type, s.k, s.m, s.n_experts);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, s.broadcast ? 1 : s.n_used, s.n_tokens);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, s.n_tokens);
        out = ggml_mul_mat_id(ctx, as, b, ids);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
        ggml_backend_tensor_set(as, p.weights.data(), 0, ggml_nbytes(as));
        ggml_backend_tensor_set(b, p.x.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, p.ids.data(), 0, ggml_nbytes(ids));
    }
    ~graph() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void set_path(const bool tc) {
    set_env("GGML_CUDA_IQ_MOE_TC", tc ? "1" : "0");
}

static std::vector<float> run(ggml_backend_t backend, graph & g, const bool tc) {
    std::vector<float> out(ggml_nelements(g.out), NAN);
    ggml_backend_tensor_set(g.out, out.data(), 0, ggml_nbytes(g.out));
    set_path(tc);
    GGML_ASSERT(ggml_backend_graph_compute(backend, g.gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
    return out;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double d = 0.0, n = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) {
            return INFINITY;
        }
        d += (double) (a[i] - b[i]) * (a[i] - b[i]);
        n += (double) b[i] * b[i];
    }
    return n > 0.0 ? d / n : d;
}

static int correctness(ggml_backend_t backend) {
    static const shape shapes[] = {
        // k,   m,  experts, used, tokens, broadcast, routing
        {  256,  96,   8,  2,    1, true,  ROUTE_RANDOM },
        {  256, 130,   8,  2,    7, false, ROUTE_RANDOM },
        {  512, 128,  64,  2,    9, true,  ROUTE_RANDOM }, // most experts empty
        {  768, 257,  16,  4,   33, false, ROUTE_RANDOM },
        {  512, 384,  16,  4,  100, true,  ROUTE_SAME   }, // 4 experts take everything
        {  512, 129,  16,  4,  131, false, ROUTE_HOT    },
        {  256, 320,   8,  2,  300, true,  ROUTE_SAME   }, // wide tiles
        {  512, 200,  32,  3,   65, false, ROUTE_SKIP   }, // id -1
        { 1280,  64,   4,  1,   41, true,  ROUTE_RANDOM },
    };
    int fails = 0, cases = 0;
    for (const ggml_type type : types) {
        double worst_old = 0.0, worst_new = 0.0, worst_diff = 0.0;
        for (const shape & s : shapes) {
            const problem p = make_problem(type, s, true, 8);
            const std::vector<float> ref = reference(p);
            graph g(backend, p);
            const std::vector<float> a = run(backend, g, false);
            const std::vector<float> b = run(backend, g, true);
            const double e_old = nmse(a, ref), e_new = nmse(b, ref), diff = nmse(b, a);
            // skipped routes must be exact zero
            bool zero_ok = true;
            for (size_t r = 0; r < p.ids.size(); ++r) {
                for (int i = 0; p.ids[r] < 0 && i < s.m; ++i) {
                    zero_ok = zero_ok && b[r * s.m + i] == 0.0f;
                }
            }
            const bool ok = zero_ok && std::isfinite(e_new) && diff < 5e-4 && e_new <= std::max(1.5 * e_old, 2e-4);
            cases++;
            fails += !ok;
            worst_old = std::max(worst_old, e_old);
            worst_new = std::max(worst_new, e_new);
            worst_diff = std::max(worst_diff, diff);
            printf("%-4s %-8s k=%-4d m=%-4d experts=%-2d used=%d tokens=%-3d bcast=%d route=%-6s nmse old/new/diff %.3g %.3g %.3g\n",
                ok ? "OK" : "FAIL", ggml_type_name(type), s.k, s.m, s.n_experts, s.n_used, s.n_tokens, (int) s.broadcast,
                routing_name[s.route], e_old, e_new, diff);
        }
        printf("== %s worst nmse vs FP32: old %.6g new %.6g; new vs old %.6g\n",
            ggml_type_name(type), worst_old, worst_new, worst_diff);
    }
    printf("%d/%d passed\n", cases - fails, cases);
    return fails ? 1 : 0;
}

static double time_ms(ggml_backend_t backend, graph & g, const bool tc, const int reps) {
    set_path(tc);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, g.gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static int bench(ggml_backend_t backend) {
    // "up": k=2048 -> m=1024, one activation row per token; "down": k=1024 -> m=2048, one row per route
    const int rows[] = { 32, 128, 512, 2048 };
    for (const ggml_type type : types) {
        for (int down = 0; down < 2; ++down) {
            for (const int n : rows) {
                const shape s = { down ? 1024 : 2048, down ? 2048 : 1024, 64, 6, n, down == 0, ROUTE_RANDOM };
                const problem p = make_problem(type, s, false, 2);
                graph g(backend, p);
                const int reps = n <= 128 ? 40 : n <= 512 ? 20 : 8;
                time_ms(backend, g, false, 2);
                time_ms(backend, g, true, 2);
                std::vector<double> a, b;
                for (int round = 0; round < 5; ++round) { // old and new in turns
                    a.push_back(time_ms(backend, g, false, reps));
                    b.push_back(time_ms(backend, g, true, reps));
                }
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                printf("BENCH %-8s %-4s tokens=%-4d old %.3f ms [%.3f..%.3f] new %.3f ms [%.3f..%.3f] ratio %.2fx\n",
                    ggml_type_name(type), down ? "down" : "up", n, a[2], a[0], a[4], b[2], b[0], b[4], a[2] / b[2]);
                fflush(stdout);
            }
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }
    set_env("GGML_CUDA_IQ_MOE_TC_MIN", "1");
    set_env("GGML_CUDA_IQ_MOE_TC_IQ1M", "1");
    const int rc = argc > 1 && strcmp(argv[1], "bench") == 0 ? bench(backend) : correctness(backend);
    ggml_backend_free(backend);
    ggml_quantize_free();
    return rc;
}
