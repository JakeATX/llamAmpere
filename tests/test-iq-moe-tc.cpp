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

enum routing { ROUTE_RANDOM, ROUTE_SAME, ROUTE_HOT, ROUTE_SKIP, ROUTE_UNIQUE };
static const char * routing_name[] = { "random", "same", "hot", "skip", "unique" };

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
            } else if (s.route == ROUTE_UNIQUE) {
                id = (t * s.n_used + u) % s.n_experts; // one column per expert when experts >= routes
            } else if (s.route == ROUTE_SKIP && (t + u) % 5 == 0) {
                id = -1;
            }
            p.ids[(size_t) t * s.n_used + u] = id;
        }
    }
    return p;
}

// activations as the int8 paths see them: one scale per 32 values, codes in [-127, 127]
static std::vector<float> round_to_int8(const std::vector<float> & x) {
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); i += 32) {
        float amax = 0.0f;
        for (size_t j = i; j < i + 32; ++j) {
            amax = std::max(amax, std::fabs(x[j]));
        }
        const float d_inv = 127.0f / amax;
        const float d = 1.0f / d_inv;
        for (size_t j = i; j < i + 32; ++j) {
            y[j] = d * std::round(x[j] * d_inv);
        }
    }
    return y;
}

// what FP16 activations would see (11 significant bits), for the IQ1_M accuracy note
static std::vector<float> round_to_fp16(const std::vector<float> & x) {
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x[i]));
    }
    return y;
}

static std::vector<float> reference(const problem & p, const std::vector<float> & act) {
    const shape & s = p.s;
    std::vector<float> out((size_t) s.m * s.n_used * s.n_tokens, 0.0f);
    for (int t = 0; t < s.n_tokens; ++t) {
        for (int u = 0; u < s.n_used; ++u) {
            const int id = p.ids[(size_t) t * s.n_used + u];
            if (id < 0) {
                continue;
            }
            const float * x = act.data() + ((size_t) t * (s.broadcast ? 1 : s.n_used) + (s.broadcast ? 0 : u)) * s.k;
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

// largest element error relative to the RMS of its output row (m values of one route)
static double max_rel(const std::vector<float> & a, const std::vector<float> & b, const int m) {
    double worst = 0.0;
    for (size_t r = 0; r + m <= a.size(); r += m) {
        double n = 0.0, e = 0.0;
        for (int i = 0; i < m; ++i) {
            if (!std::isfinite(a[r + i])) {
                return INFINITY;
            }
            n += (double) b[r + i] * b[r + i];
            e = std::max(e, std::fabs((double) a[r + i] - b[r + i]));
        }
        const double rms = std::sqrt(n / m);
        worst = std::max(worst, rms > 0.0 ? e / rms : e);
    }
    return worst;
}

// IQ1_S: the existing path keeps its weight scales in FP16, this one in FP32; the other types do the same arithmetic
static double nmse_limit(const ggml_type type) { return type == GGML_TYPE_IQ1_S ? 2e-6 : 1e-10; }
static double elem_limit(const ggml_type type) { return type == GGML_TYPE_IQ1_S ? 1e-2 : 1e-4; }

// against the host int8 reference an activation code next to a .5 tie can differ from the device quantizer by one, so
// these limits are looser than the new-vs-old ones (the sharp test where the existing path does the same arithmetic)
static double ref8_nmse_limit(const ggml_type type) { return type == GGML_TYPE_IQ1_S ? 2e-6 : 1e-8; }
static double ref8_elem_limit(const ggml_type type) { return type == GGML_TYPE_IQ1_S ? 1e-2 : 3e-3; }

static std::vector<float> run_counted(ggml_backend_t backend, graph & g, const bool tc, int64_t & launches) {
    const int64_t before = ggml_backend_cuda_iq_moe_tc_launches();
    std::vector<float> out = run(backend, g, tc);
    launches = ggml_backend_cuda_iq_moe_tc_launches() - before;
    return out;
}

// cases that must reach the kernel
static void check_kernel(ggml_backend_t backend, const ggml_type type, const shape & s, int & cases, int & fails) {
    const problem p = make_problem(type, s, true, 8);
    const std::vector<float> ref  = reference(p, p.x);
    const std::vector<float> ref8 = reference(p, round_to_int8(p.x));
    graph g(backend, p);
    int64_t n_old = 0, n_new = 0;
    const std::vector<float> a = run_counted(backend, g, false, n_old);
    const std::vector<float> b = run_counted(backend, g, true, n_new);
    const double e_old = nmse(a, ref), e_new = nmse(b, ref), diff = nmse(b, a);
    const double e8 = nmse(b, ref8), m8 = max_rel(b, ref8, s.m);
    bool zero_ok = true; // skipped routes must be exact zero
    for (size_t r = 0; r < p.ids.size(); ++r) {
        for (int i = 0; p.ids[r] < 0 && i < s.m; ++i) {
            zero_ok = zero_ok && b[r * s.m + i] == 0.0f;
        }
    }
    bool ok = n_old == 0 && n_new == 1 && zero_ok && e_new < 2e-4 && e8 <= ref8_nmse_limit(type) && m8 <= ref8_elem_limit(type);
    if (type != GGML_TYPE_IQ1_M) { // IQ1_M: the existing path is FP32 for experts with many rows
        ok = ok && diff <= nmse_limit(type) && max_rel(b, a, s.m) <= elem_limit(type);
    }
    cases++;
    fails += !ok;
    printf("%-4s %-8s k=%-4d m=%-4d experts=%-2d used=%d tokens=%-3d bcast=%d route=%-6s kernel=%d nmse old/new/diff %.3g %.3g %.3g "
        "int8ref %.3g max %.3g\n", ok ? "OK" : "FAIL", ggml_type_name(type), s.k, s.m, s.n_experts, s.n_used, s.n_tokens,
        (int) s.broadcast, routing_name[s.route], (int) n_new, e_old, e_new, diff, e8, m8);
    if (type == GGML_TYPE_IQ1_M) {
        printf("     iq1_m activations: nmse vs FP32 ref: int8 %.3g, fp16 (host arithmetic) %.3g\n",
            nmse(ref8, ref), nmse(reference(p, round_to_fp16(p.x)), ref));
    }
}

// cases that must stay on the existing path (and must not abort)
static void check_fallback(ggml_backend_t backend, const ggml_type type, const char * what, const int tokens,
        const char * env, const char * value, const char * restore, int & cases, int & fails) {
    const shape s = { 512, 96, 16, 4, tokens, true, ROUTE_RANDOM };
    const problem p = make_problem(type, s, true, 8);
    graph g(backend, p);
    set_env(env, value);
    int64_t launches = 0;
    const std::vector<float> b = run_counted(backend, g, true, launches);
    set_env(env, restore);
    const double e = nmse(b, reference(p, p.x));
    const bool ok = launches == 0 && e < 2e-4;
    cases++;
    fails += !ok;
    printf("%-4s %-8s fallback (%s) tokens=%d kernel=%d nmse %.3g\n", ok ? "OK" : "FAIL", ggml_type_name(type), what, tokens,
        (int) launches, e);
}

// the MoE feed-forward shape: gate and up MUL_MAT_ID on one activation tensor, then GLU
static void check_glu(ggml_backend_t backend, const ggml_type type, int & cases, int & fails) {
    const shape s = { 512, 320, 16, 4, 67, true, ROUTE_RANDOM };
    const problem up = make_problem(type, s, false, 8);
    shape sg = s;
    sg.m = s.m + 1; // another seed for the gate weights
    const problem gate = make_problem(type, sg, false, 8);

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a_up = ggml_new_tensor_3d(ctx, type, s.k, s.m, s.n_experts);
    ggml_tensor * a_gt = ggml_new_tensor_3d(ctx, type, s.k, s.m, s.n_experts);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, 1, s.n_tokens);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, s.n_tokens);
    ggml_tensor * u    = ggml_mul_mat_id(ctx, a_up, x, ids);
    ggml_tensor * v    = ggml_mul_mat_id(ctx, a_gt, x, ids);
    ggml_tensor * out  = ggml_swiglu_split(ctx, u, v);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(a_up, up.weights.data(), 0, ggml_nbytes(a_up));
    ggml_backend_tensor_set(a_gt, gate.weights.data(), 0, ggml_nbytes(a_gt)); // a prefix of the gate problem: whole rows, so valid blocks
    ggml_backend_tensor_set(x, up.x.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, up.ids.data(), 0, ggml_nbytes(ids));

    std::vector<float> res[2];
    int64_t launches[2] = { 0, 0 };
    for (int tc = 0; tc < 2; ++tc) {
        set_path(tc != 0);
        for (int rep = 0; rep < 3; ++rep) { // repeated computes of one graph
            res[tc].assign(ggml_nelements(out), NAN);
            ggml_backend_tensor_set(out, res[tc].data(), 0, ggml_nbytes(out));
            const int64_t before = ggml_backend_cuda_iq_moe_tc_launches();
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, res[tc].data(), 0, ggml_nbytes(out));
            launches[tc] += ggml_backend_cuda_iq_moe_tc_launches() - before;
        }
    }
    const double diff = nmse(res[1], res[0]);
    const bool ok = launches[0] == 0 && launches[1] == 6 && diff <= (type == GGML_TYPE_IQ1_M ? 2e-4 : nmse_limit(type));
    cases++;
    fails += !ok;
    printf("%-4s %-8s gate/up/glu graph, 3 computes: kernel launches off %d on %d, nmse on vs off %.3g\n",
        ok ? "OK" : "FAIL", ggml_type_name(type), (int) launches[0], (int) launches[1], diff);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static int correctness(ggml_backend_t backend) {
    // 9 tokens or more: smaller batches go to the matvec path first
    static const shape shapes[] = {
        // k,   m,  experts, used, tokens, broadcast, routing
        {  256,  96,   8,  2,    9, true,  ROUTE_RANDOM },
        {  256, 130,   8,  2,   17, false, ROUTE_RANDOM },
        {  256,   7,   8,  2,    9, true,  ROUTE_RANDOM }, // m below the 16 rows of a warp
        {  512, 129,  18,  2,    9, true,  ROUTE_UNIQUE }, // one column per expert, m = 128 + 1
        {  256, 257,  40,  2,   12, false, ROUTE_UNIQUE }, // one column per expert, m = 256 + 1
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
        for (const shape & s : shapes) {
            check_kernel(backend, type, s, cases, fails);
        }
        check_glu(backend, type, cases, fails);
        check_fallback(backend, type, "5 tokens", 5, "GGML_CUDA_IQ_MOE_TC_MIN", "1", "1", cases, fails);
        check_fallback(backend, type, "below MIN", 100, "GGML_CUDA_IQ_MOE_TC_MIN", "101", "1", cases, fails);
        check_fallback(backend, type, "above MAX", 100, "GGML_CUDA_IQ_MOE_TC_MAX", "24", "1000000", cases, fails);
    }
    check_fallback(backend, GGML_TYPE_IQ1_M, "IQ1M switch off", 100, "GGML_CUDA_IQ_MOE_TC_IQ1M", "0", "1", cases, fails);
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

struct bench_config {
    const char * name;
    int n_experts, n_used;
    routing route;
    bool both;     // gate/up and down shapes, else gate/up only
    int min_rows;  // smallest token count timed
};

static int bench(ggml_backend_t backend) {
    // "up": k=2048 -> m=1024, one activation row per token; "down": k=1024 -> m=2048, one row per route
    static const bench_config configs[] = {
        { "e64u6",     64, 6, ROUTE_RANDOM, true,   32 },
        { "e256u8",   256, 8, ROUTE_RANDOM, false, 128 },
        { "e64u6hot",  64, 6, ROUTE_HOT,    false, 512 },
    };
    const int rows[] = { 32, 128, 512, 2048 };
    int bad = 0;
    for (const bench_config & c : configs) {
        for (const ggml_type type : types) {
            for (int down = 0; down < (c.both ? 2 : 1); ++down) {
                for (const int n : rows) {
                    if (n < c.min_rows) {
                        continue;
                    }
                    const shape s = { down ? 1024 : 2048, down ? 2048 : 1024, c.n_experts, c.n_used, n, down == 0, c.route };
                    const problem p = make_problem(type, s, false, 2);
                    graph g(backend, p);
                    const int reps = n <= 128 ? 30 : n <= 512 ? 15 : 6;
                    time_ms(backend, g, false, 2);
                    time_ms(backend, g, true, 2);
                    const int64_t before = ggml_backend_cuda_iq_moe_tc_launches();
                    std::vector<double> a, b;
                    for (int round = 0; round < 5; ++round) { // old and new in turns
                        a.push_back(time_ms(backend, g, false, reps));
                        b.push_back(time_ms(backend, g, true, reps));
                    }
                    const bool valid = ggml_backend_cuda_iq_moe_tc_launches() - before == 5 * reps;
                    bad += !valid;
                    std::sort(a.begin(), a.end());
                    std::sort(b.begin(), b.end());
                    printf("%s %-8s %-8s %-4s tokens=%-4d old %.3f ms [%.3f..%.3f] new %.3f ms [%.3f..%.3f] ratio %.2fx\n",
                        valid ? "BENCH" : "BENCH-INVALID", c.name, ggml_type_name(type), down ? "down" : "up", n,
                        a[2], a[0], a[4], b[2], b[0], b[4], a[2] / b[2]);
                    fflush(stdout);
                }
            }
        }
    }
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    // a captured CUDA graph replays whatever path was recorded, so the switch would have no effect on later computes
    set_env("GGML_CUDA_DISABLE_GRAPHS", "1");
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }
    set_env("GGML_CUDA_IQ_MOE_TC_MIN", "1");
    set_env("GGML_CUDA_IQ_MOE_TC_MAX", "1000000"); // the kernel is tested and timed at every size
    set_env("GGML_CUDA_IQ_MOE_TC_IQ1M", "1");
    const int rc = argc > 1 && strcmp(argv[1], "bench") == 0 ? bench(backend) : correctness(backend);
    ggml_backend_free(backend);
    ggml_quantize_free();
    return rc;
}
