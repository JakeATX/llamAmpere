// NUMA tensor parallelism of the CPU backend (--numa tp, ggml-cpu/numa-tp.h) on simulated nodes:
//  - MUL_MAT and MUL_MAT_ID with row- and column-split shards against the unsharded op: row splits are bit-exact, column
//    splits within 1e-4 (the partial sums are added in another order);
//  - which weights are sharded, the fallbacks, where the shard pages are, and register / compute / unregister cycles.
// Run it with OMP_WAIT_POLICY=passive on a busy machine.
//   test-numa-tp [type]: only the parity runs of one type
//   test-numa-tp --bench [MiB] [threads] [nodes]: matrix-vector time with and without shards (nodes 0: the real ones)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait5v.h"
#include "ggml-aitvl.h"
#include "numa-tp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

static std::mt19937 rng(20270101);

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(cond, ...) do { \
        n_checks++; \
        if (!(cond)) { \
            n_failed++; \
            printf("FAIL %s:%d: %s: ", __func__, __LINE__, #cond); \
            printf(__VA_ARGS__); \
            printf("\n"); \
        } \
    } while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static const char * split_name(ggml_numa_tp_split_dim split) {
    return split == GGML_NUMA_TP_SPLIT_ROW ? "row" : "col";
}

static ggml_context_ptr make_ctx(size_t size) {
    return ggml_context_ptr(ggml_init({ size, nullptr, false }));
}

static void fill_f32(ggml_tensor * t) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float * data = (float *) t->data;
    for (size_t i = 0; i < ggml_nbytes(t)/sizeof(float); ++i) {
        data[i] = dist(rng);
    }
}

// types whose encoder is too slow for a unit test, or missing: any bits are valid codes
static bool random_bits(ggml_type type) {
    return ggml_ai4_rate(type) != 0 || ggml_is_aitv(type) || ggml_is_aitvl(type) || ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
}

static void fill_weight(ggml_tensor * t) {
    if (random_bits(t->type)) {
        uint8_t * data = (uint8_t *) t->data;
        for (size_t i = 0; i < ggml_nbytes(t); ++i) {
            data[i] = (uint8_t) (rng() & 0xBF); // without this exponent bit no fp16 or fp32 scale is inf, nan or huge
        }
        return;
    }
    const int64_t n = ggml_nelements(t);
    std::normal_distribution<float> dist(0.0f, 1.0f/std::sqrt((float) t->ne[0]));
    std::vector<float> data(n);
    for (float & v : data) {
        v = dist(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(t->data, data.data(), n*sizeof(float));
        return;
    }
    const std::vector<float> imatrix(t->ne[0], 1.0f);
    ggml_quantize_chunk(t->type, data.data(), t->data, 0, n/t->ne[0], t->ne[0], imatrix.data());
}

// results of all outs, computed in one graph
static std::vector<std::vector<float>> compute(ggml_context * ctx, const std::vector<ggml_tensor *> & outs, int n_threads) {
    static std::map<int, ggml_threadpool *> pools; // kept, so that their partial sums are reused
    if (pools.find(n_threads) == pools.end()) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
        pools[n_threads] = ggml_threadpool_new(&tpp);
    }

    static std::vector<uint8_t> work;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    for (ggml_tensor * out : outs) {
        ggml_build_forward_expand(gf, out);
    }
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, pools[n_threads]);
    if (work.size() < plan.work_size) {
        work.resize(plan.work_size);
    }
    plan.work_data = work.data();

    // a row that is never written cannot pass on the values of an earlier run
    for (ggml_tensor * out : outs) {
        std::fill((float *) out->data, (float *) out->data + ggml_nelements(out), NAN);
    }
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
        printf("graph compute failed\n");
        exit(1);
    }
    std::vector<std::vector<float>> res;
    for (ggml_tensor * out : outs) {
        res.emplace_back((float *) out->data, (float *) out->data + ggml_nelements(out));
    }
    return res;
}

static std::vector<float> compute(ggml_context * ctx, ggml_tensor * out, int n_threads) {
    return compute(ctx, std::vector<ggml_tensor *>{ out }, n_threads)[0];
}

static float max_abs_err(const std::vector<float> & a, const std::vector<float> & b) {
    float res = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        res = std::max(res, std::fabs(a[i] - b[i]));
    }
    return res;
}

//
// parity
//

struct test_op {
    std::string name;
    ggml_tensor * weight;
    ggml_tensor * out;
};

static std::vector<test_op> make_ops(ggml_context * ctx, ggml_backend_t backend, ggml_type type, int64_t n_embd, int64_t n_rows) {
    std::vector<test_op> ops;
    auto add = [&](const std::string & name, ggml_tensor * weight, ggml_tensor * out) {
        if (ggml_backend_supports_op(backend, out)) {
            ops.push_back({ name, weight, out });
        }
    };

    ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type, n_embd, n_rows);
    fill_weight(w2);
    for (int n : { 1, 7, 9 }) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n);
        fill_f32(x);
        add("mul_mat n=" + std::to_string(n), w2, ggml_mul_mat(ctx, w2, x));
    }
    {
        // gaps between the rows of src1
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd + 32, 3);
        fill_f32(x);
        add("mul_mat strided", w2, ggml_mul_mat(ctx, w2, ggml_view_2d(ctx, x, n_embd, 3, x->nb[1], 0)));
    }
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, type, n_embd, 5);
        fill_weight(x);
        add("mul_mat same type", w2, ggml_mul_mat(ctx, w2, x));
    }
    {
        // src0 is broadcast over dims 2 and 3 of src1
        ggml_tensor * w = ggml_new_tensor_3d(ctx, type, n_embd, n_rows, 2);
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, 3, 4, 2);
        fill_weight(w);
        fill_f32(x);
        add("mul_mat broadcast", w, ggml_mul_mat(ctx, w, x));
    }

    const int n_expert = 8;
    const int n_used   = 2;
    ggml_tensor * experts = ggml_new_tensor_3d(ctx, type, n_embd, n_rows, n_expert);
    fill_weight(experts);
    for (int n_tokens : { 1, 5, 40 }) {
        for (int n_x : { 1, n_used }) { // one activation per token (gate, up) or one per routed expert (down)
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_x, n_tokens);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
            fill_f32(x);
            for (int t = 0; t < n_tokens; ++t) {
                const int first = (int) (rng() % n_expert);
                ((int32_t *) ids->data)[t*n_used + 0] = first;
                ((int32_t *) ids->data)[t*n_used + 1] = (first + 1 + (int) (rng() % (n_expert - 1))) % n_expert;
            }
            add("mul_mat_id tokens=" + std::to_string(n_tokens) + (n_x == 1 ? " shared" : ""), experts, ggml_mul_mat_id(ctx, experts, x, ids));
        }
    }
    return ops;
}

struct type_result {
    int   n_row   = 0;
    int   n_col   = 0;
    float err_row = 0.0f;
    float err_col = 0.0f;
};

static type_result test_parity_type(ggml_backend_t backend, ggml_type type, bool full) {
    type_result res;

    const std::vector<int> n_threads = full ? std::vector<int>{ 1, 2, 3, 8 } : std::vector<int>{ 1, 3, 5 };
    std::vector<int64_t> all_embd = full ? std::vector<int64_t>{ 256, 384, 512, 768 } : std::vector<int64_t>{ 512, 768 };
    if (ggml_blck_size(type) > 512) {
        all_embd = { ggml_blck_size(type) };
    }
    for (int64_t n_embd : all_embd) {
        if (n_embd % ggml_blck_size(type) != 0) {
            continue;
        }
        for (int64_t n_rows : { 17, 65, 131, 48, 80 }) {
            const bool slabs = ggml_ai4_rate(type) != 0 || ggml_get_type_traits_cpu(type)->vec_dot == nullptr; // whole 16-row slabs only
            if (slabs ? n_rows % 16 != 0 : n_rows == 80 || (!full && n_rows == 65)) {
                continue;
            }
            ggml_context_ptr ctx = make_ctx((size_t) 64 << 20);
            const std::vector<test_op> ops = make_ops(ctx.get(), backend, type, n_embd, n_rows);

            std::vector<ggml_tensor *> outs;
            for (const test_op & op : ops) {
                CHECK(ggml_numa_tp_lookup(op.weight) == nullptr, "%s", op.name.c_str());
                outs.push_back(op.out);
            }
            std::map<int, std::vector<std::vector<float>>> ref;
            for (int nt : n_threads) {
                ref[nt] = compute(ctx.get(), outs, nt);
            }

            std::map<ggml_tensor *, std::vector<uint8_t>> weights;
            for (const test_op & op : ops) {
                const uint8_t * data = (const uint8_t *) op.weight->data;
                weights[op.weight].assign(data, data + ggml_nbytes(op.weight));
            }

            for (uint32_t n_nodes : { 2, 4 }) {
                ggml_numa_tp_test_init(n_nodes);
                for (ggml_numa_tp_split_dim want : { GGML_NUMA_TP_SPLIT_ROW, GGML_NUMA_TP_SPLIT_COL }) {
                    // ops that share a weight share its shards
                    bool col = false;
                    for (const test_op & op : ops) {
                        const ggml_numa_tp_tensor_meta * meta = ggml_numa_tp_register(op.weight, want, false);
                        CHECK(meta != nullptr, "%s %s %dx%d", ggml_type_name(type), op.name.c_str(), (int) n_embd, (int) n_rows);
                        col = meta && meta->split == GGML_NUMA_TP_SPLIT_COL;
                    }
                    // the results must come from the shards alone
                    for (const auto & it : weights) {
                        memset(it.first->data, 0, it.second.size());
                    }
                    if (col || want == GGML_NUMA_TP_SPLIT_ROW) { // the row fallback of a column split was just tested
                        for (int nt : n_threads) {
                            const std::vector<std::vector<float>> out = compute(ctx.get(), outs, nt);
                            for (size_t i = 0; i < ops.size(); ++i) {
                                const std::vector<float> & r = ref[nt][i];
                                const float err = max_abs_err(r, out[i]);
                                const bool  ok  = col ? err < 1e-4f : memcmp(r.data(), out[i].data(), r.size()*sizeof(float)) == 0 && err == 0.0f;
                                CHECK(ok, "%s %s %dx%d nodes=%u threads=%d split=%s err=%g", ggml_type_name(type), ops[i].name.c_str(),
                                        (int) n_embd, (int) n_rows, n_nodes, nt, split_name(want), err);
                                (col ? res.err_col : res.err_row) = std::max(col ? res.err_col : res.err_row, err);
                                (col ? res.n_col : res.n_row)++;
                            }
                        }
                    }
                    for (const test_op & op : ops) {
                        ggml_numa_tp_unregister(op.weight->data);
                    }
                    for (const auto & it : weights) {
                        memcpy(it.first->data, it.second.data(), it.second.size());
                    }
                }
                CHECK(!ggml_numa_tp_active(), "%s", ggml_type_name(type));
            }
        }
    }
    return res;
}

static void test_parity(const char * filter) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());

    // every requested type has to run, the other ones run when the CPU backend can compute them
    struct type_info {
        ggml_type type;
        bool full;
        bool col;
    };
    const std::vector<type_info> types = {
        { GGML_TYPE_F32,          true,  true  }, { GGML_TYPE_F16,         true,  true  }, { GGML_TYPE_BF16,         true,  true  },
        { GGML_TYPE_Q8_0,         true,  true  }, { GGML_TYPE_Q4_K,        true,  true  }, { GGML_TYPE_Q5_K,         true,  true  },
        { GGML_TYPE_Q6_K,         true,  true  }, { GGML_TYPE_IQ4_XS,      true,  true  }, { GGML_TYPE_MXFP4,        true,  true  },
        { GGML_TYPE_NVFP4,        false, true  }, { GGML_TYPE_Q4_0,        false, true  }, { GGML_TYPE_Q4_1,         false, true  },
        { GGML_TYPE_Q5_0,         false, true  }, { GGML_TYPE_Q5_1,        false, true  }, { GGML_TYPE_Q2_K,         false, true  },
        { GGML_TYPE_Q3_K,         false, true  }, { GGML_TYPE_IQ4_NL,      false, true  }, { GGML_TYPE_IQ3_S,        false, true  },
        { GGML_TYPE_IQ3_XXS,      false, true  }, { GGML_TYPE_IQ2_S,       false, true  }, { GGML_TYPE_TQ1_0,        false, false },
        { GGML_TYPE_TQ2_0,        false, false }, { GGML_TYPE_TQ3_1S,      false, false }, { GGML_TYPE_TQ4_1S,       false, false },
        { GGML_TYPE_IQ1_S,        false, true  }, { GGML_TYPE_IQ1_M,       false, true  }, { GGML_TYPE_IQ2_XXS,      false, true  },
        { GGML_TYPE_IQ2_XS,       false, true  }, { GGML_TYPE_Q8_CR,       false, false }, { GGML_TYPE_Q5_CR,        false, false },
        { GGML_TYPE_Q6_CR,        false, false }, { GGML_TYPE_PQ2_0,       false, false }, { GGML_TYPE_PTQ1_0,       false, false },
        { GGML_TYPE_F8_E4M3,      false, false },
        { GGML_TYPE_Q1_0,         false, false }, { GGML_TYPE_Q2_0,        false, false },
        { GGML_TYPE_AI8H,         false, false }, { GGML_TYPE_S4G64,       false, false }, { GGML_TYPE_AI65NL,       false, false },
        { GGML_TYPE_AIF25_V3,     false, false }, { GGML_TYPE_AIF25_V3_128, false, false },
        { GGML_TYPE_AIF35_V3,     false, false }, { GGML_TYPE_AIF35_V3_128, false, false },
        { GGML_TYPE_AIT2_U,       false, false }, { GGML_TYPE_AIT3_U,      false, false }, { GGML_TYPE_AIT4_U,       false, false },
        { GGML_TYPE_AIT5_U,       false, false }, { GGML_TYPE_AIT2P_U,     false, false }, { GGML_TYPE_AIT2_U2,      false, false },
        { GGML_TYPE_AIT3_U2,      false, false }, { GGML_TYPE_AIT4_U2,     false, false }, { GGML_TYPE_AIT4_U2_512,  false, false },
        { GGML_TYPE_AIT5V_U2_512, false, false }, { GGML_TYPE_AIT4V_U2_512, false, false }, { GGML_TYPE_AIT2V,       false, false },
        { GGML_TYPE_AIT25V2,      false, false }, { GGML_TYPE_AIT3V2,      false, false }, { GGML_TYPE_AIT35V2,      false, false },
        { GGML_TYPE_AIT1V_T2B,    false, false }, { GGML_TYPE_AIT175V,     false, false }, { GGML_TYPE_AIT25V,       false, false },
        { GGML_TYPE_AIT3V,        false, false }, { GGML_TYPE_AIT35V,      false, false },
        { GGML_TYPE_AIT2_U2_512,  false, false }, { GGML_TYPE_AIT3_U2_512, false, false },
    };
    int n_types = 0;
    for (const type_info & info : types) {
        if (filter && strcmp(filter, ggml_type_name(info.type)) != 0) {
            continue;
        }
        n_types++;
        const type_result res = test_parity_type(backend.get(), info.type, info.full);
        printf("%-14s row: %5d runs, max_abs_err=%g   col: %5d runs, max_abs_err=%g\n",
                ggml_type_name(info.type), res.n_row, res.err_row, res.n_col, res.err_col);
        CHECK(res.n_row > 0, "%s: no row split ran", ggml_type_name(info.type));
        CHECK((res.n_col > 0) == info.col, "%s: %d column splits ran", ggml_type_name(info.type), res.n_col);
    }
    CHECK(n_types > 0, "unknown type %s", filter ? filter : "");
}

//
// work split
//

static void test_work_split() {
    for (int n_nodes = 1; n_nodes <= GGML_NUMA_MAX_NODES; ++n_nodes) {
        for (int nth = 1; nth <= 19; ++nth) {
            for (int s = 0; s < n_nodes; ++s) {
                int n_slots = 0;
                for (int ith = 0; ith < nth; ++ith) {
                    int idx;
                    int cnt;
                    if (ggml_numa_tp_thread_slot(n_nodes, s, ith, nth, &idx, &cnt)) {
                        CHECK(idx == n_slots, "nodes=%d threads=%d node=%d", n_nodes, nth, s);
                        CHECK(nth < n_nodes || (int) ggml_numa_tp_thread_node(n_nodes, ith, nth) == s, "nodes=%d threads=%d ith=%d", n_nodes, nth, ith);
                        CHECK(cnt == (nth < n_nodes ? 1 : nth/n_nodes + (s < nth % n_nodes)), "nodes=%d threads=%d node=%d", n_nodes, nth, s);
                        n_slots++;
                    }
                }
                CHECK(n_slots > 0, "nodes=%d threads=%d: nobody computes node %d", n_nodes, nth, s);
            }
        }
    }
    for (int64_t n : { 1, 17, 65, 131, 1024 }) {
        for (int cnt : { 1, 2, 3, 8 }) {
            const int64_t unit = ggml_numa_tp_row_unit(n, cnt, 1);
            int64_t next = 0;
            for (int i = 0; i < cnt; ++i) {
                int64_t begin;
                int64_t end;
                ggml_numa_tp_range(n, unit, i, cnt, &begin, &end);
                CHECK(begin == next && end >= begin, "n=%d cnt=%d part=%d", (int) n, cnt, i);
                next = end;
            }
            CHECK(next == n, "n=%d cnt=%d", (int) n, cnt);
        }
    }
}

//
// fallbacks and eligibility
//

static void test_fallback() {
    ggml_context_ptr ctx = make_ctx((size_t) 16 << 20);
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 512, 131);
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 512, 7);
    ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
    fill_weight(w);
    fill_f32(x);
    const std::vector<float> ref = compute(ctx.get(), y, 3);

    ggml_numa_tp_test_init(1);
    CHECK(!ggml_numa_tp_enabled(), "one node");
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) == nullptr, "one node");
    CHECK(max_abs_err(ref, compute(ctx.get(), y, 3)) == 0.0f, "one node");

    set_env("GGML_NUMA_TP", "0");
    ggml_numa_tp_test_init(4);
    CHECK(!ggml_numa_tp_enabled() && !ggml_is_numa(), "GGML_NUMA_TP=0");
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) == nullptr, "GGML_NUMA_TP=0");
    CHECK(max_abs_err(ref, compute(ctx.get(), y, 3)) == 0.0f, "GGML_NUMA_TP=0");
    set_env("GGML_NUMA_TP", nullptr);

    set_env("GGML_NUMA_TP_TEST_NODES", "3");
    ggml_numa_tp_test_init(0);
    CHECK(ggml_numa_tp_n_nodes() == 3, "GGML_NUMA_TP_TEST_NODES=3 gives %u", ggml_numa_tp_n_nodes());
    set_env("GGML_NUMA_TP_TEST_NODES", "1000");
    ggml_numa_tp_test_init(0);
    CHECK(ggml_numa_tp_n_nodes() == GGML_NUMA_MAX_NODES, "GGML_NUMA_TP_TEST_NODES=1000 gives %u", ggml_numa_tp_n_nodes());
    set_env("GGML_NUMA_TP_TEST_NODES", nullptr);

    // another tensor at the address of a registered one is not served from its shards
    ggml_numa_tp_test_init(2);
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) != nullptr, "register");
    ggml_tensor * part = ggml_view_2d(ctx.get(), w, 512, 64, w->nb[1], 0);
    CHECK(ggml_numa_tp_lookup(w) != nullptr, "registered tensor");
    CHECK(ggml_numa_tp_lookup(part) == nullptr, "view with other dims");
    CHECK(ggml_numa_tp_register(part, GGML_NUMA_TP_SPLIT_ROW, false) == nullptr, "other tensor at the same address");
    const std::vector<float> out = compute(ctx.get(), ggml_mul_mat(ctx.get(), part, x), 3);
    float err = 0.0f;
    for (int64_t i1 = 0; i1 < 7; ++i1) {
        for (int64_t i0 = 0; i0 < 64; ++i0) {
            err = std::max(err, std::fabs(out[i1*64 + i0] - ref[i1*131 + i0]));
        }
    }
    CHECK(err < 1e-5f, "view with other dims: err=%g", err);
    ggml_numa_tp_unregister(w->data);

    // fewer blocks than nodes
    ggml_numa_tp_test_init(4);
    ggml_tensor * narrow = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, 512, 64);
    fill_weight(narrow);
    const ggml_numa_tp_tensor_meta * meta = ggml_numa_tp_register(narrow, GGML_NUMA_TP_SPLIT_COL, false);
    CHECK(meta && meta->split == GGML_NUMA_TP_SPLIT_ROW, "2 blocks on 4 nodes");
    ggml_numa_tp_unregister(narrow->data);
}

static void test_eligible() {
    ggml_numa_tp_test_init(2);

    ggml_context_ptr ctx(ggml_init({ (size_t) 1 << 20, nullptr, true }));
    struct expect {
        const char * name;
        int64_t ne0;
        int64_t ne1;
        int64_t ne2;
        bool eligible;
        ggml_numa_tp_split_dim split;
        ggml_tensor * tensor;
    };
    std::vector<expect> cases = {
        { "blk.0.ffn_gate_exps.weight",     512,  256, 16, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.0.ffn_up_exps.weight",       512,  256, 16, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.0.ffn_gate_up_exps.weight",  512,  256, 16, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.0.ffn_down_exps.weight",     512,  256, 16, true,  GGML_NUMA_TP_SPLIT_COL, nullptr },
        { "blk.11.ffn_gate.weight",         1024, 2048, 1, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.11.ffn_down.weight",         1024, 2048, 1, true,  GGML_NUMA_TP_SPLIT_COL, nullptr },
        { "blk.11.attn_q.weight",           1024, 2048, 1, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.11.attn_qkv.weight",         1024, 2048, 1, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.11.attn_output.weight",      1024, 2048, 1, true,  GGML_NUMA_TP_SPLIT_COL, nullptr },
        { "output.weight",                  1024, 2048, 1, true,  GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "token_embd.weight",              1024, 2048, 1, false, GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.11.attn_output_norm.weight", 1024, 2048, 1, false, GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.11.ffn_gate_inp.weight",     512,  64,   1, false, GGML_NUMA_TP_SPLIT_ROW, nullptr }, // too small
        { "blk.11.ffn_up.bias",             1024, 2048, 1, false, GGML_NUMA_TP_SPLIT_ROW, nullptr },
        { "blk.11.ffn_scalar.weight",       1 << 21, 1, 1, false, GGML_NUMA_TP_SPLIT_ROW, nullptr }, // 1D
    };
    for (expect & c : cases) {
        c.tensor = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, c.ne0, c.ne1, c.ne2);
        ggml_set_name(c.tensor, c.name);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    ggml_numa_tp_split_dim split;
    CHECK(!ggml_numa_tp_eligible(cases[0].tensor, &split), "not a weight buffer");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (const expect & c : cases) {
        split = GGML_NUMA_TP_SPLIT_ROW;
        const bool eligible = ggml_numa_tp_eligible(c.tensor, &split);
        CHECK(eligible == c.eligible, "%s", c.name);
        CHECK(!eligible || split == c.split, "%s: %s", c.name, split_name(split));
    }

    // 3 blocks of 256 columns: balanced over 3 nodes, not over 2
    ggml_context_ptr ctx_blocks(ggml_init({ (size_t) 1 << 20, nullptr, true }));
    ggml_tensor * uneven = ggml_new_tensor_3d(ctx_blocks.get(), GGML_TYPE_Q4_K, 768, 256, 16);
    ggml_set_name(uneven, "blk.0.ffn_down_exps.weight");
    ggml_backend_buffer_ptr buffer_blocks(ggml_backend_alloc_ctx_tensors_from_buft(ctx_blocks.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_set_usage(buffer_blocks.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    CHECK(ggml_numa_tp_eligible(uneven, &split) && split == GGML_NUMA_TP_SPLIT_ROW, "3 blocks on 2 nodes");
    ggml_numa_tp_test_init(3);
    CHECK(ggml_numa_tp_eligible(uneven, &split) && split == GGML_NUMA_TP_SPLIT_COL, "3 blocks on 3 nodes");
    ggml_numa_tp_test_init(2);

    cases[0].tensor->extra = &split;
    CHECK(!ggml_numa_tp_eligible(cases[0].tensor, &split), "tensor of an extra buffer type");
    cases[0].tensor->extra = nullptr;

    set_env("GGML_NUMA_TP_MIN_BYTES", "4096");
    CHECK(ggml_numa_tp_eligible(cases[12].tensor, &split), "GGML_NUMA_TP_MIN_BYTES");
    set_env("GGML_NUMA_TP_MIN_BYTES", nullptr);

    ggml_numa_tp_test_init(1);
    CHECK(!ggml_numa_tp_eligible(cases[0].tensor, &split), "one node");
}

//
// placement
//

#if defined(__linux__)
// policy of the mapping that holds ptr, empty when unknown
static std::string numa_maps_policy(const void * ptr) {
    FILE * f = fopen("/proc/self/numa_maps", "r");
    if (f == nullptr) {
        return "";
    }
    std::string res;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long addr;
        char policy[256];
        if (sscanf(line, "%llx %255s", &addr, policy) == 2 && addr <= (unsigned long long) (uintptr_t) ptr) {
            res = policy;
        }
    }
    fclose(f);
    return res;
}
#endif

static void test_placement() {
    ggml_numa_tp_test_init(2);
    ggml_context_ptr ctx = make_ctx((size_t) 16 << 20);
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1024, 2048);
    fill_f32(w);
    for (ggml_numa_tp_split_dim split : { GGML_NUMA_TP_SPLIT_ROW, GGML_NUMA_TP_SPLIT_COL }) {
        const ggml_numa_tp_tensor_meta * meta = ggml_numa_tp_register(w, split, false);
        CHECK(meta != nullptr, "%s", split_name(split));
        if (meta == nullptr) {
            continue;
        }
        size_t size    = 0;
        int    n_pages = 0;
        int    n_known = 0;
        for (uint32_t s = 0; s < meta->n_nodes; ++s) {
            const ggml_numa_tp_shard & shard = meta->shards[s];
            size += shard.size;
            for (size_t off = 0; off < shard.size; off += 4096) {
                const int node = ggml_numa_tp_page_node((const char *) shard.data + off);
                n_pages++;
                if (node >= 0 && shard.bound) {
                    n_known++;
                    CHECK(node == shard.phys_node, "node %u: page on %d instead of %d", s, node, shard.phys_node);
                }
            }
#if defined(__linux__)
            const std::string policy = numa_maps_policy(shard.data);
            if (shard.bound && !policy.empty()) {
                const std::string want = "bind:" + std::to_string(shard.phys_node);
                CHECK(policy == want, "node %u: policy %s instead of %s", s, policy.c_str(), want.c_str());
            }
            printf("placement      %s shard %u: physical node %d, bound=%d, policy=%s\n",
                    split_name(split), s, shard.phys_node, shard.bound, policy.empty() ? "unknown" : policy.c_str());
#endif
        }
        CHECK(size == ggml_nbytes(w), "%s: the shards hold %zu of %zu bytes", split_name(split), size, ggml_nbytes(w));
        printf("placement      %s: %d of %d pages verified on their node, mbind=%s\n", split_name(split), n_known, n_pages, ggml_numa_tp_mbind_mode());
        ggml_numa_tp_unregister(w->data);
    }
}

//
// lifecycle
//

#if defined(__linux__)
static size_t resident_bytes() {
    unsigned long long pages = 0;
    if (FILE * f = fopen("/proc/self/statm", "r")) {
        if (fscanf(f, "%*u %llu", &pages) != 1) {
            pages = 0;
        }
        fclose(f);
    }
    return (size_t) pages*(size_t) sysconf(_SC_PAGESIZE);
}
#endif

static void test_lifecycle() {
    ggml_numa_tp_test_init(2);

    // new weights at the addresses of freed ones
#if defined(__linux__)
    size_t resident = 0;
#endif
    for (int i = 0; i < 200; ++i) {
        ggml_context_ptr ctx = make_ctx((size_t) 4 << 20);
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 512, 257 + i % 3);
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 512, 2);
        ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
        fill_f32(w);
        fill_f32(x);
        CHECK(ggml_numa_tp_lookup(w) == nullptr, "stale shards in cycle %d", i);
        const std::vector<float> ref = compute(ctx.get(), y, 3);
        const ggml_numa_tp_split_dim split = i % 2 ? GGML_NUMA_TP_SPLIT_COL : GGML_NUMA_TP_SPLIT_ROW;
        CHECK(ggml_numa_tp_register(w, split, false) != nullptr, "cycle %d", i);
        const float err = max_abs_err(ref, compute(ctx.get(), y, 3));
        CHECK(err <= (split == GGML_NUMA_TP_SPLIT_ROW ? 0.0f : 1e-4f), "cycle %d: err=%g", i, err);
        ggml_numa_tp_unregister(w->data);
#if defined(__linux__)
        if (i == 20) {
            resident = resident_bytes();
        }
#endif
    }
    CHECK(!ggml_numa_tp_active(), "shards left");
#if defined(__linux__)
    // each cycle has 0.5 MiB of shards
    const size_t resident_end = resident_bytes();
    CHECK(resident_end < resident + ((size_t) 32 << 20), "%zu MiB resident after 20 cycles, %zu MiB after 200", resident >> 20, resident_end >> 20);
#endif

    // references
    ggml_context_ptr ctx = make_ctx((size_t) 32 << 20);
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 64);
    fill_f32(w);
    const ggml_numa_tp_tensor_meta * meta = ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false);
    CHECK(meta && ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) == meta, "second reference");
    ggml_numa_tp_unregister(w->data);
    CHECK(ggml_numa_tp_lookup(w) == meta, "one reference left");
    ggml_numa_tp_unregister(w->data);
    CHECK(ggml_numa_tp_lookup(w) == nullptr, "no reference left");
    ggml_numa_tp_unregister(w->data); // unknown pointers are ignored

    // two models share a tensor and one of them starts to change it
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 3);
    ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
    fill_f32(x);
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) != nullptr, "first holder");
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) != nullptr, "second holder");
    const std::vector<float> before = compute(ctx.get(), y, 3);
    ggml_numa_tp_invalidate(w->data);
    ggml_numa_tp_invalidate(w->data);
    CHECK(ggml_numa_tp_lookup(w) == nullptr && !ggml_numa_tp_active(), "invalidated with two holders");
    for (int64_t i = 0; i < ggml_nelements(w); ++i) {
        ((float *) w->data)[i] *= 2.0f;
    }
    const std::vector<float> after = compute(ctx.get(), y, 3);
    float err_after = 0.0f;
    for (size_t i = 0; i < before.size(); ++i) {
        err_after = std::max(err_after, std::fabs(after[i] - 2.0f*before[i]));
    }
    CHECK(err_after < 1e-4f, "stale shards after the weights changed: err=%g", err_after);
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) == nullptr, "registered again with two holders left");
    ggml_numa_tp_unregister(w->data);
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) == nullptr, "registered again with one holder left");
    ggml_numa_tp_unregister(w->data);
    CHECK(ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false) != nullptr, "all holders are gone");
    CHECK(max_abs_err(after, compute(ctx.get(), y, 3)) == 0.0f, "shards of the changed weights");
    ggml_numa_tp_unregister(w->data);
    ggml_numa_tp_invalidate(w->data); // unknown pointers are ignored
    CHECK(!ggml_numa_tp_active(), "shards left");

    // lookups of a registered tensor while other threads register and unregister theirs
    std::vector<ggml_tensor *> tensors;
    for (int i = 0; i < 4*16; ++i) {
        tensors.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 64));
        fill_f32(tensors.back());
    }
    meta = ggml_numa_tp_register(w, GGML_NUMA_TP_SPLIT_ROW, false);
    std::atomic<int> n_bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 20; ++iter) {
                for (int i = t*16; i < (t + 1)*16; ++i) {
                    n_bad += ggml_numa_tp_register(tensors[i], GGML_NUMA_TP_SPLIT_COL, false) == nullptr;
                    n_bad += ggml_numa_tp_lookup(w) != meta;
                }
                for (int i = t*16; i < (t + 1)*16; ++i) {
                    n_bad += ggml_numa_tp_lookup(tensors[i]) == nullptr;
                    ggml_numa_tp_unregister(tensors[i]->data);
                    n_bad += ggml_numa_tp_lookup(tensors[i]) != nullptr;
                }
            }
        });
    }
    for (std::thread & t : threads) {
        t.join();
    }
    CHECK(n_bad == 0, "%d wrong lookups", n_bad.load());
    ggml_numa_tp_unregister(w->data);
    CHECK(!ggml_numa_tp_active(), "shards left");
}

//
// CPU pinning
//

#if defined(__gnu_linux__)
static void test_cpu_mask_warning() {
    static int n_warnings;
    n_warnings = 0;

    ggml_log_callback log_callback;
    void * log_user_data;
    ggml_log_get(&log_callback, &log_user_data);
    ggml_log_set([](ggml_log_level level, const char * text, void *) {
        n_warnings += level == GGML_LOG_LEVEL_WARN && strstr(text, "--numa tp pins every thread") != nullptr;
    }, nullptr);

    auto new_pool = [](bool mask) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(2);
        tpp.cpumask[0] = mask;
        ggml_threadpool_free(ggml_threadpool_new(&tpp));
    };
    ggml_numa_tp_test_init(1);
    new_pool(true);
    const int n_one_node = n_warnings;
    ggml_numa_tp_test_init(2);
    new_pool(false);
    const int n_no_mask = n_warnings;
    new_pool(true);
    new_pool(true);
    const int n_mask = n_warnings;

    ggml_log_set(log_callback, log_user_data);
    CHECK(n_one_node == 0, "%d warnings on one node", n_one_node);
    CHECK(n_no_mask == 0, "%d warnings without a CPU mask", n_no_mask);
    CHECK(n_mask == 1, "%d warnings for two threadpools with a CPU mask", n_mask);
}
#endif

//
// benchmark
//

static int bench(size_t mib, int n_threads, uint32_t n_nodes) {
    ggml_numa_tp_test_init(n_nodes);
    printf("%zu MiB, %d threads, %u %s nodes\n", mib, n_threads, ggml_numa_tp_n_nodes(), n_nodes > 0 ? "simulated" : "real");
    if (!ggml_numa_tp_enabled()) {
        printf("nothing to compare on one node\n");
        return 0;
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        const int64_t n_embd = 4096;
        const int64_t n_rows = (int64_t) ((mib << 20)/ggml_row_size(type, n_embd))/16*16;
        ggml_context_ptr ctx = make_ctx((mib << 20) + ((size_t) 64 << 20));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), type, n_embd, n_rows);
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, 1);
        ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
        fill_f32(x);
        // one encoded block of rows, repeated: only the memory traffic matters
        {
            ggml_context_ptr tmp = make_ctx((size_t) 4 << 20);
            ggml_tensor * rows = ggml_new_tensor_2d(tmp.get(), type, n_embd, 16);
            fill_weight(rows);
            for (int64_t r = 0; r < n_rows; r += 16) {
                memcpy((char *) w->data + r*w->nb[1], rows->data, ggml_nbytes(rows));
            }
        }
        auto run = [&](const char * name) {
            compute(ctx.get(), y, n_threads);
            std::vector<double> times;
            for (int i = 0; i < 9; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                compute(ctx.get(), y, n_threads);
                times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(times.begin(), times.end());
            printf("%-6s %-10s median %8.3f ms  %7.2f GiB/s\n", ggml_type_name(type), name, times[4]*1e3, ggml_nbytes(w)/times[4]/(1 << 30));
        };
        run("unsharded");
        for (ggml_numa_tp_split_dim split : { GGML_NUMA_TP_SPLIT_ROW, GGML_NUMA_TP_SPLIT_COL }) {
            if (ggml_numa_tp_register(w, split, false) == nullptr) {
                printf("%-6s %-10s not enough memory\n", ggml_type_name(type), split_name(split));
                continue;
            }
            run(split_name(split));
            ggml_numa_tp_unregister(w->data);
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    set_env("GGML_NUMA_TP", nullptr);
    set_env("GGML_NUMA_TP_TEST_NODES", nullptr);
    set_env("GGML_NUMA_TP_MIN_BYTES", nullptr);
    ggml_cpu_init();

    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        const size_t mib       = argc > 2 ? (size_t) atoi(argv[2]) : 512;
        const int    n_threads = argc > 3 ? atoi(argv[3]) : 8;
        const int    n_nodes   = argc > 4 ? atoi(argv[4]) : 2;
        return bench(mib, n_threads, (uint32_t) n_nodes);
    }

    ggml_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    const char * filter = argc > 1 ? argv[1] : nullptr;
    if (filter == nullptr) {
        test_work_split();
        test_fallback();
        test_eligible();
        test_placement();
        test_lifecycle();
#if defined(__gnu_linux__)
        test_cpu_mask_warning();
#endif
    }
    test_parity(filter);

    printf("%d checks, %d failed\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
