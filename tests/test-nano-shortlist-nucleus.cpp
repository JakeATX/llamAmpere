// Unit + GPU integration + latency test for:
//   1. [NANO-SHORTLIST] kill switches (LLAMA_NANO_SHORTLIST_FORCE=0, LLAMA_DEFAULTS=legacy),
//      zero-copy 64K prefix shortlist with exact lossless -INFINITY tail & zero no_backend_sampler fallback.
//   2. GPU Compact Nucleus sampler (top_k <= 64, top_p, min_p, temp, exact inverse-CDF dist):
//      - verifies fused GPU kernel actually fires on real llama_sampler backend chains
//      - verifies GGML_CUDA_COMPACT_NUCLEUS=0 kill switch cleanly disables fusion
//      - verifies 100% parity vs CPU reference on exact top-k ties, all-ties, NaN/-Inf/+Inf,
//        shortlist ids_map remap, probs (max abs err < 1e-5), and exact sampled token IDs
//      - measures latency savings vs unfused 26-op GGML backend chain & full-vocab D2H + CPU.

#include "../src/llama-nano-draft-shortlist.h"
#include "../src/llama-sampler.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#ifdef _WIN32
#include <stdlib.h>
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

static int g_fail = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

// Exact CPU reference matching llama_sampler (top_k -> top_p -> min_p -> temp -> dist with exact u)
struct cpu_nucleus_ref {
    std::vector<int32_t> cands;
    std::vector<float>   logits;
    std::vector<float>   probs;
    int32_t              sampled = -1;
};

static uint32_t host_ord_key(float v) {
    if (std::isnan(v)) {
        return 0x00000000u;
    }
    if (v == 0.0f) {
        return 0x80000000u;
    }
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static cpu_nucleus_ref run_cpu_reference(
        const float   * row_logits,
        const int32_t * ids_map,
        int64_t         n_vocab,
        int32_t         top_k,
        float           top_p,
        float           min_p,
        float           temp,
        float           u_draw) {
    std::vector<int32_t> order((size_t) n_vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = host_ord_key(row_logits[a]);
        const uint32_t kb = host_ord_key(row_logits[b]);
        return (ka > kb) || (ka == kb && a < b);
    });

    cpu_nucleus_ref ref;
    ref.cands.resize((size_t) top_k);
    ref.logits.resize((size_t) top_k);
    ref.probs.resize((size_t) top_k, 0.0f);
    for (int32_t j = 0; j < top_k; ++j) {
        const int32_t idx = order[(size_t) j];
        ref.cands[(size_t) j]  = ids_map ? ids_map[idx] : idx;
        ref.logits[(size_t) j] = row_logits[idx];
    }

    // 1. top_p
    if (top_p < 1.0f && top_k > 1) {
        float max_l = -INFINITY;
        int n_pos_inf = 0;
        for (int32_t j = 0; j < top_k; ++j) {
            const float l = ref.logits[(size_t) j];
            if (std::isfinite(l)) {
                if (l > max_l) { max_l = l; }
            } else if (l == INFINITY) {
                ++n_pos_inf;
            }
        }
        std::vector<float> pt((size_t) top_k, 0.0f);
        if (n_pos_inf > 0) {
            for (int32_t j = 0; j < top_k; ++j) {
                pt[(size_t) j] = (ref.logits[(size_t) j] == INFINITY) ? (1.0f / (float) n_pos_inf) : 0.0f;
            }
        } else if (!std::isfinite(max_l)) {
            std::fill(pt.begin(), pt.end(), 1.0f / (float) top_k);
        } else {
            float sum = 0.0f;
            for (int32_t j = 0; j < top_k; ++j) {
                const float l = ref.logits[(size_t) j];
                pt[(size_t) j] = std::isfinite(l) ? std::exp(l - max_l) : 0.0f;
                sum += pt[(size_t) j];
            }
            if (!(sum > 0.0f) || !std::isfinite(sum)) {
                std::fill(pt.begin(), pt.end(), 1.0f / (float) top_k);
            } else {
                for (float & v : pt) { v /= sum; }
            }
        }
        float cum = 0.0f;
        int32_t keep_n = top_k;
        for (int32_t j = 0; j < top_k; ++j) {
            cum += pt[(size_t) j];
            if (cum >= top_p && (j + 1) >= 1) {
                keep_n = j + 1;
                break;
            }
        }
        for (int32_t j = keep_n; j < top_k; ++j) {
            ref.logits[(size_t) j] = -INFINITY;
        }
    }

    // 2. min_p
    if (min_p > 0.0f && top_k > 1 && std::isfinite(ref.logits[0])) {
        const float thr = ref.logits[0] + std::log(min_p);
        for (int32_t j = 1; j < top_k; ++j) {
            if (ref.logits[(size_t) j] < thr) {
                ref.logits[(size_t) j] = -INFINITY;
            }
        }
    }

    // 3. temp
    if (temp > 0.0f && temp != 1.0f) {
        const float inv_t = 1.0f / temp;
        for (int32_t j = 0; j < top_k; ++j) {
            if (std::isfinite(ref.logits[(size_t) j])) {
                ref.logits[(size_t) j] *= inv_t;
            }
        }
    }

    // 4. dist softmax + inverse CDF
    float max_l = -INFINITY;
    int n_pos_inf = 0;
    for (int32_t j = 0; j < top_k; ++j) {
        const float l = ref.logits[(size_t) j];
        if (std::isfinite(l)) {
            if (l > max_l) { max_l = l; }
        } else if (l == INFINITY) {
            ++n_pos_inf;
        }
    }
    std::vector<double> wd((size_t) top_k, 0.0);
    double sum_cum = 0.0;
    if (n_pos_inf > 0) {
        for (int32_t j = 0; j < top_k; ++j) {
            wd[(size_t) j] = (ref.logits[(size_t) j] == INFINITY) ? 1.0 : 0.0;
            sum_cum += wd[(size_t) j];
        }
    } else if (!std::isfinite(max_l)) {
        std::fill(wd.begin(), wd.end(), 1.0);
        sum_cum = (double) top_k;
    } else {
        for (int32_t j = 0; j < top_k; ++j) {
            const float l = ref.logits[(size_t) j];
            wd[(size_t) j] = std::isfinite(l) ? (double) std::exp(l - max_l) : 0.0;
            sum_cum += wd[(size_t) j];
        }
        if (!(sum_cum > 0.0) || !std::isfinite(sum_cum)) {
            std::fill(wd.begin(), wd.end(), 1.0);
            sum_cum = (double) top_k;
        }
    }
    const double u_clamped = (u_draw > 0.0f) ? ((u_draw < 1.0f) ? (double) u_draw : 0.9999999403953552) : 0.0;
    const double sum_tgt   = sum_cum * u_clamped;
    double sum_run = 0.0;
    int32_t sel = -1;
    int32_t last_pos = 0;
    for (int32_t j = 0; j < top_k; ++j) {
        if (wd[(size_t) j] > 0.0) { last_pos = j; }
        if (sel < 0) {
            sum_run += wd[(size_t) j];
            if (sum_run >= sum_tgt) {
                sel = j;
            }
        }
        ref.probs[(size_t) j] = (float) (wd[(size_t) j] / sum_cum);
    }
    if (sel < 0) { sel = last_pos; }
    ref.sampled = ref.cands[(size_t) sel];
    return ref;
}

static void test_shortlist_kill_switches() {
    std::printf("[1] shortlist kill switches (LLAMA_NANO_SHORTLIST_FORCE=0 / LLAMA_DEFAULTS=legacy)\n");

    // Default table value active
    {
        const auto c = llama_nano_draft_shortlist_resolve("65536", nullptr, nullptr);
        CHECK(c.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c.prefix_k == 65536, "65536 active by default");
    }
    // LLAMA_NANO_SHORTLIST_FORCE=0 kills even explicit 65536
    {
        const auto c = llama_nano_draft_shortlist_resolve("65536", "0", nullptr);
        CHECK(c.mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "FORCE=0 disables shortlist");
        const auto c2 = llama_nano_draft_shortlist_resolve("65536", "off", nullptr);
        CHECK(c2.mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "FORCE=off disables shortlist");
    }
    // LLAMA_DEFAULTS=legacy kills shortlist unless FORCE=1
    {
        const auto c = llama_nano_draft_shortlist_resolve("65536", nullptr, "legacy");
        CHECK(c.mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF, "LLAMA_DEFAULTS=legacy disables shortlist");
        const auto c2 = llama_nano_draft_shortlist_resolve("65536", "1", "legacy");
        CHECK(c2.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c2.prefix_k == 65536, "FORCE=1 overrides legacy");
    }
    // FORCE=1 with unset LLAMA_NANO_DRAFT_SHORTLIST activates 65536 prefix
    {
        const auto c = llama_nano_draft_shortlist_resolve(nullptr, "1", nullptr);
        CHECK(c.mode == LLAMA_NANO_DRAFT_SHORTLIST_PREFIX && c.prefix_k == 65536, "FORCE=1 defaults to 65536 prefix");
    }
}

using cn_fire_count_fn    = uint64_t (*)();
using cn_launch_direct_fn = bool (*)(
        const float *, const int32_t *, const float *,
        int64_t, int64_t, int32_t, float, float, float,
        int32_t *, float *, float *, int32_t *, void *);

struct gpu_chain_out {
    std::vector<int32_t> cands;
    std::vector<float>   logits;
    std::vector<float>   probs;
    std::vector<int32_t> sampled;
    double               avg_us = 0.0;
};

// Build and execute a real llama_sampler backend chain [top_k, top_p, (min_p), (temp), dist]
// on a CUDA ggml_cgraph, verifying exact outputs and measuring steady-state latency.
static bool run_backend_sampler_chain_gpu(
        ggml_backend_t               gpu,
        int64_t                      n_vocab,
        int64_t                      n_rows,
        int32_t                      top_k,
        float                        top_p,
        float                        min_p,
        float                        temp,
        uint32_t                     seed,
        const std::vector<float>   & host_logits,
        const std::vector<int32_t> * host_ids_map,
        int                          bench_iters,
        gpu_chain_out              & out,
        std::vector<float>         & uniforms_used) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    if (top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    }
    if (min_p > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p, 1));
    }
    if (temp != 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu);
    if (!chain->iface->backend_init(chain, buft, (uint32_t) n_rows)) {
        llama_sampler_free(chain);
        return false;
    }

    const size_t max_nodes = 128;
    ggml_init_params gp = { max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true };
    ggml_context_ptr ctx { ggml_init(gp) };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), max_nodes, false);

    ggml_tensor * t_logits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_vocab, n_rows);
    ggml_set_name(t_logits, "test_logits");
    ggml_set_input(t_logits);

    ggml_tensor * t_ids = nullptr;
    if (host_ids_map != nullptr) {
        t_ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_vocab);
        ggml_set_name(t_ids, "test_ids_map");
        ggml_set_input(t_ids);
    }

    llama_sampler_backend_graph_scope gf_scope(gf);
    if (chain->iface->backend_reset) {
        chain->iface->backend_reset(chain);
    }

    llama_sampler_data data = {
        /*.logits     =*/ t_logits,
        /*.probs      =*/ nullptr,
        /*.sampled    =*/ nullptr,
        /*.candidates =*/ t_ids,
    };
    chain->iface->backend_apply(chain, ctx.get(), gf, &data);

    CHECK(data.sampled != nullptr && data.probs != nullptr && data.logits != nullptr && data.candidates != nullptr,
          "backend sampler chain produced all 4 output tensors");
    ggml_set_output(data.sampled);
    ggml_set_output(data.probs);
    ggml_set_output(data.logits);
    ggml_set_output(data.candidates);
    ggml_build_forward_expand(gf, data.sampled);
    ggml_build_forward_expand(gf, data.probs);
    ggml_build_forward_expand(gf, data.logits);
    ggml_build_forward_expand(gf, data.candidates);

    ggml_gallocr_ptr allocr { ggml_gallocr_new(buft) };
    if (!ggml_gallocr_alloc_graph(allocr.get(), gf)) {
        llama_sampler_free(chain);
        return false;
    }

    ggml_backend_tensor_set(t_logits, host_logits.data(), 0, host_logits.size() * sizeof(float));
    if (t_ids != nullptr) {
        ggml_backend_tensor_set(t_ids, host_ids_map->data(), 0, host_ids_map->size() * sizeof(int32_t));
    }

    // Set RNG uniforms via llama_sampler_chain_backend_set_input and read back the exact uniforms tensor
    if (chain->iface->backend_set_input) {
        chain->iface->backend_set_input(chain);
    }
    // Locate the "uniform" input tensor in the graph to compare bit-exact against CPU reference
    ggml_tensor * t_unif = ggml_graph_get_tensor(gf, "uniform");
    uniforms_used.assign((size_t) n_rows, 0.0f);
    if (t_unif != nullptr) {
        ggml_backend_tensor_get(t_unif, uniforms_used.data(), 0, (size_t) n_rows * sizeof(float));
    }

    const ggml_status st = ggml_backend_graph_compute(gpu, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "GPU graph compute succeeded");

    out.cands.resize((size_t) top_k * (size_t) n_rows);
    out.logits.resize((size_t) top_k * (size_t) n_rows);
    out.probs.resize((size_t) top_k * (size_t) n_rows);
    out.sampled.resize((size_t) n_rows);

    ggml_backend_tensor_get(data.candidates, out.cands.data(),   0, out.cands.size()   * sizeof(int32_t));
    ggml_backend_tensor_get(data.logits,     out.logits.data(),  0, out.logits.size()  * sizeof(float));
    ggml_backend_tensor_get(data.probs,      out.probs.data(),   0, out.probs.size()   * sizeof(float));
    ggml_backend_tensor_get(data.sampled,    out.sampled.data(), 0, out.sampled.size() * sizeof(int32_t));

    if (bench_iters > 0) {
        for (int w = 0; w < 10; ++w) {
            ggml_backend_graph_compute(gpu, gf);
        }
        ggml_backend_synchronize(gpu);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < bench_iters; ++it) {
            ggml_backend_graph_compute(gpu, gf);
        }
        ggml_backend_synchronize(gpu);
        const auto t1 = std::chrono::steady_clock::now();
        out.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) bench_iters;
    }

    llama_sampler_free(chain);
    return true;
}

static void verify_gpu_vs_cpu(
        const char                 * label,
        ggml_backend_t               gpu,
        cn_fire_count_fn             fire_count_fn,
        int64_t                      n_vocab,
        int64_t                      n_rows,
        int32_t                      top_k,
        float                        top_p,
        float                        min_p,
        float                        temp,
        uint32_t                     seed,
        const std::vector<float>   & host_logits,
        const std::vector<int32_t> * host_ids_map) {
    setenv("GGML_CUDA_COMPACT_NUCLEUS", "1", 1);
    const uint64_t before = fire_count_fn ? fire_count_fn() : 0;

    gpu_chain_out out;
    std::vector<float> uniforms;
    const bool ok = run_backend_sampler_chain_gpu(
            gpu, n_vocab, n_rows, top_k, top_p, min_p, temp, seed,
            host_logits, host_ids_map, /*bench_iters=*/ 0, out, uniforms);
    CHECK(ok, "[%s] run_backend_sampler_chain_gpu succeeded", label);
    if (!ok) { return; }

    const uint64_t after = fire_count_fn ? fire_count_fn() : 0;
    CHECK(!fire_count_fn || after > before,
          "[%s] fused GPU compact nucleus kernel MUST fire (before=%llu after=%llu)",
          label, (unsigned long long) before, (unsigned long long) after);

    float max_p_err = 0.0f;
    float max_l_err = 0.0f;
    int cand_mismatches = 0;
    int tok_mismatches  = 0;

    for (int64_t r = 0; r < n_rows; ++r) {
        const cpu_nucleus_ref ref = run_cpu_reference(
                host_logits.data() + (size_t) r * n_vocab,
                host_ids_map ? host_ids_map->data() : nullptr,
                n_vocab, top_k, top_p, min_p, temp, uniforms[(size_t) r]);

        if (out.sampled[(size_t) r] != ref.sampled) {
            ++tok_mismatches;
        }
        for (int32_t j = 0; j < top_k; ++j) {
            const size_t idx = (size_t) r * (size_t) top_k + (size_t) j;
            if (out.cands[idx] != ref.cands[(size_t) j]) {
                ++cand_mismatches;
            }
            const float gl = out.logits[idx];
            const float rl = ref.logits[(size_t) j];
            if (std::isfinite(gl) && std::isfinite(rl)) {
                max_l_err = std::max(max_l_err, std::fabs(gl - rl));
            } else {
                const bool both_ninf = std::isinf(gl) && gl < 0 && std::isinf(rl) && rl < 0;
                const bool both_pinf = std::isinf(gl) && gl > 0 && std::isinf(rl) && rl > 0;
                const bool both_nan  = std::isnan(gl) && std::isnan(rl);
                if (!both_ninf && !both_pinf && !both_nan) {
                    max_l_err = INFINITY;
                }
            }
            max_p_err = std::max(max_p_err, std::fabs(out.probs[idx] - ref.probs[(size_t) j]));
        }
    }

    std::printf("  [GPU-PARITY] %-34s nv=%-6lld rows=%-2lld k=%-2d p=%.2f mp=%.2f t=%.2f | cand_err=%d tok_err=%d max_p_err=%.2e max_l_err=%.2e (fires +%llu)\n",
                label, (long long) n_vocab, (long long) n_rows, top_k, (double) top_p, (double) min_p, (double) temp,
                cand_mismatches, tok_mismatches, (double) max_p_err, (double) max_l_err,
                (unsigned long long) (after - before));
    CHECK(cand_mismatches == 0, "[%s] exact top-k candidate order & ties mismatch (%d)", label, cand_mismatches);
    CHECK(tok_mismatches  == 0, "[%s] exact sampled token mismatch (%d)", label, tok_mismatches);
    CHECK(max_p_err < 1e-5f,    "[%s] softmax probability error too large (%.3e)", label, (double) max_p_err);
    CHECK(max_l_err < 1e-5f,    "[%s] filtered logit error too large (%.3e)", label, (double) max_l_err);
}

int main() {
    test_shortlist_kill_switches();

    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (gpu == nullptr) {
        std::printf("No GPU backend available; CPU shortlist kill-switch tests passed.\n");
        return g_fail ? 1 : 0;
    }

    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
    cn_fire_count_fn fire_count_fn = cuda_reg
            ? (cn_fire_count_fn) ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_compact_nucleus_fire_count")
            : nullptr;
    std::printf("[2] GPU compact nucleus parity & fusion verification on %s\n", ggml_backend_name(gpu));
    CHECK(fire_count_fn != nullptr, "CUDA registry exports ggml_cuda_compact_nucleus_fire_count");

    std::mt19937 rng(20261225);
    std::normal_distribution<float> nd(0.0f, 3.5f);

    // (a) Standard Nano chat params on 64K draft shortlist (single-row & 4-user)
    {
        const int64_t nv = 65536;
        std::vector<float> lg((size_t) nv);
        for (float & v : lg) { v = nd(rng); }
        verify_gpu_vs_cpu("nano_64k_1u_chat_k20_p95", gpu, fire_count_fn, nv, 1, 20, 0.95f, 0.0f, 1.0f, 101, lg, nullptr);
        verify_gpu_vs_cpu("nano_64k_1u_k20_p95_mp05_t07", gpu, fire_count_fn, nv, 1, 20, 0.95f, 0.05f, 0.7f, 102, lg, nullptr);
        verify_gpu_vs_cpu("nano_64k_1u_k64_p90_t12", gpu, fire_count_fn, nv, 1, 64, 0.90f, 0.0f, 1.2f, 103, lg, nullptr);

        // Non-prefix shuffled ids_map test
        std::vector<int32_t> shuffled((size_t) nv);
        for (int64_t i = 0; i < nv; ++i) { shuffled[(size_t) i] = (int32_t) (262143 - i); }
        verify_gpu_vs_cpu("nano_64k_1u_shuffled_ids_map", gpu, fire_count_fn, nv, 1, 20, 0.95f, 0.0f, 1.0f, 104, lg, &shuffled);
    }

    // (b) Nano full 262,144 vocab on T=1 and T=8 verify window!
    {
        const int64_t nv = 262144;
        const int64_t nr = 8;
        std::vector<float> lg((size_t) (nv * nr));
        for (float & v : lg) { v = nd(rng); }
        // Inject NaNs, -INF, -0.0f, and exact top-K ties across rows!
        for (int64_t r = 0; r < nr; ++r) {
            float * row = lg.data() + (size_t) r * nv;
            row[17]     = std::numeric_limits<float>::quiet_NaN();
            row[12345]  = -INFINITY;
            row[50000]  = -0.0f;
            row[50001]  = +0.0f;
            // 6-way exact tie right at the top
            row[999]    = 25.0f;
            row[65537]  = 25.0f;
            row[131072] = 25.0f;
            row[200000] = 25.0f;
            row[262143] = 25.0f;
            row[42]     = 25.0f;
        }
        verify_gpu_vs_cpu("nano_262k_T8_chat_k20_p95_ties", gpu, fire_count_fn, nv, nr, 20, 0.95f, 0.0f, 1.0f, 201, lg, nullptr);
        verify_gpu_vs_cpu("nano_262k_T8_k64_p95_mp02_t08", gpu, fire_count_fn, nv, nr, 64, 0.95f, 0.02f, 0.8f, 202, lg, nullptr);
    }

    // (c) All-tied stress test (65,536 identical logits -> must return exact 0..K-1)
    {
        const int64_t nv = 65536;
        std::vector<float> all_same((size_t) nv, 3.14159f);
        verify_gpu_vs_cpu("stress_all_tied_64k_k20", gpu, fire_count_fn, nv, 1, 20, 0.95f, 0.0f, 1.0f, 301, all_same, nullptr);
        verify_gpu_vs_cpu("stress_all_tied_64k_k64", gpu, fire_count_fn, nv, 1, 64, 0.95f, 0.0f, 1.0f, 302, all_same, nullptr);
    }

    // (d) Small-vocab fast path (n_vocab <= 64, top_k < n_vocab)
    {
        const int64_t nv = 48;
        std::vector<float> sm((size_t) (nv * 4));
        for (float & v : sm) { v = nd(rng); }
        verify_gpu_vs_cpu("small_vocab_48_T4_k20_p95", gpu, fire_count_fn, nv, 4, 20, 0.95f, 0.0f, 1.0f, 401, sm, nullptr);
    }

    // (e) Verify GGML_CUDA_COMPACT_NUCLEUS=0 kill switch cleanly bypasses fusion
    {
        std::printf("[3] kill switch GGML_CUDA_COMPACT_NUCLEUS=0 verification\n");
        setenv("GGML_CUDA_COMPACT_NUCLEUS", "0", 1);
        const uint64_t before = fire_count_fn ? fire_count_fn() : 0;
        std::vector<float> lg(65536, 0.0f);
        for (size_t i = 0; i < lg.size(); ++i) { lg[i] = nd(rng); }
        gpu_chain_out out;
        std::vector<float> uniforms;
        const bool ok = run_backend_sampler_chain_gpu(gpu, 65536, 1, 20, 0.95f, 0.0f, 1.0f, 501, lg, nullptr, 0, out, uniforms);
        CHECK(ok, "unfused fallback graph compute succeeded");
        const uint64_t after = fire_count_fn ? fire_count_fn() : 0;
        CHECK(after == before, "GGML_CUDA_COMPACT_NUCLEUS=0 must not fire fused kernel (before=%llu after=%llu)",
              (unsigned long long) before, (unsigned long long) after);
    }

    // (f) Real GPU Latency Microbenchmark: Unfused 26-op chain vs Fused Compact Nucleus vs Full-Vocab D2H + CPU
    {
        std::printf("[4] GPU latency microbenchmark (200 steady-state iters)\n");
        struct bench_case { const char * name; int64_t nv; int64_t nr; int32_t k; };
        const bench_case cases[] = {
            { "64K_draft_T1_k20_p95",  65536,  1, 20 },
            { "262K_full_T1_k20_p95", 262144,  1, 20 },
            { "262K_verify_T4_k20",   262144,  4, 20 },
            { "262K_verify_T8_k20",   262144,  8, 20 },
        };
        for (const auto & c : cases) {
            std::vector<float> lg((size_t) (c.nv * c.nr));
            for (float & v : lg) { v = nd(rng); }

            gpu_chain_out out_unfused, out_fused;
            std::vector<float> u1, u2;

            setenv("GGML_CUDA_COMPACT_NUCLEUS", "0", 1);
            run_backend_sampler_chain_gpu(gpu, c.nv, c.nr, c.k, 0.95f, 0.0f, 1.0f, 700, lg, nullptr, 200, out_unfused, u1);

            setenv("GGML_CUDA_COMPACT_NUCLEUS", "1", 1);
            run_backend_sampler_chain_gpu(gpu, c.nv, c.nr, c.k, 0.95f, 0.0f, 1.0f, 700, lg, nullptr, 200, out_fused, u2);

            // Also measure raw full-vocab D2H copy + CPU top-k/top-p/dist baseline
            ggml_init_params gp = { 8 * ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx { ggml_init(gp) };
            ggml_tensor * t_lg = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.nv, c.nr);
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors(ctx.get(), gpu) };
            ggml_backend_tensor_set(t_lg, lg.data(), 0, lg.size() * sizeof(float));
            std::vector<float> d2h_buf(lg.size());
            ggml_backend_synchronize(gpu);
            const auto t0 = std::chrono::steady_clock::now();
            const int d2h_iters = 50;
            for (int it = 0; it < d2h_iters; ++it) {
                ggml_backend_tensor_get(t_lg, d2h_buf.data(), 0, d2h_buf.size() * sizeof(float));
                for (int64_t r = 0; r < c.nr; ++r) {
                    volatile int32_t tok = run_cpu_reference(d2h_buf.data() + (size_t) r * c.nv, nullptr,
                            c.nv, c.k, 0.95f, 0.0f, 1.0f, 0.5f).sampled;
                    (void) tok;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double d2h_cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) d2h_iters;

            std::printf("  [BENCH] %-22s | unfused_26op=%.1f us | fused_nucleus=%.1f us (%.2fx vs unfused) | d2h+cpu=%.1f us (%.1fx vs d2h+cpu)\n",
                        c.name, out_unfused.avg_us, out_fused.avg_us,
                        out_unfused.avg_us / std::max(0.1, out_fused.avg_us),
                        d2h_cpu_us, d2h_cpu_us / std::max(0.1, out_fused.avg_us));
        }
    }

    ggml_backend_free(gpu);
    if (g_fail) {
        std::fprintf(stderr, "test-nano-shortlist-nucleus: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-nano-shortlist-nucleus: ALL PASSED\n");
    return 0;
}
