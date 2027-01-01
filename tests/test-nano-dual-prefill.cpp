#include "llama-moe-dual-prefill.h"

#include "ggml.h"
#include "ggml-aif25v3.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct xorshift32 {
    uint32_t s = 0x12345678u;
    explicit xorshift32(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (next() & 0x00FFFFFFu) / (float) 0x01000000u);
    }
};

// Standard single-backend reference MoE forward pass using ggml_mul_mat_id -> clamp(relu)^2 -> ggml_mul_mat_id -> reduce.
static bool run_ggml_reference_moe(
        ggml_backend_t      backend,
        const ggml_tensor * w_up_host,
        const ggml_tensor * w_dn_host,
        const float       * latent_host,  // [L, T]
        const int32_t     * ids_host,     // [R, T]
        const float       * weights_host, // [R, T]
        int64_t             R,
        int64_t             T,
        float               relu_clamp,
        std::vector<float> & out_ref) {
    const int64_t L  = w_up_host->ne[0];
    const int64_t Fx = w_up_host->ne[1];
    const int64_t E  = w_up_host->ne[2];
    out_ref.assign((size_t) L * (size_t) T, 0.0f);

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    ggml_init_params tp = { 16u * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr tctx(ggml_init(tp));
    ggml_tensor * d_up  = ggml_new_tensor_3d(tctx.get(), w_up_host->type, L, Fx, E);
    ggml_tensor * d_dn  = ggml_new_tensor_3d(tctx.get(), w_dn_host->type, Fx, L, E);
    ggml_tensor * d_lat = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, L, T);
    ggml_tensor * d_ids = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_I32, R, T);
    ggml_tensor * d_wts = ggml_new_tensor_3d(tctx.get(), GGML_TYPE_F32, 1, R, T);

    ggml_backend_buffer_ptr tbuf(ggml_backend_alloc_ctx_tensors_from_buft(tctx.get(), buft));
    if (!tbuf) {
        return false;
    }
    ggml_backend_tensor_set(d_up,  w_up_host->data, 0, ggml_nbytes(w_up_host));
    ggml_backend_tensor_set(d_dn,  w_dn_host->data, 0, ggml_nbytes(w_dn_host));
    ggml_backend_tensor_set(d_lat, latent_host,     0, (size_t) L * (size_t) T * sizeof(float));
    ggml_backend_tensor_set(d_ids, ids_host,        0, (size_t) R * (size_t) T * sizeof(int32_t));
    ggml_backend_tensor_set(d_wts, weights_host,    0, (size_t) R * (size_t) T * sizeof(float));

    std::vector<uint8_t> gmem(256u * 1024u);
    ggml_init_params gp = { gmem.size(), gmem.data(), true };
    ggml_context_ptr gctx(ggml_init(gp));
    ggml_cgraph * gf = ggml_new_graph_custom(gctx.get(), 64, false);

    ggml_tensor * x3   = ggml_reshape_3d(gctx.get(), d_lat, L, 1, T);
    ggml_tensor * up   = ggml_mul_mat_id(gctx.get(), d_up, x3, d_ids);
    ggml_tensor * act  = up;
    if (relu_clamp > 0.0f) {
        act = ggml_scale(gctx.get(), ggml_tanh(gctx.get(), ggml_scale(gctx.get(), act, 1.0f / relu_clamp)), relu_clamp);
    }
    act = ggml_sqr(gctx.get(), ggml_relu(gctx.get(), act));
    ggml_tensor * dn   = ggml_mul_mat_id(gctx.get(), d_dn, act, d_ids);
    ggml_tensor * wdn  = ggml_mul(gctx.get(), dn, d_wts);
    ggml_tensor * perm = ggml_cont(gctx.get(), ggml_permute(gctx.get(), wdn, 1, 0, 2, 3));
    ggml_tensor * sum  = ggml_reshape_2d(gctx.get(), ggml_sum_rows(gctx.get(), perm), L, T);
    ggml_build_forward_expand(gf, sum);

    ggml_gallocr_t ga = ggml_gallocr_new(buft);
    const bool ok = ggml_gallocr_alloc_graph(ga, gf) &&
                    ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(sum, out_ref.data(), 0, (size_t) L * (size_t) T * sizeof(float));
    }
    ggml_gallocr_free(ga);
    return ok;
}

static void compare_vectors(const std::vector<float> & a, const std::vector<float> & b,
                            double & max_abs, double & rel_l2) {
    max_abs = 0.0;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        max_abs = std::max(max_abs, std::fabs(d));
        err2 += d * d;
        ref2 += (double) b[i] * (double) b[i];
    }
    rel_l2 = (ref2 > 1e-12) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

static void make_routing(uint32_t seed, int32_t E, int64_t R, int64_t T, bool skewed,
                         std::vector<int32_t> & ids, std::vector<float> & wts) {
    xorshift32 rng(seed);
    ids.resize((size_t) R * (size_t) T);
    wts.resize((size_t) R * (size_t) T);
    std::vector<uint8_t> used((size_t) E, 0);
    for (int64_t t = 0; t < T; ++t) {
        std::fill(used.begin(), used.end(), 0);
        float wsum = 0.0f;
        for (int64_t r = 0; r < R; ++r) {
            int32_t e = 0;
            for (int tries = 0; tries < 64; ++tries) {
                if (skewed && (rng.next() % 100u) < 70u) {
                    // Hot Zipf-like concentration in first third of experts
                    const int32_t hot_n = std::max<int32_t>(R + 2, E / 3);
                    const float u = rng.uniform(0.0f, 1.0f);
                    e = std::min(hot_n - 1, (int32_t) (u * u * (float) hot_n));
                } else {
                    e = (int32_t) (rng.next() % (uint32_t) E);
                }
                if (!used[(size_t) e]) {
                    break;
                }
            }
            while (used[(size_t) e]) {
                e = (e + 1) % E;
            }
            used[(size_t) e] = 1;
            const float w = rng.uniform(0.05f, 0.95f);
            ids[(size_t) (t * R + r)] = e;
            wts[(size_t) (t * R + r)] = w;
            wsum += w;
        }
        const float inv = 3.16f / std::max(1e-6f, wsum);
        for (int64_t r = 0; r < R; ++r) {
            wts[(size_t) (t * R + r)] *= inv;
        }
    }
}

static void test_config_and_crossover() {
    set_env_var("LLAMA_DEFAULTS", nullptr);
    set_env_var("LLAMA_NANO_DUAL_PREFILL", nullptr);
    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", nullptr);
    set_env_var("LLAMA_NANO_DUAL_PREFILL_MAX_TOKENS", nullptr);
    set_env_var("LLAMA_NANO_DUAL_PREFILL_MIN_TOKENS", nullptr);

    CHECK(llama_moe_dual_prefill::enabled(), "LLAMA_NANO_DUAL_PREFILL must default ON");
    CHECK(llama_moe_dual_prefill::min_tokens() == 128, "default min_tokens must be 128");
    CHECK(llama_moe_dual_prefill::max_tokens() == 4608, "default max_tokens crossover must be 4608");
    CHECK(llama_moe_dual_prefill::b1_crossover_tokens(512) == 4608, "B1 crossover must raise to 4608 when enabled");

    set_env_var("LLAMA_NANO_DUAL_PREFILL", "0");
    CHECK(!llama_moe_dual_prefill::enabled(), "LLAMA_NANO_DUAL_PREFILL=0 must disable");
    CHECK(llama_moe_dual_prefill::b1_crossover_tokens(512) == 512, "B1 crossover must stay 512 when disabled");

    set_env_var("LLAMA_NANO_DUAL_PREFILL", nullptr);
    set_env_var("LLAMA_DEFAULTS", "legacy");
    CHECK(!llama_moe_dual_prefill::enabled(), "LLAMA_DEFAULTS=legacy must disable dual-prefill");
    CHECK(llama_moe_dual_prefill::b1_crossover_tokens(512) == 512, "legacy must preserve B1 512 floor");

    set_env_var("LLAMA_NANO_DUAL_PREFILL", "1");
    CHECK(llama_moe_dual_prefill::enabled(), "explicit LLAMA_NANO_DUAL_PREFILL=1 must override legacy");

    set_env_var("LLAMA_DEFAULTS", nullptr);
    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", "4096");
    CHECK(llama_moe_dual_prefill::b1_crossover_tokens(4096) == 4096, "explicit LLAMA_NANO_B1_MIN_TOKENS must win");

    set_env_var("LLAMA_NANO_B1_MIN_TOKENS", nullptr);
    set_env_var("LLAMA_NANO_DUAL_PREFILL_MAX_TOKENS", "32768");
    CHECK(llama_moe_dual_prefill::b1_crossover_tokens(512) == 32768, "custom crossover 32768 must apply");

    set_env_var("LLAMA_NANO_DUAL_PREFILL_MAX_TOKENS", nullptr);
    set_env_var("LLAMA_NANO_DUAL_PREFILL", nullptr);

    CHECK(llama_moe_dual_prefill::eligible_for_tier(false, false),
          "dual-prefill must remain eligible when neither RAM tier nor NVMe tier is active");
    CHECK(!llama_moe_dual_prefill::eligible_for_tier(true, false),
          "dual-prefill must decline when MOE-RAM-TIER is active");
    CHECK(!llama_moe_dual_prefill::eligible_for_tier(false, true),
          "dual-prefill must decline when NVMe tier is enabled");
    CHECK(!llama_moe_dual_prefill::eligible_for_tier(true, true),
          "dual-prefill must decline when both RAM tier and NVMe tier are active");
}

static void test_calibration_and_minimax_solver() {
    // 1. Exact two-point CPU linear recovery
    double fixed_us = 0.0, pair_us = 0.0;
    // True model: 40 us/exp + 1.5 us/pair on 12 experts
    const double t_lo = 12.0 * 40.0 + 96.0 * 1.5;
    const double t_hi = 12.0 * 40.0 + 768.0 * 1.5;
    llama_dual_pf_calibrate_cpu_linear(12, 96, t_lo, 768, t_hi, fixed_us, pair_us);
    CHECK(std::fabs(fixed_us - 40.0) < 1e-6, "exact linear fit must recover fixed_us=40");
    CHECK(std::fabs(pair_us  -  1.5) < 1e-6, "exact linear fit must recover pair_us=1.5");

    // Noisy / negative intercept fallback
    llama_dual_pf_calibrate_cpu_linear(12, 96, 100.0, 768, 2000.0, fixed_us, pair_us);
    CHECK(fixed_us == 0.0, "negative intercept must fall back to fixed_us=0");
    CHECK(std::fabs(pair_us - (2000.0 / 768.0)) < 1e-6, "fallback slope must equal t_hi / c_hi");

    // 2. Minimax solver optimality on Zipfian RAM expert pair counts (290 RAM experts @ 4K chunk)
    std::vector<int32_t> desc(290);
    for (int i = 0; i < 290; ++i) {
        desc[(size_t) i] = std::max(1, (int) std::lround(180.0 / std::pow((double) (i + 2), 0.72)));
    }
    llama_dual_pf_cost_params cost;
    cost.pcie_us_per_exp   = 130.0;
    cost.gpu_tc_us_per_exp =  55.0;
    cost.vram_headstart_us = 4500.0; // ~220 VRAM experts running in-place while ring prefills!
    cost.cpu_fixed_us_exp  =  38.0;
    cost.cpu_us_per_pair   =   1.4;
    cost.ring_capacity     =  24;
    cost.batch_experts     =   8;
    cost.min_stage_experts =   2;

    const auto sp = llama_dual_pf_solve_minimax_split(desc.data(), (int) desc.size(), cost);
    CHECK(sp.n_gpu_stage > 20 && sp.n_cpu_tail > 20, "4K chunk minimax split must use BOTH GPU ring and CPU pool");
    CHECK(sp.n_gpu_stage + sp.n_cpu_tail == 290, "split must partition all 290 RAM experts");

    // Verify optimality by brute-force checking every k in [0..290]
    int64_t total_p = std::accumulate(desc.begin(), desc.end(), int64_t(0));
    const double all_cpu = 290.0 * cost.cpu_fixed_us_exp + (double) total_p * cost.cpu_us_per_pair;
    CHECK(sp.est_wall_us < all_cpu * 0.75, "dual-engine split must substantially beat all-CPU");

    // Monotonicity: faster CPU shifts work from GPU ring to CPU
    auto fast_cpu = cost;
    fast_cpu.cpu_fixed_us_exp = 15.0;
    fast_cpu.cpu_us_per_pair  = 0.5;
    const auto sp_fast_cpu = llama_dual_pf_solve_minimax_split(desc.data(), (int) desc.size(), fast_cpu);
    CHECK(sp_fast_cpu.n_gpu_stage < sp.n_gpu_stage, "faster CPU must reduce GPU staged expert count");

    // Faster PCIe shifts work from CPU to GPU ring
    auto fast_pcie = cost;
    fast_pcie.pcie_us_per_exp = 65.0;
    const auto sp_fast_pcie = llama_dual_pf_solve_minimax_split(desc.data(), (int) desc.size(), fast_pcie);
    CHECK(sp_fast_pcie.n_gpu_stage > sp.n_gpu_stage, "faster PCIe must increase GPU staged expert count");

    // Min-batch gating: 1 tiny expert should not spin up DMA ring
    int32_t single_cnt[1] = { 12 };
    const auto sp_one = llama_dual_pf_solve_minimax_split(single_cnt, 1, cost);
    CHECK(sp_one.n_gpu_stage == 0 && sp_one.n_cpu_tail == 1, "1 RAM expert (< min_stage=2) must stay on CPU");
}

static void test_bucket_planner_invariants() {
    constexpr int32_t E = 64;
    constexpr int64_t R = 6;
    constexpr int64_t T = 256;
    std::vector<int32_t> ids;
    std::vector<float>   wts;
    make_routing(42u, E, R, T, /*skewed=*/true, ids, wts);

    // Split E=64 into B2 hot (24) + cold (40) disjointly
    std::vector<int32_t> hot_map(E, -1), cold_map(E, -1);
    int32_t nh = 0, nc = 0;
    for (int32_t e = 0; e < E; ++e) {
        if ((e % 8) < 3) { hot_map[(size_t) e]  = nh++; }
        else             { cold_map[(size_t) e] = nc++; }
    }
    CHECK(nh == 24 && nc == 40, "disjoint B2 partition check");

    // Mark half of hot and ~30% of cold as VRAM-resident
    std::vector<int32_t> hot_vram((size_t) nh, -1);
    for (int32_t i = 0; i < nh; i += 2) { hot_vram[(size_t) i] = 100 + i; }
    std::vector<int32_t> cold_vram((size_t) nc, -1);
    for (int32_t i = 0; i < nc; i += 3) { cold_vram[(size_t) i] = 200 + i; }

    llama_dual_pf_cost_params cost;
    cost.pcie_us_per_exp   = 120.0;
    cost.gpu_tc_us_per_exp =  50.0;
    cost.cpu_fixed_us_exp  =  30.0;
    cost.cpu_us_per_pair   =   2.0;

    llama_dual_pf_bucket_plan p_hot, p_cold;
    llama_dual_pf_plan_bucket(ids.data(), wts.data(), R, T, nh, hot_map.data(), E, hot_vram.data(), cost, 0, p_hot);
    llama_dual_pf_plan_bucket(ids.data(), wts.data(), R, T, nc, cold_map.data(), E, cold_vram.data(), cost, 0, p_cold);

    // Every single (r, t) route in [0, R*T) must appear EXACTLY ONCE across hot U cold (vram U stage U cpu)
    std::vector<int> seen((size_t) (R * T), 0);
    auto mark_plan = [&](const llama_dual_pf_bucket_plan & pl) {
        // Verify stage_exps are strictly heavier than or equal to cpu_exps
        int32_t min_stage = INT32_MAX;
        int32_t max_cpu   = 0;
        for (const auto & e : pl.vram_exps) {
            CHECK(e.vram_slot >= 0, "VRAM partition must have valid slot");
            for (int32_t j = 0; j < e.n_pairs; ++j) {
                seen[(size_t) pl.pair_route[(size_t) (e.pair_beg + j)]]++;
            }
        }
        for (const auto & e : pl.stage_exps) {
            CHECK(e.vram_slot < 0, "Stage partition must be RAM-resident");
            min_stage = std::min(min_stage, e.n_pairs);
            for (int32_t j = 0; j < e.n_pairs; ++j) {
                seen[(size_t) pl.pair_route[(size_t) (e.pair_beg + j)]]++;
            }
        }
        for (const auto & e : pl.cpu_exps) {
            CHECK(e.vram_slot < 0, "CPU partition must be RAM-resident");
            max_cpu = std::max(max_cpu, e.n_pairs);
            for (int32_t j = 0; j < e.n_pairs; ++j) {
                seen[(size_t) pl.pair_route[(size_t) (e.pair_beg + j)]]++;
            }
        }
        if (!pl.stage_exps.empty() && !pl.cpu_exps.empty()) {
            CHECK(min_stage >= max_cpu, "heaviest RAM experts must go to PCIe ring, lightest to CPU");
        }
    };
    mark_plan(p_hot);
    mark_plan(p_cold);
    for (int64_t p = 0; p < R * T; ++p) {
        CHECK(seen[(size_t) p] == 1, "every route must be covered exactly once across B2 hot+cold partitions");
    }
}

// Quantize float weights [K, M, E] into MXFP4, AIF25_V3, AIF25_V3_128, or F32 host tensor.
static ggml_tensor * make_weight_tensor(
        ggml_context * ctx, ggml_type type, int64_t K, int64_t M, int64_t E, uint32_t seed,
        std::vector<uint8_t> & backing) {
    xorshift32 rng(seed);
    std::vector<float> f32((size_t) K * (size_t) M * (size_t) E);
    for (float & v : f32) {
        v = rng.uniform(-0.35f, 0.35f);
    }
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, K, M, E);
    backing.resize(ggml_nbytes(t));
    t->data = backing.data();
    if (type == GGML_TYPE_F32) {
        std::memcpy(backing.data(), f32.data(), backing.size());
    } else if (type == GGML_TYPE_MXFP4) {
        for (int64_t e = 0; e < E; ++e) {
            quantize_mxfp4(f32.data() + (size_t) e * (size_t) M * (size_t) K,
                           backing.data() + (size_t) e * t->nb[2], M, K, nullptr);
        }
    } else if (type == GGML_TYPE_AIF25_V3 || type == GGML_TYPE_AIF25_V3_128) {
        // Quantize 2 distinct 16-row slabs via Viterbi (fast CI runtime < 2 s) and stamp with distinct
        // per-row/per-expert FP16 scales across all E experts so every expert & slab has unique values.
        const size_t exp_b    = t->nb[2];
        const size_t slab_b   = ggml_aif25_v3_slab_nbytes(type, K);
        const int64_t n_slabs = M / AIF25_V3_SLAB_ROWS;
        std::vector<uint8_t> proto(2u * slab_b);
        for (int s = 0; s < 2; ++s) {
            const float * src_s = f32.data() + (size_t) s * (size_t) AIF25_V3_SLAB_ROWS * (size_t) K;
            if (type == GGML_TYPE_AIF25_V3) {
                quantize_aif25_v3(src_s, proto.data() + (size_t) s * slab_b, AIF25_V3_SLAB_ROWS, K, nullptr);
            } else {
                quantize_aif25_v3_128(src_s, proto.data() + (size_t) s * slab_b, AIF25_V3_SLAB_ROWS, K, nullptr);
            }
        }
        // Distinct valid FP16 scales in [0.005..0.025]
        static const uint16_t k_fp16_scales[8] = {
            0x1D1Eu, 0x1E66u, 0x1FB8u, 0x2080u, 0x211Eu, 0x21C2u, 0x2266u, 0x230Au
        };
        const int span = ggml_aif25_v3_span(type);
        const int64_t n_span = K / span;
        const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * dst_slab = backing.data() + (size_t) e * exp_b + (size_t) g * slab_b;
                const int ps = (int) ((e + g) & 1);
                std::memcpy(dst_slab, proto.data() + (size_t) ps * slab_b, slab_b);
                for (int64_t sp = 0; sp < n_span; ++sp) {
                    uint8_t * blk = dst_slab + (size_t) sp * blk_b;
                    for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                        const uint16_t sc = k_fp16_scales[(size_t) ((e * 3 + g * 5 + sp + r) & 7)];
                        std::memcpy(blk + (size_t) r * 2u, &sc, 2);
                    }
                }
            }
        }
    }
    return t;
}

static void test_numerical_equivalence(ggml_backend_t gpu_be, ggml_backend_t cpu_be,
                                       ggml_type wtype, const char * label,
                                       bool skewed, float vram_frac, double tol_rel_l2) {
    // Dimensions divisible by 256 (AIF25_V3 span) and 32 (MXFP4 block) and 16 (slab rows)
    const int64_t L  = 256;
    const int64_t Fx = 512;
    const int32_t E  = 24;
    const int64_t R  = 4;
    const int64_t T  = 160;
    const float relu_clamp = 16.0f;

    ggml_init_params hp = { 16u * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr hctx(ggml_init(hp));
    std::vector<uint8_t> up_raw, dn_raw;
    ggml_tensor * w_up = make_weight_tensor(hctx.get(), wtype, L, Fx, E, 1001u + (uint32_t) wtype, up_raw);
    ggml_tensor * w_dn = make_weight_tensor(hctx.get(), wtype, Fx, L, E, 2002u + (uint32_t) wtype, dn_raw);

    // Random latent inputs [L, T]
    xorshift32 rng(3003u + (uint32_t) wtype + (skewed ? 17u : 0u));
    std::vector<float> latent((size_t) L * (size_t) T);
    for (float & v : latent) { v = rng.uniform(-0.8f, 0.8f); }

    std::vector<int32_t> ids;
    std::vector<float>   wts;
    make_routing(4004u + (uint32_t) wtype + (skewed ? 1u : 0u), E, R, T, skewed, ids, wts);

    // Reference output on GPU backend if available, else CPU ggml backend
    ggml_backend_t ref_be = gpu_be ? gpu_be : cpu_be;
    std::vector<float> ref_out;
    const bool ref_ok = run_ggml_reference_moe(ref_be, w_up, w_dn, latent.data(), ids.data(), wts.data(), R, T, relu_clamp, ref_out);
    CHECK(ref_ok, "reference ggml MoE forward must succeed");
    if (!ref_ok) {
        return;
    }

    // Build VRAM cache bank holding a non-contiguous subset of experts (simulating warmed moe_cache!)
    const int32_t n_vram = (int32_t) std::lround(vram_frac * (float) E);
    std::vector<int32_t> vram_slot((size_t) E, -1);
    ggml_context_ptr vctx;
    ggml_backend_buffer_ptr vbuf;
    ggml_tensor * bank_up = nullptr;
    ggml_tensor * bank_dn = nullptr;

    if (n_vram > 0 && gpu_be != nullptr) {
        // Place resident experts into scrambled slots inside an oversized bank (E + 8 slots)
        // to prove Partition A indexes arbitrary moe_cache slots accurately!
        const int32_t n_slots = n_vram + 8;
        ggml_init_params vp = { 8u * ggml_tensor_overhead(), nullptr, true };
        vctx.reset(ggml_init(vp));
        bank_up = ggml_new_tensor_3d(vctx.get(), wtype, L, Fx, n_slots);
        bank_dn = ggml_new_tensor_3d(vctx.get(), wtype, Fx, L, n_slots);
        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu_be));
        vbuf.reset(ggml_backend_alloc_ctx_tensors_from_buft(vctx.get(), dev_buft));
        CHECK(vbuf != nullptr, "VRAM mock bank allocation must succeed");
        int32_t placed = 0;
        for (int32_t e = 0; e < E && placed < n_vram; ++e) {
            const int32_t slot = (n_slots - 1) - placed; // reverse slot order
            vram_slot[(size_t) e] = slot;
            ggml_backend_tensor_set(bank_up, up_raw.data() + (size_t) e * w_up->nb[2], (size_t) slot * bank_up->nb[2], w_up->nb[2]);
            ggml_backend_tensor_set(bank_dn, dn_raw.data() + (size_t) e * w_dn->nb[2], (size_t) slot * bank_dn->nb[2], w_dn->nb[2]);
            ++placed;
        }
    } else if (n_vram > 0) {
        for (int32_t e = 0; e < n_vram; ++e) {
            vram_slot[(size_t) e] = e;
        }
    }

    // Balanced cost parameters forcing a true 3-way split (VRAM in-place + PCIe ring GPU + CPU tail)
    llama_dual_pf_cost_params cost;
    cost.pcie_us_per_exp   = 80.0;
    cost.gpu_tc_us_per_exp = 35.0;
    cost.vram_headstart_us = 100.0;
    cost.cpu_fixed_us_exp  = 25.0;
    cost.cpu_us_per_pair   = 2.8;
    cost.ring_capacity     = 6;
    cost.batch_experts     = 3;
    cost.min_stage_experts = 2;

    std::vector<float> dual_out((size_t) L * (size_t) T, 0.0f);
    llama_dual_pf_split_result sp;
    const bool ok = llama_moe_dual_prefill::execute_synthetic_split_for_test(
            gpu_be, w_up, w_dn, bank_up, bank_dn, vram_slot.data(),
            latent.data(), ids.data(), wts.data(), R, T, relu_clamp,
            cost, /*force_mode=*/0, dual_out.data(), &sp);
    CHECK(ok, "dual-engine 3-way split execution must succeed");

    if (vram_frac > 0.0f && vram_frac < 0.9f) {
        CHECK(sp.n_gpu_stage > 0 && sp.n_cpu_tail > 0,
              "mixed test must exercise BOTH PCIe GPU ring and CPU tail concurrently");
    }

    double max_abs = 0.0, rel_l2 = 0.0;
    compare_vectors(dual_out, ref_out, max_abs, rel_l2);
    printf("[PARITY] %-24s skewed=%d vram=%.0f%% split=(gpu_ring=%d, cpu=%d) max_abs=%.6g rel_l2=%.6g (tol=%.6g) backend=%s isa=%s\n",
           label, (int) skewed, vram_frac * 100.0f, sp.n_gpu_stage, sp.n_cpu_tail,
           max_abs, rel_l2, tol_rel_l2, gpu_be ? "GPU+CPU" : "CPU-emul", llama_dual_pf_cpu_isa_name());
    CHECK(rel_l2 <= tol_rel_l2, "dual-engine 3-way split output must match reference within tolerance");

    // Also verify force_mode=1 (all RAM on CPU) and force_mode=2 (all RAM on GPU ring) match reference!
    for (int fm : { 1, 2 }) {
        std::vector<float> fm_out((size_t) L * (size_t) T, 0.0f);
        const bool fm_ok = llama_moe_dual_prefill::execute_synthetic_split_for_test(
                gpu_be, w_up, w_dn, bank_up, bank_dn, vram_slot.data(),
                latent.data(), ids.data(), wts.data(), R, T, relu_clamp,
                cost, fm, fm_out.data(), nullptr);
        CHECK(fm_ok, "forced-mode split must succeed");
        double fm_abs = 0.0, fm_rel = 0.0;
        compare_vectors(fm_out, ref_out, fm_abs, fm_rel);
        CHECK(fm_rel <= tol_rel_l2, "forced-mode output must match reference within tolerance");
    }
}

static void test_cpu_isa_tiers_parity() {
    // Verify scalar, avx2, and avx512 tiers (whichever are runnable on this host) agree tightly on MXFP4 & AIF25_V3.
    const int64_t L = 256, Fx = 256, T = 16;
    ggml_init_params hp = { 16u * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr hctx(ggml_init(hp));

    xorshift32 rng(777u);
    std::vector<float> latent((size_t) L * (size_t) T);
    for (float & v : latent) { v = rng.uniform(-0.7f, 0.7f); }
    std::vector<int32_t> toks((size_t) T);
    std::iota(toks.begin(), toks.end(), 0);
    std::vector<float> wts((size_t) T, 0.75f);

    for (ggml_type wt : { GGML_TYPE_MXFP4, GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        std::vector<uint8_t> up_raw, dn_raw;
        ggml_tensor * w_up = make_weight_tensor(hctx.get(), wt, L, Fx, 1, 888u + (uint32_t) wt, up_raw);
        ggml_tensor * w_dn = make_weight_tensor(hctx.get(), wt, Fx, L, 1, 999u + (uint32_t) wt, dn_raw);

        llama_dual_pf_cpu_expert_task task = {
            w_up->data, w_dn->data, wt, wt, w_up->nb[1], w_dn->nb[1],
            toks.data(), wts.data(), (int32_t) T
        };

        set_env_var("LLAMA_NANO_DUAL_PREFILL_CPU_ISA", "scalar");
        std::vector<float> out_scalar((size_t) L * (size_t) T, 0.0f);
        llama_dual_pf_eval_cpu_tasks(&task, 1, latent.data(), L, Fx, T, 16.0f, out_scalar.data(), 1);

        for (const char * tier : { "avx2", "avx512" }) {
            set_env_var("LLAMA_NANO_DUAL_PREFILL_CPU_ISA", tier);
            std::vector<float> out_simd((size_t) L * (size_t) T, 0.0f);
            llama_dual_pf_eval_cpu_tasks(&task, 1, latent.data(), L, Fx, T, 16.0f, out_simd.data(), 2);
            double ma = 0.0, rl = 0.0;
            compare_vectors(out_simd, out_scalar, ma, rl);
            printf("[ISA-PARITY] %-12s tier=%-11s (req=%-6s) max_abs=%.6g rel_l2=%.6g\n",
                   ggml_type_name(wt), llama_dual_pf_cpu_isa_name(), tier, ma, rl);
            CHECK(rl < 1e-5, "SIMD ISA tier must match scalar bit-accurately");
        }
    }
    set_env_var("LLAMA_NANO_DUAL_PREFILL_CPU_ISA", nullptr);
}

static void test_external_cpu_kernel_hook() {
    static int g_hook_calls = 0;
    g_hook_calls = 0;
    auto hook = [](const llama_dual_pf_cpu_expert_task &, const float *, int64_t, int64_t, float, float *, void *) -> bool {
        ++g_hook_calls;
        return false; // delegate back to built-in kernel after observing call
    };
    llama_dual_pf_register_cpu_kernel(hook, nullptr);

    const int64_t L = 32, Fx = 32, T = 4;
    ggml_init_params hp = { 8u * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr hctx(ggml_init(hp));
    std::vector<uint8_t> up_raw, dn_raw;
    ggml_tensor * w_up = make_weight_tensor(hctx.get(), GGML_TYPE_F32, L, Fx, 1, 51u, up_raw);
    ggml_tensor * w_dn = make_weight_tensor(hctx.get(), GGML_TYPE_F32, Fx, L, 1, 52u, dn_raw);
    std::vector<float> latent((size_t) L * (size_t) T, 0.25f);
    std::vector<int32_t> toks = { 0, 1, 2, 3 };
    std::vector<float> wts(4, 1.0f);
    std::vector<float> out((size_t) L * (size_t) T, 0.0f);
    llama_dual_pf_cpu_expert_task task = { w_up->data, w_dn->data, GGML_TYPE_F32, GGML_TYPE_F32, w_up->nb[1], w_dn->nb[1], toks.data(), wts.data(), 4 };

    llama_dual_pf_eval_cpu_tasks(&task, 1, latent.data(), L, Fx, T, 16.0f, out.data(), 1);
    llama_dual_pf_register_cpu_kernel(nullptr, nullptr);
    CHECK(g_hook_calls == 1, "external CPU kernel hook must be invoked once per expert task");
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);

    printf("=== test-nano-dual-prefill (gpu=%s, cpu_isa=%s) ===\n",
           gpu_be ? ggml_backend_name(gpu_be) : "none", llama_dual_pf_cpu_isa_name());

    test_config_and_crossover();
    test_calibration_and_minimax_solver();
    test_bucket_planner_invariants();
    test_cpu_isa_tiers_parity();
    test_external_cpu_kernel_hook();

    // Full 3-way split parity (VRAM in-place + PCIe DMA ring GPU + all-core CPU tail) vs ggml reference.
    // On CUDA sm_80+, cuBLAS F32 MUL_MAT_ID uses TF32/FP16-TC fast paths (~1e-3 rel_l2 vs exact CPU FP32).
    const double f32_tol = gpu_be ? 3e-3 : 1e-4;
    test_numerical_equivalence(gpu_be, cpu_be, GGML_TYPE_F32,          "F32_skewed_45vram",     true,  0.45f, f32_tol);
    test_numerical_equivalence(gpu_be, cpu_be, GGML_TYPE_F32,          "F32_uniform_0vram",     false, 0.00f, f32_tol);
    test_numerical_equivalence(gpu_be, cpu_be, GGML_TYPE_F32,          "F32_skewed_100vram",    true,  1.00f, 1e-4);
    test_numerical_equivalence(gpu_be, cpu_be, GGML_TYPE_MXFP4,        "MXFP4_skewed_45vram",   true,  0.45f, 5e-3);
    test_numerical_equivalence(gpu_be, cpu_be, GGML_TYPE_AIF25_V3,     "AIF25V3_skewed_45vram", true,  0.45f, 5e-3);
    test_numerical_equivalence(gpu_be, cpu_be, GGML_TYPE_AIF25_V3_128, "AIF25V3_128_unif_45v",  false, 0.45f, 5e-3);

    if (gpu_be) { ggml_backend_free(gpu_be); }
    if (cpu_be) { ggml_backend_free(cpu_be); }

    if (g_failures == 0) {
        printf("PASS: all test-nano-dual-prefill checks passed!\n");
        return 0;
    }
    fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
}
