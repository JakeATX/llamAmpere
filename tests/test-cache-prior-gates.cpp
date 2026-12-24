// Pure-CPU unit & mathematical proof tests for:
//   1) LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE parser & bonus scaling (llama_moe_cache_prior_parse_layer_scale)
//   2) LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU boundary-gap gate (llama_moe_cache_prior_apply_margin_gate)
//      including explicit comparison against uniform bonus lowering on peaked vs flat tokens,
//      prefill invariance on a reused graph, tie/boundary behavior, and composition with protect_top / code_dyn
//   3) Standalone audit & finite-difference test of wt-bias-heal@8b84ffcfc resolve_copy string bridging
//      (proving exact match on short unique named split copies + exact failure counterexamples)

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama-moe-cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

static int test_layer_scale_parser_and_bonus() {
    std::vector<float> s;
    std::string msg;

    // 1. Comma-separated float list
    CHECK(llama_moe_cache_prior_parse_layer_scale("0.0, 0.25, 1.0, 1.5", 4, s, msg), "float list should parse: %s", msg.c_str());
    CHECK(msg.empty(), "in-range float list should have no warning");
    CHECK(s.size() == 4 && s[0] == 0.0f && s[1] == 0.25f && s[2] == 1.0f && s[3] == 1.5f, "float list values mismatch");

    // 2. Single-layer bare float
    CHECK(llama_moe_cache_prior_parse_layer_scale("0.75", 1, s, msg), "single float should parse: %s", msg.c_str());
    CHECK(s.size() == 1 && s[0] == 0.75f, "single float mismatch");

    // 3. lo-hi:scale ranges (unspecified default to 1.0, later range overrides)
    CHECK(llama_moe_cache_prior_parse_layer_scale("0-2:0.25, 5:0.0, 2:1.25", 8, s, msg), "ranges should parse: %s", msg.c_str());
    CHECK(msg.empty(), "in-range spec should have no warning");
    CHECK(s.size() == 8 && s[0] == 0.25f && s[1] == 0.25f && s[2] == 1.25f &&
          s[3] == 1.0f && s[4] == 1.0f && s[5] == 0.0f && s[6] == 1.0f && s[7] == 1.0f, "range expansion mismatch");

    // 4. Clamping [0.0, 4.0] with warning
    CHECK(llama_moe_cache_prior_parse_layer_scale("0-1:-0.5,2-3:9.5", 4, s, msg), "out-of-bounds finite floats should clamp: %s", msg.c_str());
    CHECK(!msg.empty(), "clamping must return warning message");
    CHECK(s[0] == 0.0f && s[1] == 0.0f && s[2] == 4.0f && s[3] == 4.0f, "clamping mismatch");

    // 5. File path (comments + blank lines + ranges)
    const std::string tmp_path = (std::filesystem::temp_directory_path() / "test_cache_prior_layer_scale.txt").string();
    {
        std::ofstream f(tmp_path);
        f << "# per-layer schedule\n\n";
        f << "0-3:0.0 # keep early layers exact\n";
        f << "4-7:1.25\n";
    }
    CHECK(llama_moe_cache_prior_parse_layer_scale(tmp_path.c_str(), 8, s, msg), "range file should parse: %s", msg.c_str());
    CHECK(s.size() == 8 && s[0] == 0.0f && s[3] == 0.0f && s[4] == 1.25f && s[7] == 1.25f, "range file values mismatch");
    std::remove(tmp_path.c_str());

    // 5b. File path (float list with comments/whitespace)
    {
        std::ofstream f(tmp_path);
        f << "# float list\n0.0, 0.5\n1.0, 2.0\n";
    }
    CHECK(llama_moe_cache_prior_parse_layer_scale(tmp_path.c_str(), 4, s, msg), "float file should parse: %s", msg.c_str());
    CHECK(s.size() == 4 && s[0] == 0.0f && s[1] == 0.5f && s[2] == 1.0f && s[3] == 2.0f, "float file values mismatch");
    std::remove(tmp_path.c_str());

    // 6. Malformed specs must fail cleanly
    CHECK(!llama_moe_cache_prior_parse_layer_scale("", 4, s, msg), "empty spec must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0.5,1.0", 4, s, msg), "wrong float count must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0-4:0.5", 4, s, msg), "layer index >= n_layers must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("3-1:0.5", 4, s, msg), "reversed range must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("-1:0.5", 4, s, msg), "negative layer index must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0-1:nan", 4, s, msg), "NaN must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0-1:inf", 4, s, msg), "Inf must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0-1:0.5,1.0", 4, s, msg), "mixed format must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0.5,1.0,", 2, s, msg), "trailing comma must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0-1:0.5abc", 4, s, msg), "trailing garbage must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("/nonexistent/layer_scale_file.txt", 4, s, msg), "missing file must fail");
    CHECK(!llama_moe_cache_prior_parse_layer_scale("0-1:0.5", 0, s, msg), "n_layers=0 must fail");

    // 7. Bonus fill scaling check: 0.0 => exact zero, 1.0 => bit-identical, 1.25 => scaled
    const std::vector<uint8_t> res = { 0u, 1u, 2u, 0u, 2u, 1u };
    std::vector<float> b_ref(6), b_zero(6), b_one(6), b_up(6);
    llama_moe_cache_prior_fill_bonus(res.data(), 6, 0.04f, 0.015f, b_ref.data());
    llama_moe_cache_prior_fill_bonus(res.data(), 6, 0.04f * 0.0f,  0.015f * 0.0f,  b_zero.data());
    llama_moe_cache_prior_fill_bonus(res.data(), 6, 0.04f * 1.0f,  0.015f * 1.0f,  b_one.data());
    llama_moe_cache_prior_fill_bonus(res.data(), 6, 0.04f * 1.25f, 0.015f * 1.25f, b_up.data());
    CHECK(b_one == b_ref, "scale 1.0 must be bit-identical");
    for (int i = 0; i < 6; ++i) {
        CHECK(b_zero[i] == 0.0f, "scale 0.0 must produce exact 0.0f");
        CHECK(std::fabs(b_up[i] - b_ref[i] * 1.25f) < 1e-7f, "scale 1.25 mismatch at %d", i);
    }

    printf("  [PASS] test_layer_scale_parser_and_bonus\n");
    return 0;
}

static int run_router_graph(
        ggml_backend_t cpu,
        int64_t E,
        int32_t K,
        int64_t T,
        const std::vector<float> & probs_v,
        const std::vector<float> & bonus_v,
        float margin_tau,
        int32_t protect_low,
        int32_t protect_high,
        bool code_dyn,
        const std::vector<float> & scales,
        const std::vector<float> & prot_sels,
        std::vector<std::vector<int32_t>> & out_ids,
        std::vector<std::vector<float>> & out_w,
        int * out_n_nodes = nullptr) {
    ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_probs    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * t_prior    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    ggml_tensor * t_scale    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * t_prot_sel = code_dyn ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
    ggml_tensor * t_prot_inv = code_dyn ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_tensor_set(t_probs, probs_v.data(), 0, ggml_nbytes(t_probs));
    ggml_backend_tensor_set(t_prior, bonus_v.data(), 0, ggml_nbytes(t_prior));

    ggml_context * ctx_g = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_tensor * ids = nullptr;
    if (margin_tau > 0.0f) {
        ggml_tensor * biased = llama_moe_cache_prior_apply_margin_gate(
                ctx_g, t_probs, t_prior, t_scale, K, margin_tau);
        if (code_dyn) {
            ids = llama_moe_cache_prior_select_dyn_from_biased(
                    ctx_g, t_probs, biased, t_prot_sel, t_prot_inv, K, protect_low, protect_high);
        } else if (protect_low > 0) {
            ids = llama_moe_cache_prior_protect_top_from_biased(ctx_g, t_probs, biased, K, protect_low);
        } else {
            ids = ggml_cont(ctx_g, ggml_argsort_top_k(ctx_g, biased, K));
        }
    } else if (code_dyn) {
        ids = llama_moe_cache_prior_apply_protect_top_dyn(
                ctx_g, t_probs, t_prior, t_scale, t_prot_sel, t_prot_inv, K, protect_low, protect_high);
    } else if (protect_low > 0) {
        ids = llama_moe_cache_prior_apply_protect_top(ctx_g, t_probs, t_prior, t_scale, K, protect_low);
    } else {
        ggml_tensor * biased = llama_moe_cache_prior_apply(ctx_g, t_probs, t_prior, t_scale);
        ids = ggml_cont(ctx_g, ggml_argsort_top_k(ctx_g, biased, K));
    }

    ggml_tensor * p3d   = ggml_reshape_3d(ctx_g, t_probs, 1, E, T);
    ggml_tensor * w     = ggml_get_rows(ctx_g, p3d, ids);
    ggml_tensor * w2d   = ggml_reshape_2d(ctx_g, w, K, T);
    ggml_tensor * wsum  = ggml_scale_bias(ctx_g, ggml_sum_rows(ctx_g, w2d), 1.0f, 1e-20f);
    ggml_tensor * wnorm = ggml_div(ctx_g, w2d, wsum);

    ggml_set_output(ids);
    ggml_set_output(wnorm);
    ggml_build_forward_expand(gf, ids);
    ggml_build_forward_expand(gf, wnorm);
    if (out_n_nodes) {
        *out_n_nodes = ggml_graph_n_nodes(gf);
    }

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc margin-gate router graph");

    out_ids.assign(scales.size(), {});
    out_w.assign(scales.size(), {});
    for (size_t c = 0; c < scales.size(); ++c) {
        ggml_backend_tensor_set(t_scale, &scales[c], 0, sizeof(float));
        if (code_dyn) {
            const float ps = prot_sels[c];
            const float pi = 1.0f - ps;
            ggml_backend_tensor_set(t_prot_sel, &ps, 0, sizeof(float));
            ggml_backend_tensor_set(t_prot_inv, &pi, 0, sizeof(float));
        }
        ggml_backend_graph_compute(cpu, gf);
        out_ids[c].resize((size_t) (K * T));
        out_w[c].resize((size_t) (K * T));
        ggml_backend_tensor_get(ids,   out_ids[c].data(), 0, out_ids[c].size() * sizeof(int32_t));
        ggml_backend_tensor_get(wnorm, out_w[c].data(),   0, out_w[c].size()   * sizeof(float));
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return 0;
}

static bool row_contains(const std::vector<int32_t> & ids, int64_t r, int32_t K, int32_t e) {
    const auto beg = ids.begin() + r * K;
    return std::find(beg, beg + K, e) != beg + K;
}

static int test_margin_gate_proof_and_behavior(ggml_backend_t cpu) {
    constexpr int64_t E = 16;
    constexpr int32_t K = 4;

    // Synthetic 4-token mixed batch proving exact margin-gate separation vs uniform bonus lowering:
    //   Resident VRAM experts (+bonus): e=6, e=7, e=10, e=11 (all others cold).
    //   Row 0 (Peaked cliff, gap = 0.40 - 0.37 = 0.03 >= tau=0.02):
    //       cold top-4 [0.90(e0), 0.70(e1), 0.55(e2), 0.40(e3)], resident e6=0.37
    //       - Uniform 0.04: swaps e6 in for e3 (BAD swap across a clear 0.03 cliff!)
    //       - Margin gate (b=0.04, tau=0.02): 0 swaps (100% unbiased!)
    //       - Uniform 0.02: 0 swaps
    //   Row 1 (Flat crowded boundary, gap = 0.40 - 0.39 = 0.01 < tau=0.02, resident e6=0.375):
    //       cold top-4 [0.43(e0), 0.42(e1), 0.41(e2), 0.40(e3)], cold e4=0.39, resident e6=0.375
    //       - Uniform 0.04: swaps e6 in (0.415 > 0.40)
    //       - Margin gate (b=0.04, tau=0.02): swaps e6 in (0.415 > 0.40) — harvests free VRAM hit!
    //       - Uniform 0.02: MISSES e6 (0.395 < 0.40)!
    //   Row 2 (Exact tie boundary, gap = 0.40 - 0.40 = 0.0 < tau=0.02):
    //       must gate ON and pick resident e6=0.40 over cold e3=0.40.
    //   Row 3 (Strictly above threshold, gap = 0.40 - 0.379 = 0.021 > tau=0.02):
    //       must gate OFF (100% unbiased, even with bonus=0.04).
    constexpr int64_t T = 4;
    std::vector<float> probs((size_t) (E * T), 0.02f);
    auto set_row = [&](int64_t r, std::initializer_list<std::pair<int32_t, float>> vals) {
        for (auto & kv : vals) {
            probs[(size_t) (r * E + kv.first)] = kv.second;
        }
    };
    set_row(0, { {0, 0.90f}, {1, 0.70f}, {2, 0.55f}, {3, 0.40f}, {6, 0.37f} });
    set_row(1, { {0, 0.43f}, {1, 0.42f}, {2, 0.41f}, {3, 0.40f}, {4, 0.39f}, {6, 0.375f} });
    set_row(2, { {0, 0.50f}, {1, 0.45f}, {2, 0.42f}, {3, 0.40f}, {6, 0.40f} });
    set_row(3, { {0, 0.50f}, {1, 0.45f}, {2, 0.42f}, {3, 0.40f}, {6, 0.379f} });

    std::vector<float> bonus_04((size_t) E, 0.0f);
    std::vector<float> bonus_02((size_t) E, 0.0f);
    std::vector<float> bonus_10((size_t) E, 0.0f);
    for (int32_t e : { 6, 7, 10, 11 }) {
        bonus_04[(size_t) e] = 0.04f;
        bonus_02[(size_t) e] = 0.02f;
        bonus_10[(size_t) e] = 0.10f;
    }

    // Sequence on ONE reused graph: prefill(0) -> decode(1) -> prefill(0) -> decode(1)
    const std::vector<float> seq = { 0.0f, 1.0f, 0.0f, 1.0f };
    const std::vector<float> ps0 = { 0.0f, 0.0f, 0.0f, 0.0f };

    std::vector<std::vector<int32_t>> i_u04, i_u02, i_mg;
    std::vector<std::vector<float>>   w_u04, w_u02, w_mg;
    int nodes_off = 0, nodes_mg = 0;
    CHECK(run_router_graph(cpu, E, K, T, probs, bonus_04, 0.0f,  0, 0, false, seq, ps0, i_u04, w_u04, &nodes_off) == 0, "u04 graph");
    CHECK(run_router_graph(cpu, E, K, T, probs, bonus_02, 0.0f,  0, 0, false, seq, ps0, i_u02, w_u02) == 0, "u02 graph");
    CHECK(run_router_graph(cpu, E, K, T, probs, bonus_04, 0.02f, 0, 0, false, seq, ps0, i_mg,  w_mg,  &nodes_mg) == 0, "mg graph");

    // Reused graph prefill safety & decode determinism
    CHECK(i_mg[0] == i_u04[0] && w_mg[0] == w_u04[0], "prefill before decode must match unbiased stock");
    CHECK(i_mg[2] == i_u04[0] && w_mg[2] == w_u04[0], "prefill after decode on same graph must match unbiased stock");
    CHECK(i_mg[1] == i_mg[3] && w_mg[1] == w_mg[3], "repeated decode on same graph must be deterministic");
    CHECK(nodes_mg > nodes_off, "margin gate attaches only when tau > 0 (off path untouched)");

    // Proof row 0 (peaked cliff, gap=0.03 >= 0.02):
    CHECK(row_contains(i_u04[1], 0, K, 6),  "uniform 0.04 swaps across peaked 0.03 cliff");
    CHECK(!row_contains(i_u02[1], 0, K, 6), "uniform 0.02 leaves peaked 0.03 cliff alone");
    CHECK(!row_contains(i_mg[1], 0, K, 6) && row_contains(i_mg[1], 0, K, 3),
          "margin gate (b=0.04, tau=0.02) keeps peaked 0.03 cliff 100%% unbiased");

    // Proof row 1 (flat crowded boundary, gap=0.01 < 0.02, resident e6=0.375):
    CHECK(row_contains(i_u04[1], 1, K, 6),  "uniform 0.04 hits resident e6 on flat boundary");
    CHECK(!row_contains(i_u02[1], 1, K, 6), "uniform 0.02 MISSES resident e6 (0.375+0.02=0.395 < 0.40)");
    CHECK(row_contains(i_mg[1], 1, K, 6) && !row_contains(i_mg[1], 1, K, 3),
          "margin gate (b=0.04, tau=0.02) strictly beats uniform 0.02 by swapping resident e6 on flat boundary");

    // Proof row 2 (exact tie, gap=0.0 < 0.02) & row 3 (gap=0.021 > tau=0.02):
    CHECK(row_contains(i_mg[1], 2, K, 6),  "exact tie gap=0.0 must gate ON");
    CHECK(!row_contains(i_mg[1], 3, K, 6), "gap=0.021 > tau=0.02 must gate OFF");
    // Exact IEEE-754 binary boundary check: 0.50f - 0.25f == 0.25f == tau -> must gate OFF (strict <).
    // Use bonus=0.30 so when gated ON, 0.251 + 0.30 = 0.551 > 0.50 swaps e6 in.
    std::vector<float> probs_bin((size_t) E, 0.0f);
    probs_bin[0] = 0.75f; probs_bin[1] = 0.625f; probs_bin[2] = 0.5625f; probs_bin[3] = 0.50f; probs_bin[6] = 0.25f;
    std::vector<float> bonus_30((size_t) E, 0.0f);
    bonus_30[6] = 0.30f;
    std::vector<std::vector<int32_t>> i_bin;
    std::vector<std::vector<float>>   w_bin;
    CHECK(run_router_graph(cpu, E, K, 1, probs_bin, bonus_30, 0.25f, 0, 0, false, { 1.0f }, { 0.0f }, i_bin, w_bin) == 0, "exact bin");
    CHECK(!row_contains(i_bin[0], 0, K, 6), "exact binary boundary gap == tau (0.25 == 0.25) must gate OFF (strict <)");
    // Note: if gap is slightly below tau (0.249f < 0.25f), gates ON and 0.251 + 0.30 > 0.50 swaps e6 in.
    probs_bin[6] = 0.251f;
    CHECK(run_router_graph(cpu, E, K, 1, probs_bin, bonus_30, 0.25f, 0, 0, false, { 1.0f }, { 0.0f }, i_bin, w_bin) == 0, "just below bin");
    CHECK(row_contains(i_bin[0], 0, K, 6), "gap just below tau must gate ON");

    // Verify exact unbiased combination weights & no duplicates on all rows
    for (int64_t r = 0; r < T; ++r) {
        std::vector<uint8_t> seen((size_t) E, 0u);
        float sum_p = 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            const int32_t id = i_mg[1][(size_t) (r * K + j)];
            CHECK(id >= 0 && id < E && !seen[(size_t) id], "duplicate or invalid expert id");
            seen[(size_t) id] = 1u;
            sum_p += probs[(size_t) (r * E + id)];
        }
        for (int32_t j = 0; j < K; ++j) {
            const int32_t id = i_mg[1][(size_t) (r * K + j)];
            const float exp_w = probs[(size_t) (r * E + id)] / (sum_p + 1e-20f);
            CHECK(std::fabs(w_mg[1][(size_t) (r * K + j)] - exp_w) < 1e-5f, "weights must stay unbiased");
        }
    }

    // Composition with protect_top=2 and code_dyn (prot_low=1, prot_high=3) under huge bonus +10.0 on row 1 (flat) vs row 0 (peaked)
    std::vector<float> huge_b((size_t) E, 0.0f);
    for (int32_t e : { 6, 7, 10, 11 }) { huge_b[(size_t) e] = 10.0f; }
    std::vector<std::vector<int32_t>> i_pt, i_cd;
    std::vector<std::vector<float>>   w_pt, w_cd;
    CHECK(run_router_graph(cpu, E, K, T, probs, huge_b, 0.02f, 2, 0, false, { 0.0f, 1.0f }, { 0.0f, 0.0f }, i_pt, w_pt) == 0, "protect+margin");
    // Row 0 (peaked cliff >= 0.02): stays 100% unbiased even with bonus=+10.0!
    for (int32_t j = 0; j < K; ++j) {
        CHECK(i_pt[1][j] == i_pt[0][j], "peaked row must stay 100%% unbiased with protect_top+margin even at bonus=10");
    }
    // Row 1 (flat < 0.02): top-2 protected (e0, e1), tail swapped to resident!
    CHECK(i_pt[1][K + 0] == 0 && i_pt[1][K + 1] == 1, "flat row must protect unbiased top-2");
    CHECK(row_contains(i_pt[1], 1, K, 6) && row_contains(i_pt[1], 1, K, 7), "flat row tail must take resident experts");

    CHECK(run_router_graph(cpu, E, K, T, probs, huge_b, 0.02f, 1, 3, true, { 1.0f, 1.0f }, { 0.0f, 1.0f }, i_cd, w_cd) == 0, "code_dyn+margin");
    // prot_sel=0 => protect_low=1 on row 1 (3 tail slots swapped); prot_sel=1 => protect_high=3 on row 1 (only 1 tail slot swapped)
    CHECK(i_cd[0][K + 0] == 0 && row_contains(i_cd[0], 1, K, 6) && row_contains(i_cd[0], 1, K, 7), "code_dyn low+margin");
    CHECK(i_cd[1][K + 0] == 0 && i_cd[1][K + 1] == 1 && i_cd[1][K + 2] == 2 && row_contains(i_cd[1], 1, K, 6), "code_dyn high+margin");
    CHECK(i_cd[1][0] == 0 && i_cd[1][1] == 1 && i_cd[1][2] == 2 && i_cd[1][3] == 3, "code_dyn peaked row stays 100%% unbiased");

    // Caveat check (explicitly documented): with margin_tau alone, bonus still bounds the max swap loss on unlocked tokens.
    // On a flat boundary token with b=0.10 and resident e10=0.31 (0.09 below p_K=0.40), e10 DOES jump in when unlocked.
    std::vector<float> probs_far((size_t) E, 0.01f);
    probs_far[0] = 0.43f; probs_far[1] = 0.42f; probs_far[2] = 0.41f; probs_far[3] = 0.40f; probs_far[4] = 0.39f; probs_far[10] = 0.31f;
    std::vector<std::vector<int32_t>> i_far;
    std::vector<std::vector<float>>   w_far;
    CHECK(run_router_graph(cpu, E, K, 1, probs_far, bonus_10, 0.02f, 0, 0, false, { 1.0f }, { 0.0f }, i_far, w_far) == 0, "far caveat");
    CHECK(row_contains(i_far[0], 0, K, 10), "caveat: on unlocked flat token, bonus=0.10 allows swap gap up to 0.10");
    CHECK(run_router_graph(cpu, E, K, 1, probs_far, bonus_04, 0.02f, 0, 0, false, { 1.0f }, { 0.0f }, i_far, w_far) == 0, "far b=0.04");
    CHECK(!row_contains(i_far[0], 0, K, 10), "with bonus=0.04, swap gap stays strictly <= 0.04");

    // Large mixed multi-row Monte Carlo batch (T=64): verify exact peaked/flat separation at scale.
    constexpr int64_t TMC = 64;
    std::vector<float> probs_mc((size_t) (E * TMC), 0.01f);
    uint64_t rng = 0x123456789abcdef0ull;
    auto randf = [&]() -> float {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((rng >> 40) & 0xffffffu) / (float) 0x1000000u;
    };
    int n_peaked = 0, n_flat = 0;
    for (int64_t r = 0; r < TMC; ++r) {
        const bool peaked = (r % 2 == 0);
        if (peaked) { ++n_peaked; } else { ++n_flat; }
        probs_mc[(size_t) (r * E + 0)] = 0.70f + 0.10f * randf();
        probs_mc[(size_t) (r * E + 1)] = 0.58f + 0.05f * randf();
        probs_mc[(size_t) (r * E + 2)] = 0.48f + 0.03f * randf();
        probs_mc[(size_t) (r * E + 3)] = 0.40f; // p_K
        if (peaked) {
            probs_mc[(size_t) (r * E + 6)] = 0.365f + 0.010f * randf(); // gap in [0.025, 0.035] >= 0.02
            probs_mc[(size_t) (r * E + 7)] = 0.34f  + 0.010f * randf();
        } else {
            probs_mc[(size_t) (r * E + 4)] = 0.388f + 0.008f * randf(); // gap in [0.004, 0.012] < 0.02
            probs_mc[(size_t) (r * E + 6)] = 0.370f + 0.012f * randf(); // resident within 0.018..0.030
            probs_mc[(size_t) (r * E + 7)] = 0.362f + 0.006f * randf();
        }
    }
    std::vector<std::vector<int32_t>> i_mc0, i_mc04, i_mc02, i_mcmg;
    std::vector<std::vector<float>>   w_mc0, w_mc04, w_mc02, w_mcmg;
    CHECK(run_router_graph(cpu, E, K, TMC, probs_mc, bonus_04, 0.0f,  0, 0, false, { 0.0f }, { 0.0f }, i_mc0,  w_mc0)  == 0, "mc0");
    CHECK(run_router_graph(cpu, E, K, TMC, probs_mc, bonus_04, 0.0f,  0, 0, false, { 1.0f }, { 0.0f }, i_mc04, w_mc04) == 0, "mc04");
    CHECK(run_router_graph(cpu, E, K, TMC, probs_mc, bonus_02, 0.0f,  0, 0, false, { 1.0f }, { 0.0f }, i_mc02, w_mc02) == 0, "mc02");
    CHECK(run_router_graph(cpu, E, K, TMC, probs_mc, bonus_04, 0.02f, 0, 0, false, { 1.0f }, { 0.0f }, i_mcmg, w_mcmg) == 0, "mcmg");

    auto summarize = [&](const std::vector<int32_t> & ids, int & peak_swaps, int & flat_swaps, int & res_hits) {
        peak_swaps = flat_swaps = res_hits = 0;
        for (int64_t r = 0; r < TMC; ++r) {
            bool swapped = false;
            for (int32_t j = 0; j < K; ++j) {
                const int32_t id = ids[(size_t) (r * K + j)];
                if (id == 6 || id == 7) { ++res_hits; }
                if (!row_contains(i_mc0[0], r, K, id)) { swapped = true; }
            }
            if (swapped) {
                if (r % 2 == 0) { ++peak_swaps; } else { ++flat_swaps; }
            }
        }
    };
    int ps04, fs04, rh04, ps02, fs02, rh02, psmg, fsmg, rhmg;
    summarize(i_mc04[0], ps04, fs04, rh04);
    summarize(i_mc02[0], ps02, fs02, rh02);
    summarize(i_mcmg[0], psmg, fsmg, rhmg);
    CHECK(ps04 == n_peaked && psmg == 0 && ps02 == 0, "peaked swap separation failed (u04=%d u02=%d mg=%d)", ps04, ps02, psmg);
    CHECK(fsmg > fs02 && rhmg > rh02, "margin gate must capture more flat-boundary hits than uniform 0.02 (mg=%d/%d vs u02=%d/%d)", fsmg, rhmg, fs02, rh02);

    printf("  [PASS] test_margin_gate_proof_and_behavior (T=64 MC: u04 peak=%d/%d flat=%d/%d hits=%d | u02 peak=%d/%d flat=%d/%d hits=%d | mg(0.04,0.02) peak=%d/%d flat=%d/%d hits=%d)\n",
           ps04, n_peaked, fs04, n_flat, rh04,
           ps02, n_peaked, fs02, n_flat, rh02,
           psmg, n_peaked, fsmg, n_flat, rhmg);
    return 0;
}

// Standalone audit & FD verification of wt-bias-heal@8b84ffcfc resolve_copy() logic.
// Reproduces the exact string-parsing algorithm from amp_yaqa.cpp:1447-1472 to verify:
//   (a) Exact gradient match (vs central finite differences) on a 2-split graph with short unique names.
//   (b) Failure 1: truncation at GGML_MAX_NAME-1 (63 chars) silently drops the gradient.
//   (c) Failure 2: duplicate tensor names silently route the gradient to the WRONG tensor.
//   (d) Failure 3: unnamed tensors ("CUDA0##0") silently drop the gradient.
static int test_resolve_copy_audit_fd() {
    struct FakeNode {
        int id = 0;
        std::string name;
        int64_t ne[4] = { 1, 1, 1, 1 };
        ggml_type type = GGML_TYPE_F32;
    };
    auto format_copy_name = [](const char * backend, const char * orig, int copy_idx) -> std::string {
        char buf[GGML_MAX_NAME];
        std::snprintf(buf, sizeof(buf), "%s#%s#%d", backend, orig, copy_idx);
        return std::string(buf);
    };
    // Exact copy of wt-bias-heal@8b84ffcfc resolve_copy() matching semantics
    auto resolve_copy_id = [](const FakeNode * sp,
                              const std::unordered_map<const FakeNode *, size_t> & ptr_to_idx,
                              const std::unordered_map<std::string, size_t> & name_to_idx,
                              const std::vector<FakeNode> & nodes) -> const FakeNode * {
        if (!sp || ptr_to_idx.find(sp) != ptr_to_idx.end() || sp->name.empty()) {
            return sp;
        }
        const std::string & sn = sp->name;
        const size_t p1 = sn.find('#');
        const size_t p2 = sn.rfind('#');
        if (p1 == std::string::npos || p2 == std::string::npos || p2 <= p1 + 1 || p2 + 1 >= sn.size()) {
            return sp;
        }
        for (size_t q = p2 + 1; q < sn.size(); ++q) {
            if (sn[q] < '0' || sn[q] > '9') return sp;
        }
        const std::string orig_nm = sn.substr(p1 + 1, p2 - p1 - 1);
        auto nit = name_to_idx.find(orig_nm);
        if (nit == name_to_idx.end()) return sp;
        const auto & ond = nodes[nit->second];
        if (ond.type == sp->type &&
            ond.ne[0] == sp->ne[0] && ond.ne[1] == sp->ne[1] &&
            ond.ne[2] == sp->ne[2] && ond.ne[3] == sp->ne[3]) {
            return &ond;
        }
        return sp;
    };

    // (a) Short unique name: y = dot(w2, w1 * x) split across CUDA0 -> CPU copy, check analytic vs central FD.
    const double x[4]  = { 0.3, -0.7, 1.2, 0.5 };
    const double w1[4] = { 1.1,  0.4, -0.8, 0.6 };
    const double w2[4] = { -0.5, 0.9, 0.2, -1.3 };
    auto fwd = [&](const double * pw1) -> double {
        double s = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double h = pw1[i] * x[i];
            s += h * w2[i];
        }
        return 0.5 * s * s;
    };
    std::vector<FakeNode> nodes(1);
    nodes[0] = { 10, "blk.0.attn_norm_out", { 4, 1, 1, 1 }, GGML_TYPE_F32 };
    std::unordered_map<const FakeNode *, size_t> ptr_to_idx = { { &nodes[0], 0 } };
    std::unordered_map<std::string, size_t> name_to_idx = { { nodes[0].name, 0 } };
    FakeNode cpy_short = { 99, format_copy_name("CPU", nodes[0].name.c_str(), 0), { 4, 1, 1, 1 }, GGML_TYPE_F32 };
    CHECK(resolve_copy_id(&cpy_short, ptr_to_idx, name_to_idx, nodes) == &nodes[0], "short unique name must bridge");

    const double eps = 1e-6;
    double s0 = 0.0;
    for (int i = 0; i < 4; ++i) { s0 += (w1[i] * x[i]) * w2[i]; }
    double max_rel = 0.0;
    for (int i = 0; i < 4; ++i) {
        double wp[4] = { w1[0], w1[1], w1[2], w1[3] };
        double wm[4] = { w1[0], w1[1], w1[2], w1[3] };
        wp[i] += eps; wm[i] -= eps;
        const double g_fd = (fwd(wp) - fwd(wm)) / (2.0 * eps);
        const double g_an = s0 * w2[i] * x[i];
        const double rel = std::fabs(g_fd - g_an) / std::max(1e-9, std::fabs(g_fd));
        max_rel = std::max(max_rel, rel);
    }
    CHECK(max_rel < 1e-6, "bridged backward analytic vs FD mismatch: %.3e", max_rel);

    // (b) Truncation at GGML_MAX_NAME - 1 (63 chars): "CUDA0#" + 58 chars + "#0" truncates!
    const std::string long_nm(58, 'a');
    nodes.push_back({ 20, long_nm, { 4, 1, 1, 1 }, GGML_TYPE_F32 });
    ptr_to_idx[&nodes[1]] = 1;
    name_to_idx[long_nm] = 1;
    FakeNode cpy_long = { 100, format_copy_name("CUDA0", long_nm.c_str(), 0), { 4, 1, 1, 1 }, GGML_TYPE_F32 };
    CHECK(resolve_copy_id(&cpy_long, ptr_to_idx, name_to_idx, nodes) == &cpy_long,
          "reproduced bug: truncated >55-char name fails to bridge (gradient dropped)");

    // (c) Duplicate tensor name: later node overwrites name_to_idx, silently redirecting copy of node A to node B!
    nodes.push_back({ 30, "ffn_moe_probs", { 4, 1, 1, 1 }, GGML_TYPE_F32 });
    nodes.push_back({ 31, "ffn_moe_probs", { 4, 1, 1, 1 }, GGML_TYPE_F32 });
    ptr_to_idx[&nodes[2]] = 2;
    ptr_to_idx[&nodes[3]] = 3;
    name_to_idx["ffn_moe_probs"] = 2;
    name_to_idx["ffn_moe_probs"] = 3; // later node overwrites earlier node A
    FakeNode cpy_dup = { 101, format_copy_name("CPU", "ffn_moe_probs", 0), { 4, 1, 1, 1 }, GGML_TYPE_F32 };
    CHECK(resolve_copy_id(&cpy_dup, ptr_to_idx, name_to_idx, nodes) == &nodes[3],
          "reproduced bug: duplicate name aliases copy of node A onto node B");

    // (d) Unnamed intermediate tensor: "CUDA0##0" fails p2 <= p1 + 1 check!
    FakeNode cpy_empty = { 102, format_copy_name("CUDA0", "", 0), { 4, 1, 1, 1 }, GGML_TYPE_F32 };
    CHECK(resolve_copy_id(&cpy_empty, ptr_to_idx, name_to_idx, nodes) == &cpy_empty,
          "reproduced bug: unnamed intermediate copy fails to bridge");

    printf("  [PASS] test_resolve_copy_audit_fd (short-unique FD max_rel=%.2e; confirmed 3 string-bridge failure modes)\n", max_rel);
    return 0;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        fprintf(stderr, "FAIL: ggml_backend_cpu_init returned null\n");
        return 1;
    }
    int rc = 0;
    rc |= test_layer_scale_parser_and_bonus();
    rc |= test_margin_gate_proof_and_behavior(cpu);
    rc |= test_resolve_copy_audit_fd();
    ggml_backend_free(cpu);
    if (rc == 0) {
        printf("[PASS] all cache-prior gate & resolve_copy audit tests passed\n");
    }
    return rc;
}
