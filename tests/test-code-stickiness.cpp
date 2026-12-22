// Standalone CPU unit tests for dynamic coding-mode cache-prior stickiness
// and fused moe-router-epilogue matcher/reference equivalence.
// Zero GPU required.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda/moe-router-epilogue.cuh"
#include "llama-moe-cache.h"
#include "llama-moe-cache-code-det.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL (%s:%d): " msg "\n",                      \
                         __FILE__, __LINE__, ##__VA_ARGS__);                     \
            return 1;                                                            \
        }                                                                        \
    } while (0)

// Exact host mirror of k_moe_router_epilogue's IEEE-754 order-preserving key.
static uint32_t sim_order_key(float v) {
    uint32_t u = 0;
    if (v != 0.0f) {
        std::memcpy(&u, &v, sizeof(u));
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact host mirror of k_moe_router_epilogue selection, tie-breaking, deduplication, and norm/scale.
static void sim_router_epilogue(
        const float * logits,
        const float * bias,
        const float * prior_b,
        float         p_scale,
        int           protect_r,
        int           E,
        int           K,
        int           T,
        int           ids_stride,
        bool          bias_on_logits,
        bool          with_norm,
        bool          norm_eps,
        bool          has_scale,
        float         clamp_min,
        float         clamp_max,
        float         scale_val,
        int32_t *     out_ids,
        float *       out_w) {
    for (int row = 0; row < T; ++row) {
        std::vector<float> prob(E, 0.0f), unb(E, -INFINITY), sel(E, -INFINITY);
        std::vector<uint8_t> alive(E, 1u);
        for (int e = 0; e < E; ++e) {
            const float lg = logits[row * E + e];
            const float pr = 1.0f / (1.0f + std::exp(-lg));
            prob[e] = pr;
            float sc = (bias && bias_on_logits) ? lg : pr;
            if (bias) {
                sc = sc + bias[e];
            }
            unb[e] = std::isnan(sc) ? -3.402823466e+38f : sc;
            if (prior_b) {
                const float bonus = (p_scale == 0.0f) ? 0.0f : (prior_b[e] * p_scale);
                sc = sc + bonus;
            }
            sel[e] = std::isnan(sc) ? -3.402823466e+38f : sc;
        }
        std::vector<float> w_row(K, 0.0f);
        for (int k = 0; k < K; ++k) {
            const bool use_unb = (k < protect_r);
            uint32_t best_key = 0u;
            int      best_e   = 0x7FFFFFFF;
            bool     has_any  = false;
            for (int e = 0; e < E; ++e) {
                if (!alive[e]) {
                    continue;
                }
                const float sc = use_unb ? unb[e] : sel[e];
                const uint32_t key = sim_order_key(sc);
                if (!has_any || key > best_key || (key == best_key && e < best_e)) {
                    has_any  = true;
                    best_key = key;
                    best_e   = e;
                }
            }
            alive[best_e] = 0u;
            out_ids[row * ids_stride + k] = best_e;
            w_row[k] = prob[best_e];
        }
        if (with_norm) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += w_row[k];
            }
            const float denom = norm_eps ? (sum + clamp_min) : std::min(std::max(sum, clamp_min), clamp_max);
            for (int k = 0; k < K; ++k) {
                w_row[k] /= denom;
            }
        }
        if (has_scale) {
            for (int k = 0; k < K; ++k) {
                w_row[k] *= scale_val;
            }
        }
        for (int k = 0; k < K; ++k) {
            out_w[row * K + k] = w_row[k];
        }
    }
}

static int test_token_classifier() {
    const char * code_pieces[] = {
        "{", "}", "[", "]", "(", ")", ";", "`", "```",
        "    ", "  ", "\t", "\n  ", "\n\t",
        "->", "=>", "::", ":=", "!=", "==", "<=", ">=", "&&", "||", "+=", "//", "/*", "*/", "</", "/>",
        "\":", "\": ", "\":\"", "{\"", "\"}", "\",", "[\"", "\"]",
        "snake_case", "n_expert_used", "__init__", "get_user_id", "MY_CONST",
        "camelCase", "getUserById", "parseJSON", "onClick",
        ".append", ".size", ".cpp", ".py", ".json",
        "0xFF", "0x1a2b",
        "def", " constexpr", "nullptr", "struct", "typedef", "namespace", "async", "await", "template",
        "pytest", "printf", "malloc", "lambda", "json", "assert", "enum", "impl", "function",
        "[TOOL_CALLS]", "<tool_call>",
    };
    size_t code_hits = 0;
    const size_t n_code = sizeof(code_pieces) / sizeof(code_pieces[0]);
    for (size_t i = 0; i < n_code; ++i) {
        const uint8_t f = llama_code_tok_is_code_piece(code_pieces[i]);
        if (f) {
            ++code_hits;
        } else {
            std::fprintf(stderr, "  missed code piece: '%s'\n", code_pieces[i]);
        }
    }
    CHECK(code_hits == n_code, "expected 100%% recall on strong code/JSON pieces (%zu/%zu)", code_hits, n_code);

    const char * prose_pieces[] = {
        " the", " quick", " brown", " fox", " jumps", " over", " lazy", " dog",
        " said", " morning", " London", " Alice", " The", " Hello", " world",
        " ", "\n", "\r\n", ",", ".", ". ", ", ", "!", "?", "-", "—", "'", "\"", " \"",
        "\"", ":", "Note", " time", " 12:30", " and/or", "...", "___", "_",
        " in", " for", " if", " as", " try", " new", " class", " pub", " let", " is", " or", " not",
        " define", " definitely", " interface", " afternoon", " forest", " river", " story",
        " quietly", " walked", " down", " narrow", " street", " toward", " station", " waiting",
        " train", " arrived", " minutes", " early", " everyone", " smiled", " gently",
        " Chapter", " One", " Once", " upon", " warm", " summer", " evening", " wind",
        " carried", " scent", " rain", " across", " open", " fields", " beyond", " village",
    };
    size_t prose_fp = 0;
    const size_t n_prose = sizeof(prose_pieces) / sizeof(prose_pieces[0]);
    for (size_t i = 0; i < n_prose; ++i) {
        if (llama_code_tok_is_code_piece(prose_pieces[i])) {
            ++prose_fp;
            std::fprintf(stderr, "  false positive on prose piece: '%s'\n", prose_pieces[i]);
        }
    }
    CHECK(prose_fp == 0, "expected 0 false positives on ordinary prose pieces (got %zu/%zu)", prose_fp, n_prose);

    std::printf("  [PASS] test_token_classifier (code=%zu/%zu, prose_fp=%zu/%zu)\n",
                code_hits, n_code, prose_fp, n_prose);
    return 0;
}

static int test_ema_tracker() {
    // Tiny synthetic vocab: 0..4 prose, 5..9 code.
    std::vector<uint8_t> table(10, 0u);
    for (int i = 5; i < 10; ++i) {
        table[i] = llama_code_tok_is_code_piece(i == 5 ? "{" : i == 6 ? "    " : i == 7 ? "snake_case" : i == 8 ? "\":" : ";");
        CHECK(table[i] == 1u, "synthetic code vocab entry %d must be 1", i);
    }

    llama_code_mode_config cfg;
    cfg.enabled      = true;
    cfg.protect_low  = 0;
    cfg.protect_high = 4;
    cfg.alpha_up     = 0.35f;
    cfg.decay        = 0.90f;
    cfg.enter_thresh = 0.45f;
    cfg.exit_thresh  = 0.20f;
    cfg.scale_prose  = 1.00f;
    cfg.scale_code   = 0.60f;

    llama_code_mode_tracker tr;
    tr.configure(cfg);

    // 1. Prefill returns scale=0, prot_sel=0, prot_inv=1.
    int32_t tok = 5;
    int32_t pos = 0;
    auto out = tr.update_single_seq(false, 0, &tok, &pos, 1, table);
    CHECK(out.eff_scale == 0.0f && out.prot_sel == 0.0f && out.prot_inv == 1.0f && !out.in_code,
          "prefill must yield scale=0 and low protect");

    // 2. Single stray code token in prose stays below enter_thresh (0.35 < 0.45).
    pos = 10;
    out = tr.update_single_seq(true, 0, &tok, &pos, 1, table);
    CHECK(std::fabs(out.code_score - 0.35f) < 1e-6f && !out.in_code && out.protect_top == 0,
          "single code token must not trigger coding mode (got %.4f)", out.code_score);
    CHECK(std::fabs(out.eff_scale - (1.0f + (0.6f - 1.0f) * 0.35f)) < 1e-6f,
          "eff_scale must smoothly lerp from code_score");

    // 3. Second code token attacks to 0.35 + 0.35*0.65 = 0.5775 >= 0.45 -> enters coding mode!
    pos = 11;
    out = tr.update_single_seq(true, 0, &tok, &pos, 1, table);
    const float exp_s2 = 0.35f + 0.35f * (1.0f - 0.35f);
    CHECK(std::fabs(out.code_score - exp_s2) < 1e-6f && out.in_code && out.protect_top == 4 &&
          out.prot_sel == 1.0f && out.prot_inv == 0.0f,
          "second code token must enter coding mode");

    // 4. Hysteresis band: decay smoothly through [0.20, 0.45] while STAYING in coding mode.
    int32_t prose_tok = 1;
    float s = exp_s2;
    bool stayed_in_band = false;
    int steps = 0;
    while (out.in_code && steps < 40) {
        ++pos;
        ++steps;
        s *= 0.90f;
        out = tr.update_single_seq(true, 0, &prose_tok, &pos, 1, table);
        CHECK(std::fabs(out.code_score - s) < 1e-5f, "exact exponential decay mismatch at step %d", steps);
        if (s < cfg.enter_thresh && s > cfg.exit_thresh) {
            CHECK(out.in_code, "hysteresis must keep coding mode inside (exit, enter)");
            stayed_in_band = true;
        }
    }
    CHECK(stayed_in_band && !out.in_code && out.protect_top == 0 && out.code_score <= cfg.exit_thresh,
          "must stay in band then exit cleanly to protect_low");

    // 5. Small speculative rejection (pos goes back by 3) preserves EMA; large rewind (>64) or pos==0 resets.
    pos = 100;
    for (int i = 0; i < 4; ++i) {
        int32_t p = pos + i;
        out = tr.update_single_seq(true, 0, &tok, &p, 1, table);
    }
    const float warm_score = out.code_score;
    CHECK(out.in_code && warm_score > 0.8f, "warm coding state expected");
    int32_t spec_rej_pos = 100; // rewind by 3 <= 64
    out = tr.update_single_seq(true, 0, &prose_tok, &spec_rej_pos, 1, table);
    CHECK(out.in_code && out.code_score > 0.7f, "small spec rejection must preserve state");
    int32_t big_rewind = 10; // rewind by 90 > 64
    out = tr.update_single_seq(true, 0, &prose_tok, &big_rewind, 1, table);
    CHECK(!out.in_code && out.code_score == 0.0f, "large rewind must reset EMA");

    // 6. pos == 0 resets cleanly.
    pos = 5;
    tr.update_single_seq(true, 0, &tok, &pos, 1, table);
    tr.update_single_seq(true, 0, &tok, &pos, 1, table);
    CHECK(tr.in_code_of(0), "seq 0 active before pos==0");
    int32_t p0 = 0;
    out = tr.update_single_seq(true, 0, &prose_tok, &p0, 1, table);
    CHECK(!out.in_code && out.code_score == 0.0f, "pos==0 must reset EMA");

    // 7. Prompt boundary resets touched seq only; multi-user aggregates max/OR across batch seqs.
    int32_t p50 = 50;
    tr.update_single_seq(true, 0, &tok, &p50, 1, table);
    p50 = 51;
    tr.update_single_seq(true, 0, &tok, &p50, 1, table);
    CHECK(tr.in_code_of(0), "seq 0 in code");
    out = tr.update_single_seq(true, 1, &prose_tok, &p50, 1, table);
    CHECK(!out.in_code && out.code_score == 0.0f, "seq 1 alone must stay prose");
    CHECK(tr.in_code_of(0), "seq 1 update must not clobber seq 0");

    // Mixed batch with seq 0 (code) and seq 1 (prose).
    int32_t s0 = 0, s1 = 1;
    int32_t batch_toks[2] = { tok, prose_tok };
    int32_t batch_pos[2]  = { 52, 52 };
    int32_t batch_ns[2]   = { 1, 1 };
    int32_t * batch_s[2]  = { &s0, &s1 };
    out = tr.update(true, batch_toks, batch_pos, batch_ns, batch_s, 2, table);
    CHECK(out.in_code && out.protect_top == 4 && out.code_score == tr.score_of(0),
          "multi-user batch must protect if any sequence in batch is in code");

    // Prompt batch touching seq 0 resets seq 0 and returns scale=0.
    out = tr.update_single_seq(false, 0, &prose_tok, &p50, 1, table);
    CHECK(out.eff_scale == 0.0f && !tr.in_code_of(0) && tr.score_of(0) == 0.0f,
          "prompt batch must reset touched sequence and return scale=0");

    // 8. reset_seq / reset_all.
    tr.update_single_seq(true, 2, &tok, &p50, 1, table);
    tr.update_single_seq(true, 2, &tok, &p50, 1, table);
    CHECK(tr.in_code_of(2), "seq 2 active");
    tr.reset_seq(2);
    CHECK(!tr.in_code_of(2) && tr.score_of(2) == 0.0f, "reset_seq must clear seq 2");
    tr.update_single_seq(true, 3, &tok, &p50, 1, table);
    tr.update_single_seq(true, 3, &tok, &p50, 1, table);
    tr.reset_all();
    CHECK(!tr.in_code_of(3) && tr.score_of(3) == 0.0f, "reset_all must clear all sequences");

    std::printf("  [PASS] test_ema_tracker (attack/decay/hysteresis/lerp/spec-rej/rewind/pos0/multi-user/reset)\n");
    return 0;
}

struct router_graph_bundle {
    ggml_context *        ctx_t   = nullptr;
    ggml_context *        ctx_g   = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    ggml_gallocr_t        allocr  = nullptr;
    ggml_cgraph *         gf      = nullptr;
    ggml_tensor *         logits  = nullptr;
    ggml_tensor *         bias    = nullptr;
    ggml_tensor *         prior_b = nullptr;
    ggml_tensor *         scale   = nullptr;
    ggml_tensor *         prot_s  = nullptr;
    ggml_tensor *         prot_i  = nullptr;
    ggml_tensor *         ids     = nullptr;
    ggml_tensor *         weights = nullptr;
    ggml_tensor *         ids_sink = nullptr;
    ggml_tensor *         weights_sink = nullptr;

    ~router_graph_bundle() {
        if (allocr) ggml_gallocr_free(allocr);
        if (ctx_g)  ggml_free(ctx_g);
        if (buf)    ggml_backend_buffer_free(buf);
        if (ctx_t)  ggml_free(ctx_t);
    }
};

static bool build_router_graph(
        router_graph_bundle & b,
        ggml_backend_t        cpu,
        int64_t E, int64_t K, int64_t T,
        bool has_bias, bool bias_on_logits,
        bool has_prior, bool is_dyn,
        int r_low, int r_high,
        bool with_norm, bool norm_eps,
        bool has_scale, float w_scale) {
    ggml_init_params pt = { 4 * 1024 * 1024, nullptr, true };
    ggml_init_params pg = { 8 * 1024 * 1024, nullptr, true };
    b.ctx_t = ggml_init(pt);
    b.ctx_g = ggml_init(pg);
    b.logits  = ggml_new_tensor_2d(b.ctx_t, GGML_TYPE_F32, E, T);
    b.bias    = has_bias  ? ggml_new_tensor_1d(b.ctx_t, GGML_TYPE_F32, E) : nullptr;
    b.prior_b = has_prior ? ggml_new_tensor_1d(b.ctx_t, GGML_TYPE_F32, E) : nullptr;
    b.scale   = has_prior ? ggml_new_tensor_1d(b.ctx_t, GGML_TYPE_F32, 1) : nullptr;
    b.prot_s  = is_dyn    ? ggml_new_tensor_1d(b.ctx_t, GGML_TYPE_F32, 1) : nullptr;
    b.prot_i  = is_dyn    ? ggml_new_tensor_1d(b.ctx_t, GGML_TYPE_F32, 1) : nullptr;
    b.buf = ggml_backend_alloc_ctx_tensors(b.ctx_t, cpu);

    b.gf = ggml_new_graph(b.ctx_g);
    ggml_tensor * probs = ggml_sigmoid(b.ctx_g, b.logits);
    ggml_tensor * sel   = probs;
    if (has_bias) {
        sel = ggml_add(b.ctx_g, bias_on_logits ? b.logits : probs, b.bias);
    }
    ggml_tensor * ids = nullptr;
    if (is_dyn) {
        ids = llama_moe_cache_prior_apply_protect_top_dyn(
                b.ctx_g, sel, b.prior_b, b.scale, b.prot_s, b.prot_i, (int32_t) K, r_low, r_high);
    } else if (has_prior && r_low > 0) {
        ids = llama_moe_cache_prior_apply_protect_top(
                b.ctx_g, sel, b.prior_b, b.scale, (int32_t) K, r_low);
    } else {
        if (has_prior) {
            sel = llama_moe_cache_prior_apply(b.ctx_g, sel, b.prior_b, b.scale);
        }
        ids = ggml_argsort_top_k(b.ctx_g, sel, (int) K);
    }
    ggml_tensor * probs_r = ggml_reshape_3d(b.ctx_g, probs, 1, E, T);
    ggml_tensor * weights = ggml_get_rows(b.ctx_g, probs_r, ids);
    if (with_norm) {
        weights = ggml_reshape_2d(b.ctx_g, weights, K, T);
        ggml_tensor * wsum = ggml_sum_rows(b.ctx_g, weights);
        wsum = norm_eps ? ggml_scale_bias(b.ctx_g, wsum, 1.0f, 1e-20f)
                        : ggml_clamp(b.ctx_g, wsum, 6.103515625e-5f, INFINITY);
        weights = ggml_div(b.ctx_g, weights, wsum);
        weights = ggml_reshape_3d(b.ctx_g, weights, 1, K, T);
    }
    if (has_scale) {
        weights = ggml_scale(b.ctx_g, weights, w_scale);
    }
    // Mirror real build_moe_ffn: both `weights` and `ids` are consumed downstream (mul_mat_id),
    // NOT marked OUTPUT directly (marking a VIEW/RESHAPE as OUTPUT propagates the flag onto its src).
    ggml_build_forward_expand(b.gf, weights);
    ggml_tensor * weights_sink = ggml_cont(b.ctx_g, weights);
    ggml_set_output(weights_sink);
    ggml_build_forward_expand(b.gf, weights_sink);
    ggml_tensor * ids_sink = ggml_cont(b.ctx_g, ids);
    ggml_set_output(ids_sink);
    ggml_build_forward_expand(b.gf, ids_sink);
    b.ids          = ids;
    b.weights      = weights;
    b.ids_sink     = ids_sink;
    b.weights_sink = weights_sink;

    b.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    return ggml_gallocr_alloc_graph(b.allocr, b.gf);
}

static int test_matcher_and_cpu_equivalence(ggml_backend_t cpu) {
    struct case_t {
        const char * name;
        int E, K, T;
        bool has_bias, bias_on_logits, has_prior, is_dyn;
        int r_low, r_high;
        bool with_norm, norm_eps, has_scale;
        float w_scale;
    };
    const case_t cases[] = {
        { "plain_no_prior",       16, 10, 3, true,  false, false, false, 0, 0, true,  false, true,  2.5f },
        { "plain_prior",          16, 10, 3, true,  false, true,  false, 0, 0, true,  false, true,  2.5f },
        { "static_pt2_eps",       16, 10, 5, false, false, true,  false, 2, 2, true,  true,  false, 1.0f },
        { "static_pt4_bias_lg",   16, 10, 8, true,  true,  true,  false, 4, 4, true,  false, true,  1.75f },
        { "dyn_0_4_nobias",       16, 10, 1, false, false, true,  true,  0, 4, true,  false, true,  2.0f },
        { "dyn_0_4_bias_score",   16, 10, 5, true,  false, true,  true,  0, 4, true,  false, true,  2.5f },
        { "dyn_2_4_bias_logit",   16, 10, 8, true,  true,  true,  true,  2, 4, true,  true,  true,  1.5f },
        { "dyn_1_3_nonorm",       16, 10, 4, true,  false, true,  true,  1, 3, false, false, false, 1.0f },
    };

    for (const auto & c : cases) {
        router_graph_bundle b;
        CHECK(build_router_graph(b, cpu, c.E, c.K, c.T, c.has_bias, c.bias_on_logits,
                                 c.has_prior, c.is_dyn, c.r_low, c.r_high,
                                 c.with_norm, c.norm_eps, c.has_scale, c.w_scale),
              "build_router_graph failed for %s", c.name);

        // 1. Structural matcher MUST match the entire subgraph in one shot!
        ggml_cuda_router_epilogue_match m;
        const int matched = ggml_cuda_match_router_epilogue(b.gf, 0, m);
        if (matched <= 0) {
            std::fprintf(stderr, "DEBUG nodes for %s (n=%d):\n", c.name, b.gf->n_nodes);
            for (int ni = 0; ni < b.gf->n_nodes; ++ni) {
                const ggml_tensor * nd = b.gf->nodes[ni];
                std::fprintf(stderr, "  [%d] op=%s flags=0x%x uses=%d\n",
                             ni, ggml_op_name(nd->op), nd->flags, ggml_node_get_use_count(b.gf, ni));
            }
        }
        CHECK(matched > 0, "matcher failed on %s (n_nodes=%d)", c.name, b.gf->n_nodes);
        CHECK(matched == b.gf->n_nodes - 2, "matcher did not cover full router subgraph on %s (%d vs %d)",
              c.name, matched, b.gf->n_nodes - 2);
        CHECK(m.ids == b.ids && m.weights == b.weights, "matcher outputs mismatch on %s", c.name);
        CHECK(m.protect_top_low == c.r_low && m.protect_top_high == c.r_high,
              "matcher protect_top mismatch on %s (got %d/%d, want %d/%d)",
              c.name, m.protect_top_low, m.protect_top_high, c.r_low, c.r_high);
        CHECK((m.prot_sel != nullptr) == c.is_dyn && (m.prot_inv != nullptr) == c.is_dyn,
              "matcher prot_sel/prot_inv mismatch on %s", c.name);
        CHECK((m.bias != nullptr) == c.has_bias && m.bias_on_logits == (c.has_bias && c.bias_on_logits),
              "matcher bias flags mismatch on %s", c.name);
        CHECK((m.prior_b != nullptr) == c.has_prior && (m.prior_scale != nullptr) == c.has_prior,
              "matcher prior pointers mismatch on %s", c.name);
        CHECK(m.with_norm == c.with_norm && m.norm_eps == (c.with_norm && c.norm_eps) && m.has_scale == c.has_scale,
              "matcher norm/scale flags mismatch on %s", c.name);

        // 2. Populate logits including deliberate ties, -0.0f / +0.0f, and huge bonus (+10.0) on lowest experts.
        std::vector<float> logits((size_t) c.E * c.T);
        for (int r = 0; r < c.T; ++r) {
            for (int e = 0; e < c.E; ++e) {
                if (e == 2 || e == 5) {
                    // Exact tie at 0.0f with signed zeros to test tie-breaking by lowest expert ID!
                    logits[r * c.E + e] = (e == 2) ? -0.0f : 0.0f;
                } else {
                    const int rank = (e + r * 3) % c.E;
                    const float p = 0.05f + 0.88f * ((float) (c.E - 1 - rank) / (float) (c.E - 1));
                    logits[r * c.E + e] = std::log(p / (1.0f - p));
                }
            }
        }
        std::vector<float> bias((size_t) c.E, 0.0f);
        for (int e = 0; e < c.E; ++e) {
            bias[e] = 0.01f * (float) (e % 3);
        }
        std::vector<float> prior_b((size_t) c.E, 0.0f);
        for (int e = 10; e < c.E; ++e) {
            prior_b[e] = 10.0f; // huge bonus flips top-R when unprotected
        }

        ggml_backend_tensor_set(b.logits, logits.data(), 0, ggml_nbytes(b.logits));
        if (b.bias)    ggml_backend_tensor_set(b.bias,    bias.data(),    0, ggml_nbytes(b.bias));
        if (b.prior_b) ggml_backend_tensor_set(b.prior_b, prior_b.data(), 0, ggml_nbytes(b.prior_b));

        // 3. Topology invariance + exact CPU vs kernel-sim verification across multiple runtime states on ONE graph.
        const int orig_n_nodes = b.gf->n_nodes;
        std::vector<ggml_op> orig_ops((size_t) orig_n_nodes);
        for (int i = 0; i < orig_n_nodes; ++i) orig_ops[i] = b.gf->nodes[i]->op;

        const struct step_t { float scale; float prot_sel; } steps[] = {
            { 0.0f, 0.0f }, // prefill
            { 1.0f, 0.0f }, // prose
            { 0.6f, 1.0f }, // code (gentler bias + protect_high)
            { 1.0f, 0.0f }, // back to prose
            { 1.0f, 1.0f }, // code (full bias + protect_high)
        };
        const size_t n_steps = c.is_dyn ? 5 : (c.has_prior ? 2 : 1);
        for (size_t si = 0; si < n_steps; ++si) {
            const float sc = steps[si].scale;
            const float ps = c.is_dyn ? steps[si].prot_sel : 0.0f;
            const float pi = 1.0f - ps;
            if (b.scale)  ggml_backend_tensor_set(b.scale,  &sc, 0, sizeof(float));
            if (b.prot_s) ggml_backend_tensor_set(b.prot_s, &ps, 0, sizeof(float));
            if (b.prot_i) ggml_backend_tensor_set(b.prot_i, &pi, 0, sizeof(float));

            CHECK(ggml_backend_graph_compute(cpu, b.gf) == GGML_STATUS_SUCCESS,
                  "CPU graph compute failed on %s step %zu", c.name, si);
            CHECK(b.gf->n_nodes == orig_n_nodes, "graph node count changed on %s", c.name);
            for (int i = 0; i < orig_n_nodes; ++i) {
                CHECK(b.gf->nodes[i]->op == orig_ops[i], "graph op changed on %s", c.name);
            }

            const int ids_stride = (int) (b.ids_sink->nb[1] / sizeof(int32_t));
            std::vector<int32_t> got_ids((size_t) ids_stride * c.T, -1);
            std::vector<float>   got_w((size_t) c.K * c.T, 0.0f);
            ggml_backend_tensor_get(b.ids_sink,     got_ids.data(), 0, ggml_nbytes(b.ids_sink));
            ggml_backend_tensor_get(b.weights_sink, got_w.data(),   0, ggml_nbytes(b.weights_sink));

            const int eff_r = c.is_dyn ? (ps >= 0.5f ? c.r_high : c.r_low) : c.r_low;
            std::vector<int32_t> ref_ids((size_t) ids_stride * c.T, -1);
            std::vector<float>   ref_w((size_t) c.K * c.T, 0.0f);
            sim_router_epilogue(
                    logits.data(),
                    c.has_bias ? bias.data() : nullptr,
                    c.has_prior ? prior_b.data() : nullptr,
                    sc, eff_r, c.E, c.K, c.T, ids_stride,
                    c.bias_on_logits, c.with_norm, c.norm_eps, c.has_scale,
                    c.norm_eps ? 1e-20f : 6.103515625e-5f, INFINITY,
                    c.has_scale ? c.w_scale : 1.0f,
                    ref_ids.data(), ref_w.data());

            for (int r = 0; r < c.T; ++r) {
                std::vector<uint8_t> seen(c.E, 0u);
                for (int k = 0; k < c.K; ++k) {
                    const int32_t g = got_ids[r * ids_stride + k];
                    const int32_t e = ref_ids[r * ids_stride + k];
                    CHECK(g >= 0 && g < c.E && seen[g] == 0u,
                          "duplicate or invalid id on %s step %zu row %d k %d: %d",
                          c.name, si, r, k, g);
                    seen[g] = 1u;
                    CHECK(g == e,
                          "id mismatch vs fused sim on %s step %zu row %d k %d: got %d want %d (eff_r=%d scale=%.2f)",
                          c.name, si, r, k, g, e, eff_r, sc);
                    const float dw = std::fabs(got_w[r * c.K + k] - ref_w[r * c.K + k]);
                    CHECK(dw < 1e-5f,
                          "weight mismatch on %s step %zu row %d k %d: got %.7f want %.7f",
                          c.name, si, r, k, got_w[r * c.K + k], ref_w[r * c.K + k]);
                }
            }
        }
        std::printf("  [PASS] %s (matched %d/%d nodes, %zu steps exact)\n",
                    c.name, matched, b.gf->n_nodes, n_steps);
    }

    // 4. Negative matcher tests: OUTPUT flag on intermediate, prot_sel == prot_inv.
    {
        router_graph_bundle b;
        CHECK(build_router_graph(b, cpu, 16, 10, 4, true, false, true, true, 0, 4, true, false, true, 2.5f),
              "build negative test graph");
        // Mark an intermediate node (probs = node 0) as OUTPUT -> must refuse to fuse!
        ggml_set_output(b.gf->nodes[0]);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(b.gf, 0, m) == 0,
              "matcher must reject intermediate OUTPUT node");
    }
    {
        router_graph_bundle b;
        CHECK(build_router_graph(b, cpu, 16, 10, 4, true, false, true, true, 0, 4, true, false, true, 2.5f),
              "build negative external-use graph");
        // Add an extra external consumer on `top_r_c` (intermediate node) -> must refuse to fuse!
        ggml_tensor * leaked = nullptr;
        for (int ni = 0; ni < b.gf->n_nodes; ++ni) {
            if (b.gf->nodes[ni]->op == GGML_OP_SET_ROWS) {
                leaked = b.gf->nodes[ni]->src[1]; // ggml_set_rows stores indices in src[1]
                break;
            }
        }
        CHECK(leaked != nullptr, "expected SET_ROWS index tensor");
        ggml_tensor * leak_sink = ggml_cont(b.ctx_g, leaked);
        ggml_set_output(leak_sink);
        ggml_build_forward_expand(b.gf, leak_sink);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(b.gf, 0, m) == 0,
              "matcher must reject intermediate node with external consumer");
    }
    {
        ggml_init_params pt = { 2 * 1024 * 1024, nullptr, true };
        ggml_init_params pg = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_t = ggml_init(pt);
        ggml_context * ctx_g = ggml_init(pg);
        ggml_tensor * logits  = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, 16, 2);
        ggml_tensor * prior_b = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, 16);
        ggml_tensor * scale   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, 1);
        ggml_tensor * same    = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, 1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_t, cpu);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_tensor * probs = ggml_sigmoid(ctx_g, logits);
        ggml_tensor * ids = llama_moe_cache_prior_apply_protect_top_dyn(
                ctx_g, probs, prior_b, scale, same, same, 10, 0, 4);
        ggml_tensor * w = ggml_get_rows(ctx_g, ggml_reshape_3d(ctx_g, probs, 1, 16, 2), ids);
        ggml_set_output(ids);
        ggml_set_output(w);
        ggml_build_forward_expand(gf, w);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(gf, 0, m) == 0,
              "matcher must reject aliased prot_sel == prot_inv");
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_t);
    }
    std::printf("  [PASS] negative_matcher_tests (intermediate OUTPUT, aliased prot_sel==prot_inv)\n");
    return 0;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "failed to init CPU backend\n");
        return 1;
    }
    int rc = 0;
    if (rc == 0) rc = test_token_classifier();
    if (rc == 0) rc = test_ema_tracker();
    if (rc == 0) rc = test_matcher_and_cpu_equivalence(cpu);
    ggml_backend_free(cpu);
    if (rc == 0) {
        std::printf("ALL CODE-STICKINESS TESTS PASSED\n");
    }
    return rc;
}
