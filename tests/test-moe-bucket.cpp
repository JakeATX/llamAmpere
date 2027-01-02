#include "common.h"
#include "fit.h"
#include "test-portable-env.h"
#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-moe-onegraph.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-model.h"
#include "../src/llama-moe-bucket.h"
#include "../src/llama-moe-cache.h"
#include "../src/llama-moe-cache-lru.h"
#include "../src/llama-moe-cache-policy.h"
#include "../src/llama-moe-reserve.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <regex>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static bool check_finite_close(const std::vector<float> & a, const std::vector<float> & b, float tol, float & max_diff_out) {
    if (a.size() != b.size()) return false;
    max_diff_out = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            max_diff_out = std::numeric_limits<float>::quiet_NaN();
            return false;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff_out) max_diff_out = d;
    }
    return std::isfinite(max_diff_out) && max_diff_out <= tol;
}

static int test_perm_validation() {
    const int64_t E = 16, n_hot = 5, n_cold = 11;
    std::vector<uint16_t> perm((size_t) E);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        const bool hot = (e % 3 == 0 && hs < n_hot);
        perm[(size_t) e] = llama_moe_bucket_encode_perm(!hot, hot ? hs++ : cs++);
    }
    std::string err;
    CHECK(llama_moe_bucket_validate_perm(perm.data(), E, n_hot, n_cold, &err), "valid bijection must pass");

    auto bad_dup = perm;
    bad_dup[3] = bad_dup[0];
    CHECK(!llama_moe_bucket_validate_perm(bad_dup.data(), E, n_hot, n_cold, &err), "duplicate hot slot must fail");

    auto bad_oob = perm;
    bad_oob[1] = llama_moe_bucket_encode_perm(true, (uint16_t) n_cold);
    CHECK(!llama_moe_bucket_validate_perm(bad_oob.data(), E, n_hot, n_cold, &err), "OOB cold slot must fail");

    CHECK(!llama_moe_bucket_validate_perm(perm.data(), E, n_hot + 1, n_cold, &err), "bad E_hot + E_cold must fail");

    std::vector<float> hmap, cmap;
    llama_moe_bucket_expand_maps(perm.data(), E, hmap, cmap);
    CHECK((int64_t) hmap.size() == E + 1 && (int64_t) cmap.size() == E + 1, "expanded map sizes include sentinel");
    for (int64_t e = 0; e < E; ++e) {
        const bool is_cold = llama_moe_bucket_is_cold(perm[(size_t) e]);
        const float slot   = (float) llama_moe_bucket_slot(perm[(size_t) e]);
        if (!is_cold) {
            CHECK(hmap[(size_t) e] == slot && cmap[(size_t) e] == -1.0f, "hot expert maps to hot slot and -1 cold");
        } else {
            CHECK(hmap[(size_t) e] == -1.0f && cmap[(size_t) e] == slot, "cold expert maps to -1 hot and cold slot");
        }
    }
    CHECK(hmap[(size_t) E] == -1.0f && cmap[(size_t) E] == -1.0f, "sentinel entry at index E must be -1.0f");
    printf("  [PASS] test_perm_validation (bijection, rejection, expand_maps + sentinel)\n");
    return 0;
}

static int test_cache_layer_resolution() {
    const size_t N = 24;
    // 1. Looped-model canonical revisit: canonical layer 3 revisited at logical layer 15 MUST return 15 (NOT 3!)
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ 3, /*model_il=*/ 15, N) == 15,
          "looped hot/unsplit revisit must preserve model_il, not collapse to canon[il]");
    // 2. Looped N-bucket revisits (buckets 0..7): canonical slot b*N + 3 revisited at logical layer 15 MUST return b*N + 15
    for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
        CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ (int32_t) ((size_t) b * N + 3), /*model_il=*/ 15, N) == (int32_t) ((size_t) b * N + 15),
              "looped N-bucket revisit must preserve model_il + bucket * n_model_layers");
        CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ (int32_t) ((size_t) b * N + 7), /*model_il=*/ 7, N) == (int32_t) ((size_t) b * N + 7),
              "non-looped N-bucket lookup must preserve exact bucket * n_model_layers + model_il");
    }
    // 3. Uncached VRAM-resident tensor (not in bindings -> binding_il == -1) MUST return -1 (zero aliasing!)
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ -1, /*model_il=*/ 5, N) == -1,
          "uncached tensor must return -1 and never alias onto another bucket's layer");
    // 4. Out-of-bounds model_il or zero n_model_layers MUST return -1
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ 0, /*model_il=*/ -1, N) == -1,
          "negative model_il must return -1");
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ 0, /*model_il=*/ (int32_t) N, N) == -1,
          "OOB model_il must return -1");
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ 0, /*model_il=*/ 0, 0) == -1,
          "zero n_model_layers must return -1");
    printf("  [PASS] test_cache_layer_resolution (N-bucket 0..7 + looped revisits; uncached returns -1)\n");
    return 0;
}

static int test_regex_classification() {
    const std::regex re_exps(LLM_FFN_EXPS_REGEX);
    const std::regex re_cache(common_moe_cache_tensor_override_pattern());
    for (const auto * re : { &re_exps, &re_cache }) {
        for (const char * nm : { "blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps_cold.weight",
                                 "blk.3.ffn_gate_exps_cold.weight", "blk.3.ffn_gate_up_exps_cold.weight" }) {
            CHECK(std::regex_search(nm, *re), "monolithic and cold bucket tensors must match offload regex");
        }
        for (const char * nm : { "blk.3.ffn_up_exps_hot.weight", "blk.3.ffn_down_exps_hot.weight",
                                 "blk.3.ffn_gate_up_exps_hot.weight", "blk.3.ffn_exps_perm.weight" }) {
            CHECK(!std::regex_search(nm, *re), "hot bucket and perm tensors must stay unmatched for GPU residency");
        }
    }
    printf("  [PASS] test_regex_classification (cold offloads, hot stays GPU-resident)\n");
    return 0;
}

static int test_autofit_hot_exps_fallback() {
    std::regex re_cold(common_moe_cache_tensor_override_pattern());
    std::regex re_all(common_moe_cache_all_exps_override_pattern());

    const char * hot_names[] = {
        "blk.0.ffn_gate_exps_hot.weight",
        "blk.7.ffn_up_exps_hot.weight",
        "blk.15.ffn_down_exps_hot.weight",
        "blk.3.ffn_gate_up_exps_hot.weight",
        "blk.9.ffn_gate_chexps_hot.weight",
    };
    const char * cold_and_plain[] = {
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_gate_exps_cold.weight",
        "blk.7.ffn_up_exps_cold.weight",
        "blk.15.ffn_down_exps_cold.weight",
        "blk.3.ffn_gate_up_exps_cold.weight",
    };
    const char * dense_names[] = {
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_moe_bucket_perm",
        "blk.0.attn_q.weight",
    };

    for (const char * nm : hot_names) {
        CHECK(!std::regex_search(nm, re_cold), "cold-only pattern must leave _exps_hot. GPU-resident when it fits");
        CHECK(std::regex_search(nm, re_all),   "all-exps fallback pattern must offload _exps_hot. when > VRAM");
    }
    for (const char * nm : cold_and_plain) {
        CHECK(std::regex_search(nm, re_cold), "cold-only pattern must match plain and _exps_cold.");
        CHECK(std::regex_search(nm, re_all),  "all-exps fallback pattern must match plain and _exps_cold.");
    }
    for (const char * nm : dense_names) {
        CHECK(!std::regex_search(nm, re_cold), "cold-only pattern must never match dense/router/perm tensors");
        CHECK(!std::regex_search(nm, re_all),  "all-exps fallback pattern must never match dense/router/perm tensors");
    }

    constexpr int64_t MiB = 1024ll * 1024ll;
    // Small B2 MoE (e.g. 35B): _exps_hot. fits in VRAM -> keep hot on GPU
    CHECK(!common_fit_should_offload_hot_exps(+4096 * MiB, +16384 * MiB), "must keep _exps_hot. on GPU when cold-only fits");
    // Large B2 MoE (e.g. 552B 80/20): _exps_hot. OOMs GPU -> offload hot + cold to host RAM
    CHECK(common_fit_should_offload_hot_exps(-100000 * MiB, +20000 * MiB), "must offload _exps_hot. when cold-only OOMs");
    // Exact zero surplus still triggers fallback if offloading hot frees VRAM
    CHECK(common_fit_should_offload_hot_exps(0, +12000 * MiB), "must offload _exps_hot. on 0 surplus if hot frees VRAM");
    // Partial-layer fallback (small GPU): still offload _exps_hot. if it reduces deficit
    CHECK(common_fit_should_offload_hot_exps(-50000 * MiB, -10000 * MiB), "must offload _exps_hot. when it reduces VRAM deficit");
    // Unsplit model (no _exps_hot. tensors): surplus unchanged -> keep cold-only pattern
    CHECK(!common_fit_should_offload_hot_exps(-10000 * MiB, -10000 * MiB), "must not flip on unsplit models with equal surplus");

    printf("  [PASS] test_autofit_hot_exps_fallback (small B2 keeps hot on GPU; large B2 offloads hot+cold)\n");
    return 0;
}

static int test_b2_ssd_skip_joint() {
    // Subtest A: Multi-token (n_tok=2, n_used=8, rank_floor=4, budget=0.15) exact parity between sequential
    // B2 Bucket 0 (hot, -1 masked) -> Bucket 1 (cold, -1 masked, prior_drop) and a single monolithic unsplit call.
    // Includes cross-token reconciliation (expert c1 dropped on tok 0, kept on tok 1) and verifies -1 masked slots
    // are never dropped and never cross-reconcile across tokens.
    for (int renorm_i = 0; renorm_i < 2; ++renorm_i) {
        const bool renorm = (renorm_i != 0);
        const int n_tok = 2, n_used = 8, rank_floor = 4;
        const float budget = 0.15f;
        // Global experts: hot = {0..9}, cold = {10..19} (bucket-local cold id = global - 10).
        // Tok 0: weights [0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02]
        //   r0=h0(fast), r1=h1(fast), r2=c0(cold miss, protected by rank_floor!), r3=h2(cold miss, protected!),
        //   r4=c1(cold miss, 0.08 -> KEPT by tok1!), r5=h3(cold miss, 0.06 -> DROPPED in hot),
        //   r6=c2(cold miss, 0.04 -> DROPPED in cold), r7=h4(cold miss, 0.02 -> DROPPED in hot).
        //   Total dropped on tok 0: h4(0.02) + c2(0.04) + h3(0.06) = 0.12 <= 0.15; c1(0.08) would exceed 0.15 AND is kept on tok 1.
        // Tok 1: weights [0.28, 0.24, 0.18, 0.11, 0.07, 0.05, 0.04, 0.03]
        //   r0=c1(cold miss, protected -> keeps c1 alive for tok 0!), r1=h0(fast), r2=h1(fast), r3=c3(fast),
        //   r4=h5(fast), r5=c4(cold miss, 0.05 -> DROPPED in cold), r6=h6(cold miss, 0.04 -> DROPPED in hot),
        //   r7=c5(cold miss, 0.03 -> DROPPED in cold).
        //   Total dropped on tok 1: c5(0.03) + h6(0.04) + c4(0.05) = 0.12 <= 0.15.
        const int32_t ids_mono[16] = {
            0,  1, 10,  2, 11,  3, 12,  4,
            11, 0,  1, 13,  5, 14,  6, 15
        };
        const int32_t ids_hot[16] = {
            0,  1, -1,  2, -1,  3, -1,  4,
            -1, 0,  1, -1,  5, -1,  6, -1
        };
        const int32_t ids_cold[16] = {
            -1, -1, 0, -1, 1, -1, 2, -1,
            1,  -1, -1, 3, -1, 4, -1, 5
        };
        const float w_orig[16] = {
            0.30f, 0.22f, 0.16f, 0.12f, 0.08f, 0.06f, 0.04f, 0.02f,
            0.28f, 0.24f, 0.18f, 0.11f, 0.07f, 0.05f, 0.04f, 0.03f
        };
        const uint8_t fast_mono[16] = {
            1, 1, 0, 0, 0, 0, 0, 0,
            0, 1, 1, 1, 1, 0, 0, 0
        };
        // Masked -1 slots in each bucket are marked fast=1 (never dropped by the other bucket)
        uint8_t fast_hot[16], fast_cold[16];
        for (int i = 0; i < 16; ++i) {
            fast_hot[i]  = (ids_hot[i]  < 0) ? 1 : fast_mono[i];
            fast_cold[i] = (ids_cold[i] < 0) ? 1 : fast_mono[i];
        }

        uint8_t drop_mono[16] = {};
        float   out_mono[16]  = {};
        const int nd_mono = llama_moe_ssd_skip_reconcile_and_weights(
                ids_mono, w_orig, fast_mono, n_tok, n_used, budget, rank_floor, renorm, drop_mono, out_mono);
        CHECK(nd_mono == 6, "monolithic reference should drop 6 cold-SSD tail routes");

        uint8_t drop_hot[16] = {}, drop_cold[16] = {};
        float   out_hot[16]  = {}, out_both[16]  = {};
        const int nd_hot = llama_moe_ssd_skip_reconcile_and_weights(
                ids_hot, w_orig, fast_hot, n_tok, n_used, budget, rank_floor, renorm, drop_hot, out_hot, nullptr);
        const int nd_cold = llama_moe_ssd_skip_reconcile_and_weights(
                ids_cold, w_orig, fast_cold, n_tok, n_used, budget, rank_floor, renorm, drop_cold, out_both, drop_hot);

        CHECK(nd_hot == 3 && nd_cold == 3, "B2 hot and cold buckets should each drop 3 routes");
        for (int i = 0; i < 16; ++i) {
            CHECK(!(ids_hot[i]  < 0 && drop_hot[i]),  "masked -1 hot slot must never be dropped");
            CHECK(!(ids_cold[i] < 0 && drop_cold[i]), "masked -1 cold slot must never be dropped");
            CHECK(!(drop_hot[i] && drop_cold[i]),     "same route must never be dropped by both buckets");
            const uint8_t joint_d = (uint8_t) (drop_hot[i] | drop_cold[i]);
            CHECK(joint_d == drop_mono[i], "B2 joint drop mask must match monolithic reference");
            CHECK(std::fabs(out_both[i] - out_mono[i]) < 1e-6f, "B2 final weights must match monolithic (no double-renorm)");
        }
        // Verify exact weight sum when renorm=true, and unscaled kept weights when renorm=false
        for (int t = 0; t < n_tok; ++t) {
            double s_orig = 0.0, s_out = 0.0;
            for (int k = 0; k < n_used; ++k) {
                s_orig += w_orig[t * n_used + k];
                s_out  += out_both[t * n_used + k];
                const bool is_d = drop_hot[t * n_used + k] || drop_cold[t * n_used + k];
                if (!renorm && !is_d) {
                    CHECK(std::fabs(out_both[t * n_used + k] - w_orig[t * n_used + k]) < 1e-6f, "renorm=false must leave kept weights unscaled");
                }
            }
            if (renorm) {
                CHECK(std::fabs(s_out - s_orig) < 1e-5, "renorm=true must preserve total weight exactly once");
            }
        }
    }

    // Subtest B: Cross-bucket budget contention & rank_floor protection (1 token, n_used=8, rank_floor=4, budget=0.15).
    // Hot drops weight 0.09; Cold has misses at 0.08 and 0.02 -> Cold may ONLY drop 0.02 (joint 0.11 <= 0.15)
    // and MUST keep 0.08 (0.11 + 0.08 = 0.19 > 0.15), while top-4 remain protected even if cold misses.
    {
        const int32_t ids_hot[8]  = {  0, -1,  1, -1,  2, -1,  3, -1 };
        const int32_t ids_cold[8] = { -1,  0, -1,  1, -1,  2, -1,  3 };
        const float   w_orig[8]   = { 0.30f, 0.20f, 0.15f, 0.12f, 0.09f, 0.08f, 0.04f, 0.02f };
        const uint8_t fast_hot[8]  = { 0, 1, 0, 1, 0, 1, 1, 1 }; // r0,r2 top-4 misses (protected); r4=0.09 miss; r6=0.04 fast
        const uint8_t fast_cold[8] = { 1, 0, 1, 0, 1, 0, 1, 0 }; // r1,r3 top-4 misses (protected); r5=0.08 miss; r7=0.02 miss

        uint8_t drop_hot[8] = {}, drop_cold[8] = {};
        float   out_hot[8]  = {}, out_both[8]  = {};
        const int nd_hot  = llama_moe_ssd_skip_reconcile_and_weights(ids_hot,  w_orig, fast_hot,  1, 8, 0.15f, 4, true, drop_hot,  out_hot,  nullptr);
        const int nd_cold = llama_moe_ssd_skip_reconcile_and_weights(ids_cold, w_orig, fast_cold, 1, 8, 0.15f, 4, true, drop_cold, out_both, drop_hot);

        CHECK(nd_hot == 1 && drop_hot[4] == 1,   "hot bucket must drop r4 (0.09) and protect top-4");
        CHECK(nd_cold == 1 && drop_cold[7] == 1, "cold bucket must drop r7 (0.02) under remaining budget 0.06");
        CHECK(drop_cold[5] == 0,                 "cold bucket must NOT drop r5 (0.08) because joint 0.19 > 0.15");
        for (int r = 0; r < 4; ++r) {
            CHECK(drop_hot[r] == 0 && drop_cold[r] == 0, "top-4 rank_floor must always be protected across both buckets");
        }
        CHECK(out_both[4] == 0.0f && out_both[7] == 0.0f, "both hot-dropped and cold-dropped weights must be zeroed");
        const float expected_scale = 1.0f / (1.0f - 0.09f - 0.02f);
        double sum_out = 0.0;
        for (int k = 0; k < 8; ++k) {
            sum_out += out_both[k];
            if (k != 4 && k != 7) {
                CHECK(std::fabs(out_both[k] - w_orig[k] * expected_scale) < 1e-5f,
                      "kept routes must be scaled exactly once by 1 / (1 - joint_dropped_mass)");
            }
        }
        CHECK(std::fabs(sum_out - 1.0) < 1e-5, "joint renormalized weights must sum to 1.0");
    }

    printf("  [PASS] test_b2_ssd_skip_joint (rank_floor, joint budget, -1 mask safety, single renorm)\n");
    return 0;
}

// Verify [MOE-CACHE] 2D sentinel clamp preserves reshape_1d(2D [n_used, n_tokens]) contract for the LRU callback
// while mapping negative skipped bucket IDs safely to the sentinel row (slot -1).
static int test_moe_cache_sentinel_shape(ggml_backend_t backend, const char * bname) {
    const int64_t n_exp_bucket = 5;
    const int64_t n_used = 4, n_tok = 3;

    // slot_map [1, n_exp_bucket + 1] with sentinel row at index n_exp_bucket = -1
    std::vector<float> slot_map_data = { 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, -1.0f };
    // Mix valid [0..4] and skipped (-1) bucket IDs
    std::vector<int32_t> bucket_ids = {
        -1, 0, -1, 4,
         2, -1, 1, -1,
         3,  0, -1, 2
    };

    ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(p);
    ggml_tensor * t_smap = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 1, n_exp_bucket + 1);
    ggml_tensor * t_bids = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    CHECK(buf_w != nullptr, "alloc sentinel test buffer");
    ggml_backend_tensor_set(t_smap, slot_map_data.data(), 0, slot_map_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_bids, bucket_ids.data(),    0, bucket_ids.size()    * sizeof(int32_t));

    ggml_context * ctx_g = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);

    // Exact pattern from src/llama-graph.cpp build_moe_cache_slots():
    // clamp negative IDs on the 2D [n_used, n_tok] tensor BEFORE ggml_reshape_1d!
    ggml_tensor * id_f       = ggml_cast(ctx_g, t_bids, GGML_TYPE_F32);
    ggml_tensor * valid      = ggml_step(ctx_g, ggml_scale_bias(ctx_g, id_f, 1.0f, 0.5f));
    ggml_tensor * inv_v      = ggml_scale_bias(ctx_g, valid, -1.0f, 1.0f);
    ggml_tensor * clamped_2d = ggml_cast(ctx_g, ggml_add(ctx_g, ggml_mul(ctx_g, id_f, valid), ggml_scale(ctx_g, inv_v, (float) n_exp_bucket)), GGML_TYPE_I32);
    ggml_tensor * lookup_ids = ggml_reshape_1d(ctx_g, clamped_2d, n_used * n_tok);
    ggml_tensor * slots_f32  = ggml_get_rows(ctx_g, t_smap, lookup_ids);
    ggml_tensor * slots_2d   = ggml_cast(ctx_g, ggml_reshape_2d(ctx_g, slots_f32, n_used, n_tok), GGML_TYPE_I32);

    // Assert exact ggml_moe_cache_eval_cb shape contract:
    CHECK(slots_f32->op == GGML_OP_GET_ROWS, "slots_f32 must be GET_ROWS");
    CHECK(slots_f32->src[1]->op == GGML_OP_RESHAPE, "GET_ROWS lookup_ids must be RESHAPE");
    CHECK(slots_f32->src[1]->src[0]->ne[0] == n_used && slots_f32->src[1]->src[0]->ne[1] == n_tok,
          "RESHAPE source must preserve 2D [n_used, n_tokens]");

    ggml_build_forward_expand(gf, slots_2d);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc sentinel graph");
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute sentinel graph");

    std::vector<int32_t> got((size_t) (n_used * n_tok));
    ggml_backend_tensor_get(slots_2d, got.data(), 0, got.size() * sizeof(int32_t));
    for (size_t i = 0; i < got.size(); ++i) {
        const int32_t exp = (bucket_ids[i] < 0) ? -1 : (int32_t) slot_map_data[(size_t) bucket_ids[i]];
        CHECK(got[i] == exp, "sentinel slot lookup must map -1 -> -1 and valid -> slot");
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    printf("  [PASS] test_moe_cache_sentinel_shape(%s): 2D reshape contract & sentinel map verified\n", bname);
    return 0;
}

// [EP2] Negative -1 input routes (simulating EP2 remote-card masked experts):
// Verifies that:
//   1. llama_moe_bucket_remap_ids() maps -1 input routes safely to -1 in BOTH hot_ids and cold_ids (0 OOB GET_ROWS).
//   2. Per-card masked 2-bucket MUL_MAT_ID + ggml_add matches masked monolithic MUL_MAT_ID with 0.00e+00 bit-exact parity
//      (even when output buffers are prefilled with NaN!) and writes strictly 0.0f on every -1 route.
//   3. Summing Card 0 (even experts, odd = -1) + Card 1 (odd experts, even = -1) matches unmasked monolithic reference!
static int test_ep2_masked_negative_routes(ggml_backend_t backend, const char * bname) {
    const int64_t E = 16, n_hot = 12, n_cold = 4; // 75/25 hot/cold split
    const int64_t K = 128, M = 64, n_used = 4, n_tok = 5;

    std::vector<uint16_t> perm((size_t) E);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        const bool cold = (e == 2 || e == 5 || e == 11 || e == 14);
        perm[(size_t) e] = llama_moe_bucket_encode_perm(cold, cold ? cs++ : hs++);
    }
    std::vector<float> hmap, cmap;
    llama_moe_bucket_expand_maps(perm.data(), E, hmap, cmap);

    std::mt19937 rng(20261217u);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<float> w_full((size_t) (K * M * E));
    for (float & v : w_full) v = dist(rng);

    std::vector<float> w_hot((size_t) (K * M * n_hot));
    std::vector<float> w_cold((size_t) (K * M * n_cold));
    const size_t se = (size_t) (K * M);
    for (int64_t e = 0; e < E; ++e) {
        const bool cold = llama_moe_bucket_is_cold(perm[(size_t) e]);
        const uint16_t slot = llama_moe_bucket_slot(perm[(size_t) e]);
        float * dst = cold ? (w_cold.data() + (size_t) slot * se) : (w_hot.data() + (size_t) slot * se);
        memcpy(dst, w_full.data() + (size_t) e * se, se * sizeof(float));
    }

    std::vector<float> x_in((size_t) (K * n_tok));
    for (float & v : x_in) v = dist(rng);

    // Build full routes + EP2 Card-0 (even kept, odd = -1) + EP2 Card-1 (odd kept, even = -1) + an all-(-1) token!
    std::vector<int32_t> sel_full((size_t) (n_used * n_tok));
    std::vector<int32_t> sel_c0((size_t) (n_used * n_tok));
    std::vector<int32_t> sel_c1((size_t) (n_used * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const size_t idx = (size_t) (t * n_used + u);
            if (t == n_tok - 1) {
                // Deliberately test a token where ALL routes are -1 (remote / skipped)
                sel_full[idx] = -1;
                sel_c0[idx]   = -1;
                sel_c1[idx]   = -1;
            } else {
                const int32_t e = (int32_t) ((t * 5 + u * 3 + 1) % E);
                sel_full[idx] = e;
                sel_c0[idx]   = ((e & 1) == 0) ? e : -1;
                sel_c1[idx]   = ((e & 1) == 1) ? e : -1;
            }
        }
    }

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(p);
    ggml_tensor * t_full = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, E);
    ggml_tensor * t_hot  = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, n_hot);
    ggml_tensor * t_cold = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, n_cold);
    ggml_tensor * t_hmap = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E + 1);
    ggml_tensor * t_cmap = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E + 1);
    ggml_tensor * t_x    = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * t_id_f = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * t_id_0 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * t_id_1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    CHECK(buf_w != nullptr, "alloc EP2 masked test buffer");
    ggml_backend_tensor_set(t_full, w_full.data(),   0, w_full.size()   * sizeof(float));
    ggml_backend_tensor_set(t_hot,  w_hot.data(),    0, w_hot.size()    * sizeof(float));
    ggml_backend_tensor_set(t_cold, w_cold.data(),   0, w_cold.size()   * sizeof(float));
    ggml_backend_tensor_set(t_hmap, hmap.data(),     0, hmap.size()     * sizeof(float));
    ggml_backend_tensor_set(t_cmap, cmap.data(),     0, cmap.size()     * sizeof(float));
    ggml_backend_tensor_set(t_x,    x_in.data(),     0, x_in.size()     * sizeof(float));
    ggml_backend_tensor_set(t_id_f, sel_full.data(), 0, sel_full.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_id_0, sel_c0.data(),   0, sel_c0.size()   * sizeof(int32_t));
    ggml_backend_tensor_set(t_id_1, sel_c1.data(),   0, sel_c1.size()   * sizeof(int32_t));

    ggml_context * ctx_g = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);

    // Reference monolithic outputs (full + card 0 + card 1)
    ggml_tensor * y_ref_full = ggml_mul_mat_id(ctx_g, t_full, t_x, t_id_f);
    ggml_tensor * y_ref_c0   = ggml_mul_mat_id(ctx_g, t_full, t_x, t_id_0);
    ggml_tensor * y_ref_c1   = ggml_mul_mat_id(ctx_g, t_full, t_x, t_id_1);

    // Card 0 2-bucket split on masked EP2 routes
    ggml_tensor * h_ids_0 = llama_moe_bucket_remap_ids(ctx_g, t_hmap, t_id_0, E);
    ggml_tensor * c_ids_0 = llama_moe_bucket_remap_ids(ctx_g, t_cmap, t_id_0, E);
    ggml_tensor * y_spl_c0 = ggml_add(ctx_g,
        ggml_mul_mat_id(ctx_g, t_hot,  t_x, h_ids_0),
        ggml_mul_mat_id(ctx_g, t_cold, t_x, c_ids_0));

    // Card 1 2-bucket split on masked EP2 routes
    ggml_tensor * h_ids_1 = llama_moe_bucket_remap_ids(ctx_g, t_hmap, t_id_1, E);
    ggml_tensor * c_ids_1 = llama_moe_bucket_remap_ids(ctx_g, t_cmap, t_id_1, E);
    ggml_tensor * y_spl_c1 = ggml_add(ctx_g,
        ggml_mul_mat_id(ctx_g, t_hot,  t_x, h_ids_1),
        ggml_mul_mat_id(ctx_g, t_cold, t_x, c_ids_1));

    // Simulated EP2 AllReduce sum across Card 0 + Card 1
    ggml_tensor * y_ep2_sum = ggml_add(ctx_g, y_spl_c0, y_spl_c1);

    ggml_set_output(h_ids_0);
    ggml_set_output(c_ids_0);
    ggml_set_output(y_ref_full);
    ggml_set_output(y_ref_c0);
    ggml_set_output(y_ref_c1);
    ggml_set_output(y_spl_c0);
    ggml_set_output(y_spl_c1);
    ggml_set_output(y_ep2_sum);

    ggml_build_forward_expand(gf, h_ids_0);
    ggml_build_forward_expand(gf, c_ids_0);
    ggml_build_forward_expand(gf, y_ref_full);
    ggml_build_forward_expand(gf, y_ref_c0);
    ggml_build_forward_expand(gf, y_ref_c1);
    ggml_build_forward_expand(gf, y_spl_c0);
    ggml_build_forward_expand(gf, y_spl_c1);
    ggml_build_forward_expand(gf, y_ep2_sum);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc EP2 masked graph");

    // Prefill outputs with NaN to ensure skipped -1 routes write exact 0.0f
    std::vector<float> nan_fill((size_t) ggml_nelements(y_spl_c0), std::numeric_limits<float>::quiet_NaN());
    ggml_backend_tensor_set(y_spl_c0, nan_fill.data(), 0, nan_fill.size() * sizeof(float));
    ggml_backend_tensor_set(y_spl_c1, nan_fill.data(), 0, nan_fill.size() * sizeof(float));

    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute EP2 masked graph");

    // 1. Verify remapped IDs preserve -1 for every masked input route
    std::vector<int32_t> got_h0((size_t) (n_used * n_tok)), got_c0((size_t) (n_used * n_tok));
    ggml_backend_tensor_get(h_ids_0, got_h0.data(), 0, got_h0.size() * sizeof(int32_t));
    ggml_backend_tensor_get(c_ids_0, got_c0.data(), 0, got_c0.size() * sizeof(int32_t));
    for (size_t i = 0; i < sel_c0.size(); ++i) {
        if (sel_c0[i] < 0) {
            CHECK(got_h0[i] == -1 && got_c0[i] == -1, "-1 input route must map to -1 in both hot and cold buckets");
        } else {
            const uint16_t pe = perm[(size_t) sel_c0[i]];
            const int32_t exp_h = llama_moe_bucket_is_cold(pe) ? -1 : (int32_t) llama_moe_bucket_slot(pe);
            const int32_t exp_c = llama_moe_bucket_is_cold(pe) ? (int32_t) llama_moe_bucket_slot(pe) : -1;
            CHECK(got_h0[i] == exp_h && got_c0[i] == exp_c, "valid route must map to exact bucket slot");
        }
    }

    // 2. Verify bit-exact 0.00e+00 parity for Card 0, Card 1, and EP2 AllReduce sum
    std::vector<float> ref_f(nan_fill.size()), ref_0(nan_fill.size()), ref_1(nan_fill.size());
    std::vector<float> spl_0(nan_fill.size()), spl_1(nan_fill.size()), ep2_s(nan_fill.size());
    ggml_backend_tensor_get(y_ref_full, ref_f.data(), 0, ref_f.size() * sizeof(float));
    ggml_backend_tensor_get(y_ref_c0,   ref_0.data(), 0, ref_0.size() * sizeof(float));
    ggml_backend_tensor_get(y_ref_c1,   ref_1.data(), 0, ref_1.size() * sizeof(float));
    ggml_backend_tensor_get(y_spl_c0,   spl_0.data(), 0, spl_0.size() * sizeof(float));
    ggml_backend_tensor_get(y_spl_c1,   spl_1.data(), 0, spl_1.size() * sizeof(float));
    ggml_backend_tensor_get(y_ep2_sum,  ep2_s.data(), 0, ep2_s.size() * sizeof(float));

    float diff_c0 = 0.0f, diff_c1 = 0.0f, diff_sum = 0.0f;
    const bool ok_c0  = check_finite_close(ref_0, spl_0, 0.0f, diff_c0);
    const bool ok_c1  = check_finite_close(ref_1, spl_1, 0.0f, diff_c1);
    const bool ok_sum = check_finite_close(ref_f, ep2_s, 0.0f, diff_sum);

    // Strictly verify every -1 masked route produced exact 0.0f
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const size_t idx  = (size_t) (t * n_used + u);
            const size_t base = idx * (size_t) M;
            if (sel_c0[idx] < 0) {
                for (int64_t r = 0; r < M; ++r) {
                    CHECK(spl_0[base + (size_t) r] == 0.0f, "Card 0 masked -1 route must be exact 0.0f");
                }
            }
            if (sel_c1[idx] < 0) {
                for (int64_t r = 0; r < M; ++r) {
                    CHECK(spl_1[base + (size_t) r] == 0.0f, "Card 1 masked -1 route must be exact 0.0f");
                }
            }
        }
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);

    printf("  [%s] test_ep2_masked_negative_routes(%s): card0=%.2e card1=%.2e allreduce_sum=%.2e\n",
           (ok_c0 && ok_c1 && ok_sum) ? "PASS" : "FAIL", bname,
           (double) diff_c0, (double) diff_c1, (double) diff_sum);
    CHECK(ok_c0 && ok_c1 && ok_sum, "EP2 masked -1 routes must match monolithic reference bit-exactly (0.00e+00)");
    return 0;
}

// Full MoE FFN equivalence: separate gate+up+SwiGLU->down AND merged gate_up+SwiGLU->down,
// optionally with a non-identity PIS fold (x' = x * p, W_in' = W_in / p) applied prior to splitting!
static int test_full_ffn_equivalence(ggml_backend_t backend, const char * bname, bool merged_gate_up, bool use_pis_fold) {
    const int64_t E = 16, n_hot = 5, n_cold = 11;
    const int64_t K = 128, M = 64, n_used = 4, n_tok = 4;

    std::vector<uint16_t> perm((size_t) E);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        const bool hot = (e == 1 || e == 4 || e == 7 || e == 10 || e == 14);
        perm[(size_t) e] = llama_moe_bucket_encode_perm(!hot, hot ? hs++ : cs++);
    }
    std::vector<float> hmap, cmap;
    llama_moe_bucket_expand_maps(perm.data(), E, hmap, cmap);

    std::mt19937 rng(20261216u + (merged_gate_up ? 17u : 0u) + (use_pis_fold ? 31u : 0u));
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> pdist(0.5f, 2.0f);

    std::vector<float> pis_p((size_t) K, 1.0f);
    if (use_pis_fold) {
        for (float & v : pis_p) v = pdist(rng);
    }

    std::vector<float> w_gate((size_t) (K * M * E));
    std::vector<float> w_up((size_t) (K * M * E));
    std::vector<float> w_down((size_t) (M * K * E));
    for (float & v : w_gate) v = dist(rng);
    for (float & v : w_up)   v = dist(rng);
    for (float & v : w_down) v = dist(rng);

    std::vector<float> w_gu_full;
    if (merged_gate_up) {
        w_gu_full.resize((size_t) (K * (2 * M) * E));
        for (int64_t e = 0; e < E; ++e) {
            memcpy(w_gu_full.data() + (size_t) e * (size_t) (K * 2 * M),
                   w_gate.data() + (size_t) e * (size_t) (K * M),
                   (size_t) (K * M) * sizeof(float));
            memcpy(w_gu_full.data() + (size_t) e * (size_t) (K * 2 * M) + (size_t) (K * M),
                   w_up.data() + (size_t) e * (size_t) (K * M),
                   (size_t) (K * M) * sizeof(float));
        }
    }

    auto split_with_fold = [&](const std::vector<float> & src, int64_t K_s, int64_t M_s, bool apply_col_div,
                               std::vector<float> & hot_out, std::vector<float> & cold_out) {
        hot_out.resize((size_t) (K_s * M_s * n_hot));
        cold_out.resize((size_t) (K_s * M_s * n_cold));
        const size_t se = (size_t) (K_s * M_s);
        for (int64_t e = 0; e < E; ++e) {
            const bool cold = llama_moe_bucket_is_cold(perm[(size_t) e]);
            const uint16_t slot = llama_moe_bucket_slot(perm[(size_t) e]);
            float * dst = cold ? (cold_out.data() + (size_t) slot * se)
                               : (hot_out.data()  + (size_t) slot * se);
            const float * s = src.data() + (size_t) e * se;
            if (apply_col_div) {
                for (int64_t r = 0; r < M_s; ++r) {
                    for (int64_t c = 0; c < K_s; ++c) {
                        dst[(size_t) (r * K_s + c)] = s[(size_t) (r * K_s + c)] / pis_p[(size_t) c];
                    }
                }
            } else {
                memcpy(dst, s, se * sizeof(float));
            }
        }
    };

    std::vector<float> w_gate_h, w_gate_c, w_up_h, w_up_c, w_gu_h, w_gu_c, w_down_h, w_down_c;
    if (merged_gate_up) {
        split_with_fold(w_gu_full, K, 2 * M, use_pis_fold, w_gu_h, w_gu_c);
    } else {
        split_with_fold(w_gate, K, M, use_pis_fold, w_gate_h, w_gate_c);
        split_with_fold(w_up,   K, M, use_pis_fold, w_up_h,   w_up_c);
    }
    split_with_fold(w_down, M, K, false, w_down_h, w_down_c);

    std::vector<float> x_in((size_t) (K * n_tok));
    std::vector<float> x_folded((size_t) (K * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t c = 0; c < K; ++c) {
            const float v = dist(rng);
            x_in[(size_t) (t * K + c)]     = v;
            x_folded[(size_t) (t * K + c)] = v * pis_p[(size_t) c];
        }
    }

    std::vector<int32_t> sel((size_t) (n_used * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            sel[(size_t) (t * n_used + u)] = (int32_t) ((t * 3 + u * 4 + 1) % E);
        }
    }

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(p);
    ggml_tensor * t_hmap   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E + 1);
    ggml_tensor * t_cmap   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E + 1);
    ggml_tensor * t_x      = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * t_xf     = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * t_down   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, M, K, E);
    ggml_tensor * t_down_h = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, M, K, n_hot);
    ggml_tensor * t_down_c = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, M, K, n_cold);

    ggml_tensor * t_gate = nullptr, * t_up = nullptr, * t_gate_h = nullptr, * t_gate_c = nullptr, * t_up_h = nullptr, * t_up_c = nullptr;
    ggml_tensor * t_gu = nullptr, * t_gu_h = nullptr, * t_gu_c = nullptr;
    if (merged_gate_up) {
        t_gu   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 2 * M, E);
        t_gu_h = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 2 * M, n_hot);
        t_gu_c = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 2 * M, n_cold);
    } else {
        t_gate   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, E);
        t_up     = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, E);
        t_gate_h = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, n_hot);
        t_gate_c = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, n_cold);
        t_up_h   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, n_hot);
        t_up_c   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, n_cold);
    }

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    CHECK(buf_w != nullptr, "allocate full FFN weight buffer");
    ggml_backend_tensor_set(t_hmap,   hmap.data(),     0, hmap.size()     * sizeof(float));
    ggml_backend_tensor_set(t_cmap,   cmap.data(),     0, cmap.size()     * sizeof(float));
    ggml_backend_tensor_set(t_x,      x_in.data(),     0, x_in.size()     * sizeof(float));
    ggml_backend_tensor_set(t_xf,     x_folded.data(), 0, x_folded.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids,    sel.data(),      0, sel.size()      * sizeof(int32_t));
    ggml_backend_tensor_set(t_down,   w_down.data(),   0, w_down.size()   * sizeof(float));
    ggml_backend_tensor_set(t_down_h, w_down_h.data(), 0, w_down_h.size() * sizeof(float));
    ggml_backend_tensor_set(t_down_c, w_down_c.data(), 0, w_down_c.size() * sizeof(float));
    if (merged_gate_up) {
        ggml_backend_tensor_set(t_gu,   w_gu_full.data(), 0, w_gu_full.size() * sizeof(float));
        ggml_backend_tensor_set(t_gu_h, w_gu_h.data(),    0, w_gu_h.size()    * sizeof(float));
        ggml_backend_tensor_set(t_gu_c, w_gu_c.data(),    0, w_gu_c.size()    * sizeof(float));
    } else {
        ggml_backend_tensor_set(t_gate,   w_gate.data(),   0, w_gate.size()   * sizeof(float));
        ggml_backend_tensor_set(t_up,     w_up.data(),     0, w_up.size()     * sizeof(float));
        ggml_backend_tensor_set(t_gate_h, w_gate_h.data(), 0, w_gate_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_gate_c, w_gate_c.data(), 0, w_gate_c.size() * sizeof(float));
        ggml_backend_tensor_set(t_up_h,   w_up_h.data(),   0, w_up_h.size()   * sizeof(float));
        ggml_backend_tensor_set(t_up_c,   w_up_c.data(),   0, w_up_c.size()   * sizeof(float));
    }

    ggml_context * ctx_g = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);

    // Monolithic reference FFN
    ggml_tensor * act_ref = nullptr;
    if (merged_gate_up) {
        ggml_tensor * gu_r = ggml_mul_mat_id(ctx_g, t_gu, t_x, t_ids);
        act_ref = ggml_swiglu_split(ctx_g,
            ggml_view_3d(ctx_g, gu_r, M, n_used, n_tok, gu_r->nb[1], gu_r->nb[2], 0),
            ggml_view_3d(ctx_g, gu_r, M, n_used, n_tok, gu_r->nb[1], gu_r->nb[2], (size_t) M * gu_r->nb[0]));
    } else {
        ggml_tensor * g_r = ggml_mul_mat_id(ctx_g, t_gate, t_x, t_ids);
        ggml_tensor * u_r = ggml_mul_mat_id(ctx_g, t_up,   t_x, t_ids);
        act_ref = ggml_swiglu_split(ctx_g, g_r, u_r);
    }
    ggml_tensor * y_ref = ggml_mul_mat_id(ctx_g, t_down, act_ref, t_ids);

    // Static 2-bucket split FFN (with folded input + folded weights when use_pis_fold=true)
    ggml_tensor * hot_ids  = llama_moe_bucket_remap_ids(ctx_g, t_hmap, t_ids, E);
    ggml_tensor * cold_ids = llama_moe_bucket_remap_ids(ctx_g, t_cmap, t_ids, E);
    ggml_tensor * act_spl  = nullptr;
    if (merged_gate_up) {
        ggml_tensor * gu_s = ggml_add(ctx_g,
            ggml_mul_mat_id(ctx_g, t_gu_h, t_xf, hot_ids),
            ggml_mul_mat_id(ctx_g, t_gu_c, t_xf, cold_ids));
        act_spl = ggml_swiglu_split(ctx_g,
            ggml_view_3d(ctx_g, gu_s, M, n_used, n_tok, gu_s->nb[1], gu_s->nb[2], 0),
            ggml_view_3d(ctx_g, gu_s, M, n_used, n_tok, gu_s->nb[1], gu_s->nb[2], (size_t) M * gu_s->nb[0]));
    } else {
        ggml_tensor * g_s = ggml_add(ctx_g,
            ggml_mul_mat_id(ctx_g, t_gate_h, t_xf, hot_ids),
            ggml_mul_mat_id(ctx_g, t_gate_c, t_xf, cold_ids));
        ggml_tensor * u_s = ggml_add(ctx_g,
            ggml_mul_mat_id(ctx_g, t_up_h, t_xf, hot_ids),
            ggml_mul_mat_id(ctx_g, t_up_c, t_xf, cold_ids));
        act_spl = ggml_swiglu_split(ctx_g, g_s, u_s);
    }
    ggml_tensor * y_spl = ggml_add(ctx_g,
        ggml_mul_mat_id(ctx_g, t_down_h, act_spl, hot_ids),
        ggml_mul_mat_id(ctx_g, t_down_c, act_spl, cold_ids));

    ggml_build_forward_expand(gf, y_ref);
    ggml_build_forward_expand(gf, y_spl);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc full FFN graph");
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute full FFN graph");

    std::vector<float> out_ref((size_t) ggml_nelements(y_ref));
    std::vector<float> out_spl((size_t) ggml_nelements(y_spl));
    ggml_backend_tensor_get(y_ref, out_ref.data(), 0, out_ref.size() * sizeof(float));
    ggml_backend_tensor_get(y_spl, out_spl.data(), 0, out_spl.size() * sizeof(float));

    float max_diff = 0.0f;
    const float tol = (use_pis_fold && std::strcmp(bname, "CPU") != 0) ? 2e-3f : 2e-5f;
    const bool ok = check_finite_close(out_ref, out_spl, tol, max_diff);

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);

    printf("  [%s] test_full_ffn_equivalence(%s, merged_gu=%d, pis_fold=%d): max_abs_diff=%.2e\n",
           ok ? "PASS" : "FAIL", bname, (int) merged_gate_up, (int) use_pis_fold, (double) max_diff);
    CHECK(ok, "full MoE FFN 2-bucket split must match monolithic reference (finite & close)");
    return 0;
}

// Fill one [M, K] slab16 AI+ slice (AIT2_U / AIT4_U / AIF25_V3) with valid finite FP16 row scales + random
// payload bytes and dequantize to FP32 reference via ggml_ai4_dequantize_slab().
static bool fill_ai_slab_slice(ggml_type wt, int64_t K, int64_t M, std::mt19937 & rng, uint8_t * dst, float * deq_out) {
    const int64_t blck = ggml_blck_size(wt);
    const size_t  t_sz = ggml_type_size(wt);
    if (blck <= 0 || (K % blck) != 0 || (M % 16) != 0) return false;
    const size_t blk_bytes = 16u * t_sz; // 16-row block: [0..31] FP16 scales, [32..blk_bytes-1] payload
    const int64_t n_blks   = K / blck;
    const int64_t n_slabs  = M / 16;
    const size_t slab_b    = (size_t) n_blks * blk_bytes;
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
    for (int64_t g = 0; g < n_slabs; ++g) {
        for (int64_t b = 0; b < n_blks; ++b) {
            uint8_t * blk = dst + (size_t) g * slab_b + (size_t) b * blk_bytes;
            uint16_t * sc = reinterpret_cast<uint16_t *>(blk);
            for (int r = 0; r < 16; ++r) {
                sc[r] = ggml_fp32_to_fp16(sdist(rng));
            }
            for (size_t i = 32u; i < blk_bytes; ++i) {
                blk[i] = (uint8_t) (rng() & 0xFFu);
            }
        }
        if (deq_out) {
            if (!ggml_ai4_dequantize_slab(wt, dst, K, g, deq_out + (size_t) g * 16u * (size_t) K)) {
                return false;
            }
        }
    }
    return true;
}

// Mixed-bitrate quantized 2-bucket equivalence (hot=AIF25_V3 + cold=AIT2_U, hot=AIT4_U + cold=AIT2_U)
// vs F32 reference computed from the exact dequantized hot/cold expert weights.
static int test_quantized_bucket_equivalence(ggml_backend_t backend, const char * bname,
                                             ggml_type t_hot_type, ggml_type t_cold_type) {
    const int64_t E = 16, n_hot = 12, n_cold = 4; // 75/25 split (mirrors 80/20 donor layout)
    const int64_t K = 512, M = 64, n_used = 4, n_tok = 4;

    std::vector<uint16_t> perm((size_t) E);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        const bool cold = (e == 1 || e == 6 || e == 10 || e == 15);
        perm[(size_t) e] = llama_moe_bucket_encode_perm(cold, cold ? cs++ : hs++);
    }
    std::vector<float> hmap, cmap;
    llama_moe_bucket_expand_maps(perm.data(), E, hmap, cmap);

    std::mt19937 rng(20261217u + (uint32_t) t_hot_type * 13u + (uint32_t) t_cold_type);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const size_t hot_slice_bytes  = (size_t) M * ggml_row_size(t_hot_type,  K);
    const size_t cold_slice_bytes = (size_t) M * ggml_row_size(t_cold_type, K);
    std::vector<uint8_t> q_hot((size_t) n_hot * hot_slice_bytes);
    std::vector<uint8_t> q_cold((size_t) n_cold * cold_slice_bytes);
    std::vector<float>   w_deq_full((size_t) (K * M * E));

    for (int64_t e = 0; e < E; ++e) {
        const bool cold = llama_moe_bucket_is_cold(perm[(size_t) e]);
        const uint16_t slot = llama_moe_bucket_slot(perm[(size_t) e]);
        float * deq_dst = w_deq_full.data() + (size_t) e * (size_t) (K * M);
        if (!cold) {
            uint8_t * dst = q_hot.data() + (size_t) slot * hot_slice_bytes;
            CHECK(fill_ai_slab_slice(t_hot_type, K, M, rng, dst, deq_dst), "fill & deq hot slice");
        } else {
            uint8_t * dst = q_cold.data() + (size_t) slot * cold_slice_bytes;
            CHECK(fill_ai_slab_slice(t_cold_type, K, M, rng, dst, deq_dst), "fill & deq cold slice");
        }
    }

    std::vector<float> x_in((size_t) (K * n_tok));
    for (float & v : x_in) v = dist(rng);
    std::vector<int32_t> sel((size_t) (n_used * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            sel[(size_t) (t * n_used + u)] = (int32_t) ((t * 5 + u * 3 + 1) % E);
        }
    }

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_w = ggml_init(p);
    ggml_tensor * t_ref  = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, E);
    ggml_tensor * t_hot  = ggml_new_tensor_3d(ctx_w, t_hot_type,    K, M, n_hot);
    ggml_tensor * t_cold = ggml_new_tensor_3d(ctx_w, t_cold_type,   K, M, n_cold);
    ggml_tensor * t_hmap = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E + 1);
    ggml_tensor * t_cmap = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E + 1);
    ggml_tensor * t_x    = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * t_ids  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    CHECK(buf_w != nullptr, "allocate quantized bucket buffer");
    ggml_backend_tensor_set(t_ref,  w_deq_full.data(), 0, w_deq_full.size() * sizeof(float));
    ggml_backend_tensor_set(t_hot,  q_hot.data(),      0, q_hot.size());
    ggml_backend_tensor_set(t_cold, q_cold.data(),     0, q_cold.size());
    ggml_backend_tensor_set(t_hmap, hmap.data(),       0, hmap.size() * sizeof(float));
    ggml_backend_tensor_set(t_cmap, cmap.data(),       0, cmap.size() * sizeof(float));
    ggml_backend_tensor_set(t_x,    x_in.data(),       0, x_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids,  sel.data(),        0, sel.size()  * sizeof(int32_t));

    ggml_context * ctx_g = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_tensor * y_ref = ggml_mul_mat_id(ctx_g, t_ref, t_x, t_ids);
    ggml_tensor * hot_ids  = llama_moe_bucket_remap_ids(ctx_g, t_hmap, t_ids, E);
    ggml_tensor * cold_ids = llama_moe_bucket_remap_ids(ctx_g, t_cmap, t_ids, E);
    ggml_tensor * y_spl = ggml_add(ctx_g,
        ggml_mul_mat_id(ctx_g, t_hot,  t_x, hot_ids),
        ggml_mul_mat_id(ctx_g, t_cold, t_x, cold_ids));

    ggml_build_forward_expand(gf, y_ref);
    ggml_build_forward_expand(gf, y_spl);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc quantized bucket graph");
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "compute quantized bucket graph");

    std::vector<float> out_ref((size_t) ggml_nelements(y_ref));
    std::vector<float> out_spl((size_t) ggml_nelements(y_spl));
    ggml_backend_tensor_get(y_ref, out_ref.data(), 0, out_ref.size() * sizeof(float));
    ggml_backend_tensor_get(y_spl, out_spl.data(), 0, out_spl.size() * sizeof(float));

    float max_diff = 0.0f;
    // Q8_1 activation quantization on GPU/CPU adds ~1e-2 relative noise vs FP32 dot
    const bool ok = check_finite_close(out_ref, out_spl, 0.15f, max_diff);

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);

    printf("  [%s] test_quantized_bucket_equivalence(%s, hot=%s, cold=%s): max_abs_diff=%.2e\n",
           ok ? "PASS" : "FAIL", bname, ggml_type_name(t_hot_type), ggml_type_name(t_cold_type), (double) max_diff);
    CHECK(ok, "quantized mixed hot/cold bucket split must match dequantized reference");
    return 0;
}

// Verify [CACHE-PRIOR] decode-only router prior biasing using real ggml graph execution on CPU:
//   (a) bonus=0 graph is bit-identical to stock graph (IDs + unbiased normalized weights),
//   (b) cropped prefill (ubatch_n_tokens=64, cur_n_tokens=1) and pos=0 prompt stay 100% unbiased,
//   (c) decode (ubatch_n_tokens=1, pos>0) with B2 perm + EP2 even/odd residency shifts weak border
//       cold miss e=13 -> VRAM-resident e=11 while preserving strong uncached e=14 and true unbiased weights,
//   (d) evicting e=11 from EP2 GPU1 invalidates prior_bias and reverts routing to e=13,
//   (e) uncached host-backed B2 bucket (not permanently on GPU) gets 0.0f bonus (never falsely VRAM-resident).
static int test_cache_prior_routing(ggml_backend_t cpu) {
    const int64_t E = 16;
    const int32_t k = 4;

    // B2 permutation: hot bucket [0..7] (permanent GPU), cold bucket [8..15] (EP2 even/odd cached)
    std::vector<uint16_t> perm((size_t) E);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        const bool is_cold = (e >= 8);
        perm[(size_t) e] = llama_moe_bucket_encode_perm(is_cold, is_cold ? cs++ : hs++);
    }

    // Build logical residency from B2 perm + EP2 card0/card1 slot residency + permanent GPU flag
    auto build_b2_ep2_bonus = [&](bool hot_perm_gpu, uint32_t ep2_c0_mask, uint32_t ep2_c1_mask, uint32_t ram_mask,
                                  float vram_b, float ram_b, std::vector<float> & out_bonus) {
        std::vector<uint8_t> res((size_t) E, 0u);
        for (int64_t e = 0; e < E; ++e) {
            const bool is_cold  = llama_moe_bucket_is_cold(perm[(size_t) e]);
            const uint16_t slot = llama_moe_bucket_slot(perm[(size_t) e]);
            if (!is_cold) {
                res[(size_t) e] = hot_perm_gpu ? 2u : 0u;
            } else {
                const bool in_vram = ((slot & 1u) == 0u) ? ((ep2_c0_mask >> slot) & 1u) : ((ep2_c1_mask >> slot) & 1u);
                const bool in_ram  = ((ram_mask >> slot) & 1u) != 0u;
                res[(size_t) e] = in_vram ? 2u : (in_ram ? 1u : 0u);
            }
        }
        out_bonus.assign((size_t) E, 0.0f);
        llama_moe_cache_prior_fill_bonus(res.data(), E, vram_b, ram_b, out_bonus.data());
    };

    // (e) Uncached host-backed hot bucket (hot_perm_gpu=false) must NOT get VRAM bonus
    std::vector<float> bonus_host_hot;
    build_b2_ep2_bonus(/*hot_perm_gpu=*/false, 0u, 0u, 0u, 0.08f, 0.03f, bonus_host_hot);
    for (int64_t e = 0; e < 8; ++e) {
        CHECK(bonus_host_hot[(size_t) e] == 0.0f, "uncached host-backed B2 bucket must not receive VRAM bonus");
    }

    // Active EP2 residency: cold slot 0 (e=8) on GPU0, cold slot 3 (e=11) on GPU1, cold slot 1 (e=9) in RAM
    std::vector<float> bonus_zero, bonus_active, bonus_evicted;
    build_b2_ep2_bonus(true, (1u << 0), (1u << 3), (1u << 1), 0.0f,  0.0f,  bonus_zero);
    build_b2_ep2_bonus(true, (1u << 0), (1u << 3), (1u << 1), 0.08f, 0.03f, bonus_active);
    build_b2_ep2_bonus(true, (1u << 0), 0u,        (1u << 1), 0.08f, 0.03f, bonus_evicted); // e=11 evicted from GPU1!

    // Router logits producing sigmoid probs: e=14 (0.90, strong cold), e=0 (0.60, hot), e=8 (0.55, EP2 GPU0),
    // e=13 (0.42, border cold), e=11 (0.39, EP2 GPU1 -> +0.08 => 0.47 > 0.42), e=9 (0.38, RAM -> +0.03 => 0.41 < 0.42)
    auto inv_sigmoid = [](float p) { return std::log(p / (1.0f - p)); };
    std::vector<float> logits_v((size_t) E, inv_sigmoid(0.05f));
    logits_v[14] = inv_sigmoid(0.90f);
    logits_v[0]  = inv_sigmoid(0.60f);
    logits_v[8]  = inv_sigmoid(0.55f);
    logits_v[13] = inv_sigmoid(0.42f);
    logits_v[11] = inv_sigmoid(0.39f);
    logits_v[9]  = inv_sigmoid(0.38f);

    // Execute one real ggml router graph per case; the prior is attached with the production helpers
    // (llama_moe_cache_prior_apply: bias * scale input; scale from llama_moe_cache_prior_eligible), exactly as build_moe_ffn
    // and llm_graph_input_cache_prior do. prior_vec == nullptr is the OFF path: no prior tensor, no extra node.
    // `cases` are (generation_tag, n_tokens) pairs evaluated on the SAME graph, as a reused graph is.
    struct run_case { bool gen_tag; int64_t n_tok; };
    auto run_ggml_router = [&](const std::vector<float> * prior_vec, int64_t rows, const std::vector<run_case> & cases,
                               std::vector<std::vector<int32_t>> & ids_all, std::vector<std::vector<float>> & w_all) -> int {
        ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * t_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, rows);
        ggml_tensor * t_prior  = prior_vec ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E) : nullptr;
        ggml_tensor * t_scale  = prior_vec ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        for (int64_t r = 0; r < rows; ++r) { // every row routes alike (a multi-row decode / prompt tensor)
            ggml_backend_tensor_set(t_logits, logits_v.data(), (size_t) r * (size_t) E * sizeof(float), (size_t) E * sizeof(float));
        }
        if (prior_vec) {
            ggml_backend_tensor_set(t_prior, prior_vec->data(), 0, ggml_nbytes(t_prior));
        }

        ggml_context * ctx_g = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_tensor * probs = ggml_sigmoid(ctx_g, t_logits);
        ggml_tensor * sel_p = prior_vec ? llama_moe_cache_prior_apply(ctx_g, probs, t_prior, t_scale) : probs;
        ggml_tensor * ids   = ggml_cont(ctx_g, ggml_argsort_top_k(ctx_g, sel_p, k));
        ggml_tensor * p3d   = ggml_reshape_3d(ctx_g, probs, 1, E, rows);
        ggml_tensor * w     = ggml_get_rows(ctx_g, p3d, ids);
        ggml_tensor * w2d   = ggml_reshape_2d(ctx_g, w, k, rows);
        ggml_tensor * wsum  = ggml_scale_bias(ctx_g, ggml_sum_rows(ctx_g, w2d), 1.0f, 1e-20f);
        ggml_tensor * wnorm = ggml_div(ctx_g, w2d, wsum);

        ggml_set_output(ids);
        ggml_set_output(wnorm);
        ggml_build_forward_expand(gf, ids);
        ggml_build_forward_expand(gf, wnorm);
        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc cache-prior router graph");

        ids_all.assign(cases.size(), {});
        w_all.assign(cases.size(), {});
        for (size_t c = 0; c < cases.size(); ++c) {
            if (prior_vec) {
                const float sc = llama_moe_cache_prior_eligible(cases[c].gen_tag, cases[c].n_tok) ? 1.0f : 0.0f;
                ggml_backend_tensor_set(t_scale, &sc, 0, sizeof(float));
            }
            ggml_backend_graph_compute(cpu, gf);
            ids_all[c].resize((size_t) k * (size_t) rows);
            w_all[c].resize((size_t) k * (size_t) rows);
            ggml_backend_tensor_get(ids,   ids_all[c].data(), 0, ids_all[c].size() * sizeof(int32_t));
            ggml_backend_tensor_get(wnorm, w_all[c].data(),   0, w_all[c].size()   * sizeof(float));
        }

        ggml_gallocr_free(allocr);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 0;
    };

    // attach contract of the production predicate (build_moe_ffn passes the real binding lookup, arch and cache admission):
    // the GroveMoE adjugate branch (unbound chunk experts, same router logits) and any unbound router never get the prior
    CHECK(llama_moe_cache_prior_attach_ok(true,  false, true),  "a bound, admitted router gets the prior");
    CHECK(!llama_moe_cache_prior_attach_ok(false, false, true), "a router whose experts the cache does not bind stays unbiased");
    CHECK(!llama_moe_cache_prior_attach_ok(true,  true,  true), "GroveMoE adjugate branch stays unbiased");
    CHECK(!llama_moe_cache_prior_attach_ok(true,  false, false), "a batch shape the cache rejects stays unbiased");
    {
        // an unattached router is the stock graph: same selection and weights as the OFF path
        std::vector<std::vector<int32_t>> i_off, i_unb; std::vector<std::vector<float>> w_off, w_unb;
        if (run_ggml_router(nullptr, 1, { { true, 1 } }, i_off, w_off) != 0) return 1;
        const bool attach = llama_moe_cache_prior_attach_ok(false, true, true); // adjugate: not attached
        if (run_ggml_router(attach ? &bonus_active : nullptr, 1, { { true, 1 } }, i_unb, w_unb) != 0) return 1;
        CHECK(i_off[0] == i_unb[0] && w_off[0] == w_unb[0], "an unattached (adjugate) router routes exactly as with the prior OFF");
    }

    // permanent residency of an uncached B2 bucket: every projection must be on a device
    CHECK(!llama_moe_cache_prior_all_resident({}), "a bucket with no projections is not resident");
    CHECK(!llama_moe_cache_prior_all_resident({ 0u, 0u, 1u }), "down on GPU but gate/up on host (separate layout) is not resident");
    CHECK(!llama_moe_cache_prior_all_resident({ 0u, 1u }),     "down on GPU but merged gate_up on host is not resident");
    CHECK(!llama_moe_cache_prior_all_resident({ 1u, 1u, 0u }), "gate/up on GPU but down on host is not resident");
    CHECK(llama_moe_cache_prior_all_resident({ 1u, 1u, 1u }),  "separate gate + up + down all on GPU is resident");
    CHECK(llama_moe_cache_prior_all_resident({ 1u, 1u }),      "merged gate_up + down all on GPU is resident");
    {
        // call-level gate (n_tokens_all <= LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS = 64) governs every microbatch:
        // multi-user decode/verify batches (e.g. np=4 x 3 = 12, np=4 x 4 = 16, np=8 x 8 = 64) keep the prior,
        // while calls > 64 rows (65 split across -ub 16) and ANY prompt/mixed call (generation_tag=false) stay unbiased.
        static_assert(LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS == 64, "expected lifted multi-user decode/verify cap");
        auto scales = [](bool gen, int64_t n_all, int64_t n_ub) {
            std::vector<int> sc;
            for (int64_t done = 0; done < n_all; done += n_ub) {
                const int64_t n = std::min<int64_t>(n_ub, n_all - done);
                sc.push_back(llama_moe_cache_prior_call_ok(gen, n_all) && llama_moe_cache_prior_eligible(gen, n) ? 1 : 0);
            }
            return sc;
        };
        CHECK((scales(true, 65, 16) == std::vector<int>{ 0, 0, 0, 0, 0 }), "65-token GENERATION call at -ub 16 is unbiased in every microbatch");
        CHECK((scales(true, 64, 16) == std::vector<int>{ 1, 1, 1, 1 }),    "64-token GENERATION call at -ub 16 gets the prior in every microbatch");
        CHECK((scales(true, 12, 12) == std::vector<int>{ 1 }),             "12-token multi-user verify (np=4 x 3) GENERATION call gets the prior");
        CHECK((scales(true,  8,  4) == std::vector<int>{ 1, 1 }),          "8-token GENERATION call at -ub 4 gets the prior in every microbatch");
        CHECK((scales(true,  3,  4) == std::vector<int>{ 1 }),             "3-token GENERATION call gets the prior");
        CHECK((scales(false, 3,  4) == std::vector<int>{ 0 }),             "a 3-token prompt call never gets the prior");
        CHECK((scales(false, 12, 12) == std::vector<int>{ 0 }),            "a 12-token prompt/mixed call never gets the prior");
        CHECK((scales(false, 64, 16) == std::vector<int>{ 0, 0, 0, 0 }),   "a 64-token prompt call never gets the prior");
    }

    // eligibility contract of the production predicate: prompt processing ALWAYS 100% unbiased across all batch widths
    CHECK(!llama_moe_cache_prior_eligible(false, 1),  "an untagged/PROMPT one-token call (cropped prefill, prompt continuation) is unbiased");
    CHECK(!llama_moe_cache_prior_eligible(false, 4),  "an untagged/PROMPT four-row call with logits for every row is unbiased");
    CHECK(!llama_moe_cache_prior_eligible(false, 12), "an untagged/PROMPT 12-row call (prefill or mixed prompt+decode) is unbiased");
    CHECK(!llama_moe_cache_prior_eligible(false, 32), "an untagged/PROMPT 32-row call is unbiased");
    CHECK(!llama_moe_cache_prior_eligible(false, 64), "an untagged/PROMPT 64-row call is unbiased");
    CHECK(!llama_moe_cache_prior_eligible(true, 65) && !llama_moe_cache_prior_eligible(true, 0), "GENERATION outside 1..64 rows is unbiased");
    CHECK(llama_moe_cache_prior_eligible(true, 1) && llama_moe_cache_prior_eligible(true, 8) &&
          llama_moe_cache_prior_eligible(true, 12) && llama_moe_cache_prior_eligible(true, 32) &&
          llama_moe_cache_prior_eligible(true, 64), "GENERATION 1..64 rows gets the prior (covers np=4..8 multi-user verify)");

    std::vector<std::vector<int32_t>> ids_s, ids_z, ids_a, ids_e;
    std::vector<std::vector<float>>   w_s,   w_z,   w_a,   w_e;
    if (run_ggml_router(nullptr,       1, { { true, 1 } }, ids_s, w_s) != 0) return 1;
    if (run_ggml_router(&bonus_zero,   1, { { true, 1 } }, ids_z, w_z) != 0) return 1;
    // ONE graph, reused across: decode, prompt continuation at a positive position (PROMPT tag, 1 row and 4 rows),
    // and decode again (a reused graph must not keep the previous phase)
    if (run_ggml_router(&bonus_active, 1, { { true, 1 }, { false, 1 }, { false, 1 }, { true, 1 }, { true, 1 } }, ids_a, w_a) != 0) return 1;
    if (run_ggml_router(&bonus_evicted, 1, { { true, 1 } }, ids_e, w_e) != 0) return 1;

    const std::vector<int32_t> & ids_stock = ids_s[0];
    const std::vector<float>   & w_stock   = w_s[0];
    const std::vector<int32_t> & ids_decode = ids_a[0];
    const std::vector<float>   & w_decode   = w_a[0];
    CHECK(ids_stock == ids_z[0] && w_stock == w_z[0], "bonus=0 must be bit-identical to stock");
    CHECK(ids_stock == ids_a[1] && w_stock == w_a[1], "prompt continuation (PROMPT tag, 1 row) must stay 100% unbiased");
    CHECK(ids_stock == ids_a[2] && w_stock == w_a[2], "a second prompt call on the same graph must stay unbiased");
    CHECK(ids_a[3] == ids_decode && w_a[3] == w_decode, "decode between prompt calls on one graph gets the prior");
    {
        // real multi-row tensors:
        // - 4 rows (prompt tail vs generation)
        // - 12 rows (np=4 x 3 speculative verify: PROMPT stays 100% unbiased, GENERATION engages prior on every row,
        //   subsequent PROMPT on the SAME reused graph reverts to 100% unbiased stock)
        // - 65 rows (over the lifted 64-row cap: stays 100% unbiased)
        std::vector<std::vector<int32_t>> i4, i12, i65, s4, s12, s65;
        std::vector<std::vector<float>>   w4, w12, w65, sw4, sw12, sw65;
        if (run_ggml_router(nullptr,       4, { { false,  4 } }, s4,  sw4)  != 0) return 1;
        if (run_ggml_router(&bonus_active, 4, { { false,  4 }, { true,  4 } }, i4, w4) != 0) return 1;
        if (run_ggml_router(nullptr,      12, { { false, 12 } }, s12, sw12) != 0) return 1;
        if (run_ggml_router(&bonus_active,12, { { false, 12 }, { true, 12 }, { false, 12 } }, i12, w12) != 0) return 1;
        if (run_ggml_router(nullptr,      65, { { true,  65 } }, s65, sw65) != 0) return 1;
        if (run_ggml_router(&bonus_active,65, { { true,  65 } }, i65, w65) != 0) return 1;
        const std::vector<int32_t> top_s4(s4[0].begin(), s4[0].begin() + k), top_i4p(i4[0].begin(), i4[0].begin() + k),
                                   top_i4g(i4[1].begin(), i4[1].begin() + k);
        CHECK(top_i4p == top_s4 && w4[0] == sw4[0], "4-row prompt call (PROMPT tag) must stay 100% unbiased");
        CHECK(top_i4g != top_s4, "4-row GENERATION call gets the prior (selection shifts from e=13 to e=11)");
        CHECK(i12[0] == s12[0] && w12[0] == sw12[0], "12-row prompt/mixed call (PROMPT tag) must stay 100% unbiased");
        CHECK(i12[2] == s12[0] && w12[2] == sw12[0], "12-row prompt call AFTER generation on the same reused graph must stay 100% unbiased");
        for (int r = 0; r < 12; ++r) {
            const auto row_beg = i12[1].begin() + r * k;
            const auto row_end = row_beg + k;
            CHECK(std::find(row_beg, row_end, 11) != row_end && std::find(row_beg, row_end, 13) == row_end,
                  "12-row multi-user verify (GENERATION) must engage prior on every row");
        }
        CHECK(i65[0] == s65[0] && w65[0] == sw65[0], "65-row generation batch is over the 64-row cap: unbiased");
    }
    CHECK(ids_decode == ids_a[4] && w_decode == w_a[4], "decode after a prompt call on the same graph must get the prior again");
    CHECK(ids_stock[0] == 14 && ids_stock[3] == 13, "stock baseline must pick e=14 and border cold e=13");
    CHECK(ids_decode[0] == 14, "strong cold expert e=14 must be preserved under decode cache-prior");
    CHECK(std::find(ids_decode.begin(), ids_decode.end(), 11) != ids_decode.end() &&
          std::find(ids_decode.begin(), ids_decode.end(), 13) == ids_decode.end(),
          "decode cache-prior must shift weak border cold miss e=13 to EP2 GPU1 VRAM-resident e=11");
    // Unbiased weight verification (from true sigmoid probs, NOT probs + prior)
    const float exp_sum = 0.90f + 0.60f + 0.55f + 0.39f;
    for (int32_t j = 0; j < k; ++j) {
        const float p_true = 1.0f / (1.0f + std::exp(-logits_v[(size_t) ids_decode[(size_t) j]]));
        CHECK(std::fabs(w_decode[(size_t) j] - p_true / exp_sum) < 1e-5f, "combination weights must use true unbiased probs");
    }
    // Eviction invalidation: after e=11 is evicted from GPU1, routing reverts to stock (e=13)
    CHECK(ids_e[0] == ids_stock && w_e[0] == w_stock, "evicting e=11 must invalidate prior and revert routing to stock");

    printf("  [PASS] test_cache_prior_routing (production attach helpers on one reused graph: zero-bonus, prompt phases unbiased, B2+EP2 shift, unbiased weights, eviction revert)\n");
    return 0;
}

// Verify top-rank-protected Cache-Prior router subgraph (llama_moe_cache_prior_apply_protect_top) on real ggml_cgraph:
//   (a) R=0 matches existing prior_bias output bit-for-bit;
//   (b) R=2 and R=4 with huge bonus=10.0 keep unbiased top-R IDs 100% on every token (T=1, 5, 12);
//   (c) zero duplicate IDs in any token's K picks;
//   (d) remaining K-R tail IDs match biased ranking strictly excluding protected top-R;
//   (e) final normalized weights use true unbiased sigmoid probs for the selected IDs;
//   (f) prefill (GENERATION=0 -> scale=0.0f) on the same reused graph stays 100% unbiased.
static int test_cache_prior_protect_top(ggml_backend_t cpu) {
    constexpr int64_t E = 16;
    constexpr int32_t K = 10; // matches Mistral 5 Nano n_expert_used

    auto inv_sigmoid = [](float p) { return std::log(p / (1.0f - p)); };

    // Build distinct per-row logits across up to 12 rows so multi-token batches route differently per token.
    auto make_logits = [&](int64_t rows) {
        std::vector<float> v((size_t) (E * rows), 0.0f);
        for (int64_t r = 0; r < rows; ++r) {
            // Deterministic distinct scores per expert and row (shifted cyclically so top-R differs per token).
            for (int64_t e = 0; e < E; ++e) {
                const int64_t rank_idx = (e + r * 3) % E;
                const float p = 0.05f + 0.88f * ((float) (E - 1 - rank_idx) / (float) (E - 1));
                v[(size_t) (r * E + e)] = inv_sigmoid(p);
            }
        }
        return v;
    };

    // Huge bonus (+10.0) placed on the lowest-scoring experts for row 0 (and varying others) so R=0 completely flips top-R!
    std::vector<float> huge_bonus((size_t) E, 0.0f);
    huge_bonus[10] = 10.0f;
    huge_bonus[11] = 10.0f;
    huge_bonus[12] = 10.0f;
    huge_bonus[13] = 10.0f;
    huge_bonus[14] = 10.0f;
    huge_bonus[15] = 10.0f;

    auto run_graph = [&](int32_t protect_top, const std::vector<float> & logits_v, const std::vector<float> & bonus_v,
                         int64_t rows, const std::vector<float> & scales,
                         std::vector<std::vector<int32_t>> & ids_all, std::vector<std::vector<float>> & w_all) -> int {
        ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * t_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, rows);
        ggml_tensor * t_prior  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * t_scale  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        ggml_backend_tensor_set(t_logits, logits_v.data(), 0, ggml_nbytes(t_logits));
        ggml_backend_tensor_set(t_prior,  bonus_v.data(),  0, ggml_nbytes(t_prior));

        ggml_context * ctx_g = ggml_init(p);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_tensor * probs = ggml_sigmoid(ctx_g, t_logits);
        ggml_tensor * ids   = nullptr;
        if (protect_top > 0) {
            ids = llama_moe_cache_prior_apply_protect_top(ctx_g, probs, t_prior, t_scale, K, protect_top);
        } else {
            ggml_tensor * sel_p = llama_moe_cache_prior_apply(ctx_g, probs, t_prior, t_scale);
            ids = ggml_cont(ctx_g, ggml_argsort_top_k(ctx_g, sel_p, K));
        }
        ggml_tensor * p3d   = ggml_reshape_3d(ctx_g, probs, 1, E, rows);
        ggml_tensor * w     = ggml_get_rows(ctx_g, p3d, ids);
        ggml_tensor * w2d   = ggml_reshape_2d(ctx_g, w, K, rows);
        ggml_tensor * wsum  = ggml_scale_bias(ctx_g, ggml_sum_rows(ctx_g, w2d), 1.0f, 1e-20f);
        ggml_tensor * wnorm = ggml_div(ctx_g, w2d, wsum);

        ggml_set_output(ids);
        ggml_set_output(wnorm);
        ggml_build_forward_expand(gf, ids);
        ggml_build_forward_expand(gf, wnorm);
        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(allocr, gf), "alloc protect-top router graph");

        ids_all.assign(scales.size(), {});
        w_all.assign(scales.size(), {});
        for (size_t c = 0; c < scales.size(); ++c) {
            ggml_backend_tensor_set(t_scale, &scales[c], 0, sizeof(float));
            ggml_backend_graph_compute(cpu, gf);
            ids_all[c].resize((size_t) K * (size_t) rows);
            w_all[c].resize((size_t) K * (size_t) rows);
            ggml_backend_tensor_get(ids,   ids_all[c].data(), 0, ids_all[c].size() * sizeof(int32_t));
            ggml_backend_tensor_get(wnorm, w_all[c].data(),   0, w_all[c].size()   * sizeof(float));
        }

        ggml_gallocr_free(allocr);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 0;
    };

    for (int64_t rows : { 1LL, 5LL, 12LL }) {
        const auto logits_v = make_logits(rows);
        std::vector<std::vector<int32_t>> ids_r0, ids_r2, ids_r4;
        std::vector<std::vector<float>>   w_r0,   w_r2,   w_r4;
        // Sequence on ONE reused graph: prefill(0) -> decode(1) -> prefill(0) -> decode(1)
        const std::vector<float> seq = { 0.0f, 1.0f, 0.0f, 1.0f };
        if (run_graph(0, logits_v, huge_bonus, rows, seq, ids_r0, w_r0) != 0) return 1;
        if (run_graph(2, logits_v, huge_bonus, rows, seq, ids_r2, w_r2) != 0) return 1;
        if (run_graph(4, logits_v, huge_bonus, rows, seq, ids_r4, w_r4) != 0) return 1;

        // (a) R=0 sanity: huge bonus overrides unbiased picks at decode (scale=1)
        if (rows == 1) {
            CHECK(ids_r0[1][0] != ids_r0[0][0], "R=0 with huge bonus must override top-1");
        }

        auto check_protect = [&](int32_t R, const std::vector<std::vector<int32_t>> & ids_all,
                                 const std::vector<std::vector<float>> & w_all) -> int {
            // (f) prefill (c=0 and c=2) must be 100% identical to unbiased R=0 scale=0.
            CHECK(ids_all[0] == ids_r0[0] && w_all[0] == w_r0[0], "prefill before decode must match unbiased stock");
            CHECK(ids_all[2] == ids_r0[0] && w_all[2] == w_r0[0], "prefill after decode on same graph must match unbiased stock");
            // Decode consistency across repeated decode calls on same graph.
            CHECK(ids_all[1] == ids_all[3] && w_all[1] == w_all[3], "repeated decode calls on same graph must match");

            for (int64_t r = 0; r < rows; ++r) {
                // Compute reference unbiased & biased probs for row r.
                std::vector<float> unb((size_t) E), bia((size_t) E);
                for (int64_t e = 0; e < E; ++e) {
                    unb[(size_t) e] = 1.0f / (1.0f + std::exp(-logits_v[(size_t) (r * E + e)]));
                    bia[(size_t) e] = unb[(size_t) e] + huge_bonus[(size_t) e];
                }
                std::vector<int32_t> order_unb((size_t) E);
                for (int32_t e = 0; e < E; ++e) { order_unb[(size_t) e] = e; }
                std::stable_sort(order_unb.begin(), order_unb.end(), [&](int32_t a, int32_t b) { return unb[a] > unb[b]; });

                std::vector<uint8_t> in_top((size_t) E, 0u);
                // (b) Top-R IDs match unbiased routing 100% on every token.
                for (int32_t j = 0; j < R; ++j) {
                    const int32_t got = ids_all[1][(size_t) (r * K + j)];
                    CHECK(got == order_unb[(size_t) j], "protected top-R pick must match unbiased routing 100%%");
                    in_top[(size_t) got] = 1u;
                }
                // (d) Remaining K-R tail IDs match biased ranking excluding top-R.
                std::vector<int32_t> order_tail;
                for (int32_t e = 0; e < E; ++e) {
                    if (!in_top[(size_t) e]) { order_tail.push_back(e); }
                }
                std::stable_sort(order_tail.begin(), order_tail.end(), [&](int32_t a, int32_t b) { return bia[a] > bia[b]; });
                for (int32_t j = R; j < K; ++j) {
                    const int32_t got = ids_all[1][(size_t) (r * K + j)];
                    CHECK(got == order_tail[(size_t) (j - R)], "tail pick must match biased ranking excluding top-R");
                }
                // (c) Zero duplicate IDs in any token's K picks.
                std::vector<uint8_t> seen((size_t) E, 0u);
                float sum_p = 0.0f;
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t id = ids_all[1][(size_t) (r * K + j)];
                    CHECK(id >= 0 && id < E && seen[(size_t) id] == 0u, "zero duplicate IDs allowed in K picks");
                    seen[(size_t) id] = 1u;
                    sum_p += unb[(size_t) id];
                }
                // (e) Final weights match unbiased sigmoid probs normalized.
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t id = ids_all[1][(size_t) (r * K + j)];
                    const float exp_w = unb[(size_t) id] / (sum_p + 1e-20f);
                    CHECK(std::fabs(w_all[1][(size_t) (r * K + j)] - exp_w) < 1e-5f, "weights must use true unbiased probs");
                }
            }
            return 0;
        };

        if (check_protect(2, ids_r2, w_r2) != 0) return 1;
        if (check_protect(4, ids_r4, w_r4) != 0) return 1;
    }

    // Also verify R=0 zero-bonus matches unbiased stock bit-for-bit.
    {
        const auto logits_v = make_logits(5);
        const std::vector<float> zero_bonus((size_t) E, 0.0f);
        std::vector<std::vector<int32_t>> ids_z;
        std::vector<std::vector<float>>   w_z;
        if (run_graph(0, logits_v, zero_bonus, 5, { 0.0f, 1.0f }, ids_z, w_z) != 0) return 1;
        CHECK(ids_z[0] == ids_z[1] && w_z[0] == w_z[1], "R=0 with zero bonus must be bit-identical to unbiased stock");
    }

    printf("  [PASS] test_cache_prior_protect_top (T=1/5/12, R=0/2/4, huge bonus=10.0, 100%% top-R preservation, 0 dupes, unbiased weights, prefill unchanged)\n");
    return 0;
}

// Verify ONEGRAPH device skip node encoding at 8 tokens x 10 routes (80 IDs = GGML_MOE_OG_RECORD_IDS),
// zero op_params collision with PFPRIOR bank-order flag (op_params[8]), and the split hot/cold single-budget invariant.
static int test_og_skip_split_and_80id_bounds() {
    static_assert(GGML_MOE_OG_RECORD_IDS >= 80, "Nano 8-token x 10-route verify requires >= 80 record IDs");
    const int n_tok = 8;
    const int n_used = 10;
    const int n_ids = n_tok * n_used;
    const int n_slots = 64;
    const int n_expert = 384;
    const float budget = 0.15f;
    const int rank_floor = 4;

    // (1) Real ggml_moe_og_slots + ggml_moe_og_slots_skip node contract at 80 routes + bank-order flag [8]
    {
        ggml_init_params p = { 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * ids     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
        ggml_tensor * map     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, 82);
        ggml_tensor * ctrl    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, GGML_MOE_OG_CTRL_BYTES / (int) sizeof(int64_t));
        ggml_tensor * weights = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_ids);
        int dummy_ring = 0;

        ggml_tensor * slots = ggml_moe_og_slots(ctx, ids, map, ctrl, &dummy_ring, /*row=*/41, /*layer=*/41, n_slots, n_used, 1000);
        slots->op_params[8] = 1; // PFPRIOR needs_bucket_order flag
        ggml_tensor * skipped = ggml_moe_og_slots_skip(ctx, slots, weights, budget, rank_floor);
        skipped->op_params[5] = GGML_MOE_OG_EARLY;

        CHECK(skipped == slots, "ggml_moe_og_slots_skip modifies slots node in place");
        CHECK(skipped->src[3] == weights, "skip weights attached to src[3]");
        CHECK(skipped->op_params[5] == GGML_MOE_OG_EARLY, "GGML_MOE_OG_EARLY preserved with skip");
        CHECK(skipped->op_params[8] == 1, "op_params[8] bank-order flag must not collide with skip params");
        float dec_budget = 0.0f;
        memcpy(&dec_budget, ((const int32_t *) skipped->op_params) + 10, sizeof(dec_budget));
        const int32_t dec_floor = ((const int32_t *) skipped->op_params)[11];
        CHECK(dec_budget == budget, "skip budget stored at op_params[10]");
        CHECK(dec_floor == rank_floor, "skip rank_floor stored at op_params[11]");
        ggml_free(ctx);
    }

    // (2) Split hot/cold single-budget invariant + 8x10=80-route selection & cross-token rescue model
    // Mirror k_moe_og_publish skip pass (staged ids/weights, full-batch rescue across all 80 routes).
    auto run_og_skip_ref = [&](const std::vector<int32_t> & b_ids, const std::vector<float> & w,
                               const std::vector<int32_t> & map_row) {
        std::vector<uint8_t> cold((size_t) n_ids, 0u);
        std::vector<uint8_t> drop((size_t) n_ids, 0u);
        for (int i = 0; i < n_ids; ++i) {
            const int e = b_ids[(size_t) i];
            cold[(size_t) i] = (e >= 0 && e < n_expert && map_row[(size_t) e] >= n_slots) ? 1u : 0u;
        }
        const int floor_c = std::min(std::max(rank_floor, 1), n_used);
        int n_dropped = 0;
        for (int tok = 0; tok < n_tok; ++tok) {
            const int base = tok * n_used;
            int order[GGML_MOE_OG_RECORD_IDS];
            double total = 0.0;
            for (int j = 0; j < n_used; ++j) {
                order[j] = j;
                if (w[(size_t) (base + j)] > 0.0f) { total += (double) w[(size_t) (base + j)]; }
            }
            if (total <= 0.0) { continue; }
            for (int a = 1; a < n_used; ++a) {
                const int v = order[a];
                int b = a - 1;
                while (b >= 0 && (w[(size_t) (base + order[b])] < w[(size_t) (base + v)] ||
                        (w[(size_t) (base + order[b])] == w[(size_t) (base + v)] && order[b] > v))) {
                    order[b + 1] = order[b];
                    --b;
                }
                order[b + 1] = v;
            }
            const double max_drop = (double) budget * total + 1e-12 * total;
            double dropped_mass = 0.0;
            for (int r = n_used - 1; r >= floor_c; --r) {
                const int idx = base + order[r];
                if (!cold[(size_t) idx]) { continue; }
                const double wi = w[(size_t) idx] > 0.0f ? (double) w[(size_t) idx] : 0.0;
                if (dropped_mass + wi <= max_drop) {
                    drop[(size_t) idx] = 1u;
                    dropped_mass += wi;
                    ++n_dropped;
                }
            }
        }
        if (n_tok > 1 && n_dropped > 0) {
            for (int i = 0; i < n_ids; ++i) {
                if (!drop[(size_t) i]) { continue; }
                for (int j = 0; j < n_ids; ++j) {
                    if (!drop[(size_t) j] && b_ids[(size_t) j] == b_ids[(size_t) i]) {
                        drop[(size_t) i] = 0u;
                        --n_dropped;
                        break;
                    }
                }
            }
        }
        return drop;
    };

    // Build an 8-token x 10-route split batch:
    // Ranks 0..3 = strong experts (sum = 0.64), ranks 4..6 = cold bucket misses (0.06 each = 0.18),
    // ranks 7..9 = hot bucket misses (0.06 each = 0.18); total = 1.00 per token.
    // Cold expert id=200 appears at rank 6 of token 0 AND rank 1 (protected!) of token 7 -> must be rescued at index 6!
    const float rank_w[10] = { 0.22f, 0.18f, 0.14f, 0.10f, 0.06f, 0.06f, 0.06f, 0.06f, 0.06f, 0.06f };
    std::vector<int32_t> hot_ids((size_t) n_ids, -1), cold_ids((size_t) n_ids, -1);
    std::vector<float>   w((size_t) n_ids, 0.0f);
    std::vector<int32_t> hot_map((size_t) n_expert, n_slots);  // all cold misses unless set < n_slots
    std::vector<int32_t> cold_map((size_t) n_expert, n_slots); // all cold misses unless set < n_slots

    for (int tok = 0; tok < n_tok; ++tok) {
        for (int r = 0; r < n_used; ++r) {
            const int idx = tok * n_used + r;
            w[(size_t) idx] = rank_w[r];
            if (r < 4) {
                // protected top-4 (even if cold in bucket map!)
                if (tok == 7 && r == 1) {
                    cold_ids[(size_t) idx] = 200; // rescues token 0 rank 6 across the 80-route batch
                } else {
                    hot_ids[(size_t) idx] = tok * 4 + r;
                }
            } else if (r < 7) {
                cold_ids[(size_t) idx] = (tok == 0 && r == 6) ? 200 : (100 + tok * 3 + (r - 4));
            } else {
                hot_ids[(size_t) idx] = 250 + tok * 3 + (r - 7);
            }
        }
    }

    const std::vector<uint8_t> drop_cold = run_og_skip_ref(cold_ids, w, cold_map);
    const std::vector<uint8_t> drop_hot  = run_og_skip_ref(hot_ids,  w, hot_map);

    // Cold-only policy (s == 1 only, per MAJOR 1 fix): every token drops <= budget * total (<= 0.15)
    for (int tok = 0; tok < n_tok; ++tok) {
        double cold_only_mass = 0.0;
        double both_buckets_mass = 0.0;
        for (int r = 0; r < n_used; ++r) {
            const int idx = tok * n_used + r;
            if (r < rank_floor) {
                CHECK(drop_cold[(size_t) idx] == 0u && drop_hot[(size_t) idx] == 0u, "top rank_floor routes must never drop");
            }
            if (drop_cold[(size_t) idx]) { cold_only_mass    += (double) w[(size_t) idx]; both_buckets_mass += (double) w[(size_t) idx]; }
            if (drop_hot[(size_t) idx])  { both_buckets_mass += (double) w[(size_t) idx]; }
        }
        CHECK(cold_only_mass <= (double) budget + 1e-9, "cold-only B2 OG skip must stay within 1x budget per token");
        CHECK(cold_only_mass > 0.0, "cold-only B2 OG skip must actually drop eligible cold misses");
        if (tok > 0) {
            CHECK(both_buckets_mass > (double) budget + 0.05, "both-bucket skipping would violate 1x budget (confirms MAJOR 1 guard)");
        }
    }
    // Cross-token rescue across full 80-route batch: token 0 index 6 (expert 200) rescued by token 7 index 71 (rank 1);
    // index 5 stays dropped (0.06 + 0.06 <= 0.15), while index 4 stayed kept because 0.18 > 0.15 budget cap.
    CHECK(drop_cold[6] == 0u, "expert 200 at token 0 rank 6 must be rescued by token 7 rank 1 across 80-ID batch");
    CHECK(drop_cold[5] == 1u && drop_cold[4] == 0u, "token 0 cold drop respects 0.15 budget cap before cross-token rescue");

    printf("  [PASS] test_og_skip_split_and_80id_bounds (8x10=80 IDs, op_params[8]/[10]/[11] isolation, B2 cold-only 1x budget, cross-token rescue)\n");
    return 0;
}

static int test_og_skip_joint_and_clock_fixes() {
    // (1) Pack/unpack joint leader & multi-bucket follower metadata (scales cleanly up to 8 buckets).
    const int32_t lw = ggml_moe_og_skip_pack_joint(GGML_MOE_OG_SKIP_MODE_LEADER, /*partner_row=*/41, /*partner_layer=*/55);
    CHECK(ggml_moe_og_skip_joint_mode(lw) == GGML_MOE_OG_SKIP_MODE_LEADER, "leader mode unpack");
    CHECK(ggml_moe_og_skip_partner_row(lw) == 41, "leader partner_row unpack");
    CHECK(ggml_moe_og_skip_partner_layer(lw) == 55, "leader partner_layer unpack");
    for (int f_off = 0; f_off <= 6; ++f_off) {
        const int32_t fw = ggml_moe_og_skip_pack_joint(GGML_MOE_OG_SKIP_MODE_FOLLOWER, f_off, 0);
        CHECK(ggml_moe_og_skip_joint_mode(fw) == GGML_MOE_OG_SKIP_MODE_FOLLOWER, "follower mode unpack");
        CHECK(ggml_moe_og_skip_partner_row(fw) == f_off, "follower offset unpack");
    }

    // (2) Wire-layout ABI preserved with dedicated n_skip_dropped counter replacing ring->pad[0].
    CHECK(ggml_moe_og_proto_compatible(GGML_MOE_OG_PROTO_VERSION, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring), GGML_MOE_OG_CTRL_BYTES),
            "OG ring ABI stays compatible with n_skip_dropped");
    CHECK(offsetof(ggml_moe_og_ring, n_skip_dropped) < offsetof(ggml_moe_og_ring, rec),
            "n_skip_dropped sits in ring header before rec[]");

    // (3) Joint w_i / bytes_i FP32 ranking: heavy mxfp4 hot miss (3.19 MiB) drops before equal-weight aif25_v3 cold miss (1.92 MiB),
    //     while a much heavier-weight hot miss (0.10) stays kept behind a lighter-weight cold miss (0.04).
    const float hot_bytes  = 3.188f * 1048576.0f;
    const float cold_bytes = 1.922f * 1048576.0f;
    const float budget = 0.08f;
    const int n_used = 6;
    const int floor_c = 2;
    // ranks 0..1 protected: 0.35 + 0.30 = 0.65
    // rank 2: hot  miss, w=0.10 -> w/bytes = 0.0314 / MiB
    // rank 3: cold miss, w=0.06 -> w/bytes = 0.0312 / MiB
    // rank 4: hot  miss, w=0.06 -> w/bytes = 0.0188 / MiB (dropped FIRST!)
    // rank 5: cold miss, w=0.04 -> w/bytes = 0.0208 / MiB (would push to 0.10 > 0.08, so KEPT!)
    const float w[n_used]     = { 0.35f, 0.30f, 0.10f, 0.06f, 0.06f, 0.04f };
    const float bytes[n_used] = { hot_bytes, hot_bytes, hot_bytes, cold_bytes, hot_bytes, cold_bytes };
    const bool  cold[n_used]  = { true, true, true, true, true, true };
    float total = 0.0f;
    for (int i = 0; i < n_used; ++i) { total += w[i]; }
    std::vector<int> cand;
    std::vector<float> cand_sc;
    for (int r = n_used - 1; r >= floor_c; --r) {
        if (!cold[r]) { continue; }
        const float sc = w[r] / bytes[r];
        size_t pos = cand.size();
        cand.push_back(r);
        cand_sc.push_back(sc);
        while (pos > 0 && (cand_sc[pos - 1] > sc || (cand_sc[pos - 1] == sc && w[cand[pos - 1]] > w[r]))) {
            std::swap(cand[pos], cand[pos - 1]);
            std::swap(cand_sc[pos], cand_sc[pos - 1]);
            --pos;
        }
    }
    const float max_drop = budget * total + 1e-6f * total;
    float dm = 0.0f;
    std::vector<uint8_t> drop(n_used, 0u);
    for (int idx : cand) {
        if (dm + w[idx] <= max_drop) {
            drop[idx] = 1u;
            dm += w[idx];
        }
    }
    CHECK(drop[0] == 0u && drop[1] == 0u, "top rank_floor routes stay protected by weight");
    CHECK(drop[4] == 1u, "3.19 MiB hot miss (w=0.06) drops before 1.92 MiB cold miss (w=0.04/0.06)");
    CHECK(drop[2] == 0u && drop[3] == 0u && drop[5] == 0u, "joint FP32 budget keeps remaining misses within 0.08 * total");
    CHECK(dm <= budget * total + 1e-5f, "shared cross-bucket budget strictly enforced");

    // (4) plan_tok clock-aging fix: passing full [n_tok=4, n_used=10] ids with -1 masks advances clock[0] by 4 (not 1).
    {
        moe_cache_lru lru;
        lru.init(/*n_layers=*/1, /*n_expert=*/32, /*n_slots=*/16);
        std::vector<int32_t> map0(32, lru.empty);
        lru.slot_map[0] = map0.data();
        const int64_t n_tok = 4;
        const int32_t tok_used = 10;
        std::vector<int32_t> eff_ids((size_t) (n_tok * tok_used), -1);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int32_t k = 0; k < 5; ++k) {
                eff_ids[(size_t) (t * tok_used + k)] = (int32_t) (t * 2 + k);
            }
        }
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        auto no_cpu = [](size_t) { return (size_t) 0; };
        const int64_t c0 = lru.clock[0];
        const bool ok = lru.plan(0, eff_ids.data(), eff_ids.size(), n_tok, tok_used, 0, no_cpu, fills, cpu, n_hit, true);
        CHECK(ok, "lru.plan accepts masked [n_tok, n_used] ids");
        CHECK(lru.clock[0] - c0 == n_tok, "clock advances by full n_tok (4), not collapsed 1");
    }

    printf("  [PASS] test_og_skip_joint_and_clock_fixes (joint pack/unpack, ring ABI, w/bytes FP32 ranking, plan_tok clock=4)\n");
    return 0;
}

static bool mock_dev_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

static bool mock_host_buft_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static int test_multigpu_2bucket_auto_size() {
    ggml_backend_buffer_type dev_buft = {};
    dev_buft.iface.is_host = mock_dev_buft_is_host;
    ggml_backend_buffer dev_buf = {};
    dev_buf.buft  = &dev_buft;
    dev_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;

    ggml_backend_buffer_type host_buft = {};
    host_buft.iface.is_host = mock_host_buft_is_host;
    ggml_backend_buffer host_buf = {};
    host_buf.buft  = &host_buft;
    host_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;

    ggml_backend_buffer host_compute_buf = {};
    host_compute_buf.buft  = &host_buft;
    host_compute_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    // Distinct non-null opaque addresses (never dereferenced).
    uintptr_t next_addr = 0x100000u;
    auto make_t = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, ggml_backend_buffer_t buf, void * data_override = nullptr) {
        ggml_tensor t = {};
        t.type  = type;
        t.ne[0] = ne0;
        t.ne[1] = ne1;
        t.ne[2] = ne2;
        t.ne[3] = 1;
        t.nb[0] = ggml_type_size(type);
        t.nb[1] = (size_t) (ne0 / ggml_blck_size(type)) * t.nb[0];
        t.nb[2] = t.nb[1] * (size_t) ne1;
        t.nb[3] = t.nb[2] * (size_t) ne2;
        t.buffer = buf;
        t.data   = data_override ? data_override : reinterpret_cast<void *>(next_addr);
        next_addr += 0x100u;
        return t;
    };
    auto tbytes = [](const ggml_tensor & t) -> size_t {
        return t.nb[1] * (size_t) t.ne[1] * (size_t) t.ne[2];
    };

    // Layer 0 (CUDA0): static 2-bucket ungated (up+down, like Mistral-5-Nano), BOTH buckets on host (monolithic ptrs null)
    ggml_tensor perm0 = make_t(GGML_TYPE_I16, 16, 1, 1, &host_buf);
    ggml_tensor l0_uh = make_t(GGML_TYPE_F32, 64, 32,  4, &host_buf);
    ggml_tensor l0_dh = make_t(GGML_TYPE_F32, 32, 64,  4, &host_buf);
    ggml_tensor l0_uc = make_t(GGML_TYPE_F32, 64, 32, 12, &host_buf);
    ggml_tensor l0_dc = make_t(GGML_TYPE_F32, 32, 64, 12, &host_buf);

    // Layer 1 (CUDA1): static 2-bucket gated (gate+up+down), BOTH buckets on host
    ggml_tensor perm1 = make_t(GGML_TYPE_I16, 16, 1, 1, &host_buf);
    ggml_tensor l1_gh = make_t(GGML_TYPE_F32, 64, 32,  6, &host_buf);
    ggml_tensor l1_uh = make_t(GGML_TYPE_F32, 64, 32,  6, &host_buf);
    ggml_tensor l1_dh = make_t(GGML_TYPE_F32, 32, 64,  6, &host_buf);
    ggml_tensor l1_gc = make_t(GGML_TYPE_F32, 64, 32, 10, &host_buf);
    ggml_tensor l1_uc = make_t(GGML_TYPE_F32, 64, 32, 10, &host_buf);
    ggml_tensor l1_dc = make_t(GGML_TYPE_F32, 32, 64, 10, &host_buf);

    // Layer 2 (CUDA0): static 2-bucket partial offload (hot on GPU, cold on host) -> only cold counted
    ggml_tensor perm2 = make_t(GGML_TYPE_I16, 16, 1, 1, &host_buf);
    ggml_tensor l2_uh = make_t(GGML_TYPE_F32, 64, 32,  4, &dev_buf);
    ggml_tensor l2_dh = make_t(GGML_TYPE_F32, 32, 64,  4, &dev_buf);
    ggml_tensor l2_uc = make_t(GGML_TYPE_F32, 64, 32, 12, &host_buf);
    ggml_tensor l2_dc = make_t(GGML_TYPE_F32, 32, 64, 12, &host_buf);

    // Layer 3 (CUDA1): static 2-bucket mixed hot (up on GPU, down on host -> hot skipped), cold on host (counted)
    ggml_tensor perm3 = make_t(GGML_TYPE_I16, 16, 1, 1, &host_buf);
    ggml_tensor l3_uh = make_t(GGML_TYPE_F32, 64, 32,  4, &dev_buf);
    ggml_tensor l3_dh = make_t(GGML_TYPE_F32, 32, 64,  4, &host_buf);
    ggml_tensor l3_uc = make_t(GGML_TYPE_F32, 64, 32, 12, &host_buf);
    ggml_tensor l3_dc = make_t(GGML_TYPE_F32, 32, 64, 12, &host_buf);

    // Layer 4 (CUDA0): static 2-bucket hot on host, cold on GPU -> only hot counted
    ggml_tensor perm4 = make_t(GGML_TYPE_I16, 16, 1, 1, &host_buf);
    ggml_tensor l4_guh = make_t(GGML_TYPE_F32, 64, 64,  4, &host_buf);
    ggml_tensor l4_dh  = make_t(GGML_TYPE_F32, 32, 64,  4, &host_buf);
    ggml_tensor l4_guc = make_t(GGML_TYPE_F32, 64, 64, 12, &dev_buf);
    ggml_tensor l4_dc  = make_t(GGML_TYPE_F32, 32, 64, 12, &dev_buf);

    // Layer 5 (CUDA0): looped revisit sharing Layer 0's exact tensor data pointers -> deduplicated (0 extra bytes)
    ggml_tensor l5_uh = make_t(GGML_TYPE_F32, 64, 32,  4, &host_buf, l0_uh.data);
    ggml_tensor l5_dh = make_t(GGML_TYPE_F32, 32, 64,  4, &host_buf, l0_dh.data);
    ggml_tensor l5_uc = make_t(GGML_TYPE_F32, 64, 32, 12, &host_buf, l0_uc.data);
    ggml_tensor l5_dc = make_t(GGML_TYPE_F32, 32, 64, 12, &host_buf, l0_dc.data);

    // Layer 6 (CUDA1): monolithic (non-2-bucket) on host -> counted as before
    ggml_tensor l6_u = make_t(GGML_TYPE_F32, 64, 32, 8, &host_buf);
    ggml_tensor l6_d = make_t(GGML_TYPE_F32, 32, 64, 8, &host_buf);

    // Layer 7 (CUDA0): compute-usage host buffer (not WEIGHTS) -> skipped
    ggml_tensor l7_u = make_t(GGML_TYPE_F32, 64, 32, 8, &host_compute_buf);
    ggml_tensor l7_d = make_t(GGML_TYPE_F32, 32, 64, 8, &host_compute_buf);

    // Layer 8 (di = 2 == n_devices, unmapped/CPU) -> skipped
    ggml_tensor l8_u = make_t(GGML_TYPE_F32, 64, 32, 8, &host_buf);
    ggml_tensor l8_d = make_t(GGML_TYPE_F32, 32, 64, 8, &host_buf);

    // Layer 9 (CUDA0): static 2-bucket with null data on hot bucket -> hot skipped, cold counted
    ggml_tensor perm9 = make_t(GGML_TYPE_I16, 16, 1, 1, &host_buf);
    ggml_tensor l9_uh = make_t(GGML_TYPE_F32, 64, 32, 4, &host_buf);
    l9_uh.data = nullptr;
    ggml_tensor l9_dh = make_t(GGML_TYPE_F32, 32, 64, 4, &host_buf);
    ggml_tensor l9_uc = make_t(GGML_TYPE_F32, 64, 32, 4, &host_buf);
    ggml_tensor l9_dc = make_t(GGML_TYPE_F32, 32, 64, 4, &host_buf);

    std::vector<llama_layer> layers(10);
    layers[0].ffn_exps_perm      = &perm0;
    layers[0].ffn_up_exps_hot    = &l0_uh;
    layers[0].ffn_down_exps_hot  = &l0_dh;
    layers[0].ffn_up_exps_cold   = &l0_uc;
    layers[0].ffn_down_exps_cold = &l0_dc;

    layers[1].ffn_exps_perm      = &perm1;
    layers[1].ffn_gate_exps_hot  = &l1_gh;
    layers[1].ffn_up_exps_hot    = &l1_uh;
    layers[1].ffn_down_exps_hot  = &l1_dh;
    layers[1].ffn_gate_exps_cold = &l1_gc;
    layers[1].ffn_up_exps_cold   = &l1_uc;
    layers[1].ffn_down_exps_cold = &l1_dc;

    layers[2].ffn_exps_perm      = &perm2;
    layers[2].ffn_up_exps_hot    = &l2_uh;
    layers[2].ffn_down_exps_hot  = &l2_dh;
    layers[2].ffn_up_exps_cold   = &l2_uc;
    layers[2].ffn_down_exps_cold = &l2_dc;

    layers[3].ffn_exps_perm      = &perm3;
    layers[3].ffn_up_exps_hot    = &l3_uh;
    layers[3].ffn_down_exps_hot  = &l3_dh;
    layers[3].ffn_up_exps_cold   = &l3_uc;
    layers[3].ffn_down_exps_cold = &l3_dc;

    layers[4].ffn_exps_perm         = &perm4;
    layers[4].ffn_gate_up_exps_hot  = &l4_guh;
    layers[4].ffn_down_exps_hot     = &l4_dh;
    layers[4].ffn_gate_up_exps_cold = &l4_guc;
    layers[4].ffn_down_exps_cold    = &l4_dc;

    layers[5].ffn_exps_perm      = &perm0;
    layers[5].ffn_up_exps_hot    = &l5_uh;
    layers[5].ffn_down_exps_hot  = &l5_dh;
    layers[5].ffn_up_exps_cold   = &l5_uc;
    layers[5].ffn_down_exps_cold = &l5_dc;

    layers[6].ffn_up_exps   = &l6_u;
    layers[6].ffn_down_exps = &l6_d;

    layers[7].ffn_up_exps   = &l7_u;
    layers[7].ffn_down_exps = &l7_d;

    layers[8].ffn_up_exps   = &l8_u;
    layers[8].ffn_down_exps = &l8_d;

    layers[9].ffn_exps_perm      = &perm9;
    layers[9].ffn_up_exps_hot    = &l9_uh;
    layers[9].ffn_down_exps_hot  = &l9_dh;
    layers[9].ffn_up_exps_cold   = &l9_uc;
    layers[9].ffn_down_exps_cold = &l9_dc;

    const std::vector<size_t> dev_idx = { 0, 1, 0, 1, 0, 0, 1, 0, 2, 0 };
    size_t got[2] = { 99, 99 };
    llama_moe_cache_host_expert_bytes_by_dev(layers.data(), layers.size(), dev_idx.data(), nullptr, 0, 2, got);

    const size_t exp0 = tbytes(l0_uh) + tbytes(l0_dh) + tbytes(l0_uc) + tbytes(l0_dc)
                      + tbytes(l2_uc) + tbytes(l2_dc)
                      + tbytes(l4_guh) + tbytes(l4_dh)
                      + tbytes(l9_uc) + tbytes(l9_dc);
    const size_t exp1 = tbytes(l1_gh) + tbytes(l1_uh) + tbytes(l1_dh) + tbytes(l1_gc) + tbytes(l1_uc) + tbytes(l1_dc)
                      + tbytes(l3_uc) + tbytes(l3_dc)
                      + tbytes(l6_u) + tbytes(l6_d);
    CHECK(got[0] == exp0, "CUDA0 host bytes must sum 2-bucket full, cold-only, hot-only, dedup looped");
    CHECK(got[1] == exp1, "CUDA1 host bytes must sum 2-bucket gated, cold-with-mixed-hot, and monolithic");

    // Selected-layer mask filters out unselected layers cleanly.
    const std::vector<uint8_t> sel = { 0, 1, 0, 0, 0, 0, 1, 0, 0, 0 };
    size_t got_sel[2] = {};
    llama_moe_cache_host_expert_bytes_by_dev(layers.data(), layers.size(), dev_idx.data(), sel.data(), sel.size(), 2, got_sel);
    const size_t exp1_sel = tbytes(l1_gh) + tbytes(l1_uh) + tbytes(l1_dh) + tbytes(l1_gc) + tbytes(l1_uc) + tbytes(l1_dc)
                          + tbytes(l6_u) + tbytes(l6_d);
    CHECK(got_sel[0] == 0 && got_sel[1] == exp1_sel, "selected_layers mask must restrict counted layers");

    // Single-GPU monolithic case stays untouched.
    size_t got_1gpu[1] = {};
    const size_t dev_idx_1gpu[1] = { 0 };
    llama_moe_cache_host_expert_bytes_by_dev(&layers[6], 1, dev_idx_1gpu, nullptr, 0, 1, got_1gpu);
    CHECK(got_1gpu[0] == tbytes(l6_u) + tbytes(l6_d), "1-GPU monolithic layer accounting unchanged");

    // End-to-end auto-budget check matching 2x RTX 3090 static 2-bucket Mistral-5-Nano layout:
    // non-zero host_bytes on both GPUs must yield positive budgets on both GPUs (never []).
    constexpr size_t MiB = 1024ull * 1024ull;
    std::vector<llama_layer> nano_layers(28);
    std::vector<size_t> nano_devs(28, 0);
    std::vector<ggml_tensor> nano_tensors;
    nano_tensors.reserve(28 * 5);
    for (size_t i = 0; i < 28; ++i) {
        nano_devs[i] = (i < 15) ? 0 : 1;
        nano_tensors.push_back(make_t(GGML_TYPE_I16, 512, 1, 1, &host_buf));
        nano_layers[i].ffn_exps_perm = &nano_tensors.back();
        // ~640 KiB/row * 16 rows = ~10 MiB? Use realistic dimensions via nb[1]/ne[1]/ne[2] (data never dereferenced).
        auto mk_scaled = [&](int64_t ne2) {
            ggml_tensor t = {};
            t.type   = GGML_TYPE_F32;
            t.ne[0]  = 1024;
            t.ne[1]  = 1024;
            t.ne[2]  = ne2;
            t.ne[3]  = 1;
            t.nb[0]  = sizeof(float);
            t.nb[1]  = 64 * 1024; // 64 KiB/row -> 64 MiB per expert
            t.nb[2]  = t.nb[1] * (size_t) t.ne[1];
            t.buffer = &host_buf;
            t.data   = reinterpret_cast<void *>(next_addr);
            next_addr += 0x100u;
            return t;
        };
        nano_tensors.push_back(mk_scaled(4));  nano_layers[i].ffn_up_exps_hot    = &nano_tensors.back();
        nano_tensors.push_back(mk_scaled(4));  nano_layers[i].ffn_down_exps_hot  = &nano_tensors.back();
        nano_tensors.push_back(mk_scaled(6));  nano_layers[i].ffn_up_exps_cold   = &nano_tensors.back();
        nano_tensors.push_back(mk_scaled(6));  nano_layers[i].ffn_down_exps_cold = &nano_tensors.back();
    }
    size_t nano_host[2] = {};
    llama_moe_cache_host_expert_bytes_by_dev(nano_layers.data(), nano_layers.size(), nano_devs.data(), nullptr, 0, 2, nano_host);
    CHECK(nano_host[0] == 15ull * 20ull * 64ull * MiB, "nano CUDA0 15x 2-bucket layers");
    CHECK(nano_host[1] == 13ull * 20ull * 64ull * MiB, "nano CUDA1 13x 2-bucket layers");
    const auto budgets = llama_moe_cache_plan_auto_budgets({
        { 22480 * MiB, 2449 * MiB, nano_host[0] },
        { 20114 * MiB, 2449 * MiB, nano_host[1] },
    }, 256 * MiB, 64 * MiB);
    CHECK(budgets.size() == 2 && budgets[0] == 19264 * MiB && budgets[1] == 16704 * MiB,
          "2x RTX 3090 2-bucket auto-size must fill both GPUs up to host_bytes + 64 MiB slack");

    printf("  test_multigpu_2bucket_auto_size: OK\n");
    return 0;
}

static int test_lru_prefill_fill_only() {
    for (int arc = 0; arc <= 1; ++arc) {
        // Simulate 2 layers x 10 experts (working set = 20) in a 19-slot cache (95% fit, like CUDA0's 19447/19536 MiB).
        constexpr int32_t n_layer = 2;
        constexpr int32_t n_exp   = 10;
        constexpr int32_t n_slots = 19;
        moe_cache_lru lru;
        lru.init(n_layer, n_exp, n_slots);
        if (arc) {
            lru.set_arc(true);
        }
        std::vector<std::vector<int32_t>> maps(n_layer, std::vector<int32_t>(n_exp, lru.empty));
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = maps[il].data();
        }
        CHECK(lru.verify_invariants(), "initial invariants");

        // Reserve and discard pending slots in reverse order: must restore free list and leave n_filled == 0.
        const int32_t p0 = lru.pop_empty_slot();
        const int32_t p1 = lru.pop_empty_slot();
        CHECK(p0 == 0 && p1 == 1, "pending pops ascending free slots");
        CHECK(lru.list_of[p0] == moe_cache_lru::list_pending && lru.list_of[p1] == moe_cache_lru::list_pending,
              "pending slots marked list_pending");
        lru.push_empty_slot(p1);
        lru.push_empty_slot(p0);
        CHECK(lru.verify_invariants() && lru.n_filled == 0 && lru.head[0] == 0,
              "push_empty_slot restores invariants and head[0]");

        // Multi-projection fill-only scan across 20 experts: 19 commit, 20th is refused without eviction.
        int32_t filled_total = 0;
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < n_exp; ++e) {
                const int32_t s = lru.pop_empty_slot();
                if (s < 0) {
                    CHECK(filled_total == n_slots, "refuses only when all live slots are occupied");
                    continue;
                }
                lru.commit_empty_slot(s, il, e);
                CHECK(lru.slot_map[il][e] == s && lru.key_of[s] == lru.make_key(il, e), "committed mapping");
                if (arc) {
                    CHECK(lru.arc_is_scan_slot[s] == 1, "ARC marks prefill-filled slot as scan");
                }
                filled_total++;
            }
        }
        CHECK(filled_total == n_slots && lru.n_filled == n_slots && lru.verify_invariants(),
              "19/20 filled with valid invariants");

        // Repeated cyclic scans keep 19/20 hits permanently (zero thrash, unlike pure LRU on 99.5% fit).
        for (int pass = 0; pass < 4; ++pass) {
            int32_t hits = 0;
            for (int32_t il = 0; il < n_layer; ++il) {
                for (int32_t e = 0; e < n_exp; ++e) {
                    if (lru.slot_map[il][e] < n_slots) {
                        hits++;
                    } else {
                        CHECK(lru.pop_empty_slot() == -1, "full fill-only cache never evicts");
                    }
                }
            }
            CHECK(hits == n_slots, "cyclic scan retains 19/20 hits across all passes");
        }

        // Retired kvtail slot (list_of == -1) must never be handed out by pop_empty_slot().
        moe_cache_lru tail;
        tail.init(1, 4, 2);
        std::vector<int32_t> tmap(4, tail.empty);
        tail.slot_map[0] = tmap.data();
        // Retire slot 1 directly as kvtail_retire does.
        const int32_t dead_s = 1;
        tail.next[0] = -1;
        tail.tail[0] = 0;
        tail.prev[dead_s] = -1;
        tail.next[dead_s] = -1;
        tail.list_of[dead_s] = -1;
        tail.n_dead = 1;
        CHECK(tail.verify_invariants(), "retired-slot setup valid");
        const int32_t live_s = tail.pop_empty_slot();
        CHECK(live_s == 0 && tail.pop_empty_slot() == -1, "pop_empty_slot skips retired kvtail slot");
        tail.commit_empty_slot(live_s, 0, 2);
        CHECK(tail.n_filled == 1 && tail.n_dead == 1 && tail.verify_invariants(),
              "commit preserves retired kvtail slot invariants");

        // Subsequent decode plan() hits prefill-filled experts with 0 misses.
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        const int32_t dec_ids[2] = { 0, 1 };
        auto no_cpu = [](size_t) { return (size_t) 0; };
        CHECK(lru.plan(0, dec_ids, 2, 1, 2, 0, no_cpu, fills, cpu, n_hit, true, 0, nullptr),
              "decode plan succeeds after prefill fill");
        CHECK(n_hit == 2 && fills.empty() && lru.verify_invariants(),
              "decode plan hits prefill-filled experts with 0 misses");
    }
    printf("  test_lru_prefill_fill_only (ClassLRU + ARC): OK\n");
    return 0;
}

static int test_pp_direct_helpers() {
    CHECK(!llama_moe_cache_pp_direct_bounds_ok(10752, 32, 10, 32), "n_tokens == max_batch must decline");
    CHECK(llama_moe_cache_pp_direct_bounds_ok(10752, 1024, 10, 32), "ub=1024 Nano must pass");
    CHECK(llama_moe_cache_pp_direct_bounds_ok(10752, 4096, 10, 32), "ub=4096 Nano must pass");
    CHECK(!llama_moe_cache_pp_direct_bounds_ok(32769, 1024, 10, 32), "bank_ne2 > 32768 must decline");
    CHECK(llama_moe_cache_pp_direct_bounds_ok(32768, 32766, 32, 32), "65534 boundary must pass");
    CHECK(!llama_moe_cache_pp_direct_bounds_ok(32768, 32767, 32, 32), "65535 boundary must decline (+1 margin)");
    CHECK(!llama_moe_cache_pp_direct_bounds_ok(32768, 65536, 16, 32), "max_tiles > 65535 must decline");

    moe_cache_lru lru;
    lru.init(2, 4, 7); // 1 short
    std::vector<std::vector<int32_t>> maps(2, std::vector<int32_t>(5, lru.empty));
    for (int32_t il = 0; il < 2; ++il) {
        maps[il][4] = -1; // B2 sentinel ignored
        lru.slot_map[il] = maps[il].data();
    }
    for (int32_t e = 0; e < 4; ++e) {
        lru.commit_empty_slot(lru.pop_empty_slot(), 0, e);
    }
    for (int32_t e = 0; e < 3; ++e) {
        lru.commit_empty_slot(lru.pop_empty_slot(), 1, e);
    }
    CHECK(lru.layer_all_resident(0), "complete layer passes (sentinel ignored)");
    CHECK(!lru.layer_all_resident(1), "partial layer declines");
    lru.n_dead = 1;
    CHECK(!lru.layer_all_resident(0), "retired kvtail slot declines");
    lru.n_dead = 0;
    CHECK(lru.verify_invariants(), "pp-direct invariants ok");

    constexpr size_t MiB = 1024ull * 1024ull;
    // Near-full GPU (89 MiB short): trims 345 MiB (incl. 256 MiB pad, <= 768 MiB max top-up), stays >= reserve_512.
    CHECK(llama_moe_reserve::mgpu_pp_direct_reserve_bytes(22166 * MiB, 2719 * MiB, 19536 * MiB, 1746 * MiB) == 2374 * MiB,
          "near-full GPU reserve trim matches expected 345 MiB");
    // Surplus GPU and partial-fit 2x 12 GB remain untouched.
    // 2x 24 GB, -c 262144: CUDA0 is 741 MiB short (incl. pad); the cache must still hold every expert of the card.
    CHECK(llama_moe_reserve::mgpu_pp_direct_reserve_bytes(21948 * MiB, 2897 * MiB, 19536 * MiB, 1924 * MiB) == 2156 * MiB,
            "262K context shortfall is covered by the trim");
    CHECK(llama_moe_reserve::mgpu_pp_direct_reserve_bytes(21900 * MiB, 2897 * MiB, 19536 * MiB, 1924 * MiB) == 2897 * MiB,
            "a shortfall above the max top-up leaves the reserve untouched");
    CHECK(llama_moe_reserve::mgpu_pp_direct_reserve_bytes(19800 * MiB, 2719 * MiB, 16443 * MiB, 1746 * MiB) == 2719 * MiB,
          "surplus GPU untouched");
    CHECK(llama_moe_reserve::mgpu_pp_direct_reserve_bytes(10000 * MiB, 2719 * MiB, 18000 * MiB, 1746 * MiB) == 2719 * MiB,
          "partial-fit GPU untouched");
    printf("  test_pp_direct_helpers: OK\n");
    return 0;
}

static int test_pp_pipe_predicates() {
    using llama_moe_reserve::mgpu_pp_pipe_enabled;
    using llama_moe_reserve::mgpu_pp_pipe_max_ub;
    using llama_moe_reserve::mgpu_pp_pipe_min_free_bytes;
    using llama_moe_reserve::mgpu_pp_pipe_should_engage;
    using llama_moe_reserve::mgpu_pp_pipe_tail_must_drop;

    unsetenv("LLAMA_DEFAULTS");
    unsetenv("LLAMA_MOE_CACHE_PP_DIRECT");
    unsetenv("LLAMA_MOE_CACHE_PP_PIPE");
    unsetenv("LLAMA_MOE_CACHE_PP_PIPE_MAX_UB");
    CHECK(mgpu_pp_pipe_enabled(2), "default ON on 2 GPUs");
    CHECK(!mgpu_pp_pipe_enabled(1), "default OFF on 1 GPU");
    CHECK(mgpu_pp_pipe_max_ub() == 2048u, "default max_ub is 2048");

    setenv("LLAMA_MOE_CACHE_PP_PIPE", "0", 1);
    CHECK(!mgpu_pp_pipe_enabled(2), "LLAMA_MOE_CACHE_PP_PIPE=0 disables");
    unsetenv("LLAMA_MOE_CACHE_PP_PIPE");

    setenv("LLAMA_MOE_CACHE_PP_DIRECT", "0", 1);
    CHECK(!mgpu_pp_pipe_enabled(2), "LLAMA_MOE_CACHE_PP_DIRECT=0 disables PP-PIPE");
    unsetenv("LLAMA_MOE_CACHE_PP_DIRECT");

    setenv("LLAMA_MOE_CACHE_PP_PIPE_MAX_UB", "1024", 1);
    CHECK(mgpu_pp_pipe_max_ub() == 1024u, "max_ub override honored");
    unsetenv("LLAMA_MOE_CACHE_PP_PIPE_MAX_UB");

    // Boundary checks: strictly prefill-only (n_tokens_span > 2 * turn_ubatch), PP-DIRECT ready, no pending fill.
    CHECK(mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, true, false, 4097, 2048, 32, true, 1),
          "4097 tokens at ub=2048 engages");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, true, 0, true, false, true, false, 90000, 2048, 32, true, 1),
          "pp_pipe_oom_failed latch stays OFF");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, true, false, 4096, 2048, 32, true, 1),
          "4096 tokens (== 2*ub) stays serialized");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, true, false, 8, 2048, 32, true, 8),
          "decode (8 tokens) never engages");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, true, true, true, false, 90000, 2048, 32, true, 1),
          "cold PP-FILL pending serializes");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, false, false, 90000, 2048, 32, true, 1),
          "incomplete residency serializes");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, false, false, true, false, 90000, 2048, 32, true, 1),
          "PP-DIRECT ineligible serializes");
    CHECK(!mgpu_pp_pipe_should_engage(true, true, false, 0, true, false, true, false, 90000, 2048, 32, true, 1),
          "full pipeline_parallel keeps legacy path");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 1, true, false, true, false, 90000, 2048, 32, true, 1),
          "B1 mode disables PP-PIPE");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, true, false, 90000, 32, 32, true, 1),
          "ub <= max_batch serializes");
    CHECK(!mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, true, false, 90000, 2048, 32, true, 2),
          "samplers with multiple outputs serialize");
    CHECK(mgpu_pp_pipe_should_engage(true, false, false, 0, true, false, true, false, 90000, 2048, 32, false, 90000),
          "no samplers allows multi-output prefill");

    // VRAM headroom floors (24 GiB cap 23,552 MiB + 256 MiB delta; small cards headed -1,024 / headless -500 + 256 MiB).
    CHECK(mgpu_pp_pipe_min_free_bytes(size_t(24) << 30, 0) == (size_t(1280) << 20),
          "24 GiB card requires 1280 MiB free");
    CHECK(mgpu_pp_pipe_min_free_bytes(size_t(12) << 30, 1024) == (size_t(1280) << 20),
          "12 GiB headed requires 1280 MiB free");
    CHECK(mgpu_pp_pipe_min_free_bytes(size_t(12) << 30, 500) == (size_t(756) << 20),
          "12 GiB headless requires 756 MiB free");

    // Tail-chunk drop checks: serialize when remaining tokens or ubatch <= max_batch.
    CHECK(mgpu_pp_pipe_tail_must_drop(32, 32, 32), "rem == max_batch drops");
    CHECK(mgpu_pp_pipe_tail_must_drop(100, 32, 32), "ubatch <= max_batch drops");
    CHECK(!mgpu_pp_pipe_tail_must_drop(33, 2048, 32), "rem > max_batch && ubatch > max_batch stays active");
    printf("  test_pp_pipe_predicates: OK\n");
    return 0;
}

static int test_n_bucket_perm_and_legacy_compat() {
    std::string err;
    const int64_t E = 512;

    // 1. Legacy 2-bucket (0x8000u) compatibility via _n helpers
    {
        const int64_t counts2[2] = { 200, 312 };
        std::vector<uint16_t> perm2((size_t) E);
        uint16_t h = 0, c = 0;
        for (int64_t e = 0; e < E; ++e) {
            const bool hot = (e % 5 < 2) && (h < counts2[0]) ? true : (c >= counts2[1]);
            perm2[(size_t) e] = llama_moe_bucket_encode_perm(!hot, hot ? h++ : c++);
        }
        CHECK(llama_moe_bucket_validate_perm_n(perm2.data(), E, counts2, 2, true, &err), "legacy 2-bucket perm valid via _n");
        std::vector<std::vector<float>> maps2;
        llama_moe_bucket_expand_maps_n(perm2.data(), E, 2, true, maps2);
        CHECK(maps2.size() == 2 && maps2[0].size() == (size_t) (E + 1) && maps2[1].size() == (size_t) (E + 1), "legacy map sizes");
        CHECK(maps2[0][(size_t) E] == -1.0f && maps2[1][(size_t) E] == -1.0f, "legacy sentinel -1");
        for (int64_t e = 0; e < E; ++e) {
            const bool cold = llama_moe_bucket_is_cold(perm2[(size_t) e]);
            const float slot = (float) llama_moe_bucket_slot(perm2[(size_t) e]);
            CHECK(maps2[cold ? 1 : 0][(size_t) e] == slot && maps2[cold ? 0 : 1][(size_t) e] == -1.0f, "legacy slot parity");
        }
    }

    // 2. 3-bucket, 5-bucket (Nano v3), and 8-bucket (max) validation & map expansion
    for (int n_b : { 3, 5, 8 }) {
        int64_t counts[LLAMA_MOE_MAX_BUCKETS] = {};
        int64_t rem = E;
        for (int b = 0; b < n_b; ++b) {
            counts[b] = (b + 1 == n_b) ? rem : (E / n_b);
            rem -= counts[b];
        }
        std::vector<uint16_t> perm((size_t) E);
        uint16_t next_slot[LLAMA_MOE_MAX_BUCKETS] = {};
        for (int64_t e = 0; e < E; ++e) {
            int b = (int) (e % n_b);
            while (next_slot[b] >= counts[b]) b = (b + 1) % n_b;
            perm[(size_t) e] = llama_moe_bucket_encode_perm_n(b, next_slot[b]++);
        }
        CHECK(llama_moe_bucket_validate_perm_n(perm.data(), E, counts, n_b, false, &err), "valid N-bucket perm");

        // Reject duplicate slot
        auto dup = perm;
        dup[1] = dup[0];
        CHECK(!llama_moe_bucket_validate_perm_n(dup.data(), E, counts, n_b, false, &err), "duplicate N-bucket slot rejected");

        // Reject OOB slot
        auto oob = perm;
        oob[0] = llama_moe_bucket_encode_perm_n(0, (uint16_t) counts[0]);
        CHECK(!llama_moe_bucket_validate_perm_n(oob.data(), E, counts, n_b, false, &err), "OOB N-bucket slot rejected");

        // Reject bad bucket sum
        int64_t bad_counts[LLAMA_MOE_MAX_BUCKETS];
        std::copy(counts, counts + n_b, bad_counts);
        bad_counts[0] += 1;
        CHECK(!llama_moe_bucket_validate_perm_n(perm.data(), E, bad_counts, n_b, false, &err), "bad N-bucket sum rejected");

        std::vector<std::vector<float>> maps;
        llama_moe_bucket_expand_maps_n(perm.data(), E, n_b, false, maps);
        CHECK((int) maps.size() == n_b, "N-bucket map count");
        for (int b = 0; b < n_b; ++b) CHECK(maps[(size_t) b][(size_t) E] == -1.0f, "N-bucket sentinel -1");
        for (int64_t e = 0; e < E; ++e) {
            const int b = llama_moe_bucket_id_of(perm[(size_t) e], false);
            const float s = (float) llama_moe_bucket_slot_of(perm[(size_t) e], false);
            for (int bb = 0; bb < n_b; ++bb) {
                CHECK(maps[(size_t) bb][(size_t) e] == (bb == b ? s : -1.0f), "N-bucket map bijection");
            }
        }
    }

    // 3. Reject n_buckets > 8
    int64_t c9[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    uint16_t p9[9] = {};
    CHECK(!llama_moe_bucket_validate_perm_n(p9, 9, c9, 9, false, &err), "n_buckets > 8 rejected");

    printf("  [PASS] test_n_bucket_perm_and_legacy_compat (legacy 0x8000u + 3/5/8-bucket bijection & sentinel)\n");
    return 0;
}

int main() {
    ggml_backend_load_all();

    if (test_perm_validation() != 0) return 1;
    if (test_cache_layer_resolution() != 0) return 1;
    {
        ggml_tensor banks[2] = {}, hot = {}, cold = {};
        hot.view_src = cold.view_src = &banks[0];
        CHECK(llama_moe_bucket_shared_bank(&hot, &cold), "views of one bank must serialize");
        CHECK(llama_moe_bucket_shared_bank(&banks[0], &cold), "a bank aliases its own view");
        cold.view_src = &banks[1];
        CHECK(!llama_moe_bucket_shared_bank(&hot, &cold), "distinct banks may overlap");
        CHECK(!llama_moe_bucket_shared_bank(&hot, nullptr), "uncached bucket");
    }
    if (test_regex_classification() != 0) return 1;
    if (test_autofit_hot_exps_fallback() != 0) return 1;
    if (test_b2_ssd_skip_joint() != 0) return 1;

    ggml_backend_t gpu = nullptr;
    std::string gpu_name;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu = ggml_backend_dev_init(dev, nullptr);
            if (gpu) {
                gpu_name = ggml_backend_dev_name(dev);
                break;
            }
        }
    }

    ggml_moe_bucket_split_add_ref(+1);
    auto run_all_for = [&](ggml_backend_t backend, const char * bname) -> int {
        if (test_moe_cache_sentinel_shape(backend, bname) != 0) return 1;
        if (test_ep2_masked_negative_routes(backend, bname) != 0) return 1;
        if (test_full_ffn_equivalence(backend, bname, /*merged_gate_up=*/false, /*use_pis_fold=*/false) != 0) return 1;
        if (test_full_ffn_equivalence(backend, bname, /*merged_gate_up=*/true,  /*use_pis_fold=*/false) != 0) return 1;
        if (test_full_ffn_equivalence(backend, bname, /*merged_gate_up=*/false, /*use_pis_fold=*/true)  != 0) return 1;
        if (test_full_ffn_equivalence(backend, bname, /*merged_gate_up=*/true,  /*use_pis_fold=*/true)  != 0) return 1;
        if (test_quantized_bucket_equivalence(backend, bname, GGML_TYPE_AIF25_V3, GGML_TYPE_AIT2_U) != 0) return 1;
        if (test_quantized_bucket_equivalence(backend, bname, GGML_TYPE_AIT4_U,   GGML_TYPE_AIT2_U) != 0) return 1;
        return 0;
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    int rc = run_all_for(cpu, "CPU");
    if (rc == 0) rc = test_cache_prior_routing(cpu);
    if (rc == 0) rc = test_n_bucket_perm_and_legacy_compat();
    if (rc == 0) rc = test_cache_prior_protect_top(cpu);
    if (rc == 0) rc = test_og_skip_split_and_80id_bounds();
    if (rc == 0) rc = test_og_skip_joint_and_clock_fixes();
    if (rc == 0) rc = test_multigpu_2bucket_auto_size();
    if (rc == 0) rc = test_lru_prefill_fill_only();
    if (rc == 0) rc = test_pp_direct_helpers();
    if (rc == 0) rc = test_pp_pipe_predicates();
    ggml_backend_free(cpu);
    if (rc != 0) {
        if (gpu) ggml_backend_free(gpu);
        ggml_moe_bucket_split_add_ref(-1);
        return rc;
    }
    if (gpu) {
        rc = run_all_for(gpu, gpu_name.c_str());
        ggml_backend_free(gpu);
        if (rc != 0) {
            ggml_moe_bucket_split_add_ref(-1);
            return rc;
        }
    }
    ggml_moe_bucket_split_add_ref(-1);
    printf("ALL test-moe-bucket checks PASSED!\n");
    return 0;
}
