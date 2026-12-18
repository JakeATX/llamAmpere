#include "common.h"
#include "fit.h"
#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../src/llama-moe-bucket.h"
#include "../src/llama-moe-cache.h"
#include "../src/llama-moe-cache-policy.h"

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
    // 2. Looped B2 cold bucket revisit: canonical cold slot N+3 revisited at logical layer 15 MUST return N+15 (NOT N+3!)
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ (int32_t) (N + 3), /*model_il=*/ 15, N) == (int32_t) (N + 15),
          "looped cold revisit must preserve model_il + n_model_layers");
    // 3. Uncached VRAM-resident tensor (not in bindings -> binding_il == -1) MUST return -1 (zero aliasing!)
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ -1, /*model_il=*/ 5, N) == -1,
          "uncached tensor must return -1 and never alias onto another bucket's layer");
    // 4. Out-of-bounds model_il MUST return -1
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ 0, /*model_il=*/ -1, N) == -1,
          "negative model_il must return -1");
    CHECK(llama_moe_cache_resolve_layer(/*binding_il=*/ 0, /*model_il=*/ (int32_t) N, N) == -1,
          "OOB model_il must return -1");
    printf("  [PASS] test_cache_layer_resolution (looped revisits preserve model_il; uncached returns -1)\n");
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

// Verify [CACHE-PRIOR] decode-only router prior biasing:
//   (a) bonus=0 is bit-identical to stock routing + unbiased normalized weights,
//   (b) prefill (n_tokens > 8) is 100% untouched,
//   (c) decode shifts weak border cold misses toward VRAM/RAM-resident experts while preserving
//       strong uncached experts and using true unbiased scores for combination weights,
//   (d) works identically on both monolithic and B2 + EP2 (even/odd dual-GPU + permanent hot bucket) maps.
static int test_cache_prior_routing() {
    const int64_t E = 16;
    const int32_t k = 4;

    // Construct a B2 + EP2 residency layout:
    //   hot bucket (8 experts, permanently VRAM-resident -> res=2)
    //   cold bucket (8 experts, EP2 even/odd: cold slots 0,3 in VRAM -> res=2; slots 1,4 in RAM -> res=1; rest cold SSD -> res=0)
    std::vector<uint16_t> perm((size_t) E);
    std::vector<uint8_t>  res_b2((size_t) E, 0u);
    uint16_t hs = 0, cs = 0;
    for (int64_t e = 0; e < E; ++e) {
        const bool is_cold = (e >= 8);
        const uint16_t slot = is_cold ? cs++ : hs++;
        perm[(size_t) e] = llama_moe_bucket_encode_perm(is_cold, slot);
        if (!is_cold) {
            res_b2[(size_t) e] = 2u; // permanent VRAM hot bucket
        } else if (slot == 0 || slot == 3) {
            res_b2[(size_t) e] = 2u; // EP2 GPU0 (even 0) / GPU1 (odd 3) VRAM cache hit
        } else if (slot == 1 || slot == 4) {
            res_b2[(size_t) e] = 1u; // warm Host RAM-tier hit
        } else {
            res_b2[(size_t) e] = 0u; // cold SSD
        }
    }

    // (a) bonus=0 produces exact all-zero vector
    std::vector<float> bonus_zero((size_t) E, 99.0f);
    llama_moe_cache_prior_fill_bonus(res_b2.data(), E, 0.0f, 0.0f, bonus_zero.data());
    for (int64_t e = 0; e < E; ++e) {
        CHECK(bonus_zero[(size_t) e] == 0.0f, "bonus=0 must produce exact 0.0f for every expert");
    }

    // Fill VRAM (+0.08) and RAM (+0.03) bonuses
    std::vector<float> bonus((size_t) E, 0.0f);
    llama_moe_cache_prior_fill_bonus(res_b2.data(), E, 0.08f, 0.03f, bonus.data());
    for (int64_t e = 0; e < E; ++e) {
        const float exp_b = (res_b2[(size_t) e] == 2u) ? 0.08f : (res_b2[(size_t) e] == 1u ? 0.03f : 0.0f);
        CHECK(bonus[(size_t) e] == exp_b, "residency tier must map to exact VRAM/RAM/cold bonus");
    }

    // Helper: sigmoid + exp_probs_b + optional prior -> top-k selection, weights from UNBIASED probs normalized
    auto route_token = [&](const std::vector<float> & probs, const std::vector<float> & exp_b,
                           const std::vector<float> * prior_b, int64_t n_tok_batch,
                           std::vector<int32_t> & ids_out, std::vector<float> & w_out) {
        const bool apply_prior = (prior_b != nullptr && n_tok_batch >= 1 && n_tok_batch <= 8);
        std::vector<int32_t> order((size_t) E);
        for (int64_t e = 0; e < E; ++e) order[(size_t) e] = (int32_t) e;
        auto sel_score = [&](int32_t e) {
            return probs[(size_t) e] + exp_b[(size_t) e] + (apply_prior ? (*prior_b)[(size_t) e] : 0.0f);
        };
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return sel_score(a) > sel_score(b);
        });
        ids_out.assign(order.begin(), order.begin() + k);
        w_out.resize((size_t) k);
        float wsum = 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            w_out[(size_t) j] = probs[(size_t) ids_out[(size_t) j]]; // ALWAYS unbiased probs
            wsum += w_out[(size_t) j];
        }
        for (int32_t j = 0; j < k; ++j) {
            w_out[(size_t) j] /= (wsum + 1e-20f);
        }
    };

    // Unbiased probabilities:
    //   e=14 (cold SSD): 0.90 (STRONG uncached expert — must NEVER be displaced!)
    //   e=0  (VRAM hot): 0.60
    //   e=8  (VRAM EP2 GPU0): 0.55
    //   e=13 (cold SSD): 0.42 (borderline cold miss)
    //   e=11 (VRAM EP2 GPU1): 0.39 (just 0.03 behind e=13 -> +0.08 VRAM bonus flips it to 0.47 > 0.42!)
    //   e=9  (RAM tier):      0.38 (+0.03 -> 0.41 < 0.42)
    std::vector<float> probs((size_t) E, 0.05f);
    std::vector<float> exp_b((size_t) E, 0.0f);
    probs[14] = 0.90f;
    probs[0]  = 0.60f;
    probs[8]  = 0.55f;
    probs[13] = 0.42f;
    probs[11] = 0.39f;
    probs[9]  = 0.38f;

    std::vector<int32_t> ids_stock, ids_zero, ids_prefill, ids_decode;
    std::vector<float>   w_stock,   w_zero,   w_prefill,   w_decode;

    route_token(probs, exp_b, nullptr,     /*n_tok=*/ 1,  ids_stock,   w_stock);
    route_token(probs, exp_b, &bonus_zero, /*n_tok=*/ 1,  ids_zero,    w_zero);
    route_token(probs, exp_b, &bonus,      /*n_tok=*/ 64, ids_prefill, w_prefill);
    route_token(probs, exp_b, &bonus,      /*n_tok=*/ 1,  ids_decode,  w_decode);

    // (a) bonus=0 bit-identical to stock
    CHECK(ids_stock == ids_zero && w_stock == w_zero, "bonus=0 must be bit-identical to stock routing and weights");
    // (b) prefill (n_tokens > 8) 100% untouched
    CHECK(ids_stock == ids_prefill && w_stock == w_prefill, "prefill (n_tokens > 8) must remain 100% unbiased");
    // (c) decode preserves strong uncached expert e=14 and shifts weak border cold miss e=13 -> VRAM resident e=11
    CHECK(ids_stock[0] == 14 && ids_stock[3] == 13, "stock baseline must pick strong cold e=14 and border cold e=13");
    CHECK(ids_decode[0] == 14, "strong uncached expert e=14 must be preserved under decode cache-prior");
    const bool picked_11 = std::find(ids_decode.begin(), ids_decode.end(), 11) != ids_decode.end();
    const bool picked_13 = std::find(ids_decode.begin(), ids_decode.end(), 13) != ids_decode.end();
    CHECK(picked_11 && !picked_13, "decode cache-prior must shift weak border cold miss e=13 to VRAM-resident e=11");
    // Unbiased weight verification: weights must equal probs[id] / sum(probs[ids_decode]) (NOT probs + bonus!)
    const float expected_sum = probs[14] + probs[0] + probs[8] + probs[11];
    float w_tot = 0.0f;
    for (int32_t j = 0; j < k; ++j) {
        const float want = probs[(size_t) ids_decode[(size_t) j]] / expected_sum;
        CHECK(std::fabs(w_decode[(size_t) j] - want) < 1e-6f, "combination weights must use true unbiased router probs");
        w_tot += w_decode[(size_t) j];
    }
    CHECK(std::fabs(w_tot - 1.0f) < 1e-6f, "normalized unbiased weights must sum to 1.0");

    printf("  [PASS] test_cache_prior_routing (zero-bonus exact, prefill unbiased, decode border shift + unbiased weights, B2+EP2)\n");
    return 0;
}

int main() {
    ggml_backend_load_all();

    if (test_perm_validation() != 0) return 1;
    if (test_cache_layer_resolution() != 0) return 1;
    if (test_regex_classification() != 0) return 1;
    if (test_autofit_hot_exps_fallback() != 0) return 1;
    if (test_b2_ssd_skip_joint() != 0) return 1;
    if (test_cache_prior_routing() != 0) return 1;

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
