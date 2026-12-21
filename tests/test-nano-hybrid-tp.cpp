// Standalone CPU unit & end-to-end parity tests for NemoChonk v0.9.3 Hybrid Tensor-Split
// MoE + Alternating-Card Attention (Variant A):
//   1. Alternating-card DSA owner mapping (GPU0: blk.{3,12,22,32}, GPU1: blk.{7,17,27,36,40}),
//      indexer.q_norm.{weight,bias} MIRRORED invariant, and LLAMA_NC_ALT_ATTN=0 kill switch;
//   2. GDP head-split segments & h_unit=4 granularity (H=24 -> 12/card on 2 devs, 8/card on 3 devs,
//      clean MIRRORED fallback on unsupported/odd device counts such as 4, 5, 7);
//   3. --kv-unified + SJ-KVaRN 4x indexer allocation trap guard (llama_nemochonk_idx_unified_trap);
//   4. 2-device CPU+CPU ggml_backend_meta parity for:
//        - GGML_OP_GDP_NET (TAPEFOLD T=3 + T=0 flush with op_params[2] H=24 -> 12 scaling);
//        - GGML_OP_GDP_NET (STANDARD prefill with concat(q,k,v), ssm_conv, part() views, beta reshape);
//        - Alternating-card NONE[owner] double-NONE AllReduce + !has_compute skip;
//   5. End-to-end synthetic NemoChonk GGUF (2 GDP + 2 DSA trunk + 1 MTP block) under -sm tensor on
//      2 CPU devices vs 1-device reference for both LLAMA_NC_ALT_ATTN=1 and LLAMA_NC_ALT_ATTN=0,
//      exercising prefill (STANDARD GDP_NET), decode (TAPEFOLD GDP_NET), and flush!

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "test-kv-writer.h"
#include "../src/llama-arch.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#endif

static int g_fail = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            ++g_fail; \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fputc('\n', stderr); \
        } else { \
            std::printf("ok   "); \
            std::printf(__VA_ARGS__); \
            std::putchar('\n'); \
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

static std::vector<float> rand_f32(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// -----------------------------------------------------------------------------
// Test 1: Exact 41-block Nano alternating-card owner mapping & tensor classifier
// -----------------------------------------------------------------------------
static void test_nano_alt_attn_mapping() {
    CHECK(llm_arch_supports_sm_tensor(LLM_ARCH_NEMOCHONK), "llm_arch_supports_sm_tensor(NEMOCHONK) == true");

    llama_hparams hp;
    hp.n_layer_all   = 41;
    hp.n_layer_nextn = 1;
    hp.n_head_arr.fill(16);
    hp.n_head_kv_arr.fill(0);
    hp.is_recr_impl.fill(1);

    const uint32_t dsa_trunk[] = { 3, 7, 12, 17, 22, 27, 32, 36 };
    for (uint32_t il : dsa_trunk) {
        hp.n_head_kv_arr[il] = 1;
        hp.is_recr_impl[il]  = 0;
    }
    // MTP block 40 is DSA with n_head_kv = 1
    hp.n_head_kv_arr[40] = 1;
    hp.is_recr_impl[40]  = 0;

    // GPU0: blk.{3, 12, 22, 32}
    for (uint32_t il : { 3u, 12u, 22u, 32u }) {
        CHECK(llama_nemochonk_alt_attn_owner(hp, il, 2) == 0, "alt_attn owner blk.%u -> GPU0", il);
    }
    // GPU1: blk.{7, 17, 27, 36, 40}
    for (uint32_t il : { 7u, 17u, 27u, 36u, 40u }) {
        CHECK(llama_nemochonk_alt_attn_owner(hp, il, 2) == 1, "alt_attn owner blk.%u -> GPU1", il);
    }
    // GDP layers and n_devices < 2 return -1
    for (uint32_t il : { 0u, 1u, 2u, 4u, 38u, 39u }) {
        CHECK(llama_nemochonk_alt_attn_owner(hp, il, 2) == -1, "alt_attn owner GDP blk.%u -> -1", il);
    }
    CHECK(llama_nemochonk_alt_attn_owner(hp, 3, 1) == -1, "alt_attn owner with 1 device -> -1");

    // Tensor classifier checks
    uint32_t il = 999;
    for (const char * name : {
            "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_output.weight",
            "blk.3.indexer.attn_q_b.weight", "blk.3.indexer.attn_k.weight", "blk.3.indexer.proj.weight",
            "blk.3.indexer.k_norm.weight", "blk.3.indexer.k_norm.bias",
            "cache_k_l3", "cache_v_l3", "cache_sj_kvarn_l3", "cache_idx_k_l3", "cache_idx_v_l3" }) {
        il = 999;
        CHECK(llama_nemochonk_alt_attn_is_owner_tensor(name, &il) && il == 3, "owner tensor: %s (il=3)", name);
    }
    il = 999;
    CHECK(llama_nemochonk_alt_attn_is_owner_tensor("cache_idx_k_l40", &il) && il == 40, "owner tensor: cache_idx_k_l40 (il=40)");

    // MUST stay MIRRORED (especially indexer.q_norm.{weight,bias}!)
    for (const char * name : {
            "blk.3.indexer.q_norm.weight", "blk.3.indexer.q_norm.bias",
            "blk.40.indexer.q_norm.weight", "blk.40.indexer.q_norm.bias",
            "blk.3.attn_norm.weight", "blk.3.ffn_up_shexp.weight", "blk.3.ffn_down_shexp.weight",
            "cache_k_rot_l3", "cache_v_rot_l3", "cache_sj_wush_aq_l3", "cache_r_l0", "cache_s_l0" }) {
        CHECK(!llama_nemochonk_alt_attn_is_owner_tensor(name), "non-owner (mirrored/split): %s", name);
    }

    // Kill switch LLAMA_NC_ALT_ATTN
    set_env_var("LLAMA_NC_ALT_ATTN", nullptr);
    CHECK(llama_nemochonk_alt_attn_enabled(), "LLAMA_NC_ALT_ATTN unset -> default ON");
    set_env_var("LLAMA_NC_ALT_ATTN", "0");
    CHECK(!llama_nemochonk_alt_attn_enabled(), "LLAMA_NC_ALT_ATTN=0 -> OFF");
    set_env_var("LLAMA_NC_ALT_ATTN", "1");
    CHECK(llama_nemochonk_alt_attn_enabled(), "LLAMA_NC_ALT_ATTN=1 -> ON");
    set_env_var("LLAMA_NC_ALT_ATTN", nullptr);
}

// -----------------------------------------------------------------------------
// Test 2: --kv-unified + SJ-KVaRN 4x indexer allocation trap guard
// -----------------------------------------------------------------------------
static void test_kv_unified_idx_trap() {
    CHECK( llama_nemochonk_idx_unified_trap(LLM_ARCH_NEMOCHONK, LLAMA_SPLIT_MODE_TENSOR, false, true,  true,  4),
           "trap fires: nemochonk -sm tensor + SJ-KVaRN shared_pool + np=4");
    CHECK( llama_nemochonk_idx_unified_trap(LLM_ARCH_NEMOCHONK, LLAMA_SPLIT_MODE_TENSOR, true,  true,  false, 4),
           "trap fires: nemochonk -sm tensor + unified + SJ-KVaRN + np=4");
    CHECK(!llama_nemochonk_idx_unified_trap(LLM_ARCH_NEMOCHONK, LLAMA_SPLIT_MODE_TENSOR, false, true,  false, 4),
           "trap silent: non-unified -c 1310720 -np 4");
    CHECK(!llama_nemochonk_idx_unified_trap(LLM_ARCH_NEMOCHONK, LLAMA_SPLIT_MODE_TENSOR, false, true,  true,  1),
           "trap silent: np=1");
    CHECK(!llama_nemochonk_idx_unified_trap(LLM_ARCH_NEMOCHONK, LLAMA_SPLIT_MODE_LAYER,  false, true,  true,  4),
           "trap silent: -sm layer");
    CHECK(!llama_nemochonk_idx_unified_trap(LLM_ARCH_NEMOCHONK, LLAMA_SPLIT_MODE_TENSOR, true,  false, false, 4),
           "trap silent: non-SJ-KVaRN");
    CHECK(!llama_nemochonk_idx_unified_trap(LLM_ARCH_QWEN4EXP,  LLAMA_SPLIT_MODE_TENSOR, false, true,  true,  4),
           "trap silent: non-nemochonk arch");
}

// -----------------------------------------------------------------------------
// Test 3: Direct llama_meta_device_get_split_state verification on a synthetic
//         Nano model (H=24 GDP split across n_devices=2,3,4,5,7 + DSA NONE/MIRRORED)
// -----------------------------------------------------------------------------
static void test_meta_split_state_rules() {
    llama_model_params mp = llama_model_default_params();
    mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_NEMOCHONK, mp));
    CHECK(model != nullptr, "llama_model_create(NEMOCHONK, -sm tensor) succeeded");

    auto & hp = model->hparams;
    hp.n_layer_all           = 41;
    hp.n_layer_nextn         = 1;
    hp.n_embd                = 3072;
    hp.n_head_arr.fill(16);
    hp.n_head_kv_arr.fill(0);
    hp.is_recr_impl.fill(1);
    hp.n_embd_head_k_full    = 256;
    hp.n_embd_head_v_full    = 256;
    hp.indexer_n_head        = 4;
    hp.indexer_head_size     = 128;
    hp.ssm_d_state           = 128;
    hp.ssm_n_group           = 24;
    hp.ssm_dt_rank           = 24;
    hp.ssm_d_inner           = 64 * 24; // 1536
    hp.ssm_d_conv            = 4;
    hp.ssm_householder_count = 3;
    hp.ssm_gdp_fused         = true;
    hp.ssm_gdp_tapefold      = true;
    for (uint32_t il : { 3u, 7u, 12u, 17u, 22u, 27u, 32u, 36u, 40u }) {
        hp.n_head_kv_arr[il] = 1;
        hp.is_recr_impl[il]  = 0;
    }

    const size_t ctx_sz = 64 * ggml_tensor_overhead();
    ggml_context * ctx = ggml_init({ ctx_sz, nullptr, true });
    auto reg = [&](ggml_tensor * t, const char * name) {
        ggml_set_name(t, name);
        model->tensors_by_name.emplace_back(name, t);
        return t;
    };

    const int64_t H = 24, D = 128, Dv = 64, R = 3, K_hist = 3;
    const int64_t C_conv = H * (D + R * (D + Dv)); // 16896
    const int64_t tape_tok = ggml_gdp_tapefold_tape_elems_per_tok(H, D, Dv, R); // 24 * 708 = 16992

    // GDP layer 0 tensors (AI65NL attn_output to verify h_unit=4 K%256 alignment!)
    ggml_tensor * gdp_wq     = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 3072, D * H),          "blk.0.attn_q.weight");
    ggml_tensor * gdp_wk     = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 3072, D * H * R),      "blk.0.attn_k.weight");
    ggml_tensor * gdp_wv     = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 3072, Dv * H * R),     "blk.0.attn_v.weight");
    ggml_tensor * gdp_wg     = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 3072, Dv * H),         "blk.0.attn_gate.weight");
    ggml_tensor * gdp_wo     = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, Dv * H, 3072),         "blk.0.attn_output.weight");
    ggml_tensor * gdp_alpha  = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    3072, H),              "blk.0.ssm_alpha.weight");
    ggml_tensor * gdp_beta   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    3072, H * R),          "blk.0.ssm_beta.weight");
    ggml_tensor * gdp_conv   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    4, C_conv),            "blk.0.ssm_conv1d.weight");
    ggml_tensor * gdp_a      = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    H),                    "blk.0.ssm_a.weight");
    ggml_tensor * gdp_dt     = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    H),                    "blk.0.ssm_dt.bias");
    ggml_tensor * gdp_norm   = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    Dv * H),               "blk.0.ssm_norm.weight");
    ggml_tensor * gdp_r      = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    K_hist * C_conv, 4),   "cache_r_l0");
    ggml_tensor * gdp_s      = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    D * Dv * H, 4),        "cache_s_l0");
    ggml_tensor * gdp_tape   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    2 * 8 * tape_tok, 4),  "cache_gdp_tape_l0");
    ggml_tensor * gdp_params = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    Dv * H + 2 * H),       "cache_gdp_params_l0");

    // DSA layers 3 (GPU0), 7 (GPU1), 40 (MTP GPU1) + shared experts on layer 3
    ggml_tensor * dsa3_wq    = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 3072, 4096),           "blk.3.attn_q.weight");
    ggml_tensor * dsa3_wo    = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 4096, 3072),           "blk.3.attn_output.weight");
    ggml_tensor * dsa3_iqn   = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    3072),                 "blk.3.indexer.q_norm.weight");
    ggml_tensor * dsa3_iqb   = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    3072),                 "blk.3.indexer.q_norm.bias");
    ggml_tensor * dsa3_ikn   = reg(ggml_new_tensor_1d(ctx, GGML_TYPE_F32,    128),                  "blk.3.indexer.k_norm.weight");
    ggml_tensor * dsa3_ck    = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F16,    256, 1024),            "cache_k_l3");
    ggml_tensor * dsa3_sj    = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,    8768, 128),            "cache_sj_kvarn_l3");
    ggml_tensor * dsa3_idx   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0,   128, 1024),            "cache_idx_k_l3");
    ggml_tensor * dsa7_wo    = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 4096, 3072),           "blk.7.attn_output.weight");
    ggml_tensor * dsa7_ck    = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_F16,    256, 1024),            "cache_k_l7");
    ggml_tensor * dsa40_wo   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0,   4096, 3072),           "blk.40.attn_output.weight");
    ggml_tensor * dsa40_idx  = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0,   128, 1024),            "cache_idx_k_l40");
    ggml_tensor * shexp_up   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 3072, 4096),           "blk.3.ffn_up_shexp.weight");
    ggml_tensor * shexp_dn   = reg(ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, 4096, 3072),           "blk.3.ffn_down_shexp.weight");

    auto total_for_dev = [](const ggml_backend_meta_split_state & ss, size_t n_dev, size_t j) -> int64_t {
        int64_t sum = 0;
        for (size_t s = 0; s < ss.n_segments; ++s) {
            sum += ss.ne[s * n_dev + j] * ss.nr[s];
        }
        return sum;
    };

    llama_meta_device_get_split_state_userdata ud;
    ud.n_devices = 2;
    ud.model     = model.get();
    ud.sj_kvarn  = true;

    // 2 devices, LLAMA_NC_ALT_ATTN=1 (default)
    set_env_var("LLAMA_NC_ALT_ATTN", nullptr);
    {
        auto ss_q3 = llama_meta_device_get_split_state(dsa3_wq, &ud);
        auto ss_o3 = llama_meta_device_get_split_state(dsa3_wo, &ud);
        auto ss_k3 = llama_meta_device_get_split_state(dsa3_ck, &ud);
        auto ss_s3 = llama_meta_device_get_split_state(dsa3_sj, &ud);
        auto ss_i3 = llama_meta_device_get_split_state(dsa3_idx, &ud);
        auto ss_ik = llama_meta_device_get_split_state(dsa3_ikn, &ud);
        CHECK(ss_q3.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_q3.ne[0] == 1 && ss_q3.ne[1] == 0, "blk.3 attn_q -> NONE[GPU0]");
        CHECK(ss_o3.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_o3.ne[0] == 1 && ss_o3.ne[1] == 0, "blk.3 attn_output -> NONE[GPU0]");
        CHECK(ss_k3.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_k3.ne[0] == 1 && ss_k3.ne[1] == 0, "cache_k_l3 -> NONE[GPU0]");
        CHECK(ss_s3.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_s3.ne[0] == 1 && ss_s3.ne[1] == 0, "cache_sj_kvarn_l3 -> NONE[GPU0]");
        CHECK(ss_i3.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_i3.ne[0] == 1 && ss_i3.ne[1] == 0, "cache_idx_k_l3 -> NONE[GPU0]");
        CHECK(ss_ik.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_ik.ne[0] == 1 && ss_ik.ne[1] == 0, "blk.3 indexer.k_norm -> NONE[GPU0]");

        auto ss_iqn = llama_meta_device_get_split_state(dsa3_iqn, &ud);
        auto ss_iqb = llama_meta_device_get_split_state(dsa3_iqb, &ud);
        CHECK(ss_iqn.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED, "blk.3 indexer.q_norm.weight stays MIRRORED");
        CHECK(ss_iqb.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED, "blk.3 indexer.q_norm.bias stays MIRRORED");

        auto ss_o7  = llama_meta_device_get_split_state(dsa7_wo, &ud);
        auto ss_k7  = llama_meta_device_get_split_state(dsa7_ck, &ud);
        auto ss_o40 = llama_meta_device_get_split_state(dsa40_wo, &ud);
        auto ss_i40 = llama_meta_device_get_split_state(dsa40_idx, &ud);
        CHECK(ss_o7.axis  == GGML_BACKEND_SPLIT_AXIS_NONE && ss_o7.ne[0]  == 0 && ss_o7.ne[1]  == 1, "blk.7 attn_output -> NONE[GPU1]");
        CHECK(ss_k7.axis  == GGML_BACKEND_SPLIT_AXIS_NONE && ss_k7.ne[0]  == 0 && ss_k7.ne[1]  == 1, "cache_k_l7 -> NONE[GPU1]");
        CHECK(ss_o40.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_o40.ne[0] == 0 && ss_o40.ne[1] == 1, "blk.40 MTP attn_output -> NONE[GPU1]");
        CHECK(ss_i40.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss_i40.ne[0] == 0 && ss_i40.ne[1] == 1, "cache_idx_k_l40 -> NONE[GPU1]");

        // Shared experts 50/50 split
        auto ss_su = llama_meta_device_get_split_state(shexp_up, &ud);
        auto ss_sd = llama_meta_device_get_split_state(shexp_dn, &ud);
        CHECK(ss_su.axis == GGML_BACKEND_SPLIT_AXIS_1 && total_for_dev(ss_su, 2, 0) == 2048 && total_for_dev(ss_su, 2, 1) == 2048,
              "blk.3 ffn_up_shexp 50/50 AXIS_1 (2048/card)");
        CHECK(ss_sd.axis == GGML_BACKEND_SPLIT_AXIS_0 && total_for_dev(ss_sd, 2, 0) == 2048 && total_for_dev(ss_sd, 2, 1) == 2048,
              "blk.3 ffn_down_shexp 50/50 AXIS_0 (2048/card)");

        // GDP 50/50 head-split (24 -> 12 heads/card)
        auto check_gdp_50 = [&](ggml_tensor * t, ggml_backend_meta_split_axis ax, int64_t per_card, uint32_t n_seg, const char * label) {
            auto ss = llama_meta_device_get_split_state(t, &ud);
            CHECK(ss.axis == ax && ss.n_segments == n_seg &&
                  total_for_dev(ss, 2, 0) == per_card && total_for_dev(ss, 2, 1) == per_card,
                  "GDP 2-dev %s: axis=%d segs=%u per_card=%lld", label, (int) ax, n_seg, (long long) per_card);
        };
        check_gdp_50(gdp_wq,     GGML_BACKEND_SPLIT_AXIS_1, 1536,           1, "attn_q");
        check_gdp_50(gdp_wk,     GGML_BACKEND_SPLIT_AXIS_1, 4608,           1, "attn_k");
        check_gdp_50(gdp_wv,     GGML_BACKEND_SPLIT_AXIS_1, 2304,           1, "attn_v");
        check_gdp_50(gdp_wg,     GGML_BACKEND_SPLIT_AXIS_1, 768,            1, "attn_gate");
        check_gdp_50(gdp_wo,     GGML_BACKEND_SPLIT_AXIS_0, 768,            1, "attn_output");
        check_gdp_50(gdp_alpha,  GGML_BACKEND_SPLIT_AXIS_1, 12,             1, "ssm_alpha");
        check_gdp_50(gdp_beta,   GGML_BACKEND_SPLIT_AXIS_1, 36,             1, "ssm_beta");
        check_gdp_50(gdp_conv,   GGML_BACKEND_SPLIT_AXIS_1, 8448,           2, "ssm_conv1d");
        check_gdp_50(gdp_a,      GGML_BACKEND_SPLIT_AXIS_0, 12,             1, "ssm_a");
        check_gdp_50(gdp_dt,     GGML_BACKEND_SPLIT_AXIS_0, 12,             1, "ssm_dt.bias");
        check_gdp_50(gdp_norm,   GGML_BACKEND_SPLIT_AXIS_0, 768,            1, "ssm_norm");
        check_gdp_50(gdp_r,      GGML_BACKEND_SPLIT_AXIS_0, 3 * 8448,       2, "cache_r");
        check_gdp_50(gdp_s,      GGML_BACKEND_SPLIT_AXIS_0, 128 * 64 * 12,  1, "cache_s");
        check_gdp_50(gdp_tape,   GGML_BACKEND_SPLIT_AXIS_0, 16 * 12 * 708,  1, "cache_gdp_tape");
        check_gdp_50(gdp_params, GGML_BACKEND_SPLIT_AXIS_0, 768 + 24,       2, "cache_gdp_params");
    }

    // Kill switch LLAMA_NC_ALT_ATTN=0 restores MIRRORED DSA
    set_env_var("LLAMA_NC_ALT_ATTN", "0");
    {
        for (ggml_tensor * t : { dsa3_wq, dsa3_wo, dsa3_ck, dsa3_sj, dsa3_idx, dsa7_wo, dsa40_wo, dsa40_idx }) {
            auto ss = llama_meta_device_get_split_state(t, &ud);
            CHECK(ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED, "LLAMA_NC_ALT_ATTN=0: %s -> MIRRORED", t->name);
        }
    }
    set_env_var("LLAMA_NC_ALT_ATTN", nullptr);

    // n_devices = 3 (24 % (4*3) == 0 -> 8 heads/card = 512 cols/card on attn_output)
    ud.n_devices = 3;
    {
        auto ss_wo = llama_meta_device_get_split_state(gdp_wo, &ud);
        CHECK(ss_wo.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
              total_for_dev(ss_wo, 3, 0) == 512 &&
              total_for_dev(ss_wo, 3, 1) == 512 &&
              total_for_dev(ss_wo, 3, 2) == 512,
              "GDP 3-dev (H=24, h_unit=4): 8 heads/card (512 cols/card)");
    }

    // Unsupported/odd device counts (4, 5, 7: 24 % (4 * n_dev) != 0) cleanly fall back to MIRRORED
    for (size_t nd : { (size_t) 4, (size_t) 5, (size_t) 7 }) {
        ud.n_devices = nd;
        for (ggml_tensor * t : { gdp_wq, gdp_wk, gdp_wv, gdp_wg, gdp_wo, gdp_conv, gdp_beta, gdp_r, gdp_s, gdp_tape, gdp_params }) {
            auto ss = llama_meta_device_get_split_state(t, &ud);
            CHECK(ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED, "GDP %zu-dev fallback: %s -> MIRRORED", nd, t->name);
        }
    }

    // Uneven -ts checks: 2:1 on H=24 (h_unit=4) -> 16 | 8 heads (1024 | 512 cols); extreme 100:1 -> clean MIRRORED fallback
    {
        const float ts_2_1[2] = { 2.0f, 1.0f };
        llama_model_params mp2 = llama_model_default_params();
        mp2.split_mode   = LLAMA_SPLIT_MODE_TENSOR;
        mp2.tensor_split = ts_2_1;
        std::unique_ptr<llama_model> m2(llama_model_create(LLM_ARCH_NEMOCHONK, mp2));
        m2->hparams = model->hparams;
        m2->tensors_by_name = model->tensors_by_name;
        llama_meta_device_get_split_state_userdata ud2 = ud;
        ud2.n_devices = 2;
        ud2.model     = m2.get();
        auto ss_wo2 = llama_meta_device_get_split_state(gdp_wo, &ud2);
        CHECK(ss_wo2.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
              total_for_dev(ss_wo2, 2, 0) == 1024 && total_for_dev(ss_wo2, 2, 1) == 512,
              "GDP uneven -ts 2:1 (H=24, h_unit=4): 1024 | 512 cols");

        const float ts_1_0[2] = { 1.0f, 0.0f };
        mp2.tensor_split = ts_1_0;
        std::unique_ptr<llama_model> m3(llama_model_create(LLM_ARCH_NEMOCHONK, mp2));
        m3->hparams = model->hparams;
        m3->tensors_by_name = model->tensors_by_name;
        ud2.model = m3.get();
        auto ss_wo3 = llama_meta_device_get_split_state(gdp_wo, &ud2);
        CHECK(ss_wo3.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED,
              "GDP extreme -ts 1:0 (0-slice dev): clean fallback to MIRRORED");
    }

    ggml_free(ctx);
}

// -----------------------------------------------------------------------------
// Test 4: 2-device CPU+CPU Meta-Backend execution parity for:
//   4A: GGML_OP_GDP_NET TAPEFOLD (T=3 + T=0 flush) with H=24 -> 12 scaling
//   4B: GGML_OP_GDP_NET STANDARD prefill (concat + ssm_conv + part + beta reshape + snaps)
//   4C: Alternating-card NONE[GPU1] double-NONE AllReduce + !has_compute skip
// -----------------------------------------------------------------------------
struct test_split_map {
    std::map<std::string, ggml_backend_meta_split_state> entries;
};

static ggml_backend_meta_split_state test_split_cb(const ggml_tensor * t, void * ud) {
    const auto * sm = static_cast<const test_split_map *>(ud);
    if (sm != nullptr) {
        auto it = sm->entries.find(t->name);
        if (it != sm->entries.end()) {
            return it->second;
        }
    }
    return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
}

static ggml_backend_meta_split_state make_split_1seg(ggml_backend_meta_split_axis axis, int64_t total_per_rep, uint32_t nr = 1) {
    GGML_ASSERT(total_per_rep % 2 == 0);
    ggml_backend_meta_split_state ss = {};
    ss.axis       = axis;
    ss.ne[0]      = total_per_rep / 2;
    ss.ne[1]      = total_per_rep / 2;
    ss.nr[0]      = nr;
    ss.n_segments = 1;
    return ss;
}

static ggml_backend_meta_split_state make_split_2seg(
        ggml_backend_meta_split_axis axis, int64_t len0, uint32_t nr0, int64_t len1, uint32_t nr1) {
    GGML_ASSERT(len0 % 2 == 0 && len1 % 2 == 0);
    ggml_backend_meta_split_state ss = {};
    ss.axis       = axis;
    ss.ne[0]      = len0 / 2;
    ss.ne[1]      = len0 / 2;
    ss.ne[2]      = len1 / 2;
    ss.ne[3]      = len1 / 2;
    ss.nr[0]      = nr0;
    ss.nr[1]      = nr1;
    ss.n_segments = 2;
    return ss;
}

static void test_meta_gdp_tapefold_and_flush() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    const int64_t H = 24, D = 16, Dv = 8, R = 3, K_conv = 4, K_hist = 3;
    const int64_t T = 3, S = 2, N = T * S, mem_size = 2, E = 32;
    const int64_t C_conv   = H * (D + R * (D + Dv));
    const int64_t tape_tok = ggml_gdp_tapefold_tape_elems_per_tok(H, D, Dv, R);
    const int64_t tape_w   = 2 * GGML_GDP_TAPE_MAX_TOK * tape_tok;

    const auto x_in      = rand_f32((size_t) (E * N), 101, 0.3f);
    const auto wq_d      = rand_f32((size_t) (E * D * H), 102, 0.2f);
    const auto wk_d      = rand_f32((size_t) (E * D * H * R), 103, 0.2f);
    const auto wv_d      = rand_f32((size_t) (E * Dv * H * R), 104, 0.2f);
    const auto wb_d      = rand_f32((size_t) (E * H * R), 105, 0.2f);
    const auto wa_d      = rand_f32((size_t) (E * H), 106, 0.2f);
    const auto wg_d      = rand_f32((size_t) (E * Dv * H), 107, 0.2f);
    const auto wo_d      = rand_f32((size_t) (Dv * H * E), 108, 0.2f);
    const auto cw_d      = rand_f32((size_t) (K_conv * C_conv), 109, 0.2f);
    const auto lp_d      = rand_f32((size_t) (Dv * H + 2 * H), 110, 0.2f);
    const auto s0_d      = rand_f32((size_t) (D * Dv * H * mem_size), 111, 0.1f);
    const auto r0_d      = rand_f32((size_t) (K_hist * C_conv * mem_size), 112, 0.1f);
    const std::vector<float> tape0_d((size_t) (tape_w * mem_size), 0.0f);

    // Step 1: verify T=3 writing tape (bank 0 -> bank 1); Step 2: flush T=0 committing bank 1
    std::vector<int32_t> ctrl_step((size_t) (GGML_GDP_TF_CTRL_STRIDE * S), 0);
    std::vector<int32_t> ctrl_flush((size_t) (GGML_GDP_TF_CTRL_STRIDE * S), 0);
    for (int s = 0; s < S; ++s) {
        int32_t * cs = ctrl_step.data() + s * GGML_GDP_TF_CTRL_STRIDE;
        cs[0] = s; cs[1] = 0; cs[2] = (int32_t) T; cs[3] = 0; cs[4] = 1;
        cs[5] = GGML_GDP_TF_FLAG_WRITE_TAPE; cs[6] = s; cs[7] = 0;

        int32_t * cf = ctrl_flush.data() + s * GGML_GDP_TF_CTRL_STRIDE;
        cf[0] = s; cf[1] = 2; cf[2] = 0; cf[3] = 1; cf[4] = 0;
        cf[5] = 0; cf[6] = s; cf[7] = 0;
    }

    auto run_one = [&](bool use_meta, std::vector<float> & out_y, std::vector<float> & out_s, std::vector<float> & out_r) {
        test_split_map sm;
        sm.entries["wq"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, D * H, 1);
        sm.entries["wk"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, D * H, (uint32_t) R);
        sm.entries["wv"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, Dv * H, (uint32_t) R);
        sm.entries["wb"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, H, (uint32_t) R);
        sm.entries["wa"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, H, 1);
        sm.entries["wg"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, Dv * H, 1);
        sm.entries["wo"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, Dv * H, 1);
        sm.entries["cw"]     = make_split_2seg(GGML_BACKEND_SPLIT_AXIS_1, D * H, (uint32_t) (1 + R), Dv * H, (uint32_t) R);
        sm.entries["lp"]     = make_split_2seg(GGML_BACKEND_SPLIT_AXIS_0, Dv * H, 1, H, 2);
        sm.entries["state"]  = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, D * Dv * H, 1);
        sm.entries["conv_s"] = make_split_2seg(GGML_BACKEND_SPLIT_AXIS_0, K_hist * D * H, (uint32_t) (1 + R), K_hist * Dv * H, (uint32_t) R);
        sm.entries["tape"]   = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, tape_tok, (uint32_t) (2 * GGML_GDP_TAPE_MAX_TOK));

        ggml_backend_dev_t devs[2] = { cpu, cpu };
        ggml_backend_dev_t dev = use_meta
            ? ggml_backend_meta_device(devs, 2, test_split_cb, &sm)
            : cpu;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

        ggml_context * wctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        auto mk2 = [&](const char * nm, int64_t n0, int64_t n1, ggml_type tp = GGML_TYPE_F32) {
            ggml_tensor * t = ggml_new_tensor_2d(wctx, tp, n0, n1);
            ggml_set_name(t, nm);
            return t;
        };
        ggml_tensor * t_x     = mk2("x",      E, N);
        ggml_tensor * t_wq    = mk2("wq",     E, D * H);
        ggml_tensor * t_wk    = mk2("wk",     E, D * H * R);
        ggml_tensor * t_wv    = mk2("wv",     E, Dv * H * R);
        ggml_tensor * t_wb    = mk2("wb",     E, H * R);
        ggml_tensor * t_wa    = mk2("wa",     E, H);
        ggml_tensor * t_wg    = mk2("wg",     E, Dv * H);
        ggml_tensor * t_wo    = mk2("wo",     Dv * H, E);
        ggml_tensor * t_cw    = mk2("cw",     K_conv, C_conv);
        ggml_tensor * t_lp    = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, Dv * H + 2 * H); ggml_set_name(t_lp, "lp");
        ggml_tensor * t_state = mk2("state",  D * Dv * H, mem_size);
        ggml_tensor * t_conv  = mk2("conv_s", K_hist * C_conv, mem_size);
        ggml_tensor * t_tape  = mk2("tape",   tape_w, mem_size);
        ggml_tensor * t_ctrl  = mk2("ctrl",   GGML_GDP_TF_CTRL_STRIDE, S, GGML_TYPE_I32);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ggml_backend_tensor_set(t_x,     x_in.data(),      0, x_in.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wq,    wq_d.data(),      0, wq_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wk,    wk_d.data(),      0, wk_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wv,    wv_d.data(),      0, wv_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wb,    wb_d.data(),      0, wb_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wa,    wa_d.data(),      0, wa_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wg,    wg_d.data(),      0, wg_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_wo,    wo_d.data(),      0, wo_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_cw,    cw_d.data(),      0, cw_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_lp,    lp_d.data(),      0, lp_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_state, s0_d.data(),      0, s0_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_conv,  r0_d.data(),      0, r0_d.size()      * sizeof(float));
        ggml_backend_tensor_set(t_tape,  tape0_d.data(),   0, tape0_d.size()   * sizeof(float));
        ggml_backend_tensor_set(t_ctrl,  ctrl_step.data(), 0, ctrl_step.size() * sizeof(int32_t));

        // Step 1: TAPEFOLD T=3 + l.wo AllReduce
        ggml_context * gctx = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph  * gf   = ggml_new_graph(gctx);
        ggml_tensor * rq = ggml_mul_mat(gctx, t_wq, t_x);
        ggml_tensor * rk = ggml_mul_mat(gctx, t_wk, t_x);
        ggml_tensor * rv = ggml_mul_mat(gctx, t_wv, t_x);
        ggml_tensor * rb = ggml_mul_mat(gctx, t_wb, t_x);
        ggml_tensor * ra = ggml_mul_mat(gctx, t_wa, t_x);
        ggml_tensor * rg = ggml_mul_mat(gctx, t_wg, t_x);
        ggml_tensor * tf = ggml_gdp_net_tapefold(gctx, t_state, t_conv, t_tape, t_cw, t_ctrl, t_lp,
                rq, rk, rv, rb, ra, rg, H, D, Dv, R, T, GGML_GDP_TAPE_MAX_TOK, 1e-6f, 1e-6f, -10.0f);
        ggml_tensor * y  = ggml_add(gctx, t_x, ggml_mul_mat(gctx, t_wo, tf));
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf), "TAPEFOLD %s graph alloc", use_meta ? "meta-2dev" : "ref-1dev");
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "TAPEFOLD %s compute", use_meta ? "meta-2dev" : "ref-1dev");

        out_y.resize((size_t) (E * N));
        ggml_backend_tensor_get(y, out_y.data(), 0, out_y.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);

        // Step 2: TAPEFOLD T=0 flush-only (mirrors llama_memory_recurrent::flush_gdp_tapefold with ANY buffer!)
        ggml_context * fctx = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor  * fc   = ggml_new_tensor_2d(fctx, GGML_TYPE_I32, GGML_GDP_TF_CTRL_STRIDE, S);
        ggml_cgraph  * fgf  = ggml_new_graph(fctx);
        ggml_tensor  * fn   = ggml_gdp_net_tapefold(fctx, t_state, t_conv, t_tape, t_cw, fc,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                H, D, Dv, R, /*T=*/0, GGML_GDP_TAPE_MAX_TOK, 1e-6f, 1e-6f, -10.0f);
        ggml_build_forward_expand(fgf, fn);
        ggml_backend_buffer_t fbuf = ggml_backend_alloc_ctx_tensors(fctx, be);
        ggml_backend_tensor_set(fc, ctrl_flush.data(), 0, ctrl_flush.size() * sizeof(int32_t));
        CHECK(ggml_backend_graph_compute(be, fgf) == GGML_STATUS_SUCCESS, "TAPEFOLD T=0 flush %s compute", use_meta ? "meta-2dev" : "ref-1dev");

        out_s.resize(s0_d.size());
        out_r.resize(r0_d.size());
        ggml_backend_tensor_get(t_state, out_s.data(), 0, out_s.size() * sizeof(float));
        ggml_backend_tensor_get(t_conv,  out_r.data(), 0, out_r.size() * sizeof(float));

        ggml_backend_buffer_free(fbuf);
        ggml_free(fctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        ggml_backend_free(be);
    };

    std::vector<float> y_ref, s_ref, r_ref, y_meta, s_meta, r_meta;
    run_one(false, y_ref,  s_ref,  r_ref);
    run_one(true,  y_meta, s_meta, r_meta);

    const float dy = max_abs_diff(y_ref, y_meta);
    const float ds = max_abs_diff(s_ref, s_meta);
    const float dr = max_abs_diff(r_ref, r_meta);
    CHECK(dy < 1e-4f, "TAPEFOLD T=3 output parity (H=24 -> 12/dev): max_diff=%.2e", dy);
    CHECK(ds < 1e-5f, "TAPEFOLD T=0 flush state parity: max_diff=%.2e", ds);
    CHECK(dr < 1e-5f, "TAPEFOLD T=0 flush conv_state parity: max_diff=%.2e", dr);
}

static void test_meta_gdp_standard_prefill() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    const int64_t H = 24, D = 16, Dv = 8, R = 3, K_conv = 4, K_hist = 3;
    const int64_t T = 4, S = 2, N = T * S, E = 32;
    const int64_t C_conv = H * (D + R * (D + Dv));

    const auto x_in   = rand_f32((size_t) (E * N), 201, 0.3f);
    const auto wq_d   = rand_f32((size_t) (E * D * H), 202, 0.2f);
    const auto wk_d   = rand_f32((size_t) (E * D * H * R), 203, 0.2f);
    const auto wv_d   = rand_f32((size_t) (E * Dv * H * R), 204, 0.2f);
    const auto wb_d   = rand_f32((size_t) (E * H * R), 205, 0.2f);
    const auto wa_d   = rand_f32((size_t) (E * H), 206, 0.2f);
    const auto wg_d   = rand_f32((size_t) (E * Dv * H), 207, 0.2f);
    const auto wo_d   = rand_f32((size_t) (Dv * H * E), 208, 0.2f);
    const auto cw_d   = rand_f32((size_t) (K_conv * C_conv), 209, 0.2f);
    const auto dt_d   = rand_f32((size_t) H, 210, 0.2f);
    const auto sa_d   = rand_f32((size_t) H, 211, 0.2f);
    const auto sn_d   = rand_f32((size_t) (Dv * H), 212, 0.5f);
    const auto s0_d   = rand_f32((size_t) (D * Dv * H * S), 213, 0.1f);
    const auto r0_d   = rand_f32((size_t) (K_hist * C_conv * S), 214, 0.1f);

    auto run_one = [&](bool use_meta, std::vector<float> & out_y, std::vector<float> & out_snap) {
        test_split_map sm;
        sm.entries["wq"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, D * H, 1);
        sm.entries["wk"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, D * H, (uint32_t) R);
        sm.entries["wv"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, Dv * H, (uint32_t) R);
        sm.entries["wb"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, H, (uint32_t) R);
        sm.entries["wa"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, H, 1);
        sm.entries["wg"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, Dv * H, 1);
        sm.entries["wo"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, Dv * H, 1);
        sm.entries["cw"]     = make_split_2seg(GGML_BACKEND_SPLIT_AXIS_1, D * H, (uint32_t) (1 + R), Dv * H, (uint32_t) R);
        sm.entries["dt"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, H, 1);
        sm.entries["sa"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, H, 1);
        sm.entries["sn"]     = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, Dv * H, 1);
        sm.entries["state"]  = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, D * Dv * H, 1);
        sm.entries["conv_s"] = make_split_2seg(GGML_BACKEND_SPLIT_AXIS_0, K_hist * D * H, (uint32_t) (1 + R), K_hist * Dv * H, (uint32_t) R);

        ggml_backend_dev_t devs[2] = { cpu, cpu };
        ggml_backend_dev_t dev = use_meta ? ggml_backend_meta_device(devs, 2, test_split_cb, &sm) : cpu;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

        ggml_context * wctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        auto mk2 = [&](const char * nm, int64_t n0, int64_t n1) {
            ggml_tensor * t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n0, n1);
            ggml_set_name(t, nm);
            return t;
        };
        auto mk1 = [&](const char * nm, int64_t n0) {
            ggml_tensor * t = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n0);
            ggml_set_name(t, nm);
            return t;
        };
        ggml_tensor * t_x     = mk2("x",      E, N);
        ggml_tensor * t_wq    = mk2("wq",     E, D * H);
        ggml_tensor * t_wk    = mk2("wk",     E, D * H * R);
        ggml_tensor * t_wv    = mk2("wv",     E, Dv * H * R);
        ggml_tensor * t_wb    = mk2("wb",     E, H * R);
        ggml_tensor * t_wa    = mk2("wa",     E, H);
        ggml_tensor * t_wg    = mk2("wg",     E, Dv * H);
        ggml_tensor * t_wo    = mk2("wo",     Dv * H, E);
        ggml_tensor * t_cw    = mk2("cw",     K_conv, C_conv);
        ggml_tensor * t_dt    = mk1("dt",     H);
        ggml_tensor * t_sa    = mk1("sa",     H);
        ggml_tensor * t_sn    = mk1("sn",     Dv * H);
        ggml_tensor * t_state = mk2("state",  D * Dv * H, S);
        ggml_tensor * t_conv  = mk2("conv_s", K_hist * C_conv, S);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ggml_backend_tensor_set(t_x,     x_in.data(), 0, x_in.size() * sizeof(float));
        ggml_backend_tensor_set(t_wq,    wq_d.data(), 0, wq_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_wk,    wk_d.data(), 0, wk_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_wv,    wv_d.data(), 0, wv_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_wb,    wb_d.data(), 0, wb_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_wa,    wa_d.data(), 0, wa_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_wg,    wg_d.data(), 0, wg_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_wo,    wo_d.data(), 0, wo_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_cw,    cw_d.data(), 0, cw_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_dt,    dt_d.data(), 0, dt_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_sa,    sa_d.data(), 0, sa_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_sn,    sn_d.data(), 0, sn_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_state, s0_d.data(), 0, s0_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_conv,  r0_d.data(), 0, r0_d.size() * sizeof(float));

        // Exact NemoChonk build_gdp prefill graph (nemochonk.cpp:774-854)
        ggml_context * gctx = ggml_init({ 128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        ggml_tensor * qkv = ggml_concat(gctx, ggml_mul_mat(gctx, t_wq, t_x), ggml_mul_mat(gctx, t_wk, t_x), 0);
        qkv = ggml_concat(gctx, qkv, ggml_mul_mat(gctx, t_wv, t_x), 0);
        qkv = ggml_reshape_3d(gctx, qkv, C_conv, T, S);
        ggml_tensor * conv_in = ggml_concat(gctx, ggml_reshape_3d(gctx, t_conv, K_hist, C_conv, S), ggml_transpose(gctx, qkv), 0);
        ggml_tensor * mixed   = ggml_silu(gctx, ggml_ssm_conv(gctx, conv_in, t_cw));

        auto part = [&](int64_t offset, int64_t width, int64_t steps) {
            return ggml_view_4d(gctx, mixed, width, H, steps, N,
                    width * mixed->nb[0], width * H * mixed->nb[0], mixed->nb[1], offset * mixed->nb[0]);
        };
        ggml_tensor * q     = ggml_l2_norm(gctx, part(0, D, 1), 1e-6f);
        ggml_tensor * k     = ggml_l2_norm(gctx, part(H * D, D, R), 1e-6f);
        ggml_tensor * value = part(H * D * (1 + R), Dv, R);
        ggml_tensor * beta  = ggml_sigmoid(gctx, ggml_mul_mat(gctx, t_wb, t_x));
        ggml_tensor * g     = ggml_mul(gctx, ggml_softplus(gctx, ggml_add(gctx, ggml_mul_mat(gctx, t_wa, t_x), t_dt)), t_sa);
        ggml_tensor * state = ggml_reshape_4d(gctx, t_state, D, Dv, H, S);
        ggml_tensor * res_g = ggml_gdp_net(gctx, ggml_reshape_3d(gctx, q, D, H, N), k, value,
                ggml_reshape_3d(gctx, beta, H, R, N), g, state, 1);

        const size_t es = ggml_element_size(res_g);
        ggml_tensor * out   = ggml_cont(gctx, ggml_view_2d(gctx, res_g, Dv * H, N, res_g->nb[1], 0));
        const int64_t Ds    = D * Dv * H;
        ggml_tensor * snaps = ggml_view_3d(gctx, res_g, Ds, S, 1, Ds * es, Ds * S * es, (size_t) N * Dv * H * es);
        ggml_build_forward_expand(gf, ggml_cpy(gctx, snaps, t_state));

        out = ggml_mul(gctx, out, ggml_silu(gctx, ggml_mul_mat(gctx, t_wg, t_x)));
        out = ggml_rms_norm(gctx, ggml_reshape_3d(gctx, out, Dv, H, N), 1e-6f);
        out = ggml_mul(gctx, ggml_reshape_2d(gctx, out, Dv * H, N), t_sn);
        ggml_tensor * y = ggml_add(gctx, t_x, ggml_mul_mat(gctx, t_wo, out));
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf), "STANDARD prefill %s alloc", use_meta ? "meta-2dev" : "ref-1dev");
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "STANDARD prefill %s compute", use_meta ? "meta-2dev" : "ref-1dev");

        out_y.resize((size_t) (E * N));
        out_snap.resize(s0_d.size());
        ggml_backend_tensor_get(y,       out_y.data(),    0, out_y.size()    * sizeof(float));
        ggml_backend_tensor_get(t_state, out_snap.data(), 0, out_snap.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        ggml_backend_free(be);
    };

    std::vector<float> y_ref, s_ref, y_meta, s_meta;
    run_one(false, y_ref,  s_ref);
    run_one(true,  y_meta, s_meta);

    const float dy = max_abs_diff(y_ref, y_meta);
    const float ds = max_abs_diff(s_ref, s_meta);
    CHECK(dy < 1e-4f, "STANDARD prefill output parity (H=24 -> 12/dev): max_diff=%.2e", dy);
    CHECK(ds < 1e-5f, "STANDARD prefill state snapshot parity: max_diff=%.2e", ds);
}

static void test_meta_none_alt_attn_skip() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    const int64_t E = 32, M = 64, N = 3;
    const auto x_d  = rand_f32((size_t) (E * N), 301, 0.4f);
    const auto w1_d = rand_f32((size_t) (E * M), 302, 0.3f);
    const auto w2_d = rand_f32((size_t) (M * E), 303, 0.3f);

    auto run_one = [&](bool use_meta, std::vector<float> & out_y) {
        test_split_map sm;
        ggml_backend_meta_split_state own1 = { GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1 };
        own1.ne[1] = 1; // owned exclusively by device 1; device 0 has 0 bytes and !has_compute
        sm.entries["w1"] = own1;
        sm.entries["w2"] = own1;

        ggml_backend_dev_t devs[2] = { cpu, cpu };
        ggml_backend_dev_t dev = use_meta ? ggml_backend_meta_device(devs, 2, test_split_cb, &sm) : cpu;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

        ggml_context * wctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * t_x  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, N); ggml_set_name(t_x,  "x");
        ggml_tensor * t_w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, M); ggml_set_name(t_w1, "w1");
        ggml_tensor * t_w2 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, M, E); ggml_set_name(t_w2, "w2");
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ggml_backend_tensor_set(t_x,  x_d.data(),  0, x_d.size()  * sizeof(float));
        ggml_backend_tensor_set(t_w1, w1_d.data(), 0, w1_d.size() * sizeof(float));
        ggml_backend_tensor_set(t_w2, w2_d.data(), 0, w2_d.size() * sizeof(float));

        ggml_context * gctx = ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph  * gf   = ggml_new_graph(gctx);
        // Pure NONE[dev1] subgraph ending in double-NONE MUL_MAT (post_allreduce=true, !has_compute on dev0!)
        // followed by a mirrored residual ADD to ensure post_allreduce triggers and synchronizes both devices.
        ggml_tensor * h   = ggml_silu(gctx, ggml_mul_mat(gctx, t_w1, t_x));
        ggml_tensor * wo  = ggml_mul_mat(gctx, t_w2, h);
        ggml_tensor * res = ggml_add(gctx, t_x, wo);
        ggml_build_forward_expand(gf, res);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf), "NONE[dev1] %s alloc", use_meta ? "meta-2dev" : "ref-1dev");
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "NONE[dev1] %s compute", use_meta ? "meta-2dev" : "ref-1dev");

        out_y.resize((size_t) (E * N));
        ggml_backend_tensor_get(res, out_y.data(), 0, out_y.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        ggml_backend_free(be);
    };

    std::vector<float> y_ref, y_meta;
    run_one(false, y_ref);
    run_one(true,  y_meta);
    const float dy = max_abs_diff(y_ref, y_meta);
    CHECK(dy < 1e-5f, "NONE[dev1] double-NONE AllReduce + !has_compute skip parity: max_diff=%.2e", dy);
}

// -----------------------------------------------------------------------------
// Test 5: End-to-end synthetic NemoChonk GGUF (2 GDP + 2 DSA + 1 MTP block)
//         running real llama_decode() on 2 CPU devices (-sm tensor) vs 1 device
// -----------------------------------------------------------------------------
static std::string write_synth_nemochonk_gguf(const char * tag) {
    const uint32_t n_vocab    = 64;
    const uint32_t n_embd     = 256;
    const uint32_t n_layer    = 4; // blk.0 GDP+Dense, blk.1 DSA+MoE (GPU0), blk.2 GDP+MoE, blk.3 DSA+MoE (GPU1)
    const uint32_t n_nextn    = 1; // blk.4 MTP DSA+MoE (GPU1)
    const uint32_t n_all      = n_layer + n_nextn;
    const uint32_t n_head     = 4;
    const uint32_t d_head     = 64;
    const uint32_t idx_h      = 4;
    const uint32_t idx_d      = 64;
    const uint32_t idx_topk   = 8;
    const uint32_t ssm_d_conv = 4;
    const uint32_t ssm_d_st   = 128;
    const uint32_t ssm_h      = 8; // divisible by 4 * 2 = 8 -> 4 heads/dev
    const uint32_t ssm_dv     = 64;
    const uint32_t ssm_inner  = ssm_dv * ssm_h; // 512
    const uint32_t n_ff       = 256;
    const uint32_t n_ff_exp   = 256;
    const uint32_t d_latent   = 64;
    const uint32_t n_expert   = 4;
    const uint32_t n_used     = 2;
    const uint32_t n_hc       = 3;

    gguf_context * gctx = gguf_init_empty();
    test_kv_writer kw(LLM_ARCH_NEMOCHONK, gctx);
    kw.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "nemochonk");
    kw.add_kv(LLM_KV_GENERAL_NAME, "nemochonk-hybrid-tp-synth");
    kw.add_kv(LLM_KV_VOCAB_SIZE, n_vocab);
    kw.add_kv(LLM_KV_CONTEXT_LENGTH, (uint32_t) 256);
    kw.add_kv(LLM_KV_EMBEDDING_LENGTH, n_embd);
    kw.add_kv(LLM_KV_BLOCK_COUNT, n_all);
    kw.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, n_nextn);
    kw.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    kw.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, std::vector<uint32_t>{ 0, 1, 0, 1, 1 });
    kw.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, d_head);
    kw.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, d_head);
    kw.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    kw.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS, 1e-6f);
    kw.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, idx_h);
    kw.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, idx_d);
    kw.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, idx_topk);
    kw.add_kv(LLM_KV_SSM_CONV_KERNEL, ssm_d_conv);
    kw.add_kv(LLM_KV_SSM_INNER_SIZE, ssm_inner);
    kw.add_kv(LLM_KV_SSM_STATE_SIZE, ssm_d_st);
    kw.add_kv(LLM_KV_SSM_TIME_STEP_RANK, ssm_h);
    kw.add_kv(LLM_KV_SSM_GROUP_COUNT, ssm_h);
    kw.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, n_hc);
    kw.add_kv(LLM_KV_MOE_LATENT_SIZE, d_latent);
    kw.add_kv(LLM_KV_EXPERT_COUNT, n_expert);
    kw.add_kv(LLM_KV_EXPERT_USED_COUNT, n_used);
    kw.add_kv(LLM_KV_EXPERT_SHARED_COUNT, (uint32_t) 1);
    kw.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
    kw.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
    kw.add_kv(LLM_KV_EXPERT_GATING_FUNC, (uint32_t) LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID);
    kw.add_kv(LLM_KV_ROUTER_BIAS_SPACE, "score");
    kw.add_kv(LLM_KV_FEED_FORWARD_LENGTH,        std::vector<uint32_t>{ n_ff, 0, 0, 0, 0 });
    kw.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{ 0, n_ff_exp, n_ff_exp, n_ff_exp, n_ff_exp });

    kw.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> tokens(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    kw.add_kv(LLM_KV_TOKENIZER_LIST, tokens);
    kw.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    gguf_set_val_u32(gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gctx, "tokenizer.ggml.eos_token_id", 2);

    struct Spec { std::string name; std::vector<int64_t> ne; float scale; bool positive; };
    std::vector<Spec> specs;
    specs.push_back({ "token_embd.weight",   { n_embd, n_vocab }, 0.08f, false });
    specs.push_back({ "output.weight",       { n_embd, n_vocab }, 0.05f, false });
    specs.push_back({ "output_norm.weight",  { n_embd },          1.0f,  true  });
    specs.push_back({ "hc_head_read.weight", { n_hc },            0.5f,  true  });

    for (uint32_t i = 0; i < n_all; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool is_mtp  = i >= n_layer;
        const bool is_recr = (i == 0 || i == 2);
        specs.push_back({ p + "attn_norm.weight", { n_embd }, 1.0f, true });
        if (!is_mtp) {
            specs.push_back({ p + "hc_attn_read.weight",  { n_hc },       0.5f, true });
            specs.push_back({ p + "hc_attn_write.weight", { n_hc },       0.5f, true });
            specs.push_back({ p + "hc_attn_mix.weight",   { n_hc, n_hc }, 0.2f, true });
        } else {
            specs.push_back({ p + "nextn.eh_proj.weight",          { 2 * n_embd, n_embd }, 0.04f, false });
            specs.push_back({ p + "nextn.enorm.weight",            { n_embd },             1.0f,  true  });
            specs.push_back({ p + "nextn.hnorm.weight",            { n_embd },             1.0f,  true  });
            specs.push_back({ p + "nextn.shared_head_norm.weight", { n_embd },             1.0f,  true  });
        }
        if (is_recr) {
            const int64_t d_tot = ssm_d_st * ssm_h;
            const int64_t v_tot = ssm_inner;
            const int64_t r     = 3;
            specs.push_back({ p + "attn_q.weight",      { n_embd, d_tot },                    0.04f, false });
            specs.push_back({ p + "attn_k.weight",      { n_embd, d_tot * r },                0.04f, false });
            specs.push_back({ p + "attn_v.weight",      { n_embd, v_tot * r },                0.04f, false });
            specs.push_back({ p + "attn_output.weight", { v_tot, n_embd },                    0.04f, false });
            specs.push_back({ p + "attn_gate.weight",   { n_embd, v_tot },                    0.04f, false });
            specs.push_back({ p + "ssm_conv1d.weight",  { ssm_d_conv, d_tot + r * (d_tot + v_tot) }, 0.08f, false });
            specs.push_back({ p + "ssm_alpha.weight",   { n_embd, ssm_h },                    0.05f, false });
            specs.push_back({ p + "ssm_beta.weight",    { n_embd, ssm_h * r },                0.05f, false });
            specs.push_back({ p + "ssm_a.weight",       { ssm_h },                            0.2f,  false });
            specs.push_back({ p + "ssm_dt.bias",        { ssm_h },                            0.2f,  false });
            specs.push_back({ p + "ssm_norm.weight",    { v_tot },                            1.0f,  true  });
        } else {
            specs.push_back({ p + "attn_q.weight",          { n_embd, d_head * n_head }, 0.04f, false });
            specs.push_back({ p + "attn_k.weight",          { n_embd, d_head },          0.04f, false });
            specs.push_back({ p + "attn_v.weight",          { n_embd, d_head },          0.04f, false });
            specs.push_back({ p + "attn_output.weight",     { d_head * n_head, n_embd }, 0.04f, false });
            specs.push_back({ p + "indexer.q_norm.weight",  { n_embd },                  1.0f,  true  });
            specs.push_back({ p + "indexer.q_norm.bias",    { n_embd },                  0.05f, false });
            specs.push_back({ p + "indexer.k_norm.weight",  { idx_d },                   1.0f,  true  });
            specs.push_back({ p + "indexer.k_norm.bias",    { idx_d },                   0.05f, false });
            specs.push_back({ p + "indexer.attn_q_b.weight",{ n_embd, idx_d * idx_h },   0.04f, false });
            specs.push_back({ p + "indexer.attn_k.weight",  { n_embd, idx_d },           0.04f, false });
            specs.push_back({ p + "indexer.proj.weight",    { n_embd, idx_h },           0.04f, false });
        }
        specs.push_back({ p + "ffn_norm.weight", { n_embd }, 1.0f, true });
        if (!is_mtp) {
            specs.push_back({ p + "hc_ffn_read.weight",  { n_hc },       0.5f, true });
            specs.push_back({ p + "hc_ffn_write.weight", { n_hc },       0.5f, true });
            specs.push_back({ p + "hc_ffn_mix.weight",   { n_hc, n_hc }, 0.2f, true });
        }
        if (i == 0) {
            specs.push_back({ p + "ffn_up.weight",   { n_embd, n_ff }, 0.04f, false });
            specs.push_back({ p + "ffn_down.weight", { n_ff, n_embd }, 0.04f, false });
        } else {
            if (!is_mtp) {
                specs.push_back({ p + "hc_moe_read.weight", { n_hc }, 0.5f, true });
            }
            specs.push_back({ p + "ffn_pre_exp_norm.weight", { n_embd },                     1.0f,  true  });
            specs.push_back({ p + "ffn_gate_inp.weight",     { n_embd, n_expert },           0.05f, false });
            specs.push_back({ p + "exp_probs_b.bias",        { n_expert },                   0.05f, false });
            specs.push_back({ p + "ffn_latent_down.weight",  { n_embd, d_latent },           0.05f, false });
            specs.push_back({ p + "ffn_latent_up.weight",    { d_latent, n_embd },           0.05f, false });
            specs.push_back({ p + "ffn_routed_norm.weight",  { d_latent },                   1.0f,  true  });
            specs.push_back({ p + "ffn_up_shexp.weight",     { n_embd, n_ff_exp },           0.04f, false });
            specs.push_back({ p + "ffn_down_shexp.weight",   { n_ff_exp, n_embd },           0.04f, false });
            specs.push_back({ p + "ffn_up_exps.weight",      { d_latent, n_ff_exp, n_expert }, 0.04f, false });
            specs.push_back({ p + "ffn_down_exps.weight",    { n_ff_exp, d_latent, n_expert }, 0.04f, false });
        }
    }

    ggml_context * tctx = ggml_init({ (specs.size() + 4) * ggml_tensor_overhead(), nullptr, true });
    std::vector<std::vector<float>> storage;
    storage.reserve(specs.size());
    std::mt19937 rng(4242);
    for (const auto & s : specs) {
        ggml_tensor * t = ggml_new_tensor(tctx, GGML_TYPE_F32, (int) s.ne.size(), s.ne.data());
        ggml_set_name(t, s.name.c_str());
        const size_t n = (size_t) ggml_nelements(t);
        storage.emplace_back(n);
        std::uniform_real_distribution<float> dist(s.positive ? 0.5f * s.scale : -s.scale, s.scale);
        for (size_t k = 0; k < n; ++k) {
            storage.back()[k] = dist(rng);
        }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    }

    std::string path = (std::filesystem::temp_directory_path() /
            ("test_nano_hybrid_tp_" + std::string(tag) + "_" +
#ifdef _WIN32
             std::to_string((long) _getpid())
#else
             std::to_string((long) getpid())
#endif
             + ".gguf")).string();
    gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(tctx);
    gguf_free(gctx);
    return path;
}

static void test_end_to_end_nemochonk_parity() {
    const std::string gguf_path = write_synth_nemochonk_gguf("e2e");
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    auto run_eval = [&](bool use_tensor_split, bool alt_attn, bool tapefold) -> std::vector<float> {
        set_env_var("LLAMA_M5_GDP_FUSED",    "1");
        set_env_var("LLAMA_M5_GDP_TAPEFOLD", tapefold ? "1" : "0");
        set_env_var("LLAMA_NC_ALT_ATTN",     alt_attn ? "1" : "0");
        set_env_var("LLAMA_NC_IDX_TYPE",     "q4_0");

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        mp.load_mtp     = true;
        ggml_backend_dev_t devs_1[2] = { cpu, nullptr };
        ggml_backend_dev_t devs_2[3] = { cpu, cpu, nullptr };
        if (use_tensor_split) {
            mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            mp.devices    = devs_2;
        } else {
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.devices    = devs_1;
        }

        llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mp);
        CHECK(model != nullptr, "e2e load (tsplit=%d alt=%d tf=%d)", (int) use_tensor_split, (int) alt_attn, (int) tapefold);
        if (!model) {
            return {};
        }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 128;
        cp.n_batch         = 32;
        cp.n_ubatch        = 32;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.n_seq_max       = 1;
        cp.n_rs_seq        = tapefold ? 2 : 0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr, "e2e ctx init (tsplit=%d alt=%d tf=%d)", (int) use_tensor_split, (int) alt_attn, (int) tapefold);
        if (!ctx) {
            llama_model_free(model);
            return {};
        }

        // Prefill 10 tokens (> 8 -> hits STANDARD GDP_NET + sparse DSA since 10 > idx_topk=8!)
        // followed by 3 decode steps (<= 8 -> hits LIVE TAPEFOLD when n_rs_seq > 0!),
        // followed by a 9-token continuation (> 8 -> triggers LIVE flush_gdp_tapefold() + STANDARD!).
        std::vector<llama_token> prompt = { 1, 5, 11, 17, 23, 29, 31, 37, 41, 43 };
        llama_batch batch = llama_batch_get_one(prompt.data(), (int32_t) prompt.size());
        CHECK(llama_decode(ctx, batch) == 0, "e2e prefill T=10 (tsplit=%d alt=%d tf=%d)", (int) use_tensor_split, (int) alt_attn, (int) tapefold);

        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<float> all_logits;
        auto append_logits = [&]() {
            const float * l = llama_get_logits_ith(ctx, -1);
            all_logits.insert(all_logits.end(), l, l + n_vocab);
        };
        append_logits();

        for (llama_token tok : { 7, 13, 19 }) {
            llama_batch db = llama_batch_get_one(&tok, 1);
            CHECK(llama_decode(ctx, db) == 0, "e2e decode tok=%d (tsplit=%d alt=%d tf=%d)", tok, (int) use_tensor_split, (int) alt_attn, (int) tapefold);
            append_logits();
        }

        std::vector<llama_token> cont = { 21, 25, 27, 33, 35, 39, 45, 47, 49 };
        llama_batch cb = llama_batch_get_one(cont.data(), (int32_t) cont.size());
        CHECK(llama_decode(ctx, cb) == 0, "e2e cont T=9 after tapefold flush (tsplit=%d alt=%d tf=%d)", (int) use_tensor_split, (int) alt_attn, (int) tapefold);
        append_logits();

        // Also verify MTP draft context with draft_attn_window > 0 creates cleanly on nemochonk -sm tensor
        if (use_tensor_split && alt_attn) {
            llama_context_params mcp = llama_context_default_params();
            mcp.ctx_type          = LLAMA_CONTEXT_TYPE_MTP;
            mcp.n_ctx             = 128;
            mcp.n_batch           = 16;
            mcp.n_ubatch          = 16;
            mcp.n_threads         = 2;
            mcp.n_threads_batch   = 2;
            mcp.n_seq_max         = 1;
            mcp.draft_attn_window = 32;
            mcp.draft_attn_sink   = 4;
            mcp.type_k            = GGML_TYPE_Q8_0;
            mcp.type_v            = GGML_TYPE_Q8_0;
            mcp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context * mctx  = llama_init_from_model(model, mcp);
            CHECK(mctx != nullptr, "e2e MTP draft ctx init with draft_attn_window=32 on nemochonk -sm tensor");
            if (mctx) {
                llama_free(mctx);
            }
        }

        llama_free(ctx);
        llama_model_free(model);
        return all_logits;
    };

    const auto ref_std  = run_eval(false, false, false);
    const auto tp_mir   = run_eval(true,  false, true);
    const auto tp_alt   = run_eval(true,  true,  true);

    if (!ref_std.empty() && ref_std.size() == tp_mir.size() && ref_std.size() == tp_alt.size()) {
        const float d_mir = max_abs_diff(ref_std, tp_mir);
        const float d_alt = max_abs_diff(ref_std, tp_alt);
        const float d_ma  = max_abs_diff(tp_mir,  tp_alt);
        CHECK(d_mir < 2e-4f, "e2e NemoChonk -sm tensor LLAMA_NC_ALT_ATTN=0 vs 1-dev ref: max_diff=%.2e", d_mir);
        CHECK(d_alt < 2e-4f, "e2e NemoChonk -sm tensor LLAMA_NC_ALT_ATTN=1 vs 1-dev ref: max_diff=%.2e", d_alt);
        CHECK(d_ma  < 2e-4f, "e2e NemoChonk ALT_ATTN=1 vs ALT_ATTN=0 parity: max_diff=%.2e", d_ma);
    }

    // Multi-user (np=2) end-to-end parity check (2 concurrent sequences, equal_seqs decode with TAPEFOLD + ALT_ATTN=1)
    auto run_eval_np2 = [&](bool use_tensor_split) -> std::vector<float> {
        set_env_var("LLAMA_M5_GDP_FUSED",    "1");
        set_env_var("LLAMA_M5_GDP_TAPEFOLD", use_tensor_split ? "1" : "0");
        set_env_var("LLAMA_NC_ALT_ATTN",     "1");
        set_env_var("LLAMA_NC_IDX_TYPE",     "q4_0");

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        mp.load_mtp     = true;
        ggml_backend_dev_t devs_1[2] = { cpu, nullptr };
        ggml_backend_dev_t devs_2[3] = { cpu, cpu, nullptr };
        mp.split_mode = use_tensor_split ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_NONE;
        mp.devices    = use_tensor_split ? devs_2 : devs_1;

        llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mp);
        CHECK(model != nullptr, "e2e np=2 load (tsplit=%d)", (int) use_tensor_split);
        if (!model) { return {}; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 32;
        cp.n_ubatch        = 32;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.n_seq_max       = 2;
        cp.kv_unified      = false;
        cp.n_rs_seq        = use_tensor_split ? 2 : 0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr, "e2e np=2 ctx init (tsplit=%d)", (int) use_tensor_split);
        if (!ctx) { llama_model_free(model); return {}; }

        // Prefill 2 separate sequences (10 tokens each), then decode 2 parallel tokens together
        auto make_batch = [](const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos,
                             const std::vector<llama_seq_id> & sids, const std::vector<int8_t> & logits) {
            llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
            b.n_tokens = (int32_t) toks.size();
            for (size_t i = 0; i < toks.size(); ++i) {
                b.token[i]     = toks[i];
                b.pos[i]       = pos[i];
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = sids[i];
                b.logits[i]    = logits[i];
            }
            return b;
        };

        std::vector<llama_token> p0 = { 1, 5, 11, 17, 23, 29, 31, 37, 41, 43 };
        std::vector<llama_token> p1 = { 1, 6, 12, 18, 24, 30, 32, 38, 42, 44 };
        std::vector<llama_pos>   pos10(10);
        for (int i = 0; i < 10; ++i) { pos10[i] = i; }
        std::vector<int8_t> lg10(10, 0); lg10[9] = 1;

        llama_batch b0 = make_batch(p0, pos10, std::vector<llama_seq_id>(10, 0), lg10);
        llama_batch b1 = make_batch(p1, pos10, std::vector<llama_seq_id>(10, 1), lg10);
        CHECK(llama_decode(ctx, b0) == 0, "e2e np=2 prefill seq0 (tsplit=%d)", (int) use_tensor_split);
        CHECK(llama_decode(ctx, b1) == 0, "e2e np=2 prefill seq1 (tsplit=%d)", (int) use_tensor_split);
        llama_batch_free(b0);
        llama_batch_free(b1);

        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<float> out;
        // 2 parallel decode rounds (2 users x 1 tok/round -> exercises multi-user TAPEFOLD S=2!)
        for (int step = 0; step < 2; ++step) {
            llama_batch bd = make_batch(
                { (llama_token) (7 + step), (llama_token) (9 + step) },
                { 10 + step, 10 + step },
                { 0, 1 },
                { 1, 1 });
            CHECK(llama_decode(ctx, bd) == 0, "e2e np=2 parallel decode step %d (tsplit=%d)", step, (int) use_tensor_split);
            for (int i = 0; i < 2; ++i) {
                const float * l = llama_get_logits_ith(ctx, i);
                out.insert(out.end(), l, l + n_vocab);
            }
            llama_batch_free(bd);
        }

        llama_free(ctx);
        llama_model_free(model);
        return out;
    };

    const auto np2_ref = run_eval_np2(false);
    const auto np2_alt = run_eval_np2(true);
    if (!np2_ref.empty() && np2_ref.size() == np2_alt.size()) {
        const float d_np2 = max_abs_diff(np2_ref, np2_alt);
        CHECK(d_np2 < 2e-4f, "e2e NemoChonk np=2 parallel TAPEFOLD + ALT_ATTN=1 vs 1-dev ref: max_diff=%.2e", d_np2);
    }

    set_env_var("LLAMA_M5_GDP_FUSED", nullptr);
    set_env_var("LLAMA_M5_GDP_TAPEFOLD", nullptr);
    set_env_var("LLAMA_NC_ALT_ATTN", nullptr);
    set_env_var("LLAMA_NC_IDX_TYPE", nullptr);
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

int main() {
    ggml_backend_load_all();

    test_nano_alt_attn_mapping();
    test_kv_unified_idx_trap();
    test_meta_split_state_rules();
    test_meta_gdp_tapefold_and_flush();
    test_meta_gdp_standard_prefill();
    test_meta_none_alt_attn_skip();
    test_end_to_end_nemochonk_parity();

    if (g_fail != 0) {
        std::fprintf(stderr, "test-nano-hybrid-tp: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-nano-hybrid-tp: ALL CHECKS PASSED\n");
    return 0;
}
