// Unit tests for LLAMA_TSPLIT_HALF_SYNC=1 (replicated Attention/GDN + split FFN on Qwen3.5 Dense).
// Verifies:
//   1) Pure eligibility & VRAM headroom guard (llama_tsplit_half_sync_check) across positive and negative cases;
//   2) Keep-split classifier (llama_tsplit_half_sync_keep_split);
//   3) End-to-end synthetic 4-layer Qwen3.5 Dense GGUF (3 GDN + 1 Full-Attn) loaded under -sm tensor across
//      2 CPU devices:
//        - LLAMA_TSPLIT_HALF_SYNC=0 (default): Attn/GDN weights, KV/GDN caches, and FFN are ALL split;
//        - LLAMA_TSPLIT_HALF_SYNC=1: ALL Attn/GDN weights + KV/SJ-KVaRN/GDN caches are MIRRORED while
//          ALL FFN weights (gate/up/down) and output.weight stay SPLIT (cutting AllReduce syncs in half: 8 -> 4);
//        - Real llama_decode() prefill (T=6) + 4 autoregressive decode steps produce identical logits vs
//          single-device reference and standard -sm tensor (0.000000 KLD drift).

#include "ggml.h"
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
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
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

static void test_eligibility_and_classifier() {
    constexpr size_t GiB = 1ull << 30;
    constexpr size_t vram_24g = 23552ull << 20; // 23,552 MiB cap
    constexpr size_t vram_12g = 11264ull << 20;

    // Positive: Qwen3.5 Dense, 2 cards, 24 GB VRAM, ~10 GiB est weights/card.
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, false, false, 10 * GiB, vram_24g) == nullptr,
          "eligible: qwen35 dense 2x24GB (~10 GiB/card)");
    // Positive: synthetic/CPU (min_dev_total_bytes == 0 skips VRAM cap).
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, false, false, 10 * GiB, 0) == nullptr,
          "eligible: qwen35 dense 2-dev unknown/CPU memory");
    // Positive: boundary headroom (exact 3 GiB left).
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, false, false, vram_24g - 3 * GiB, vram_24g) == nullptr,
          "eligible: exact 3 GiB VRAM headroom boundary");

    // Negatives:
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 1, false, 0, 0, false, false, 10 * GiB, vram_24g) != nullptr,
          "reject: n_devices < 2");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35MOE, 2, false, 0, 0, false, false, 10 * GiB, vram_24g) != nullptr,
          "reject: qwen35moe arch");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_LLAMA, 2, false, 0, 0, false, false, 10 * GiB, vram_24g) != nullptr,
          "reject: llama arch");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, true, 0, 0, false, false, 10 * GiB, vram_24g) != nullptr,
          "reject: mix_enabled");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 1024, 0, false, false, 10 * GiB, vram_24g) != nullptr,
          "reject: n_ff_par > 0");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 16, false, false, 10 * GiB, vram_24g) != nullptr,
          "reject: looped core (n_layer_loop_slots > 0)");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, true, false, 10 * GiB, vram_24g) != nullptr,
          "reject: conflicts with the active SJ-KVaRN KV head split");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, false, true, 10 * GiB, vram_24g) != nullptr,
          "reject: conflicts with LLAMA_SM_TENSOR_EXACT=1");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, false, false, 21 * GiB, vram_24g) != nullptr,
          "reject: insufficient VRAM headroom on 24GB (21 GiB > 20 GiB)");
    CHECK(llama_tsplit_half_sync_check(LLM_ARCH_QWEN35, 2, false, 0, 0, false, false, 10 * GiB, vram_12g) != nullptr,
          "reject: insufficient VRAM headroom on 12GB (10 GiB + 3 GiB > 11 GiB)");

    // Classifier checks:
    CHECK( llama_tsplit_half_sync_keep_split("blk.0.ffn_gate.weight"),   "keep_split: ffn_gate.weight");
    CHECK( llama_tsplit_half_sync_keep_split("blk.0.ffn_up.weight"),     "keep_split: ffn_up.weight");
    CHECK( llama_tsplit_half_sync_keep_split("blk.0.ffn_down.weight"),   "keep_split: ffn_down.weight");
    CHECK( llama_tsplit_half_sync_keep_split("output.weight"),           "keep_split: output.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.3.attn_q.weight"),     "mirror: attn_q.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.3.attn_k.weight"),     "mirror: attn_k.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.3.attn_v.weight"),     "mirror: attn_v.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.3.attn_output.weight"),"mirror: attn_output.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.attn_qkv.weight"),   "mirror: GDN attn_qkv.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.attn_gate.weight"),  "mirror: GDN attn_gate.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.ssm_conv1d.weight"), "mirror: GDN ssm_conv1d.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.ssm_dt.bias"),       "mirror: GDN ssm_dt.bias");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.ssm_a"),             "mirror: GDN ssm_a");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.ssm_beta.weight"),   "mirror: GDN ssm_beta.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.ssm_alpha.weight"),  "mirror: GDN ssm_alpha.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("blk.0.ssm_out.weight"),    "mirror: GDN ssm_out.weight");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_k_l3"),              "mirror: cache_k_l3");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_v_l3"),              "mirror: cache_v_l3");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_sj_kvarn_l3"),       "mirror: cache_sj_kvarn_l3");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_r_l0"),              "mirror: cache_r_l0");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_s_l0"),              "mirror: cache_s_l0");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_spk_l0"),            "mirror: cache_spk_l0");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_spv_l0"),            "mirror: cache_spv_l0");
    CHECK(!llama_tsplit_half_sync_keep_split("cache_spgb_l0"),           "mirror: cache_spgb_l0");
}

// Build a valid tiny 4-layer Qwen3.5 Dense GGUF (3 GDN layers: 0, 1, 2; 1 Full-Attn layer: 3).
static std::string write_synth_qwen35_gguf() {
    const uint32_t n_vocab     = 64;
    const uint32_t n_embd      = 256;
    const uint32_t n_ff        = 512;
    const uint32_t n_layer     = 4;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = 128;
    const uint32_t n_rot       = 64;
    const uint32_t ssm_d_conv  = 4;
    const uint32_t ssm_d_state = 128;
    const uint32_t ssm_n_group = 2;
    const uint32_t ssm_dt_rank = 4;
    const uint32_t ssm_d_inner = ssm_d_state * ssm_dt_rank; // 512
    const uint32_t key_dim     = ssm_d_state * ssm_n_group; // 256
    const uint32_t value_dim   = ssm_d_inner;               // 512
    const uint32_t conv_dim    = key_dim * 2 + value_dim;   // 1024

    gguf_context * gctx = gguf_init_empty();
    test_kv_writer kw(LLM_ARCH_QWEN35, gctx);
    kw.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "qwen35");
    kw.add_kv(LLM_KV_GENERAL_NAME, "qwen35-half-sync-synth");
    kw.add_kv(LLM_KV_VOCAB_SIZE, n_vocab);
    kw.add_kv(LLM_KV_CONTEXT_LENGTH, (uint32_t) 256);
    kw.add_kv(LLM_KV_EMBEDDING_LENGTH, n_embd);
    kw.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    kw.add_kv(LLM_KV_BLOCK_COUNT, n_layer);
    kw.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    kw.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);
    kw.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, n_embd_head);
    kw.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
    kw.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    kw.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, n_rot);
    kw.add_kv(LLM_KV_ROPE_FREQ_BASE, 1000000.0f);
    kw.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<int32_t>{ 16, 16, 32, 0 });
    kw.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, (uint32_t) 4);
    kw.add_kv(LLM_KV_SSM_CONV_KERNEL, ssm_d_conv);
    kw.add_kv(LLM_KV_SSM_INNER_SIZE, ssm_d_inner);
    kw.add_kv(LLM_KV_SSM_STATE_SIZE, ssm_d_state);
    kw.add_kv(LLM_KV_SSM_TIME_STEP_RANK, ssm_dt_rank);
    kw.add_kv(LLM_KV_SSM_GROUP_COUNT, ssm_n_group);

    // Minimal test tokenizer metadata (matches test-qwen4-day0).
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
    specs.push_back({ "token_embd.weight", { n_embd, n_vocab }, 0.08f, false });
    specs.push_back({ "output_norm.weight", { n_embd }, 1.0f, true });
    specs.push_back({ "output.weight", { n_embd, n_vocab }, 0.05f, false });

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        specs.push_back({ p + "attn_norm.weight",           { n_embd }, 1.0f, true });
        specs.push_back({ p + "post_attention_norm.weight", { n_embd }, 1.0f, true });
        if ((il + 1) % 4 != 0) {
            // GDN layer
            specs.push_back({ p + "attn_qkv.weight",   { n_embd, conv_dim },  0.04f, false });
            specs.push_back({ p + "attn_gate.weight",  { n_embd, value_dim }, 0.04f, false });
            specs.push_back({ p + "ssm_conv1d.weight", { ssm_d_conv, conv_dim }, 0.1f, false });
            specs.push_back({ p + "ssm_dt.bias",       { ssm_dt_rank }, 0.1f, false });
            specs.push_back({ p + "ssm_a",             { ssm_dt_rank }, 0.1f, false });
            specs.push_back({ p + "ssm_beta.weight",   { n_embd, ssm_dt_rank }, 0.04f, false });
            specs.push_back({ p + "ssm_alpha.weight",  { n_embd, ssm_dt_rank }, 0.04f, false });
            specs.push_back({ p + "ssm_norm.weight",   { ssm_d_state }, 1.0f, true });
            specs.push_back({ p + "ssm_out.weight",    { value_dim, n_embd }, 0.04f, false });
        } else {
            // Full-attention layer
            specs.push_back({ p + "attn_q.weight",      { n_embd, n_embd_head * n_head * 2 }, 0.04f, false });
            specs.push_back({ p + "attn_k.weight",      { n_embd, n_embd_head * n_head_kv },  0.04f, false });
            specs.push_back({ p + "attn_v.weight",      { n_embd, n_embd_head * n_head_kv },  0.04f, false });
            specs.push_back({ p + "attn_output.weight", { n_embd_head * n_head, n_embd },     0.04f, false });
            specs.push_back({ p + "attn_q_norm.weight", { n_embd_head }, 1.0f, true });
            specs.push_back({ p + "attn_k_norm.weight", { n_embd_head }, 1.0f, true });
        }
        specs.push_back({ p + "ffn_gate.weight", { n_embd, n_ff }, 0.04f, false });
        specs.push_back({ p + "ffn_up.weight",   { n_embd, n_ff }, 0.04f, false });
        specs.push_back({ p + "ffn_down.weight", { n_ff, n_embd }, 0.04f, false });
    }

    ggml_init_params gip = { (specs.size() + 16) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * tctx = ggml_init(gip);
    std::vector<std::vector<float>> storage(specs.size());
    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto & sp = specs[i];
        ggml_tensor * t = (sp.ne.size() == 1)
            ? ggml_new_tensor_1d(tctx, GGML_TYPE_F32, sp.ne[0])
            : ggml_new_tensor_2d(tctx, GGML_TYPE_F32, sp.ne[0], sp.ne[1]);
        ggml_set_name(t, sp.name.c_str());
        const size_t ne = (size_t) ggml_nelements(t);
        storage[i].resize(ne);
        for (size_t k = 0; k < ne; ++k) {
            storage[i][k] = sp.positive ? (0.9f + 0.1f * std::fabs(dist(rng))) : (sp.scale * dist(rng));
        }
        t->data = storage[i].data();
        gguf_add_tensor(gctx, t);
    }

    const long pid =
#ifdef _WIN32
        (long) _getpid();
#else
        (long) getpid();
#endif
    const std::string path = (std::filesystem::temp_directory_path() /
        ("test-tsplit-half-sync-qwen35-" + std::to_string(pid) + ".gguf")).string();
    const bool wrote = gguf_write_to_file(gctx, path.c_str(), false);
    CHECK(wrote, "wrote synthetic Qwen3.5 Dense GGUF to %s", path.c_str());
    ggml_free(tctx);
    gguf_free(gctx);
    return path;
}

static std::vector<float> run_model_decode(
        const std::string & model_path,
        bool                use_tsplit,
        int                 half_sync_env, // -1 = unset (default), 0 = "0", 1 = "1"
        bool                verify_split_states) {
    const bool half_sync = half_sync_env == 1;
    set_env_var("LLAMA_TSPLIT_HALF_SYNC", half_sync_env < 0 ? nullptr : (half_sync ? "1" : "0"));
    set_env_var("LLAMA_TSPLIT_SJKV_HEADS", "0");
    set_env_var("LLAMA_SM_TENSOR_EXACT", "0");

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr, "CPU backend device present");

    ggml_backend_dev_t devs_1[2] = { cpu_dev, nullptr };
    ggml_backend_dev_t devs_2[3] = { cpu_dev, cpu_dev, nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = use_tsplit ? 99 : 0;
    mp.split_mode   = use_tsplit ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_NONE;
    mp.devices      = use_tsplit ? devs_2 : devs_1;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(model != nullptr, "loaded model (tsplit=%d, half_sync=%d)", (int) use_tsplit, (int) half_sync);
    if (!model) {
        return {};
    }

    if (verify_split_states && use_tsplit) {
        auto query_axis = [&](const char * name, int64_t ne0, int64_t ne1) -> ggml_backend_meta_split_axis {
            const ggml_tensor * existing = model->get_tensor(name);
            if (existing != nullptr) {
                return llama_meta_device_get_split_state(existing, &model->get_split_state_ud).axis;
            }
            ggml_init_params pp = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * pctx = ggml_init(pp);
            ggml_tensor * probe = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, ne0, ne1);
            ggml_set_name(probe, name);
            const auto ss = llama_meta_device_get_split_state(probe, &model->get_split_state_ud);
            ggml_free(pctx);
            return ss.axis;
        };

        const auto expect_attn_axis = half_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1;
        const auto expect_out_axis  = half_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0;
        const auto expect_kv_axis   = half_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0;

        CHECK(model->get_split_state_ud.half_sync_state == (half_sync ? 1 : 0),
              "latched half_sync_state == %d", half_sync ? 1 : 0);

        // Layer 0 (GDN)
        CHECK(query_axis("blk.0.attn_qkv.weight",   256, 1024) == expect_attn_axis, "blk.0.attn_qkv.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.0.attn_gate.weight",  256, 512)  == expect_attn_axis, "blk.0.attn_gate.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.0.ssm_conv1d.weight", 4,   1024) == expect_attn_axis, "blk.0.ssm_conv1d.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.0.ssm_out.weight",    512, 256)  == expect_out_axis,  "blk.0.ssm_out.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("cache_r_l0",              3072, 1)   == expect_kv_axis,   "cache_r_l0 axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("cache_s_l0",              65536, 1)  == expect_kv_axis,   "cache_s_l0 axis (half_sync=%d)", (int) half_sync);

        // Layer 3 (Full-Attn)
        CHECK(query_axis("blk.3.attn_q.weight",      256, 1024) == expect_attn_axis, "blk.3.attn_q.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.3.attn_k.weight",      256, 256)  == expect_attn_axis, "blk.3.attn_k.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.3.attn_v.weight",      256, 256)  == expect_attn_axis, "blk.3.attn_v.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.3.attn_output.weight", 512, 256)  == expect_out_axis,  "blk.3.attn_output.weight axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("cache_k_l3",               256, 64)   == expect_kv_axis,   "cache_k_l3 axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("cache_v_l3",               256, 64)   == expect_kv_axis,   "cache_v_l3 axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("cache_sj_kvarn_l3",        512, 64)   == GGML_BACKEND_SPLIT_AXIS_MIRRORED, "cache_sj_kvarn_l3 mirrored (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("cache_spk_l0",             256, 8)    == expect_kv_axis,   "cache_spk_l0 axis (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.0.ffn_up.scale",       512, 1)    == GGML_BACKEND_SPLIT_AXIS_0, "blk.0.ffn_up.scale stays split (half_sync=%d)", (int) half_sync);
        CHECK(query_axis("blk.3.attn_q.scale",       1024, 1)   == (half_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0),
              "blk.3.attn_q.scale axis (half_sync=%d)", (int) half_sync);

        // FFN & Output head stay SPLIT in both modes!
        for (int il = 0; il < 4; ++il) {
            const std::string g = "blk." + std::to_string(il) + ".ffn_gate.weight";
            const std::string u = "blk." + std::to_string(il) + ".ffn_up.weight";
            const std::string d = "blk." + std::to_string(il) + ".ffn_down.weight";
            CHECK(query_axis(g.c_str(), 256, 512) == GGML_BACKEND_SPLIT_AXIS_1, "%s stays AXIS_1 (half_sync=%d)", g.c_str(), (int) half_sync);
            CHECK(query_axis(u.c_str(), 256, 512) == GGML_BACKEND_SPLIT_AXIS_1, "%s stays AXIS_1 (half_sync=%d)", u.c_str(), (int) half_sync);
            CHECK(query_axis(d.c_str(), 512, 256) == GGML_BACKEND_SPLIT_AXIS_0, "%s stays AXIS_0 (half_sync=%d)", d.c_str(), (int) half_sync);
        }
        CHECK(query_axis("output.weight", 256, 64) == GGML_BACKEND_SPLIT_AXIS_1, "output.weight stays AXIS_1 (half_sync=%d)", (int) half_sync);

        // Count AXIS_0 reduce-side weight tensors (exact count of AllReduce syncs per forward pass!).
        int n_ar_weights = 0;
        for (const auto & [tname, t] : model->tensors_by_name) {
            if (t == nullptr) { continue; }
            const auto ss = llama_meta_device_get_split_state(t, &model->get_split_state_ud);
            if (ss.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                    (tname.find(".attn_output.weight") != std::string::npos ||
                     tname.find(".ssm_out.weight") != std::string::npos ||
                     tname.find(".ffn_down.weight") != std::string::npos)) {
                ++n_ar_weights;
            }
        }
        const int want_ar = half_sync ? 4 : 8;
        CHECK(n_ar_weights == want_ar, "AllReduce weight count == %d (got %d, half_sync=%d)", want_ar, n_ar_weights, (int) half_sync);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 16;
    cp.n_ubatch        = 16;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr, "initialized context (tsplit=%d, half_sync=%d)", (int) use_tsplit, (int) half_sync);
    if (!ctx) {
        llama_model_free(model);
        return {};
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> all_logits;

    // 1) Prefill 6 tokens (exercises GDN chunked path + KV write + FFN).
    llama_token prompt[6] = { 1, 5, 11, 23, 7, 42 };
    llama_batch b = llama_batch_get_one(prompt, 6);
    CHECK(llama_decode(ctx, b) == 0, "prefill T=6 succeeded (tsplit=%d, half_sync=%d)", (int) use_tsplit, (int) half_sync);
    const float * lg = llama_get_logits_ith(ctx, -1);
    all_logits.insert(all_logits.end(), lg, lg + n_vocab);

    // 2) 4 autoregressive decode steps (exercises GDN recurrent state + KV attention reads).
    for (int step = 0; step < 4; ++step) {
        llama_token tok = (llama_token) ((step * 13 + 9) % n_vocab);
        llama_batch bd = llama_batch_get_one(&tok, 1);
        CHECK(llama_decode(ctx, bd) == 0, "decode step %d succeeded (tsplit=%d, half_sync=%d)", step, (int) use_tsplit, (int) half_sync);
        const float * lg_d = llama_get_logits_ith(ctx, -1);
        all_logits.insert(all_logits.end(), lg_d, lg_d + n_vocab);
    }

    llama_free(ctx);
    llama_model_free(model);
    set_env_var("LLAMA_TSPLIT_HALF_SYNC", nullptr);
    return all_logits;
}

static double compute_kld_max(const std::vector<float> & a, const std::vector<float> & b, int n_vocab, float & max_abs_out) {
    max_abs_out = 0.0f;
    double max_kld = 0.0;
    const size_t n_steps = a.size() / (size_t) n_vocab;
    for (size_t s = 0; s < n_steps; ++s) {
        const float * pa = a.data() + s * n_vocab;
        const float * pb = b.data() + s * n_vocab;
        double ma = pa[0], mb = pb[0];
        for (int i = 0; i < n_vocab; ++i) {
            max_abs_out = std::max(max_abs_out, std::fabs(pa[i] - pb[i]));
            ma = std::max(ma, (double) pa[i]);
            mb = std::max(mb, (double) pb[i]);
        }
        double za = 0.0, zb = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            za += std::exp((double) pa[i] - ma);
            zb += std::exp((double) pb[i] - mb);
        }
        double kld = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            const double p = std::exp((double) pa[i] - ma) / za;
            const double q = std::exp((double) pb[i] - mb) / zb;
            if (p > 1e-30 && q > 1e-30) {
                kld += p * std::log(p / q);
            }
        }
        max_kld = std::max(max_kld, std::fabs(kld));
    }
    return max_kld;
}

int main() {
    llama_backend_init();

    test_eligibility_and_classifier();

    const std::string path = write_synth_qwen35_gguf();

    const std::vector<float> ref_1dev = run_model_decode(path, /*use_tsplit=*/ false, /*half_sync_env=*/ -1, false);
    const std::vector<float> def_2dev = run_model_decode(path, /*use_tsplit=*/ true,  /*half_sync_env=*/ -1, true);
    const std::vector<float> std_2dev = run_model_decode(path, /*use_tsplit=*/ true,  /*half_sync_env=*/  0, true);
    const std::vector<float> hs_2dev  = run_model_decode(path, /*use_tsplit=*/ true,  /*half_sync_env=*/  1, true);

    CHECK(!ref_1dev.empty() && ref_1dev.size() == def_2dev.size() &&
          ref_1dev.size() == std_2dev.size() && ref_1dev.size() == hs_2dev.size(),
          "logit vector sizes match (%zu)", ref_1dev.size());

    if (!ref_1dev.empty() && ref_1dev.size() == hs_2dev.size()) {
        float max_abs_1dev = 0.0f, max_abs_2dev = 0.0f;
        const double kld_vs_1dev = compute_kld_max(ref_1dev, hs_2dev, 64, max_abs_1dev);
        const double kld_vs_2dev = compute_kld_max(std_2dev, hs_2dev, 64, max_abs_2dev);
        std::printf("PARITY half_sync vs 1dev: max_abs=%.3e max_kld=%.3e | vs std_tsplit: max_abs=%.3e max_kld=%.3e\n",
                    max_abs_1dev, kld_vs_1dev, max_abs_2dev, kld_vs_2dev);
        CHECK(max_abs_1dev < 1e-4f && kld_vs_1dev < 1e-9, "half_sync matches 1-device reference (max_abs=%.3e, kld=%.3e)", max_abs_1dev, kld_vs_1dev);
        CHECK(max_abs_2dev < 1e-4f && kld_vs_2dev < 1e-9, "half_sync matches standard -sm tensor (max_abs=%.3e, kld=%.3e)", max_abs_2dev, kld_vs_2dev);
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);

    llama_backend_free();
    std::printf("TEST_TSPLIT_HALF_SYNC %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
