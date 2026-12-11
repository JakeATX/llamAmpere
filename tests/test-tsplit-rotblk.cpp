// -sm tensor split of rotated 8-bit weights (AI8H, ConvRot Q8_CR) on 2 CPU devices vs 1 device.
// A K slice of a rotated tensor must hold whole rotation blocks: AI8H rotates with H256 when the slice K % 256 == 0 (else H128),
// ConvRot in groups of 256. The FFN down projection (split on K) of a tiny Qwen3.5 Dense model is quantized to those types with
// n_ff an odd multiple of 256: AI8H at 768 even (a 128 unit would cut 384 / 384) and 1280 at -ts 0.7,0.3 (896 / 384), plus a
// Q8_0 gate/up + Q8_CR down case at 768 (Q8_CR's own 256 block already forces the cut there, so it only checks the copy path;
// the ConvRot rule matters for attention head units, which this test does not cover).
// Checks: every ffn_down slice is a multiple of 256, and the 2-device logits match the 1-device reference (prefill + decode).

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

// Tiny 4-layer Qwen3.5 Dense GGUF (3 GDN + 1 full attention, F32) whose FFN weights use the given types.
static std::string write_synth_qwen35_gguf(uint32_t n_ff, ggml_type t_gate_up, ggml_type t_down, const char * tag) {
    const uint32_t n_vocab     = 64;
    const uint32_t n_embd      = 256;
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
    kw.add_kv(LLM_KV_GENERAL_NAME, "qwen35-rotblk-synth");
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

    struct Spec { std::string name; std::vector<int64_t> ne; float scale; bool positive; ggml_type type = GGML_TYPE_F32; };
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
        specs.push_back({ p + "ffn_gate.weight", { n_embd, n_ff }, 0.04f, false, t_gate_up });
        specs.push_back({ p + "ffn_up.weight",   { n_embd, n_ff }, 0.04f, false, t_gate_up });
        specs.push_back({ p + "ffn_down.weight", { n_ff, n_embd }, 0.04f, false, t_down });
    }

    ggml_init_params gip = { (specs.size() + 16) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * tctx = ggml_init(gip);
    std::vector<std::vector<float>> storage(specs.size());
    std::vector<std::vector<uint8_t>> qstorage(specs.size());
    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto & sp = specs[i];
        ggml_tensor * t = (sp.ne.size() == 1)
            ? ggml_new_tensor_1d(tctx, GGML_TYPE_F32, sp.ne[0])
            : ggml_new_tensor_2d(tctx, sp.type, sp.ne[0], sp.ne[1]);
        ggml_set_name(t, sp.name.c_str());
        const size_t ne = (size_t) ggml_nelements(t);
        storage[i].resize(ne);
        for (size_t k = 0; k < ne; ++k) {
            storage[i][k] = sp.positive ? (0.9f + 0.1f * std::fabs(dist(rng))) : (sp.scale * dist(rng));
        }
        if (t->type != GGML_TYPE_F32) {
            qstorage[i].resize(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, storage[i].data(), qstorage[i].data(), 0, t->ne[1], t->ne[0], nullptr);
            t->data = qstorage[i].data();
        } else {
            t->data = storage[i].data();
        }
        gguf_add_tensor(gctx, t);
    }

    const long pid =
#ifdef _WIN32
        (long) _getpid();
#else
        (long) getpid();
#endif
    const std::string path = (std::filesystem::temp_directory_path() /
        ("test-tsplit-rotblk-" + std::string(tag) + "-" + std::to_string(pid) + ".gguf")).string();
    const bool wrote = gguf_write_to_file(gctx, path.c_str(), false);
    CHECK(wrote, "wrote synthetic Qwen3.5 Dense GGUF (%s) to %s", tag, path.c_str());
    ggml_free(tctx);
    gguf_free(gctx);
    return path;
}


static std::vector<float> run_model(const std::string & path, bool use_tsplit, const float * ts, const char * tag) {
    set_env_var("LLAMA_TSPLIT_SJKV_HEADS", "0");
    set_env_var("LLAMA_SM_TENSOR_EXACT", "0");
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs_1[2] = { cpu_dev, nullptr };
    ggml_backend_dev_t devs_2[3] = { cpu_dev, cpu_dev, nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = use_tsplit ? 99 : 0;
    mp.split_mode   = use_tsplit ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_NONE;
    mp.devices      = use_tsplit ? devs_2 : devs_1;
    mp.tensor_split = use_tsplit ? ts : nullptr;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model != nullptr, "%s: loaded (tsplit=%d)", tag, (int) use_tsplit);
    if (!model) {
        return {};
    }
    if (use_tsplit) {
        for (int il = 0; il < 4; ++il) {
            const std::string d = "blk." + std::to_string(il) + ".ffn_down.weight";
            const ggml_tensor * t = model->get_tensor(d.c_str());
            const auto ss = llama_meta_device_get_split_state(t, &model->get_split_state_ud);
            CHECK(ss.axis == GGML_BACKEND_SPLIT_AXIS_0, "%s: %s split on K", tag, d.c_str());
            if (il == 0) {
                std::printf("     %s: %s K=%lld slices %lld | %lld\n", tag, d.c_str(), (long long) t->ne[0], (long long) ss.ne[0], (long long) ss.ne[1]);
            }
            CHECK(ss.ne[0] % 256 == 0 && ss.ne[1] % 256 == 0 && ss.ne[0] + ss.ne[1] == t->ne[0],
                  "%s: %s slices %lld | %lld are whole 256 rotation blocks", tag, d.c_str(), (long long) ss.ne[0], (long long) ss.ne[1]);
        }
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 16; cp.n_ubatch = 16; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr, "%s: context (tsplit=%d)", tag, (int) use_tsplit);
    if (!ctx) {
        llama_model_free(model);
        return {};
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out;
    llama_token prompt[6] = { 1, 5, 11, 23, 7, 42 };
    CHECK(llama_decode(ctx, llama_batch_get_one(prompt, 6)) == 0, "%s: prefill (tsplit=%d)", tag, (int) use_tsplit);
    const float * lg = llama_get_logits_ith(ctx, -1);
    out.insert(out.end(), lg, lg + n_vocab);
    for (int step = 0; step < 4; ++step) {
        llama_token tok = (llama_token) ((step * 13 + 9) % n_vocab);
        CHECK(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0, "%s: decode %d (tsplit=%d)", tag, step, (int) use_tsplit);
        const float * l2 = llama_get_logits_ith(ctx, -1);
        out.insert(out.end(), l2, l2 + n_vocab);
    }
    llama_free(ctx);
    llama_model_free(model);
    return out;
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
    struct Case { const char * tag; uint32_t n_ff; ggml_type gu; ggml_type down; float ts[2]; };
    const Case cases[] = {
        { "ai8h-768-even",    768,  GGML_TYPE_AI8H, GGML_TYPE_AI8H,  { 0.5f, 0.5f } },
        { "ai8h-1280-uneven", 1280, GGML_TYPE_AI8H, GGML_TYPE_AI8H,  { 0.7f, 0.3f } },
        { "q8cr-768-even",    768,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_CR, { 0.5f, 0.5f } },
    };
    for (const Case & c : cases) {
        const std::string path = write_synth_qwen35_gguf(c.n_ff, c.gu, c.down, c.tag);
        const std::vector<float> ref = run_model(path, false, nullptr, c.tag);
        const std::vector<float> two = run_model(path, true, c.ts, c.tag);
        CHECK(!ref.empty() && ref.size() == two.size(), "%s: logit sizes match (%zu)", c.tag, ref.size());
        if (!ref.empty() && ref.size() == two.size()) {
            float max_abs = 0.0f;
            const double kld = compute_kld_max(ref, two, 64, max_abs);
            std::printf("     %s: 2 devices vs 1: max_abs=%.3e max_kld=%.3e\n", c.tag, max_abs, kld);
            CHECK(max_abs < 1e-3f && kld < 1e-6, "%s: 2-device logits match 1 device (max_abs=%.3e, kld=%.3e)", c.tag, max_abs, kld);
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    llama_backend_free();
    std::printf("TEST_TSPLIT_ROTBLK %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
