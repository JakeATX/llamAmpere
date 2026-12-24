// Synthetic CPU unit tests for Day-Zero Qwen4 features, loader sidecar skipping, dense Qwen4,
// NextN hidden width, PLE/DFlash overflow guards, output_gate_type (silu vs sigmoid),
// auto:rm24h / AI+ v2 slab sizing, and merged w_down_inject HC fused/unfused decode equivalence.

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "test-kv-writer.h"
#include "../src/llama-arch.h"
#include "../src/llama-draft-vocab-compact.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "../src/llama-mtp-vocab-builtin.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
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

struct q4_tensor_spec {
    std::string name;
    ggml_type type;
    std::vector<int64_t> ne;
};

struct q4_cfg {
    uint32_t n_vocab          = 64;
    uint32_t n_embd           = 512;
    uint32_t n_layer          = 2;
    uint32_t n_nextn          = 0;
    uint32_t n_ff             = 128;
    uint32_t n_head           = 4;
    uint32_t n_head_kv        = 2;
    uint32_t n_embd_head      = 128;
    uint32_t n_rot            = 64;
    uint32_t attn_interval    = 2;
    uint32_t ssm_d_conv       = 4;
    uint32_t ssm_d_inner      = 256;
    uint32_t ssm_d_state      = 128;
    uint32_t ssm_dt_rank      = 2;
    uint32_t ssm_n_group      = 2;
    uint32_t hc               = 4;
    uint32_t hc_lr            = 64;
    uint32_t n_expert         = 0;
    uint32_t n_expert_used    = 0;
    uint32_t indexer_n_head   = 4;
    uint32_t indexer_top_k    = 2048;
    bool     with_qsa         = false;
    bool     merged_hc        = true;
    bool     nextn_hc_head    = true;
    bool     nextn_sidecars   = false;
    ggml_type hc_weight_type  = GGML_TYPE_BF16;
    std::string output_gate   = "sigmoid";
    bool     set_output_gate  = true;
    uint32_t ple_ngram        = 0;
    uint32_t ple_hpn          = 0;
};

static void add_qwen4_kvs(gguf_context * meta, const q4_cfg & c) {
    test_kv_writer ms(LLM_ARCH_QWEN4EXP, meta);
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "qwen4exp");
    ms.add_kv(LLM_KV_VOCAB_SIZE, c.n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(1024));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, c.n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT, c.n_layer + c.n_nextn);
    if (c.n_nextn > 0) {
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, c.n_nextn);
    }
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, c.n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, c.n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, c.n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, c.n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, c.n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, c.n_rot);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({ 8, 8, 8, 8 }));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, c.attn_interval);

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL, c.ssm_d_conv);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE, c.ssm_d_inner);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE, c.ssm_d_state);
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, c.ssm_dt_rank);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT, c.ssm_n_group);
    if (c.set_output_gate) {
        ms.add_kv(LLM_KV_SSM_OUTPUT_GATE_TYPE, c.output_gate.c_str());
    }

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, c.hc);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, c.hc_lr);

    if (c.n_expert > 0) {
        ms.add_kv(LLM_KV_EXPERT_COUNT, c.n_expert);
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT, c.n_expert_used);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, c.n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, c.n_ff);
    }

    if (c.with_qsa) {
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, c.indexer_n_head);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, c.indexer_top_k);
        std::vector<uint32_t> cr(c.n_layer + c.n_nextn, 0);
        for (uint32_t il = 0; il < c.n_layer + c.n_nextn; ++il) {
            const bool is_recr = (il < c.n_layer) && ((il + 1) % c.attn_interval != 0);
            if (!is_recr) {
                cr[il] = 4;
            }
        }
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, cr);
    }

    if (c.ple_ngram > 0) {
        ms.add_kv(LLM_KV_PLE_LAYERS, std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE, c.ple_ngram);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM, c.ple_hpn);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL, uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID, uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(32));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS, std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS, std::vector<uint64_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES, std::vector<uint64_t>({ c.n_vocab }));
    }

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> tokens(c.n_vocab);
    for (uint32_t i = 0; i < c.n_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST, tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(c.n_vocab, 0.0f));
}

static std::vector<q4_tensor_spec> build_qwen4_specs(const q4_cfg & c) {
    LLM_TN tn(LLM_ARCH_QWEN4EXP);
    std::vector<q4_tensor_spec> specs;
    const int64_t hc     = c.hc;
    const int64_t hc_dim = (int64_t) c.n_embd * hc;
    const int64_t hc_lr  = c.hc_lr;
    const int64_t n_embd = c.n_embd;

    specs.push_back({ tn(LLM_TENSOR_TOKEN_EMBD, "weight").str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_vocab } });
    specs.push_back({ tn(LLM_TENSOR_OUTPUT, "weight").str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_vocab } });
    specs.push_back({ tn(LLM_TENSOR_HC_HEAD_NORM, "weight").str(), GGML_TYPE_F32, { n_embd, hc } });
    specs.push_back({ tn(LLM_TENSOR_HC_HEAD_DOWN, "weight").str(), GGML_TYPE_F32, { hc_dim, hc_lr } });
    specs.push_back({ tn(LLM_TENSOR_HC_HEAD_UP, "weight").str(), GGML_TYPE_F32, { hc_lr, hc_dim } });

    const uint32_t total_layers = c.n_layer + c.n_nextn;
    for (uint32_t il = 0; il < total_layers; ++il) {
        const bool is_nextn = il >= c.n_layer;
        const bool is_recr  = !is_nextn && ((il + 1) % c.attn_interval != 0);
        const int bid = (int) il;

        specs.push_back({ tn(LLM_TENSOR_HC_ATTN_NORM, "weight", bid).str(), GGML_TYPE_F32, { n_embd, hc } });
        specs.push_back({ tn(LLM_TENSOR_HC_ATTN_UP, "weight", bid).str(), c.hc_weight_type, { hc_lr, hc_dim } });
        if (c.merged_hc) {
            specs.push_back({ tn(LLM_TENSOR_HC_ATTN_DOWN_INJECT, "weight", bid).str(), c.hc_weight_type, { hc_dim, hc_lr + hc } });
        } else {
            specs.push_back({ tn(LLM_TENSOR_HC_ATTN_DOWN, "weight", bid).str(), c.hc_weight_type, { hc_dim, hc_lr } });
            specs.push_back({ tn(LLM_TENSOR_HC_ATTN_INJECT, "weight", bid).str(), c.hc_weight_type, { hc_dim, hc } });
        }

        specs.push_back({ tn(LLM_TENSOR_HC_FFN_NORM, "weight", bid).str(), GGML_TYPE_F32, { n_embd, hc } });
        specs.push_back({ tn(LLM_TENSOR_HC_FFN_UP, "weight", bid).str(), c.hc_weight_type, { hc_lr, hc_dim } });
        if (c.merged_hc) {
            specs.push_back({ tn(LLM_TENSOR_HC_FFN_DOWN_INJECT, "weight", bid).str(), c.hc_weight_type, { hc_dim, hc_lr + hc } });
        } else {
            specs.push_back({ tn(LLM_TENSOR_HC_FFN_DOWN, "weight", bid).str(), c.hc_weight_type, { hc_dim, hc_lr } });
            specs.push_back({ tn(LLM_TENSOR_HC_FFN_INJECT, "weight", bid).str(), c.hc_weight_type, { hc_dim, hc } });
        }

        if (!is_recr) {
            const int64_t n_q = (int64_t) c.n_embd_head * c.n_head * 2;
            const int64_t n_k = (int64_t) c.n_embd_head * c.n_head_kv;
            const int64_t n_v = (int64_t) c.n_embd_head * c.n_head_kv;
            specs.push_back({ tn(LLM_TENSOR_ATTN_Q, "weight", bid).str(), GGML_TYPE_F32, { n_embd, n_q } });
            specs.push_back({ tn(LLM_TENSOR_ATTN_K, "weight", bid).str(), GGML_TYPE_F32, { n_embd, n_k } });
            specs.push_back({ tn(LLM_TENSOR_ATTN_V, "weight", bid).str(), GGML_TYPE_F32, { n_embd, n_v } });
            specs.push_back({ tn(LLM_TENSOR_ATTN_OUT, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.n_embd_head * c.n_head, n_embd } });
            specs.push_back({ tn(LLM_TENSOR_ATTN_Q_NORM, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.n_embd_head } });
            specs.push_back({ tn(LLM_TENSOR_ATTN_K_NORM, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.n_embd_head } });

            if (is_nextn && c.nextn_sidecars) {
                for (const char * sfx : { "scale", "input_scale", "su", "sv", "suh", "svh" }) {
                    specs.push_back({ tn(LLM_TENSOR_ATTN_Q, sfx, bid).str(), GGML_TYPE_F32, { 1 } });
                    specs.push_back({ tn(LLM_TENSOR_ATTN_OUT, sfx, bid).str(), GGML_TYPE_F32, { 1 } });
                }
                specs.push_back({ tn(LLM_TENSOR_ATTN_K, "k_scale", bid).str(), GGML_TYPE_F32, { 1 } });
                specs.push_back({ tn(LLM_TENSOR_ATTN_V, "v_scale", bid).str(), GGML_TYPE_F32, { 1 } });
                specs.push_back({ tn(LLM_TENSOR_ATTN_K, "scale", bid).str(), GGML_TYPE_F32, { 1 } });
                specs.push_back({ tn(LLM_TENSOR_ATTN_V, "scale", bid).str(), GGML_TYPE_F32, { 1 } });
            }

            if (c.with_qsa) {
                specs.push_back({ tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.indexer_n_head * 128 } });
                specs.push_back({ tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", bid).str(), GGML_TYPE_F32, { n_embd, 128 } });
                specs.push_back({ tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", bid).str(), GGML_TYPE_F32, { 128 } });
                specs.push_back({ tn(LLM_TENSOR_INDEXER_K_NORM, "weight", bid).str(), GGML_TYPE_F32, { 128 } });
            }
        } else {
            const int64_t key_dim   = (int64_t) c.ssm_d_state * c.ssm_n_group;
            const int64_t value_dim = (int64_t) c.ssm_d_state * c.ssm_dt_rank;
            const int64_t conv_dim  = key_dim * 2 + value_dim;
            specs.push_back({ tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", bid).str(), GGML_TYPE_F32, { n_embd, conv_dim + value_dim } });
            specs.push_back({ tn(LLM_TENSOR_SSM_CONV1D, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.ssm_d_conv, conv_dim } });
            specs.push_back({ tn(LLM_TENSOR_SSM_DT, "bias", bid).str(), GGML_TYPE_F32, { (int64_t) c.ssm_dt_rank } });
            specs.push_back({ tn(LLM_TENSOR_SSM_A_NOSCAN, bid).str(), GGML_TYPE_F32, { (int64_t) c.ssm_dt_rank } });
            specs.push_back({ tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", bid).str(), GGML_TYPE_F32, { n_embd, 2 * (int64_t) c.ssm_dt_rank } });
            specs.push_back({ tn(LLM_TENSOR_SSM_NORM, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.ssm_d_state } });
            specs.push_back({ tn(LLM_TENSOR_SSM_OUT, "weight", bid).str(), GGML_TYPE_F32, { value_dim, n_embd } });
        }

        if (c.n_expert == 0) {
            specs.push_back({ tn(LLM_TENSOR_FFN_GATE, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_ff } });
            specs.push_back({ tn(LLM_TENSOR_FFN_UP, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_ff } });
            specs.push_back({ tn(LLM_TENSOR_FFN_DOWN, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.n_ff, n_embd } });
        } else {
            specs.push_back({ tn(LLM_TENSOR_FFN_GATE_INP, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_expert } });
            specs.push_back({ tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_ff, (int64_t) c.n_expert } });
            specs.push_back({ tn(LLM_TENSOR_FFN_UP_EXPS, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_ff, (int64_t) c.n_expert } });
            specs.push_back({ tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.n_ff, n_embd, (int64_t) c.n_expert } });
            specs.push_back({ tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", bid).str(), GGML_TYPE_F32, { n_embd } });
            specs.push_back({ tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_ff } });
            specs.push_back({ tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", bid).str(), GGML_TYPE_F32, { n_embd, (int64_t) c.n_ff } });
            specs.push_back({ tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", bid).str(), GGML_TYPE_F32, { (int64_t) c.n_ff, n_embd } });
        }

        if (is_nextn) {
            specs.push_back({ tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", bid).str(), GGML_TYPE_F32, { 2 * n_embd, n_embd } });
            specs.push_back({ tn(LLM_TENSOR_NEXTN_ENORM, "weight", bid).str(), GGML_TYPE_F32, { n_embd } });
            specs.push_back({ tn(LLM_TENSOR_NEXTN_HNORM, "weight", bid).str(), GGML_TYPE_F32, { n_embd, hc } });
            if (c.nextn_hc_head) {
                specs.push_back({ tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", bid).str(), GGML_TYPE_F32, { n_embd, hc } });
                specs.push_back({ tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", bid).str(), GGML_TYPE_F32, { hc_dim, hc_lr } });
                specs.push_back({ tn(LLM_TENSOR_NEXTN_HC_HEAD_UP, "weight", bid).str(), GGML_TYPE_F32, { hc_lr, hc_dim } });
            }
            if (c.nextn_sidecars) {
                specs.push_back({ tn(LLM_TENSOR_NEXTN_EH_PROJ, "scale", bid).str(), GGML_TYPE_F32, { 1 } });
                specs.push_back({ tn(LLM_TENSOR_NEXTN_EH_PROJ, "input_scale", bid).str(), GGML_TYPE_F32, { 1 } });
            }
        }
    }
    return specs;
}

static void fill_deterministic_tensor(ggml_tensor * t, const char * name) {
    std::mt19937 rng((uint32_t) std::hash<std::string>{}(name));
    std::normal_distribution<float> dist(0.0f, 0.05f);
    const std::string sname(name);
    const bool is_ssm_a = sname.size() >= 6 && sname.compare(sname.size() - 6, 6, ".ssm_a") == 0;
    const bool is_norm  = sname.find("norm") != std::string::npos;
    const int64_t n = ggml_nelements(t);
    std::vector<float> vals((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        float v = dist(rng);
        if (is_ssm_a) {
            v = -std::exp(v);
        } else if (is_norm) {
            v = 1.0f + 0.1f * v;
        }
        vals[(size_t) i] = v;
    }
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(t->data, vals.data(), (size_t) n * sizeof(float));
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_bf16_t * dst = (ggml_bf16_t *) t->data;
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = ggml_fp32_to_bf16(vals[(size_t) i]);
        }
    } else {
        GGML_ABORT("unsupported tensor fill type");
    }
}

static std::string write_qwen4_gguf_file(const char * tag, const q4_cfg & c) {
    const std::vector<q4_tensor_spec> specs = build_qwen4_specs(c);
    size_t total_bytes = specs.size() * ggml_tensor_overhead() * 2 + 131072;
    for (const auto & sp : specs) {
        int64_t ne = 1;
        for (int64_t d : sp.ne) {
            ne *= d;
        }
        total_bytes += (size_t) ne * ggml_type_size(sp.type) + 512;
    }

    ggml_context * ctx = ggml_init({ total_bytes, nullptr, false });
    gguf_context * g = gguf_init_empty();
    add_qwen4_kvs(g, c);

    for (const auto & sp : specs) {
        ggml_tensor * t = ggml_new_tensor(ctx, sp.type, (int) sp.ne.size(), sp.ne.data());
        ggml_set_name(t, sp.name.c_str());
        fill_deterministic_tensor(t, sp.name.c_str());
        gguf_add_tensor(g, t);
    }

    std::string path = std::string(P_tmpdir) + "/test-qwen4-day0-" + tag + "-" + std::to_string((long) getpid()) + ".gguf";
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    GGML_ASSERT(ok);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static llama_model * make_qwen4_user_model(const q4_cfg & c) {
    gguf_context * g = gguf_init_empty();
    add_qwen4_kvs(g, c);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    llama_model * m = llama_model_init_from_user(g, [](ggml_tensor * t, void *) {
        fill_deterministic_tensor(t, t->name);
    }, nullptr, mp);
    gguf_free(g);
    return m;
}

static std::vector<float> decode_single_token_logits(
        llama_model * m, bool with_mtp, bool offload_gpu = false,
        uint32_t * out_hc_down = nullptr, uint32_t * out_hc_up = nullptr) {
    struct hc_counts {
        uint32_t down = 0;
        uint32_t up   = 0;
    } counts;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = offload_gpu;
    cp.cb_eval = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
        if (!ask) {
            auto * c = (hc_counts *) ud;
            if (t->op == GGML_OP_DSV4_HC_DOWN) {
                ++c->down;
            } else if (t->op == GGML_OP_DSV4_HC_UP) {
                ++c->up;
            }
        }
        return true;
    };
    cp.cb_eval_user_data = &counts;
    llama_context * tgt = llama_init_from_model(m, cp);
    if (!tgt) {
        return {};
    }
    common_batch b(tgt);
    b.add(1, 0, 0, true);
    b.add(2, 1, 0, true);
    if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
        llama_free(tgt);
        return {};
    }
    const float * lptr = llama_get_logits_ith(tgt, 1);
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    std::vector<float> logits(lptr, lptr + nv);

    if (with_mtp) {
        llama_context_params dcp = cp;
        dcp.cb_eval = nullptr;
        dcp.cb_eval_user_data = nullptr;
        dcp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        dcp.ctx_other = tgt;
        llama_context * dft = llama_init_from_model(m, dcp);
        if (!dft) {
            llama_free(tgt);
            return {};
        }
        common_batch db(dft);
        const int32_t n_h = llama_model_n_embd_nextn(m);
        std::vector<float> zero_h((size_t) n_h, 0.01f);
        const int32_t idx = db.add(1, 0, 0, true);
        db.set_embd_state(idx, { zero_h.data(), 1, (size_t) n_h });
        const int rc = llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, db.get());
        llama_free(dft);
        if (rc != 0) {
            llama_free(tgt);
            return {};
        }
    }

    if (out_hc_down) { *out_hc_down = counts.down; }
    if (out_hc_up)   { *out_hc_up   = counts.up;   }
    llama_free(tgt);
    return logits;
}

static std::vector<float> decode_np4_unified_qsa_logits(
        llama_model * m, bool offload_gpu, uint32_t * out_rows_packed_ops = nullptr) {
    uint32_t rows_packed_ops = 0;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_seq_max = 4;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = offload_gpu;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.cb_eval = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
        if (ask) {
            return t->op == GGML_OP_TOP_K_ROWS_PACKED;
        }
        if (t->op == GGML_OP_TOP_K_ROWS_PACKED) {
            ++(*(uint32_t *) ud);
        }
        return true;
    };
    cp.cb_eval_user_data = &rows_packed_ops;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) {
        return {};
    }

    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    const int32_t lens[4] = { 19, 11, 25, 13 };

    // Multi-sequence unified prefill batch (exercises sel_group > 1 + per-sequence pools + incomplete tails)
    {
        common_batch b(ctx);
        for (int32_t s = 0; s < 4; ++s) {
            for (int32_t p = 0; p < lens[s]; ++p) {
                const llama_token tok = (llama_token) (1 + (p * 13 + s * 7) % (nv - 1));
                b.add(tok, p, s, p == lens[s] - 1);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            llama_free(ctx);
            return {};
        }
    }

    // Simultaneous 4-sequence decode step (n_tokens=4, n_seqs_unq=4 -> sel_group=1 maskless packed path)
    std::vector<float> out;
    {
        common_batch b(ctx);
        int32_t idxs[4] = {};
        for (int32_t s = 0; s < 4; ++s) {
            const llama_token tok = (llama_token) (1 + (s * 17 + 3) % (nv - 1));
            idxs[s] = b.add(tok, lens[s], s, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            llama_free(ctx);
            return {};
        }
        out.reserve((size_t) nv * 4);
        for (int32_t s = 0; s < 4; ++s) {
            const float * lp = llama_get_logits_ith(ctx, idxs[s]);
            if (!lp) {
                llama_free(ctx);
                return {};
            }
            out.insert(out.end(), lp, lp + nv);
        }
    }

    if (out_rows_packed_ops) {
        *out_rows_packed_ops = rows_packed_ops;
    }
    llama_free(ctx);
    return out;
}

#ifndef _WIN32
struct hc_child_res {
    uint32_t down_cnt = 0;
    uint32_t up_cnt   = 0;
    std::vector<float> logits;
};

static hc_child_res run_hc_fused_child(const char * self_exe, const std::string & path, const char * env_val) {
    hc_child_res res;
    int pfd[2];
    if (pipe(pfd) != 0) {
        return res;
    }
    char fd_str[32];
    std::snprintf(fd_str, sizeof(fd_str), "%d", pfd[1]);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        char * child_argv[] = {
            const_cast<char *>(self_exe),
            const_cast<char *>("--hc-child"),
            const_cast<char *>(path.c_str()),
            const_cast<char *>(env_val),
            fd_str,
            nullptr,
        };
        execvp(self_exe, child_argv);
        _exit(127);
    }
    close(pfd[1]);
    uint32_t hdr[3] = { 0, 0, 0 };
    if (read(pfd[0], hdr, sizeof(hdr)) == (ssize_t) sizeof(hdr) && hdr[2] > 0) {
        res.down_cnt = hdr[0];
        res.up_cnt   = hdr[1];
        res.logits.resize(hdr[2]);
        const size_t bytes = (size_t) hdr[2] * sizeof(float);
        size_t off = 0;
        while (off < bytes) {
            const ssize_t r = read(pfd[0], (char *) res.logits.data() + off, bytes - off);
            if (r <= 0) {
                break;
            }
            off += (size_t) r;
        }
    }
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) {
        res.logits.clear();
    }
    return res;
}

static hc_child_res run_qsa_parity_child(
        const char * self_exe, const std::string & path, const char * mode, const char * env_val) {
    hc_child_res res;
    int pfd[2];
    if (pipe(pfd) != 0) {
        return res;
    }
    char fd_str[32];
    std::snprintf(fd_str, sizeof(fd_str), "%d", pfd[1]);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        char * child_argv[] = {
            const_cast<char *>(self_exe),
            const_cast<char *>(mode),
            const_cast<char *>(path.c_str()),
            const_cast<char *>(env_val),
            fd_str,
            nullptr,
        };
        execvp(self_exe, child_argv);
        _exit(127);
    }
    close(pfd[1]);
    uint32_t hdr[2] = { 0, 0 };
    if (read(pfd[0], hdr, sizeof(hdr)) == (ssize_t) sizeof(hdr) && hdr[1] > 0) {
        res.down_cnt = hdr[0];
        res.logits.resize(hdr[1]);
        const size_t bytes = (size_t) hdr[1] * sizeof(float);
        size_t off = 0;
        while (off < bytes) {
            const ssize_t r = read(pfd[0], (char *) res.logits.data() + off, bytes - off);
            if (r <= 0) {
                break;
            }
            off += (size_t) r;
        }
    }
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) {
        res.logits.clear();
    }
    return res;
}
#endif

int main(int argc, char ** argv) {
#ifndef _WIN32
    if (argc == 5 && std::strcmp(argv[1], "--hc-child") == 0) {
        setenv("LLAMA_HC_FUSED", argv[3], 1);
        const int out_fd = std::atoi(argv[4]);
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * m = llama_model_load_from_file(argv[2], mp);
        uint32_t down_cnt = 0, up_cnt = 0;
        std::vector<float> out;
        if (m) {
            out = decode_single_token_logits(m, false, false, &down_cnt, &up_cnt);
            llama_model_free(m);
        }
        llama_backend_free();
        const uint32_t hdr[3] = { down_cnt, up_cnt, (uint32_t) out.size() };
        const ssize_t w1 = write(out_fd, hdr, sizeof(hdr));
        if (w1 == (ssize_t) sizeof(hdr) && hdr[2] > 0) {
            const size_t bytes = (size_t) hdr[2] * sizeof(float);
            size_t off = 0;
            while (off < bytes) {
                const ssize_t w2 = write(out_fd, (const char *) out.data() + off, bytes - off);
                if (w2 <= 0) {
                    break;
                }
                off += (size_t) w2;
            }
        }
        close(out_fd);
        return hdr[2] > 0 ? 0 : 2;
    }
    if (argc == 5 && (std::strcmp(argv[1], "--qsa-direct-child") == 0 || std::strcmp(argv[1], "--qsa-rows-packed-child") == 0)) {
        const bool is_gpu = std::strcmp(argv[1], "--qsa-rows-packed-child") == 0;
        if (is_gpu) {
            setenv("LLAMA_QSA_ROWS_PACKED", argv[3], 1);
        } else {
            setenv("LLAMA_QSA_SEL_DIRECT", argv[3], 1);
        }
        const int out_fd = std::atoi(argv[4]);
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = is_gpu ? 999 : 0;
        llama_model * m = llama_model_load_from_file(argv[2], mp);
        uint32_t packed_ops = 0;
        std::vector<float> out;
        if (m) {
            out = decode_np4_unified_qsa_logits(m, is_gpu, &packed_ops);
            llama_model_free(m);
        }
        llama_backend_free();
        const uint32_t hdr[2] = { packed_ops, (uint32_t) out.size() };
        const ssize_t w1 = write(out_fd, hdr, sizeof(hdr));
        if (w1 == (ssize_t) sizeof(hdr) && hdr[1] > 0) {
            const size_t bytes = (size_t) hdr[1] * sizeof(float);
            size_t off = 0;
            while (off < bytes) {
                const ssize_t w2 = write(out_fd, (const char *) out.data() + off, bytes - off);
                if (w2 <= 0) {
                    break;
                }
                off += (size_t) w2;
            }
        }
        close(out_fd);
        return hdr[1] > 0 ? 0 : 2;
    }
#endif
    bool gpu_rows_packed = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu-rows-packed") == 0) {
            gpu_rows_packed = true;
        }
    }
#ifndef _WIN32
    const char * self_exe = (argc > 0 && argv[0]) ? argv[0] : "test-qwen4-day0";
#endif
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    // 1. TENSOR_SKIP sidecar coverage + B1: MTP-bearing GGUF loaded with load_mtp = false must initialize
    //    a DEFAULT trunk context cleanly, while an MTP context without ctx_other refuses safely.
    {
        q4_cfg c;
        c.n_embd         = 256;
        c.hc_lr          = 8;
        c.n_expert       = 4;
        c.n_expert_used  = 2;
        c.n_nextn        = 1;
        c.with_qsa       = true;
        c.nextn_sidecars = true;
        c.hc_weight_type = GGML_TYPE_F32;

        const std::string path = write_qwen4_gguf_file("skip-sidecars", c);
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mtp = false;
        llama_model * m = llama_model_load_from_file(path.c_str(), mp);
        std::remove(path.c_str());

        bool default_ctx_ok = false;
        bool mtp_refused_ok = false;
        if (m) {
            const std::vector<float> default_logits = decode_single_token_logits(m, false);
            default_ctx_ok = !default_logits.empty() && std::all_of(default_logits.begin(), default_logits.end(),
                    [](float v) { return std::isfinite(v); });

            llama_context_params mtp_cp = llama_context_default_params();
            mtp_cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            mtp_cp.ctx_other = nullptr;
            mtp_cp.n_threads = mtp_cp.n_threads_batch = 2;
            llama_context * mtp_ctx = llama_init_from_model(m, mtp_cp);
            mtp_refused_ok = (mtp_ctx == nullptr);
            if (mtp_ctx) {
                llama_free(mtp_ctx);
            }
        }

        CHECK(m != nullptr && llama_model_n_layer(m) == 2 && llama_model_n_embd_nextn(m) == 4 * (int32_t) c.n_embd &&
              default_ctx_ok && mtp_refused_ok,
              "TENSOR_SKIP sidecars load cleanly with load_mtp=false, DEFAULT context decodes, and unbacked MTP context is refused");
        if (m) {
            llama_model_free(m);
        }
    }

    // 2. Dense Qwen4 (n_expert == 0) + optional QSA absent + nextn.hc_head_* fallback + output_gate_type
    {
        q4_cfg c_sig;
        c_sig.n_expert      = 0;
        c_sig.n_nextn       = 1;
        c_sig.with_qsa      = false;
        c_sig.nextn_hc_head = false;
        c_sig.output_gate   = "sigmoid";
        llama_model * m_sig = make_qwen4_user_model(c_sig);

        q4_cfg c_silu = c_sig;
        c_silu.output_gate = "silu";
        llama_model * m_silu = make_qwen4_user_model(c_silu);

        q4_cfg c_def = c_sig;
        c_def.set_output_gate = false;
        llama_model * m_def = make_qwen4_user_model(c_def);

        q4_cfg c_bad = c_sig;
        c_bad.output_gate = "bogus_gate";
        llama_model * m_bad = make_qwen4_user_model(c_bad);

        CHECK(m_sig != nullptr && m_silu != nullptr && m_def != nullptr && m_bad == nullptr,
              "dense Qwen4 load succeeds for sigmoid/silu/default and rejects invalid output_gate_type");
        if (m_sig && m_silu && m_def) {
            CHECK(!m_sig->hparams.ssm_output_gate_silu && m_silu->hparams.ssm_output_gate_silu && !m_def->hparams.ssm_output_gate_silu,
                  "output_gate_type branches ssm_output_gate_silu accurately");
            CHECK(llama_model_n_embd_nextn(m_sig) == 4 * (int32_t) c_sig.n_embd && m_sig->hparams.n_embd_out_impl == 0,
                  "n_embd_nextn == 4 * n_embd and n_embd_out_impl == 0 on Qwen4");

            const std::vector<float> logits_sig  = decode_single_token_logits(m_sig,  true);
            const std::vector<float> logits_silu = decode_single_token_logits(m_silu, true);
            CHECK(!logits_sig.empty() && !logits_silu.empty() && logits_sig.size() == logits_silu.size(),
                  "dense Qwen4 (n_expert=0) trunk + MTP decode cleanly with borrowed hc_head");

            double max_diff = 0.0;
            for (size_t i = 0; i < logits_sig.size(); ++i) {
                max_diff = std::max(max_diff, (double) std::fabs(logits_sig[i] - logits_silu[i]));
            }
            CHECK(max_diff > 1e-6, "output_gate_type silu vs sigmoid produces distinct logits (max_diff=%.6g)", max_diff);
        }
        if (m_sig)  { llama_model_free(m_sig); }
        if (m_silu) { llama_model_free(m_silu); }
        if (m_def)  { llama_model_free(m_def); }
        if (m_bad)  { llama_model_free(m_bad); }

        const std::string disk_path = write_qwen4_gguf_file("dense-borrow-hc", c_sig);
        llama_model_params dmp = llama_model_default_params();
        dmp.n_gpu_layers = 0;
        dmp.load_mtp = true;
        llama_model * m_disk = llama_model_load_from_file(disk_path.c_str(), dmp);
        std::remove(disk_path.c_str());
        const bool borrowed_ok = m_disk != nullptr &&
                m_disk->layers.size() == 3 &&
                m_disk->hc_head_norm != nullptr &&
                m_disk->layers[2].nextn.hc_head_norm == m_disk->hc_head_norm &&
                m_disk->layers[2].nextn.hc_head_down == m_disk->hc_head_down &&
                m_disk->layers[2].nextn.hc_head_up   == m_disk->hc_head_up &&
                !decode_single_token_logits(m_disk, true).empty();
        CHECK(borrowed_ok, "file-backed dense Qwen4 without nextn.hc_head_* borrows trunk hc_head and decodes");
        if (m_disk) { llama_model_free(m_disk); }
    }

    // 3. Baseline n_embd_nextn == n_embd elsewhere (minimal llama model)
    {
        gguf_context * g = gguf_init_empty();
        test_kv_writer ms(LLM_ARCH_LLAMA, g);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "llama");
        ms.add_kv(LLM_KV_VOCAB_SIZE, uint32_t(32));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(128));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(64));
        ms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(1));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
        std::vector<std::string> toks(32);
        for (int i = 0; i < 32; ++i) {
            toks[i] = "t_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST, toks);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(32, 0.0f));
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.no_alloc = true;
        llama_model * lm = llama_model_init_from_user(g, nullptr, nullptr, mp);
        gguf_free(g);
        CHECK(lm != nullptr && llama_model_n_embd_nextn(lm) == 64 && llama_model_n_embd_nextn(lm) == llama_model_n_embd_out(lm),
              "llama_model_n_embd_nextn equals n_embd on non-Qwen4 architectures");
        if (lm) { llama_model_free(lm); }
    }

    // 4. ple_n_heads overflow guard & dflash target_layer_ids guards (clean refusal, no UB/abort)
    {
        q4_cfg c_ov1;
        c_ov1.ple_ngram = 65;
        c_ov1.ple_hpn   = 16;
        llama_model * m1 = make_qwen4_user_model(c_ov1);

        q4_cfg c_ov2;
        c_ov2.ple_ngram = 3;
        c_ov2.ple_hpn   = UINT32_MAX / 2 + 7; // overflows 32-bit multiply unless widened to uint64
        llama_model * m2 = make_qwen4_user_model(c_ov2);

        CHECK(m1 == nullptr && m2 == nullptr, "ple_n_heads overflow guards reject malformed PLE metadata cleanly");
        if (m1) { llama_model_free(m1); }
        if (m2) { llama_model_free(m2); }

        gguf_context * dg = gguf_init_empty();
        test_kv_writer dms(LLM_ARCH_DFLASH, dg);
        dms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "dflash");
        dms.add_kv(LLM_KV_VOCAB_SIZE, uint32_t(32));
        dms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(128));
        dms.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(64));
        dms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(1));
        dms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(128));
        dms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(2));
        dms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(2));
        dms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        dms.add_kv(LLM_KV_TARGET_LAYERS, std::vector<int32_t>({ -1, 3 }));
        dms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
        std::vector<std::string> dtoks(32);
        for (int i = 0; i < 32; ++i) {
            dtoks[i] = "d_" + std::to_string(i);
        }
        dms.add_kv(LLM_KV_TOKENIZER_LIST, dtoks);
        dms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(32, 0.0f));
        llama_model_params dmp = llama_model_default_params();
        dmp.n_gpu_layers = 0;
        dmp.no_alloc = true;
        llama_model * dm = llama_model_init_from_user(dg, nullptr, nullptr, dmp);
        gguf_free(dg);
        CHECK(dm == nullptr, "dflash target_layers negative layer id guard rejects malformed GGUF cleanly");
        if (dm) { llama_model_free(dm); }
    }

    // 5. Builtin shortlist preservation (Flash-Next 65,536 intact, Qwen35 rm24h intact) + AmpInt+ v1/v2 slab hooks
    {
        const uint64_t fp = 0x4f951848e41f4b37ULL;
        int32_t n_hot_q4 = -1, n_hot_q35 = -1;
        const auto * b_q4_auto  = llama_mtp_vocab_builtin_find(fp, 248320, "qwen4exp", 0);
        const auto * b_q4_rm24  = llama_mtp_vocab_builtin_find_rm24h(fp, 248320, "qwen4exp", n_hot_q4);
        const auto * b_q35_rm24 = llama_mtp_vocab_builtin_find_rm24h(fp, 248320, "qwen35", n_hot_q35);
        CHECK(b_q4_auto != nullptr && b_q4_auto->n_sel == 65536 &&
              b_q4_rm24 == b_q4_auto && n_hot_q4 == 0 &&
              b_q35_rm24 != nullptr && b_q35_rm24->n_sel == 24576 && n_hot_q35 == 2048,
              "qwen4exp preserves 65,536 Flash-Next shortlist while qwen35 resolves 24,576 rm24h shortlist");

        CHECK(llama_is_ai_v1_slab_type(GGML_TYPE_AIT4_U) &&
              llama_is_ai_v1_slab_type(GGML_TYPE_AI65NL) &&
              !llama_is_ai_v1_slab_type(GGML_TYPE_AIF25_V3) &&
              !llama_is_ai_v1_slab_type(GGML_TYPE_AI8H) &&
              llama_is_ai_slab_type(GGML_TYPE_AIT4_U) &&
              llama_is_ai_slab_type(GGML_TYPE_AIF25_V3) &&
              llama_is_ai_slab_type(GGML_TYPE_AI65NL) &&
              llama_is_ai_slab_type(GGML_TYPE_AI8H) &&
              !llama_is_ai_v1_slab_type(GGML_TYPE_S4G64) &&
              llama_is_ai_slab_type(GGML_TYPE_S4G64) &&
              llama_ai_slab_nbytes(GGML_TYPE_S4G64, 192) == 3 * 544 &&
              !llama_is_ai_slab_type(GGML_TYPE_Q8_0) &&
              llama_ai_slab_nbytes(GGML_TYPE_AI8H, 2560) > 0,
              "AmpInt+ v1 vs v2 slab type guards preserve Inkling 2 Mini and support Qwen4 AI8H/AIF25_V3");
    }

    // 6. HC w_down_inject fused (LLAMA_HC_FUSED=1) vs unfused (LLAMA_HC_FUSED=0) CPU decode parity + fused op execution proof
#ifndef _WIN32
    {
        q4_cfg c_hc;
        c_hc.n_embd         = 512;
        c_hc.hc_lr          = 64;
        c_hc.n_expert       = 0;
        c_hc.n_nextn        = 0;
        c_hc.merged_hc      = true;
        c_hc.hc_weight_type = GGML_TYPE_BF16;

        const std::string path = write_qwen4_gguf_file("hc-down-inject", c_hc);
        const hc_child_res res_off = run_hc_fused_child(self_exe, path, "0");
        const hc_child_res res_on  = run_hc_fused_child(self_exe, path, "1");
        std::remove(path.c_str());

        double max_diff = 0.0;
        double mse = 0.0, ref2 = 0.0;
        if (!res_off.logits.empty() && res_off.logits.size() == res_on.logits.size()) {
            for (size_t i = 0; i < res_off.logits.size(); ++i) {
                const double d = (double) res_off.logits[i] - (double) res_on.logits[i];
                max_diff = std::max(max_diff, std::fabs(d));
                mse  += d * d;
                ref2 += (double) res_off.logits[i] * (double) res_off.logits[i];
            }
        }
        const double rel = ref2 > 0.0 ? mse / ref2 : 1.0;
        CHECK(!res_off.logits.empty() && res_off.logits.size() == res_on.logits.size() &&
              res_off.down_cnt == 0 && res_off.up_cnt == 0 &&
              res_on.down_cnt > 0 && res_on.up_cnt > 0 && rel < 1e-6,
              "merged w_down_inject CPU decode parity & op check: LLAMA_HC_FUSED=1 (%u/%u ops) vs =0 (%u/%u ops) nmse=%.3g",
              res_on.down_cnt, res_on.up_cnt, res_off.down_cnt, res_off.up_cnt, rel);
    }

    // 7. Multi-sequence (-np 4, unified KV, QSA kpool=4) logits parity:
    //    CPU: LLAMA_QSA_SEL_DIRECT=1 vs =0; --gpu-rows-packed: LLAMA_QSA_ROWS_PACKED=1 vs =0
    {
        q4_cfg c_qsa;
        c_qsa.n_embd         = 512;
        c_qsa.hc_lr          = 64;
        c_qsa.n_head         = 8;
        c_qsa.n_head_kv      = 2;
        c_qsa.n_embd_head    = 256;
        c_qsa.n_rot          = 64;
        c_qsa.n_layer        = 2;
        c_qsa.attn_interval  = 2;
        c_qsa.n_expert       = 0;
        c_qsa.n_nextn        = 0;
        c_qsa.with_qsa       = true;
        c_qsa.indexer_n_head = 4;
        c_qsa.indexer_top_k  = 16;
        c_qsa.merged_hc      = true;
        c_qsa.hc_weight_type = GGML_TYPE_BF16;

        const std::string path = write_qwen4_gguf_file("qsa-np4", c_qsa);
        const hc_child_res dir_off = run_qsa_parity_child(self_exe, path, "--qsa-direct-child", "0");
        const hc_child_res dir_on  = run_qsa_parity_child(self_exe, path, "--qsa-direct-child", "1");

        auto calc_rel = [](const std::vector<float> & a, const std::vector<float> & b, double & max_diff) {
            max_diff = 0.0;
            if (a.empty() || a.size() != b.size()) {
                return 1.0;
            }
            double mse = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = (double) a[i] - (double) b[i];
                max_diff = std::max(max_diff, std::fabs(d));
                mse  += d * d;
                ref2 += (double) a[i] * (double) a[i];
            }
            return ref2 > 0.0 ? mse / ref2 : 1.0;
        };

        double dir_max_diff = 0.0;
        const double dir_rel = calc_rel(dir_off.logits, dir_on.logits, dir_max_diff);
        CHECK(!dir_off.logits.empty() && dir_off.logits.size() == dir_on.logits.size() && dir_rel < 1e-6,
              "-np 4 unified KV QSA CPU parity (LLAMA_QSA_SEL_DIRECT=1 vs =0): nmse=%.3g max_diff=%.3g",
              dir_rel, dir_max_diff);

        if (gpu_rows_packed) {
            const hc_child_res rp_off = run_qsa_parity_child(self_exe, path, "--qsa-rows-packed-child", "0");
            const hc_child_res rp_on  = run_qsa_parity_child(self_exe, path, "--qsa-rows-packed-child", "1");
            double rp_max_diff = 0.0;
            const double rp_rel = calc_rel(rp_off.logits, rp_on.logits, rp_max_diff);
            CHECK(!rp_off.logits.empty() && rp_off.logits.size() == rp_on.logits.size() &&
                  rp_off.down_cnt == 0 && rp_on.down_cnt > 0 && rp_rel < 1e-5,
                  "-np 4 unified KV QSA GPU parity (LLAMA_QSA_ROWS_PACKED=1 [%u ops] vs =0 [%u ops]): nmse=%.3g max_diff=%.3g",
                  rp_on.down_cnt, rp_off.down_cnt, rp_rel, rp_max_diff);
        } else {
            (void) gpu_rows_packed;
        }
        std::remove(path.c_str());
    }
#endif

    llama_backend_free();
    std::printf("test-qwen4-day0: %s (%d failure(s))\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
