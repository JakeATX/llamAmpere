// Minimal in-memory LLM_ARCH_NEMOCHONK fixture with native GGML_TYPE_MXFP4 MoE expert weights.
// Used by both CPU (test-moe-og-exact-policy) and CUDA (test-moe-og-exact) production integration tests.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct nemochonk_fixture_cfg {
    uint32_t n_vocab        = 128;
    uint32_t n_ctx          = 128;
    uint32_t n_embd         = 256;
    uint32_t n_head         = 2;
    uint32_t n_ff           = 384;
    uint32_t n_expert       = 64;
    uint32_t n_expert_used  = 4;
    uint32_t moe_latent     = 128; // multiple of 32 (QK_MXFP4)
    uint32_t indexer_n_head = 4;
    uint32_t indexer_d_head = 64;
    uint64_t seed           = 0x20261219ULL;
    float    stdev          = 0.08f;
    float    bias_step      = 0.005f; // the bias of expert i is i * bias_step; 0: the tokens alone pick the experts
    bool     mxfp4_experts  = true;
};

static inline struct gguf_context * nemochonk_fixture_make_gguf(const nemochonk_fixture_cfg & cfg) {
    const llm_arch arch = LLM_ARCH_NEMOCHONK;
    struct gguf_context * ctx = gguf_init_empty();
    if (!ctx) {
        return nullptr;
    }

    auto kv_u32 = [&](llm_kv k, uint32_t v) {
        gguf_set_val_u32(ctx, llama_arch_kv_name(arch, k).c_str(), v);
    };
    auto kv_f32 = [&](llm_kv k, float v) {
        gguf_set_val_f32(ctx, llama_arch_kv_name(arch, k).c_str(), v);
    };
    auto kv_bool = [&](llm_kv k, bool v) {
        gguf_set_val_bool(ctx, llama_arch_kv_name(arch, k).c_str(), v);
    };
    auto kv_str = [&](llm_kv k, const char * v) {
        gguf_set_val_str(ctx, llama_arch_kv_name(arch, k).c_str(), v);
    };
    auto kv_u32_arr = [&](llm_kv k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    };

    const uint32_t n_layer = 2; // layer 0: linear GDN + dense FFN; layer 1: sparse DSA + shortcut MoE
    kv_str (LLM_KV_GENERAL_ARCHITECTURE,         llama_arch_name(arch));
    kv_u32 (LLM_KV_VOCAB_SIZE,                   cfg.n_vocab);
    kv_u32 (LLM_KV_CONTEXT_LENGTH,               cfg.n_ctx);
    kv_u32 (LLM_KV_EMBEDDING_LENGTH,             cfg.n_embd);
    kv_u32 (LLM_KV_BLOCK_COUNT,                  n_layer);
    kv_u32 (LLM_KV_ATTENTION_HEAD_COUNT,         cfg.n_head);
    kv_u32_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV,   { 0u, 1u });
    kv_u32_arr(LLM_KV_FEED_FORWARD_LENGTH,       { cfg.n_ff, 0u });
    kv_u32_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,{ 0u, cfg.n_ff });
    kv_u32 (LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, cfg.n_ff / 2);
    kv_u32 (LLM_KV_EXPERT_COUNT,                 cfg.n_expert);
    kv_u32 (LLM_KV_EXPERT_USED_COUNT,            cfg.n_expert_used);
    kv_u32 (LLM_KV_EXPERT_SHARED_COUNT,          1u);
    kv_u32 (LLM_KV_EXPERT_GATING_FUNC,           2u); // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    kv_f32 (LLM_KV_EXPERT_WEIGHTS_SCALE,         3.16f);
    kv_bool(LLM_KV_EXPERT_WEIGHTS_NORM,          true);
    kv_u32 (LLM_KV_MOE_LATENT_SIZE,              cfg.moe_latent);
    kv_u32 (LLM_KV_HYPER_CONNECTION_COUNT,       3u);
    kv_str (LLM_KV_ROUTER_BIAS_SPACE,            "score");

    kv_f32 (LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    kv_f32 (LLM_KV_ATTENTION_LAYERNORM_EPS,      1e-5f);
    kv_u32 (LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, cfg.indexer_n_head);
    kv_u32 (LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, cfg.indexer_d_head);
    kv_u32 (LLM_KV_ATTENTION_INDEXER_TOP_K,      cfg.n_ctx);

    kv_u32 (LLM_KV_SSM_CONV_KERNEL,              4u);
    kv_u32 (LLM_KV_SSM_INNER_SIZE,               cfg.n_head * 64u);
    kv_u32 (LLM_KV_SSM_STATE_SIZE,               128u);
    kv_u32 (LLM_KV_SSM_TIME_STEP_RANK,           cfg.n_head);
    kv_u32 (LLM_KV_SSM_GROUP_COUNT,              cfg.n_head);

    // Minimal deterministic test tokenizer
    kv_str(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> tok_names(cfg.n_vocab);
    std::vector<const char *> tok_ptrs(cfg.n_vocab);
    std::vector<float> tok_scores(cfg.n_vocab, 0.0f);
    for (uint32_t i = 0; i < cfg.n_vocab; ++i) {
        tok_names[i] = "t" + std::to_string(i);
        tok_ptrs[i]  = tok_names[i].c_str();
    }
    gguf_set_arr_str (ctx, llama_arch_kv_name(arch, LLM_KV_TOKENIZER_LIST).c_str(),   tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(ctx, llama_arch_kv_name(arch, LLM_KV_TOKENIZER_SCORES).c_str(), GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());

    if (cfg.mxfp4_experts) {
        // Register native GGML_TYPE_MXFP4 headers so llama_model_loader adopts MXFP4 for blk.1 MoE experts.
        ggml_tensor t = {};
        t.type = GGML_TYPE_MXFP4;
        ggml_set_name(&t, "blk.1.ffn_up_exps.weight");
        gguf_add_tensor(ctx, &t);
        ggml_set_name(&t, "blk.1.ffn_down_exps.weight");
        gguf_add_tensor(ctx, &t);
    }

    return ctx;
}

static inline void nemochonk_fixture_set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const nemochonk_fixture_cfg & cfg = *(const nemochonk_fixture_cfg *) userdata;
    const size_t n = (size_t) ggml_nelements(tensor);
    std::vector<float> vals(n);

    // Deterministic per-tensor PRNG keyed on seed + tensor name
    uint64_t h = cfg.seed ^ 0x9e3779b97f4a7c15ULL;
    for (const char * p = tensor->name; *p; ++p) {
        h ^= (uint64_t) (uint8_t) *p;
        h *= 0x100000001b3ULL;
    }
    auto next_unit = [&]() -> float {
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        const float u = (float) ((h >> 40) & 0xFFFFFFu) / (float) 0x1000000u; // [0, 1)
        return (u * 2.0f - 1.0f) * cfg.stdev;
    };

    const bool is_ssm_a = std::strstr(tensor->name, "ssm_a") != nullptr;
    const bool is_bias  = std::strstr(tensor->name, "exp_probs_b") != nullptr;
    const bool is_norm  = std::strstr(tensor->name, "norm.weight") != nullptr;

    if (is_bias) {
        // the ramp favours the last experts: with the default step most tokens pick the same ones
        for (size_t i = 0; i < n; ++i) {
            vals[i] = cfg.bias_step * (float) i;
        }
    } else if (is_norm) {
        for (size_t i = 0; i < n; ++i) {
            vals[i] = 1.0f + 0.1f * next_unit();
        }
    } else if (is_ssm_a) {
        for (size_t i = 0; i < n; ++i) {
            vals[i] = -std::fabs(next_unit()) - 0.01f;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            vals[i] = next_unit();
        }
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, vals.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(n);
        for (size_t i = 0; i < n; ++i) {
            f16[i] = ggml_fp32_to_fp16(vals[i]);
        }
        ggml_backend_tensor_set(tensor, f16.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> bf16(n);
        for (size_t i = 0; i < n; ++i) {
            bf16[i] = ggml_fp32_to_bf16(vals[i]);
        }
        ggml_backend_tensor_set(tensor, bf16.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_MXFP4) {
        std::vector<uint8_t> qbuf(ggml_nbytes(tensor));
        const size_t qsz = ggml_quantize_chunk(GGML_TYPE_MXFP4, vals.data(), qbuf.data(),
                0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        GGML_ASSERT(qsz == qbuf.size());
        ggml_backend_tensor_set(tensor, qbuf.data(), 0, qbuf.size());
    } else {
        GGML_ABORT("nemochonk_fixture_set_tensor_data: unsupported tensor type %d for %s", (int) tensor->type, tensor->name);
    }
}

static inline bool nemochonk_fixture_decode_batch(
        llama_context                  * ctx,
        const std::vector<llama_token> & toks,
        llama_pos                        pos0,
        llama_seq_id                     seq_id,
        uint32_t                         n_vocab,
        std::vector<float>             & out_logits) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, toks[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        const llama_pos p = pos0 + (llama_pos) i;
        if (!llama_batch_ext_set_pos(batch, idx, &p) || !llama_batch_ext_set_output_logits(batch, idx, true)) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        return false;
    }
    out_logits.resize(toks.size() * n_vocab);
    for (size_t i = 0; i < toks.size(); ++i) {
        const float * row = llama_get_logits_ith(ctx, (int32_t) i);
        if (!row) {
            return false;
        }
        std::memcpy(out_logits.data() + i * n_vocab, row, (size_t) n_vocab * sizeof(float));
    }
    return true;
}
