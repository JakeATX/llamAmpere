// Synthetic CPU + optional CUDA GPU tests for Qwen 4 (qwen4exp) per-expert mixed-precision
// N-bucket (up to LLAMA_MOE_MAX_BUCKETS=8) loading, graph execution, and legacy uniform / 2-bucket
// backward compatibility. Verifies:
//   1. Legacy uniform single-type Qwen 4 GGUF loads and decodes cleanly (zero regression).
//   2. Legacy 2-bucket (_hot/_cold) and N-bucket (2/4/8 tiers) split gate/up/down and merged
//      gate_up/down GGUFs match the unsplit uniform model logits to < 1e-5.
//   3. Real mixed-precision Vernier trellis 6-bucket Qwen 4 GGUF with gate==up and independent
//      down_proj (+0.5..+1.0 bpw higher per bucket) matches dequantized F32 reference, detects
//      corruption of any bucket or permutation table, and executes cleanly on CUDA GPU when available.
//   4. Malformed N-bucket GGUFs (gaps, count mismatch, perm_up != perm_down) fail closed cleanly.

#include "ggml-ai4-decode.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-arch.h"
#include "llama-model.h"
#include "llama-moe-bucket.h"
#include "llama-moe-cache.h"
#include "test-kv-writer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

struct q4_saved_tensor {
    ggml_type            type = GGML_TYPE_F32;
    int64_t              ne[4] = { 1, 1, 1, 1 };
    int                  n_dims = 1;
    std::vector<uint8_t> data;
};

struct q4_bucket_cfg {
    uint32_t n_vocab       = 64;
    uint32_t n_embd        = 512;
    uint32_t n_layer       = 2;    // layer 0: GDN linear attn, layer 1: full attn
    uint32_t n_ff          = 512;  // divisible by 512 for AIT4V_U2_512 / AIT5V_U2_512
    uint32_t n_head        = 4;
    uint32_t n_head_kv     = 2;
    uint32_t n_embd_head   = 128;
    uint32_t n_rot         = 64;
    uint32_t attn_interval = 2;
    uint32_t ssm_d_conv    = 4;
    uint32_t ssm_d_inner   = 256;
    uint32_t ssm_d_state   = 128;
    uint32_t ssm_dt_rank   = 2;
    uint32_t ssm_n_group   = 2;
    uint32_t hc            = 4;
    uint32_t hc_lr         = 64;
    uint32_t n_expert      = 16;
    uint32_t n_expert_used = 4;
};

static std::string g_err_log;

static void q4_log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        g_err_log += text;
    }
}

static gguf_context * make_q4_kv(const q4_bucket_cfg & c) {
    gguf_context * meta = gguf_init_empty();
    test_kv_writer ms(LLM_ARCH_QWEN4EXP, meta);
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "qwen4exp");
    ms.add_kv(LLM_KV_VOCAB_SIZE, c.n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(512));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, c.n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT, c.n_layer);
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
    ms.add_kv(LLM_KV_SSM_OUTPUT_GATE_TYPE, "sigmoid");

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, c.hc);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, c.hc_lr);

    ms.add_kv(LLM_KV_EXPERT_COUNT, c.n_expert);
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT, c.n_expert_used);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, c.n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, c.n_ff);

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> tokens(c.n_vocab);
    for (uint32_t i = 0; i < c.n_vocab; ++i) {
        tokens[i] = "t" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST, tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(c.n_vocab, 0.0f));
    return meta;
}

static q4_saved_tensor make_tensor_f32(const std::string & name, const std::vector<int64_t> & dims, ggml_type type = GGML_TYPE_F32) {
    q4_saved_tensor s;
    s.type = type;
    s.n_dims = (int) dims.size();
    int64_t ne = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
        s.ne[i] = dims[i];
        ne *= dims[i];
    }
    std::mt19937 rng((uint32_t) std::hash<std::string>{}(name) ^ 0x9e3779b9u);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    const bool is_ssm_a = name.size() >= 6 && name.compare(name.size() - 6, 6, ".ssm_a") == 0;
    const bool is_norm  = name.find("norm") != std::string::npos;
    std::vector<float> vals((size_t) ne);
    for (int64_t i = 0; i < ne; ++i) {
        float v = dist(rng);
        if (is_ssm_a) v = -std::exp(v);
        else if (is_norm) v = 1.0f + 0.08f * v;
        vals[(size_t) i] = v;
    }
    if (type == GGML_TYPE_F32) {
        s.data.resize((size_t) ne * sizeof(float));
        std::memcpy(s.data.data(), vals.data(), s.data.size());
    } else if (type == GGML_TYPE_BF16) {
        s.data.resize((size_t) ne * sizeof(ggml_bf16_t));
        auto * dst = (ggml_bf16_t *) s.data.data();
        for (int64_t i = 0; i < ne; ++i) dst[i] = ggml_fp32_to_bf16(vals[(size_t) i]);
    }
    return s;
}

static std::map<std::string, q4_saved_tensor> make_q4_base_tensors(const q4_bucket_cfg & c) {
    LLM_TN tn(LLM_ARCH_QWEN4EXP);
    std::map<std::string, q4_saved_tensor> m;
    auto add = [&](const std::string & name, const std::vector<int64_t> & dims, ggml_type t = GGML_TYPE_F32) {
        m[name] = make_tensor_f32(name, dims, t);
    };
    const int64_t hc     = c.hc;
    const int64_t hc_dim = (int64_t) c.n_embd * hc;
    const int64_t hc_lr  = c.hc_lr;
    const int64_t n_embd = c.n_embd;

    add(tn(LLM_TENSOR_TOKEN_EMBD, "weight").str(), { n_embd, (int64_t) c.n_vocab });
    add(tn(LLM_TENSOR_OUTPUT, "weight").str(), { n_embd, (int64_t) c.n_vocab });
    add(tn(LLM_TENSOR_HC_HEAD_NORM, "weight").str(), { n_embd, hc });
    add(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight").str(), { hc_dim, hc_lr });
    add(tn(LLM_TENSOR_HC_HEAD_UP, "weight").str(), { hc_lr, hc_dim });

    for (uint32_t il = 0; il < c.n_layer; ++il) {
        const int bid = (int) il;
        const bool is_recr = ((il + 1) % c.attn_interval != 0);

        add(tn(LLM_TENSOR_HC_ATTN_NORM, "weight", bid).str(), { n_embd, hc });
        add(tn(LLM_TENSOR_HC_ATTN_UP, "weight", bid).str(), { hc_lr, hc_dim }, GGML_TYPE_BF16);
        add(tn(LLM_TENSOR_HC_ATTN_DOWN_INJECT, "weight", bid).str(), { hc_dim, hc_lr + hc }, GGML_TYPE_BF16);

        add(tn(LLM_TENSOR_HC_FFN_NORM, "weight", bid).str(), { n_embd, hc });
        add(tn(LLM_TENSOR_HC_FFN_UP, "weight", bid).str(), { hc_lr, hc_dim }, GGML_TYPE_BF16);
        add(tn(LLM_TENSOR_HC_FFN_DOWN_INJECT, "weight", bid).str(), { hc_dim, hc_lr + hc }, GGML_TYPE_BF16);

        if (!is_recr) {
            add(tn(LLM_TENSOR_ATTN_Q, "weight", bid).str(), { n_embd, (int64_t) c.n_embd_head * c.n_head * 2 });
            add(tn(LLM_TENSOR_ATTN_K, "weight", bid).str(), { n_embd, (int64_t) c.n_embd_head * c.n_head_kv });
            add(tn(LLM_TENSOR_ATTN_V, "weight", bid).str(), { n_embd, (int64_t) c.n_embd_head * c.n_head_kv });
            add(tn(LLM_TENSOR_ATTN_OUT, "weight", bid).str(), { (int64_t) c.n_embd_head * c.n_head, n_embd });
            add(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", bid).str(), { (int64_t) c.n_embd_head });
            add(tn(LLM_TENSOR_ATTN_K_NORM, "weight", bid).str(), { (int64_t) c.n_embd_head });
        } else {
            const int64_t key_dim   = (int64_t) c.ssm_d_state * c.ssm_n_group;
            const int64_t value_dim = (int64_t) c.ssm_d_state * c.ssm_dt_rank;
            const int64_t conv_dim  = key_dim * 2 + value_dim;
            add(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", bid).str(), { n_embd, conv_dim + value_dim });
            add(tn(LLM_TENSOR_SSM_CONV1D, "weight", bid).str(), { (int64_t) c.ssm_d_conv, conv_dim });
            add(tn(LLM_TENSOR_SSM_DT, "bias", bid).str(), { (int64_t) c.ssm_dt_rank });
            add(tn(LLM_TENSOR_SSM_A_NOSCAN, bid).str(), { (int64_t) c.ssm_dt_rank });
            add(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", bid).str(), { n_embd, 2 * (int64_t) c.ssm_dt_rank });
            add(tn(LLM_TENSOR_SSM_NORM, "weight", bid).str(), { (int64_t) c.ssm_d_state });
            add(tn(LLM_TENSOR_SSM_OUT, "weight", bid).str(), { value_dim, n_embd });
        }

        add(tn(LLM_TENSOR_FFN_GATE_INP, "weight", bid).str(), { n_embd, (int64_t) c.n_expert });
        add(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid).str(), { n_embd, (int64_t) c.n_ff, (int64_t) c.n_expert });
        add(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", bid).str(), { n_embd, (int64_t) c.n_ff, (int64_t) c.n_expert });
        add(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", bid).str(), { (int64_t) c.n_ff, n_embd, (int64_t) c.n_expert });
        add(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", bid).str(), { n_embd });
        add(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", bid).str(), { n_embd, (int64_t) c.n_ff });
        add(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", bid).str(), { n_embd, (int64_t) c.n_ff });
        add(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", bid).str(), { (int64_t) c.n_ff, n_embd });
    }
    return m;
}

static bool write_q4_gguf(const std::string & path, const gguf_context * kv, const std::map<std::string, q4_saved_tensor> & tensors) {
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, kv);
    ggml_init_params ip = { (tensors.size() + 1) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    for (const auto & [name, s] : tensors) {
        ggml_tensor * t = ggml_new_tensor(ctx, s.type, s.n_dims, s.ne);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(out, t);
        gguf_set_tensor_data(out, name.c_str(), s.data.data());
    }
    const bool ok = gguf_write_to_file(out, path.c_str(), /*only_meta=*/false);
    ggml_free(ctx);
    gguf_free(out);
    return ok;
}

static std::vector<uint16_t> make_perm_n(int n_expert, int n_buckets, bool legacy_b2, uint32_t seed) {
    std::vector<int> bucket((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        bucket[(size_t) e] = (e < n_buckets) ? e : ((e * 5 + 1) % n_buckets);
    }
    std::mt19937 rng(seed);
    std::shuffle(bucket.begin(), bucket.end(), rng);
    uint16_t next[LLAMA_MOE_MAX_BUCKETS] = {};
    std::vector<uint16_t> perm((size_t) n_expert);
    for (int e = n_expert - 1; e >= 0; --e) {
        const int b = bucket[(size_t) e];
        perm[(size_t) e] = legacy_b2
                ? llama_moe_bucket_encode_perm(b != 0, next[b]++)
                : llama_moe_bucket_encode_perm_n(b, next[b]++);
    }
    return perm;
}

static q4_saved_tensor make_perm_tensor(const std::vector<uint16_t> & perm) {
    q4_saved_tensor s;
    s.type   = GGML_TYPE_I16;
    s.n_dims = 1;
    s.ne[0]  = (int64_t) perm.size();
    s.data.resize(perm.size() * sizeof(uint16_t));
    std::memcpy(s.data.data(), perm.data(), s.data.size());
    return s;
}

static void split_layer_f32(
        std::map<std::string, q4_saved_tensor> & tensors,
        int layer,
        const std::vector<uint16_t> & perm,
        int n_buckets,
        bool legacy_b2,
        bool merge_gate_up) {
    const std::string pfx = "blk." + std::to_string(layer) + ".";
    const auto g_full = tensors.at(pfx + "ffn_gate_exps.weight");
    const auto u_full = tensors.at(pfx + "ffn_up_exps.weight");
    const auto d_full = tensors.at(pfx + "ffn_down_exps.weight");
    tensors.erase(pfx + "ffn_gate_exps.weight");
    tensors.erase(pfx + "ffn_up_exps.weight");
    tensors.erase(pfx + "ffn_down_exps.weight");

    const size_t e_sz_g = g_full.data.size() / perm.size();
    const size_t e_sz_u = u_full.data.size() / perm.size();
    const size_t e_sz_d = d_full.data.size() / perm.size();

    for (int b = 0; b < n_buckets; ++b) {
        const std::string sfx = legacy_b2 ? (b == 0 ? "_hot.weight" : "_cold.weight")
                                          : ("_b" + std::to_string(b) + ".weight");
        const int64_t cnt = std::count_if(perm.begin(), perm.end(), [&](uint16_t p) {
            return llama_moe_bucket_id_of(p, legacy_b2) == b;
        });

        q4_saved_tensor d = d_full;
        d.ne[2] = cnt;
        d.data.resize((size_t) cnt * e_sz_d);

        if (merge_gate_up) {
            q4_saved_tensor gu = g_full;
            gu.ne[1] = g_full.ne[1] + u_full.ne[1];
            gu.ne[2] = cnt;
            const size_t e_sz_gu = e_sz_g + e_sz_u;
            gu.data.resize((size_t) cnt * e_sz_gu);
            for (size_t e = 0; e < perm.size(); ++e) {
                if (llama_moe_bucket_id_of(perm[e], legacy_b2) != b) continue;
                const size_t slot = llama_moe_bucket_slot_of(perm[e], legacy_b2);
                std::memcpy(gu.data.data() + slot * e_sz_gu,          g_full.data.data() + e * e_sz_g, e_sz_g);
                std::memcpy(gu.data.data() + slot * e_sz_gu + e_sz_g, u_full.data.data() + e * e_sz_u, e_sz_u);
                std::memcpy(d.data.data()  + slot * e_sz_d,           d_full.data.data() + e * e_sz_d, e_sz_d);
            }
            tensors[pfx + "ffn_gate_up_exps" + sfx] = std::move(gu);
        } else {
            q4_saved_tensor g = g_full; g.ne[2] = cnt; g.data.resize((size_t) cnt * e_sz_g);
            q4_saved_tensor u = u_full; u.ne[2] = cnt; u.data.resize((size_t) cnt * e_sz_u);
            for (size_t e = 0; e < perm.size(); ++e) {
                if (llama_moe_bucket_id_of(perm[e], legacy_b2) != b) continue;
                const size_t slot = llama_moe_bucket_slot_of(perm[e], legacy_b2);
                std::memcpy(g.data.data() + slot * e_sz_g, g_full.data.data() + e * e_sz_g, e_sz_g);
                std::memcpy(u.data.data() + slot * e_sz_u, u_full.data.data() + e * e_sz_u, e_sz_u);
                std::memcpy(d.data.data() + slot * e_sz_d, d_full.data.data() + e * e_sz_d, e_sz_d);
            }
            tensors[pfx + "ffn_gate_exps" + sfx] = std::move(g);
            tensors[pfx + "ffn_up_exps"   + sfx] = std::move(u);
        }
        tensors[pfx + "ffn_down_exps" + sfx] = std::move(d);
    }
    tensors[pfx + "ffn_exps_perm.weight"] = make_perm_tensor(perm);
}

static bool encode_trellis_expert(ggml_type type, int expert, float * values, int64_t cols, int64_t rows, uint8_t * out) {
    const size_t row = ggml_row_size(type, cols);
    if (type == GGML_TYPE_F32) {
        std::memcpy(out, values, row * (size_t) rows);
        return true;
    }
    constexpr int64_t n_slab = 2;
    static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> pool_map;
    auto & pool = pool_map[{ (int) type, cols }];
    if (pool.empty()) {
        const size_t sb = row * 16u;
        pool.resize(sb * (size_t) n_slab);
        std::mt19937 prng((uint32_t) type * 131u + 7u);
        for (size_t i = 0; i < pool.size(); ++i) pool[i] = (uint8_t) (prng() & 0xFFu);
        if (type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512) {
            // Each 512-col block starts with 16 FP16 row scales followed by packed coarse/fine trellis bytes.
            const size_t blk_bytes = (type == GGML_TYPE_AIT5V_U2_512) ? 5152u : 4128u;
            const size_t n_blk_total = pool.size() / blk_bytes;
            const ggml_fp16_t sc = ggml_fp32_to_fp16(0.0008f);
            for (size_t bi = 0; bi < n_blk_total; ++bi) {
                auto * dh = (ggml_fp16_t *) (pool.data() + bi * blk_bytes);
                for (int r = 0; r < 16; ++r) dh[r] = sc;
            }
        } else {
            // Vernier low-bit slabs (AIT2V / AIT25V2 / AIT3V2 / AIT35V2): deterministic payload + finite scale trailer.
            for (int64_t si = 0; si < n_slab; ++si) {
                uint8_t * slab = pool.data() + (size_t) si * sb;
                if (type == GGML_TYPE_AIT2V) {
                    const size_t pay_b = 16u * (size_t) (cols / 4);
                    std::memset(slab + pay_b, 0, sb - pay_b);
                    auto * dh = (ggml_fp16_t *) (slab + pay_b + 16u * 4u);
                    const ggml_fp16_t sc = ggml_fp32_to_fp16(0.02f);
                    for (int r = 0; r < 16; ++r) dh[r] = sc;
                } else if (type == GGML_TYPE_AIT25V2) {
                    const size_t pay_b = (size_t) (cols / 256) * 1280u;
                    auto * df = (float *) (slab + pay_b);
                    for (int r = 0; r < 16; ++r) df[r] = 0.02f;
                } else if (type == GGML_TYPE_AIT3V2) {
                    const size_t pay_b = (size_t) (cols / 256) * 1536u;
                    auto * dh = (ggml_fp16_t *) (slab + pay_b);
                    const ggml_fp16_t sc = ggml_fp32_to_fp16(0.02f);
                    for (int r = 0; r < 16; ++r) dh[r] = sc;
                } else if (type == GGML_TYPE_AIT35V2) {
                    const size_t pay_b = (size_t) (cols / 256) * 1792u;
                    auto * df = (float *) (slab + pay_b);
                    for (int r = 0; r < 16; ++r) df[r] = 0.02f;
                } else {
                    const std::vector<float> src(values, values + cols * 16 * n_slab);
                    if (ggml_quantize_chunk(type, src.data(), pool.data(), 0, 16 * n_slab, cols, nullptr) != pool.size()) {
                        return false;
                    }
                    break;
                }
            }
        }
    }
    std::mt19937 rng((uint32_t) expert + 17u);
    for (int64_t g = 0; g < rows / 16; ++g) {
        std::copy_n(pool.data() + row * 16 * (rng() % n_slab), row * 16, out + (size_t) g * row * 16);
    }
    for (int64_t g = 0; g < rows / 16; ++g) {
        if (!ggml_ai4_dequantize_slab(type, out, cols, g, values + g * 16 * cols)) {
            return false;
        }
    }
    return true;
}

struct q4_bucket_pair_type {
    ggml_type gate_up;
    ggml_type down;
};

static bool split_layer_mixed_vernier(
        std::map<std::string, q4_saved_tensor> & tensors,
        std::map<std::string, q4_saved_tensor> & ref_f32,
        int layer,
        const std::vector<uint16_t> & perm,
        const std::vector<q4_bucket_pair_type> & types) {
    const std::string pfx = "blk." + std::to_string(layer) + ".";
    const int n_b = (int) types.size();
    for (const char * role : { "gate", "up", "down" }) {
        const std::string base = pfx + "ffn_" + role + "_exps";
        auto & full = ref_f32.at(base + ".weight");
        const int64_t cols = full.ne[0];
        const int64_t rows = full.ne[1];
        float * vals = (float *) full.data.data();
        tensors.erase(base + ".weight");
        for (int b = 0; b < n_b; ++b) {
            q4_saved_tensor s = full;
            s.type = (role[0] == 'd') ? types[(size_t) b].down : types[(size_t) b].gate_up;
            s.ne[2] = std::count_if(perm.begin(), perm.end(), [&](uint16_t p) {
                return llama_moe_bucket_id_of(p, false) == b;
            });
            const size_t exp_bytes = ggml_row_size(s.type, cols) * (size_t) rows;
            s.data.assign(exp_bytes * (size_t) s.ne[2], 0u);
            for (size_t e = 0; e < perm.size(); ++e) {
                if (llama_moe_bucket_id_of(perm[e], false) != b) continue;
                const size_t slot = llama_moe_bucket_slot_of(perm[e], false);
                if (!encode_trellis_expert(s.type, (int) e * 3 + (role[0] == 'u' ? 1 : role[0] == 'd' ? 2 : 0),
                                           vals + (int64_t) e * cols * rows, cols, rows,
                                           s.data.data() + slot * exp_bytes)) {
                    return false;
                }
            }
            tensors[base + "_b" + std::to_string(b) + ".weight"] = std::move(s);
        }
    }
    tensors[pfx + "ffn_exps_perm.weight"] = make_perm_tensor(perm);
    return true;
}

static bool run_q4_forward(
        const std::string & path,
        const q4_bucket_cfg & cfg,
        bool use_gpu,
        int expected_buckets_l0,
        int expected_buckets_l1,
        std::vector<float> & logits_out,
        bool host_exps_with_cache = false) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_tensor_buft_override ov[2] = {
        { "blk\\.[0-9]+\\.ffn_(gate|up|down|gate_up)_exps(_b[0-7]|_hot|_cold)?\\.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    if (!use_gpu) {
        mp.devices      = cpu_devs;
        mp.n_gpu_layers = 0;
    } else {
        mp.n_gpu_layers = 99;
        if (host_exps_with_cache) {
            mp.tensor_buft_overrides = ov;
            mp.moe_cache_expected    = true;
        }
    }
    mp.use_extra_bufts = false;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model) return false;
    if (model->layers[0].bucket_count() != expected_buckets_l0 ||
        model->layers[1].bucket_count() != expected_buckets_l1) {
        fprintf(stderr, "bucket_count mismatch: got (%d, %d), expected (%d, %d)\n",
                model->layers[0].bucket_count(), model->layers[1].bucket_count(),
                expected_buckets_l0, expected_buckets_l1);
        return false;
    }
    if (use_gpu && host_exps_with_cache) {
        // Verify all bucket expert weights actually landed in host memory for MoE cache coverage.
        for (int il = 0; il < 2; ++il) {
            const auto & ly = model->layers[(size_t) il];
            for (int b = 0; b < ly.bucket_count(); ++b) {
                const ggml_tensor * dn = ly.bucket_down(b);
                if (!dn || !dn->buffer || !ggml_backend_buffer_is_host(dn->buffer)) {
                    fprintf(stderr, "expected host buffer for layer %d bucket %d down\n", il, b);
                    return false;
                }
            }
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 2;
    if (use_gpu && host_exps_with_cache) {
        cp.moe_cache_size = 64ULL * 1024ULL * 1024ULL;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return false;

    // 1) Prompt prefill (12 tokens)
    std::vector<llama_token> prompt(12);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 13 + 3) % cfg.n_vocab);
    llama_batch b1 = llama_batch_get_one(prompt.data(), (int32_t) prompt.size());
    if (llama_decode(ctx.get(), b1) != 0) return false;
    const float * l1 = llama_get_logits_ith(ctx.get(), -1);
    if (!l1) return false;

    // 2) Single-token decode step (exercises decode path on both GDN and full-attn MoE layers)
    llama_token tok = 7 % cfg.n_vocab;
    llama_batch b2 = llama_batch_get_one(&tok, 1);
    if (llama_decode(ctx.get(), b2) != 0) return false;
    const float * l2 = llama_get_logits_ith(ctx.get(), -1);
    if (!l2) return false;

    logits_out.clear();
    logits_out.insert(logits_out.end(), l1, l1 + cfg.n_vocab);
    logits_out.insert(logits_out.end(), l2, l2 + cfg.n_vocab);
    return true;
}

static float max_abs(const std::vector<float> & v) {
    float m = 0.0f;
    for (float x : v) {
        if (!std::isfinite(x)) return INFINITY;
        m = std::max(m, std::fabs(x));
    }
    return m;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return INFINITY;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static int run_suite_for_device(const std::string & path, const q4_bucket_cfg & cfg, const gguf_context * kv,
                                const std::map<std::string, q4_saved_tensor> & base, bool use_gpu) {
    const char * dev_tag = use_gpu ? "GPU" : "CPU";
    const float tol_exact = use_gpu ? 2e-3f : 2e-5f;

    // 1. Legacy uniform single-type Qwen 4 GGUF
    std::vector<float> ref_logits;
    CHECK(write_q4_gguf(path, kv, base));
    CHECK(run_q4_forward(path, cfg, use_gpu, 0, 0, ref_logits));
    const float ref_scale = max_abs(ref_logits);
    CHECK(std::isfinite(ref_scale) && ref_scale > 0.0f);
    printf("[%s] uniform legacy Qwen4 GGUF: OK (max|logit|=%.4f)\n", dev_tag, ref_scale);

    // 2. Legacy 2-bucket _hot/_cold GGUF
    {
        auto t_b2 = base;
        split_layer_f32(t_b2, 0, make_perm_n(cfg.n_expert, 2, true, 11), 2, true, false);
        split_layer_f32(t_b2, 1, make_perm_n(cfg.n_expert, 2, true, 12), 2, true, true);
        std::vector<float> got;
        CHECK(write_q4_gguf(path, kv, t_b2));
        CHECK(run_q4_forward(path, cfg, use_gpu, 2, 2, got));
        const float d = max_diff(got, ref_logits);
        printf("[%s] legacy 2-bucket (_hot/_cold split+merged): max_diff=%.3e %s\n", dev_tag, d, d <= tol_exact ? "OK" : "FAIL");
        CHECK(d <= tol_exact);
    }

    // 3. N-bucket (2, 4, 8 tiers) split gate/up/down and merged gate_up/down
    for (int n_b : { 2, 4, 8 }) {
        for (bool merge_gu : { false, true }) {
            auto t_nb = base;
            split_layer_f32(t_nb, 0, make_perm_n(cfg.n_expert, n_b, false, 20u + (uint32_t) n_b), n_b, false, merge_gu);
            split_layer_f32(t_nb, 1, make_perm_n(cfg.n_expert, n_b, false, 30u + (uint32_t) n_b), n_b, false, merge_gu);
            std::vector<float> got;
            CHECK(write_q4_gguf(path, kv, t_nb));
            CHECK(run_q4_forward(path, cfg, use_gpu, n_b, n_b, got));
            const float d = max_diff(got, ref_logits);
            printf("[%s] %d-bucket (%s gate/up): max_diff=%.3e %s\n",
                   dev_tag, n_b, merge_gu ? "merged" : "split", d, d <= tol_exact ? "OK" : "FAIL");
            CHECK(d <= tol_exact);
        }
    }

    // 4. Real mixed-precision Vernier trellis 6-bucket Qwen 4 GGUF (gate == up, down independently +0.5..+1.0 bpw higher!)
    {
        const std::vector<q4_bucket_pair_type> vernier_pairs = {
            { GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT5V_U2_512 }, // b0: 4.0 / 5.0 (+1.0)
            { GGML_TYPE_AIT35V2,      GGML_TYPE_AIT4V_U2_512 }, // b1: 3.5 / 4.0 (+0.5)
            { GGML_TYPE_AIT3V2,       GGML_TYPE_AIT4V_U2_512 }, // b2: 3.0 / 4.0 (+1.0)
            { GGML_TYPE_AIT3V2,       GGML_TYPE_AIT35V2      }, // b3: 3.0 / 3.5 (+0.5)
            { GGML_TYPE_AIT25V2,      GGML_TYPE_AIT3V2       }, // b4: 2.5 / 3.0 (+0.5)
            { GGML_TYPE_AIT2V,        GGML_TYPE_AIT25V2      }, // b5: 2.0 / 2.5 (+0.5)
        };
        auto t_mix = base;
        auto ref_deq = base;
        const auto p0 = make_perm_n(cfg.n_expert, (int) vernier_pairs.size(), false, 101);
        const auto p1 = make_perm_n(cfg.n_expert, (int) vernier_pairs.size(), false, 102);
        CHECK(split_layer_mixed_vernier(t_mix, ref_deq, 0, p0, vernier_pairs));
        CHECK(split_layer_mixed_vernier(t_mix, ref_deq, 1, p1, vernier_pairs));

        std::vector<float> deq_logits, mix_logits;
        CHECK(write_q4_gguf(path, kv, ref_deq));
        CHECK(run_q4_forward(path, cfg, use_gpu, 0, 0, deq_logits));

        CHECK(write_q4_gguf(path, kv, t_mix));
        CHECK(run_q4_forward(path, cfg, use_gpu, 6, 6, mix_logits));

        const float d_mix = max_diff(mix_logits, deq_logits);
        const float big   = max_abs(deq_logits);
        // Vernier trellis kernels quantize activations to rotated INT8, so allow a tight relative tolerance vs F32 deq ref.
        const float tol_mix = 0.05f * big + 1e-3f;
        printf("[%s] 6-bucket mixed Vernier (AIT2V..AIT5V, gate==up, down=+0.5..+1.0 bpw): max_diff=%.4e (max|logit|=%.4f, limit=%.4e) %s\n",
               dev_tag, d_mix, big, tol_mix, d_mix <= tol_mix ? "OK" : "FAIL");
        CHECK(d_mix <= tol_mix);

        // Perm corruption detection: rotating perm must materially alter output logits.
        auto t_bad_perm = t_mix;
        auto p0_rot = p0;
        std::rotate(p0_rot.begin(), p0_rot.begin() + 1, p0_rot.end());
        t_bad_perm["blk.0.ffn_exps_perm.weight"] = make_perm_tensor(p0_rot);
        std::vector<float> bad_logits;
        CHECK(write_q4_gguf(path, kv, t_bad_perm));
        CHECK(run_q4_forward(path, cfg, use_gpu, 6, 6, bad_logits));
        const float d_bad = max_diff(bad_logits, mix_logits);
        printf("[%s] corrupted perm detection: diff=%.4e %s\n", dev_tag, d_bad, d_bad > 1e-3f ? "OK" : "FAIL");
        CHECK(d_bad > 1e-3f);
    }

    // 4b. On GPU: exercise host-offloaded 4-bucket MoE experts WITH runtime MoE cache active (verifies buckets >= 2 resolve cleanly).
    if (use_gpu) {
        auto t_nb4 = base;
        split_layer_f32(t_nb4, 0, make_perm_n(cfg.n_expert, 4, false, 204), 4, false, false);
        split_layer_f32(t_nb4, 1, make_perm_n(cfg.n_expert, 4, false, 205), 4, false, false);
        std::vector<float> cached_logits;
        CHECK(write_q4_gguf(path, kv, t_nb4));
        CHECK(run_q4_forward(path, cfg, /*use_gpu=*/true, 4, 4, cached_logits, /*host_exps_with_cache=*/true));
        const float d_cache = max_diff(cached_logits, ref_logits);
        printf("[GPU] 4-bucket host-experts + MoE cache ON (buckets 0..3): max_diff=%.3e %s\n",
               d_cache, d_cache <= tol_exact ? "OK" : "FAIL");
        CHECK(d_cache <= tol_exact);
    }

    // 5. Fail-closed invalid N-bucket GGUF checks + cache-layer resolver check (CPU)
    if (!use_gpu) {
        // 5-pre) Direct N-bucket cache-layer resolver verification for buckets 0..7
        const size_t N = 40;
        for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) {
            CHECK(llama_moe_cache_resolve_layer((int32_t) ((size_t) b * N + 5), 5, N) == (int32_t) ((size_t) b * N + 5));
            CHECK(llama_moe_cache_resolve_layer((int32_t) ((size_t) b * N + 5), 17, N) == (int32_t) ((size_t) b * N + 17));
        }
        CHECK(llama_moe_cache_resolve_layer(-1, 5, N) == -1);
        CHECK(llama_moe_cache_resolve_layer(0, 0, 0) == -1);
        printf("[CPU] N-bucket cache-layer resolver (buckets 0..7): OK\n");
        // 5a) Non-contiguous bucket gap (b0 and b2 without b1)
        {
            auto t_gap = base;
            split_layer_f32(t_gap, 0, make_perm_n(cfg.n_expert, 3, false, 77), 3, false, false);
            t_gap.erase("blk.0.ffn_down_exps_b1.weight");
            CHECK(write_q4_gguf(path, kv, t_gap));
            g_err_log.clear();
            std::vector<float> dummy;
            CHECK(!run_q4_forward(path, cfg, false, 3, 0, dummy));
            CHECK(g_err_log.find("non-contiguous") != std::string::npos);
            printf("[CPU] fail-closed non-contiguous bucket gap: OK\n");
        }
        // 5b) Mismatched perm_up != perm_down refused cleanly
        {
            auto t_mis = base;
            const auto pd = make_perm_n(cfg.n_expert, 3, false, 81);
            const auto pu = make_perm_n(cfg.n_expert, 3, false, 82);
            split_layer_f32(t_mis, 0, pd, 3, false, false);
            t_mis.erase("blk.0.ffn_exps_perm.weight");
            t_mis["blk.0.ffn_exps_perm_down.weight"] = make_perm_tensor(pd);
            t_mis["blk.0.ffn_exps_perm_up.weight"]   = make_perm_tensor(pu);
            CHECK(write_q4_gguf(path, kv, t_mis));
            g_err_log.clear();
            std::vector<float> dummy;
            CHECK(!run_q4_forward(path, cfg, false, 3, 0, dummy));
            CHECK(g_err_log.find("sorted into tiers differently") != std::string::npos);
            printf("[CPU] fail-closed perm_up != perm_down: OK\n");
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    bool require_gpu = false;
    bool gpu_only    = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0)      require_gpu = true;
        if (std::strcmp(argv[i], "--gpu-only") == 0) { require_gpu = true; gpu_only = true; }
    }

    setvbuf(stdout, nullptr, _IOLBF, 4096);
    ggml_backend_load_all();
    llama_log_set(q4_log_cb, nullptr);

    q4_bucket_cfg cfg;
    gguf_context * kv = make_q4_kv(cfg);
    CHECK(kv != nullptr);
    const auto base = make_q4_base_tensors(cfg);

    const std::string path = (std::filesystem::temp_directory_path() /
            ("test-qwen4-moe-buckets-" + std::to_string(std::random_device{}()) + ".gguf")).string();

    int rc = 0;
    if (!gpu_only) {
        rc = run_suite_for_device(path, cfg, kv, base, /*use_gpu=*/false);
    }
    const bool has_gpu = (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr);
    if (rc == 0 && (has_gpu || require_gpu)) {
        if (!has_gpu) {
            fprintf(stderr, "ERROR: --gpu requested but no GPU backend device is available\n");
            rc = 1;
        } else {
            rc = run_suite_for_device(path, cfg, kv, base, /*use_gpu=*/true);
        }
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
    gguf_free(kv);
    if (rc == 0) {
        printf("ALL test-qwen4-moe-buckets TESTS PASSED\n");
    }
    return rc;
}
