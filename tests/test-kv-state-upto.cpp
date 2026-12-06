// [RADIX-PFX] llama_state_seq_set_data_upto: a sequence state restored only below pos_end.
//
// Generated 4-layer llama (no model file, CPU only, f32 weights, plain KV). Decodes a 300-token prompt, saves seq 0, then:
//   ref  : full restore into a fresh context + llama_memory_seq_rm(pos >= K), decode token K
//   upto : llama_state_seq_set_data_upto(K) into a fresh context; must report the whole size, leave pos_max = K - 1
//          and give bit-identical logits for token K (same cells, same bytes)
//   K >= n_prompt and pos_end = 0 must restore the whole state (pos_max = n_prompt - 1).

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "gguf.h"

#include "../src/llama-arch.h"
#include "test-kv-writer.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static const uint32_t n_vocab = 128, head_dim = 64, n_layer = 4;
static const llama_pos n_prompt = 300;

static void require(bool c, const std::string & m) { if (!c) { throw std::runtime_error(m); } }

static void tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen(std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.1f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & v : tmp) v = dis(gen);
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * make_model() {
    const llm_arch arch = LLM_ARCH_LLAMA;
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(arch, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(arch));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(1024));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             2*head_dim);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
        std::vector<std::string> tokens(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) tokens[i] = "tok_" + std::to_string(i);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_init_from_user(meta, tensor_data, nullptr, mp);
    gguf_free(meta);
    return model;
}

struct ctx_ptr {
    llama_context * ctx;
    explicit ctx_ptr(llama_model * model) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 1024; cp.n_batch = 128; cp.n_ubatch = 128; cp.n_seq_max = 1; cp.n_threads = 2; cp.n_threads_batch = 2;
        ctx = llama_init_from_model(model, cp);
        require(ctx != nullptr, "context");
    }
    ~ctx_ptr() { llama_free(ctx); }
};

static llama_token token_at(llama_pos p) { return (llama_token) ((p*37 + 5) % n_vocab); }

static std::vector<float> decode(llama_context * ctx, llama_pos from, llama_pos to) {
    std::vector<float> last;
    for (llama_pos p = from; p < to;) {
        const int n = std::min<int>(64, to - p);
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            b.token[j] = token_at(p + j); b.pos[j] = p + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = j + 1 == n;
        }
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        require(rc == 0, "llama_decode at " + std::to_string(p));
        p += n;
        const float * l = llama_get_logits_ith(ctx, -1);
        last.assign(l, l + n_vocab);
    }
    return last;
}

static llama_pos pos_max(llama_context * ctx) { return llama_memory_seq_pos_max(llama_get_memory(ctx), 0); }

int main() {
    llama_backend_init();
    llama_model * model = make_model();
    require(model != nullptr, "model");
    int fails = 0;
    try {
        std::vector<uint8_t> state;
        {
            ctx_ptr a(model);
            decode(a.ctx, 0, n_prompt);
            state.resize(llama_state_seq_get_size(a.ctx, 0));
            require(llama_state_seq_get_data(a.ctx, state.data(), state.size(), 0) == state.size(), "save");
        }
        for (llama_pos k : {1, 64, 200, 299}) {
            std::vector<float> ref, got;
            {
                ctx_ptr r(model);
                require(llama_state_seq_set_data_ext(r.ctx, state.data(), state.size(), 0, 0) == state.size(), "full restore");
                require(llama_memory_seq_rm(llama_get_memory(r.ctx), 0, k, -1), "seq_rm");
                ref = decode(r.ctx, k, k + 1);
            }
            {
                ctx_ptr u(model);
                const size_t n = llama_state_seq_set_data_upto(u.ctx, state.data(), state.size(), 0, 0, k);
                require(n == state.size(), "upto restore size at K=" + std::to_string(k));
                require(pos_max(u.ctx) == k - 1, "upto pos_max at K=" + std::to_string(k) + ": " + std::to_string(pos_max(u.ctx)));
                got = decode(u.ctx, k, k + 1);
            }
            const bool same = got.size() == ref.size() && memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
            printf("  K=%3d upto restore: %s\n", k, same ? "bit-exact" : "MISMATCH");
            fails += !same;
        }
        for (llama_pos k : {0, n_prompt, n_prompt + 50}) {
            ctx_ptr u(model);
            require(llama_state_seq_set_data_upto(u.ctx, state.data(), state.size(), 0, 0, k) == state.size(), "whole restore size");
            const bool whole = pos_max(u.ctx) == n_prompt - 1;
            printf("  pos_end=%d: %s\n", k, whole ? "whole state" : "NOT WHOLE");
            fails += !whole;
        }
    } catch (const std::exception & e) {
        printf("test-kv-state-upto: FAIL %s\n", e.what());
        fails += 1;
    }
    llama_model_free(model);
    llama_backend_free();
    printf("test-kv-state-upto: %s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
