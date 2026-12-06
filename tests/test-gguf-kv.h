#pragma once
// test helper: write model metadata into a gguf context by llm_kv key (the model saver takes a loaded model only)

#include "gguf.h"
#include "../src/llama-arch.h"

#include <string>
#include <vector>

struct test_gguf_kv {
    gguf_context * g;
    const LLM_KV   kv;

    test_gguf_kv(llm_arch arch, gguf_context * g) : g(g), kv(arch) {}

    void add_kv(llm_kv k, uint32_t v)     { gguf_set_val_u32(g, kv(k).c_str(), v); }
    void add_kv(llm_kv k, float v)        { gguf_set_val_f32(g, kv(k).c_str(), v); }
    void add_kv(llm_kv k, const char * v) { gguf_set_val_str(g, kv(k).c_str(), v); }
    void add_kv(llm_kv k, const std::vector<float> & v) {
        gguf_set_arr_data(g, kv(k).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void add_kv(llm_kv k, const std::vector<std::string> & v) {
        std::vector<const char *> p;
        for (const std::string & s : v) {
            p.push_back(s.c_str());
        }
        gguf_set_arr_str(g, kv(k).c_str(), p.data(), p.size());
    }
};
