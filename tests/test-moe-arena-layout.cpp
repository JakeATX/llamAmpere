// Which expert layouts the loader takes into the page-locked expert arena, and what it stores there.
// A tiny file per case: gate + up + down, gate_up (merged) + down, a file that mixes both, and the sets that stay out.
// Without a card nothing can be locked: the load must then report the experts as unlocked and leave them in file pages.
#include "../src/llama-model-loader.h"
#include "../src/llama-moe-arena.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int64_t N_EMBD = 64, N_FF = 32, N_EXPERT = 4;

struct layout_case {
    const char * name;
    const char * arch;
    std::vector<std::vector<const char *>> layers; // the expert projections of each layer
    bool accepted;
};

static void require(bool ok, const std::string & what) {
    if (!ok) { throw std::runtime_error(what); }
}

static ggml_tensor * new_expert(ggml_context * ctx, const char * proj, int layer) {
    const std::string p = proj;
    const int64_t n_in  = p == "down" ? N_FF : N_EMBD;
    const int64_t n_out = p == "down" ? N_EMBD : p == "gate_up" ? 2 * N_FF : N_FF;
    // the two types differ, so the projections of one expert have different sizes
    auto * t = ggml_new_tensor_3d(ctx, p == "down" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_1, n_in, n_out, N_EXPERT);
    ggml_set_name(t, ("blk." + std::to_string(layer) + ".ffn_" + p + "_exps.weight").c_str());
    return t;
}

static void run(const layout_case & c) {
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    struct closer { FILE * f; ~closer() { fclose(f); } } close_file{ file };

    ggml_context_ptr src(ggml_init({ 1u << 20, nullptr, false }));
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", c.arch);
    gguf_set_val_u32(meta.get(), (std::string(c.arch) + ".block_count").c_str(), (uint32_t) c.layers.size());
    size_t expert_bytes = 0;
    uint32_t state = 1;
    for (size_t il = 0; il < c.layers.size(); ++il) {
        for (const char * proj : c.layers[il]) {
            auto * t = new_expert(src.get(), proj, (int) il);
            for (size_t i = 0; i < ggml_nbytes(t); ++i) {
                state = state * 1664525u + 1013904223u;
                ((uint8_t *) t->data)[i] = (uint8_t) (state >> 24);
            }
            expert_bytes += ggml_nbytes(t);
            gguf_add_tensor(meta.get(), t);
        }
    }
    require(gguf_write_to_file_ptr(meta.get(), file, false), "cannot write the file");
    fflush(file);
    rewind(file);

    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_MMAP, false, false, false, nullptr, nullptr);
    require(loader.use_moe_arena == c.accepted, c.accepted ? "layout refused" : "layout accepted");
    if (!c.accepted) {
        require(loader.load_moe_arena(nullptr, nullptr) == nullptr && loader.moe_unpinned_bytes == 0, "a refused layout reached the arena");
        return;
    }

    // the model's tensors, in the order a model creates them (down first), without data
    ggml_context_ptr dst(ggml_init({ 1u << 20, nullptr, true }));
    std::vector<ggml_tensor *> tensors;
    for (size_t il = 0; il < c.layers.size(); ++il) {
        for (auto proj = c.layers[il].rbegin(); proj != c.layers[il].rend(); ++proj) {
            tensors.push_back(new_expert(dst.get(), *proj, (int) il));
        }
    }
    llama_model_loader::ctx_key key{};
    key.buft = ggml_backend_cpu_buffer_type();
    key.lazy = false;
    loader.ctx_map.emplace(key, std::move(dst));
    loader.init_mappings(false, nullptr, false);

    auto arena = loader.load_moe_arena(nullptr, nullptr);
    if (!arena) {
        require(loader.moe_unpinned_bytes == expert_bytes, "the fallback does not count all expert bytes");
        // 0 = no shortage of RAM: this system cannot lock memory
        require((loader.moe_unpinned_need == 0) == !llama_moe_arena::pin_supported(), "wrong reason for the fallback");
        for (const auto * t : tensors) {
            require(t->data == nullptr && ggml_is_contiguous(t), std::string(t->name) + " was changed by the fallback");
        }
        printf("  %-28s taken, not locked here (%zu bytes)\n", c.name, expert_bytes);
        return;
    }
    require(arena->size >= expert_bytes, "the arena is too small");
    for (const auto * t : tensors) {
        const auto * want  = ggml_get_tensor(src.get(), t->name);
        const size_t bytes = want->nb[2];
        require(t->data != nullptr && t->nb[2] > bytes, std::string(t->name) + " is not stored per expert");
        for (int64_t e = 0; e < N_EXPERT; ++e) {
            require(memcmp((const char *) t->data + e * t->nb[2], (const char *) want->data + e * bytes, bytes) == 0,
                    std::string(t->name) + ": wrong bytes");
        }
    }
    printf("  %-28s taken and locked (%zu bytes)\n", c.name, expert_bytes);
}

static void test_names_and_order() {
    typedef llama_moe_arena A;
    require(A::role("blk.0.ffn_gate_up_exps.weight") == A::ROLE_GATE_UP, "merged name");
    require(A::role("blk.0.ffn_gate_exps.weight") == A::ROLE_GATE && A::role("blk.0.ffn_up_exps.weight") == A::ROLE_UP &&
            A::role("blk.0.ffn_down_exps.weight") == A::ROLE_DOWN, "separate names");
    for (const char * other : { "blk.0.ffn_gate_up_exps_hot.weight", "blk.0.ffn_gate_up_exps_cold.weight", "blk.0.ffn_gate_up_exps.bias",
                                "blk.0.ffn_down_exps.scale", "blk.0.ffn_up_shexp.weight", "blk.0.ffn_gate.weight" }) {
        require(A::role(other) == A::ROLE_NONE && !A::is_expert(other), other);
    }
    require(A::is_trunk_expert("blk.3.ffn_gate_up_exps.weight", 4) && !A::is_trunk_expert("blk.4.ffn_gate_up_exps.weight", 4), "trunk layers");

    ggml_context_ptr ctx(ggml_init({ 1u << 20, nullptr, true }));
    std::vector<ggml_tensor *> three  = { new_expert(ctx.get(), "down", 0), new_expert(ctx.get(), "up", 0), new_expert(ctx.get(), "gate", 0) };
    std::vector<ggml_tensor *> merged = { new_expert(ctx.get(), "down", 1), new_expert(ctx.get(), "gate_up", 1) };
    require(A::order_layer(three) && A::role(three[0]->name) == A::ROLE_GATE && A::role(three[1]->name) == A::ROLE_UP &&
            A::role(three[2]->name) == A::ROLE_DOWN, "order of three");
    require(A::order_layer(merged) && A::role(merged[0]->name) == A::ROLE_GATE_UP && A::role(merged[1]->name) == A::ROLE_DOWN, "order of two");
    std::vector<ggml_tensor *> twice = { three[2], three[2] };
    require(!A::order_layer(twice), "one projection twice");
    std::vector<ggml_tensor *> uneven = { merged[0], ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, N_FF, N_EMBD, N_EXPERT + 1) };
    ggml_set_name(uneven[1], "blk.1.ffn_down_exps.weight");
    require(!A::order_layer(uneven), "different expert counts");
}

int main() {
    // the defaults decide: no switch from the caller's environment
#ifndef _WIN32
    for (const char * name : { "LLAMA_MOE_ARENA", "LLAMA_MOE_RAM_MIB", "GGML_MOE_CACHE_MTP_SHARED", "GGML_MOE_CACHE_DEVICE" }) { unsetenv(name); }
#endif
    ggml_backend_cpu_reg();
    const std::vector<const char *> three = { "gate", "up", "down" }, merged = { "gate_up", "down" };
    const std::vector<layout_case> cases = {
        { "three tensors",               "gemma4",     { three, three },                   true  },
        { "merged",                      "gemma4",     { merged, merged },                 true  },
        { "mixed file",                  "gemma4",     { three, merged, three },           true  },
        { "merged, metis",               "metis16",    { merged },                         true  },
        { "merged beside gate",          "gemma4",     { { "gate_up", "gate", "down" } },  false },
        { "merged beside all",           "gemma4",     { { "gate_up", "gate", "up", "down" } }, false },
        { "merged without down",         "gemma4",     { { "gate_up" } },                  false },
        { "one bad layer",               "gemma4",     { merged, { "up", "down" } },       false },
        { "no gate",                     "nemochonk",  { { "up", "down" } },               false },
        { "merged, inkling: own path",   "inkling2",   { merged },                         false },
        { "merged, qwen4exp: own path",  "qwen4exp",   { merged },                         false },
        { "three tensors, qwen4exp",     "qwen4exp",   { three },                          true  },
    };
    int failed = 0;
    try { test_names_and_order(); } catch (const std::exception & e) { printf("FAIL names and order: %s\n", e.what()); ++failed; }
    for (const auto & c : cases) {
        try { run(c); } catch (const std::exception & e) { printf("FAIL %s: %s\n", c.name, e.what()); ++failed; }
    }
    printf("expert arena layouts: %s\n", failed ? "FAIL" : "OK");
    return failed ? 1 : 0;
}
