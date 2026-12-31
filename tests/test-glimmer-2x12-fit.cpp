// Unit and mock-GPU integration tests for multi-GPU 2x12 GB dynamic ub ceiling
// and balanced dense -sm layer splitting (Muse Glimmer 1.5 500K/522K fit).
#ifdef _WIN32
int main() { return 0; } // calls internals that the DLLs do not export
#else
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "arg.h"
#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "log.h"
#include "spec-defaults.h"
#include "speculative.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

// ---- mock CUDA multi-GPU backend (no real GPU required) ----

struct mock_gpu {
    std::string              name;
    size_t                   total = 0;
    size_t                   free  = 0;
    ggml_backend_device      dev   = {};
    ggml_backend_buffer_type buft  = {};
};

static std::vector<mock_gpu> g_gpus;
static ggml_backend_reg      g_reg = {};

static ggml_backend_buffer_t mock_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = std::aligned_alloc(256, GGML_PAD(size + 256, 256));
    if (!data) {
        return nullptr;
    }
    ggml_backend_buffer_i i = {};
    i.free_buffer   = [](ggml_backend_buffer_t b) { std::free(b->context); };
    i.get_base      = [](ggml_backend_buffer_t b) { return b->context; };
    i.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t o, size_t s) { std::memset((char *) t->data + o, v, s); };
    i.set_tensor    = [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t o, size_t s) { std::memcpy((char *) t->data + o, d, s); };
    i.get_tensor    = [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t s) { std::memcpy(d, (const char *) t->data + o, s); };
    i.clear         = [](ggml_backend_buffer_t, uint8_t) {};
    return ggml_backend_buffer_init(buft, i, data, size);
}

static size_t mock_align(ggml_backend_buffer_type_t) { return 256; }
static bool   mock_is_host(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_t mock_init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x67, 0x6c, 0x69, 0x6d, 0x32, 0x78, 0x31, 0x32 };
    ggml_backend_i i = {};
    i.get_name      = [](ggml_backend_t b) { return ((mock_gpu *) b->device->context)->name.c_str(); };
    i.free          = [](ggml_backend_t b) { delete b; };
    i.graph_compute = [](ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_FAILED; };
    return new ggml_backend { &guid, i, dev, nullptr };
}

static bool mock_prompt_mask_bits(ggml_backend_dev_t) { return true; }

static void register_mock_gpus(int n, size_t total_mib, size_t free_mib) {
    g_gpus.clear();
    g_gpus.resize(n);
    auto & r = g_reg.iface;
    g_reg.api_version = GGML_BACKEND_API_VERSION;
    r.get_name         = [](ggml_backend_reg_t) { return "CUDA"; };
    r.get_device_count = [](ggml_backend_reg_t) -> size_t { return g_gpus.size(); };
    r.get_device       = [](ggml_backend_reg_t, size_t idx) -> ggml_backend_dev_t { return &g_gpus[idx].dev; };
    r.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
        if (std::strcmp(name, "ggml_backend_cuda_prompt_mask_bits") == 0) {
            return (void *) mock_prompt_mask_bits;
        }
        return nullptr;
    };
    for (int i = 0; i < n; ++i) {
        auto & g = g_gpus[i];
        g.name  = "CUDA" + std::to_string(i);
        g.total = total_mib << 20;
        g.free  = free_mib << 20;
        g.buft.iface = {
            [](ggml_backend_buffer_type_t b) { return ((mock_gpu *) b->device->context)->name.c_str(); },
            mock_alloc, nullptr, mock_align, nullptr, nullptr, nullptr, mock_is_host
        };
        g.buft.device = &g.dev;
        auto & d = g.dev.iface;
        d.get_name        = [](ggml_backend_dev_t dev) { return ((mock_gpu *) dev->context)->name.c_str(); };
        d.get_description = [](ggml_backend_dev_t) { return "Mock 12GB GPU"; };
        d.get_memory      = [](ggml_backend_dev_t dev, size_t * f, size_t * t) {
            auto * mg = (mock_gpu *) dev->context;
            *f = mg->free;
            *t = mg->total;
        };
        d.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        d.get_props       = [](ggml_backend_dev_t dev, ggml_backend_dev_props * p) {
            auto * mg = (mock_gpu *) dev->context;
            *p = {};
            p->name         = mg->name.c_str();
            p->description  = "Mock 12GB GPU";
            p->type         = GGML_BACKEND_DEVICE_TYPE_GPU;
            p->memory_free  = mg->free;
            p->memory_total = mg->total;
            p->caps.async   = true;
            p->caps.events  = true;
        };
        d.init_backend    = mock_init_backend;
        d.get_buffer_type = [](ggml_backend_dev_t dev) -> ggml_backend_buffer_type_t { return &((mock_gpu *) dev->context)->buft; };
        d.supports_op     = [](ggml_backend_dev_t, const ggml_tensor *) { return true; };
        d.supports_buft   = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) { return b->device == dev; };
        d.offload_op      = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
        g.dev.reg         = &g_reg;
        g.dev.context     = &g;
    }
    ggml_backend_register(&g_reg);
}

// ---- synthetic Muse Glimmer 1.5 + DFlash GGUF generators (no_alloc metadata-only sparse files) ----

static void write_glimmer_mock_gguf(const std::string & path) {
    gguf_context_ptr g(gguf_init_empty());
    const ggml_init_params ip = { ggml_tensor_overhead() * 4096, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    gguf_set_val_str(g.get(), "general.architecture", "muse-glimmer");
    gguf_set_val_u32(g.get(), "muse-glimmer.block_count", 52);
    gguf_set_val_u32(g.get(), "muse-glimmer.embedding_length", 6656);
    gguf_set_val_u32(g.get(), "muse-glimmer.feed_forward_length", 19968);
    gguf_set_val_u32(g.get(), "muse-glimmer.attention.head_count", 32);
    gguf_set_val_u32(g.get(), "muse-glimmer.attention.head_count_kv", 2);
    gguf_set_val_u32(g.get(), "muse-glimmer.attention.key_length", 128);
    gguf_set_val_u32(g.get(), "muse-glimmer.attention.value_length", 128);
    gguf_set_val_u32(g.get(), "muse-glimmer.rope.dimension_count", 128);
    gguf_set_val_f32(g.get(), "muse-glimmer.rope.freq_base", 500000.0f);
    gguf_set_val_f32(g.get(), "muse-glimmer.rope.freq_base_swa", 500000.0f);
    gguf_set_val_f32(g.get(), "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(g.get(), "muse-glimmer.final_logit_softcapping", 20.0f);
    gguf_set_val_f32(g.get(), "muse-glimmer.logit_scale", 0.19611613f);
    gguf_set_val_u32(g.get(), "muse-glimmer.attention.sliding_window", 2048);
    gguf_set_val_u32(g.get(), "muse-glimmer.context_length", 1048576);
    gguf_set_val_u32(g.get(), "muse-glimmer.vocab_size", 202048);
    std::vector<int8_t> swa_pat(52, 1);
    for (int i = 3; i < 52; i += 4) {
        swa_pat[i] = 0; // 13 global layers, 39 SWA layers
    }
    gguf_set_arr_data(g.get(), "muse-glimmer.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat.data(), 52);

    // Compact unique tokenizer table (202048 vocab matches real Muse Glimmer output.weight shape)
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
    std::vector<std::string> tok_strs(202048);
    std::vector<const char *> toks(202048);
    for (int i = 0; i < 202048; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        toks[i] = tok_strs[i].c_str();
    }
    std::vector<float> scores(202048, 0.0f);
    std::vector<int32_t> ttypes(202048, 1);
    gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks.data(), toks.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());

    auto add2 = [&](const std::string & name, ggml_type t, int64_t d0, int64_t d1) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), t, d0, d1);
        ggml_set_name(x, name.c_str());
        gguf_add_tensor(g.get(), x);
    };
    auto add1 = [&](const std::string & name, ggml_type t, int64_t d0) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), t, d0);
        ggml_set_name(x, name.c_str());
        gguf_add_tensor(g.get(), x);
    };
    // Q8_0 output.weight = 1,362.7 MiB (matches NVFP4 GGUF high-precision head); Q4_K blocks = 259.7 MiB/layer (~14.52 GiB total GPU weights)
    add2("token_embd.weight", GGML_TYPE_Q8_0, 6656, 202048);
    add1("output_norm.weight", GGML_TYPE_F32, 6656);
    add2("output.weight", GGML_TYPE_Q8_0, 6656, 202048);
    for (int i = 0; i < 52; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add1(p + "attn_norm.weight", GGML_TYPE_F32, 6656);
        add1(p + "post_attention_norm.weight", GGML_TYPE_F32, 6656);
        add1(p + "attn_q_norm.weight", GGML_TYPE_F32, 128);
        add1(p + "attn_k_norm.weight", GGML_TYPE_F32, 128);
        add1(p + "ffn_norm.weight", GGML_TYPE_F32, 6656);
        add1(p + "post_ffw_norm.weight", GGML_TYPE_F32, 6656);
        add2(p + "attn_q.weight", GGML_TYPE_Q4_K, 6656, 4096);
        add2(p + "attn_k.weight", GGML_TYPE_Q4_K, 6656, 256);
        add2(p + "attn_v.weight", GGML_TYPE_Q4_K, 6656, 256);
        add2(p + "attn_gate.weight", GGML_TYPE_Q4_K, 6656, 4096);
        add2(p + "attn_output.weight", GGML_TYPE_Q4_K, 4096, 6656);
        add2(p + "ffn_gate.weight", GGML_TYPE_Q4_K, 6656, 19968);
        add2(p + "ffn_up.weight", GGML_TYPE_Q4_K, 6656, 19968);
        add2(p + "ffn_down.weight", GGML_TYPE_Q4_K, 19968, 6656);
    }
    GGML_ASSERT(gguf_write_to_file(g.get(), path.c_str(), /*only_meta =*/ true));
    size_t end = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); i++) {
        end = std::max(end, gguf_get_tensor_offset(g.get(), i) + GGML_PAD(gguf_get_tensor_size(g.get(), i), gguf_get_alignment(g.get())));
    }
    std::filesystem::resize_file(path, std::filesystem::file_size(path) + end);
}

static void write_dflash_mock_gguf(const std::string & path) {
    gguf_context_ptr g(gguf_init_empty());
    const ggml_init_params ip = { ggml_tensor_overhead() * 1024, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    gguf_set_val_str(g.get(), "general.architecture", "dflash");
    gguf_set_val_u32(g.get(), "dflash.block_count", 5);
    gguf_set_val_u32(g.get(), "dflash.embedding_length", 6656);
    gguf_set_val_u32(g.get(), "dflash.feed_forward_length", 19968);
    gguf_set_val_u32(g.get(), "dflash.attention.head_count", 32);
    gguf_set_val_u32(g.get(), "dflash.attention.head_count_kv", 8);
    gguf_set_val_u32(g.get(), "dflash.attention.key_length", 128);
    gguf_set_val_u32(g.get(), "dflash.attention.value_length", 128);
    gguf_set_val_u32(g.get(), "dflash.rope.dimension_count", 128);
    gguf_set_val_f32(g.get(), "dflash.rope.freq_base", 500000.0f);
    gguf_set_val_f32(g.get(), "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g.get(), "dflash.attention.sliding_window", 2048);
    gguf_set_val_u32(g.get(), "dflash.context_length", 1048576);
    gguf_set_val_u32(g.get(), "dflash.block_size", 16);
    gguf_set_val_bool(g.get(), "dflash.attention.causal", false);
    const uint32_t target_layers[5] = { 2, 14, 26, 38, 50 };
    gguf_set_arr_data(g.get(), "dflash.target_layers", GGUF_TYPE_UINT32, target_layers, 5);
    const int8_t swa_pat[5] = { 1, 1, 1, 1, 1 };
    gguf_set_arr_data(g.get(), "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, 5);

    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
    std::vector<std::string> tok_strs(202048);
    std::vector<const char *> toks(202048);
    for (int i = 0; i < 202048; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        toks[i] = tok_strs[i].c_str();
    }
    std::vector<float> scores(202048, 0.0f);
    std::vector<int32_t> ttypes(202048, 1);
    gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks.data(), toks.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());

    auto add2 = [&](const std::string & name, ggml_type t, int64_t d0, int64_t d1) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), t, d0, d1);
        ggml_set_name(x, name.c_str());
        gguf_add_tensor(g.get(), x);
    };
    auto add1 = [&](const std::string & name, ggml_type t, int64_t d0) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), t, d0);
        ggml_set_name(x, name.c_str());
        gguf_add_tensor(g.get(), x);
    };
    add2("fc.weight", GGML_TYPE_Q4_K, 5 * 6656, 6656);
    add1("enc.output_norm.weight", GGML_TYPE_F32, 6656);
    add1("output_norm.weight", GGML_TYPE_F32, 6656);
    for (int i = 0; i < 5; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add1(p + "attn_norm.weight", GGML_TYPE_F32, 6656);
        add1(p + "ffn_norm.weight", GGML_TYPE_F32, 6656);
        add1(p + "attn_q_norm.weight", GGML_TYPE_F32, 128);
        add1(p + "attn_k_norm.weight", GGML_TYPE_F32, 128);
        add2(p + "attn_q.weight", GGML_TYPE_Q4_K, 6656, 4096);
        add2(p + "attn_k.weight", GGML_TYPE_Q4_K, 6656, 1024);
        add2(p + "attn_v.weight", GGML_TYPE_Q4_K, 6656, 1024);
        add2(p + "attn_output.weight", GGML_TYPE_Q4_K, 4096, 6656);
        add2(p + "ffn_gate.weight", GGML_TYPE_Q4_K, 6656, 19968);
        add2(p + "ffn_up.weight", GGML_TYPE_Q4_K, 6656, 19968);
        add2(p + "ffn_down.weight", GGML_TYPE_Q4_K, 19968, 6656);
    }
    GGML_ASSERT(gguf_write_to_file(g.get(), path.c_str(), /*only_meta =*/ true));
    size_t end = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); i++) {
        end = std::max(end, gguf_get_tensor_offset(g.get(), i) + GGML_PAD(gguf_get_tensor_size(g.get(), i), gguf_get_alignment(g.get())));
    }
    std::filesystem::resize_file(path, std::filesystem::file_size(path) + end);
}

// ---- pure unit tests ----

static int test_ub_vram_qualifies() {
    // Single GPU
    CHECK(!common_ub_auto_vram_qualifies(8192,  8192,  1, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK(!common_ub_auto_vram_qualifies(12288, 12288, 1, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK(!common_ub_auto_vram_qualifies(16384, 16384, 1, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK( common_ub_auto_vram_qualifies(23552, 23552, 1, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK( common_ub_auto_vram_qualifies(24576, 24576, 1, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK( common_ub_auto_vram_qualifies(24576, 24576, 1, LLAMA_SPLIT_MODE_NONE,  false));

    // Multi-GPU 2x12 GB dense layer-split
    CHECK( common_ub_auto_vram_qualifies(12288, 24576, 2, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK( common_ub_auto_vram_qualifies(11412, 22824, 2, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK( common_ub_auto_vram_qualifies(11264, 22528, 2, LLAMA_SPLIT_MODE_LAYER, true));

    // Multi-GPU negative guards: smaller cards, non-layer split, MoE
    CHECK(!common_ub_auto_vram_qualifies(8192,  16384, 2, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK(!common_ub_auto_vram_qualifies(10240, 20480, 2, LLAMA_SPLIT_MODE_LAYER, true));
    CHECK(!common_ub_auto_vram_qualifies(12288, 24576, 2, LLAMA_SPLIT_MODE_NONE,  true));
    CHECK(!common_ub_auto_vram_qualifies(12288, 24576, 2, LLAMA_SPLIT_MODE_ROW,   true));
    CHECK(!common_ub_auto_vram_qualifies(12288, 24576, 2, LLAMA_SPLIT_MODE_LAYER, false));

    // 3x8 GB dense layer-split sums to 24 GiB (>= 23552 MiB)
    CHECK( common_ub_auto_vram_qualifies(8192,  24576, 3, LLAMA_SPLIT_MODE_LAYER, true));
    printf("ok   test_ub_vram_qualifies\n");
    return 0;
}

static int test_balance_dense_layer_split_unit() {
    constexpr uint64_t MiB = 1ull << 20;
    // Muse Glimmer 1.5 NVFP4-sized: 52 layers (260 MiB weight each; every 4th is global +277 MiB Q8_0 KV at 522K),
    // 1,363 MiB Q8_0 output.weight on last GPU, 2x11,412 MiB free.
    {
        std::vector<uint64_t> lb(52, 260 * MiB + 2 * MiB);
        for (size_t i = 3; i < 52; i += 4) {
            lb[i] = 260 * MiB + 277 * MiB;
        }
        const uint64_t out_b = 1363 * MiB;
        const std::vector<uint64_t> gfree = { 11412 * MiB, 11412 * MiB };
        const auto plan = common_balance_dense_layer_split(lb, out_b, gfree);
        CHECK(plan.improved);
        CHECK(plan.slots_per_gpu.size() == 2);
        CHECK(plan.slots_per_gpu[0] == 28);
        CHECK(plan.slots_per_gpu[1] == 25); // 24 layers + 1 output head
        CHECK(plan.balanced_min_free > plan.default_min_free + (int64_t)(500 * MiB));
    }

    // Muse Glimmer 1.5 SJ-KVaRN 4/4 at 522K (+145 MiB/global layer), 2x11,412 MiB
    {
        std::vector<uint64_t> lb(52, 260 * MiB + 4 * MiB);
        for (size_t i = 3; i < 52; i += 4) {
            lb[i] = 260 * MiB + 145 * MiB;
        }
        const auto plan = common_balance_dense_layer_split(lb, 1363 * MiB, { 11412 * MiB, 11412 * MiB });
        CHECK(plan.improved);
        CHECK(plan.slots_per_gpu[0] == 28);
        CHECK(plan.slots_per_gpu[1] == 25);
        CHECK(plan.balanced_min_free > plan.default_min_free + (int64_t)(350 * MiB));
    }

    // Asymmetric GPUs (e.g. drafter pinned to CUDA1 reducing its free budget by 800 MiB)
    {
        std::vector<uint64_t> lb(52, 260 * MiB + 2 * MiB);
        for (size_t i = 3; i < 52; i += 4) {
            lb[i] = 260 * MiB + 277 * MiB;
        }
        const auto plan = common_balance_dense_layer_split(lb, 721 * MiB + 260 * MiB, { 11412 * MiB, (11412 - 800) * MiB });
        CHECK(plan.improved);
        CHECK(plan.slots_per_gpu[0] >= 29);
        CHECK(plan.balanced_min_free > plan.default_min_free + (int64_t)(150 * MiB));
    }

    // 3x8 GB with heavy output head
    {
        std::vector<uint64_t> lb(36, 300 * MiB);
        const auto plan = common_balance_dense_layer_split(lb, 1500 * MiB, { 8192 * MiB, 8192 * MiB, 8192 * MiB });
        CHECK(plan.improved);
        CHECK(plan.slots_per_gpu.size() == 3);
        CHECK(plan.slots_per_gpu[0] + plan.slots_per_gpu[1] + plan.slots_per_gpu[2] == 37);
        CHECK(plan.slots_per_gpu[2] < plan.slots_per_gpu[0]);
        CHECK(plan.balanced_min_free > plan.default_min_free + (int64_t)(500 * MiB));
    }

    // Already-balanced uniform small-head model: should NOT override default split
    {
        std::vector<uint64_t> lb(32, 200 * MiB);
        const auto plan = common_balance_dense_layer_split(lb, 150 * MiB, { 12288 * MiB, 12288 * MiB });
        CHECK(!plan.improved);
    }

    // Tied embeddings (Review B #3): 62 layers x 250 MiB, tied head 1,430 MiB on last GPU, 2x11,412 MiB
    // Default 32/30 leaves 2,482 MiB on GPU1; exact DP picks 34/28 (+430 MiB headroom).
    {
        std::vector<uint64_t> lb(62, 250 * MiB);
        const auto plan = common_balance_dense_layer_split(lb, 1430 * MiB, { 11412 * MiB, 11412 * MiB });
        CHECK(plan.improved);
        CHECK(plan.slots_per_gpu[0] == 34);
        CHECK(plan.slots_per_gpu[1] == 29); // 28 layers + tied output
        CHECK(plan.balanced_min_free > plan.default_min_free + (int64_t)(400 * MiB));
    }

    // Per-card fit targets / vision projector margin (Review B #2):
    // 2x11,412 MiB free, GPU0 reserves 2,500 MiB (500 margin + 2,000 vision projector), GPU1 reserves 500 MiB.
    // GPU0 effective budget (8,912) < GPU1 (9,549 after 1,363 MiB output head), so balancer shifts layers to GPU1.
    {
        std::vector<uint64_t> lb(52, 260 * MiB);
        const std::vector<uint64_t> gfree = { 11412 * MiB, 11412 * MiB };
        const std::vector<uint64_t> gtgt  = { 2500 * MiB, 500 * MiB };
        const auto plan = common_balance_dense_layer_split(lb, 1363 * MiB, gfree, &gtgt, nullptr);
        CHECK(plan.improved);
        const int64_t rem0 = (int64_t) gfree[0] - (int64_t) plan.est_bytes_per_gpu[0];
        const int64_t rem1 = (int64_t) gfree[1] - (int64_t) plan.est_bytes_per_gpu[1];
        CHECK(rem0 >= (int64_t) gtgt[0]);
        CHECK(rem1 >= (int64_t) gtgt[1]);
        CHECK(plan.slots_per_gpu[0] < 26); // fewer layers on projector card
    }

    // Baseline split comparison (Review B #2): when fit already passed [28/25], balancer must NOT claim improvement.
    {
        std::vector<uint64_t> lb(52, 260 * MiB + 2 * MiB);
        for (size_t i = 3; i < 52; i += 4) {
            lb[i] = 260 * MiB + 277 * MiB;
        }
        const std::vector<float> fit_base = { 28.0f, 25.0f };
        const auto plan = common_balance_dense_layer_split(lb, 1363 * MiB, { 11412 * MiB, 11412 * MiB }, nullptr, &fit_base);
        CHECK(!plan.improved);
    }

    // Unequal cards (12+24 GB, Review B #7): places substantially more layers on the 24 GB card.
    {
        std::vector<uint64_t> lb(52, 300 * MiB);
        const std::vector<uint64_t> gfree = { 11412 * MiB, 23552 * MiB };
        const std::vector<uint64_t> gtgt  = { 500 * MiB, 500 * MiB };
        const auto plan = common_balance_dense_layer_split(lb, 1400 * MiB, gfree, &gtgt, nullptr);
        CHECK(plan.slots_per_gpu[0] < plan.slots_per_gpu[1]);
        CHECK(plan.slots_per_gpu[0] + plan.slots_per_gpu[1] == 53);
    }

    printf("ok   test_balance_dense_layer_split_unit\n");
    return 0;
}

// ---- forked mock-GPU integration runner ----

struct fit_check_result {
    uint32_t n_ctx       = 0;
    uint32_t n_ubatch    = 0;
    int      cpu_layers  = -1;
    int      gpu_layers[4] = {};
    int      gpu_global[4] = {};
    double   gpu_total_mib[4] = {};
};

static int run_forked_case(
        const char * label,
        int n_gpus, size_t total_mib, size_t free_mib, int n_out_max,
        const std::vector<std::string> & extra_args,
        const std::vector<std::pair<std::string, std::string>> & envs,
        const std::function<bool(const fit_check_result &)> & verify) {
    int pfd[2];
    if (pipe(pfd) != 0) {
        return 1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        return 1;
    }
    if (pid == 0) {
        close(pfd[0]);
        setenv("LLAMA_MGPU_BALANCE_SPLIT", "1", 1); // off by default in 1.0
        setenv("LLAMA_MGPU_UB_AUTO",       "1", 1); // off by default in 1.0
        for (const auto & [k, v] : envs) {
            setenv(k.c_str(), v.c_str(), 1);
        }
        common_log_set_verbosity_thold(-1);
        register_mock_gpus(n_gpus, total_mib, free_mib);
        common_init();
        std::vector<std::string> argv_s = { "test-glimmer-2x12-fit" };
        argv_s.insert(argv_s.end(), extra_args.begin(), extra_args.end());
        std::vector<char *> argv;
        for (auto & s : argv_s) {
            argv.push_back(s.data());
        }
        common_params params;
        if (!common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
            _exit(2);
        }
        common_log_set_verbosity_thold(-1);
        setenv("LLAMA_ENGAGED_REPORT", "0", 1);
        setenv("LLAMA_LOG_FEATURES", "0", 1);
        if (!common_speculative_apply_model_default(params)) {
            _exit(3);
        }
        if (n_out_max > 0) {
            params.n_outputs_max         = n_out_max;
            params.n_outputs_max_per_seq = n_out_max;
        }
        llama_backend_init();
        params.no_alloc = true;
        params.warmup   = false;
        auto init = common_init_from_params(params, /*model_only =*/ false);
        const llama_model * model = init ? init->model() : nullptr;
        llama_context * ctx       = init ? init->context() : nullptr;
        if (!model || !ctx) {
            _exit(4);
        }
        fit_check_result r;
        r.n_ctx      = llama_n_ctx(ctx);
        r.n_ubatch   = llama_n_ubatch(ctx);
        r.cpu_layers = 0;
        for (int il = 0; il < (int) model->hparams.n_layer(); ++il) {
            ggml_backend_dev_t d = model->dev_layer(il);
            int idx = -1;
            for (int g = 0; g < n_gpus; ++g) {
                if (d == &g_gpus[g].dev) { idx = g; }
            }
            if (idx >= 0) {
                r.gpu_layers[idx]++;
                if (!model->hparams.is_swa(il)) { r.gpu_global[idx]++; }
            } else {
                r.cpu_layers++;
            }
        }
        auto mb = llama_get_memory_breakdown(ctx);
        for (const auto & [buft, data] : mb) {
            const char * bname = ggml_backend_buft_name(buft);
            for (int g = 0; g < n_gpus; ++g) {
                if (std::strcmp(bname, g_gpus[g].name.c_str()) == 0) {
                    r.gpu_total_mib[g] = data.total() / 1048576.0;
                }
            }
        }
        ssize_t wn = write(pfd[1], &r, sizeof(r));
        close(pfd[1]);
        _exit(wn == (ssize_t) sizeof(r) ? 0 : 5);
    }
    close(pfd[1]);
    fit_check_result res;
    ssize_t rn = read(pfd[0], &res, sizeof(res));
    close(pfd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || rn != (ssize_t) sizeof(res)) {
        fprintf(stderr, "FAIL %s: child exited status=%d rn=%zd\n", label, WEXITSTATUS(status), rn);
        return 1;
    }
    if (!verify(res)) {
        fprintf(stderr, "FAIL %s: ctx=%u ub=%u cpu=%d gpu=[%d(%dg)/%.1f MiB, %d(%dg)/%.1f MiB]\n",
                label, res.n_ctx, res.n_ubatch, res.cpu_layers,
                res.gpu_layers[0], res.gpu_global[0], res.gpu_total_mib[0],
                res.gpu_layers[1], res.gpu_global[1], res.gpu_total_mib[1]);
        return 1;
    }
    printf("ok   %-36s ctx=%u ub=%u cpu=%d CUDA0=%d(%dg)/%.1f MiB CUDA1=%d(%dg)/%.1f MiB\n",
            label, res.n_ctx, res.n_ubatch, res.cpu_layers,
            res.gpu_layers[0], res.gpu_global[0], res.gpu_total_mib[0],
            res.gpu_layers[1], res.gpu_global[1], res.gpu_total_mib[1]);
    return 0;
}

int main() {
    if (test_ub_vram_qualifies() != 0) {
        return 1;
    }
    if (test_balance_dense_layer_split_unit() != 0) {
        return 1;
    }

    const std::string dir = "/tmp/test-glimmer-2x12-" + std::to_string((long) getpid());
    std::filesystem::create_directories(dir);
    const std::string mpath = dir + "/glimmer_q8out.gguf";
    const std::string dpath = dir + "/dflash_mock.gguf";
    write_glimmer_mock_gguf(mpath);
    write_dflash_mock_gguf(dpath);

    int failed = 0;

    // 1. 2x12 GB (11,412 MiB free/card), 522K q8_0 server: ub=2048, 0 CPU layers, balanced [28/24+OUT], <10,000 MiB/card even at ub=2048 fit
    failed += run_forked_case("2x12 522K q8_0 srv ub2048", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        { { "LLAMA_UB_FIT_ROWS", "2048" } },
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] == 28 && r.gpu_layers[1] == 24 &&
                   r.gpu_global[0] == 7  && r.gpu_global[1] == 6 &&
                   r.gpu_total_mib[0] < 10000.0 && r.gpu_total_mib[1] < 10000.0 &&
                   std::fabs(r.gpu_total_mib[0] - r.gpu_total_mib[1]) < 200.0;
        });

    // 2. 2x12 GB, 500K q8_0 server: ub=2048, 0 CPU layers, balanced
    failed += run_forked_case("2x12 500K q8_0 srv", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "512000", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 512000 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] == 28 && r.gpu_layers[1] == 24 &&
                   r.gpu_total_mib[0] < 9600.0 && r.gpu_total_mib[1] < 9600.0;
        });

    // 3. 2x12 GB, 522K SJ-KVaRN 4/4 server: ub=2048, 0 CPU layers, balanced
    // (v0.9.6.5 baseline reports 9041/9208 MiB vs 1.0 line <8900 MiB; still >2.1 GiB below 11,412 MiB)
    failed += run_forked_case("2x12 522K sj44 srv", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "534528", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] == 28 && r.gpu_layers[1] == 24 &&
                   r.gpu_total_mib[0] < 9300.0 && r.gpu_total_mib[1] < 9300.0;
        });

    // 4. 2x12 GB, 522K q8_0 + DFlash 2 drafter: ub=2048, 0 CPU layers (no 1.58 GiB DFlash logit over-reservation)
    failed += run_forked_case("2x12 522K q8_0 srv+DF2", 2, 12288, 11412, 1,
        { "-m", mpath, "-md", dpath, "--spec-type", "draft-dflash", "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] >= 28 && r.gpu_total_mib[1] < 9800.0;
        });

    // 5. 2x12 GB, 522K SJ-KVaRN 4/4 + DFlash 2 drafter: ub=2048, 0 CPU layers (no F16 KV spill)
    failed += run_forked_case("2x12 522K sj44 srv+DF2", 2, 12288, 11412, 1,
        { "-m", mpath, "-md", dpath, "--spec-type", "draft-dflash", "-c", "534528", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] >= 28 && r.gpu_total_mib[1] < 9000.0;
        });

    // 6a. 2x12 GB, 522K q8_0 CLI (n_out=0): shifts extra layers to CUDA0 so both cards fit under 11,412 MiB
    failed += run_forked_case("2x12 522K q8_0 CLI(n_out=0)", 2, 12288, 11412, 0,
        { "-m", mpath, "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] >= 29 && r.gpu_total_mib[0] < 10100.0 && r.gpu_total_mib[1] < 10100.0;
        });

    // 6b. 2x12 GB, 522K q8_0 CLI (n_out=0) with forced 2048-row boot logits: [FIT-UB] safely steps ub down without spilling layers
    failed += run_forked_case("2x12 522K q8_0 CLI FIT-UB", 2, 12288, 11412, 0,
        { "-m", mpath, "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        { { "LLAMA_UB_FIT_ROWS", "2048" } },
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch < 2048 && r.cpu_layers == 0 &&
                   r.gpu_total_mib[0] < 10100.0 && r.gpu_total_mib[1] < 10100.0;
        });

    // 7. Single 1x12 GB (-sm none) must NOT raise ub ceiling to 2048
    failed += run_forked_case("1x12 -sm none keeps ub=512", 1, 12288, 11412, 1,
        { "-m", mpath, "-sm", "none", "-c", "16384", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ubatch == 512;
        });

    // 8. 1x24 GB (23,552 MiB free): 522K q8_0 + ub=2048 fits with 0 CPU layers
    failed += run_forked_case("1x24 522K q8_0 srv", 1, 24576, 23552, 1,
        { "-m", mpath, "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 534528 && r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] == 52 && r.gpu_total_mib[0] < 19500.0;
        });

    // 9. Kill switch LLAMA_MGPU_BALANCE_SPLIT=0 restores default 27 / 25+OUT split
    failed += run_forked_case("2x12 kill-switch OFF", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        { { "LLAMA_MGPU_BALANCE_SPLIT", "0" } },
        [](const fit_check_result & r) {
            return r.n_ubatch == 2048 && r.cpu_layers == 0 &&
                   r.gpu_layers[0] == 27 && r.gpu_layers[1] == 25;
        });

    // 10. Multi-GPU ub kill switch LLAMA_MGPU_UB_AUTO=0 keeps ub=512
    failed += run_forked_case("2x12 LLAMA_MGPU_UB_AUTO=0", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        { { "LLAMA_MGPU_UB_AUTO", "0" } },
        [](const fit_check_result & r) {
            return r.n_ubatch == 512;
        });

    // 10b. Unset LLAMA_MGPU_UB_AUTO (empty reads the same) keeps ub=512
    failed += run_forked_case("2x12 LLAMA_MGPU_UB_AUTO not set", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        { { "LLAMA_MGPU_UB_AUTO", "" } },
        [](const fit_check_result & r) {
            return r.n_ubatch == 512;
        });

    // 11. LLAMA_DEFAULTS=legacy disables multi-GPU ub bump AND balancer
    failed += run_forked_case("2x12 LLAMA_DEFAULTS=legacy", 2, 12288, 11412, 1,
        { "-m", mpath, "-c", "534528", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        { { "LLAMA_DEFAULTS", "legacy" } },
        [](const fit_check_result & r) {
            return r.n_ubatch == 512 && r.gpu_layers[0] == 27 && r.gpu_layers[1] == 25;
        });

    // 12. --fit off disables multi-GPU auto ub bump (keeps ub=512) and skips unchecked balancer (default 27/25 split)
    failed += run_forked_case("2x12 --fit off keeps ub=512", 2, 12288, 11412, 1,
        { "-m", mpath, "-fit", "off", "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1" },
        {},
        [](const fit_check_result & r) {
            return r.n_ubatch == 512 && r.gpu_layers[0] == 27 && r.gpu_layers[1] == 25;
        });

    // 13. Multi-user -np 2 on 2x12 GB fits cleanly with balanced split
    failed += run_forked_case("2x12 262K q8_0 -np 2", 2, 12288, 11412, 2,
        { "-m", mpath, "-c", "262144", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "2" },
        {},
        [](const fit_check_result & r) {
            return r.n_ctx >= 262144 && r.cpu_layers == 0 &&
                   r.gpu_total_mib[0] < 11412.0 && r.gpu_total_mib[1] < 11412.0;
        });

    // 14. DSpark (arch "dflash", type draft-dspark) on 1x12 GB must NOT shrink draft ubatch to 64
    {
        common_params p_ds;
        p_ds.model.path = mpath;
        p_ds.speculative.draft.mparams.path = dpath;
        p_ds.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        p_ds.speculative.draft.n_ubatch = -1;
        p_ds.n_batch = 512;
        p_ds.n_ubatch = 512;
        p_ds.n_parallel = 1;
        p_ds.card_preset = "12dense";
        const common_params p_dft = common_base_params_to_speculative(p_ds);
        if (p_dft.n_ubatch == 64) {
            fprintf(stderr, "FAIL DSpark 1x12: n_ubatch must not be cut to 64\n");
            failed++;
        } else {
            printf("ok   DSpark 1x12 keeps n_ubatch=%d\n", p_dft.n_ubatch);
        }
    }

    // 15. Omitted -c (n_ctx == 0) where full training context does not fit on 2x12 GB:
    // verify SWA ctx guard keeps auto-ub from silently shrinking ctx below the ub=512 baseline.
    uint32_t no_c_ctx_512 = 0;
    failed += run_forked_case("2x12 no -c f16 ub=512 ref", 2, 12288, 11412, 1,
        { "-m", mpath, "-ctk", "f16", "-ctv", "f16", "-np", "1" },
        { { "LLAMA_MGPU_UB_AUTO", "0" } },
        [&](const fit_check_result & r) {
            no_c_ctx_512 = r.n_ctx;
            return r.n_ctx > 0 && r.n_ubatch == 512 && r.cpu_layers == 0;
        });
    failed += run_forked_case("2x12 no -c f16 SWA guard", 2, 12288, 11412, 1,
        { "-m", mpath, "-ctk", "f16", "-ctv", "f16", "-np", "1" },
        {},
        [&](const fit_check_result & r) {
            return r.n_ctx >= no_c_ctx_512 && r.cpu_layers == 0 &&
                   r.gpu_total_mib[0] < 11412.0 && r.gpu_total_mib[1] < 11412.0;
        });

    std::filesystem::remove_all(dir);
    if (failed != 0) {
        fprintf(stderr, "test-glimmer-2x12-fit: %d case(s) FAILED\n", failed);
        return 1;
    }
    printf("test-glimmer-2x12-fit: all checks passed\n");
    return 0;
}
#endif
