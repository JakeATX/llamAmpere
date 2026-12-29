// Where the experts of a MoE file go when the caller's flags put them on a GPU: they stay there when they fit,
// otherwise the page-locked expert arena in host memory takes them. Small files without a model, no GPU needed.
#include "../src/llama-model-loader.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int64_t N_EMBD = 64, N_FF = 32, N_EXPERT = 4;
static constexpr int N_LAYER = 4;

static void require(bool ok, const std::string & what) {
    if (!ok) { throw std::runtime_error(what); }
}

static ggml_tensor * new_expert(ggml_context * ctx, const char * proj, int layer) {
    const std::string p = proj;
    const int64_t n_in  = p == "down" ? N_FF : N_EMBD;
    const int64_t n_out = p == "down" ? N_EMBD : N_FF;
    // the two types differ, so the projections of one expert have different sizes
    auto * t = ggml_new_tensor_3d(ctx, p == "down" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_1, n_in, n_out, N_EXPERT);
    ggml_set_name(t, ("blk." + std::to_string(layer) + ".ffn_" + p + "_exps.weight").c_str());
    return t;
}

struct closer { FILE * f; ~closer() { fclose(f); } };

// writes a file with N_LAYER layers of experts
static void write_file(FILE * file) {
    ggml_context_ptr ctx(ggml_init({ 1u << 20, nullptr, false }));
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "qwen3moe");
    gguf_set_val_u32(meta.get(), "qwen3moe.block_count", N_LAYER);
    for (int il = 0; il < N_LAYER; ++il) {
        for (const char * proj : { "gate", "up", "down" }) {
            auto * t = new_expert(ctx.get(), proj, il);
            memset(t->data, 0x5a, ggml_nbytes(t));
            gguf_add_tensor(meta.get(), t);
        }
    }
    require(gguf_write_to_file_ptr(meta.get(), file, false), "cannot write the file");
    fflush(file);
    rewind(file);
}

struct place_case {
    const char * name;
    int ngl;                       // of 4 layers and the output
    std::vector<size_t> gpu_free;  // empty: no GPU
    std::vector<float> split;      // empty: by free memory
    const char * to_host;          // override pattern to host memory, or null
    std::vector<int> in_arena;     // the layers whose experts the arena takes
};

static void test_place(const place_case & p) {
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    closer close_file{ file };
    write_file(file);

    const llama_model_tensor_buft_override overrides[] = { { p.to_host, ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    std::vector<std::string> splits;
    // no mapping asked for: the arena turns it on and has to give the choice back
    llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_NONE, false, false, false, nullptr,
            p.to_host ? overrides : nullptr);
    require(loader.use_moe_arena && loader.use_mmap, "no arena to begin with");
    loader.keep_experts_on_gpu(N_LAYER, p.ngl, p.gpu_free, p.split.empty() ? nullptr : p.split.data());

    std::vector<int> got;
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".ffn_";
        const bool down  = loader.arena_takes((blk + "down_exps.weight").c_str());
        const bool gate  = loader.arena_takes((blk + "gate_exps.weight").c_str());
        const bool up    = loader.arena_takes((blk + "up_exps.weight").c_str());
        require(down == gate && down == up, "a layer is split between the GPU and the arena");
        if (down) { got.push_back(il); }
    }
    require(got == p.in_arena, "wrong layers in the arena");
    require(loader.use_moe_arena == !p.in_arena.empty() && loader.use_mmap == loader.use_moe_arena, "arena or mapping not switched back");
}

int main() {
    // the defaults decide: no switch from the caller's environment
#ifndef _WIN32
    for (const char * name : { "LLAMA_MOE_ARENA", "LLAMA_MOEPLACE", "LLAMA_MOE_RAM_MIB", "GGML_MOE_CACHE_MTP_SHARED", "GGML_MOE_CACHE_DEVICE" }) { unsetenv(name); }
#endif
    ggml_backend_cpu_reg();
    int failed = 0;
    const size_t GiB = 1ull << 30, room = 3*GiB, none = GiB; // 2 GiB stay free for the context
    const std::vector<int> all = { 0, 1, 2, 3 };
    const std::vector<place_case> places = {
        { "all on the GPU, fits",             99, { room },       {},       nullptr,               {} },
        { "all on the GPU, exact -ngl",        5, { room },       {},       nullptr,               {} },
        { "all on the GPU, does not fit",     99, { none },       {},       nullptr,               all },
        { "no GPU",                           99, {},             {},       nullptr,               all },
        { "-ngl 0",                            0, { room },       {},       nullptr,               all },
        { "-ngl 3, fits",                      3, { room },       {},       nullptr,               { 0, 1 } },
        { "experts sent to host memory",      99, { room },       {},       "ffn_.*_exps",         all },
        { "experts of two layers to host",    99, { room },       {},       "blk\\.[01]\\.ffn_.*_exps", { 0, 1 } },
        { "one projection to host",           99, { room },       {},       "blk\\.2\\.ffn_down_exps", { 2 } },
        { "two GPUs, fits",                   99, { room, room }, {},       nullptr,               {} },
        { "two GPUs, second one full",        99, { room, none }, { 1, 1 }, nullptr,               all },
        { "two GPUs, second one not used",    99, { room, none }, { 1, 0 }, nullptr,               {} },
    };
    for (const auto & p : places) {
        try { test_place(p); } catch (const std::exception & e) { printf("FAIL %s: %s\n", p.name, e.what()); ++failed; }
    }
#ifndef _WIN32
    for (const char * off : { "LLAMA_MOE_ARENA=on", "LLAMA_MOEPLACE=0" }) { // both keep the arena as it was
        const std::string s = off;
        const std::string name = s.substr(0, s.find('='));
        setenv(name.c_str(), s.substr(s.find('=') + 1).c_str(), 1);
        try { test_place({ off, 99, { room }, {}, nullptr, all }); } catch (const std::exception & e) { printf("FAIL %s: %s\n", off, e.what()); ++failed; }
        unsetenv(name.c_str());
    }
#endif
    if (!llama_model_default_params().moe_keep_on_gpu) { printf("FAIL the default does not keep experts on the GPU\n"); ++failed; }
    printf("expert placement: %s\n", failed ? "FAIL" : "OK");
    return failed ? 1 : 0;
}
