// Which expert layouts the loader takes into the page-locked expert arena, and what it stores there.
// A tiny file per case: gate + up + down, gate_up (merged) + down, a file that mixes both, and the sets that stay out.
// Then where the experts go when the caller's flags put them on a GPU: they stay there when they fit.
// Without a card nothing can be locked: the load must then report the experts as unlocked and leave them in file pages.
#include "../src/llama-model-loader.h"
#include "../src/llama-moe-arena.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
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

struct closer { FILE * f; ~closer() { fclose(f); } };

// writes the experts of the case and returns their size, the tensors stay in src
static size_t write_file(const layout_case & c, FILE * file, ggml_context_ptr & src) {
    src.reset(ggml_init({ 1u << 20, nullptr, false }));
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
    return expert_bytes;
}

static void run(const layout_case & c) {
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    closer close_file{ file };
    ggml_context_ptr src;
    const size_t expert_bytes = write_file(c, file, src);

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

struct place_case {
    const char * name;
    int ngl;                       // of 4 layers and the output
    std::vector<size_t> gpu_free;  // empty: no GPU
    std::vector<float> split;      // empty: by free memory
    const char * to_host;          // override pattern to host memory, or null
    std::vector<int> in_arena;     // the layers whose experts the arena takes
};

static void test_place(const place_case & p, bool merged) {
    const std::vector<const char *> a = { "gate", "up", "down" }, b = { "gate_up", "down" };
    const layout_case c = { p.name, "gemma4", merged ? std::vector<std::vector<const char *>>{ b, b, b, b } :
                                                       std::vector<std::vector<const char *>>{ a, a, a, a }, true };
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    closer close_file{ file };
    ggml_context_ptr src;
    write_file(c, file, src);

    const llama_model_tensor_buft_override overrides[] = { { p.to_host, ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    std::vector<std::string> splits;
    // no mapping asked for: the arena turns it on and has to give the choice back
    llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_NONE, false, false, false, nullptr,
            p.to_host ? overrides : nullptr);
    require(loader.use_moe_arena && loader.use_mmap, "no arena to begin with");
    loader.keep_experts_on_gpu(4, p.ngl, p.gpu_free, p.split.empty() ? nullptr : p.split.data());

    std::vector<int> got;
    for (int il = 0; il < 4; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".ffn_";
        const bool down  = loader.arena_takes((blk + "down_exps.weight").c_str());
        const bool other = loader.arena_takes((blk + (merged ? "gate_up_exps.weight" : "gate_exps.weight")).c_str());
        require(down == other, "a layer is split between the GPU and the arena");
        if (down) { got.push_back(il); }
    }
    require(got == p.in_arena, "wrong layers in the arena");
    require(loader.use_moe_arena == !p.in_arena.empty() && loader.use_mmap == loader.use_moe_arena, "arena or mapping not switched back");
}

// The caller decides the placement (llama-server): layers that it leaves on the GPU are not taken into an arena that files
// with merged gate and up did not have before, neither in the estimate nor in the load.
static void test_placed_merged(bool merged, bool no_alloc, int ngl, const char * to_host, const std::vector<int> & in_arena) {
    const std::vector<const char *> layer = merged ? std::vector<const char *>{ "gate_up", "down" } : std::vector<const char *>{ "gate", "up", "down" };
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    closer close_file{ file };
    ggml_context_ptr src;
    write_file({ "placed by the caller", "gemma4", std::vector<std::vector<const char *>>(4, layer), true }, file, src);
    const llama_model_tensor_buft_override overrides[] = { { to_host, ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_NONE, false, no_alloc, false, nullptr,
            to_host ? overrides : nullptr);
    require(loader.use_moe_arena, "no arena to begin with");
    loader.keep_placed_merged_experts(4, ngl);
    std::vector<int> got;
    for (int il = 0; il < 4; ++il) {
        if (loader.arena_takes(("blk." + std::to_string(il) + ".ffn_down_exps.weight").c_str())) { got.push_back(il); }
    }
    require(loader.use_moe_arena && got == in_arena, "wrong layers in the arena");
}

// The caller has placed whole layers in host memory and switched the arena off. Without a card nothing can be locked: the
// start has to stay as it was. The RAM rule and the places are checked without one.
static void test_lock_host() {
    constexpr size_t GiB = 1ull << 30;
    constexpr size_t keep = llama_model_loader::ARENA_HOST_RESERVE;
    const auto fits = llama_model_loader::host_lock_fits;
    require(keep == 4*GiB, "4 GiB have to stay available");
    require( fits(12*GiB, 16*GiB,     -1, keep), "refused with exactly 4 GiB left");
    require(!fits(12*GiB, 16*GiB - 1, -1, keep), "locked with less than 4 GiB left");
    require(!fits(1, 0, -1, keep) && !fits(1, 4*GiB, -1, keep), "locked without knowing of free RAM");
    require( fits(12*GiB, 64*GiB, 16*1024, keep) && !fits(12*GiB, 64*GiB, 15*1024, keep) && !fits(1, 64*GiB, 0, keep), "commit limit not kept");

#ifndef _WIN32
    setenv("LLAMA_MOE_ARENA", "off", 1);
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    closer close_file{ file };
    ggml_context_ptr src;
    write_file({ "partial placement", "qwen3moe", std::vector<std::vector<const char *>>(4, { "gate", "up", "down" }), true }, file, src);
    const llama_model_tensor_buft_override overrides[] = { { "blk\\.[01]\\.ffn_.*_exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_NONE, false, false, false, nullptr, overrides);
    unsetenv("LLAMA_MOE_ARENA");
    require(!loader.use_moe_arena && !loader.use_mmap, "the arena is on although it was switched off");
    require(loader.scan_experts(true) > 0, "the experts are not recognised");
    std::set<int> on_gpu, on_host;
    std::map<int, size_t> layer_bytes;
    loader.expert_places(4, 99, on_gpu, on_host, layer_bytes);
    require(on_host == std::set<int>({ 0, 1 }) && on_gpu == std::set<int>({ 2, 3 }), "wrong places");
    loader.lock_host_experts(4, 99);
    if (!llama_moe_arena::host_pin_available()) {
        require(!loader.use_moe_arena && !loader.use_mmap && !loader.arena_takes("blk.0.ffn_down_exps.weight"), "changed without a card");
    } else if (loader.use_moe_arena) {
        require(loader.arena_takes("blk.0.ffn_down_exps.weight") && !loader.arena_takes("blk.2.ffn_down_exps.weight"), "wrong layers in the arena");
    }
#endif
}

#ifndef _WIN32
// Other programs take RAM while the experts of a partial placement are being copied, or the system refuses the lock: the
// load goes on with the experts in file pages, as if nothing had been tried. An arena for all experts still stops there.
static int ram_reads_left; // how often there is enough RAM
static int n_pinned;

static void test_ram_shortage(int reads, bool can_lock, bool fast, bool partial, bool in_arena) {
    const layout_case c = { "shortage", "gemma4", std::vector<std::vector<const char *>>(3, { "gate", "up", "down" }), true };
    FILE * file = tmpfile();
    require(file != nullptr, "no temporary file");
    closer close_file{ file };
    ggml_context_ptr src;
    const size_t expert_bytes = write_file(c, file, src);
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, nullptr, "", splits, file, LLAMA_LOAD_MODE_MMAP, false, false, false, nullptr, nullptr);
    require(loader.use_moe_arena, "no arena to begin with");
    loader.moe_lock_host = partial; // as lock_host_experts() leaves it
    ram_reads_left = reads;
    n_pinned = 0;
    loader.arena_sys.available = []() { return (size_t) (ram_reads_left-- > 0 ? 64 : 1) << 30; };
    loader.arena_sys.can_pin   = [](bool) { return true; };
    loader.arena_sys.pin       = [](llama_moe_arena &) { ++n_pinned; };
    if (!can_lock) { loader.arena_sys.pin = [](llama_moe_arena &) { throw std::runtime_error("refused"); }; }

    ggml_context_ptr dst(ggml_init({ 1u << 20, nullptr, true }));
    std::vector<ggml_tensor *> tensors;
    for (size_t il = 0; il < c.layers.size(); ++il) {
        for (const char * proj : c.layers[il]) { tensors.push_back(new_expert(dst.get(), proj, (int) il)); }
    }
    llama_model_loader::ctx_key key{};
    key.buft = ggml_backend_cpu_buffer_type();
    key.lazy = false;
    loader.ctx_map.emplace(key, std::move(dst));
    loader.init_mappings(false, nullptr, false);

    if (fast) { setenv("LLAMA_MOE_ARENA_FASTLOAD", "1", 1); }
    std::unique_ptr<llama_moe_arena> arena;
    bool stopped = false;
    try { arena = loader.load_moe_arena(nullptr, nullptr); } catch (const std::exception &) { stopped = true; }
    unsetenv("LLAMA_MOE_ARENA_FASTLOAD");
    require(stopped == (!partial && !in_arena), stopped ? "the load stopped" : "the load went on");
    if (stopped) { return; }
    require((arena != nullptr) == in_arena, in_arena ? "no arena" : "the arena was kept");
    require(!in_arena || n_pinned == 1, "not locked once");
    require(loader.arena_tensors.size() == (in_arena ? tensors.size() : 0) && loader.moe_unpinned_bytes == (in_arena ? 0 : expert_bytes),
            "wrong account of the experts");
    require(loader.size_done == (in_arena ? expert_bytes : 0), "wrong progress");
    for (const auto * t : tensors) {
        const auto * want  = ggml_get_tensor(src.get(), t->name);
        const size_t bytes = want->nb[2];
        require((t->data != nullptr) == in_arena && ggml_is_contiguous(t) != in_arena, std::string(t->name) + " was left half changed");
        const auto & w = loader.require_weight(t->name);
        for (int64_t e = 0; e < N_EXPERT; ++e) {
            // without the arena the whole file has to be mapped still
            const char * got = in_arena ? (const char *) t->data + e * t->nb[2] :
                                          (const char *) loader.mappings.at(w.idx)->addr() + w.offs + e * bytes;
            require(memcmp(got, (const char *) want->data + e * bytes, bytes) == 0, std::string(t->name) + ": wrong bytes");
        }
    }
}
#endif

int main() {
    // the defaults decide: no switch from the caller's environment
#ifndef _WIN32
    for (const char * name : { "LLAMA_MOE_ARENA", "LLAMA_MOEPLACE", "LLAMA_MOE_RAM_MIB", "LLAMA_MOE_RAM_HEADROOM", "LLAMA_MOE_RAM_HEADROOM_MIB", "LLAMA_MOE_ARENA_FASTLOAD", "LLAMA_MOE_ARENA_PIN_EARLY", "GGML_MOE_CACHE_MTP_SHARED", "GGML_MOE_CACHE_DEVICE" }) { unsetenv(name); }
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
        for (bool m : { false, true }) {
            try { test_place(p, m); } catch (const std::exception & e) {
                printf("FAIL %s (%s): %s\n", p.name, m ? "merged" : "three tensors", e.what()); ++failed;
            }
        }
    }
#ifndef _WIN32
    for (const char * off : { "LLAMA_MOE_ARENA=on", "LLAMA_MOEPLACE=0" }) { // both keep the arena as it was
        const std::string s = off;
        const std::string name = s.substr(0, s.find('='));
        setenv(name.c_str(), s.substr(s.find('=') + 1).c_str(), 1);
        try { test_place({ off, 99, { room }, {}, nullptr, all }, false); } catch (const std::exception & e) { printf("FAIL %s: %s\n", off, e.what()); ++failed; }
        unsetenv(name.c_str());
    }
#endif
    try { test_lock_host(); } catch (const std::exception & e) { printf("FAIL experts of a partial placement: %s\n", e.what()); ++failed; }
#ifndef _WIN32
    const int always = 1 << 20;
    const struct { const char * name; int reads; bool can_lock, fast, partial, in_arena; } shortages[] = {
        { "enough RAM",                             always, true,  false, true,  true  },
        { "short at the second tensor",              2,      true,  false, true,  false },
        { "short in the second layer",              6,      true,  false, true,  false },
        { "the system refuses the lock",            always, false, false, true,  false },
        { "all experts, enough RAM",                always, true,  false, false, true  },
        { "all experts, short in the second layer", 6,      true,  false, false, false },
        { "all experts, lock refused",              always, false, false, false, false },
#ifdef __linux__
        { "fast load, enough RAM",                  always, true,  true,  true,  true  },
        { "fast load, short",                       1,      true,  true,  true,  false },
        { "fast load, lock refused",                always, false, true,  true,  false },
        { "fast load, all experts, short",          1,      true,  true,  false, false },
#endif
    };
    for (const auto & s : shortages) {
        try { test_ram_shortage(s.reads, s.can_lock, s.fast, s.partial, s.in_arena); } catch (const std::exception & e) {
            printf("FAIL %s: %s\n", s.name, e.what()); ++failed;
        }
    }
    // the RAM runs out at every point of the load once: it either goes through or goes on without the arena
    for (int reads = 1; reads < 40; ++reads) {
        bool ok = false;
        for (bool in_arena : { false, true }) {
            try { test_ram_shortage(reads, true, false, true, in_arena); ok = true; } catch (const std::exception &) {}
        }
        if (!ok) { printf("FAIL short of RAM after %d reads\n", reads); ++failed; }
    }
#endif
    for (bool no_alloc : { false, true }) {
        const struct { const char * name; bool merged; int ngl; const char * to_host; std::vector<int> in_arena; } placed[] = {
            { "merged, two layers by override", true,  99, "blk\\.[01]\\.ffn_.*_exps", { 0, 1 } },
            { "merged, two layers by -ngl",     true,  3,  nullptr,                    { 0, 1 } },
            { "merged, all by override",        true,  99, "exps",                     all },
            { "merged, none in host memory",    true,  99, nullptr,                    all },
            { "merged, no GPU layers",          true,  0,  nullptr,                    all },
            { "separate, two layers",           false, 99, "blk\\.[01]\\.ffn_.*_exps", all },
        };
        for (const auto & p : placed) {
            try { test_placed_merged(p.merged, no_alloc, p.ngl, p.to_host, p.in_arena); } catch (const std::exception & e) {
                printf("FAIL placed by the caller, %s, %s: %s\n", p.name, no_alloc ? "estimate" : "load", e.what()); ++failed;
            }
        }
    }
    if (llama_model_default_params().moe_lock_host_experts) { printf("FAIL locking is on by default\n"); ++failed; }
    if (!llama_model_default_params().moe_keep_on_gpu) { printf("FAIL the default does not keep experts on the GPU\n"); ++failed; }
    printf("expert arena layouts and placement: %s\n", failed ? "FAIL" : "OK");
    return failed ? 1 : 0;
}
