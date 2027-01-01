// Where a server start puts the layers of a mixture-of-experts model that has its own draft layer, on cards of 8 to 24 GB, without a GPU.
//
// Each case is a whole start up to the loaded model: arguments, card preset, drafter default, every memory fit, loader. The card is a device of
// this test that reports a memory size and holds nothing; the model is a file with the names, types and sizes of a released one and no data.
// A draft layer in system memory makes every draft step several times slower, so:
//   (1) every tensor of the draft layer is on the card, or the start says why it is not (or why there is no drafter); a draft layer with
//       large experts (Nano) may move so that the expert cache keeps the room, a small one (Qwen4) moves only when nothing else is enough;
//   (2) a card preset keeps its context on 8 to 12 GB: the expert cache gives way, then the draft layer;
//   (3) experts leave the card in whole layers, the count of tensors is that of the layers, and both are what the start printed. Where the
//       fit places layer by layer instead (it prints no such count), the layer at the edge may be split: one, not more.
//   (4) LLAMA_FIT_KEEP_CTX (a dense model without -c): a start that has all layers on the card without it is the same with it; where layers
//       leave, the context stays at 32,768 tokens and, with 1, the cache is in system memory before a layer is;
//       with 3 the 4-bit cache of all layers stays on the card.
// Each case runs in its own process: a start leaves settings in the environment.
//
//   test-fit-placement          the standing set: each card size, each preset, each kind of file, one and four users
//   test-fit-placement --all    every combination, with every result (many minutes)
//   test-fit-placement --write <folder>                        only the model files
//   test-fit-placement --start <total MiB> <used MiB> <args>   one start, with its whole log
#ifdef _WIN32
int main() { return 0; } // calls internals that the DLLs do not export
#else
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "arg.h"
#include "common.h"
#include "fit.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "log.h"
#include "spec-defaults.h"
#include "test-fit-placement-models.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ---- the card

static size_t              card_total = 0;
static size_t              card_free  = 0;
static ggml_backend_device card_dev;
static ggml_backend_reg    card_reg;

static ggml_backend_buffer_t card_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = std::aligned_alloc(256, GGML_PAD(size + 256, 256));
    if (data == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_i i = {};
    i.free_buffer   = [](ggml_backend_buffer_t b) { std::free(b->context); };
    i.get_base      = [](ggml_backend_buffer_t b) { return b->context; };
    i.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t o, size_t s) { memset((char *) t->data + o, v, s); };
    i.set_tensor    = [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t o, size_t s) { memcpy((char *) t->data + o, d, s); };
    i.get_tensor    = [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t s) { memcpy(d, (const char *) t->data + o, s); };
    i.clear         = [](ggml_backend_buffer_t, uint8_t) {};
    return ggml_backend_buffer_init(buft, i, data, size);
}

static size_t card_align(ggml_backend_buffer_type_t) { return 256; }
static bool   card_is_host(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_buffer_type card_buft = {
    { [](ggml_backend_buffer_type_t) { return "CUDA0"; }, card_alloc, nullptr, card_align, nullptr, nullptr, nullptr, card_is_host }, &card_dev, nullptr
};

// The part of a cache with old cells in system memory that stays on the card (--kv-gpu-tokens): counted by its slots, not by the whole tensor
struct card_paged {
    ggml_backend_buffer_type buft;
    size_t   stride;
    uint32_t slots;
};
static ggml_backend_buffer_type_t card_paged_buft(ggml_backend_dev_t dev, size_t stride, uint32_t slots) {
    static std::map<std::pair<size_t, uint32_t>, card_paged> types;
    auto & t = types[{ stride, slots }];
    t.stride = stride;
    t.slots  = slots;
    t.buft   = { { [](ggml_backend_buffer_type_t) { return "CUDA_QSA_Resident"; }, card_alloc, nullptr, card_align, nullptr, nullptr, nullptr, card_is_host }, dev, &t };
    return &t.buft;
}
static size_t card_paged_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * body) {
    const auto * t = (const card_paged *) buft->context;
    return std::min<size_t>(t->slots, ggml_nbytes(body)/t->stride)*(t->stride + sizeof(int32_t));
}
static size_t card_paged_shared(ggml_backend_buffer_type_t, const ggml_context *) { return 0; }

static ggml_backend_t card_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x74, 0x65, 0x73, 0x74, 0x63, 0x61, 0x72, 0x64 };
    ggml_backend_i i = {};
    i.get_name      = [](ggml_backend_t) { return "CUDA0"; };
    i.free          = [](ggml_backend_t b) { delete b; };
    i.graph_compute = [](ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_FAILED; }; // nothing is computed here
    return new ggml_backend { &guid, i, dev, nullptr };
}

static void card_register() {
    auto & r = card_reg.iface;
    card_reg.api_version = GGML_BACKEND_API_VERSION;
    r.get_name         = [](ggml_backend_reg_t) { return "CUDA"; };
    r.get_device_count = [](ggml_backend_reg_t) -> size_t { return 1; };
    r.get_device       = [](ggml_backend_reg_t, size_t) -> ggml_backend_dev_t { return &card_dev; };
    r.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
        return !strcmp(name, "ggml_backend_cuda_qsa_resident_buffer_type")  ? (void *) card_paged_buft   :
               !strcmp(name, "ggml_backend_cuda_qsa_resident_device_bytes") ? (void *) card_paged_bytes  :
               !strcmp(name, "ggml_backend_cuda_qsa_resident_shared_bytes") ? (void *) card_paged_shared : nullptr;
    };
    auto & d = card_dev.iface;
    d.get_name        = [](ggml_backend_dev_t) { return "CUDA0"; };
    d.get_description = [](ggml_backend_dev_t) { return "test card"; };
    d.get_memory      = [](ggml_backend_dev_t, size_t * f, size_t * t) { *f = card_free; *t = card_total; };
    d.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    d.get_props       = [](ggml_backend_dev_t, ggml_backend_dev_props * p) {
        *p = {};
        p->name         = "CUDA0";
        p->description  = "test card";
        p->type         = GGML_BACKEND_DEVICE_TYPE_GPU;
        p->memory_free  = card_free;
        p->memory_total = card_total;
        p->caps.async   = true;
    };
    d.init_backend    = card_backend;
    d.get_buffer_type = [](ggml_backend_dev_t) -> ggml_backend_buffer_type_t { return &card_buft; };
    d.supports_op     = [](ggml_backend_dev_t, const ggml_tensor *) { return true; };
    d.supports_buft   = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) { return b->device == dev; };
    d.offload_op      = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
    card_dev.reg      = &card_reg;
    ggml_backend_register(&card_reg);
}

// ---- the model files

static std::vector<std::string> split(const std::string & s, char c) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, c); ) {
        v.push_back(x);
    }
    return v;
}

static void put_array(gguf_context * g, const char * key, const std::string & type, const std::vector<std::string> & x) {
    std::vector<uint8_t> raw;
    const auto fill = [&](gguf_type gt, auto conv) {
        for (const auto & e : x) {
            const auto y = conv(e);
            raw.insert(raw.end(), (const uint8_t *) &y, (const uint8_t *) &y + sizeof(y));
        }
        gguf_set_arr_data(g, key, gt, raw.data(), x.size());
    };
    if      (type == "a_u32")  { fill(GGUF_TYPE_UINT32,  [](const std::string & e) { return (uint32_t) std::stoul(e);  }); }
    else if (type == "a_i32")  { fill(GGUF_TYPE_INT32,   [](const std::string & e) { return (int32_t)  std::stol(e);   }); }
    else if (type == "a_u64")  { fill(GGUF_TYPE_UINT64,  [](const std::string & e) { return (uint64_t) std::stoull(e); }); }
    else if (type == "a_i64")  { fill(GGUF_TYPE_INT64,   [](const std::string & e) { return (int64_t)  std::stoll(e);  }); }
    else if (type == "a_f32")  { fill(GGUF_TYPE_FLOAT32, [](const std::string & e) { return            std::stof(e);   }); }
    else if (type == "a_bool") { fill(GGUF_TYPE_BOOL,    [](const std::string & e) { return (int8_t) (e == "1");       }); }
    else { GGML_ABORT("array type %s", type.c_str()); }
}

// expert_type >= 0: the experts in that type instead (a file from a stock quantizer)
static void write_model(const char * spec, const std::string & path, int expert_type = -1) {
    gguf_context_ptr g(gguf_init_empty());
    const ggml_init_params ip = { ggml_tensor_overhead()*4096, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    std::istringstream in(spec);
    for (std::string line; std::getline(in, line); ) {
        std::istringstream l(line);
        std::string what, name, type, a, b;
        l >> what >> name >> type >> a >> b;
        const char * key = name.c_str();
        if (what == "K") {
            if      (type == "str")           { gguf_set_val_str (g.get(), key, a.c_str()); }
            else if (type == "u32")           { gguf_set_val_u32 (g.get(), key, std::stoul(a)); }
            else if (type == "i32")           { gguf_set_val_i32 (g.get(), key, std::stoi(a)); }
            else if (type == "u64")           { gguf_set_val_u64 (g.get(), key, std::stoull(a)); }
            else if (type == "f32")           { gguf_set_val_f32 (g.get(), key, std::stof(a)); }
            else if (type == "bool")          { gguf_set_val_bool(g.get(), key, a == "1"); }
            else if (type.rfind("a_", 0) == 0) { put_array(g.get(), key, type, split(a, ',')); }
            else { GGML_ABORT("type %s", type.c_str()); }
            continue;
        }
        std::vector<int64_t> ne;
        for (const auto & d : split(a, 'x')) {
            ne.push_back(std::stoll(d));
        }
        std::vector<int> layers;
        for (const auto & r : split(b, ',')) {
            int first = -1;
            int last  = -1;
            if (b != "-" && sscanf(r.c_str(), "%d-%d", &first, &last) < 2) {
                last = first;
            }
            for (int il = first; il <= last; il++) {
                layers.push_back(il);
            }
        }
        const bool experts = name.find("_exps") != std::string::npos && ne.size() == 3;
        for (const int il : layers) {
            ggml_tensor * t = ggml_new_tensor(ctx.get(), (ggml_type) (experts && expert_type >= 0 ? expert_type : std::stoi(type)), ne.size(), ne.data());
            std::string full = name;
            if (const size_t at = full.find("%d"); at != std::string::npos) {
                full.replace(at, 2, std::to_string(il));
            }
            ggml_set_name(t, full.c_str());
            gguf_add_tensor(g.get(), t);
        }
    }
    GGML_ASSERT(gguf_write_to_file(g.get(), path.c_str(), /*only_meta =*/ true));
    size_t end = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); i++) {
        end = std::max(end, gguf_get_tensor_offset(g.get(), i) + GGML_PAD(gguf_get_tensor_size(g.get(), i), gguf_get_alignment(g.get())));
    }
    std::filesystem::resize_file(path, std::filesystem::file_size(path) + end); // a hole: takes no room on the disk
}

// ---- one start: <total MiB> <used MiB> <server arguments>

static int run_start(int argc, char ** argv) {
    card_total = (size_t) atoll(argv[0]) << 20;
    card_free  = card_total - ((size_t) atoll(argv[1]) << 20);
    card_register();
    common_init();
    common_params params;
    if (!common_params_parse(argc - 1, argv + 1, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    GGML_ASSERT(params.n_parallel > 0); // every case or its preset names the number of users
    // the server does this between the arguments and the model
    if (!common_speculative_apply_model_default(params)) {
        return 1;
    }
    llama_backend_init();
    params.no_alloc = true;
    auto init = common_init_from_params(params, /*model_only =*/ true);
    common_log_flush(common_log_main());
    const llama_model * model = init ? init->model() : nullptr;
    if (model == nullptr) {
        return 1;
    }
    const int n_trunk = model->hparams.n_layer();
    int n_draft  = 0; // tensors of the draft layer that were loaded
    int n_off    = 0; // those of them that are not on the card
    int n_off_ex = 0; // the expert tensors among these
    int n_host   = 0; // expert tensors of the other layers in system memory
    std::map<int, std::array<int, 2>> experts; // layer: expert tensors, those in system memory
    std::set<int> cpu_layers; // layers with a tensor in system memory
    size_t card_bytes   = 0;  // weights of the layers on the card
    size_t expert_bytes = 0;
    std::string off;
    for (const auto & [name, t] : model->tensors_by_name) {
        int il = -1;
        if (t->buffer == nullptr || sscanf(name.c_str(), "blk.%d.", &il) != 1) {
            continue;
        }
        const bool on_card = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == &card_dev;
        if (!on_card) {
            cpu_layers.insert(il);
        } else {
            card_bytes += ggml_nbytes(t);
        }
        if (name.find("_exps") != std::string::npos && ggml_n_dims(t) >= 2) {
            expert_bytes += ggml_nbytes(t);
        }
        if (il >= n_trunk) {
            n_draft++;
            if (!on_card) {
                n_off++;
                n_off_ex += name.find("_exps") != std::string::npos;
                off += " " + name;
            }
        } else if (name.find("_exps") != std::string::npos && ggml_n_dims(t) >= 2) {
            experts[il][0]++;
            experts[il][1] += !on_card;
            n_host += !on_card;
        }
    }
    int n_whole = 0;
    int n_part  = 0;
    for (const auto & [il, n] : experts) {
        n_whole += n[1] == n[0];
        n_part  += n[1] > 0 && n[1] < n[0];
    }
    const int per_layer = experts.empty() ? 0 : experts.begin()->second[0];
    std::vector<llama_moe_tensor_info> info(llama_model_get_moe_tensor_info(model, nullptr, 0));
    llama_model_get_moe_tensor_info(model, info.data(), info.size());
    size_t fit_bytes = 0;
    for (const auto & i : info) {
        fit_bytes += i.expert_size*i.n_expert;
    }
    for (const char * name : { "LLAMA_MOE_ARENA", "LLAMA_ELASTIC_KV_MU_PCT" }) {
        const char * v = std::getenv(name);
        printf("\nENV %s=%s\n", name, v ? v : "(unset)");
    }
    printf("\nWEIGHTS card %zu MiB of %zu experts %zu for the fit %zu for the server %zu\n", card_bytes >> 20, card_free >> 20, expert_bytes, fit_bytes,
            llama_model_total_expert_bytes(model));
    printf("\nLAYERS %zu off the card, cache in system memory %d, SJ-KVaRN %d\n", cpu_layers.size(), params.no_kv_offload, params.sj_kvarn_bits_k > 0);
    printf("\nPLACED draft %d off %d host %d whole %d part %d layers %zu each %d offex %d ctx %d ngl %d :%s\n",
            n_draft, n_off, n_host, n_whole, n_part, experts.size(), per_layer, n_off_ex, params.n_ctx, params.n_gpu_layers, off.c_str());
    return 0;
}

// ---- the cases

struct test_case {
    std::string model;
    int         total_mib;
    int         used_mib;
    std::string args;
    std::string env;
    std::string name;
    std::string out;
    std::string error;
    std::string note;
    std::string kind; // check_cache_ctx
    int         ctx = 0;
};

static std::string run(const std::string & cmd) {
    std::string out;
    FILE * f = popen(cmd.c_str(), "r");
    if (f == nullptr) {
        return out;
    }
    char buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0; ) {
        out.append(buf, n);
    }
    pclose(f);
    return out;
}

// times, process numbers and free system memory differ from start to start
static std::string steady(const std::string & out) {
    const std::regex vary("(^|\n)[0-9.]+ |[0-9.]+ (seconds|ms|s)\\b|[0-9.]+ GiB available|0x[0-9a-f]+|malloc_trim after load:[^\n]*|usable RAM is [^\n]*"); // memory in use differs from run to run
    return std::regex_replace(out, vary, "$1");
}

// the first line in which two starts differ, for the message
static std::string first_change(const std::string & a, const std::string & b) {
    std::istringstream x(steady(a)), y(steady(b));
    std::string        l, m;
    while (true) {
        const bool more_x = bool(std::getline(x, l)), more_y = bool(std::getline(y, m));
        if (!more_x || !more_y || l != m) {
            return "\n     one:   " + (more_x ? l : "(end)") + "\n     other: " + (more_y ? m : "(end)");
        }
    }
}

// (4) out = the start without the switch, kept = the same with it
// V1-GENERIC: the drafter of an unlisted architecture (day0 files with LLAMA_ARCH_BYNAME=0). `ref` is the same start with
// --spec-type none. `drafts`: it must be on; else off or on, but never with less context; `off`: it must be off.
static void check_day0(test_case & c, const std::string & ref, bool drafts, bool off) {
    const auto ctx = [](const std::string & out) {
        const size_t at = out.rfind("MoE placement: ctx ");
        unsigned from = 0, to = 0;
        return at != std::string::npos && sscanf(out.c_str() + at, "MoE placement: ctx %u -> %u", &from, &to) == 2 ? to : 0u;
    };
    const auto draft = [](const std::string & out) {
        const size_t at = out.rfind("\nPLACED draft ");
        int n = -1;
        return at != std::string::npos && sscanf(out.c_str() + at, "\nPLACED draft %d", &n) == 1 ? n : -1;
    };
    const auto experts = [](const std::string & out) { // layers with experts in system memory, whole or in part
        const size_t at = out.rfind("\nPLACED draft ");
        int d, off, host, whole = -1, part = 0;
        return at != std::string::npos && sscanf(out.c_str() + at, "\nPLACED draft %d off %d host %d whole %d part %d", &d, &off, &host, &whole, &part) == 5 ? whole + part : -1;
    };
    const int n = draft(c.out);
    c.note = string_format("draft tensors %d, context %u, without a drafter %u; experts of %d layers in system memory, without %d", n, ctx(c.out), ctx(ref),
            experts(c.out), experts(ref));
    if (n < 0 || draft(ref) != 0) {
        c.error = "a start failed";
    } else if (ctx(c.out) != ctx(ref)) {
        c.error = "the default drafter changed the context";
    } else if (experts(c.out) > experts(ref)) {
        c.error = "the default drafter moved experts to system memory";
    } else if (drafts && n == 0) {
        c.error = "no drafter";
    } else if (off && n != 0) {
        c.error = "the default drafter must be off";
    }
    if (!c.error.empty()) {
        c.out += ref;
    }
}

static void check_dense(test_case & c, const std::string & kept, int mode) {
    const auto layers = [](const std::string & out, int & n_cpu, int & host_cache, int & sj) {
        const size_t at = out.rfind("\nLAYERS ");
        return at != std::string::npos && sscanf(out.c_str() + at, "\nLAYERS %d off the card, cache in system memory %d, SJ-KVaRN %d", &n_cpu, &host_cache, &sj) == 3;
    };
    int cpu0, host0, sj0, cpu1, host1, sj1;
    if (!layers(c.out, cpu0, host0, sj0) || !layers(kept, cpu1, host1, sj1)) {
        c.error = "a start failed";
        c.out  += kept;
        return;
    }
    c.note = string_format("%d layers off the card, with the switch %d%s", cpu0, cpu1, host1 ? " and the cache in system memory" : sj1 ? ", 4-bit cache on the card" : "");
    if (cpu0 == 0) {
        if (steady(c.out) != steady(kept)) {
            c.error = "all layers fit without the switch, but the start is another one with it" + first_change(c.out, kept);
        }
        return;
    }
    int ctx = 0;
    if (const size_t at = kept.rfind("fit: context "); at != std::string::npos) {
        sscanf(kept.c_str() + at, "fit: context %d instead of", &ctx);
    }
    c.note += string_format(", context %d", ctx);
    if (ctx < 32768) {
        c.error = "the context is below 32,768 tokens";
    } else if (mode == 3 && !sj1 && c.args.find("-ctk") == std::string::npos) {
        c.error = "the 4-bit cache was given up";
    } else if (mode == 1 ? !host1 || cpu1 > cpu0 : host1) {
        c.error = mode == 1 ? "the cache has to leave the card before a layer" : "the cache has to stay with its layers";
    }
}

// a context that gives way for the expert cache: out = the start, off = the same with LLAMA_FIT_CACHE_CTX=0 (both -lv 4)
static void check_cache_ctx(test_case & c, const std::string & off) {
    struct result { int ctx = 0, host = -1, whole = 0, layers = 0; std::string placed; };
    const auto read = [](const std::string & out) {
        result r;
        const std::regex said("([0-9]+) tokens of context in all");
        for (std::sregex_iterator i(out.begin(), out.end(), said), end; i != end; ++i) {
            r.ctx = std::stoi((*i)[1]);
        }
        const size_t at = out.rfind("\nPLACED ");
        int d, o, part;
        if (at != std::string::npos && sscanf(out.c_str() + at, "\nPLACED draft %d off %d host %d whole %d part %d layers %d", &d, &o, &r.host, &r.whole,
                    &part, &r.layers) == 6) {
            r.placed = out.substr(at + 1, out.find('\n', at + 1) - at - 1);
        }
        return r;
    };
    const result on = read(c.out);
    const result no = read(off);
    if (on.host < 0 || no.host < 0) {
        c.error = "a start failed";
        c.out  += off;
        return;
    }
    const auto says = [&](const char * text) { return c.out.find(text) != std::string::npos; };
    c.note = string_format("context %d, experts of %d of %d layers in system memory; with the switch %d and %d", on.ctx, on.whole, on.layers,
            no.ctx, no.whole);
    if (c.kind == "shorter") { // the context of the card's class, the experts behind the cache
        if (on.ctx != c.ctx || no.ctx <= c.ctx || on.whole != on.layers || !says("leaves room for the expert cache")) {
            c.error = string_format("not %d tokens with all experts behind the cache", c.ctx);
        }
    } else if (c.kind == "first") { // tried and given up: the first fit again, exactly
        if (on.ctx != no.ctx || on.placed != no.placed || !says("the first fit stays")) {
            c.error = "not the first fit";
        }
    } else if (c.kind == "same") {
        if (steady(c.out) != steady(off)) {
            c.error = "another start than with the switch" + first_change(c.out, off);
        }
    } else if (c.kind == "cpu-moe") { // the user's own list survives the refits
        if (on.whole != on.layers || on.host == 0) {
            c.error = "--cpu-moe lost";
        }
    } else if (c.kind == "users") {
        if (!says("all experts behind a cache") || off.find("all experts behind a cache") != std::string::npos) {
            c.error = "the rule for several users did not run, or ran with the switch";
        }
    } else if (c.kind == "env") { // a variable of the user's is what it was
        if (!says(("\nENV " + c.env + "\n").c_str())) {
            c.error = c.env + " changed";
        }
    }
}

static void check(test_case & c) {
    const size_t at = c.out.rfind("\nPLACED ");
    if (at == std::string::npos) {
        c.error = "the start failed";
        return;
    }
    int n_draft, n_off, n_host, n_whole, n_part, n_layers, per_layer, n_off_ex, n_ctx;
    if (sscanf(c.out.c_str() + at, "\nPLACED draft %d off %d host %d whole %d part %d layers %d each %d offex %d ctx %d", &n_draft, &n_off, &n_host, &n_whole, &n_part,
                &n_layers, &per_layer, &n_off_ex, &n_ctx) != 9) {
        c.error = "no counts";
        return;
    }
    const auto says = [&](const char * text) { return c.out.find(text) != std::string::npos; };
    const size_t names = c.out.find(':', at);
    const std::string draft_names = c.out.substr(names, c.out.find('\n', names) - names);
    c.note = string_format("experts of %d of %d layers in system memory", n_whole + n_part, n_layers);
    size_t card, room, bytes, bytes_fit, bytes_server;
    const size_t weights = c.out.rfind("\nWEIGHTS ");
    if (weights == std::string::npos || sscanf(c.out.c_str() + weights, "\nWEIGHTS card %zu MiB of %zu experts %zu for the fit %zu for the server %zu",
                &card, &room, &bytes, &bytes_fit, &bytes_server) != 5) {
        c.error = "no sizes";
        return;
    }
    c.note += string_format(", %zu MiB of weights on the card of %zu free", card, room);
    if (bytes != bytes_fit || bytes != bytes_server) {
        c.error += string_format(" the experts have %zu bytes, the fit counts %zu, the server %zu", bytes, bytes_fit, bytes_server);
    }
    if (const size_t p = c.args.find("-ncmoe "); p != std::string::npos || c.args.find("--cpu-moe") != std::string::npos) {
        // the first layers as asked for; a start whose arguments say so needs no word about the draft layer
        int n_want = 0;
        const int n_first = p != std::string::npos ? std::atoi(c.args.c_str() + p + 7) : INT_MAX;
        for (const int il : { 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37 }) {
            n_want += il < n_first;
        }
        if (n_whole != n_want || n_part != 0 || n_host != n_want*per_layer) {
            c.error += string_format(" %d whole and %d partial layers in system memory instead of %d", n_whole, n_part, n_want);
        }
        return;
    }
    if (card >= room) {
        c.error += " the weights are larger than the free memory";
    }
    // (1)
    if (n_draft == 0) {
        c.note += ", no drafter";
        if (!says("drafter auto-disabled") && !says("drafter OFF") && !says("auto-default skipped")) {
            c.error = "no draft layer and no word about it";
        }
    } else if (n_off > 0) {
        c.note += string_format(", %d of %d tensors of the draft layer off the card", n_off, n_draft);
        if (!says("own draft layer is in host RAM too") && !says("cold drafter experts")) {
            c.error = "the draft layer is not on the card and the start does not say why" + draft_names.substr(0, 200);
        }
    } else if (says("own draft layer is in host RAM too")) {
        c.error = "the start says that the draft layer is in host RAM, but it is on the card";
    }
    if (c.model.rfind("nano", 0) != 0 && says("its experts are large")) {
        c.error += " a small draft layer was moved as a large one";
    }
    // (2)
    const int ctx_preset = c.args.find("8qwen4") != std::string::npos ? 212992 : c.args.find("10qwen4") != std::string::npos ||
        c.args.find("12qwen4") != std::string::npos ? 262144 : 0;
    if (n_ctx < ctx_preset) {
        c.error += string_format(" context %d instead of %d", n_ctx, ctx_preset);
    }
    // (3)
    const int n_edge = says("MoE placement: partial: experts of ") ? 0 : 1;
    if (n_part > n_edge || n_host < n_whole*per_layer || n_host - n_whole*per_layer > n_part*(per_layer - 1)) {
        c.error += string_format(" %d expert tensors in system memory are not %d whole layers of %d", n_host, n_whole, per_layer);
    }
    int said = 0;
    int said_of = 0;
    if (const size_t p = c.out.rfind("MoE placement: partial: experts of "); p != std::string::npos &&
            sscanf(c.out.c_str() + p, "MoE placement: partial: experts of %d of %d layers", &said, &said_of) == 2 &&
            (said != n_whole + (n_off_ex > 0) || (said_of != n_layers && said_of != n_layers + 1))) { // the draft layer may be among them
        c.error += string_format(" the start says %d of %d layers, the loader put %d of %d there", said, said_of, n_whole + (n_off_ex > 0), n_layers);
    }
}

// several users without -c (common_fit_users_ctx_rule and _pick), on cards that are only arithmetic
static int test_users_ctx() {
    int failed = 0;
    const auto check = [&](bool ok, const std::string & what) {
        if (!ok) {
            fprintf(stderr, "users context: %s\n", what.c_str());
            failed++;
        }
    };
    common_fit_users_ctx_opt o;
    o.n_users = 4;
    check(common_fit_users_ctx_rule(o) == COMMON_FIT_USERS_CTX_CARD, "dense, 4 users: what the card holds");
    const auto as_before = [&](const std::function<void(common_fit_users_ctx_opt &)> & edit, const char * what) {
        for (const bool sparse : { false, true }) {
            common_fit_users_ctx_opt t = o;
            t.sparse_arch = sparse;
            edit(t);
            check(common_fit_users_ctx_rule(t) == COMMON_FIT_USERS_CTX_AS_BEFORE, std::string(what) + ": unchanged");
        }
    };
    as_before([](common_fit_users_ctx_opt & t) { t.n_users = 1; }, "one user");
    as_before([](common_fit_users_ctx_opt & t) { t.ctx_given = true; }, "-c given");
    as_before([](common_fit_users_ctx_opt & t) { t.enabled = false; }, "switch off");
    as_before([](common_fit_users_ctx_opt & t) { t.fit_on = false; }, "--fit off");
    as_before([](common_fit_users_ctx_opt & t) { t.kv_unified = true; }, "shared context");
    {
        common_fit_users_ctx_opt t = o;
        t.tier_chosen = true;
        check(common_fit_users_ctx_rule(t) == COMMON_FIT_USERS_CTX_AS_BEFORE, "dense with a chosen tier: unchanged");
        t.lsa_on = true;
        check(common_fit_users_ctx_rule(t) == COMMON_FIT_USERS_CTX_SPARSE, "LSA with a chosen tier: 262,144 a user");
    }
    for (const bool sparse : { false, true }) {
        common_fit_users_ctx_opt t = o;
        t.sparse_arch = sparse;
        t.lsa_on      = sparse;
        t.tier_chosen = t.tier_off = true;
        check(common_fit_users_ctx_rule(t) == (sparse ? COMMON_FIT_USERS_CTX_CARD : COMMON_FIT_USERS_CTX_AS_BEFORE), "tier off: no sparse rule");
    }
    check(common_fit_kv_tier_off(2, "") && common_fit_kv_tier_off(-1, "0") && common_fit_kv_tier_off(-1, "Off") &&
            !common_fit_kv_tier_off(1, "0") && !common_fit_kv_tier_off(-1, "") && !common_fit_kv_tier_off(-1, "on"), "tier off by flag or env");
    const auto least = [](int mib, uint32_t train, uint32_t fit_ctx, uint32_t users) {
        return common_fit_users_ctx_least(COMMON_FIT_USERS_CTX_CARD, size_t(mib), train, fit_ctx, users);
    };
    check(least(24576, 1048576, 4096, 4) == 32768 && least(16384, 1048576, 4096, 2) == 32768 &&
            least(12288, 1048576, 4096, 4) == 250880 && least(8192, 1048576, 4096, 4) == 204800 &&
            least(24576, 1048576, 65536, 4) == 262144 && least(24576, 8192, 4096, 4) == 8192,
            "the least context: 32,768 on a large card, the floor of a small one, --fit-ctx, the training context");
    {
        // 24 GB that holds 226,304 tokens: they all stay on the card
        uint32_t got = 0;
        bool whole = false;
        const bool stands = common_fit_users_ctx_pick(COMMON_FIT_USERS_CTX_CARD, 4, 1048576, least(24576, 1048576, 4096, 4), 1048576,
                [&](uint32_t n, bool w) -> uint32_t {
            whole = w;
            got   = n == 0 ? 226304 : w && n > 226304 ? 0 : n;
            return got;
        });
        check(stands && whole && got == 226304, string_format("24 GB holding 226304: got %u%s", got, whole ? "" : " with the tier"));
    }
    // sparse, experts that a default drafter needs on the card: 262,144 a user refused, then 131,072
    for (const uint32_t most : { 524288u, 0u }) {
        std::vector<uint32_t> asked;
        const bool stands = common_fit_users_ctx_pick(COMMON_FIT_USERS_CTX_SPARSE, 4, 1048576, 0, 335872,
                [&](uint32_t n, bool) -> uint32_t {
            asked.push_back(n);
            return n <= most ? n : 0;
        }, true);
        check(stands == (most > 0) && asked == std::vector<uint32_t>({ 1048576, 524288 }), string_format("sparse refusal, %zu contexts asked", asked.size()));
    }
    {
        uint32_t asked = 0;
        const uint32_t floor = common_fit_users_ctx_least(COMMON_FIT_USERS_CTX_SPARSE, 24576, 1048576, 524288, 2);
        common_fit_users_ctx_pick(COMMON_FIT_USERS_CTX_SPARSE, 2, 1048576, floor, 2097152, [&](uint32_t n, bool) -> uint32_t { return asked = n; });
        check(asked == 1048576, string_format("--fit-ctx 524288 a user wins, %u asked", asked));
    }
    check(common_fit_lsa_on("key", true) && common_fit_lsa_on("quest", false), "LSA on");
    check(!common_fit_lsa_on("key", false) && !common_fit_lsa_on("", true) && !common_fit_lsa_on("off", true), "LSA off");
    check(common_fit_sparse_arch(2048, 4, true) && common_fit_sparse_arch(0, 0, true) && !common_fit_sparse_arch(0, 0, false), "sparse by shape");

    // a card: the whole cache takes `cell` MiB a 1,024 tokens of `room` MiB; `moves` = its own fit moves weights before context
    for (const int gb : { 8, 12, 24 }) {
        for (const uint32_t users : { 2u, 3u, 4u }) {
            for (const uint32_t train : { 131072u, 1048576u }) {
                for (const bool sparse : { false, true }) {
                    for (const int per_gb : { 30000, 9000 }) for (const bool moves : { false, true }) {
                        const std::string what = string_format("%d GB (%d a GB), %u users, training %u, %s%s", gb, per_gb, users, train,
                                sparse ? "sparse" : "dense", moves ? ", fit moves weights" : "");
                        const uint32_t step  = 256u*users;
                        const auto kind = sparse ? COMMON_FIT_USERS_CTX_SPARSE : COMMON_FIT_USERS_CTX_CARD;
                        const uint32_t floor = common_fit_users_ctx_least(kind, size_t(gb)*1024, train, 4096, users);
                        const uint32_t now   = users*std::min(train, 1048576u)/step*step; // the first fit: tier on
                        const uint32_t holds = uint32_t(gb)*per_gb/step*step;              // all cells on the card up to here
                        uint32_t last = 0;
                        bool last_whole = false;
                        const auto fit = [&](uint32_t n, bool whole) -> uint32_t {
                            last_whole = whole;
                            if (n == 0) {
                                last = moves ? 0 : std::min(now, holds);
                            } else {
                                last = whole && n > holds ? 0 : n;
                            }
                            return last;
                        };
                        const bool stands = common_fit_users_ctx_pick(kind, users, train, floor, now, fit);
                        const uint32_t got = stands ? last : now;
                        if (sparse) {
                            const uint32_t slot = std::min(train, 262144u)/256*256;
                            check(got == slot*users && !(stands && last_whole), what + string_format(": %u in all, %u a user expected", got, slot));
                        } else if (now <= floor) {
                            check(!stands, what + ": at the floor nothing changes");
                        } else if (floor > holds) {
                            check(stands && got == floor && !last_whole, what + string_format(": the floor %u with the tier, got %u", floor, got));
                        } else {
                            const uint32_t most = std::min(now, holds);
                            check(stands && last_whole && got <= most && got >= floor && got + (now - floor)/8 + step >= most,
                                    what + string_format(": got %u, the card holds %u (floor %u)", got, most, floor));
                        }
                    }
                }
            }
        }
    }
    return failed;
}

int main(int argc, char ** argv) {
    // The CUDA library of a build with it must not find a card, this test brings its own
    setenv("CUDA_VISIBLE_DEVICES", "", 1);
    if (argc > 3 && !strcmp(argv[1], "--start")) {
        return run_start(argc - 2, argv + 2);
    }
    if (test_users_ctx() != 0) {
        return 1;
    }
    const bool all = argc > 1 && !strcmp(argv[1], "--all");
    const bool only_write = argc > 2 && !strcmp(argv[1], "--write");
    const std::string dir = only_write ? argv[2] : (std::filesystem::temp_directory_path() / ("test-fit-placement-" + std::to_string(getpid()))).string();
    std::filesystem::create_directories(dir);
    write_model(qwen4_small, dir + "/qwen4-small.gguf");
    write_model(qwen4_24gb,  dir + "/qwen4-24gb.gguf");
    write_model(qwen4_small, dir + "/qwen4-q4k.gguf", GGML_TYPE_Q4_K);
    // the same, trained for 262,144 tokens: hardly above the class of a 12 GB card
    std::string trained_256k = qwen4_small;
    const std::string trained_1m = "context_length u32 1048576";
    trained_256k.replace(trained_256k.find(trained_1m), trained_1m.size(), "context_length u32 262144");
    write_model(trained_256k.c_str(), dir + "/qwen4-256k.gguf", GGML_TYPE_Q4_K);
    write_model(qwen4_ngram, dir + "/ngram.gguf");
    write_model(nano,        dir + "/nano.gguf");
    write_model(nano_tiers().c_str(), dir + "/nano-tiers.gguf");
    write_model(qwen25_7b,   dir + "/dense.gguf");
    // the Qwen4 file with its n-gram table in it: with LLAMA_ARCH_BYNAME=0 it is an unlisted architecture with a draft layer
    std::string qwen4_one = qwen4_24gb;
    const std::string ngram_spec = qwen4_ngram;
    for (const char * key : { "K qwen4exp.ple.", "K qwen4exp.embedding_length_per_layer_input", "T per_layer_token_embd" }) {
        for (size_t at = ngram_spec.find(key); at != std::string::npos; at = ngram_spec.find(key, at + 1)) {
            const std::string line = ngram_spec.substr(at, ngram_spec.find('\n', at) + 1 - at);
            if (qwen4_one.find(line) == std::string::npos) {
                qwen4_one += line;
            }
        }
    }
    write_model(qwen4_one.c_str(), dir + "/day0.gguf");
    if (only_write) {
        return 0;
    }

    std::vector<test_case> cases;
    const auto add = [&](const std::string & model, int gb, int used, const std::string & args, const std::string & env = "") {
        cases.push_back({ model, gb*1024, used, args, env, string_format("%-11s %2d GB %4d MiB used %s%s%s", model.c_str(), gb, used, args.c_str(), env.empty() ? "" : " ", env.c_str()), "", "", "" });
    };
    const int screen = 700; // MiB in use on a card with a screen
    const std::string mtp = " --spec-type draft-mtp-adaptive"; // the drafter that a start leaves out by itself on up to 12 GB
    if (!all) {
        add("qwen4-small",  8, 0,      "--preset 8qwen4" + mtp);
        add("qwen4-small",  8, screen, "--preset 8qwen4" + mtp);
        add("qwen4-small",  8, 0,      "--preset 8qwen4");
        add("qwen4-small",  8, 3700,   "--preset 8qwen4" + mtp); // room for the draft layer and hardly any expert cache: it stays on the card
        add("qwen4-small",  8, 4000,   "--preset 8qwen4" + mtp); // no room: the default context is kept, the start says where the draft layer is
        add("qwen4-small",  8, 0,      "--preset 8qwen4" + mtp, "LLAMA_FIT_PROBE_CACHE=1"); // the main model measured once, a drafter after it
        add("qwen4-small", 10, screen, "--preset 10qwen4" + mtp);
        add("qwen4-small", 12, 0,      "--preset 12qwen4" + mtp);
        add("qwen4-24gb",  16, screen, "--preset 16qwen4" + mtp);
        add("qwen4-q4k",   12, 0,      "-np 1" + mtp);
        add("qwen4-24gb",  24, 0,      "-np 1");
        add("qwen4-24gb",  24, screen, "-np 4" + mtp);
        add("nano",         8, 0,      "-np 4" + mtp); // layer by layer
        add("nano",        16, 0,      "-np 1" + mtp);
        add("nano",        16, 0,      "-np 1" + mtp, "LLAMA_MTP_KEEP_GPU=1");
        add("nano",        24, screen, "-np 1");
        add("nano",        24, 0,      "-np 4" + mtp);
        add("nano-tiers",   8, 0,      "-np 4" + mtp);
        add("nano-tiers",  16, 0,      "-np 1" + mtp);
        add("nano-tiers",  24, 0,      "-np 1");
        add("nano-tiers",  24, screen, "-np 1");
        add("nano-tiers",  24, 0,      "-np 4" + mtp);
        add("nano-tiers",  24, 0,      "-np 1 -ncmoe 20");
        add("nano-tiers",  24, 0,      "-np 1 --cpu-moe");
    }
    const auto cache = [&](const std::string & kind, int ctx, const std::string & model, int gb, int used, const std::string & args, const std::string & env = "") {
        add(model, gb, used, args + " -lv 4", env);
        cases.back().kind = kind;
        cases.back().ctx  = ctx;
    };
    if (!all) {
        cache("shorter", 250112, "qwen4-q4k",  12,    0, "-np 1");
        cache("shorter", 262144, "qwen4-q4k",  16,    0, "-np 1");
        cache("shorter", 250112, "qwen4-256k", 12,    0, "-np 1");
        cache("first",        0, "qwen4-256k", 12, 5400, "-np 1"); // no room for the cache at the shorter context
        cache("same",         0, "dense",       8,    0, "-np 1");
        cache("same",         0, "dense",      24,    0, "-np 1"); // fits whole
        cache("same",         0, "nano",       24,    0, "-np 1");
        cache("same",         0, "qwen4-q4k",  24,    0, "-np 1");
        cache("same",         0, "qwen4-q4k",  24,    0, "-np 4");
        cache("same",         0, "qwen4-q4k",  12,    0, "-np 1 -c 65536");
        cache("cpu-moe",      0, "qwen4-q4k",  12,    0, "-np 4 --cpu-moe");
        cache("cpu-moe",      0, "qwen4-q4k",  12,    0, "-np 1 --cpu-moe");
        cache("users",        0, "qwen4-q4k",  12,    0, "-np 2");
        cache("env",          0, "qwen4-q4k",  12,    0, "-np 1", "LLAMA_MOE_ARENA=off");
        cache("env",          0, "qwen4-q4k",  12,    0, "-np 4", "LLAMA_ELASTIC_KV_MU_PCT=70");
    }
    const std::string day0 = "LLAMA_ARCH_BYNAME=0";
    for (const int used : { 0, 2000 }) {
        add("day0", 24, used, "-np 1 -lv 4", day0);
    }
    add("day0", 24, 0, "-np 1 -lv 4 -c 8192", day0);
    add("day0", 24, 0, "-np 1 -lv 4 -ngl 999", day0);
    for (const int used : { 0, 1000, 2000, 3000 }) { // near the edge of the card with an asked context
        add("day0", 24, used, "-np 1 -lv 4 -c 131072", day0);
    }
    for (const char * a : { "-sm tensor", "-ngl 10", "--cpu-moe", "-ot blk.1.ffn=CPU", "--mmproj none.gguf", "--fit off -c 8192" }) {
        add("day0", 24, 0, std::string("-np 1 -lv 4 ") + a, day0);
    }
    add("day0", 24, 0, "-np 1 -lv 4", day0 + " LLAMA_ARCH_DEFAULTS=0");
    for (int used = 0; used <= 3000; used += all ? 100 : 500) {
        for (const char * keep : { "1", "2", "3" }) {
            add("dense", 8, used, "-np 1 -lv 4", std::string("LLAMA_FIT_KEEP_CTX=") + keep);
            if (all) {
                add("dense", 8, used, "-np 4 -lv 4",           std::string("LLAMA_FIT_KEEP_CTX=") + keep);
                add("dense", 8, used, "-np 1 -ctk q8_0 -ctv q8_0 -lv 4", std::string("LLAMA_FIT_KEEP_CTX=") + keep);
            }
        }
    }
    for (const int used : { 0, screen }) {
        for (const char * model : { "qwen4-small", "qwen4-24gb", "qwen4-q4k", "nano", "nano-tiers" }) {
            for (const int gb : { 8, 10, 12, 16, 24 }) {
                if (!all) {
                    continue;
                }
                for (const auto & spec : { std::string(), mtp }) {
                    for (const char * np : { "-np 1", "-np 4" }) {
                        add(model, gb, used, np + spec);
                    }
                    if (strncmp(model, "nano", 4) != 0 && gb < 24) { // no card preset for the others
                        add(model, gb, used, "--preset " + std::to_string(gb) + "qwen4" + spec);
                    }
                }
            }
        }
    }
    std::atomic<size_t> next{0};
    std::mutex print;
    int n_fail = 0;
    std::vector<std::thread> workers;
    const size_t n_workers = std::max(1u, std::min(8u, std::thread::hardware_concurrency()/2));
    const std::string self = std::filesystem::read_symlink("/proc/self/exe").string();
    for (size_t w = 0; w < n_workers; w++) {
        workers.emplace_back([&] {
            for (size_t i; (i = next++) < cases.size(); ) {
                auto & c = cases[i];
                const std::string start = " '" + self + "' --start " + std::to_string(c.total_mib) + " " + std::to_string(c.used_mib) + " -m '" + dir + "/" + c.model + ".gguf'" +
                        (c.model.rfind("nano", 0) == 0 || c.model.rfind("day0", 0) == 0 || c.model == "dense" ? "" : " --ple '" + dir + "/ngram.gguf'") + " " + c.args + " 2>&1";
                if (!c.kind.empty()) {
                    c.out = run(c.env + start);
                    check_cache_ctx(c, run("LLAMA_FIT_CACHE_CTX=0 " + c.env + start));
                } else if (c.model.rfind("day0", 0) == 0) {
                    const bool may = c.env == "LLAMA_ARCH_BYNAME=0" && (c.args == "-np 1 -lv 4" || c.args == "-np 1 -lv 4 -ngl 999" || c.args == "-np 1 -lv 4 -c 131072");
                    const bool must = c.env == "LLAMA_ARCH_BYNAME=0" && c.args == "-np 1 -lv 4 -c 8192";
                    const std::string ref = run(c.env + start + " --spec-type none");
                    c.out = run(c.env + start);
                    check_day0(c, ref, must, !may && !must);
                } else if (c.model == "dense") {
                    c.out = run("LLAMA_FIT_KEEP_CTX=0" + start);
                    check_dense(c, run(c.env + start), c.env.back() - '0');
                } else {
                    c.out = run(c.env + start);
                    check(c);
                }
                std::lock_guard<std::mutex> lock(print);
                n_fail += !c.error.empty();
                printf("%s %s: %s%s%s\n", c.error.empty() ? "ok  " : "FAIL", c.name.c_str(), c.note.c_str(), c.error.empty() || c.note.empty() ? "" : "; ", c.error.c_str());
                if (c.note.empty()) { // no model: the end of its log
                    printf("%s\n", c.out.substr(c.out.size() > 1500 ? c.out.size() - 1500 : 0).c_str());
                }
                fflush(stdout);
                c.out.clear();
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
    std::filesystem::remove_all(dir);
    printf("test-fit-placement: %zu starts, %d failed\n", cases.size(), n_fail);
    return n_fail > 0;
}
#endif
