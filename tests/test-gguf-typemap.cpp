// [TYPEMAP] on-disk type IDs that upstream llama.cpp assigns differently are read with upstream's meaning in unstamped
// files, and with this build's meaning in files stamped general.ggml_type_space = "llamampere-1". Crafts tiny GGUFs by
// hand (an upstream F8_E4M3 file uses ID 43, which here is the KV-cache-only TURBO2_0). No GPU needed.
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string g_log;
static void capture(enum ggml_log_level, const char * text, void *) { g_log += text; }

static int checks = 0;
static void require(bool ok, const char * what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL %s\nlog: %s\n", what, g_log.c_str()); std::exit(1); }
}

template <typename T> static void put(std::vector<uint8_t> & b, T v) {
    const uint8_t * p = (const uint8_t *) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

static void put_str(std::vector<uint8_t> & b, const char * s) {
    put<uint64_t>(b, strlen(s));
    b.insert(b.end(), s, s + strlen(s));
}

struct fixture_tensor {
    const char * name;
    int          type;   // raw on-disk ID
    int64_t      ne0;
    int64_t      ne1;
    size_t       nbytes; // payload written for this tensor (padded to 32 in the file)
};

static std::string write_fixture(const char * dir, const char * fname, const char * type_space, const std::vector<fixture_tensor> & ts,
                                 const char * arch = nullptr) {
    std::vector<uint8_t> b = {'G', 'G', 'U', 'F'};
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, (type_space ? 1 : 0) + (arch ? 2 : 0));
    if (arch) {
        put_str(b, "general.architecture");
        put<uint32_t>(b, GGUF_TYPE_STRING);
        put_str(b, arch);
        put_str(b, "general.file_type"); // upstream PRQ2
        put<uint32_t>(b, GGUF_TYPE_UINT32);
        put<uint32_t>(b, 43);
    }
    if (type_space) {
        put_str(b, GGUF_KEY_GENERAL_TYPE_SPACE);
        put<uint32_t>(b, GGUF_TYPE_STRING);
        put_str(b, type_space);
    }
    uint64_t off = 0;
    for (const auto & t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, 2);
        put<uint64_t>(b, (uint64_t) t.ne0);
        put<uint64_t>(b, (uint64_t) t.ne1);
        put<uint32_t>(b, (uint32_t) t.type);
        put<uint64_t>(b, off);
        off += (t.nbytes + 31) / 32 * 32;
    }
    while (b.size() % 32) { b.push_back(0); }
    b.resize(b.size() + off, 0);
    const std::string path = std::string(dir) + "/" + fname;
    FILE * f = std::fopen(path.c_str(), "wb");
    require(f != nullptr, "open fixture");
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    return path;
}

static gguf_context * load(const std::string & path) {
    g_log.clear();
    gguf_init_params p = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    return gguf_init_from_file(path.c_str(), p);
}

// [TYPEMAP] NVIDIA PRQ: on-disk 44..49 in an unstamped file, local 160..165
static void test_prq(const char * dir) {
    const struct { int disk; ggml_type prq; size_t bytes; } tab[] = {
        { 44, GGML_TYPE_PRQ2,     33 }, { 45, GGML_TYPE_PRQ2_G32, 36 }, { 46, GGML_TYPE_PRQ2_G16, 40 },
        { 47, GGML_TYPE_PRQ1,     17 }, { 48, GGML_TYPE_PRQ3,     49 }, { 49, GGML_TYPE_PRQ3_G16, 56 },
    };
    const int64_t ne0 = 256, ne1 = 4;
    const fixture_tensor f32 = { "b.weight", GGML_TYPE_F32, ne0, ne1, (size_t) (ne0 * ne1) * 4 };
    for (const auto & e : tab) {
        const ggml_type ours = (ggml_type) e.disk;
        require(ggml_blck_size(e.prq) == 128 && ggml_type_size(e.prq) == e.bytes && ggml_is_quantized(e.prq), "PRQ traits");
        const auto * tr = ggml_get_type_traits(e.prq);
        require(tr->to_float == nullptr && tr->from_float_ref == nullptr, "PRQ has no conversions");

        const fixture_tensor up   = { "a.weight", e.disk, ne0, ne1, ggml_row_size(e.prq, ne0) * ne1 };
        const fixture_tensor self = { "a.weight", e.disk, ne0, ne1, ggml_row_size(ours, ne0) * ne1 };
        // PRQ tensor followed by another one, and as the last tensor of the file
        for (int last = 0; last < 2; ++last) {
            auto * ctx = load(write_fixture(dir, "typemap-prq.gguf", nullptr, last ? std::vector<fixture_tensor>{ f32, up } : std::vector<fixture_tensor>{ up, f32 }));
            require(ctx != nullptr, "unstamped PRQ file loads");
            require(gguf_get_tensor_type(ctx, last) == e.prq, "unstamped ID read as PRQ");
            require(gguf_get_n_type_remapped(ctx) == 1, "PRQ tensor counted as remapped");
            gguf_free(ctx);
        }
        // stamped as ours: the same ID keeps our meaning
        {
            auto * ctx = load(write_fixture(dir, "typemap-prq-local.gguf", GGUF_TYPE_SPACE_LOCAL, { self, f32 }));
            require(ctx != nullptr && gguf_get_tensor_type(ctx, 0) == ours, "stamped ID keeps our type");
            require(gguf_get_n_type_remapped(ctx) == 0, "no remap in a stamped file");
            gguf_free(ctx);
        }
        // our unstamped (old) weight files stay ours, also when that tensor is the last one
        if (e.disk != 44 && e.disk != 47) {
            for (int last = 0; last < 2; ++last) {
                auto * ctx = load(write_fixture(dir, "typemap-prq-old.gguf", nullptr, last ? std::vector<fixture_tensor>{ f32, self } : std::vector<fixture_tensor>{ self, f32 }));
                require(ctx != nullptr && gguf_get_tensor_type(ctx, last) == ours, "unstamped file of ours keeps our type");
                gguf_free(ctx);
            }
        }
        // padded sizes at the default alignment (32) can tie only for TQ3_1S / PRQ2_G32 at 128 weights
        if (e.disk != 44 && e.disk != 47) {
            const int64_t step = ggml_blck_size(ours) > 128 ? ggml_blck_size(ours) : 128;
            for (int64_t n = step; n <= 128 * 4096; n += step) {
                const bool tie = GGML_PAD(ggml_row_size(ours, n), 32) == GGML_PAD(ggml_row_size(e.prq, n), 32);
                if (tie != (e.disk == 45 && n == 128)) { require(false, "unexpected size tie"); }
            }
        }
    }
    // the ambiguous case: one 128-weight tensor, ID 45, 64 bytes under both readings
    for (int last = 0; last < 2; ++last) {
        const fixture_tensor t = { "a.weight", 45, 128, 1, 64 };
        auto * ctx = load(write_fixture(dir, "typemap-prq-tie.gguf", nullptr, last ? std::vector<fixture_tensor>{ f32, t } : std::vector<fixture_tensor>{ t, f32 }));
        require(ctx == nullptr, "128-weight ID 45 tensor is refused");
        require(g_log.find("fit both") != std::string::npos && g_log.find("PRQ2_G32") != std::string::npos && g_log.find("tq3_1s") != std::string::npos,
                "refusal names both readings");
    }
    // the model loader stops with one clear line
    for (const auto & e : tab) {
        const auto path = write_fixture(dir, "typemap-prq-model.gguf", nullptr,
            { { "a.weight", e.disk, ne0, ne1, ggml_row_size(e.prq, ne0) * ne1 }, f32 }, "llama");
        g_log.clear();
        llama_log_set(capture, nullptr);
        llama_model * model = llama_model_load_from_file(path.c_str(), llama_model_default_params());
        require(model == nullptr, "PRQ model is not loaded");
        std::string name = ggml_type_name(e.prq);
        for (char & c : name) { c = (char) std::toupper((unsigned char) c); }
        require(g_log.find("this file uses NVIDIA PRQ weights (" + name + "), which this build cannot run yet") != std::string::npos,
                "loader names PRQ");
    }
}

int main() {
    ggml_log_set(capture, nullptr);
    const char * dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp";

    const int64_t ne0 = 256, ne1 = 4; // a multiple of every block size used here (TURBO2_0: 128, TQ3_1S)
    const size_t f8_bytes  = (size_t) (ne0 * ne1);                            // F8_E4M3: 1 byte per weight
    const size_t f32_bytes = (size_t) (ne0 * ne1) * 4;
    const size_t t2_bytes  = ggml_row_size(GGML_TYPE_TURBO2_0, ne0) * ne1;    // local meaning of 43
    require(t2_bytes != f8_bytes, "fixture sizes must tell the two readings of 43 apart");

    // 1. upstream F8 file (unstamped, type 43, F8-sized, followed by another tensor so the span is known)
    {
        auto * ctx = load(write_fixture(dir, "typemap-up-f8.gguf", nullptr, {
            { "a.weight", 43, ne0, ne1, f8_bytes }, { "b.weight", GGML_TYPE_F32, ne0, ne1, f32_bytes } }));
        require(ctx != nullptr, "upstream F8 file loads");
        require(gguf_get_tensor_type(ctx, 0) == GGML_TYPE_F8_E4M3, "type 43 read as local F8_E4M3");
        require(gguf_get_tensor_type(ctx, 1) == GGML_TYPE_F32, "other tensors untouched");
        require(gguf_get_n_type_remapped(ctx) == 1, "one tensor remapped");
        require(gguf_get_tensor_size(ctx, 0) == f8_bytes, "remapped tensor size is the F8 size");
        require(g_log.find("read as upstream F8_E4M3") != std::string::npos, "remap is logged");
        gguf_free(ctx);
    }
    // 2. upstream F8 file whose type-43 tensor is the last one (span unknown): runtime-only local meaning -> upstream
    {
        auto * ctx = load(write_fixture(dir, "typemap-up-f8-last.gguf", nullptr, {
            { "b.weight", GGML_TYPE_F32, ne0, ne1, f32_bytes }, { "a.weight", 43, ne0, ne1, f8_bytes } }));
        require(ctx != nullptr, "upstream F8 file (43 last) loads");
        require(gguf_get_tensor_type(ctx, 1) == GGML_TYPE_F8_E4M3, "last tensor read as F8_E4M3");
        gguf_free(ctx);
    }
    // 3. unstamped type-43 tensor whose size is not F8: refused with both readings named
    {
        auto * ctx = load(write_fixture(dir, "typemap-up-bad.gguf", nullptr, {
            { "a.weight", 43, ne0, ne1, t2_bytes }, { "b.weight", GGML_TYPE_F32, ne0, ne1, f32_bytes } }));
        require(ctx == nullptr, "unstamped 43 with a non-F8 size is refused");
        require(g_log.find("cannot be read safely") != std::string::npos, "refusal explains the clash");
        require(g_log.find("F8_E4M3") != std::string::npos && g_log.find("turbo2") != std::string::npos, "refusal names both readings");
    }
    // 4. stamped file: IDs keep this build's meaning (43 = TURBO2_0), no remap
    {
        auto * ctx = load(write_fixture(dir, "typemap-local.gguf", GGUF_TYPE_SPACE_LOCAL, {
            { "a.weight", 43, ne0, ne1, t2_bytes }, { "b.weight", GGML_TYPE_F32, ne0, ne1, f32_bytes } }));
        require(ctx != nullptr, "stamped file loads");
        require(gguf_get_tensor_type(ctx, 0) == GGML_TYPE_TURBO2_0, "stamped 43 stays TURBO2_0");
        require(gguf_get_n_type_remapped(ctx) == 0, "no remap in a stamped file");
        gguf_free(ctx);
    }
    // 5. our weight IDs outside the table (TQ3_1S = 45) and plain types load unchanged without a stamp
    {
        const size_t tq_bytes = ggml_row_size(GGML_TYPE_TQ3_1S, ne0) * ne1;
        auto * ctx = load(write_fixture(dir, "typemap-ours-unstamped.gguf", nullptr, {
            { "a.weight", GGML_TYPE_TQ3_1S, ne0, ne1, tq_bytes }, { "b.weight", GGML_TYPE_Q8_0, ne0, ne1, ggml_row_size(GGML_TYPE_Q8_0, ne0) * ne1 } }));
        require(ctx != nullptr, "unstamped TQ3_1S file loads");
        require(gguf_get_tensor_type(ctx, 0) == GGML_TYPE_TQ3_1S && gguf_get_tensor_type(ctx, 1) == GGML_TYPE_Q8_0, "types unchanged");
        require(gguf_get_n_type_remapped(ctx) == 0, "nothing remapped");
        gguf_free(ctx);
    }
    // 6. a writer that adds a tensor with an ID in 43..60 stamps the file; plain types do not
    {
        gguf_context * w = gguf_init_empty();
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * gctx = ggml_init(ip);
        ggml_tensor * t1 = ggml_new_tensor_2d(gctx, GGML_TYPE_Q8_0, ne0, ne1);
        ggml_set_name(t1, "q.weight");
        gguf_add_tensor(w, t1);
        require(gguf_find_key(w, GGUF_KEY_GENERAL_TYPE_SPACE) < 0, "plain type does not stamp");
        ggml_tensor * t2 = ggml_new_tensor_2d(gctx, GGML_TYPE_F8_E4M3, ne0, ne1);
        ggml_set_name(t2, "f.weight");
        gguf_add_tensor(w, t2);
        const int64_t k = gguf_find_key(w, GGUF_KEY_GENERAL_TYPE_SPACE);
        require(k >= 0 && std::strcmp(gguf_get_val_str(w, k), GGUF_TYPE_SPACE_LOCAL) == 0, "F8_E4M3 (60) stamps the file");
        gguf_set_tensor_type(w, "q.weight", GGML_TYPE_TQ4_1S);
        require(gguf_get_n_kv(w) == 1, "retyping keeps one stamp");
        gguf_free(w);
        ggml_free(gctx);
    }

    // 7. llama-quantize flow: the output header is sized before tensors are retyped, so a pre-stamped context must not
    //    grow when a tensor is retyped into 43..60 (an unstamped one would, and the header would overwrite tensor data)
    {
        gguf_context * w = gguf_init_empty();
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * gctx = ggml_init(ip);
        ggml_tensor * t1 = ggml_new_tensor_2d(gctx, GGML_TYPE_BF16, ne0, ne1);
        ggml_set_name(t1, "q.weight");
        gguf_set_val_str(w, GGUF_KEY_GENERAL_TYPE_SPACE, GGUF_TYPE_SPACE_LOCAL);
        gguf_add_tensor(w, t1);
        const size_t meta_before = gguf_get_meta_size(w);
        gguf_set_tensor_type(w, "q.weight", GGML_TYPE_Q8_CR);
        require(gguf_get_meta_size(w) == meta_before, "pre-stamped header does not grow on a retype into 43..60");
        gguf_free(w);
        ggml_free(gctx);
    }

    test_prq(dir);

    std::printf("test-gguf-typemap: %d checks OK\n", checks);
    return 0;
}
