// A GGUF saved by an older version can hold <arch>.pooling_type = -1 (as u32), "not set". It loads and gives the same logits
// as the same file without the key, also with a value that does not exist; a warning names the key.
//   test-pooling-unset -m <model.gguf>
#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static std::string g_log;

static void log_cb(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        g_log += text;
    }
}

struct result {
    bool               ok = false;
    int                pooling = -2;
    std::string        unfit;
    std::vector<float> logits;
};

static result run(const std::string & path) {
    result r;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return r;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 64;
    cp.n_batch   = 16;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<llama_token> tokens;
        for (int i = 0; i < 12; i++) {
            tokens.push_back((i*7 + 3) % n_vocab);
        }
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) == 0) {
            const float * l = llama_get_logits_ith(ctx, -1);
            r.logits.assign(l, l + n_vocab);
            r.pooling = (int) llama_pooling_type(ctx);
            r.unfit   = common_sjkvarn_unfit_reason(path);
            r.ok      = true;
        }
        llama_free(ctx);
    }
    llama_model_free(model);
    return r;
}

int main(int argc, char ** argv) {
    std::string src;
    for (int i = 1; i + 1 < argc; i++) {
        if (std::string(argv[i]) == "-m") {
            src = argv[i + 1];
        }
    }
    ggml_context *     data = nullptr;
    gguf_init_params   ip   = { /*.no_alloc =*/ false, /*.ctx =*/ &data };
    gguf_context *     in   = src.empty() ? nullptr : gguf_init_from_file(src.c_str(), ip);
    if (!in) {
        fprintf(stderr, "usage: %s -m <model.gguf>\n", argv[0]);
        return 2;
    }
    gguf_context * g = gguf_init_empty(); // the copy that is changed and written
    gguf_set_kv(g, in);
    for (ggml_tensor * t = ggml_get_first_tensor(data); t; t = ggml_get_next_tensor(data, t)) {
        if (gguf_find_tensor(in, t->name) >= 0) { // not the one that holds the data of all
            gguf_add_tensor(g, t);
        }
    }
    gguf_free(in);
    llama_backend_init();
    llama_log_set(log_cb, nullptr);

    const std::string arch = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
    const std::string keys[] = { arch + ".pooling_type", arch + ".classifier.pooling_type" };
    const auto dir = std::filesystem::temp_directory_path() / ("test-pooling-unset-" + std::to_string(ggml_time_us()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "m.gguf").string();

    int bad = 0;
    auto check = [&](bool ok, const char * what) {
        printf("%-60s %s\n", what, ok ? "ok" : "FAIL");
        bad += !ok;
    };

    for (const auto & k : keys) {
        gguf_remove_key(g, k.c_str());
    }
    gguf_write_to_file(g, path.c_str(), false);
    const result ref = run(path);
    check(ref.ok, "without the key: loads and decodes");
    check(g_log.find("pooling type") == std::string::npos, "without the key: no warning");

    for (const uint32_t v : { UINT32_MAX, 7u }) {
        for (const auto & k : keys) {
            gguf_set_val_u32(g, k.c_str(), v);
        }
        gguf_write_to_file(g, path.c_str(), false);
        g_log.clear();
        const result r = run(path);
        printf("value %d:\n", (int) v);
        check(r.ok, "  loads and decodes");
        check(r.pooling == ref.pooling, "  same pooling as without the key");
        check(r.unfit == ref.unfit, "  same KV cache default as without the key");
        check(ref.ok && r.logits.size() == ref.logits.size() &&
              memcmp(r.logits.data(), ref.logits.data(), ref.logits.size()*sizeof(float)) == 0, "  same logits as without the key");
        if (v == UINT32_MAX) {
            check(g_log.find(keys[0]) != std::string::npos, "  a warning names the key");
        }
    }

    // a value that exists is still used
    gguf_remove_key(g, keys[1].c_str());
    gguf_set_val_u32(g, keys[0].c_str(), LLAMA_POOLING_TYPE_NONE);
    gguf_write_to_file(g, path.c_str(), false);
    g_log.clear();
    check(run(path).ok && g_log.find("pooling type") == std::string::npos, "value 0: loads, no warning");
    check(common_sjkvarn_unfit_reason(path) == "not a text generation model", "value 0: counts as an embedding model as before");

    // an architecture without model code is refused by name
    gguf_set_val_str(g, "general.architecture", "ergo");
    gguf_write_to_file(g, path.c_str(), false);
    g_log.clear();
    check(!run(path).ok && g_log.find("unsupported model architecture: 'ergo'") != std::string::npos, "ergo: refused by name");

    std::filesystem::remove_all(dir);
    gguf_free(g);
    ggml_free(data);
    llama_backend_free();
    return bad ? 1 : 0;
}
