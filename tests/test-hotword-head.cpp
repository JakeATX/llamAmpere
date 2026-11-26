// HOTWORD-ROWS CPU smoke (registered by tools/hotword-head/CMakeLists.txt):
//   test-hotword-head <test-llama-archs> <llama-hotword-head> <work dir>
// 1. test-llama-archs writes a random qwen35 model (the arch whose trunk head carries build_head_hotword).
// 2. llama-hotword-head builds a frequency side file (K=16) from a skewed token stream, and a --random control.
// 3. Logits with LLAMA_HEAD_HOTWORD unset / =0 / set: unset and =0 must be bit-identical; with the side file, every
//    non-hot logit must be bit-identical and the hot logits must change (Q8_0 rows) but stay close to the file head.
// 4. The memory-fit path: common_fit_apply with the flag set, and the fit's own dry run (no_alloc model + context +
//    llama_get_memory_breakdown) must count exactly the side file's tensors more than without the flag.

#include "llama.h"
#include "common.h"
#include "llama-ext.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

static void set_hot(const char * path) {
    if (path) {
        setenv("LLAMA_HEAD_HOTWORD", path, 1);
    } else {
        unsetenv("LLAMA_HEAD_HOTWORD");
    }
}

static std::vector<float> logits_of(const std::string & model_path, const std::vector<llama_token> & toks, int32_t & n_vocab) {
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(model, "model load failed");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "context failed");
    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    b.n_tokens = (int32_t) toks.size();
    CHECK(llama_decode(ctx, b) == 0, "decode failed");
    std::vector<float> out;
    for (size_t i = 0; i < toks.size(); ++i) {
        const float * l = llama_get_logits_ith(ctx, (int32_t) i);
        out.insert(out.end(), l, l + n_vocab);
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

// the fit's dry run (common/fit.cpp common_get_device_memory_data_impl): no_alloc model + context + memory breakdown
static size_t dry_model_bytes(const std::string & model_path) {
    llama_model_params mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(model, "no_alloc model load failed");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "no_alloc context failed");
    size_t bytes = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        GGML_UNUSED(buft);
        bytes += mb.model;
    }
    llama_free(ctx);
    llama_model_free(model);
    return bytes;
}

int main(int argc, char ** argv) {
    CHECK(argc == 4, "usage: %s <test-llama-archs> <llama-hotword-head> <work dir>", argv[0]);
    const std::string archs = argv[1], tool = argv[2], dir = argv[3];
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    llama_backend_init();

    // 1. random qwen35 model
    const std::string gen = "'" + archs + "' -a '^qwen35$' -s 1 -o '" + dir + "' > '" + dir + "/gen.log' 2>&1";
    CHECK(system(gen.c_str()) == 0, "%s failed", gen.c_str());
    const std::string model = dir + "/qwen35-dense.gguf";
    CHECK(std::filesystem::exists(model), "no %s", model.c_str());

    // 2. skewed token stream -> frequency side file and the random control
    const std::string ids = dir + "/ids.i32";
    {
        std::mt19937 rng(7);
        std::exponential_distribution<double> ex(0.08);
        std::vector<int32_t> v(20000);
        for (auto & x : v) x = std::min<int32_t>(127, (int32_t) ex(rng));
        FILE * f = fopen(ids.c_str(), "wb");
        CHECK(f && fwrite(v.data(), sizeof(int32_t), v.size(), f) == v.size(), "write ids");
        fclose(f);
    }
    const int K = 16;
    const std::string hot = dir + "/hot.gguf", rnd = dir + "/rnd.gguf";
    std::string cmd = "'" + tool + "' --src '" + model + "' --ids '" + ids + "' --k 16 --out '" + hot + "' --dump '" + dir + "/hot.tsv'";
    CHECK(system(cmd.c_str()) == 0, "%s failed", cmd.c_str());
    cmd = "'" + tool + "' --src '" + model + "' --ids '" + ids + "' --k 16 --random 1 --out '" + rnd + "'";
    CHECK(system(cmd.c_str()) == 0, "%s failed", cmd.c_str());

    std::set<int32_t> hot_ids;
    int64_t n_embd = 0;
    {
        ggml_context * c = nullptr;
        gguf_init_params gp = { false, &c };
        gguf_context * g = gguf_init_from_file(hot.c_str(), gp);
        CHECK(g, "read %s", hot.c_str());
        ggml_tensor * t = ggml_get_tensor(c, "output_hot.ids");
        CHECK(t && t->ne[0] == K, "ids tensor");
        for (int i = 0; i < K; ++i) hot_ids.insert(((const int32_t *) t->data)[i]);
        CHECK(gguf_find_key(g, "hotword.ids_fnv1a") >= 0, "count-source KV missing");
        ggml_tensor * w = ggml_get_tensor(c, "output_hot.weight");
        CHECK(w && w->type == GGML_TYPE_Q8_0 && w->ne[1] == K, "hot weight tensor");
        n_embd = w->ne[0];
        gguf_free(g);
        ggml_free(c);
    }
    CHECK((int) hot_ids.size() == K && *hot_ids.begin() == 0, "frequency pick: %zu ids, first %d", hot_ids.size(), *hot_ids.begin());

    // 3. logits
    std::vector<llama_token> toks;
    {
        std::mt19937 rng(11);
        for (int i = 0; i < 32; ++i) toks.push_back((llama_token) (rng() % 128));
    }
    int32_t nv = 0;
    set_hot(nullptr);
    const std::vector<float> base = logits_of(model, toks, nv);
    set_hot("0");
    const std::vector<float> zero = logits_of(model, toks, nv);
    CHECK(memcmp(base.data(), zero.data(), base.size() * sizeof(float)) == 0, "LLAMA_HEAD_HOTWORD=0 differs from unset");
    set_hot(hot.c_str());
    const std::vector<float> on = logits_of(model, toks, nv);
    CHECK(on.size() == base.size(), "logit count");
    size_t n_hot_changed = 0;
    double max_abs = 0.0, max_hot_diff = 0.0;
    for (size_t i = 0; i < base.size(); ++i) {
        const int32_t j = (int32_t) (i % nv);
        max_abs = std::max(max_abs, (double) std::fabs(base[i]));
        if (hot_ids.count(j)) {
            n_hot_changed += base[i] != on[i];
            max_hot_diff = std::max(max_hot_diff, (double) std::fabs(base[i] - on[i]));
        } else {
            CHECK(memcmp(&base[i], &on[i], sizeof(float)) == 0, "non-hot logit %d of token %zu changed: %g -> %g", j, i / nv, base[i], on[i]);
        }
    }
    CHECK(n_hot_changed > 0, "hot logits unchanged: flag not engaged");
    CHECK(max_hot_diff <= 0.05 * max_abs + 1e-3, "hot logits too far from the file head: %g (max |logit| %g)", max_hot_diff, max_abs);
    printf("logits: %zu of %zu hot logits changed, max diff %.3g (max |logit| %.3g), every non-hot logit bit-identical\n",
            n_hot_changed, (size_t) K * toks.size(), max_hot_diff, max_abs);
    set_hot(rnd.c_str());
    (void) logits_of(model, toks, nv);

    // a side file built from another model (seed 2) must be refused by the row check
    {
        const std::string dir2 = dir + "/other";
        std::filesystem::create_directories(dir2);
        const std::string gen2 = "'" + archs + "' -a '^qwen35$' -s 2 -o '" + dir2 + "' > '" + dir2 + "/gen.log' 2>&1";
        CHECK(system(gen2.c_str()) == 0, "%s failed", gen2.c_str());
        const std::string other = dir2 + "/other.gguf";
        const std::string c2 = "'" + tool + "' --src '" + dir2 + "/qwen35-dense.gguf' --ids '" + ids + "' --k 16 --out '" + other + "'";
        CHECK(system(c2.c_str()) == 0, "%s failed", c2.c_str());
        set_hot(other.c_str());
        llama_model * m = llama_model_load_from_file(model.c_str(), llama_model_default_params());
        CHECK(m == nullptr, "a side file of another model was accepted");
        printf("row check: side file of another model refused\n");
    }

    // 4. fit path
    set_hot(hot.c_str());
    {
        common_params p;
        p.model.path = model;
        p.n_ctx = 256;
        p.n_batch = 64;
        p.n_ubatch = 64;
        p.fit_params = true;
        llama_model_params mp = common_model_params_to_llama(p);
        llama_context_params cp = common_context_params_to_llama(p);
        common_fit_apply(p, mp, cp);
    }
    const size_t with = dry_model_bytes(model);
    set_hot(nullptr);
    const size_t without = dry_model_bytes(model);
    const size_t want = ggml_row_size(GGML_TYPE_Q8_0, n_embd) * K + sizeof(int32_t) * K;
    CHECK(with >= without + want && with <= without + want + 4096, "no_alloc breakdown: with %zu without %zu, want +%zu", with, without, want);
    printf("no_alloc: model bytes %zu -> %zu (+%zu, side file tensors %zu)\n", without, with, with - without, want);

    llama_backend_free();
    printf("test-hotword-head: OK\n");
    return 0;
}
