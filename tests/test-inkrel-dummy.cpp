// INKREL (far/near attention split of wide ubatches, llama-inklsa.h, default on) on the generated dummy Inkling 2 model
// (generate-models fixture: inkling2-moe.gguf) with an F16 KV cache (LLAMA_INK_KV44=0): prefill ubatches of 64 rows,
// verify-like ubatches of 2..8 rows and single-row steps. Passes when
//   - the INKREL nodes are in the graphs (engagement, seen through the eval callback), and
//   - every output row matches the same script with LLAMA_INKREL=0 (the single-call path; this binary re-runs itself
//     with that env for the reference) within max |diff| <= 1e-3 x max(1, max |logit|) (the split sums in another order).
// usage: test-inkrel-dummy -m <generated inkling2-moe.gguf>

#include "llama.h"
#include "test-portable-env.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_inkrel_nodes = 0;

static bool eval_cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask && std::strncmp(ggml_get_name(t), "inkrel_near_mask", 16) == 0) {
        ++g_inkrel_nodes;
    }
    return false; // never ask for the data
}

static bool run_script(const char * path, std::vector<float> & out) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (model == nullptr) {
        fprintf(stderr, "inkrel-dummy : failed to load %s\n", path);
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 1;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.cb_eval         = eval_cb;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        fprintf(stderr, "inkrel-dummy : failed to create the context\n");
        llama_model_free(model);
        return false;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    // prefill 5 x 64 rows, then widths 8, 5, 3, 2, 1, 1, 4, 7
    std::vector<int> widths = { 64, 64, 64, 64, 64, 8, 5, 3, 2, 1, 1, 4, 7 };
    llama_pos pos = 0;
    bool ok = true;
    for (const int w : widths) {
        llama_batch b = llama_batch_init(w, 0, 1);
        for (int j = 0; j < w; ++j) {
            b.token[j]     = (llama_token) ((7*(int64_t) (pos + j) + 3) % n_vocab);
            b.pos[j]       = pos + j;
            b.n_seq_id[j]  = 1;
            b.seq_id[j][0] = 0;
            b.logits[j]    = true;
        }
        b.n_tokens = w;
        ok = llama_decode(ctx, b) == 0;
        llama_batch_free(b);
        if (!ok) {
            fprintf(stderr, "inkrel-dummy : decode of width %d at pos %d failed\n", w, (int) pos);
            break;
        }
        for (int j = 0; j < w; ++j) {
            const float * lg = llama_get_logits_ith(ctx, j);
            out.insert(out.end(), lg, lg + n_vocab);
        }
        pos += w;
    }
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    const char * path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "-m") == 0) {
            path = argv[i + 1];
        }
    }
    if (path == nullptr) {
        fprintf(stderr, "usage: %s -m <inkling2-moe.gguf>\n", argv[0]);
        return 1;
    }
    setenv("LLAMA_INK_KV44", "0", 1); // F16 KV: the dummy model's heads do not take the SJ-KVaRN cache
    ggml_backend_load_all();

    const char * ref_out = getenv("TEST_INKREL_REF_OUT");
    std::vector<float> lg;
    if (ref_out != nullptr) { // the reference child: LLAMA_INKREL=0
        if (!run_script(path, lg)) {
            return 1;
        }
        FILE * f = fopen(ref_out, "wb");
        const bool w = f != nullptr && fwrite(lg.data(), sizeof(float), lg.size(), f) == lg.size();
        if (f) {
            fclose(f);
        }
        fprintf(stderr, "inkrel-dummy : reference %zu logits, inkrel nodes %d\n", lg.size(), g_inkrel_nodes);
        return w && g_inkrel_nodes == 0 ? 0 : 1;
    }

    unsetenv("LLAMA_INKREL"); // default (on)
    if (!run_script(path, lg)) {
        fprintf(stderr, "inkrel-dummy : FAIL (INKREL on)\n");
        return 1;
    }
    fprintf(stderr, "inkrel-dummy : INKREL on: %zu logits, inkrel nodes %d\n", lg.size(), g_inkrel_nodes);
    if (g_inkrel_nodes == 0) {
        fprintf(stderr, "inkrel-dummy : FAIL no INKREL node was built (not engaged)\n");
        return 1;
    }

    const std::string ref = std::string(path) + ".inkrel-ref.bin";
    const std::string cmd = "LLAMA_INKREL=0 TEST_INKREL_REF_OUT='" + ref + "' '" + argv[0] + "' -m '" + path + "'";
    if (std::system(cmd.c_str()) != 0) {
        fprintf(stderr, "inkrel-dummy : FAIL the LLAMA_INKREL=0 reference run failed\n");
        return 1;
    }
    std::vector<float> rl(lg.size());
    FILE * f = fopen(ref.c_str(), "rb");
    const size_t n = f ? fread(rl.data(), sizeof(float), rl.size(), f) : 0;
    if (f) {
        fclose(f);
    }
    std::remove(ref.c_str());
    if (n != lg.size()) {
        fprintf(stderr, "inkrel-dummy : FAIL reference size %zu != %zu\n", n, lg.size());
        return 1;
    }
    float maxd = 0.0f, maxa = 1.0f;
    for (size_t i = 0; i < lg.size(); ++i) {
        if (!std::isfinite(lg[i])) {
            fprintf(stderr, "inkrel-dummy : FAIL non-finite logit at %zu\n", i);
            return 1;
        }
        maxd = std::max(maxd, std::fabs(lg[i] - rl[i]));
        maxa = std::max(maxa, std::fabs(rl[i]));
    }
    const bool pass = maxd <= 1e-3f * maxa;
    fprintf(stderr, "inkrel-dummy : %s max |diff| %g (bar %g)\n", pass ? "PASS" : "FAIL", maxd, 1e-3f * maxa);
    return pass ? 0 : 1;
}
