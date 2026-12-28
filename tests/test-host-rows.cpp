// Prompt batches of 64 tokens and more send the rows of a table in host memory (token embeddings, the per-layer table of Gemma 4 E) to the card as they
// are stored, and the card expands them. Against LLAMA_HOST_ROWS=0, where the host expands them: the logits, for every type such a table can have,
// and for batches whose rows do not fit a slot of the upload ring. Needs a card
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// names of the tables whose rows the graph reads as stored; wants no node's data
static bool see_rows(ggml_tensor * t, bool ask, void * user) {
    if (ask && t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr && strstr(t->src[0]->name, "(rows as stored)") != nullptr) {
        ((std::set<std::string> *) user)->insert(t->src[0]->name);
    }
    return !ask;
}

static bool run(llama_model * model, const int n_tokens, const int n_ubatch, std::set<std::string> * seen, std::vector<std::vector<float>> & logits) {
    auto cp = llama_context_default_params();
    cp.n_ctx     = n_tokens + 256;
    cp.n_batch   = n_tokens;
    cp.n_ubatch  = n_ubatch;
    cp.n_seq_max = 1;
    if (seen != nullptr) {
        cp.cb_eval           = see_rows;
        cp.cb_eval_user_data = seen;
    }
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        return false;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    uint32_t rng = 7;
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    for (int i = 0; i < n_tokens; ++i) {
        rng = rng*1664525u + 1013904223u;
        common_batch_add(batch, (llama_token) ((rng >> 8) % (uint32_t) n_vocab), i, { 0 }, i % 61 == 60 || i == n_tokens - 1);
    }
    bool ok = llama_decode(ctx.get(), batch) == 0;
    for (int i = 0; ok && i < n_tokens; ++i) {
        if (batch.logits[i]) {
            const float * l = llama_get_logits_ith(ctx.get(), i);
            ok = l != nullptr;
            if (ok) {
                logits.emplace_back(l, l + n_vocab);
            }
        }
    }
    llama_batch_free(batch);
    return ok;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    const ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        printf("no card, nothing to test\n");
        return 0;
    }

    static const ggml_type types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4,
    };
    const std::string in  = params.model.path;
    const std::string out = (getenv("TMPDIR") != nullptr ? std::string(getenv("TMPDIR")) + "/" : std::string()) + "test-host-rows.tmp.gguf";
    int bad = 0;
    for (const ggml_type type : types) {
        auto qp = llama_model_quantize_default_params();
        qp.ftype                = LLAMA_FTYPE_ALL_F32;
        qp.token_embedding_type = type;
        qp.nthread              = 4;
        if (llama_model_quantize(in.c_str(), out.c_str(), &qp) != 0) {
            printf("FAIL: %s: no table of this type\n", ggml_type_name(type));
            ++bad;
            continue;
        }
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        llama_model_ptr model(llama_model_load_from_file(out.c_str(), mp));
        if (!model) {
            printf("FAIL: %s: does not load\n", ggml_type_name(type));
            ++bad;
            continue;
        }
        set_env("LLAMA_HOST_ROWS", "1");
        std::set<std::string> seen;
        std::vector<std::vector<float>> none;
        bool ok = run(model.get(), 64, 512, &seen, none);
        printf("%s: %s: rows as stored of %d table%s\n", ok && !seen.empty() ? "ok  " : "FAIL", ggml_type_name(type), (int) seen.size(), seen.size() == 1 ? "" : "s");
        bad += !ok || seen.empty();

        // the last one: more bytes than a slot of the ring, and more batches than slots
        const std::vector<std::pair<int, int>> sizes = type == GGML_TYPE_F32 ? std::vector<std::pair<int, int>>{ { 64, 512 }, { 1000, 512 }, { 40960, 8192 } } :
                                                                              std::vector<std::pair<int, int>>{ { 64, 512 }, { 1000, 512 }, { 4096, 4096 } };
        for (const auto & [n_tokens, n_ubatch] : sizes) {
            std::vector<std::vector<float>> got[2];
            for (int on = 0; on < 2; ++on) {
                set_env("LLAMA_HOST_ROWS", on ? "1" : "0");
                ok = run(model.get(), n_tokens, n_ubatch, nullptr, got[on]) && ok;
            }
            double worst = 0.0;
            int    same  = 0;
            ok = ok && !got[0].empty() && got[0].size() == got[1].size();
            for (size_t i = 0; ok && i < got[0].size(); ++i) {
                double d = 0.0, m = 0.0;
                for (size_t v = 0; v < got[0][i].size(); ++v) {
                    const float a = got[0][i][v], b = got[1][i][v];
                    d = std::max(d, std::isfinite(a) && std::isfinite(b) ? (double) std::fabs(a - b) : 1e30);
                    m = std::max(m, (double) std::fabs(a));
                }
                same += got[0][i] == got[1][i];
                worst = std::max(worst, d/std::max(m, 1e-9));
            }
            ok = ok && worst <= 1e-5;
            bad += !ok;
            printf("%s: %s: %d tokens in batches of %d: %d of %d rows of logits with the same bits, largest relative difference %.8f\n",
                    ok ? "ok  " : "FAIL", ggml_type_name(type), n_tokens, n_ubatch, same, (int) got[0].size(), worst);
            fflush(stdout);
        }
    }
    std::remove(out.c_str());
    printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    llama_backend_free();
    return bad == 0 ? 0 : 1;
}
