// fork (LOOPQ4): llama-loop-anchors writes the loop trainer's anchors with the shipped runtime.
// For each document it runs the model (loop off) and saves the full hyper-connection input of layer --anchor-layer
// ([hc * n_embd] per token, BF16), so the trainer's frozen prelude is exactly the shipped file's.
// Looped-core trainer and loop design: Jason Titus (loopedqwen / loopedqwen-next, MIT).
//
// usage: llama-loop-anchors -m MODEL.gguf -ngl 99 -c 32768 -b 4096 -ub 1024
//            --anchor-tokens docs.i32 --anchor-index docs.idx --anchor-layer 12 --anchor-out anchors.bf16
//   docs.i32: all documents' token ids back to back (int32); docs.idx: int64 (offset, length) pairs, in tokens.
//   anchors.bf16: rows in the same order as docs.i32, hc * n_embd BF16 values per token.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32) && !defined(__MINGW32__)
// the Windows CRT has no setenv
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
#endif

struct anchor_cb_data {
    std::string        name;     // "loop_anchor-<layer>"
    std::vector<float> scratch;
    FILE *             out    = nullptr;
    int64_t            rows   = 0; // rows written so far
    int64_t            width  = 0; // hc * n_embd, set by the first tensor
    bool               failed = false;
};

static bool anchor_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (anchor_cb_data *) user_data;
    if (strcmp(t->name, d->name.c_str()) != 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        LOG_ERR("%s: %s is not a contiguous F32 tensor\n", __func__, t->name);
        d->failed = true;
        return true;
    }
    const int64_t width = t->ne[0] * t->ne[1];
    const int64_t n_tok = ggml_nelements(t) / width;
    if (d->width && d->width != width) {
        d->failed = true;
        return true;
    }
    d->width = width;
    d->scratch.resize((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, d->scratch.data(), 0, ggml_nbytes(t));
    std::vector<ggml_bf16_t> row((size_t) width);
    for (int64_t i = 0; i < n_tok; ++i) {
        for (int64_t j = 0; j < width; ++j) {
            row[j] = ggml_fp32_to_bf16(d->scratch[i*width + j]);
        }
        if (fwrite(row.data(), sizeof(ggml_bf16_t), row.size(), d->out) != row.size()) {
            d->failed = true;
            return true;
        }
    }
    d->rows += n_tok;
    return true;
}

static std::vector<char> read_file(const std::string & path) {
    std::vector<char> buf;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return buf;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    if (n <= 0) {
        fclose(f);
        return buf;
    }
    buf.resize((size_t) n);
    fseek(f, 0, SEEK_SET);
    if (!buf.empty() && fread(buf.data(), 1, buf.size(), f) != buf.size()) {
        buf.clear();
    }
    fclose(f);
    return buf;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // own options, removed from argv before the common parser sees it
    std::string f_tokens, f_index, f_out;
    int layer = -1;
    std::vector<char *> rest;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 < argc && (a == "--anchor-tokens" || a == "--anchor-index" || a == "--anchor-out" || a == "--anchor-layer")) {
            const std::string v = argv[++i];
            if (a == "--anchor-tokens") f_tokens = v;
            if (a == "--anchor-index")  f_index  = v;
            if (a == "--anchor-out")    f_out    = v;
            if (a == "--anchor-layer")  layer    = atoi(v.c_str());
            continue;
        }
        rest.push_back(argv[i]);
    }
    if (f_tokens.empty() || f_index.empty() || f_out.empty() || layer < 1) {
        fprintf(stderr, "usage: %s -m MODEL [common options] --anchor-tokens F.i32 --anchor-index F.idx --anchor-layer N --anchor-out F.bf16\n", argv[0]);
        return 1;
    }
    // the qwen4exp graph reads this once, before the first graph is built
    setenv("LLAMA_LOOP_ANCHOR_LAYER", std::to_string(layer).c_str(), 1);
    // B1 layer-range prefill can make the anchor a stored leaf the eval callback never sees: keep the whole-graph path
    setenv("LLAMA_B1", "0", 1);
    if (getenv("LLAMA_LOOP_ADAPTER")) {
        fprintf(stderr, "%s: unset LLAMA_LOOP_ADAPTER: anchors come from the stock (loop off) graph\n", argv[0]);
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    const std::vector<char> tok_buf = read_file(f_tokens), idx_buf = read_file(f_index);
    if (tok_buf.empty() || idx_buf.empty() || tok_buf.size() % sizeof(int32_t) || idx_buf.size() % (2*sizeof(int64_t))) {
        LOG_ERR("bad token or index file\n");
        return 1;
    }
    const int32_t * toks = (const int32_t *) tok_buf.data();
    const int64_t * idx  = (const int64_t *) idx_buf.data();
    const int64_t n_tok_all = (int64_t) (tok_buf.size() / sizeof(int32_t));
    const int64_t n_doc     = (int64_t) (idx_buf.size() / (2*sizeof(int64_t)));

    anchor_cb_data cbd;
    cbd.name = "loop_anchor-" + std::to_string(layer);
    cbd.out  = fopen(f_out.c_str(), "wb");
    if (!cbd.out) {
        LOG_ERR("cannot write %s\n", f_out.c_str());
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval           = anchor_cb;
    params.cb_eval_user_data = &cbd;
    params.warmup            = false;

    auto llama_init = common_init_from_params(params);
    llama_model   * model = llama_init->model();
    llama_context * ctx   = llama_init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const int32_t n_batch = (int32_t) llama_n_batch(ctx);
    const int64_t n_ctx   = (int64_t) llama_n_ctx(ctx);

    int64_t expect = 0;
    for (int64_t d = 0; d < n_doc; ++d) {
        const int64_t off = idx[2*d], len = idx[2*d + 1];
        if (off < 0 || len <= 0 || off + len > n_tok_all || len > n_ctx) {
            LOG_ERR("doc %lld: offset %lld length %lld outside the token file or the context (%lld)\n",
                    (long long) d, (long long) off, (long long) len, (long long) n_ctx);
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int64_t p = 0; p < len; p += n_batch) {
            const int32_t n = (int32_t) std::min<int64_t>(n_batch, len - p);
            common_batch batch(ctx);
            for (int32_t i = 0; i < n; ++i) {
                batch.add(toks[off + p + i], (llama_pos) (p + i), 0, i == n - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("doc %lld: decode failed at %lld\n", (long long) d, (long long) p);
                return 1;
            }
        }
        expect += len;
        if (cbd.failed || cbd.rows != expect) {
            LOG_ERR("doc %lld: %lld anchor rows written, %lld expected (is --anchor-layer %d a qwen4exp layer? loop off?)\n",
                    (long long) d, (long long) cbd.rows, (long long) expect, layer);
            return 1;
        }
        if ((d + 1) % 16 == 0 || d + 1 == n_doc) {
            LOG_INF("%s: %lld / %lld docs, %lld rows\n", __func__, (long long) (d + 1), (long long) n_doc, (long long) cbd.rows);
        }
    }
    fclose(cbd.out);
    if (cbd.width % llama_model_n_embd(model) != 0) {
        LOG_ERR("anchor width %lld is not a multiple of n_embd %d\n", (long long) cbd.width, llama_model_n_embd(model));
        return 1;
    }
    LOG_INF("LOOP_ANCHORS rows=%lld width=%lld layer=%d out=%s\n", (long long) cbd.rows, (long long) cbd.width, layer, f_out.c_str());
    llama_backend_free();
    return 0;
}
