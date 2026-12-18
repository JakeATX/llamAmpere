// [M5-DRAFT] diagnostic: decode the first N prompt tokens in batches of M5BD_B tokens and dump, per layer, the layer output (l_out),
// the router selection scores and the selected expert ids for every position, so a batch-1 run and a batch-4 run of the SAME tokens
// can be compared layer by layer (tools/m5-batchdiff/cmp.py). Not part of any product path.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>

struct bd_state {
    FILE * out = nullptr;
};

static bool bd_cb(struct ggml_tensor * t, bool ask, void * ud) {
    const char * n = t->name;
    // M5BD_LAYER=L: also dump EVERY named tensor of layer L (names end in "-L"), in graph order, to find the first op that differs
    static const char * el = getenv("M5BD_LAYER");
    bool in_layer = false;
    if (el) {
        const std::string suf = std::string("-") + el;
        const std::string nm = n;
        in_layer = nm.size() > suf.size() && nm.compare(nm.size() - suf.size(), suf.size(), suf) == 0;
    }
    const bool want = in_layer || !strncmp(n, "l_out-", 6) || !strncmp(n, "ffn_moe_topk-", 13) ||
                      !strncmp(n, "ffn_moe_probs_biased-", 21) || !strncmp(n, "ffn_moe_logits-", 15);
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    auto * st = (bd_state *) ud;
    // copy row by row: selection ids are views of a wider argsort result (non-contiguous)
    const size_t row = (size_t) t->ne[0] * ggml_type_size(t->type) / ggml_blck_size(t->type);
    const size_t nb  = row * t->ne[1] * t->ne[2] * t->ne[3];
    std::vector<char> buf(nb);
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
        ggml_backend_tensor_get(t, buf.data() + o, i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1], row);
        o += row;
    }
    char name[64] = {0};
    snprintf(name, sizeof(name), "%s", n);
    int32_t hdr[6] = { (int32_t) t->type, (int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3], (int32_t) nb };
    fwrite(name, 1, 64, st->out);
    fwrite(hdr, sizeof(hdr), 1, st->out);
    fwrite(buf.data(), 1, nb, st->out);
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * eb = getenv("M5BD_B");
    const char * eo = getenv("M5BD_OUT");
    const char * en = getenv("M5BD_N");
    const int B = eb ? atoi(eb) : 1;
    const int N = en ? atoi(en) : 64;
    if (!eo) { LOG_ERR("set M5BD_OUT\n"); return 1; }

    llama_backend_init();
    bd_state st;
    st.out = fopen(eo, "wb");
    params.cb_eval = bd_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    params.n_batch = std::max(B, 1);
    params.n_ubatch = std::max(B, 1);
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) { return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if ((int) toks.size() > N) { toks.resize(N); }
    LOG_INF("tokens %zu, batch %d\n", toks.size(), B);
    for (size_t i = 0; i < toks.size(); i += B) {
        const size_t n = std::min<size_t>(B, toks.size() - i);
        std::vector<llama_token> chunk(toks.begin() + i, toks.begin() + i + n);
        common_batch batch(ctx);
        for (size_t j = 0; j < n; j++) { batch.add(chunk[j], (llama_pos) (i + j), 0, true); }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed\n"); return 1; }
    }
    fclose(st.out);
    llama_backend_free();
    return 0;
}
