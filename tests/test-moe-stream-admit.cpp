// [INKSTREAM] the admit-by-structure decision (src/llama-ink-admit.h). Pure: tensor descriptors only, no model, no GPU.

#include "llama-ink-admit.h"

#include <cstdio>
#include <set>

static int n_fail = 0;

static void check(const char * what, bool ok) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        n_fail++;
    }
}

int main() {
    ggml_init_params params = { 64*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    std::set<const ggml_tensor *> on_card;
    auto is_host = [&](const ggml_tensor * t) { return on_card.count(t) == 0; };

    auto w = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t n_expert) {
        return (const ggml_tensor *) ggml_new_tensor_3d(ctx, type, ne0, ne1, n_expert);
    };
    auto layer = [&](ggml_type type, int64_t n_ff = 64, int64_t n_expert = 8) {
        return llama_ink_admit_layer{ nullptr, w(type, 32, n_ff, n_expert), w(type, 32, n_ff, n_expert), w(type, n_ff, 32, n_expert) };
    };
    std::set<ggml_type> no_card_kernel;
    auto supported = [&](size_t, size_t, const ggml_tensor * t) { return no_card_kernel.count(t->type) == 0; };
    auto why = [&](const std::vector<llama_ink_admit_layer> & ls, int n_gpu = 1, bool buckets = false) {
        return llama_ink_admit_refusal(ls, is_host, supported, n_gpu, buckets);
    };

    const std::vector<llama_ink_admit_layer> good = { layer(GGML_TYPE_Q4_0), layer(GGML_TYPE_Q4_0), layer(GGML_TYPE_Q4_0) };
    check("merged host experts of one kind are admitted", why(good) == nullptr);
    check("two GPUs", why(good, 2) != nullptr);
    check("no GPU", why(good, 0) != nullptr);
    check("bucket splits", why(good, 1, true) != nullptr);
    check("no MoE", why({}) != nullptr);
    check("layers without experts", why({ llama_ink_admit_layer{}, llama_ink_admit_layer{} }) != nullptr);
    check("one MoE layer", why({ good[0] }) != nullptr);
    // largest-slot admission: types, widths and roles may differ, the expert count may not
    check("mixed types",        why({ good[0], layer(GGML_TYPE_Q8_0) }) == nullptr);
    check("mixed hidden width", why({ good[0], layer(GGML_TYPE_Q4_0, 96) }) == nullptr);
    check("mixed expert count between layers", why({ good[0], layer(GGML_TYPE_Q4_0, 64, 16) }) != nullptr);
    {
        auto gated = layer(GGML_TYPE_Q4_0);
        gated[0] = w(GGML_TYPE_Q4_0, 32, 128, 8);
        check("different roles", why({ good[0], gated }) == nullptr);
        auto uneven = layer(GGML_TYPE_Q4_0);
        uneven[3] = w(GGML_TYPE_Q4_0, 64, 32, 16);
        check("mixed expert count within a layer", why({ good[0], uneven }) != nullptr);
        no_card_kernel.insert(GGML_TYPE_Q8_0);
        check("one type the card cannot run", why({ good[0], good[1], layer(GGML_TYPE_Q8_0) }) != nullptr);
        no_card_kernel.clear();
    }
    {
        std::vector<llama_ink_admit_layer> card = good;
        for (const auto & l : card) {
            for (const ggml_tensor * t : l) {
                on_card.insert(t);
            }
        }
        check("experts on the card", why(card) != nullptr);
        on_card.clear();
        // partial placement: the resident layer is skipped, whatever its kind
        const auto resident = layer(GGML_TYPE_Q8_0);
        on_card.insert(resident[1]);
        check("a resident layer is skipped", why({ resident, good[0], good[1] }) == nullptr);
        check("one host layer beside a resident one", why({ resident, good[0] }) != nullptr);
    }

    // Nano's layer-major prompt path and the streamer never both
    check("admitted model, not Nano", llama_ink_admit_owns_prompt(true,  false));
    check("Nano path wins",          !llama_ink_admit_owns_prompt(true,  true));
    check("not admitted",            !llama_ink_admit_owns_prompt(false, false));

    // the raise of prompt rows
    llama_ink_admit_rows_in base;
    base.auto_rows = base.plain_context = base.cache_on = true;
    base.rows      = 512;
    auto rows = [&](auto change) {
        llama_ink_admit_rows_in in = base;
        change(in);
        return llama_ink_admit_rows(in);
    };
    using in_t = llama_ink_admit_rows_in;
    check("rows raised",            rows([](in_t &)      {}) == 2048);
    check("rows: Nano path",        rows([](in_t & in)   { in.nano_b1 = true; }) == 0);
    check("rows: typed or ladder off", rows([](in_t & in) { in.auto_rows = false; }) == 0);
    check("rows: special context",  rows([](in_t & in)   { in.plain_context = false; }) == 0);
    check("rows: no expert cache",  rows([](in_t & in)   { in.cache_on = false; }) == 0);
    check("rows: ceiling 512",      rows([](in_t & in)   { in.ceiling_env = 512; }) == 0);
    check("rows: ceiling 1024",     rows([](in_t & in)   { in.ceiling_env = 1024; }) == 1024);
    check("rows: ceiling 4096",     rows([](in_t & in)   { in.ceiling_env = 4096; }) == 2048);
    check("rows: bad ceiling",      rows([](in_t & in)   { in.ceiling_bad = true; }) == 0);
    check("rows: typed -b",         rows([](in_t & in)   { in.typed_batch = 1024; }) == 1024);
    check("rows: small typed -b",   rows([](in_t & in)   { in.typed_batch = 256; }) == 0);
    check("rows: already wide",     rows([](in_t & in)   { in.rows = 1024; }) == 0);

    check("flag unset",     !llama_ink_admit_enabled(nullptr, false));
    check("flag 0",         !llama_ink_admit_enabled("0", false));
    check("flag 1",          llama_ink_admit_enabled("1", false));
    check("legacy wins",    !llama_ink_admit_enabled("1", true));

    ggml_free(ctx);
    printf("%s\n", n_fail ? "FAIL" : "OK");
    return n_fail ? 1 : 0;
}
