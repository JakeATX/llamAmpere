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
    auto why = [&](const std::vector<llama_ink_admit_layer> & ls, int n_gpu = 1, bool buckets = false) {
        return llama_ink_admit_refusal(ls, is_host, n_gpu, buckets);
    };

    const std::vector<llama_ink_admit_layer> good = { layer(GGML_TYPE_Q4_0), layer(GGML_TYPE_Q4_0), layer(GGML_TYPE_Q4_0) };
    check("merged host experts of one kind are admitted", why(good) == nullptr);
    check("two GPUs", why(good, 2) != nullptr);
    check("no GPU", why(good, 0) != nullptr);
    check("bucket splits", why(good, 1, true) != nullptr);
    check("no MoE", why({}) != nullptr);
    check("layers without experts", why({ llama_ink_admit_layer{}, llama_ink_admit_layer{} }) != nullptr);
    check("one MoE layer", why({ good[0] }) != nullptr);
    check("mixed types", why({ good[0], layer(GGML_TYPE_Q8_0) }) != nullptr);
    check("mixed hidden width", why({ good[0], layer(GGML_TYPE_Q4_0, 96) }) != nullptr);
    check("mixed expert count", why({ good[0], layer(GGML_TYPE_Q4_0, 64, 16) }) != nullptr);
    {
        auto gated = layer(GGML_TYPE_Q4_0);
        gated[0] = w(GGML_TYPE_Q4_0, 32, 128, 8);
        check("different roles", why({ good[0], gated }) != nullptr);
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

    check("flag unset",     !llama_ink_admit_enabled(nullptr, false));
    check("flag 0",         !llama_ink_admit_enabled("0", false));
    check("flag 1",          llama_ink_admit_enabled("1", false));
    check("legacy wins",    !llama_ink_admit_enabled("1", true));

    ggml_free(ctx);
    printf("%s\n", n_fail ? "FAIL" : "OK");
    return n_fail ? 1 : 0;
}
