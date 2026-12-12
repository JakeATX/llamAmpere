// UPSYNC09: a token named in a token rule is opaque: it must never be allowed where a character rule is expected,
// even when its text would match that rule. The CPU apply path and the packed bitmask path (the default GPU sampler
// path) must agree on this.
#include "llama.h"
#include "../src/llama-grammar.h"
#include "../src/llama-vocab.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static bool bit(const std::vector<uint32_t> & m, int32_t id) { return (m[id / 32] >> (id % 32)) & 1u; }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s vocab.gguf\n", argv[0]); return 1; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // T = the token for the text "q" (a plain letter token)
    llama_token T[4];
    const int n = llama_tokenize(vocab, "q", 1, T, 4, false, false);
    if (n != 1) { fprintf(stderr, "'q' is not a single token in this vocab (%d)\n", n); return 1; }
    const std::string g = "root ::= [a-z] <[" + std::to_string(T[0]) + "]> [a-z]\n";

    llama_grammar * grammar = llama_grammar_init_impl(vocab, g.c_str(), "root", false, nullptr, 0, nullptr, 0);
    if (!grammar) { fprintf(stderr, "grammar build failed\n"); return 1; }

    int fails = 0;
    auto check = [&](const char * where, bool expect_allowed) {
        // packed bitmask path
        std::vector<uint32_t> mask((n_vocab + 31) / 32, 0xFFFFFFFFu);
        llama_grammar_fill_bitmask_impl(*grammar, mask.data(), n_vocab);
        // candidate path
        std::vector<llama_token_data> data(n_vocab);
        for (int32_t i = 0; i < n_vocab; ++i) { data[i] = { i, 0.0f, 0.0f }; }
        llama_token_data_array cur = { data.data(), data.size(), -1, false };
        llama_grammar_apply_impl(*grammar, &cur);
        bool apply_allowed = true;
        for (size_t i = 0; i < cur.size; ++i) { if (cur.data[i].id == T[0]) { apply_allowed = cur.data[i].logit != -INFINITY; } }
        const bool mask_allowed = bit(mask, T[0]);
        const bool ok = apply_allowed == expect_allowed && mask_allowed == expect_allowed;
        fprintf(stderr, "%s %s: token %d apply=%d bitmask=%d expect=%d\n", ok ? "OK  " : "FAIL", where, T[0], apply_allowed, mask_allowed, expect_allowed);
        fails += !ok;
    };
    check("position 0 (character rule expected, token text 'q' matches [a-z])", false);
    llama_grammar_accept_str(*grammar, "a");
    check("position 1 (token rule expected)", true);

    llama_grammar_free_impl(grammar);
    llama_model_free(model);
    llama_backend_free();
    return fails ? 1 : 0;
}
