// Offline check of common_sampler_grammar_draft (--spec-grammar-forced). Needs only the model's vocabulary:
//   test-spec-grammar-draft <model.gguf>
//
// For reference JSON replies that match a schema, at every token position it checks:
//   1. the true continuation (as a draft) is never cut
//   2. a draft cut to its first token is refilled only with tokens the grammar allows; it counts how many of them equal
//      the reference continuation (what a model writing exactly this text would accept)
//   3. a draft with a grammar-invalid token is cut there, and the sampler's own grammar state is not changed
//   4. without a drafter an empty draft is filled only when asked to; it counts the rounds this saves

#include "common.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"
#include "sampling.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

static const char * k_schema = R"({"type":"object","properties":{
  "title":{"type":"string"},"author":{"type":"string"},"year_published":{"type":"integer"},
  "genre":{"type":"string","enum":["fiction","science fiction","fantasy","mystery","history","science","biography","philosophy","poetry","other"]},
  "page_count":{"type":"integer"},"original_language":{"type":"string"},"is_series":{"type":"boolean"},
  "main_characters":{"type":"array","items":{"type":"string"}},"setting":{"type":"string"},
  "rating_out_of_5":{"type":"number"},"one_line_summary":{"type":"string"}},
  "required":["title","author","year_published","genre","page_count","original_language","is_series","main_characters","setting","rating_out_of_5","one_line_summary"],
  "additionalProperties":false})";

static const char * k_refs[] = {
    R"({"title": "Dune", "author": "Frank Herbert", "year_published": 1965, "genre": "science fiction", "page_count": 412, "original_language": "English", "is_series": true, "main_characters": ["Paul Atreides", "Lady Jessica", "Duke Leto Atreides", "Chani"], "setting": "The desert planet Arrakis", "rating_out_of_5": 4.6, "one_line_summary": "A noble heir fights for survival and power on a desert world that holds the universe's most valuable spice."})",
    R"({"title":"A Brief History of Time","author":"Stephen Hawking","year_published":1988,"genre":"science","page_count":256,"original_language":"English","is_series":false,"main_characters":[],"setting":"The universe","rating_out_of_5":4.4,"one_line_summary":"An accessible tour of cosmology, black holes and the nature of time."})",
    "{\n  \"title\": \"Leaves of Grass\",\n  \"author\": \"Walt Whitman\",\n  \"year_published\": 1855,\n  \"genre\": \"poetry\",\n  \"page_count\": 95,\n  \"original_language\": \"English\",\n  \"is_series\": false,\n  \"main_characters\": [\"the speaker\"],\n  \"setting\": \"19th-century America\",\n  \"rating_out_of_5\": 4.3,\n  \"one_line_summary\": \"Whitman's celebration of the self, the body and democratic America.\"\n}",
};

int main(int argc, char ** argv) {
    const bool verbose = argc > 2 && std::string(argv[2]) == "-v"; // print the forced text that is not in the reference
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    auto mparams       = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    common_grammar_draft_vocab_ptr gv_cache; // built on first use, lives no longer than the model

    common_params_sampling sparams;
    sparams.temp    = 0.0f;
    // -v <schema file> <file with one reply>...: replies of a real model instead of the built-in ones
    const auto read_file = [](const char * path) {
        std::ifstream f(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    std::string              schema = k_schema;
    std::vector<std::string> refs(std::begin(k_refs), std::end(k_refs));
    if (verbose && argc > 4) {
        schema = read_file(argv[3]);
        refs.clear();
        for (int i = 4; i < argc; i++) {
            refs.push_back(read_file(argv[i]));
        }
    }
    sparams.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, json_schema_to_grammar(common_json::parse(schema)));

    const llama_token tok_bad = common_tokenize(vocab, "@", false, false).at(0);
    const int32_t     n_max   = 4;

    const int32_t     k_n_max_alone = common_params_speculative::GRAMMAR_FORCED_N_MAX;

    long n_alone_rounds = 0, n_alone_drafted = 0, n_alone_accepted = 0;
    double t_alone_us = 0;
    long n_pos = 0, n_forced = 0, n_forced_match = 0, n_rounds_forced = 0, n_bad_cut = 0, n_calls = 0;
    double t_total_us = 0, t_max_us = 0;

    for (const std::string & ref_str : refs) {
        const char * ref_text = ref_str.c_str();
        const llama_tokens ref = common_tokenize(vocab, ref_text, false, false);
        common_sampler * smpl = common_sampler_init(model, sparams);
        CHECK(smpl != nullptr, "sampler init failed");
        long ref_forced = 0, ref_match = 0;

        for (size_t i = 0; i < ref.size(); i++) {
            n_pos++;
            std::vector<std::vector<llama_token_data>> q;

            // 1. true continuation: never cut
            llama_tokens d1(ref.begin() + i, ref.begin() + std::min(ref.size(), i + n_max));
            const llama_tokens d1_in = d1;
            auto s1 = common_sampler_grammar_draft(smpl, vocab, d1, q, n_max, gv_cache);
            n_calls++;
            t_total_us += s1.t_us;
            t_max_us = std::max(t_max_us, (double) s1.t_us);
            CHECK(s1.n_cut == 0, "ref pos %zu: true continuation cut by %d", i, s1.n_cut);
            CHECK(std::equal(d1_in.begin(), d1_in.end(), d1.begin()), "ref pos %zu: true continuation changed", i);

            // 2. first token only, refilled from forced text
            llama_tokens d2 = { ref[i] };
            std::vector<std::vector<llama_token_data>> q2 = { { { ref[i], 0.0f, 1.0f } } };
            auto s2 = common_sampler_grammar_draft(smpl, vocab, d2, q2, n_max, gv_cache);
            n_calls++;
            t_total_us += s2.t_us;
            t_max_us = std::max(t_max_us, (double) s2.t_us);
            CHECK(q2.empty(), "ref pos %zu: draft_q not cleared for id-match under --spec-grammar-forced", i);
            CHECK((int) d2.size() == 1 + s2.n_forced, "ref pos %zu: size %zu vs forced %d", i, d2.size(), s2.n_forced);
            if (s2.n_forced > 0) {
                n_rounds_forced++;
                n_forced += s2.n_forced;
                ref_forced += s2.n_forced;
                for (int k = 1; k < (int) d2.size() && i + k < ref.size() && d2[k] == ref[i + k]; k++) {
                    n_forced_match++;
                    ref_match++;
                }
                // every appended token must be accepted by a copy of the grammar
                common_sampler * chk = common_sampler_clone(smpl);
                try {
                    for (const llama_token t : d2) {
                        common_sampler_accept(chk, t, true);
                    }
                } catch (const std::exception & e) {
                    CHECK(false, "ref pos %zu: refilled draft rejected by the grammar: %s", i, e.what());
                }
                common_sampler_free(chk);
            }

            // 3. a grammar-invalid token in second place is cut (unless "@" is allowed here, inside a string)
            llama_tokens d3 = { ref[i], tok_bad, tok_bad, tok_bad };
            auto s3 = common_sampler_grammar_draft(smpl, vocab, d3, q, n_max, gv_cache);
            n_calls++;
            if (s3.n_cut > 0) {
                n_bad_cut++;
                CHECK(d3.size() >= 1 && d3[0] == ref[i] && (d3.size() == 1 || d3[1] != tok_bad), "ref pos %zu: bad cut", i);
            }

            // the sampler's own grammar must be unchanged: the reference still advances without error
            try {
                common_sampler_accept(smpl, ref[i], true);
            } catch (const std::exception & e) {
                CHECK(false, "ref pos %zu: reference token rejected after the draft checks: %s", i, e.what());
                break;
            }
        }
        common_sampler_free(smpl);

        // 4. no drafter: each round drafts from an empty draft; a model that writes exactly this text accepts the matching tokens
        smpl = common_sampler_init(model, sparams);
        long rounds = 0, drafted = 0, accepted = 0;
        for (size_t i = 0; i < ref.size();) {
            llama_tokens                               d;
            std::vector<std::vector<llama_token_data>> q;
            const auto none = common_sampler_grammar_draft(smpl, vocab, d, q, k_n_max_alone, gv_cache);
            CHECK(d.empty() && none.n_forced == 0, "ref pos %zu: an empty draft was filled without being asked", i);
            const auto s4 = common_sampler_grammar_draft(smpl, vocab, d, q, k_n_max_alone, gv_cache, true);
            CHECK(s4.n_cut == 0 && s4.n_forced == (int) d.size() && q.empty() && (int) d.size() <= k_n_max_alone,
                    "ref pos %zu: fill of an empty draft: cut %d, forced %d, size %zu", i, s4.n_cut, s4.n_forced, d.size());
            t_alone_us += s4.t_us;
            size_t n = 0;
            while (n < d.size() && i + n < ref.size() && d[n] == ref[i + n]) {
                n++;
            }
            if (verbose && n < d.size()) {
                std::string before, draft;
                for (size_t k = i > 4 ? i - 4 : 0; k < i; k++) { before += common_token_to_piece(vocab, ref[k], false); }
                for (const llama_token t : d) { draft += "[" + common_token_to_piece(vocab, t, false) + "]"; }
                printf("  %zu of %zu accepted after <%s>: %s\n", n, d.size(), before.c_str(), draft.c_str());
            }
            rounds++;
            drafted  += d.size();
            accepted += n;
            n = std::min(n + 1, ref.size() - i); // plus the token sampled after the accepted ones
            for (size_t k = 0; k < n; k++) {
                common_sampler_accept(smpl, ref[i + k], true);
            }
            i += n;
        }
        n_alone_rounds   += rounds;
        n_alone_drafted  += drafted;
        n_alone_accepted += accepted;
        printf("ref %-40.40s without a drafter: %zu tokens in %ld rounds, %ld of %ld forced tokens accepted\n",
               ref_text, ref.size(), rounds, accepted, drafted);
        printf("ref %-40.40s %4zu tokens: %4ld forced tokens appended, %4ld of them equal the reference (%.0f%%)\n",
               ref_text, ref.size(), ref_forced, ref_match, ref_forced ? 100.0 * ref_match / ref_forced : 0.0);
        common_sampler_free(smpl);
    }

    printf("\npositions %ld, rounds with forced tokens %ld (%.0f%%), forced tokens %ld, equal to reference %ld (%.0f%%)\n",
           n_pos, n_rounds_forced, 100.0 * n_rounds_forced / n_pos, n_forced, n_forced_match,
           n_forced ? 100.0 * n_forced_match / n_forced : 0.0);
    printf("without a drafter: %ld tokens in %ld rounds, %ld of %ld forced tokens accepted, %.1f us per round\n",
           n_pos, n_alone_rounds, n_alone_accepted, n_alone_drafted, t_alone_us / n_alone_rounds);
    // the whitespace between the parts is guessed from the reply; most guesses have to be right in all three styles
    CHECK(n_alone_accepted * 100 >= n_alone_drafted * 85, "only %ld of %ld forced tokens accepted", n_alone_accepted, n_alone_drafted);
    printf("positions where an invalid 2nd token was cut: %ld of %ld\n", n_bad_cut, n_pos);
    printf("time per call: mean %.1f us, max %.1f us (%ld calls)\n", t_total_us / (2.0 * n_pos), t_max_us, n_calls);
    printf("failures: %d\n", g_failures);

    gv_cache.reset();
    llama_model_free(model);
    return g_failures == 0 ? 0 : 1;
}
