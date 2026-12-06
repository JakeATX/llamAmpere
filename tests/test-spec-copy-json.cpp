// Unit tests for lossless 8-gram JSON-escape-aware auto copy-spec (#10):
//   1. JSON suffix unescaping & escape boundaries (dangling \, \uXXXX, non-JSON rejection, UTF-8 boundary)
//   2. Real BPE code+JSON prompt vs escaped reply matching & boundary alignment
//   3. Control-token barrier, prompt-only vs src=all scope, and long-string continuation
//   4. Cooldown, span doubling, and point-mass copy-state integration.

#undef NDEBUG

#include "common.h"
#include "llama.h"
#include "speculative-copy.h"
#include "speculative-copy-json.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

static std::string detok_no_special(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    for (llama_token t : toks) {
        speculative_copy_json_detail::token_piece_append(vocab, t, out);
    }
    return out;
}

static void test_unescape_and_escape_units() {
    std::string plain;
    bool has_esc = false, dang = false, opener = false;

    // Open JSON string right after colon: unescapes \n, \", \\, \t
    assert(common_json_unescape_suffix(
            "\"new_string\": \"def f(x):\\n    s = \\\"hi\\\\n\\\"\\t",
            8, plain, has_esc, dang, opener));
    assert(opener && has_esc && !dang);
    assert(plain == "def f(x):\n    s = \"hi\\n\"\t");

    // Dangling backslash at end of active JSON string
    assert(common_json_unescape_suffix(
            "\"code\": \"return x + y\\",
            8, plain, has_esc, dang, opener));
    assert(opener && dang);
    assert(plain == "return x + y");

    // Incomplete \uXX sequence must wait for remaining hex digits
    assert(!common_json_unescape_suffix("\"code\": \"return x + \\u00", 8, plain, has_esc, dang, opener));

    // Complete \uXXXX and surrogate pair (plus unpaired surrogate rejection at token boundary)
    assert(common_json_unescape_suffix("\"code\": \"a\\u003cb\\ud83d\\ude00" "cdef", 8, plain, has_esc, dang, opener));
    assert(has_esc && !dang && plain == "a<b\xf0\x9f\x98\x80" "cdef");
    assert(!common_json_unescape_suffix("\"code\": \"prefix1234\\ud83d", 8, plain, has_esc, dang, opener));
    assert(!common_json_unescape_suffix("\"code\": \"prefix1234\\ud83d\\", 8, plain, has_esc, dang, opener));

    // Long JSON string whose opening quote scrolled off front (no quote, has_escape == true)
    assert(common_json_unescape_suffix(
            "    for item in items:\\n        total += item\\n",
            8, plain, has_esc, dang, opener));
    assert(!opener && has_esc && !dang);
    assert(plain == "    for item in items:\n        total += item\n");

    // Plain non-JSON markdown prose (no opening quote, no JSON escapes) must not trigger
    assert(!common_json_unescape_suffix(
            "    for item in items:\n        total += item\n",
            8, plain, has_esc, dang, opener));

    // Non-JSON LaTeX / regex backslashes near tail must be rejected cleanly
    assert(!common_json_unescape_suffix(
            "Compute \\alpha + \\frac{1}{2} here",
            8, plain, has_esc, dang, opener));

    // Closing quote of a JSON string followed by text must be rejected
    assert(!common_json_unescape_suffix(
            "\"key\": \"closed_val\", next_field",
            8, plain, has_esc, dang, opener));

    // Forward JSON escaping respects UTF-8 character boundaries and control sentinels
    const std::string utf8_raw = "a\n\"\\b\t\x01" "\xf0\x9f\x98\x80" "tail";
    std::string esc;
    bool escapable = false;
    common_json_escape_slice(utf8_raw.data(), nullptr, utf8_raw.size(), 0, 128, esc, escapable);
    assert(escapable);
    assert(esc == "a\\n\\\"\\\\b\\t\\u0001\xf0\x9f\x98\x80tail");

    // Tight byte cap right inside multi-byte UTF-8 sequence must keep the full 4-byte emoji intact
    common_json_escape_slice(utf8_raw.data(), nullptr, utf8_raw.size(), 0, 17, esc, escapable);
    assert(esc == "a\\n\\\"\\\\b\\t\\u0001\xf0\x9f\x98\x80");

    // Valid mask zero stops escape cleanly at special-token barrier
    std::vector<uint8_t> valid(utf8_raw.size(), 1);
    valid[3] = 0;
    common_json_escape_slice(utf8_raw.data(), valid.data(), utf8_raw.size(), 0, 128, esc, escapable);
    assert(esc == "a\\n\\\"");
}

static void test_state_and_cooldown() {
    common_speculative_copy_json_state js;
    js.start     = 4;
    js.cool_base = 2;
    js.reset();

    assert(js.want(16) == 4);
    js.on_draft(4);
    js.on_accept(4, 16); // full accept doubles span 4 -> 8
    assert(js.want(16) == 8);
    js.on_draft(8);
    js.on_accept(8, 16); // 8 -> 16
    assert(js.want(16) == 16);

    // Partial >= 50% keeps no cooldown, resets span to start
    js.on_draft(16);
    js.on_accept(8, 16);
    assert(js.want(16) == 4);

    // Poor < 50% starts exponential cooldown (2, 4, ...)
    js.on_draft(4);
    js.on_accept(1, 16);
    assert(js.want(16) == 0); // cool 1
    assert(js.want(16) == 0); // cool 2
    assert(js.want(16) == 4); // back live
}

static void test_bpe_propose(const char * vocab_path) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path, mp);
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    assert(vocab != nullptr);

    const std::string code_snippet =
        "def compute_checksum(records, seed=0):\n"
        "    total = seed\n"
        "    for rec in records:\n"
        "        label = \"item:\\n\"\n"
        "        total += len(label) * rec\n"
        "    return total\n";

    std::vector<llama_token> prompt_toks = common_tokenize(vocab, "File src/check.py:\n" + code_snippet + "\nEdit request:\n", false, false);
    const int32_t n_prompt = (int32_t) prompt_toks.size();

    common_speculative_copy_json_params jparams;
    jparams.enabled   = true;
    jparams.min_bytes = 8;
    jparams.src_all   = false;

    common_speculative_copy_json_index idx;

    // 1. JSON edit prefix crosses \n and BPE boundaries where exact token copy-first fails
    {
        const std::string reply_prefix =
            "{\"new_string\": \"def compute_checksum(records, seed=0):\\n    total = ";
        std::vector<llama_token> reply_toks = common_tokenize(vocab, reply_prefix, false, false);
        assert(!reply_toks.empty());

        std::vector<llama_token> hist = prompt_toks;
        hist.insert(hist.end(), reply_toks.begin(), reply_toks.end());
        const llama_token id_last = hist.back();
        hist.pop_back();

        // Confirm exact token-level copy-first cannot match due to JSON escaping & BPE shift
        common_speculative_copy_params cp;
        cp.first     = 15;
        cp.first_min = 8;
        assert(common_speculative_copy_first_propose(cp, hist.data(), (int32_t) hist.size(), id_last, 12, n_prompt).empty());

        const std::vector<llama_token> prop = common_speculative_copy_json_propose(
                jparams, vocab, hist.data(), (int32_t) hist.size(), id_last, 12, n_prompt, &idx);
        assert(prop.size() >= 4 && prop.size() <= 12);

        // Detokenizing id_last + prop and unescaping must match the exact raw continuation in prompt
        std::vector<llama_token> check_toks;
        check_toks.push_back(id_last);
        check_toks.insert(check_toks.end(), prop.begin(), prop.end());
        const std::string emitted = "\"key\": \"" + detok_no_special(vocab, prop);
        std::string unesc_cont;
        bool esc_f = false, dang_f = false, op_f = false;
        assert(common_json_unescape_suffix(emitted, 8, unesc_cont, esc_f, dang_f, op_f));
        assert(unesc_cont.rfind("seed\n    for rec in records:\n        label = \"item:\\n\"\n", 0) == 0 ||
               std::string("seed\n    for rec in records:\n        label = \"item:\\n\"\n        total += len(label) * rec\n    return total\n")
                   .rfind(unesc_cont, 0) == 0);
    }

    // 2. Dangling backslash (`\` as id_last before `n    total = ...`): must strip the already-emitted leading `\`
    {
        std::vector<llama_token> reply_toks = common_tokenize(
                vocab, "{\"new_string\": \"def compute_checksum(records, seed=0):", false, false);
        std::vector<llama_token> bs_tok = common_tokenize(vocab, "\\", false, false);
        assert(!bs_tok.empty());
        reply_toks.insert(reply_toks.end(), bs_tok.begin(), bs_tok.end());

        std::vector<llama_token> hist = prompt_toks;
        hist.insert(hist.end(), reply_toks.begin(), reply_toks.end());
        const llama_token id_last = hist.back();
        hist.pop_back();

        const std::vector<llama_token> prop = common_speculative_copy_json_propose(
                jparams, vocab, hist.data(), (int32_t) hist.size(), id_last, 10, n_prompt, &idx);
        assert(!prop.empty());
        const std::string cont_text = detok_no_special(vocab, prop);
        assert(cont_text.rfind("n    total = seed\\n", 0) == 0 || std::string("n    total = seed\\n    for rec in records:").rfind(cont_text, 0) == 0);
    }

    // 3. src_all=false skips reply-only snippets while src_all=true finds them
    {
        const std::string reply_only =
            "Draft plan:\nalpha_helper(beta_val):\n    return beta_val + 42\n"
            "Now JSON: {\"code\": \"alpha_helper(beta_val):\\n";
        std::vector<llama_token> reply_toks = common_tokenize(vocab, reply_only, false, false);
        std::vector<llama_token> hist = prompt_toks;
        hist.insert(hist.end(), reply_toks.begin(), reply_toks.end());
        const llama_token id_last = hist.back();
        hist.pop_back();

        assert(common_speculative_copy_json_propose(
                jparams, vocab, hist.data(), (int32_t) hist.size(), id_last, 8, n_prompt, &idx).empty());

        auto jparams_all = jparams;
        jparams_all.src_all = true;
        const auto prop_all = common_speculative_copy_json_propose(
                jparams_all, vocab, hist.data(), (int32_t) hist.size(), id_last, 8, n_prompt, &idx);
        assert(!prop_all.empty());
        const std::string cont_all = detok_no_special(vocab, prop_all);
        assert(cont_all.rfind("    return beta_val + 42", 0) == 0 ||
               std::string("    return beta_val + 42\n").rfind(cont_all, 0) == 0);
    }

    // 4. Control token barrier stops both match and continuation
    {
        const llama_token eos = llama_vocab_eos(vocab);
        assert(eos >= 0);
        std::vector<llama_token> t_part1 = common_tokenize(vocab, "unique_anchor_prefix(", false, false);
        std::vector<llama_token> t_part2 = common_tokenize(vocab, "a, b, c):\n    return a + b + c\n", false, false);
        std::vector<llama_token> hist = t_part1;
        hist.push_back(eos);
        hist.insert(hist.end(), t_part2.begin(), t_part2.end());
        const int32_t n_src_ctrl = (int32_t) hist.size();

        std::vector<llama_token> rep = common_tokenize(vocab, "{\"code\": \"unique_anchor_prefix(", false, false);
        hist.insert(hist.end(), rep.begin(), rep.end());
        const llama_token id_last = hist.back();
        hist.pop_back();

        common_speculative_copy_json_index idx_ctrl;
        assert(common_speculative_copy_json_propose(
                jparams, vocab, hist.data(), (int32_t) hist.size(), id_last, 8, n_src_ctrl, &idx_ctrl).empty());
    }

    // 5. Modified prefix + short 12-byte overlap (min_bytes=8 accepts, min_bytes=64 rejects), and interior edit invalidation
    {
        const std::string prompt_edit = "def target_overlap_fn(val):\n    return val * 7 + 1\n";
        std::vector<llama_token> p_edit = common_tokenize(vocab, prompt_edit, false, false);
        const int32_t np = (int32_t) p_edit.size();
        std::vector<llama_token> r_edit = common_tokenize(vocab,
                "{\"code\": \"// brand new header comment\ndef target_overlap_fn(val):", false, false);
        std::vector<llama_token> h_edit = p_edit;
        h_edit.insert(h_edit.end(), r_edit.begin(), r_edit.end());
        const llama_token id_l = h_edit.back();
        h_edit.pop_back();

        common_speculative_copy_json_index idx_ov;
        auto p8 = jparams;
        p8.min_bytes = 8;
        assert(!common_speculative_copy_json_propose(p8, vocab, h_edit.data(), (int32_t) h_edit.size(), id_l, 8, np, &idx_ov).empty());

        auto p64 = jparams;
        p64.min_bytes = 64;
        assert(common_speculative_copy_json_propose(p64, vocab, h_edit.data(), (int32_t) h_edit.size(), id_l, 8, np, &idx_ov).empty());

        // Same-length interior token edit preserving first/mid/last sentinels must invalidate old content:
        //   (a) identical anchor before edit switches continuation from "...999" -> "...8..."
        const std::string p2_str =
            "hdr_start\ndef shared_anchor_fn(val):\n    item = 999\n"
            "    keep_a = 100\n    keep_b = 200\n    keep_c = 300\n    keep_d = 400\n"
            "    return val * 7 + 1\ntail_end";
        std::vector<llama_token> p2 = common_tokenize(vocab, p2_str, false, false);
        const int32_t np2 = (int32_t) p2.size();
        if (np2 >= 8) {
            std::vector<llama_token> r_anchor = common_tokenize(vocab, "{\"code\": \"def shared_anchor_fn(val):\\n", false, false);
            std::vector<llama_token> h_stale = p2;
            h_stale.insert(h_stale.end(), r_anchor.begin(), r_anchor.end());
            const llama_token id_s = h_stale.back();
            h_stale.pop_back();

            common_speculative_copy_json_index idx_int;
            const auto prop_before = common_speculative_copy_json_propose(p8, vocab, h_stale.data(), (int32_t) h_stale.size(), id_s, 12, np2, &idx_int);
            assert(!prop_before.empty());
            assert(detok_no_special(vocab, prop_before).find("999") != std::string::npos);

            // Replace an interior token covering "999" cleanly outside idx 0 / mid / np2-1
            const size_t off_999 = p2_str.find("999");
            assert(off_999 != std::string::npos);
            const int32_t mid = np2 / 2;
            int32_t repl_idx = -1;
            size_t cur_off = 0;
            for (int32_t k = 0; k < np2; ++k) {
                std::string piece;
                speculative_copy_json_detail::token_piece_append(vocab, p2[k], piece);
                const size_t next_off = cur_off + piece.size();
                if (k > 0 && k != mid && k < np2 - 1 && next_off > off_999 && cur_off < off_999 + 3) {
                    repl_idx = k;
                    break;
                }
                cur_off = next_off;
            }
            assert(repl_idx > 0 && repl_idx != mid && repl_idx < np2 - 1);
            std::vector<llama_token> alt = common_tokenize(vocab, "8", false, false);
            assert(!alt.empty() && alt[0] != p2[repl_idx]);
            std::vector<llama_token> p2_mut = p2;
            p2_mut[repl_idx] = alt[0];
            std::vector<llama_token> h_mut = p2_mut;
            h_mut.insert(h_mut.end(), r_anchor.begin(), r_anchor.end());
            h_mut.pop_back();
            const auto prop_after = common_speculative_copy_json_propose(p8, vocab, h_mut.data(), (int32_t) h_mut.size(), id_s, 12, np2, &idx_int);
            assert(!prop_after.empty());
            const std::string after_txt = detok_no_special(vocab, prop_after);
            assert(after_txt.find("999") == std::string::npos);
            assert(after_txt.find('8') != std::string::npos);
            assert(idx_int.indexed_toks[repl_idx] == alt[0]);
        }

        //   (b) interior mutation inside the matched 8-gram tail drops overlap < 8 bytes -> empty proposal
        const std::string p3_str =
            "hdr_start\ndef q9_alpha_z():\n    keep_a = 100\n    keep_b = 200\n    keep_c = 300\n    return 42\ntail_end";
        std::vector<llama_token> p3 = common_tokenize(vocab, p3_str, false, false);
        const int32_t np3 = (int32_t) p3.size();
        if (np3 >= 8) {
            std::vector<llama_token> r3 = common_tokenize(vocab, "{\"code\": \"def q9_alpha_z():", false, false);
            std::vector<llama_token> h3 = p3;
            h3.insert(h3.end(), r3.begin(), r3.end());
            const llama_token id3 = h3.back();
            h3.pop_back();

            common_speculative_copy_json_index idx_int3;
            assert(!common_speculative_copy_json_propose(p8, vocab, h3.data(), (int32_t) h3.size(), id3, 8, np3, &idx_int3).empty());

            const size_t anc_beg = p3_str.find("def q9_alpha_z():");
            const size_t anc_end = anc_beg + std::strlen("def q9_alpha_z():");
            const int32_t mid3 = np3 / 2;
            int32_t repl3 = -1;
            size_t cur3 = 0;
            for (int32_t k = 0; k < np3; ++k) {
                std::string piece;
                speculative_copy_json_detail::token_piece_append(vocab, p3[k], piece);
                const size_t next3 = cur3 + piece.size();
                if (k > 0 && k != mid3 && k < np3 - 1 && next3 > anc_end - 8 && cur3 < anc_end) {
                    repl3 = k;
                    break;
                }
                cur3 = next3;
            }
            assert(repl3 > 0 && repl3 != mid3 && repl3 < np3 - 1);
            std::vector<llama_token> alt3 = common_tokenize(vocab, "!", false, false);
            assert(!alt3.empty() && alt3[0] != p3[repl3]);
            std::vector<llama_token> p3_mut = p3;
            p3_mut[repl3] = alt3[0];
            std::vector<llama_token> h3_mut = p3_mut;
            h3_mut.insert(h3_mut.end(), r3.begin(), r3.end());
            h3_mut.pop_back();
            assert(common_speculative_copy_json_propose(p8, vocab, h3_mut.data(), (int32_t) h3_mut.size(), id3, 8, np3, &idx_int3).empty());
            assert(idx_int3.indexed_toks[repl3] == alt3[0]);
        }
    }

    llama_model_free(model);
}

} // namespace

int main(int argc, char ** argv) {
    const char * vocab_path = argc > 1 ? argv[1] : "models/ggml-vocab-deepseek-coder.gguf";
    test_unescape_and_escape_units();
    test_state_and_cooldown();
    test_bpe_propose(vocab_path);
    printf("test-spec-copy-json: OK\n");
    return 0;
}
