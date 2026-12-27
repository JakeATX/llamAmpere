#include "tests.h"

#include "peg-parser.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// deterministic on every platform, unlike the std distributions
struct test_rng {
    uint64_t state;

    explicit test_rng(uint64_t seed) : state(seed) {}

    uint32_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(state >> 33);
    }

    size_t range(size_t lo, size_t hi) { return lo + next() % (hi - lo + 1); }
};

// The AST under ids as a string. A partial node that ends at ast_end is printed as ending at end, which is how a parse from scratch extends the open nodes after try_extend_tail.
static void ast_signature(const common_peg_ast_arena & arena, const std::vector<common_peg_ast_id> & ids, size_t ast_end,
                          size_t end, std::string & out) {
    for (auto id : ids) {
        const auto & node     = arena.get(id);
        const size_t node_end = node.is_partial && node.end == ast_end ? end : node.end;
        out += "(" + node.rule + "|" + node.tag + "|" + std::to_string(node.start) + "-" + std::to_string(node_end);
        if (node.is_partial) {
            out += "~";
        }
        for (const auto & inv : node.invalid_utf8) {
            out += "!" + std::to_string(inv.pos) + ":" + std::to_string(inv.len);
        }
        ast_signature(arena, node.children, ast_end, end, out);
        out += ")";
    }
}

static std::string ast_signature(const common_peg_ast_arena & arena, const std::vector<common_peg_ast_id> & ids,
                                 size_t ast_end = 0, size_t end = 0) {
    std::string out;
    ast_signature(arena, ids, ast_end, end, out);
    return out;
}

struct stream_stats {
    size_t chunks   = 0;
    size_t extended = 0;
};

struct parse_outcome {
    bool                    threw = false;
    common_peg_parse_result result;
    std::string             signature;
};

static parse_outcome parse_from_scratch(const common_peg_arena & parser, const std::string & text,
                                        const std::vector<llama_token> & tokens, common_peg_parse_flags flags) {
    common_peg_parse_context ctx(text, tokens, flags);
    parse_outcome out;
    try {
        out.result    = parser.parse(ctx);
        out.signature = ast_signature(ctx.ast, out.result.nodes);
    } catch (const common_peg_recursion_error &) {
        out.threw = true;
    }
    return out;
}

// Feeds input in chunks of the given sizes and checks after every check_every-th chunk and the last one that the streaming parse gives the result and AST a parse from scratch of the same prefix gives
static bool check_stream(testing & t, const common_peg_arena & parser, const std::string & input,
                         const std::vector<llama_token> & tokens, const std::vector<size_t> & sizes, stream_stats & stats,
                         size_t check_every = 1) {
    const auto flags = COMMON_PEG_PARSE_FLAG_LENIENT;

    common_peg_parse_context ctx(std::string(), std::vector<llama_token>(), flags);
    common_peg_stream_memo   memo;

    std::vector<common_peg_ast_id> open_nodes;
    size_t                         ast_end = 0;
    bool                           open    = false;

    size_t pos = 0;
    for (size_t i = 0; pos < input.size(); ++i) {
        const size_t n = std::min(sizes[i % sizes.size()], input.size() - pos);
        if (tokens.empty()) {
            ctx.append_input(std::string_view(input).substr(pos, n));
        } else {
            ctx.append_input(std::string_view(input).substr(pos, n),
                             std::vector<llama_token>(tokens.begin() + pos, tokens.begin() + pos + n));
        }
        pos += n;
        stats.chunks++;

        const bool check    = i % check_every == 0 || pos == input.size();
        const auto expected = check ? parse_from_scratch(parser, input.substr(0, pos),
                                                         tokens.empty() ? tokens : std::vector<llama_token>(tokens.begin(), tokens.begin() + pos), flags) :
                                      parse_outcome();

        size_t new_end = 0;
        if (open && parser.try_extend_tail(ctx, memo, new_end)) {
            stats.extended++;
            if (!check) {
                continue;
            }
            const auto actual = ast_signature(ctx.ast, open_nodes, ast_end, new_end);
            if (expected.threw || !expected.result.need_more_input() || expected.result.end != new_end ||
                expected.signature != actual) {
                t.out << "tail extension differs at " + std::to_string(pos) + " bytes:\n  expected " +
                      (expected.threw ? std::string("recursion error") : expected.signature) + "\n  actual   " + actual << "\n";
                return false;
            }
            continue;
        }

        parse_outcome actual;
        try {
            actual.result    = parser.parse_streaming(ctx, memo);
            actual.signature = ast_signature(ctx.ast, actual.result.nodes);
        } catch (const common_peg_recursion_error &) {
            actual.threw = true;
        }

        const bool same = !check ||
                          (expected.threw == actual.threw &&
                           (expected.threw || (expected.result.type == actual.result.type && expected.result.end == actual.result.end &&
                                               expected.result.invalid_utf8.size() == actual.result.invalid_utf8.size() &&
                                               expected.signature == actual.signature)));
        if (!same) {
            t.out << "streaming parse differs at " + std::to_string(pos) + " bytes:\n  expected " +
                  common_peg_parse_result_type_name(expected.result.type) + " end " + std::to_string(expected.result.end) + " " +
                  (expected.threw ? std::string("recursion error") : expected.signature) + "\n  actual   " +
                  common_peg_parse_result_type_name(actual.result.type) + " end " + std::to_string(actual.result.end) + " " +
                  (actual.threw ? std::string("recursion error") : actual.signature) << "\n";
            return false;
        }

        open       = !actual.threw && actual.result.need_more_input();
        open_nodes = actual.result.nodes;
        ast_end    = actual.result.end;
    }

    // the final parse of a complete input keeps the memo of the partial ones
    const auto complete = flags | COMMON_PEG_PARSE_FLAG_COMPLETE;
    const auto expected = parse_from_scratch(parser, input, tokens, complete);
    ctx.flags           = complete;
    parse_outcome actual;
    try {
        actual.result    = parser.parse_streaming(ctx, memo);
        actual.signature = ast_signature(ctx.ast, actual.result.nodes);
    } catch (const common_peg_recursion_error &) {
        actual.threw = true;
    }
    if (expected.threw != actual.threw ||
        (!expected.threw && (expected.result.type != actual.result.type || expected.result.end != actual.result.end ||
                             expected.signature != actual.signature))) {
        t.out << "final parse differs:\n  expected " + (expected.threw ? std::string("recursion error") : expected.signature) +
                     "\n  actual   " + (actual.threw ? std::string("recursion error") : actual.signature) << "\n";
        return false;
    }
    return true;
}

// one byte, one token sized (3-5 bytes) and random 1-64 byte chunks
static void check_all_chunkings(testing & t, const common_peg_arena & parser, const std::string & input,
                                const std::vector<llama_token> & tokens = {}, stream_stats * total = nullptr) {
    // keep the parses from scratch to a few thousand per input
    const size_t check_every = std::max<size_t>(1, input.size() / 2048);

    stream_stats stats;
    t.assert_true("1-byte chunks", check_stream(t, parser, input, tokens, { 1 }, stats, check_every));
    t.assert_true("3-5 byte chunks", check_stream(t, parser, input, tokens, { 3, 4, 5, 4 }, stats, std::max<size_t>(1, check_every / 4)));

    test_rng            rng(input.size() * 7919 + 17);
    std::vector<size_t> sizes(97);
    for (auto & s : sizes) {
        s = rng.range(1, 64);
    }
    t.assert_true("random chunks", check_stream(t, parser, input, tokens, sizes, stats, std::max<size_t>(1, check_every / 32)));
    if (total) {
        total->chunks += stats.chunks;
        total->extended += stats.extended;
    }
}

static std::string repeat_text(const std::string & piece, size_t count) {
    std::string out;
    out.reserve(piece.size() * count);
    for (size_t i = 0; i < count; ++i) {
        out += piece;
    }
    return out;
}

void test_incremental(testing & t) {
    t.test("until with false starts", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            return p.tag("body", p.until("</end>")) + p.literal("</end>") + p.tag("tail", p.rest());
        });
        const std::string text = "some <text with </e and </en and </en d and <</end>" + repeat_text("filler </ ", 8) + "</end>after";
        check_all_chunkings(t, parser, text);
        check_all_chunkings(t, parser, repeat_text("ab</en", 40) + "</end>");
    });

    t.test("final parse ending inside a delimiter", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            return p.tag("body", p.until("</end>")) + p.optional(p.literal("</end>") + p.tag("tail", p.until_one_of({ "<x>", "<yz>" })));
        });
        check_all_chunkings(t, parser, repeat_text("a long body </e ", 20) + "</en");
        check_all_chunkings(t, parser, repeat_text("a long body </e ", 20) + "</end>" + repeat_text("tail <x <y ", 10) + "<y");
    });

    t.test("until one of many delimiters", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            auto item = p.tag("text", p.until_one_of({ "</a>", "</b>", "</abc>" })) + (p.literal("</a>") | p.literal("</b>") | p.literal("</abc>"));
            return p.zero_or_more(item) + p.tag("rest", p.rest());
        });
        check_all_chunkings(t, parser, repeat_text("hello </ab world </ab</a>x</b>yy</abc></abz</b>", 12));
    });

    t.test("until over invalid and split UTF-8", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            return p.tag("body", p.until("<stop>")) + p.literal("<stop>") + p.tag("tail", p.until("<stop>"));
        });
        const std::string text = "caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80 bad \xFF\xFE here \xC3 x \xE4\xBD y" +
                                 repeat_text("\xF0\x9F\x98\x80\xC3\xA9", 20) + "<stop>" + repeat_text("\xE2\x82\xAC\x80", 10);
        check_all_chunkings(t, parser, text);
    });

    t.test("until with token delimiters", [](testing & t) {
        common_peg_tokens specials;
        specials.ids.emplace("<tool>", 5);
        specials.ids.emplace("</tool>", 6);
        specials.tokens.emplace(5, common_peg_token{ "<tool>", LLAMA_TOKEN_ATTR_CONTROL });
        specials.tokens.emplace(6, common_peg_token{ "</tool>", LLAMA_TOKEN_ATTR_CONTROL });

        common_peg_parser_builder p(specials);
        auto item = p.tag("text", p.until(p.token("<tool>"))) + p.token("<tool>") + p.tag("call", p.until(p.token("</tool>"))) + p.token("</tool>");
        p.set_root(p.zero_or_more(item) + p.tag("rest", p.rest()));
        auto parser = p.build();

        // "<tool>" in plain text is not the special token, so it does not end the text
        std::string              text;
        std::vector<llama_token> tokens;
        auto add_plain = [&](const std::string & s) {
            text += s;
            tokens.insert(tokens.end(), s.size(), 1000);
        };
        auto add_special = [&](const std::string & s, llama_token id) {
            text += s;
            tokens.push_back(id);
            tokens.insert(tokens.end(), s.size() - 1, LLAMA_TOKEN_NULL);
        };
        for (int i = 0; i < 6; ++i) {
            add_plain("prose with a fake <tool> tag and </tool> too ");
            add_special("<tool>", 5);
            add_plain("{\"a\": " + std::to_string(i) + "}");
            add_special("</tool>", 6);
        }
        add_plain("done");
        check_all_chunkings(t, parser, text, tokens);
    });

    t.test("json strings with escapes", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            return p.zero_or_more(p.tag("value", p.json()) + p.space()) + p.end();
        });
        const std::string text =
            R"({"text": "line\nbreak \"quoted\" back\\slash tab\t caf\u00e9 \u4f60\u597d emoji \ud83d\ude80 \/ end", "n": [1, -2.5e3, true, null]} )" +
            std::string(R"(["\u00E9\u00e9\u00e9", "plain )") + repeat_text("abcdefgh ", 30) + R"("] )" + R"("unterminated \u00)";
        check_all_chunkings(t, parser, text);
    });

    t.test("unbounded chars", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            return p.zero_or_more(p.tag("word", p.chars("a-z")) + p.tag("num", p.chars("0-9", 0, -1)) + p.optional(p.literal(" ")));
        });
        check_all_chunkings(t, parser, repeat_text("abcdefghij", 20) + "123 " + repeat_text("xyz", 50) + repeat_text("9", 70) + " end");
    });

    t.test("repetition with many iterations", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            auto item = p.rule("item", p.tag("ab", p.literal("ab")) | p.tag("cd", p.literal("cd") + p.optional(p.literal("!"))));
            return p.tag("list", p.zero_or_more(item)) + p.tag("rest", p.rest());
        });
        check_all_chunkings(t, parser, repeat_text("abcdcd!ab", 300) + "zz");
    });

    t.test("recursion depth near the limit", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            p.rule("number", p.chars("0-9"));
            p.rule("list", p.literal("[") + p.ref("value") + p.zero_or_more(p.literal(",") + p.ref("value")) + p.literal("]"));
            return p.rule("value", p.ref("number") | p.ref("list"));
        });
        for (size_t depth : { 30, 62, 63, 64, 65, 70 }) {
            std::string text = repeat_text("[1,", depth) + "7" + repeat_text("]", depth);
            check_all_chunkings(t, parser, text);
        }
        // the first branch parses value at depth 0 and fails after it, the second reaches the same value 3 levels deeper, where reusing the first parse would hide the recursion error
        auto backtracking = build_peg_parser([](common_peg_parser_builder & p) {
            p.rule("number", p.chars("0-9"));
            p.rule("list", p.literal("[") + p.ref("value") + p.zero_or_more(p.literal(",") + p.ref("value")) + p.literal("]"));
            p.rule("value", p.ref("number") | p.ref("list"));
            return p.choice({ p.literal("[[[") + p.ref("value") + p.literal("!"), p.ref("value") }) + p.end();
        });
        for (size_t depth : { 20, 58, 60, 61, 62 }) {
            check_all_chunkings(t, backtracking, repeat_text("[", depth + 3) + "1" + repeat_text("]", depth + 3));
        }
        // deep siblings: each reused subtree must be checked against the level it is reused at
        check_all_chunkings(t, parser, "[" + repeat_text(repeat_text("[", 30) + "1" + repeat_text("]", 30) + ",", 4) + "[" +
                                           repeat_text("[", 63) + "2" + repeat_text("]", 63) + "]");
    });

    t.test("choice backtracking", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            auto a = p.tag("a", p.literal("<call>") + p.until("</call>") + p.literal("</call>"));
            auto b = p.tag("b", p.literal("<ca") + p.chars("a-z"));
            auto c = p.tag("c", p.until("<"));
            return p.zero_or_more(a | b | c | p.tag("lt", p.literal("<"))) + p.end();
        });
        check_all_chunkings(t, parser, repeat_text("text <call>x < y</call> <cab more <calx <call>open", 5) + "</call>");
    });

    t.test("peek, negate and atomic", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            auto tagged  = p.peek(p.literal("<t>")) + p.literal("<t>") + p.atomic(p.tag("inner", p.until("</t>"))) + p.literal("</t>");
            auto plain   = p.zero_or_more(p.negate(p.literal("<t>")) + p.any());
            auto section = p.tag("tagged", tagged) | p.tag("plain", p.one_or_more(p.negate(p.literal("<t>")) + p.any()));
            return p.zero_or_more(section) + plain + p.end();
        });
        check_all_chunkings(t, parser, repeat_text("prose < t> <t>inside </ t></t>", 8) + "<t>tail");
    });

    t.test("through", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            auto body = p.through(p.tag("body", p.until_one_of({ "</a>", "</b>" })), { { p.literal("</a>"), p.literal("x") }, { p.literal("</b>") } }, true);
            return p.zero_or_more(p.tag("item", body)) + p.tag("rest", p.rest());
        });
        check_all_chunkings(t, parser, repeat_text("one </a>y two </a>x three</b>", 10) + "open </a");
    });

    t.test("buffer growth past 32KB", [](testing & t) {
        auto parser = build_peg_parser([](common_peg_parser_builder & p) {
            auto think   = p.literal("<think>") + p.tag("reasoning", p.until("</think>")) + p.literal("</think>");
            auto call    = p.literal("<call>") + p.tag("args", p.json()) + p.literal("</call>");
            auto content = p.tag("content", p.until("<call>"));
            return p.optional(think) + content + p.zero_or_more(call + p.space()) + p.end();
        });

        std::string text = "<think>" + repeat_text("Let me think about this step by step. ", 300) + "</think>" +
                           repeat_text("Here is a long answer with some prose. ", 400) + "<call>{\"path\": \"a.txt\", \"content\": \"";
        text += repeat_text("line of file content with \\\"quotes\\\" and \\\\n escapes\\n", 200);
        text += "\"}</call>";
        t.assert_true("over 32KB", text.size() > 32 * 1024);

        stream_stats stats;
        check_all_chunkings(t, parser, text, {}, &stats);
        // most chunks only extend the open text, or the memo is not doing its job
        t.assert_true("tail extension used for most chunks", stats.extended * 2 > stats.chunks);
    });
}
