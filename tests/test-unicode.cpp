#include "../src/unicode.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

int main() {
    bool success = true;
    const std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> normalization = {
        {{}, {}},
        {{0x65, 0x301}, {0xE9}},
        {{0xE9}, {0xE9}},
        {{0x212B}, {0xC5}},
        {{0x61, 0x315, 0x300}, {0xE0, 0x315}},
        {{0x61, 0x305, 0x301}, {0x61, 0x305, 0x301}},
        {{0x301, 0x327}, {0x327, 0x301}},
        {{0x1100, 0x1161, 0x11A8}, {0xAC01}},
        {{0xAC01}, {0xAC01}},
        {{0xFB01, 0xFF21}, {0xFB01, 0xFF21}},
        {{0x958}, {0x915, 0x93C}},
        {{0x1D15E}, {0x1D157, 0x1D165}},
    };
    for (const auto & test : normalization) {
        if (unicode_cpts_normalize_nfc(test.first) != test.second || unicode_cpts_normalize_nfc(test.second) != test.second) {
            fprintf(stderr, "unexpected NFC normalization\n");
            success = false;
            break;
        }
    }

    const struct {
        std::string text;
        std::vector<uint32_t> expected;
    } utf8_tests[] = {
        { "\x7f",                 { 0x7f } },
        { "\xc2\x80",             { 0x80 } },
        { "\xdf\xbf",             { 0x7ff } },
        { "\xe0\xa0\x80",         { 0x800 } },
        { "\xef\xbf\xbf",         { 0xffff } },
        { "\xf0\x90\x80\x80",     { 0x10000 } },
        { "\xf4\x8f\xbf\xbf",     { 0x10ffff } },
        // Invalid-input cases preserve the existing recovery behavior: one U+FFFD per byte.
        { "\xc0\xa0",             { 0xfffd, 0xfffd } },
        { "\xc1\xbf",             { 0xfffd, 0xfffd } },
        { "\xe0\x80\xa0",         { 0xfffd, 0xfffd, 0xfffd } },
        { "\xe0\x9f\xbf",         { 0xfffd, 0xfffd, 0xfffd } },
        { "\xf0\x80\x80\xa0",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf0\x8f\xbf\xbf",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf4\x90\x80\x80",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf5\x80\x80\x80",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf7\xbf\xbf\xbf",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xe2\x80",             { 0xfffd, 0xfffd } },
    };

    for (const auto & test : utf8_tests) {
        auto expected = test.expected;
        expected.insert(expected.begin(), 'a');
        expected.push_back('b');
        if (unicode_cpts_from_utf8("a" + test.text + "b") != expected) {
            fprintf(stderr, "unexpected UTF-8 decoding for bytes:");
            for (const unsigned char byte : test.text) {
                fprintf(stderr, " %02x", byte);
            }
            fprintf(stderr, "\n");
            success = false;
        }
    }

    const std::vector<std::string> regex_exprs = {
        "[~][A-Za-z]+| ?[\\p{S}]+|\\s+",
    };
    const std::vector<std::string> expected = { " ~", "foo" };
    const auto actual = unicode_regex_split(" ~foo", regex_exprs, false);

    if (actual != expected) {
        fprintf(stderr, "unexpected split:");
        for (const auto & piece : actual) {
            fprintf(stderr, " [%s]", piece.c_str());
        }
        fprintf(stderr, "\n");
        success = false;
    }

    // GPT4O pre-tokenizer: hand-written splitter, must equal the std::regex path (same regex wrapped in (?:...)
    // is not recognised by the dispatcher, so it takes the std::regex path); keep in sync with llama-vocab.cpp
    {
        const std::string gpt4o = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        const struct {
            std::string text;
            std::vector<std::string> expected;
        } gpt4o_tests[] = {
            { "Hello world!",      { "Hello", " world", "!" } },
            { "getUserByID",       { "get", "User", "By", "ID" } },
            { "HTTPServer don'T",  { "HTTPServer", " don'T" } },
            { "12345 x\n\n  y",    { "123", "45", " x", "\n\n", " ", " y" } },
            { "a//\n/b",           { "a", "//\n/", "b" } },
            { std::string(1 << 15, 'x'), { std::string(1 << 15, 'x') } }, // long run: overflows the std::regex path's stack
        };
        const char * generic = getenv("LLAMA_TOKENIZER_GENERIC_REGEX");
        for (const auto & test : gpt4o_tests) {
            if (generic != nullptr && atoi(generic) != 0 && test.text.size() > 4096) {
                continue; // the kill switch selects std::regex, which recurses once per character
            }
            const auto actual = unicode_regex_split(test.text, { gpt4o }, false);
            if (actual != test.expected) {
                fprintf(stderr, "unexpected gpt4o split:");
                for (const auto & piece : actual) {
                    fprintf(stderr, " [%s]", piece.c_str());
                }
                fprintf(stderr, "\n");
                success = false;
            }
        }
        // edge classes: marks, Nl/Mn with case bits, unassigned, non-ASCII whitespace, contractions, CJK, emoji
        const std::string edge[] = {
            "\xe2\x85\xab" "abc \xe2\x85\xa0'S", "a\xcd\x85" "b \xcd\x85x", "\xcd\xb8" "x \xee\x80\x80" "y",
            "\xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87 \xcc\x81" "A\xcc\x81" "b",
            "x\xc2\xa0\xc2\xa0y\xe3\x80\x80\n\r\x0b z", "\xc7\x85" "emal'LL O'Neil'RE", "\xe4\xbd\xa0\xe5\xa5\xbd 12\xd9\xa3\xd9\xa4",
            "\xf0\x9f\x98\x80\xe2\x80\x8d\xf0\x9f\x91\x8d" "!? /\n", "\x1c\x1d x \x7f\x01" "y", "  \t\n  a  ",
        };
        for (const auto & text : edge) {
            if (unicode_regex_split(text, { gpt4o }, false) != unicode_regex_split(text, { "(?:" + gpt4o + ")" }, false)) {
                fprintf(stderr, "gpt4o splitter differs from std::regex for:");
                for (const unsigned char byte : text) {
                    fprintf(stderr, " %02x", byte);
                }
                fprintf(stderr, "\n");
                success = false;
            }
        }
    }

    // flint pre-tokenizer: the std::regex fallback recurses per whitespace char and overflows the stack
    const std::vector<std::string> flint_exprs = {
        "\\p{N}{1,3}",
        "[一-龥぀-ゟ゠-ヿ]+",
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    };
    // the 1M-newline case only overflows on musl-sized stacks; on glibc it passes with the std::regex fallback too
    const struct {
        std::string text;
        std::vector<std::string> expected;
    } flint_tests[] = {
        { "abc" + std::string(1000000, '\n') + "def", { "abc", std::string(1000000, '\n'), "def" } },
        { "a  b",              { "a", " ", " b" } },
        { "ABCdef's tail",     { "ABCdef's", " tail" } },
        { "1234567",           { "123", "456", "7" } },
        { "你好world",          { "你好", "world" } },
        { "it'ſ",              { "it", "'ſ" } },
        { "123don't",          { "123", "don't" } },
        { "123don'",           { "123", "don", "'" } },
        { "hi .\n",            { "hi", " .\n" } },
        { "a\x01 b",           { "a", "\x01", " b" } },
        { "a  ",               { "a", "  " } },
        { "a1b22c333",         { "a", "1", "b", "22", "c", "333" } },
        { "getUserByID",       { "get", "User", "By", "ID" } },
        { "AbC",               { "Ab", "C" } },
        { "aBc",               { "a", "Bc" } },
        { "ABC",               { "ABC" } },
        { "\u0301" "B",        { "\u0301", "B" } },
        { "getUserByID HTTPServer ÀbcDÉf", { "get", "User", "By", "ID", " HTTPServer", " Àbc", "DÉf" } },
    };
    // run on a worker thread: musl gives pthreads a small stack, where the std::regex fallback overflows
    bool flint_success = true;
    std::thread flint_thread([&] {
        for (const auto & test : flint_tests) {
            const auto actual = unicode_regex_split(test.text, flint_exprs, false);
            if (actual != test.expected) {
                fprintf(stderr, "unexpected flint split:");
                for (const auto & piece : actual) {
                    fprintf(stderr, " [%s]", piece.c_str());
                }
                fprintf(stderr, "\n");
                flint_success = false;
            }
        }
    });
    flint_thread.join();
    success &= flint_success;

    const auto check_splits = [&success] (
            const char * name,
            const std::vector<std::string> & exprs,
            const std::vector<std::pair<std::string, std::vector<std::string>>> & tests) {
        for (const auto & test : tests) {
            const auto actual = unicode_regex_split(test.first, exprs, false);
            if (actual != test.second) {
                fprintf(stderr, "unexpected %s split:", name);
                for (const auto & piece : actual) {
                    fprintf(stderr, " [%s]", piece.c_str());
                }
                fprintf(stderr, "\n");
                success = false;
            }
        }
    };

    // \p{N}: each digit is its own chunk
    const std::vector<std::string> digit_exprs = {
        "\\p{N}",
    };
    check_splits("digit", digit_exprs, {
        { "a1b22",   { "a", "1", "b", "2", "2" } },
        { "a١٢٣b",   { "a", "١", "٢", "٣", "b" } },
    });

    // \p{N}+: whole digit runs
    const std::vector<std::string> digit_run_exprs = {
        "\\p{N}+",
    };
    check_splits("digit_run", digit_run_exprs, {
        { "a1b22",   { "a", "1", "b", "22" } },
        { "a١٢٣b",   { "a", "١٢٣", "b" } },
    });

    // youtu first pattern: one run per character class
    const std::vector<std::string> youtu_exprs = {
        "[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+",
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "\\p{N}",
    };
    check_splits("youtu", youtu_exprs, {
        { "가나！",   { "가나", "！" } },    // adjacent runs of two classes
        { "a가나",    { "a", "가나" } },     // gap before a run
        { "가！나",   { "가", "！", "나" } },  // Hangul next to fullwidth punctuation
        { "、　、",   { "、", "　", "、" } },  // U+3000 is whitespace, not punctuation
    });

    // minicpm5: a modified list end to end, both digit alternatives are standalone entries
    const std::vector<std::string> minicpm5_exprs = {
        "\\p{N}{1,3}",
        "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "\\p{N}+",
    };
    check_splits("minicpm5", minicpm5_exprs, {
        { "1234567",  { "123", "456", "7" } },
        { "a1b22",    { "a", "1", "b", "22" } },
        { "don't123", { "don", "'t", "123" } },
    });

    return success ? 0 : 1;
}
