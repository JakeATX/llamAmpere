// GPT4O pre-tokenizer split identity across platforms (INKSPLIT-WIN, CI only).
// usage: test-gpt4o-fuzz N seed [files...]
// For N deterministic random strings (std::mt19937 raw output only, so the same on every compiler) plus each file read
// in binary, splits with the dispatcher regex (custom splitter unless LLAMA_TOKENIZER_GENERIC_REGEX=1) and with the same
// regex wrapped in (?:...) (always the std::regex path). Prints per-item FNV-1a 64 hashes of the joined split
// ("piece\x1f" ...), a digest per path, and the count of items where the two paths differ. Exit 1 if any differ.
#include "../src/unicode.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static const std::string GPT4O = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static void put_cpt(std::string & s, uint32_t c) {
    if (c < 0x80) { s += (char) c; }
    else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
    else { s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
}

static uint64_t fnv(const std::vector<std::string> & v) {
    uint64_t h = 1469598103934665603ULL;
    for (const auto & p : v) {
        for (unsigned char c : p) { h ^= c; h *= 1099511628211ULL; }
        h ^= 0x1f; h *= 1099511628211ULL;
    }
    return h;
}

// codepoint pools: ASCII letters/digits/punct/space, \r \n \t, contractions, Latin-1/Latin Ext, Greek, Cyrillic,
// combining marks, CJK, Hiragana, Arabic, Devanagari (+ marks), emoji, NBSP / ideographic space, Nl (Roman numerals)
static uint32_t pick(std::mt19937 & r) {
    static const uint32_t ranges[][2] = {
        {'a','z'},{'A','Z'},{'0','9'},{' ',' '},{' ',' '},{'!','/'},{':','@'},{'[','`'},{'{','~'},{'\n','\n'},{'\r','\r'},
        {'\t','\t'},{'\'','\''},{0xC0,0x24F},{0x370,0x3FF},{0x400,0x4FF},{0x300,0x36F},{0x4E00,0x4E80},{0x3040,0x309F},
        {0x600,0x6FF},{0x900,0x97F},{0x1F600,0x1F64F},{0xA0,0xA0},{0x3000,0x3000},{0x2160,0x2188},{0x2000,0x200A},{0xFF10,0xFF5A},
    };
    const uint32_t n = sizeof(ranges) / sizeof(ranges[0]);
    const uint32_t k = r() % n;
    return ranges[k][0] + r() % (ranges[k][1] - ranges[k][0] + 1);
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s N seed [files...]\n", argv[0]); return 2; }
    const long N = atol(argv[1]);
    std::mt19937 r((uint32_t) atol(argv[2]));
    std::vector<std::string> items;
    for (long i = 0; i < N; ++i) {
        std::string s;
        const uint32_t len = 1 + r() % 120;
        static const char * con[] = {"'s","'T","'re","'VE","'m","'ll","'D","n't"};
        for (uint32_t j = 0; j < len; ++j) {
            if (r() % 16 == 0) { s += con[r() % 8]; } else { put_cpt(s, pick(r)); }
        }
        items.push_back(s);
    }
    for (int a = 3; a < argc; ++a) {
        std::ifstream f(argv[a], std::ios::binary); std::stringstream ss; ss << f.rdbuf();
        std::string t = ss.str();
        for (size_t o = 0; o < t.size(); o += 2000) { items.push_back(t.substr(o, 2000)); } // chunk: the std::regex path recurses per char
    }
    uint64_t dA = 1469598103934665603ULL, dB = dA; long diff = 0, bad_utf8 = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        // each path in its own try: a throw (MSVC std::regex caps its recursion and throws on long matches; a chunk cut
        // inside a UTF-8 sequence throws on both) gets hash 0, an ERR line, and counts as a difference when only one throws
        std::vector<std::string> a, b; bool ea = false, eb = false;
        try { a = unicode_regex_split(items[i], { GPT4O }, false); } catch (const std::exception & e) { ea = true; fprintf(stdout, "ERR item %zu A %s\n", i, e.what()); }
        try { b = unicode_regex_split(items[i], { "(?:" + GPT4O + ")" }, false); } catch (const std::exception & e) { eb = true; fprintf(stdout, "ERR item %zu B %s\n", i, e.what()); }
        if (ea && eb) { ++bad_utf8; }
        const uint64_t ha = ea ? 0 : fnv(a), hb = eb ? 0 : fnv(b);
        dA = (dA ^ ha) * 1099511628211ULL; dB = (dB ^ hb) * 1099511628211ULL;
        if (ha != hb) { ++diff; if (diff <= 5) { fprintf(stdout, "DIFF item %zu\n", i); } }
        fprintf(stdout, "ITEM %zu %016llx %016llx\n", i, (unsigned long long) ha, (unsigned long long) hb);
        if (i % 1000 == 0) { fflush(stdout); }
    }
    const char * g = getenv("LLAMA_TOKENIZER_GENERIC_REGEX");
    fprintf(stdout, "SUMMARY items %zu both_threw %ld generic_env %s digest_dispatch %016llx digest_stdregex %016llx differ %ld\n",
            items.size(), bad_utf8, g ? g : "unset", (unsigned long long) dA, (unsigned long long) dB, diff);
    return diff ? 1 : 0;
}
