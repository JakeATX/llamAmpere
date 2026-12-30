// Built-in draft vocabulary shortlists (--spec-draft-vocab-map auto).
// Without arguments: checks the embedded bitmaps against their headers and the "auto[:N]" parser.
// With GGUF paths: loads each vocabulary only, computes the tokenizer fingerprint and reports which built-in
// list `auto` picks; `--expect NAME` makes a mismatch fail (use it to prove a new quant maps to its family).
#include "../src/llama-mtp-vocab-builtin.h"
#include "../src/llama-ext.h"
#include "llama.h"
#include "ggml.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

static void check_parse() {
    int64_t n = -1;
    GGML_ASSERT(llama_mtp_vocab_parse_auto("auto", n) && n == 0);
    GGML_ASSERT(llama_mtp_vocab_parse_auto("auto:32768", n) && n == 32768);
    GGML_ASSERT(!llama_mtp_vocab_parse_auto("auto:", n));
    GGML_ASSERT(!llama_mtp_vocab_parse_auto("auto:0", n));
    GGML_ASSERT(!llama_mtp_vocab_parse_auto("auto:12x", n));
    GGML_ASSERT(!llama_mtp_vocab_parse_auto("automatic", n));
    GGML_ASSERT(!llama_mtp_vocab_parse_auto("docs/mtp-vocab/atx_65536.txt", n));
    GGML_ASSERT(!llama_mtp_vocab_parse_auto(nullptr, n));
}

static void check_builtins() {
    int n_lists = 0;
    for (const llama_mtp_vocab_builtin * b = llama_mtp_vocab_builtins(); b->name != nullptr; ++b, ++n_lists) {
        const auto ids = llama_mtp_vocab_builtin_ids(*b);
        GGML_ASSERT((int64_t) ids.size() == b->n_sel);
        for (size_t i = 1; i < ids.size(); ++i) {
            GGML_ASSERT(ids[i - 1] < ids[i]);
        }
        GGML_ASSERT(ids.front() >= 0 && ids.back() < b->n_vocab);
        // find() returns this entry when asked for its exact size
        GGML_ASSERT(llama_mtp_vocab_builtin_find(b->tok_fp, b->n_vocab, b->arch, b->n_sel) == b);
        // a different architecture, vocabulary size or fingerprint never matches
        GGML_ASSERT(llama_mtp_vocab_builtin_find(b->tok_fp, b->n_vocab, "llama", 0) == nullptr || std::strcmp(b->arch, "llama") == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(b->tok_fp, b->n_vocab + 1, b->arch, 0) == nullptr);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(b->tok_fp ^ 1, b->n_vocab, b->arch, 0) == nullptr);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(b->tok_fp, b->n_vocab, b->arch, b->n_sel + 1) == nullptr);
        printf("built-in %-20s %-12s %-8s fp %016" PRIx64 " %6lld of %lld tokens, ids %d..%d\n", b->name, b->family, b->arch,
               b->tok_fp, (long long) b->n_sel, (long long) b->n_vocab, ids.front(), ids.back());
    }
    GGML_ASSERT(n_lists > 0);

    // the preferred size is 65,536 when the family has it
    const llama_mtp_vocab_builtin * b0 = llama_mtp_vocab_builtins();
    const llama_mtp_vocab_builtin * pick = llama_mtp_vocab_builtin_find(b0->tok_fp, b0->n_vocab, b0->arch, 0);
    GGML_ASSERT(pick != nullptr);
    bool has_64k = false;
    for (const llama_mtp_vocab_builtin * b = b0; b->name != nullptr; ++b) {
        has_64k |= b->tok_fp == b0->tok_fp && b->n_vocab == b0->n_vocab && std::strcmp(b->arch, b0->arch) == 0 && b->n_sel == 65536;
    }
    GGML_ASSERT(!has_64k || pick->n_sel == 65536);

    // Flash-Next (qwen4exp) shares tokenizer fingerprint 4f951848e41f4b37 with Qwen3.8-27B.
    // auto must pick the 65,536 list for qwen4exp and must not hand that row to qwen35.
    const llama_mtp_vocab_builtin * flash = llama_mtp_vocab_builtin_find(0x4f951848e41f4b37ULL, 248320, "qwen4exp", 0);
    GGML_ASSERT(flash != nullptr && std::strcmp(flash->arch, "qwen4exp") == 0 && flash->n_sel == 65536);
    const llama_mtp_vocab_builtin * q35 = llama_mtp_vocab_builtin_find(0x4f951848e41f4b37ULL, 248320, "qwen35", 0);
    GGML_ASSERT(q35 != nullptr && std::strcmp(q35->arch, "qwen35") == 0 && q35->n_sel == 65536);
    GGML_ASSERT(flash != q35);
    // A shared tokenizer does not imply a shared generation/proposal ranking.
    GGML_ASSERT(llama_mtp_vocab_builtin_ids(*flash) != llama_mtp_vocab_builtin_ids(*q35));
    const llama_mtp_vocab_builtin * flash32 = llama_mtp_vocab_builtin_find(0x4f951848e41f4b37ULL, 248320, "qwen4exp", 32768);
    GGML_ASSERT(flash32 != nullptr && flash32->n_sel == 32768 && std::strcmp(flash32->arch, "qwen4exp") == 0);
}

static void check_ordered() {
    const uint64_t fp = 0x4f951848e41f4b37ULL;
    const auto * b = llama_mtp_vocab_builtin_find(fp, 248320, "qwen35", 24576);
    GGML_ASSERT(b != nullptr && b->ordered_ids != nullptr && b->hex == nullptr);
    const auto ids = llama_mtp_vocab_builtin_ids(*b);
    GGML_ASSERT(ids.size() == 24576);
    GGML_ASSERT(ids.front() == 0 && ids[22527] == 248076 && ids[22528] == 399 && ids.back() == 246696);
    llama_fnv1a64 h;
    for (const int32_t id : ids) {
        const uint8_t bytes[] = { uint8_t(id), uint8_t(id >> 8), uint8_t(id >> 16), uint8_t(id >> 24) };
        h.add(bytes, sizeof(bytes));
    }
    // Hash every id in order as LE32, including the last 2048 hot slots.
    GGML_ASSERT(h.h == 0x7328d4051c382504ULL);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp, 248320, "qwen35", 0)->n_sel == 65536);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp, 248320, "qwen4exp", 24576) == nullptr);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp, 248320, "llama", 24576) == nullptr);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp, 248320, nullptr, 24576) == nullptr);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp ^ 1, 248320, "qwen35", 24576) == nullptr);
    GGML_ASSERT(llama_mtp_vocab_builtin_find(fp, 248321, "qwen35", 24576) == nullptr);
    int32_t n_hot = -1;
    GGML_ASSERT(llama_mtp_vocab_builtin_find_rm24h(fp, 248320, "qwen35", n_hot) == b && n_hot == 2048);
    const auto * flash = llama_mtp_vocab_builtin_find_rm24h(fp, 248320, "qwen4exp", n_hot);
    GGML_ASSERT(flash != nullptr && flash->n_sel == 65536 && n_hot == 0);
    GGML_ASSERT(llama_mtp_vocab_builtin_find_rm24h(fp ^ 1, 248320, "qwen35", n_hot) == nullptr && n_hot == 0);
    GGML_ASSERT(llama_mtp_vocab_builtin_find_rm24h(fp, 248321, "qwen35", n_hot) == nullptr && n_hot == 0);
    GGML_ASSERT(llama_mtp_vocab_builtin_find_rm24h(fp, 248320, "llama", n_hot) == nullptr && n_hot == 0);
    // by the tokenizer alone: Qwen3.6-35B-A3B (qwen35moe) shares it and has no list of its own
    GGML_ASSERT(llama_mtp_vocab_builtin_find_rm24h(fp, 248320, "qwen35moe", n_hot) == nullptr && n_hot == 0);
    GGML_ASSERT(llama_mtp_vocab_builtin_find_tokenizer(fp, 248320, n_hot) == llama_mtp_vocab_builtin_find(fp, 248320, "qwen35", 65536) && n_hot == 2048);
    GGML_ASSERT(llama_mtp_vocab_builtin_find_tokenizer(fp ^ 1, 248320, n_hot) == nullptr && n_hot == 0);
    GGML_ASSERT(llama_mtp_vocab_builtin_find_tokenizer(fp, 248321, n_hot) == nullptr && n_hot == 0);

    // [VOCABDEF] ordered Inkling 2 list: 32,768 unique ids, the last 4,096 hot; both Inkling 2 graphs, nothing else
    {
        const uint64_t ink_fp = 0xde5babf8787c4599ULL;
        const auto * ink = llama_mtp_vocab_builtin_find_ink32k(ink_fp, 200058, "inkling2_loop", n_hot);
        GGML_ASSERT(ink != nullptr && ink->n_sel == 32768 && n_hot == 4096);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_ink32k(ink_fp, 200058, "inkling2", n_hot) == ink && n_hot == 4096);
        const auto ink_ids = llama_mtp_vocab_builtin_ids(*ink); // throws on a duplicate or out-of-range id
        GGML_ASSERT(ink_ids.size() == 32768 && ink_ids[0] == 196997);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_ink32k(ink_fp ^ 1, 200058, "inkling2_loop", n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_ink32k(ink_fp, 200059, "inkling2_loop", n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_ink32k(ink_fp, 200058, "qwen35", n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_ink32k(ink_fp, 200058, nullptr, n_hot) == nullptr && n_hot == 0);
        // the generic lookup never returns it: "auto" / "auto:N" on another context type keep their behaviour
        GGML_ASSERT(llama_mtp_vocab_builtin_find(ink_fp, 200058, "inkling2_loop", 0) == nullptr);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(ink_fp, 200058, "inkling2_loop", 32768) == nullptr);
    }

    // [GEMMA-VOCAB] tagged ordered Gemma 4 list: default for the family, the assistant drafter maps to gemma4
    {
        const uint64_t g_fp = 0xdd8a595767885117ULL;
        const auto * g = llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, "gemma4", nullptr, n_hot);
        GGML_ASSERT(g != nullptr && g->n_sel == 65536 && n_hot == 4096 && g->ordered_ids != nullptr);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, "gemma4-assistant", "", n_hot) == g && n_hot == 4096);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, "gemma4", "enzh", n_hot) == g && n_hot == 4096);
        const auto g_ids = llama_mtp_vocab_builtin_ids(*g); // throws on a duplicate or out-of-range id
        GGML_ASSERT(g_ids.size() == 65536 && g_ids[0] == 0 && g_ids[1] == 1 && g_ids[2] == 2);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, "gemma4", "ENZH", n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, "gemma4", "xx", n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp ^ 1, 262144, "gemma4", nullptr, n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262145, "gemma4", nullptr, n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, "gemma3", nullptr, n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(g_fp, 262144, nullptr, nullptr, n_hot) == nullptr && n_hot == 0);
        // the Qwen tokenizer has no tagged list, and the generic lookups never return the Gemma list
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(fp, 248320, "qwen35", nullptr, n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(g_fp, 262144, "gemma4", 0) == nullptr);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_rm24h(g_fp, 262144, "gemma4", n_hot) == nullptr && n_hot == 0);
        // tag parsing
        GGML_ASSERT(std::strcmp(llama_mtp_vocab_parse_auto_tag("auto:enzh"), "enzh") == 0);
        GGML_ASSERT(std::strcmp(llama_mtp_vocab_parse_auto_tag("auto:zh_2"), "zh_2") == 0);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("auto") == nullptr);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("auto:") == nullptr);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("auto:32768") == nullptr);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("auto:rm24h") == nullptr);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("auto:ink32k") == nullptr);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("auto:a/b") == nullptr);
        GGML_ASSERT(llama_mtp_vocab_parse_auto_tag("map.txt") == nullptr);
    }

    // Calibrated Mistral 5 Nano (nemochonk) opt-in tagged shortlists: nano32h / nano48h / nano64h with 2,048 hot slots
    {
        const uint64_t n_fp = 0x63740d28969f6279ULL;
        const struct { const char * tag; int64_t n_sel; } cases[] = {
            { "nano32h", 32768 },
            { "nano48h", 49152 },
            { "nano64h", 65536 },
        };
        for (const auto & tc : cases) {
            GGML_ASSERT(std::strcmp(llama_mtp_vocab_parse_auto_tag((std::string("auto:") + tc.tag).c_str()), tc.tag) == 0);
            const auto * nb = llama_mtp_vocab_builtin_find_tagged(n_fp, 262144, "nemochonk", tc.tag, n_hot);
            GGML_ASSERT(nb != nullptr && nb->n_sel == tc.n_sel && n_hot == 2048 && nb->ordered_ids != nullptr);
            const auto n_ids = llama_mtp_vocab_builtin_ids(*nb); // throws on duplicate or OOB id
            GGML_ASSERT((int64_t) n_ids.size() == tc.n_sel);
            GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(n_fp ^ 1, 262144, "nemochonk", tc.tag, n_hot) == nullptr && n_hot == 0);
            GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(n_fp, 262145, "nemochonk", tc.tag, n_hot) == nullptr && n_hot == 0);
            GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(n_fp, 262144, "qwen35", tc.tag, n_hot) == nullptr && n_hot == 0);
        }
        // Explicit opt-in only: default "auto" (tag == nullptr / "") and generic lookups must not return them
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(n_fp, 262144, "nemochonk", nullptr, n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find_tagged(n_fp, 262144, "nemochonk", "", n_hot) == nullptr && n_hot == 0);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(n_fp, 262144, "nemochonk", 0) == nullptr);
        GGML_ASSERT(llama_mtp_vocab_builtin_find(n_fp, 262144, "nemochonk", 65536) == nullptr);
    }

    for (const auto & bad_ids : { std::vector<int32_t>{ 1, 1, 2 }, std::vector<int32_t>{ 0, -1, 2 }, std::vector<int32_t>{ 0, 1, 8 } }) {
        auto bad = *b;
        bad.n_vocab = 8;
        bad.n_sel = bad_ids.size();
        bad.ordered_ids = bad_ids.data();
        bool rejected = false;
        try {
            llama_mtp_vocab_builtin_ids(bad);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
    }
}

int main(int argc, char ** argv) {
    check_parse();
    check_builtins();
    check_ordered();

    const char * expect = nullptr;
    int n_fail = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect") == 0 && i + 1 < argc) {
            expect = argv[++i];
            continue;
        }
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model * model = llama_model_load_from_file(argv[i], mp);
        if (model == nullptr) {
            fprintf(stderr, "cannot load %s\n", argv[i]);
            return 1;
        }
        const uint64_t fp = llama_model_tokenizer_fingerprint(model);
        char arch[64] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        const int64_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const llama_mtp_vocab_builtin * b = llama_mtp_vocab_builtin_find(fp, n_vocab, arch, 0);
        printf("%s: fp %016" PRIx64 " arch %s n_vocab %lld -> %s\n", argv[i], fp, arch, (long long) n_vocab, b ? b->name : "(none)");
        if (expect && (b == nullptr || std::strcmp(b->name, expect) != 0)) {
            fprintf(stderr, "expected %s\n", expect);
            n_fail++;
        }
        llama_model_free(model);
    }
    if (n_fail == 0) {
        printf("OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
