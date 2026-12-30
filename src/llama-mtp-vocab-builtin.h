#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Built-in draft vocabulary shortlists, selected with `--spec-draft-vocab-map auto`.
//
// A list is ranked on one base model's generations, but the draft head it indexes is a row set of the
// tokenizer, so every quantization and fine-tune of that base shares it. The match is on the tokenizer
// itself (fingerprint of every token string and every BPE merge, in order) plus the architecture, never
// on the file name or `general.name`: quantizers rename models freely, and a different architecture does
// not match by fingerprint alone. Flash-Next (qwen4exp) uses the Qwen3.8-27B tokenizer, but a shared
// tokenizer guarantees row compatibility, not the same proposal distribution. Its preferred 64K
// ranking is calibrated on Flash-Next generations; the legacy 32K ranking remains shared.
//
// Fingerprint: FNV-1a 64 over each token text followed by a NUL byte (ids 0..n_vocab-1), one 0x01 byte,
// then each merge ("left right", rank order, empty string for a rank with no merge) followed by a NUL.
// scripts/gen-mtp-vocab-builtin.py computes the same value from the GGUF arrays.

struct llama_fnv1a64 {
    uint64_t h = 1469598103934665603ULL;

    void add(const void * data, size_t n) {
        const auto * p = (const uint8_t *) data;
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    }
    void add_str0(const std::string & s) {
        add(s.data(), s.size());
        const uint8_t z = 0;
        add(&z, 1);
    }
};

struct llama_mtp_vocab_builtin {
    const char *         name;    // e.g. "qwen3.8-27b-65536"
    const char *         family;  // base model the ranking was built on
    const char *         arch;    // llm_arch name the list applies to
    uint64_t             tok_fp;  // tokenizer fingerprint (see above)
    int64_t              n_vocab;
    int64_t              n_sel;   // number of selected ids
    const char * const * hex;     // n_vocab-bit bitmap, bit i of byte i/8 = token i, hex chunks, nullptr-terminated
    const int32_t *      ordered_ids = nullptr; // fork: ordered entries instead of a bitmap, when present
};

// Bitmap built-in lists, terminated by an entry whose name is nullptr.
// The ordered RM24H list is selected with an exact size of 24576.
const llama_mtp_vocab_builtin * llama_mtp_vocab_builtins();

// Ordered token ids when supplied, otherwise ascending bitmap ids; throws for malformed embedded data.
std::vector<int32_t> llama_mtp_vocab_builtin_ids(const llama_mtp_vocab_builtin & b);

// Pick the built-in list for a tokenizer and architecture. `size` > 0 asks for that exact shortlist size;
// 0 takes the family's preferred bitmap size (65,536 when present, else the largest). nullptr when nothing matches.
const llama_mtp_vocab_builtin * llama_mtp_vocab_builtin_find(uint64_t tok_fp, int64_t n_vocab, const char * arch, int64_t size);

// fork: ordered RM24H with 2048 hot slots for a matching model, otherwise the prior auto shortlist with no hot slots.
const llama_mtp_vocab_builtin * llama_mtp_vocab_builtin_find_rm24h(uint64_t tok_fp, int64_t n_vocab, const char * arch, int32_t & n_hot);

// The first list of 65,536 ids made for this tokenizer, whatever architecture it was made with, and its hot slots (2,048);
// nullptr and n_hot 0 when there is none. For a model that shares a tokenizer but has no list of its own.
const llama_mtp_vocab_builtin * llama_mtp_vocab_builtin_find_tokenizer(uint64_t tok_fp, int64_t n_vocab, int32_t & n_hot);

// fork (VOCABDEF): ordered Inkling 2 list (32,768 ids, the last 4,096 hot) for a matching tokenizer and an Inkling 2
// architecture; nullptr and n_hot 0 otherwise. Selected with "auto:ink32k".
const llama_mtp_vocab_builtin * llama_mtp_vocab_builtin_find_ink32k(uint64_t tok_fp, int64_t n_vocab, const char * arch, int32_t & n_hot);

// fork (GEMMA-VOCAB): an ordered list selected by a tag ("auto:<tag>", e.g. Gemma 4 "auto:enzh"), with its own hot tail.
struct llama_mtp_vocab_builtin_tagged {
    const char *            tag;   // nullptr ends the table
    int32_t                 n_hot; // the last n_hot ids are adaptive hot slots
    llama_mtp_vocab_builtin b;     // ordered (ordered_ids set, hex nullptr)
};

// fork (GEMMA-VOCAB): the tagged ordered list for a tokenizer and architecture. `tag` nullptr or "" takes the family's
// default (its first list). A Gemma 4 assistant drafter (gemma4-assistant) matches the gemma4 lists: it reads the
// target's tokenizer. nullptr and n_hot 0 when nothing matches.
const llama_mtp_vocab_builtin * llama_mtp_vocab_builtin_find_tagged(uint64_t tok_fp, int64_t n_vocab, const char * arch, const char * tag, int32_t & n_hot);

// fork (GEMMA-VOCAB): "auto:<tag>" with a non-numeric tag other than rm24h / ink32k -> the tag, else nullptr.
const char * llama_mtp_vocab_parse_auto_tag(const char * value);

// Parse a `--spec-draft-vocab-map` value: "auto" or "auto:N" -> true with N (0 for "auto").
bool llama_mtp_vocab_parse_auto(const char * value, int64_t & size);
