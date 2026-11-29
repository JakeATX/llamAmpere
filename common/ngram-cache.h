#pragma once

#include "llama.h"

#include <cstdint>
#include <unordered_map>
#include <string>
#include <vector>

#define LLAMA_NGRAM_MIN    1
#define LLAMA_NGRAM_MAX    4
#define LLAMA_NGRAM_STATIC 2

// Data structures to map n-grams to empirical token probabilities:

struct common_ngram {
    llama_token tokens[LLAMA_NGRAM_MAX];

    common_ngram() {
        for (int i = 0; i < LLAMA_NGRAM_MAX; ++i) {
            tokens[i] = LLAMA_TOKEN_NULL;
        }
    }

    common_ngram(const llama_token * input, const int ngram_size) {
        for (int i = 0; i < LLAMA_NGRAM_MAX; ++i) {
            tokens[i] = i < ngram_size ? input[i] : LLAMA_TOKEN_NULL;
        }
    }

    bool operator==(const common_ngram & other) const {
        for (int i = 0; i < LLAMA_NGRAM_MAX; ++i) {
            if (tokens[i] != other.tokens[i]) {
                return false;
            }
        }
        return true;
    }
};

struct common_token_hash_function {
    size_t operator()(const llama_token token) const {
        // see https://probablydance.com/2018/06/16/fibonacci-hashing-the-optimization-that-the-world-forgot-or-a-better-alternative-to-integer-modulo/
        return token * 11400714819323198485llu;
    }
};

struct common_ngram_hash_function {
    size_t operator()(const common_ngram & ngram) const {
        size_t hash = common_token_hash_function{}(ngram.tokens[0]);
        for (int i = 1; i < LLAMA_NGRAM_MAX; ++i) {
            hash ^= common_token_hash_function{}(ngram.tokens[i]);
        }
        return hash;
    }
};

// token -> number of times token has been seen
typedef std::unordered_map<llama_token, int32_t> common_ngram_cache_part;

// n-gram -> empirical distribution of following tokens
typedef std::unordered_map<common_ngram, common_ngram_cache_part, common_ngram_hash_function> common_ngram_cache;

struct common_ngram_cache_cold;

struct common_ngram_cache_limits {
    uint64_t max_entries = UINT64_MAX;
    uint64_t max_continuations = UINT64_MAX;
    uint64_t continuations_left = UINT64_MAX;

    common_ngram_cache_limits() = default;
    common_ngram_cache_limits(const common_ngram_cache & cache, uint64_t entries, uint64_t continuations);
};


// Update an ngram cache with tokens.
// ngram_cache:         the cache to modify.
// ngram_min/ngram_max: the min/max size of the ngrams to extract from inp_data.
// inp_data:            the token sequence with which to update ngram_cache.
// nnew:                how many new tokens have been appended to inp_data since the last call to this function.
// print_progress:      whether to print progress to stderr.
// n_max:               stop adding keys at this size; existing keys still learn, no pruning (0 = unlimited).
// admitted:            if set, learn only (key, token) pairs already in this cache (used for the live writeback delta).
// limits:              optional entry cap and remaining successor credit; reset after replacing the cache.
//
// In order to get correct results inp_data can ONLY BE APPENDED TO.
// Changes in the middle need a complete rebuild.
void common_ngram_cache_update(
    common_ngram_cache & ngram_cache, int ngram_min, int ngram_max, std::vector<llama_token> & inp_data, int nnew, bool print_progress, size_t n_max = 0,
    const common_ngram_cache * admitted = nullptr, common_ngram_cache_limits * limits = nullptr, common_ngram_cache_cold * cold = nullptr);

// Try to draft tokens from ngram caches.
// inp:                the tokens generated so far.
// draft:              the token sequence to draft. Expected to initially contain the previously sampled token.
// n_draft:            maximum number of tokens to add to draft.
// ngram_min/gram_max: the min/max size of the ngrams in nc_context and nc_dynamic.
// nc_context:         ngram cache based on current context.
// nc_dynamic:         ngram cache based on previous user generations.
// nc_static:          ngram cache generated from a large text corpus, used for validation.
void common_ngram_cache_draft(
    std::vector<llama_token> & inp, std::vector<llama_token> & draft, int n_draft, int ngram_min, int ngram_max,
    common_ngram_cache & nc_context, common_ngram_cache & nc_dynamic, common_ngram_cache & nc_static,
    common_ngram_cache_cold * cold_dynamic = nullptr, common_ngram_cache_cold * cold_static = nullptr);

// Persistence
//
// WHAT A CACHE FILE CONTAINS - read this before pointing --lookup-cache-dynamic-save at a shared location:
//
//   A cache file is a list of token n-grams (1 to LLAMA_NGRAM_MAX tokens) and, for each, the tokens that
//   followed it together with how often they did. The tokens come verbatim from everything the model saw:
//   system prompts, user messages, retrieved documents, tool output and the generated replies. Detokenized,
//   fragments of that text can be reconstructed from the file. It is NOT opaque telemetry; treat it with the
//   same care as a log of the conversations that produced it. Writing it is opt-in and only ever goes to a
//   path given explicitly on the command line.
//
// File layout (all integers little-endian, native sizes):
//
//   magic        char[4]  "LNGC"
//   version      u32      2
//   n_vocab      u32      number of tokens in the vocab the cache was built with (0 = unknown)
//   vocab_hash   u64      FNV-1a of all token texts of that vocab (0 = unknown)
//   n_ngrams     u64      number of n-gram entries in the payload
//   payload_size u64      size of the payload in bytes
//   payload_hash u64      FNV-1a of the payload bytes
//   payload:     n_ngrams entries of
//     ngram      i32[LLAMA_NGRAM_MAX]   the n-gram, padded with LLAMA_TOKEN_NULL
//     n_tokens   i32                    number of (token, count) pairs following (> 0)
//     token      i32 } n_tokens times   a token that followed the n-gram
//     count      i32 }                  how often it did (> 0)
//
// Files without the header (written by older versions of llama-lookup-create) hold the payload only and are
// still accepted. Any load problem - unreadable file, bad magic/version, vocab mismatch, truncation, hash
// mismatch, out of range value - is reported through the return value and never aborts.

// Identity of the vocabulary a cache was built with. A cache is only meaningful for the tokenizer that
// produced it, so it is stored in the file and checked at load. n_tokens = 0 / hash = 0 mean "unknown" and
// disable the check for that side.
struct common_ngram_cache_vocab_id {
    uint32_t n_tokens = 0;
    uint64_t hash     = 0;
};

// Compute the identity of a vocab (hash of all token texts).
common_ngram_cache_vocab_id common_ngram_cache_get_vocab_id(const llama_vocab * vocab);

enum common_ngram_cache_load_status {
    COMMON_NGRAM_CACHE_LOAD_OK,
    COMMON_NGRAM_CACHE_LOAD_MISSING, // the file cannot be opened
    COMMON_NGRAM_CACHE_LOAD_CORRUPT, // truncated, checksum mismatch, out of range values: not a usable cache
    COMMON_NGRAM_CACHE_LOAD_FOREIGN, // a valid cache, but for another vocab or a newer format: must not be overwritten
    COMMON_NGRAM_CACHE_LOAD_LIMIT,   // resource quota reached: must not be overwritten
};

// Load an ngram cache file into ngram_cache.
// vocab_id: identity of the current vocab; a file that records a different vocab is refused.
// Limits count payload records and continuations before allocation; zero refuses nonempty input.
// Duplicate records and tokens count toward the limits too; UINT64_MAX is unlimited.
// returns:  COMMON_NGRAM_CACHE_LOAD_OK on success. Otherwise ngram_cache is left empty and err describes the problem.
common_ngram_cache_load_status common_ngram_cache_load_file(
    const std::string & filename, common_ngram_cache & ngram_cache,
    const common_ngram_cache_vocab_id & vocab_id, std::string & err,
    uint64_t max_entries = UINT64_MAX, uint64_t max_continuations = UINT64_MAX);

// Save an ngram cache to a file, written to a temporary file next to it and renamed into place, so a reader
// or a crash never sees a partially written file.
// returns: true on success, otherwise err describes the problem and the previous file (if any) is untouched.
bool common_ngram_cache_save_file(
    const common_ngram_cache & ngram_cache, const std::string & filename,
    const common_ngram_cache_vocab_id & vocab_id, std::string & err);

// Evict the lowest-utility n-grams until at most n_max remain (n_max = 0: no limit).
// See the implementation for the ranking.
void common_ngram_cache_prune(common_ngram_cache & ngram_cache, size_t n_max);

// Read-modify-write of a cache file shared between processes:
// merges ngram_cache_delta into the file's current content (under an advisory lock where available),
// prunes to n_max, writes the result atomically and, on success, replaces ngram_cache with the merged
// result and clears ngram_cache_delta. The result also fits the load quotas; whole n-grams are
// dropped in map order if their continuations exceed the remaining continuation quota.
// Finite load quotas also bound merge allocations; existing file pairs keep priority over new pairs.
// If the file is missing or corrupt, ngram_cache (which must already contain the delta) is written instead, unless fallback_to_delta is set.
// fallback_to_delta: use the worker-owned delta instead, without first copying it into ngram_cache.
// A file that exceeds the load quotas, belongs to another vocab or uses a newer format is never overwritten: the sync fails.
// ngram_cache and ngram_cache_delta must be distinct objects.
// from_disk: if given, set to true when the existing file was loaded and merged, false when it was missing or
//            unusable (the file is then recreated from the fallback cache) or when the sync failed.
// returns: true on success, otherwise err describes the problem and nothing is modified.
bool common_ngram_cache_sync_file(
    const std::string & filename, common_ngram_cache & ngram_cache, common_ngram_cache & ngram_cache_delta,
    size_t n_max, const common_ngram_cache_vocab_id & vocab_id, std::string & err, bool * from_disk = nullptr,
    uint64_t max_entries = UINT64_MAX, uint64_t max_continuations = UINT64_MAX, bool fallback_to_delta = false, const common_ngram_cache_cold * cold = nullptr);

// Save an ngram cache to a file (vocab identity unknown). Logs on failure.
// ngram_cache: the ngram cache to save.
// filename:    the path under which to save the ngram cache.
void common_ngram_cache_save(common_ngram_cache & ngram_cache, const std::string & filename);

// Load an ngram cache saved with common_ngram_cache_save.
// filename: the path from which to load the ngram cache.
// returns:  an ngram cache containing the information saved to filename.
// throws:   std::ifstream::failure if the file cannot be opened or is not a usable cache file.
common_ngram_cache common_ngram_cache_load(const std::string & filename);

// Merge two ngram caches, counts of shared (n-gram, token) pairs are summed.
// ngram_cache_target: the ngram cache to which to add the information from ngram_cache_add.
// ngram_cache_add:    the ngram cache to add to ngram_cache_target.
// n_max:              stop adding keys at this size; existing keys still merge, no pruning (0 = unlimited).
void common_ngram_cache_merge(common_ngram_cache & ngram_cache_target, common_ngram_cache & ngram_cache_add, size_t n_max = 0,
    common_ngram_cache_limits * limits = nullptr, common_ngram_cache_cold * cold = nullptr);

// Collect a saved cache and live delta; drop delta pairs that the bounded result did not retain.
void common_ngram_cache_refresh(common_ngram_cache & live, common_ngram_cache & saved, common_ngram_cache & delta, size_t n_max,
    uint64_t max_entries = UINT64_MAX, uint64_t max_continuations = UINT64_MAX);

// Approximate heap bytes of an ngram cache (nodes and bucket arrays of the nested unordered_maps, libstdc++ layout).
size_t common_ngram_cache_mem_bytes(const common_ngram_cache & ngram_cache);

//
// Hot list (lazy, partially resident cache file)
//
// A large cache file does not have to be resident as a whole. common_ngram_cache_load_file_hot keeps the
// hot_frac highest-utility n-grams of the file (same ranking as common_ngram_cache_prune) in an ordinary
// common_ngram_cache and leaves the rest in the file: the cold store keeps the file open and holds only a sorted
// index of 16 bytes per cold n-gram (hash, offset). A lookup that misses the resident cache asks the cold store,
// and a hit is read back from the file (pread) and promoted into the resident cache (lazy promotion), so it is
// answered from RAM from then on. Promoted entries are never demoted: the resident set is the hot list plus every
// n-gram the workload has touched, never more than the whole file.
//
// The file is validated completely at open (header, vocab identity, every entry, payload checksum), like
// common_ngram_cache_load_file. The open descriptor keeps the opened file when the path is replaced afterwards
// (atomic rename by a sync). Rewriting the file in place while it is open is not supported; every entry read back
// is validated again, so it gives misses (or entries of the new content under the same n-gram), never a crash.
//
// Memory: only steady state is reduced. A checkpoint or shutdown sync of the dynamic cache still merges with the
// whole file in memory (common_ngram_cache_sync_file), so the peak at a sync is that of the fully resident cache.
struct common_ngram_cache_cold {
    common_ngram_cache_cold() = default;
    ~common_ngram_cache_cold();

    common_ngram_cache_cold(const common_ngram_cache_cold &) = delete;
    common_ngram_cache_cold & operator=(const common_ngram_cache_cold &) = delete;
    common_ngram_cache_cold(common_ngram_cache_cold && other) noexcept;
    common_ngram_cache_cold & operator=(common_ngram_cache_cold && other) noexcept;

    // look ngram up; on a hit part receives its continuations and true is returned
    bool find(const common_ngram & ngram, common_ngram_cache_part & part);

    // insert every cold n-gram that is not already in ngram_cache (materializes the whole file)
    void materialize_into(common_ngram_cache & ngram_cache, size_t n_max = 0, common_ngram_cache_limits * limits = nullptr) const;

    size_t size()        const { return keys.size(); }
    bool   empty()       const { return keys.empty(); }
    size_t index_bytes() const { return keys.capacity()*sizeof(uint64_t) + offsets.capacity()*sizeof(uint64_t); }

    void clear();

    // statistics
    uint64_t n_lookups = 0; // find() calls
    uint64_t n_hits    = 0; // find() calls that found the n-gram

    // implementation details, set by common_ngram_cache_load_file_hot
    int                   fd      = -1;  // the open cache file (POSIX); cold entries are read with pread()
    uint32_t              n_vocab = 0;   // vocab size the entries are validated against when read back (0 = unknown)
    uint64_t              n_data  = 0;   // size of the file when it was opened and validated
    std::vector<uint8_t>  buf;           // file content instead of fd (Windows, and during the load)
    std::vector<uint64_t> keys;          // sorted n-gram hashes of the cold entries
    std::vector<uint64_t> offsets;       // offsets[i]: file offset of the entry with hash keys[i]

    bool read_at(uint64_t off, void * dst, size_t len) const;
    bool read_entry(uint64_t off, const llama_token * want, common_ngram & ngram, common_ngram_cache_part & part) const;
};

// Load a cache file as hot list + cold store.
// hot_frac: fraction of the file's n-grams kept resident, in (0, 1]; at least one n-gram is hot when the file has any.
// n_max:    if > 0, only the n_max highest-utility n-grams of the file are kept at all (as common_ngram_cache_prune),
//           the hot list is hot_frac of those.
// returns the same statuses as common_ngram_cache_load_file; on anything but OK hot and cold are left empty.
common_ngram_cache_load_status common_ngram_cache_load_file_hot(
    const std::string & filename, common_ngram_cache & hot, common_ngram_cache_cold & cold,
    double hot_frac, size_t n_max, const common_ngram_cache_vocab_id & vocab_id, std::string & err,
    uint64_t max_entries = UINT64_MAX, uint64_t max_continuations = UINT64_MAX);
