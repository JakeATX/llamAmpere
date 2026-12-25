#pragma once

// Draft-pass-only vocabulary shortlist helpers for Mistral 5 Nano (nemochonk MTP draft head).
//
// Configured via LLAMA_NANO_DRAFT_SHORTLIST (with kill switches LLAMA_NANO_SHORTLIST_FORCE=0
// and LLAMA_DEFAULTS=legacy):
//   - unset / empty / 0 / off / false / no : OFF (zero behavior change)
//   - LLAMA_NANO_SHORTLIST_FORCE=0 / off / false / no : hard kill switch (always OFF)
//   - LLAMA_NANO_SHORTLIST_FORCE=1 : forces 65536 prefix shortlist when LLAMA_NANO_DRAFT_SHORTLIST is unset
//   - LLAMA_DEFAULTS=legacy : OFF unless LLAMA_NANO_SHORTLIST_FORCE=1 overrides
//   - positive integer K (e.g. 32768, 65536) or "prefix:<K>" :
//       zero-copy top-K prefix slice [0, K) of existing model.output via ggml_view_2d
//       (0 extra weight VRAM; only K * 4 B int32 id map). On Nano's Tekken 262,144-token
//       BPE vocab, [0..999] are special tokens, [1000..1255] are all 256 raw bytes, and
//       [1256..K-1] are the top K - 1256 frequency-ranked BPE merges.
//   - path to a llama-mtp-vocab-v1 shortlist file :
//       loads the file with safe fallback to full head on I/O or validation error; if the
//       file's IDs form the identity prefix [0..K-1], automatically uses the zero-copy
//       prefix view; otherwise delegates to the standard shortlist path.
//
// Target verify pass is unaffected (always full 262,144-vocab), so exact p/q rejection
// sampling preserves the exact target distribution (non-shortlist tokens have q = 0 and
// retain full residual probability mass p(j) - 0 = p(j)).
//
// Header-only so unit tests can verify env parsing, layout guards, and zero-copy prefix
// views without loading a full model.

#include "ggml.h"
#include "llama-draft-vocab-compact.h"

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static constexpr int64_t LLAMA_NANO_DRAFT_SHORTLIST_MIN_K = 64;

enum llama_nano_draft_shortlist_mode {
    LLAMA_NANO_DRAFT_SHORTLIST_OFF     = 0,
    LLAMA_NANO_DRAFT_SHORTLIST_PREFIX  = 1,
    LLAMA_NANO_DRAFT_SHORTLIST_FILE    = 2,
    LLAMA_NANO_DRAFT_SHORTLIST_INVALID = 3,
};

struct llama_nano_draft_shortlist_cfg {
    llama_nano_draft_shortlist_mode mode     = LLAMA_NANO_DRAFT_SHORTLIST_OFF;
    int64_t                         prefix_k = 0;
    std::string                     file_path;
    std::string                     raw;
};

inline bool llama_nano_draft_shortlist_ieq(const std::string & a, const char * b) {
    const size_t n = std::strlen(b);
    if (a.size() != n) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower((unsigned char) a[i]) != std::tolower((unsigned char) b[i])) {
            return false;
        }
    }
    return true;
}

inline bool llama_nano_draft_shortlist_parse_strict_i64(const std::string & s, int64_t & out) {
    if (s.empty()) {
        return false;
    }
    size_t pos = 0;
    if (s[0] == '+' || s[0] == '-') {
        pos = 1;
    }
    if (pos >= s.size()) {
        return false;
    }
    for (size_t i = pos; i < s.size(); ++i) {
        if (!std::isdigit((unsigned char) s[i])) {
            return false;
        }
    }
    errno = 0;
    char * end = nullptr;
    const long long val = std::strtoll(s.c_str(), &end, 10);
    if (errno == ERANGE || end == nullptr || *end != '\0') {
        return false;
    }
    out = (int64_t) val;
    return true;
}

inline llama_nano_draft_shortlist_cfg llama_nano_draft_shortlist_parse(const char * env) {
    llama_nano_draft_shortlist_cfg cfg;
    if (env == nullptr) {
        return cfg;
    }
    cfg.raw = env;

    size_t b = 0;
    size_t e = cfg.raw.size();
    while (b < e && std::isspace((unsigned char) cfg.raw[b])) {
        ++b;
    }
    while (e > b && std::isspace((unsigned char) cfg.raw[e - 1])) {
        --e;
    }
    if (b == e) {
        return cfg;
    }
    const std::string s = cfg.raw.substr(b, e - b);

    if (s == "0" ||
            llama_nano_draft_shortlist_ieq(s, "off") ||
            llama_nano_draft_shortlist_ieq(s, "false") ||
            llama_nano_draft_shortlist_ieq(s, "no") ||
            llama_nano_draft_shortlist_ieq(s, "none")) {
        cfg.mode = LLAMA_NANO_DRAFT_SHORTLIST_OFF;
        return cfg;
    }

    // Optional "prefix:<K>" syntax (case-insensitive prefix)
    if (s.size() >= 7 && llama_nano_draft_shortlist_ieq(s.substr(0, 7), "prefix:")) {
        int64_t k = 0;
        if (!llama_nano_draft_shortlist_parse_strict_i64(s.substr(7), k) ||
                k < LLAMA_NANO_DRAFT_SHORTLIST_MIN_K || k > std::numeric_limits<int32_t>::max()) {
            cfg.mode = LLAMA_NANO_DRAFT_SHORTLIST_INVALID;
            return cfg;
        }
        cfg.mode     = LLAMA_NANO_DRAFT_SHORTLIST_PREFIX;
        cfg.prefix_k = k;
        return cfg;
    }

    // Pure numeric value (including negative / overflow / too-small): never treat as a file path
    bool looks_numeric = true;
    {
        size_t p = (s[0] == '+' || s[0] == '-') ? 1 : 0;
        if (p >= s.size()) {
            looks_numeric = false;
        } else {
            for (size_t i = p; i < s.size(); ++i) {
                if (!std::isdigit((unsigned char) s[i])) {
                    looks_numeric = false;
                    break;
                }
            }
        }
    }
    if (looks_numeric) {
        int64_t k = 0;
        if (!llama_nano_draft_shortlist_parse_strict_i64(s, k) ||
                k < LLAMA_NANO_DRAFT_SHORTLIST_MIN_K || k > std::numeric_limits<int32_t>::max()) {
            cfg.mode = LLAMA_NANO_DRAFT_SHORTLIST_INVALID;
            return cfg;
        }
        cfg.mode     = LLAMA_NANO_DRAFT_SHORTLIST_PREFIX;
        cfg.prefix_k = k;
        return cfg;
    }

    cfg.mode      = LLAMA_NANO_DRAFT_SHORTLIST_FILE;
    cfg.file_path = s;
    return cfg;
}

inline bool llama_nano_draft_shortlist_is_off_literal(const char * env) {
    if (env == nullptr) {
        return false;
    }
    std::string raw(env);
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace((unsigned char) raw[b])) { ++b; }
    while (e > b && std::isspace((unsigned char) raw[e - 1])) { --e; }
    if (b == e) {
        return false;
    }
    const std::string s = raw.substr(b, e - b);
    return s == "0" ||
           llama_nano_draft_shortlist_ieq(s, "off") ||
           llama_nano_draft_shortlist_ieq(s, "false") ||
           llama_nano_draft_shortlist_ieq(s, "no") ||
           llama_nano_draft_shortlist_ieq(s, "none");
}

inline bool llama_nano_draft_shortlist_is_on_literal(const char * env) {
    if (env == nullptr) {
        return false;
    }
    std::string raw(env);
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace((unsigned char) raw[b])) { ++b; }
    while (e > b && std::isspace((unsigned char) raw[e - 1])) { --e; }
    if (b == e) {
        return false;
    }
    return !llama_nano_draft_shortlist_is_off_literal(env);
}

inline bool llama_nano_draft_shortlist_force_off() {
    if (llama_nano_draft_shortlist_is_off_literal(std::getenv("LLAMA_NANO_SHORTLIST_FORCE"))) {
        return true;
    }
    const char * def = std::getenv("LLAMA_DEFAULTS");
    if (def != nullptr && llama_nano_draft_shortlist_ieq(def, "legacy") &&
            !llama_nano_draft_shortlist_is_on_literal(std::getenv("LLAMA_NANO_SHORTLIST_FORCE"))) {
        return true;
    }
    return false;
}

inline llama_nano_draft_shortlist_cfg llama_nano_draft_shortlist_resolve(
        const char * shortlist_env,
        const char * force_env,
        const char * defaults_env) {
    llama_nano_draft_shortlist_cfg off_cfg;
    if (llama_nano_draft_shortlist_is_off_literal(force_env)) {
        return off_cfg;
    }
    const bool force_on = llama_nano_draft_shortlist_is_on_literal(force_env);
    const bool legacy   = defaults_env != nullptr && llama_nano_draft_shortlist_ieq(defaults_env, "legacy");
    if (legacy && !force_on) {
        return off_cfg;
    }
    llama_nano_draft_shortlist_cfg cfg = llama_nano_draft_shortlist_parse(shortlist_env);
    if (cfg.mode == LLAMA_NANO_DRAFT_SHORTLIST_OFF && force_on &&
            !llama_nano_draft_shortlist_is_off_literal(shortlist_env)) {
        cfg.mode     = LLAMA_NANO_DRAFT_SHORTLIST_PREFIX;
        cfg.prefix_k = 65536;
        cfg.raw      = "65536";
    }
    return cfg;
}

inline llama_nano_draft_shortlist_cfg llama_nano_draft_shortlist_env() {
    return llama_nano_draft_shortlist_resolve(
            std::getenv("LLAMA_NANO_DRAFT_SHORTLIST"),
            std::getenv("LLAMA_NANO_SHORTLIST_FORCE"),
            std::getenv("LLAMA_DEFAULTS"));
}

inline bool llama_nano_draft_shortlist_is_identity_prefix(const int32_t * ids, int64_t n) {
    if (ids == nullptr || n <= 0) {
        return false;
    }
    for (int64_t i = 0; i < n; ++i) {
        if (ids[i] != (int32_t) i) {
            return false;
        }
    }
    return true;
}

inline std::vector<int32_t> llama_nano_draft_shortlist_build_prefix_ids(int64_t n_sel, int64_t n_vocab) {
    if (n_sel < LLAMA_NANO_DRAFT_SHORTLIST_MIN_K || n_vocab <= 0 || n_sel >= n_vocab ||
            n_sel > std::numeric_limits<int32_t>::max()) {
        return {};
    }
    std::vector<int32_t> ids((size_t) n_sel);
    for (int64_t i = 0; i < n_sel; ++i) {
        ids[(size_t) i] = (int32_t) i;
    }
    return ids;
}

// Validate whether a zero-copy ggml_view_2d prefix slice [0, n_sel) of an output head tensor
// with layout `type`, shape [K, n_rows], and row stride `nb1` produces exact logits for rows
// 0..n_sel-1 with zero extra weight memory.
inline bool llama_nano_draft_shortlist_prefix_type_ok(
        ggml_type    type,
        int64_t      K,
        int64_t      n_rows,
        int64_t      n_sel,
        size_t       nb1,
        const char ** reason_out = nullptr) {
    auto fail = [&](const char * why) -> bool {
        if (reason_out != nullptr) {
            *reason_out = why;
        }
        return false;
    };

    if (K <= 0 || n_rows <= 0) {
        return fail("head has non-positive dimensions");
    }
    if (n_sel < LLAMA_NANO_DRAFT_SHORTLIST_MIN_K) {
        return fail("shortlist size is below minimum (64)");
    }
    if (n_sel >= n_rows) {
        return fail("shortlist size is not smaller than the output head");
    }
    // every head: K % 16 keeps the prefix on whole 4/8/16-row interleave groups of CPU repacked / AMX heads
    if ((n_sel % 16) != 0) {
        return fail("shortlist size K must be a multiple of 16");
    }
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0 || (K % blck) != 0) {
        return fail("head row width K is not aligned to type block size");
    }
    if (nb1 != ggml_row_size(type, K)) {
        return fail("head row stride does not match contiguous type row size");
    }
    if (ggml_exl3_bits(type) != 0 || ggml_type_is_exl3_nt(type)) {
        return fail("EXL3 head has cross-row 128-row Hadamard blocks and side scales");
    }
    if (ggml_ait_rate(type) != 0) {
        return fail("AIT* head stores tensor-global side tables");
    }

    // Self-contained 16-row local-slab AI+ layouts (AI8H_TEST / AI8H, AI65NL, AI4*, AIF25*, AIF35*):
    // slab g covers rows [16*g, 16*g + 15] at exact byte offset g * 16 * nb1 with no global tables.
    if (llama_is_ai_local_slab_type(type)) {
        if (type == GGML_TYPE_AI8H && (K % 128) != 0) {
            return fail("AI8H head row width K is not a multiple of 128");
        }
        if ((n_rows % 16) != 0 || (n_sel % 16) != 0) {
            return fail("16-row slab head requires n_rows and shortlist size K to be multiples of 16");
        }
        if (llama_ai_slab_nbytes(type, K) == 0) {
            return fail("AI slab byte size is zero for head type/width");
        }
        if (reason_out != nullptr) {
            *reason_out = nullptr;
        }
        return true;
    }

    // Plain contiguous row-major head formats (BF16, F16, F32, Q8_0, K-quants, legacy quants, IQ*).
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            if (reason_out != nullptr) {
                *reason_out = nullptr;
            }
            return true;
        default:
            return fail("head type is not verified for zero-copy prefix slicing");
    }
}
