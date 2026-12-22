#pragma once

// [CACHE-PRIOR-CODE-DYN] Lightweight host-side coding/JSON/tool-call mode detector
// for dynamic decode-only MoE cache-prior protection (default OFF).
//
// Zero model-specific hardcoded token IDs: callers build a tiny once-at-load
// lookup table uint8_t is_code_tok[n_vocab] by running llama_code_tok_is_code_piece()
// over each decoded vocab piece. During decode, llama_code_mode_tracker maintains
// a per-sequence rolling EMA code_score in [0, 1] with fast attack and smooth
// exponential decay, mapping it via hysteresis to protect_top in {protect_low, protect_high}
// and smoothly lerping the effective cache-prior scale between scale_prose and scale_code.
//
// Header-only, pure C++17 STL: zero ggml/llama dependencies, zero heap allocations
// in the steady-state decode update path.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cerrno>
#include <string_view>
#include <unordered_map>
#include <vector>

static inline bool llama_code_tok_is_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static inline bool llama_code_tok_is_alnum(unsigned char c) {
    return llama_code_tok_is_alpha(c) || (c >= '0' && c <= '9');
}

static inline bool llama_code_tok_is_xdigit(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline bool llama_code_tok_is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static inline bool llama_code_tok_is_keyword(std::string_view tok) {
    // Only unambiguous programming / JSON / tool-call keywords (exact lowercase match).
    // Deliberately excludes ordinary English words (if, for, in, is, as, try, new, class, pub, let).
    static constexpr std::string_view k_keywords[] = {
        "argc", "argv", "assert", "async", "await", "bool",
        "calloc", "console", "const", "constexpr", "decltype", "def",
        "elif", "endif", "enum", "enumerate", "extern",
        "fprintf", "func", "function", "ifdef", "ifndef", "impl",
        "inline", "instanceof", "isinstance", "isize", "json", "kwargs",
        "lambda", "malloc", "memcpy", "memset", "namespace", "nullptr",
        "pragma", "printf", "println", "pytest", "realloc", "sizeof",
        "sprintf", "static", "stderr", "stdin", "stdout", "struct",
        "template", "typedef", "typename", "typeof", "undefined", "usize",
        "void",
    };
    // Binary search keeps lookup O(log N) and avoids heap/hash overhead at vocab load.
    size_t lo = 0;
    size_t hi = sizeof(k_keywords) / sizeof(k_keywords[0]);
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const int cmp = tok.compare(k_keywords[mid]);
        if (cmp == 0) {
            return true;
        }
        if (cmp < 0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return false;
}

// Classify one decoded UTF-8 vocab piece as strong code/JSON/tool-call signal (1) or non-code (0).
static inline uint8_t llama_code_tok_is_code_piece(std::string_view piece) {
    if (piece.empty()) {
        return 0;
    }

    int consecutive_spaces = 0;
    for (size_t i = 0; i < piece.size(); ++i) {
        const unsigned char c = (unsigned char) piece[i];
        // Indentation: tabs or >= 2 consecutive spaces.
        if (c == '\t') {
            return 1;
        }
        if (c == ' ') {
            if (++consecutive_spaces >= 2) {
                return 1;
            }
        } else {
            consecutive_spaces = 0;
        }

        // Strong code / JSON / markup / operator punctuation.
        switch (c) {
            case '{': case '}': case '[': case ']':
            case '(': case ')': case ';': case '`':
            case '<': case '>': case '=': case '|':
            case '\\': case '^': case '~': case '$':
            case '@': case '#': case '+': case '*':
            case '%': case '&':
                return 1;
            default:
                break;
        }

        // Multi-character code/comment/JSON delimiters (avoid flagging lone '/', ':', or '"').
        if (i + 1 < piece.size()) {
            const unsigned char n = (unsigned char) piece[i + 1];
            if ((c == '/' && (n == '/' || n == '*' || n == '=' || n == '>')) ||
                (c == '*' && n == '/') ||
                (c == '-' && (n == '>' || n == '=')) ||
                (c == ':' && (n == ':' || n == '=')) ||
                (c == '!' && n == '=') ||
                (c == '.' && n == '/') ||
                (c == '"' && (n == ':' || n == ',' || n == '}' || n == ']' || n == '\n')) ||
                (c == ':' && n == '"')) {
                return 1;
            }
        }
    }

    // Check trimmed piece for identifier/extension/hex/keyword patterns.
    size_t start = 0;
    while (start < piece.size() && llama_code_tok_is_ws((unsigned char) piece[start])) {
        ++start;
    }
    size_t end = piece.size();
    while (end > start && llama_code_tok_is_ws((unsigned char) piece[end - 1])) {
        --end;
    }
    if (start >= end) {
        return 0;
    }
    const std::string_view trimmed = piece.substr(start, end - start);

    // Leading dot method/field/extension access (e.g. ".append", ".cpp", ".json"), not "...".
    if (trimmed.size() >= 2 && trimmed[0] == '.' && llama_code_tok_is_alpha((unsigned char) trimmed[1])) {
        return 1;
    }

    bool has_underscore = false;
    bool has_alnum      = false;
    bool has_camel      = false;
    bool all_lower_word = true;

    for (size_t i = 0; i < trimmed.size(); ++i) {
        const unsigned char c = (unsigned char) trimmed[i];
        if (c == '_') {
            has_underscore = true;
            all_lower_word = false;
        } else if (llama_code_tok_is_alnum(c)) {
            has_alnum = true;
            if (i + 1 < trimmed.size()) {
                const unsigned char n = (unsigned char) trimmed[i + 1];
                // camelCase / interior uppercase transition (Titlecase prose words stay 0).
                if (c >= 'a' && c <= 'z' && n >= 'A' && n <= 'Z') {
                    has_camel = true;
                }
                // Hex literal prefix "0x<xdigit>" / "0X<xdigit>".
                if (c == '0' && (n == 'x' || n == 'X') && i + 2 < trimmed.size() &&
                    llama_code_tok_is_xdigit((unsigned char) trimmed[i + 2])) {
                    return 1;
                }
            }
            if (!(c >= 'a' && c <= 'z')) {
                all_lower_word = false;
            }
        } else {
            all_lower_word = false;
        }
    }

    if ((has_underscore && has_alnum) || has_camel) {
        return 1;
    }

    if (all_lower_word && trimmed.size() >= 3 && trimmed.size() <= 16 && llama_code_tok_is_keyword(trimmed)) {
        return 1;
    }

    return 0;
}

struct llama_code_mode_config {
    bool    enabled      = false;
    int32_t protect_low  = 0;
    int32_t protect_high = 4;
    float   alpha_up     = 0.35f; // fast EMA attack on code token
    float   decay        = 0.90f; // smooth exponential decay on non-code token (~6.6-token half-life)
    float   enter_thresh = 0.45f; // hysteresis enter coding mode
    float   exit_thresh  = 0.20f; // hysteresis exit back to prose mode
    float   scale_prose  = 1.00f; // effective prior scale multiplier at code_score == 0
    float   scale_code   = 1.00f; // effective prior scale multiplier at code_score == 1
};

static inline float llama_code_mode_parse_float_env(const char * name, float def, float lo, float hi) {
    const char * s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return def;
    }
    char * end = nullptr;
    errno = 0;
    const float v = std::strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) {
        return def;
    }
    return v;
}

static inline int32_t llama_code_mode_parse_int_env(const char * name, int32_t def, int32_t lo, int32_t hi) {
    const char * s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return def;
    }
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        return def;
    }
    return (int32_t) v;
}

static inline llama_code_mode_config llama_code_mode_config_from_env() {
    llama_code_mode_config cfg;
    const char * en = std::getenv("LLAMA_MOE_CACHE_PRIOR_CODE_DYN");
    cfg.enabled = (en != nullptr && en[0] != '\0' && std::atoi(en) != 0);
    if (!cfg.enabled) {
        return cfg;
    }
    cfg.protect_low  = llama_code_mode_parse_int_env("LLAMA_MOE_CACHE_PRIOR_CODE_PROT_LOW",  0, 0, 64);
    cfg.protect_high = llama_code_mode_parse_int_env("LLAMA_MOE_CACHE_PRIOR_CODE_PROT_HIGH", 4, 0, 64);
    cfg.alpha_up     = llama_code_mode_parse_float_env("LLAMA_MOE_CACHE_PRIOR_CODE_ATTACK",      0.35f, 0.01f, 1.0f);
    cfg.decay        = llama_code_mode_parse_float_env("LLAMA_MOE_CACHE_PRIOR_CODE_DECAY",       0.90f, 0.0f,  0.9999f);
    cfg.enter_thresh = llama_code_mode_parse_float_env("LLAMA_MOE_CACHE_PRIOR_CODE_ENTER",       0.45f, 0.01f, 1.0f);
    cfg.exit_thresh  = llama_code_mode_parse_float_env("LLAMA_MOE_CACHE_PRIOR_CODE_EXIT",        0.20f, 0.0f,  cfg.enter_thresh);
    cfg.scale_prose  = llama_code_mode_parse_float_env("LLAMA_MOE_CACHE_PRIOR_CODE_SCALE_PROSE", 1.00f, 0.0f,  1.0f);
    cfg.scale_code   = llama_code_mode_parse_float_env("LLAMA_MOE_CACHE_PRIOR_CODE_SCALE_CODE",  1.00f, 0.0f,  1.0f);
    if (cfg.exit_thresh > cfg.enter_thresh) {
        cfg.exit_thresh = cfg.enter_thresh;
    }
    return cfg;
}

struct llama_code_mode_output {
    float   eff_scale   = 0.0f; // multiplier for prior_b (0.0 on prefill; lerped scale_prose..scale_code on decode)
    float   prot_sel    = 0.0f; // 1.0 when protect_high active, 0.0 when protect_low active
    float   prot_inv    = 1.0f; // 1.0 - prot_sel
    float   code_score  = 0.0f; // active sequence EMA (max across sequences in multi-user batch)
    int32_t protect_top = 0;    // resolved protect_top for logging/testing
    bool    in_code     = false;
};

class llama_code_mode_tracker {
public:
    struct seq_state {
        float   score    = 0.0f;
        bool    in_code  = false;
        int32_t last_pos = -1;
    };

    void configure(const llama_code_mode_config & cfg) {
        cfg_ = cfg;
        reset_all();
    }

    const llama_code_mode_config & config() const {
        return cfg_;
    }

    void reset_all() {
        states_.clear();
    }

    void reset_seq(int32_t seq_id) {
        if (seq_id < 0) {
            reset_all();
            return;
        }
        auto it = states_.find(seq_id);
        if (it != states_.end()) {
            it->second = seq_state{};
        }
    }

    float score_of(int32_t seq_id) const {
        auto it = states_.find(seq_id);
        return it != states_.end() ? it->second.score : 0.0f;
    }

    bool in_code_of(int32_t seq_id) const {
        auto it = states_.find(seq_id);
        return it != states_.end() ? it->second.in_code : false;
    }

    // Advance per-sequence rolling EMA across the tokens in a batch/ubatch.
    // On non-GENERATION (prompt/prefill) batches, resets any touched sequences and returns eff_scale = 0.0f.
    // On multi-user batches, returns max(code_score) and OR(in_code) across sequences present in the batch.
    llama_code_mode_output update(
            bool                         generation,
            const int32_t *              tokens,
            const int32_t *              pos,
            const int32_t *              n_seq_id,
            int32_t * const *            seq_id,
            int64_t                      n_tokens,
            const std::vector<uint8_t> & table) {
        llama_code_mode_output out;
        out.protect_top = cfg_.protect_low;

        if (!generation) {
            if (n_tokens > 0 && seq_id != nullptr && n_seq_id != nullptr) {
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const int32_t s = (n_seq_id[t] > 0 && seq_id[t] != nullptr) ? seq_id[t][0] : 0;
                    reset_seq(s);
                }
            } else {
                reset_all();
            }
            return out;
        }

        if (!cfg_.enabled) {
            out.eff_scale   = 1.0f;
            out.protect_top = cfg_.protect_low;
            return out;
        }

        const bool has_table = !table.empty();
        const int64_t n_vocab = (int64_t) table.size();

        float max_score = 0.0f;
        bool  any_code  = false;
        bool  saw_seq   = false;

        if (n_tokens > 0 && tokens != nullptr && has_table) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t s = (seq_id != nullptr && n_seq_id != nullptr && n_seq_id[t] > 0 && seq_id[t] != nullptr)
                    ? seq_id[t][0] : 0;
                seq_state & st = states_[s];
                if (pos != nullptr) {
                    const int32_t p = pos[t];
                    // New sequence start or major rewind resets EMA cleanly; small speculative rejections (<= 64) preserve state.
                    if (p == 0 || (st.last_pos >= 0 && p + 64 < st.last_pos)) {
                        st = seq_state{};
                    }
                    st.last_pos = p;
                }
                const int32_t tok = tokens[t];
                const bool is_code = (tok >= 0 && (int64_t) tok < n_vocab && table[(size_t) tok] != 0u);
                if (is_code) {
                    st.score += cfg_.alpha_up * (1.0f - st.score);
                } else {
                    st.score *= cfg_.decay;
                }
                st.score = std::clamp(st.score, 0.0f, 1.0f);
                if (!st.in_code && st.score >= cfg_.enter_thresh) {
                    st.in_code = true;
                } else if (st.in_code && st.score <= cfg_.exit_thresh) {
                    st.in_code = false;
                }
                if (!saw_seq || st.score > max_score) {
                    max_score = st.score;
                }
                any_code = any_code || st.in_code;
                saw_seq = true;
            }
        }

        if (!saw_seq && !states_.empty()) {
            // Embedding/tokenless decode step: preserve current aggregate state without advancing EMA.
            for (const auto & kv : states_) {
                if (kv.second.score > max_score) {
                    max_score = kv.second.score;
                }
                any_code = any_code || kv.second.in_code;
            }
        }

        out.code_score  = max_score;
        out.in_code     = any_code;
        out.prot_sel    = any_code ? 1.0f : 0.0f;
        out.prot_inv    = any_code ? 0.0f : 1.0f;
        out.protect_top = any_code ? cfg_.protect_high : cfg_.protect_low;
        out.eff_scale   = std::clamp(cfg_.scale_prose + (cfg_.scale_code - cfg_.scale_prose) * max_score, 0.0f, 1.0f);
        return out;
    }

    llama_code_mode_output update_single_seq(
            bool                         generation,
            int32_t                      seq_id,
            const int32_t *              tokens,
            const int32_t *              pos,
            int64_t                      n_tokens,
            const std::vector<uint8_t> & table) {
        if (n_tokens <= 0) {
            return update(generation, nullptr, nullptr, nullptr, nullptr, 0, table);
        }
        int32_t s = seq_id;
        int32_t * sptr = &s;
        int32_t n_s = 1;
        // Fast path for single-token / small arrays without heap allocation.
        if (n_tokens == 1) {
            return update(generation, tokens, pos, &n_s, &sptr, 1, table);
        }
        std::vector<int32_t> n_seqs((size_t) n_tokens, 1);
        std::vector<int32_t *> seq_ptrs((size_t) n_tokens, &s);
        return update(generation, tokens, pos, n_seqs.data(), seq_ptrs.data(), n_tokens, table);
    }

private:
    llama_code_mode_config cfg_;
    std::unordered_map<int32_t, seq_state> states_;
};
