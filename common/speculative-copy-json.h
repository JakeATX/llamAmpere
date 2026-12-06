#pragma once

// Lossless 8-gram JSON-escape-aware auto copy-spec (--spec-copy-json, LLAMA_SPEC_COPY_JSON=1).
//
// Tool calls and structured JSON edits emit raw context code inside JSON string literals
// (\n, \", \\, \t, ...), breaking exact token-level BPE matching. When exact copy-first finds
// no match, this module:
//   1. Unescapes the open JSON string suffix ending at id_last (handling mid-escape boundaries).
//   2. Looks up the trailing 8-gram in an incremental O(1)-amortized byte index of the prompt/reply.
//   3. Verifies an exact byte suffix overlap and JSON-escapes the prompt continuation.
//   4. Tokenizes the JSON-escaped continuation cleanly for the target vocabulary and emits a
//      point-mass span (result_q empty -> exact target verification, 0.0000 KLD).

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct common_speculative_copy_json_params {
    static constexpr int32_t MIN_DEF   = 8;
    static constexpr int32_t MIN_FLOOR = 8;
    static constexpr int32_t COOL_MAX  = 64;
    static constexpr int32_t SPAN_MAX  = 128;

    bool    enabled   = false;
    int32_t min_bytes = MIN_DEF; // LLAMA_SPEC_COPY_JSON_MIN: anchor match threshold in plain bytes (>= 8)
    bool    src_all   = false; // LLAMA_SPEC_COPY_JSON_SRC=all (else inherits LLAMA_SPEC_COPY_FIRST_SRC)
    int32_t start     = 4;     // LLAMA_SPEC_COPY_JSON_START: initial span width
    int32_t cool_base = 2;     // LLAMA_SPEC_COPY_JSON_COOL: cooldown rounds after <50% acceptance
    int32_t scan_max  = 0;     // LLAMA_SPEC_COPY_JSON_SCAN: trailing source bytes searched (0 = all)

    static int32_t env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
        const char * s = std::getenv(name);
        return s && s[0] ? std::max(lo, std::min(hi, (int32_t) std::atoi(s))) : def;
    }

    static bool env_flag(const char * name) {
        const char * e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') {
            return false;
        }
        return std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 && std::strcmp(e, "OFF") != 0 &&
               std::strcmp(e, "false") != 0 && std::strcmp(e, "FALSE") != 0 &&
               std::strcmp(e, "no") != 0 && std::strcmp(e, "NO") != 0;
    }

    static common_speculative_copy_json_params from_env(bool cli_enabled, int32_t min_default = MIN_DEF) {
        common_speculative_copy_json_params p;
        const char * e = std::getenv("LLAMA_SPEC_COPY_JSON");
        if (e != nullptr && e[0] != '\0') {
            p.enabled = env_flag("LLAMA_SPEC_COPY_JSON");
        } else {
            p.enabled = cli_enabled;
        }
        p.min_bytes = env_int("LLAMA_SPEC_COPY_JSON_MIN",   min_default, MIN_FLOOR, 64);
        p.start     = env_int("LLAMA_SPEC_COPY_JSON_START", p.start,     1, SPAN_MAX);
        p.cool_base = env_int("LLAMA_SPEC_COPY_JSON_COOL",  p.cool_base, 0, COOL_MAX);
        p.scan_max  = env_int("LLAMA_SPEC_COPY_JSON_SCAN",  p.scan_max,  0, INT32_MAX);
        if (const char * src = std::getenv("LLAMA_SPEC_COPY_JSON_SRC"); src && src[0]) {
            p.src_all = std::strcmp(src, "all") == 0;
        } else if (const char * fsrc = std::getenv("LLAMA_SPEC_COPY_FIRST_SRC"); fsrc && fsrc[0]) {
            p.src_all = std::strcmp(fsrc, "all") == 0;
        }
        return p;
    }
};

namespace speculative_copy_json_detail {

inline int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7fu) {
        out.push_back((char) cp);
    } else if (cp <= 0x7ffu) {
        out.push_back((char) (0xc0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3fu)));
    } else if (cp <= 0xffffu) {
        out.push_back((char) (0xe0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3fu)));
        out.push_back((char) (0x80u | (cp & 0x3fu)));
    } else if (cp <= 0x10ffffu) {
        out.push_back((char) (0xf0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3fu)));
        out.push_back((char) (0x80u | (cp & 0x3fu)));
    }
}

inline bool token_piece_append(const llama_vocab * vocab, llama_token tok, std::string & out) {
    if (vocab == nullptr || tok < 0 || llama_vocab_is_control(vocab, tok)) {
        return false;
    }
    char buf[256];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, (int32_t) sizeof(buf), 0, false);
    if (n == 0) {
        return false;
    }
    if (n > 0) {
        out.append(buf, (size_t) n);
        return true;
    }
    const int32_t need = -n;
    if (need > 65536) {
        return false;
    }
    std::string tmp((size_t) need, '\0');
    const int32_t n2 = llama_token_to_piece(vocab, tok, tmp.data(), need, 0, false);
    if (n2 <= 0) {
        return false;
    }
    out.append(tmp.data(), (size_t) n2);
    return true;
}

} // namespace speculative_copy_json_detail

// Extract and unescape an active JSON string suffix from `tail_json`.
// Returns true if `plain_out` contains at least `min_bytes` plain characters ready for prompt lookup
// and the suffix is genuinely inside a JSON string context (`after_opener`, `has_escape`, or `dangling_bs`).
inline bool common_json_unescape_suffix(
        const std::string & tail_json,
        int32_t             min_bytes,
        std::string       & plain_out,
        bool              & has_escape,
        bool              & dangling_bs,
        bool              & after_opener) {
    plain_out.clear();
    has_escape   = false;
    dangling_bs  = false;
    after_opener = false;

    const int32_t min_req = std::max(common_speculative_copy_json_params::MIN_FLOOR, min_bytes);
    if (tail_json.size() < (size_t) min_req) {
        return false;
    }

    int32_t q  = -1;
    int32_t bs = 0;
    for (size_t i = 0; i < tail_json.size(); ++i) {
        const char c = tail_json[i];
        if (c == '"' && (bs & 1) == 0) {
            q = (int32_t) i;
        }
        bs = (c == '\\') ? (bs + 1) : 0;
    }

    size_t start = 0;
    bool allow_comma_opener = false;
    if (q >= 0) {
        int32_t j = q - 1;
        while (j >= 0 && (tail_json[j] == ' ' || tail_json[j] == '\t' || tail_json[j] == '\r' || tail_json[j] == '\n')) {
            --j;
        }
        if (j < 0) {
            return false;
        }
        const char prev_ch = tail_json[j];
        if (prev_ch != ':' && prev_ch != '[' && prev_ch != ',') {
            return false;
        }
        start = (size_t) q + 1;
        after_opener = (prev_ch == ':' || prev_ch == '[');
        allow_comma_opener = (prev_ch == ',');
    }

    if (tail_json.size() - start < (size_t) min_req) {
        return false;
    }

    plain_out.reserve(tail_json.size() - start);
    const size_t safe_tail_begin = tail_json.size() > 64 ? tail_json.size() - 64 : start;

    for (size_t i = start; i < tail_json.size(); ++i) {
        const char c = tail_json[i];
        if (c != '\\') {
            plain_out.push_back(c);
            continue;
        }
        if (i + 1 == tail_json.size()) {
            dangling_bs = true;
            break;
        }
        const char esc = tail_json[i + 1];
        switch (esc) {
            case '"':  plain_out.push_back('"');  has_escape = true; ++i; break;
            case '\\': plain_out.push_back('\\'); has_escape = true; ++i; break;
            case '/':  plain_out.push_back('/');  has_escape = true; ++i; break;
            case 'b':  plain_out.push_back('\b'); has_escape = true; ++i; break;
            case 'f':  plain_out.push_back('\f'); has_escape = true; ++i; break;
            case 'n':  plain_out.push_back('\n'); has_escape = true; ++i; break;
            case 'r':  plain_out.push_back('\r'); has_escape = true; ++i; break;
            case 't':  plain_out.push_back('\t'); has_escape = true; ++i; break;
            case 'u': {
                if (i + 5 >= tail_json.size()) {
                    // Truncated \uXXXX sequence at the active suffix end: wait for the remaining hex digits.
                    return false;
                }
                int h0 = speculative_copy_json_detail::hex_val(tail_json[i + 2]);
                int h1 = speculative_copy_json_detail::hex_val(tail_json[i + 3]);
                int h2 = speculative_copy_json_detail::hex_val(tail_json[i + 4]);
                int h3 = speculative_copy_json_detail::hex_val(tail_json[i + 5]);
                if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) {
                    if (q < 0 && i < safe_tail_begin) {
                        plain_out.clear();
                        has_escape = false;
                        continue;
                    }
                    return false;
                }
                const uint32_t cp = (uint32_t) ((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                if (cp >= 0xd800u && cp <= 0xdbffu) {
                    if (i + 11 < tail_json.size() && tail_json[i + 6] == '\\' && tail_json[i + 7] == 'u') {
                        int s0 = speculative_copy_json_detail::hex_val(tail_json[i + 8]);
                        int s1 = speculative_copy_json_detail::hex_val(tail_json[i + 9]);
                        int s2 = speculative_copy_json_detail::hex_val(tail_json[i + 10]);
                        int s3 = speculative_copy_json_detail::hex_val(tail_json[i + 11]);
                        if (s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0) {
                            const uint32_t lo = (uint32_t) ((s0 << 12) | (s1 << 8) | (s2 << 4) | s3);
                            if (lo >= 0xdc00u && lo <= 0xdfffu) {
                                const uint32_t full = 0x10000u + (((cp - 0xd800u) << 10) | (lo - 0xdc00u));
                                speculative_copy_json_detail::append_utf8(plain_out, full);
                                has_escape = true;
                                i += 11;
                                break;
                            }
                        }
                    }
                    // Unpaired high surrogate (e.g. awaiting low surrogate at a token boundary): do not emit
                    // a truncated prefix or drop the surrogate silently.
                    if (q < 0 && i + 11 < tail_json.size() && i < safe_tail_begin) {
                        plain_out.clear();
                        has_escape = false;
                        i += 5;
                        continue;
                    }
                    return false;
                }
                if (cp >= 0xdc00u && cp <= 0xdfffu) {
                    if (q < 0 && i < safe_tail_begin) {
                        plain_out.clear();
                        has_escape = false;
                        i += 5;
                        continue;
                    }
                    return false;
                }
                speculative_copy_json_detail::append_utf8(plain_out, cp);
                has_escape = true;
                i += 5;
            } break;
            default:
                if (q < 0 && i < safe_tail_begin) {
                    plain_out.clear();
                    has_escape = false;
                    continue;
                }
                return false;
        }
    }

    if ((int32_t) plain_out.size() < min_req) {
        return false;
    }
    if (!after_opener && !has_escape && !dangling_bs && !allow_comma_opener) {
        return false;
    }
    return true;
}

// Forward-escape a raw byte slice `data[start_off .. total_len)` into a JSON string body,
// stopping cleanly on control boundaries (`valid[i] == 0`) or UTF-8 character boundaries past `max_json_bytes`.
inline void common_json_escape_slice(
        const char    * data,
        const uint8_t * valid,
        size_t          total_len,
        size_t          start_off,
        size_t          max_json_bytes,
        std::string   & out,
        bool          & has_escapable) {
    out.clear();
    has_escapable = false;
    out.reserve(std::min<size_t>(max_json_bytes + 8, total_len > start_off ? total_len - start_off + 32 : 8));

    static constexpr char k_hex[] = "0123456789abcdef";
    for (size_t i = start_off; i < total_len; ++i) {
        if (valid != nullptr && valid[i] == 0) {
            break;
        }
        const unsigned char uc = (unsigned char) data[i];
        if (!out.empty() && out.size() >= max_json_bytes && (uc & 0xc0u) != 0x80u) {
            break;
        }
        switch (uc) {
            case '"':  out.append("\\\""); has_escapable = true; break;
            case '\\': out.append("\\\\"); has_escapable = true; break;
            case '\b': out.append("\\b");  has_escapable = true; break;
            case '\f': out.append("\\f");  has_escapable = true; break;
            case '\n': out.append("\\n");  has_escapable = true; break;
            case '\r': out.append("\\r");  has_escapable = true; break;
            case '\t': out.append("\\t");  has_escapable = true; break;
            default:
                if (uc < 0x20u) {
                    out.append("\\u00");
                    out.push_back(k_hex[(uc >> 4) & 0xfu]);
                    out.push_back(k_hex[uc & 0xfu]);
                    has_escapable = true;
                } else {
                    out.push_back((char) uc);
                }
                break;
        }
    }
}

// Incremental O(1)-amortized byte 8-gram index over decoded history tokens.
struct common_speculative_copy_json_index {
    static constexpr uint32_t K_BUCKETS   = 1u << 18; // 262,144 buckets (1 MiB)
    static constexpr uint32_t K_MASK      = K_BUCKETS - 1u;
    static constexpr size_t   K_MAX_BYTES = 4u << 20; // cap at 4 MiB decoded text (~1M tokens)

    std::vector<int32_t>     head;
    std::vector<int32_t>     prev;
    std::string              src_bytes;
    std::vector<uint8_t>     src_valid;    // 1 = valid decoded byte, 0 = control-token boundary
    std::vector<llama_token> indexed_toks; // full indexed token history so interior edits always invalidate

    int32_t n_tok_seen = 0;
    int32_t valid_run  = 0;

    static inline uint32_t hash8(const char * p) {
        uint64_t x = 0;
        std::memcpy(&x, p, sizeof(x));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return (uint32_t) x & K_MASK;
    }

    void clear() {
        if (!head.empty()) {
            std::fill(head.begin(), head.end(), -1);
        }
        prev.clear();
        src_bytes.clear();
        src_valid.clear();
        indexed_toks.clear();
        n_tok_seen = 0;
        valid_run  = 0;
    }

    void update(const llama_vocab * vocab, const llama_token * hist, int32_t p_hi) {
        if (vocab == nullptr || hist == nullptr || p_hi < 0) {
            return;
        }
        if (p_hi < n_tok_seen ||
                (n_tok_seen > 0 && (indexed_toks.size() != (size_t) n_tok_seen ||
                    std::memcmp(indexed_toks.data(), hist, (size_t) n_tok_seen * sizeof(llama_token)) != 0))) {
            clear();
        }
        if (p_hi == 0) {
            return;
        }
        if (head.empty()) {
            head.assign(K_BUCKETS, -1);
        }
        std::string piece;
        for (int32_t t_idx = n_tok_seen; t_idx < p_hi; ++t_idx) {
            indexed_toks.push_back(hist[t_idx]);
            if (src_bytes.size() >= K_MAX_BYTES) {
                continue;
            }
            piece.clear();
            if (!speculative_copy_json_detail::token_piece_append(vocab, hist[t_idx], piece)) {
                src_bytes.push_back('\0');
                src_valid.push_back(0);
                prev.push_back(-1);
                valid_run = 0;
                continue;
            }
            for (const char ch : piece) {
                if (src_bytes.size() >= K_MAX_BYTES) {
                    break;
                }
                const int32_t pos = (int32_t) src_bytes.size();
                src_bytes.push_back(ch);
                src_valid.push_back(1);
                prev.push_back(-1);
                valid_run++;
                if (valid_run >= 8) {
                    const uint32_t h = hash8(src_bytes.data() + pos - 7);
                    prev[pos] = head[h];
                    head[h]   = pos;
                }
            }
        }
        n_tok_seen = p_hi;
    }
};

// Per-sequence span and cooldown state for copy-json.
struct common_speculative_copy_json_state {
    int32_t start     = 4;
    int32_t cool_base = 2;
    int32_t cur_span  = 0;
    int32_t cool      = 0;
    int32_t n_fail    = 0;
    int32_t last_n    = 0;

    common_speculative_copy_json_index index;

    uint64_t n_rounds = 0;
    uint64_t n_gen    = 0;
    uint64_t n_acc    = 0;
    uint64_t n_full   = 0;
    uint64_t n_poor   = 0;

    void reset() {
        cur_span = 0;
        cool     = 0;
        n_fail   = 0;
        last_n   = 0;
        index.clear();
        n_rounds = 0;
        n_gen    = 0;
        n_acc    = 0;
        n_full   = 0;
        n_poor   = 0;
    }

    int32_t want(int32_t max_cap) {
        if (max_cap <= 0) {
            return 0;
        }
        if (cool > 0) {
            cool--;
            return 0;
        }
        return std::min(max_cap, cur_span > 0 ? cur_span : start);
    }

    void on_draft(int32_t n) {
        last_n = n;
        if (n > 0) {
            n_rounds++;
            n_gen += (uint64_t) n;
        }
    }

    void on_accept(int32_t n_accepted, int32_t max_cap) {
        const int32_t n   = last_n;
        const int32_t acc = std::max<int32_t>(0, std::min<int32_t>(n_accepted, n));
        last_n = 0;
        n_acc += (uint64_t) acc;
        if (n <= 0) {
            return;
        }
        const int32_t cur = cur_span > 0 ? cur_span : start;
        if (acc >= n) {
            n_full++;
            n_fail   = 0;
            cur_span = std::min(std::max(1, max_cap), std::max(cur, n) * 2);
            return;
        }
        cur_span = start;
        if (acc * 2 < n) {
            n_poor++;
            if (cool_base > 0) {
                n_fail = std::min(n_fail + 1, 8);
                cool   = std::min(common_speculative_copy_json_params::COOL_MAX, cool_base << (n_fail - 1));
            }
        } else {
            n_fail = 0;
        }
    }
};

// Propose up to `n_span` tokens by matching an unescaped JSON string suffix against raw context bytes
// and re-escaping/re-tokenizing the continuation.
inline std::vector<llama_token> common_speculative_copy_json_propose(
        const common_speculative_copy_json_params & cp,
        const llama_vocab                         * vocab,
        const llama_token                         * hist,
        int32_t                                     n,
        llama_token                                 id_last,
        int32_t                                     n_span,
        int32_t                                     n_src = -1,
        common_speculative_copy_json_index        * index = nullptr) {
    std::vector<llama_token> span;
    if (!cp.enabled || vocab == nullptr || hist == nullptr || n <= 0 || n_span <= 0) {
        return span;
    }

    common_speculative_copy_json_index local_idx;
    common_speculative_copy_json_index & idx = index != nullptr ? *index : local_idx;

    const int32_t p_hi = (cp.src_all || n_src < 0) ? n : std::min(n, n_src);
    if (p_hi <= 0) {
        return span;
    }
    idx.update(vocab, hist, p_hi);
    if (idx.src_bytes.size() < 9 || idx.head.empty()) {
        return span;
    }

    // Build recent suffix from up to 48 non-control tokens ending at `id_last`.
    constexpr int32_t K_TAIL_TOKS = 48;
    std::vector<llama_token> tail_toks;
    tail_toks.reserve(K_TAIL_TOKS);
    if (id_last < 0 || llama_vocab_is_control(vocab, id_last)) {
        return span;
    }
    tail_toks.push_back(id_last);
    for (int32_t i = n - 1; i >= 0 && (int32_t) tail_toks.size() < K_TAIL_TOKS; --i) {
        if (hist[i] < 0 || llama_vocab_is_control(vocab, hist[i])) {
            break;
        }
        tail_toks.push_back(hist[i]);
    }
    std::string tail_json;
    tail_json.reserve(256);
    for (auto it = tail_toks.rbegin(); it != tail_toks.rend(); ++it) {
        if (!speculative_copy_json_detail::token_piece_append(vocab, *it, tail_json)) {
            tail_json.clear();
        }
    }

    std::string plain;
    bool has_escape   = false;
    bool dangling_bs  = false;
    bool after_opener = false;
    if (!common_json_unescape_suffix(tail_json, cp.min_bytes, plain, has_escape, dangling_bs, after_opener)) {
        return span;
    }

    const size_t min_check = (size_t) std::max(common_speculative_copy_json_params::MIN_FLOOR, cp.min_bytes);
    if (plain.size() < min_check) {
        return span;
    }
    const size_t   max_back = std::min<size_t>(plain.size(), std::max<size_t>(min_check, 64));
    const uint32_t h        = common_speculative_copy_json_index::hash8(plain.data() + plain.size() - 8);

    const int32_t n_src_bytes = (int32_t) idx.src_bytes.size();
    const int32_t stop_byte   = cp.scan_max > 0 ? std::max<int32_t>(0, n_src_bytes - cp.scan_max) : 0;
    const size_t  max_jbytes  = std::max<size_t>(64, (size_t) n_span * 16 + 32);

    std::string cont_json;
    std::string best_cont;
    size_t best_matched = 0;
    int32_t probes = 0;
    for (int32_t pos = idx.head[h]; pos >= stop_byte && probes < 64; pos = idx.prev[pos], ++probes) {
        if (pos + 1 < (int32_t) min_check || pos + 1 >= n_src_bytes) {
            continue;
        }
        if (idx.src_valid[(size_t) pos + 1] == 0) {
            continue;
        }
        size_t matched = 0;
        while (matched < max_back &&
                (int32_t) matched <= pos &&
                idx.src_valid[(size_t) pos - matched] != 0 &&
                idx.src_bytes[(size_t) pos - matched] == plain[plain.size() - 1 - matched]) {
            ++matched;
        }
        if (matched < min_check || matched <= best_matched) {
            continue;
        }

        bool cont_has_escapable = false;
        common_json_escape_slice(idx.src_bytes.data(), idx.src_valid.data(),
                idx.src_bytes.size(), (size_t) pos + 1, max_jbytes, cont_json, cont_has_escapable);
        if (cont_json.empty()) {
            continue;
        }
        if (!after_opener && !has_escape && !dangling_bs && !cont_has_escapable) {
            continue;
        }
        if (dangling_bs) {
            if (cont_json[0] != '\\') {
                continue;
            }
            cont_json.erase(cont_json.begin());
            if (cont_json.empty()) {
                continue;
            }
        }
        best_matched = matched;
        best_cont    = std::move(cont_json);
        if (best_matched >= max_back) {
            break;
        }
    }
    if (best_cont.empty()) {
        return span;
    }
    cont_json = std::move(best_cont);

    std::string last_piece;
    std::vector<llama_token> toks;
    if (speculative_copy_json_detail::token_piece_append(vocab, id_last, last_piece) &&
            !last_piece.empty() && last_piece.size() <= 64) {
        std::vector<llama_token> joined = common_tokenize(vocab, last_piece + cont_json, false, false);
        if (joined.size() > 1 && joined[0] == id_last) {
            toks.assign(joined.begin() + 1, joined.end());
        }
    }
    if (toks.empty()) {
        toks = common_tokenize(vocab, cont_json, false, false);
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i] < 0 || llama_vocab_is_control(vocab, toks[i])) {
            toks.resize(i);
            break;
        }
    }
    if ((int32_t) toks.size() > n_span) {
        toks.resize((size_t) n_span);
    }
    if (toks.size() < 2 && n_span >= 2) {
        return span;
    }
    return toks;
}
