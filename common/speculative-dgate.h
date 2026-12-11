#pragma once

// Per-depth confidence stop gates (LLAMA_SPEC_DGATE, default unset = off) and per-round draft log
// (LLAMA_SPEC_DGATE_LOG=<path>, default unset = off).
//
// Generalizes LLAMA_SPEC_CONF_STOP from a single uniform threshold to per-depth thresholds sK (K = 2..15)
// and selectable running-product mode (mode=kept | mode=top1).
//
// Exactness rule (MUST be preserved):
//   A gate for 1-based draft slot j (j >= 2) may only use information known BEFORE token d_j is drawn:
//   - earlier kept drafts' own probabilities q_i(d_i) (i < j), and/or
//   - earlier slots' top-1 probabilities max_x q_i(x) (i < j), and
//   - slot j's top-1 probability max_x q_j(x) (determined by context + d_1..d_{j-1}, before drawing d_j).
//   NEVER gate on q_j(d_j) (the realized probability of the candidate token d_j itself). Dropping slot j
//   based on its own draw would bias the kept token's conditional distribution under exact min(1, p/q)
//   verification, because the verifier's residual step expects draws from the unmodified q_j.
//   With pre-draw information only, the draft length L is a stopping time of the drafter's own draws
//   (the event {L >= j} depends only on d_1..d_{j-1} and the distribution q_j), so exact p/q verification
//   preserves the exact target output distribution.
//
// Running-product modes (evaluated before keeping 1-based slot K >= 2):
//   - mode=kept (default, matches CONF_STOP):
//       prod_kept(K-1) = prod_{i=1..K-1} q_i(d_i)
//       stop before keeping slot K if prod_kept(K-1) * max_x q_K(x) < thr[K]
//   - mode=top1:
//       prod_top1(K-1) = prod_{i=1..K-1} max_x q_i(x)
//       stop before keeping slot K if prod_top1(K-1) * max_x q_K(x) < thr[K]
//
// 1-based slot numbering and preset "g7" mapping:
//   Draft slots are numbered K = 1, 2, ..., n_max.
//   Key sK sets the threshold checked BEFORE keeping slot K: if the gate trips at sK, the round stops
//   with slots 1..K-1 kept (i.e. "stop after draft K-1", keeping K-1 draft tokens).
//   Preset "g7" expands to: s3=0.25,s4=0.25,s5=0.25,s6=0.3,s7=0.3
//     s3=0.25 -> stop before slot 3 (after draft 2, keeping 2 drafts) when product < 0.25
//     s4=0.25 -> stop before slot 4 (after draft 3, keeping 3 drafts) when product < 0.25
//     s5=0.25 -> stop before slot 5 (after draft 4, keeping 4 drafts) when product < 0.25
//     s6=0.3  -> stop before slot 6 (after draft 5, keeping 5 drafts) when product < 0.3
//     s7=0.3  -> stop before slot 7 (after draft 6, keeping 6 drafts) when product < 0.3
//   This matches the schedule "stop after drafts 2-4 below 0.25, stop after drafts 5-6 below 0.3"
//   1-to-1 in our pre-draw slot numbering. Post-draw "drop slot j" rules are intentionally not part of
//   g7 because gating on q_j(d_j) would violate the pre-draw stopping-time rule for exact p/q verify.
//
// Note on CUDA graph rebuilds: variable draft widths benefit from LLAMA_SPEC_VGRAPH=1 so each depth
// change does not pay a graph rebuild.
//
// Per-round tuning log (LLAMA_SPEC_DGATE_LOG=<path>, independent of LLAMA_SPEC_DGATE):
//   Buffered per sequence in memory and appended at slot end (and on begin/free safety nets).
//   One space-separated line per verified speculative round:
//     <round_id> <n_drafted> <qmax_1> <qkept_1> ... <qmax_N> <qkept_N> <n_accepted>
//   where qmax_k = max_x q_k(x), qkept_k = q_k(d_k) (-1.000000 if no drafter probability is available),
//   and n_accepted is the count accepted by verification.

#include "llama.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

enum common_spec_dgate_mode {
    COMMON_SPEC_DGATE_MODE_KEPT = 0,
    COMMON_SPEC_DGATE_MODE_TOP1 = 1,
};

struct common_spec_dgate_config {
    static constexpr int MIN_SLOT = 2;
    static constexpr int MAX_SLOT = 15;

    bool                   enabled = false;
    bool                   invalid = false; // true when LLAMA_SPEC_DGATE was set to a malformed value
    common_spec_dgate_mode mode    = COMMON_SPEC_DGATE_MODE_KEPT;

    // Indexed by 1-based draft slot K (MIN_SLOT..MAX_SLOT); 0.0f means no gate at slot K.
    std::array<float, MAX_SLOT + 1> thr = {};

    float threshold(int slot_1based) const {
        if (!enabled || slot_1based < MIN_SLOT || slot_1based > MAX_SLOT) {
            return 0.0f;
        }
        return thr[(size_t) slot_1based];
    }

    const char * mode_name() const {
        return mode == COMMON_SPEC_DGATE_MODE_TOP1 ? "top1" : "kept";
    }

    std::string format() const {
        std::string out = std::string("mode=") + mode_name();
        for (int k = MIN_SLOT; k <= MAX_SLOT; ++k) {
            if (thr[(size_t) k] > 0.0f) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), ", s%d=%.4g", k, (double) thr[(size_t) k]);
                out += buf;
            }
        }
        return out;
    }
};

inline std::string common_spec_dgate_trim(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) {
        --e;
    }
    return s.substr(b, e - b);
}

// Strict parser for LLAMA_SPEC_DGATE.
// Returns true if the spec is valid (either explicitly off or valid enabled config).
// Returns false with `err` populated on any syntax error, bad key, or out-of-range value; `out` is left disabled.
inline bool common_spec_dgate_parse(const char * raw, common_spec_dgate_config & out, std::string & err) {
    out = {};
    err.clear();
    if (raw == nullptr || *raw == '\0') {
        return true;
    }

    const std::string full = common_spec_dgate_trim(raw);
    if (full.empty() || full == "0" || full == "off") {
        return true;
    }

    common_spec_dgate_config cfg;
    size_t pos = 0;
    while (true) {
        const size_t comma = full.find(',', pos);
        const std::string tok = common_spec_dgate_trim(
                comma == std::string::npos ? full.substr(pos) : full.substr(pos, comma - pos));
        if (tok.empty()) {
            err = "empty entry";
            return false;
        }

        if (tok == "g7") {
            // Preset g7 -> s3=0.25,s4=0.25,s5=0.25,s6=0.3,s7=0.3
            cfg.thr[3] = 0.25f;
            cfg.thr[4] = 0.25f;
            cfg.thr[5] = 0.25f;
            cfg.thr[6] = 0.3f;
            cfg.thr[7] = 0.3f;
        } else {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                err = "expected key=value or preset 'g7', got '" + tok + "'";
                return false;
            }
            const std::string key = common_spec_dgate_trim(tok.substr(0, eq));
            const std::string val = common_spec_dgate_trim(tok.substr(eq + 1));
            if (key.empty() || val.empty()) {
                err = "empty key or value in '" + tok + "'";
                return false;
            }

            if (key == "mode") {
                if (val == "kept") {
                    cfg.mode = COMMON_SPEC_DGATE_MODE_KEPT;
                } else if (val == "top1") {
                    cfg.mode = COMMON_SPEC_DGATE_MODE_TOP1;
                } else {
                    err = "invalid mode '" + val + "' (expected kept or top1)";
                    return false;
                }
            } else if (key.size() >= 2 && key.size() <= 3 && key[0] == 's') {
                if (key[1] < '1' || key[1] > '9') {
                    err = "invalid slot key '" + key + "' (expected s2..s15)";
                    return false;
                }
                int slot = 0;
                for (size_t i = 1; i < key.size(); ++i) {
                    if (key[i] < '0' || key[i] > '9') {
                        err = "invalid slot key '" + key + "' (expected s2..s15)";
                        return false;
                    }
                    slot = slot * 10 + (key[i] - '0');
                }
                if (slot < common_spec_dgate_config::MIN_SLOT || slot > common_spec_dgate_config::MAX_SLOT) {
                    err = "slot key '" + key + "' out of range (expected s2..s15)";
                    return false;
                }
                if (val[0] == '+' || val[0] == '-' ||
                        (val.size() >= 2 && val[0] == '0' && (val[1] == 'x' || val[1] == 'X'))) {
                    err = "invalid threshold '" + val + "' for '" + key + "' (expected float in [0, 1))";
                    return false;
                }
                char * end = nullptr;
                const float t = std::strtof(val.c_str(), &end);
                if (end == val.c_str() || (end && *end != '\0') || !std::isfinite(t) || t < 0.0f || t >= 1.0f) {
                    err = "invalid threshold '" + val + "' for '" + key + "' (expected float in [0, 1))";
                    return false;
                }
                cfg.thr[(size_t) slot] = t;
            } else {
                err = "unknown key '" + key + "' (expected s2..s15, mode, or preset 'g7')";
                return false;
            }
        }

        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }

    bool any_active = false;
    for (int k = common_spec_dgate_config::MIN_SLOT; k <= common_spec_dgate_config::MAX_SLOT; ++k) {
        if (cfg.thr[(size_t) k] > 0.0f) {
            any_active = true;
            break;
        }
    }
    if (!any_active) {
        err = "no positive threshold configured";
        return false;
    }

    cfg.enabled = true;
    out = cfg;
    return true;
}

inline const common_spec_dgate_config & common_spec_dgate_cfg() {
    static const common_spec_dgate_config cfg = [] {
        common_spec_dgate_config c;
        const char * raw = std::getenv("LLAMA_SPEC_DGATE");
        std::string err;
        if (!common_spec_dgate_parse(raw, c, err)) {
            LOG_WRN("spec: LLAMA_SPEC_DGATE='%s' invalid (%s); DGATE and LLAMA_SPEC_CONF_STOP gates disabled\n", raw, err.c_str());
            c = {};
            c.invalid = true;
            return c;
        }
        if (c.enabled) {
            const char * cs = std::getenv("LLAMA_SPEC_CONF_STOP");
            if (cs && *cs && std::strcmp(cs, "0") != 0) {
                LOG_WRN("spec: LLAMA_SPEC_DGATE overrides LLAMA_SPEC_CONF_STOP='%s'\n", cs);
            }
            LOG_WRN("spec: LLAMA_SPEC_DGATE enabled (%s)\n", c.format().c_str());
        }
        return c;
    }();
    return cfg;
}

inline const std::string & common_spec_dgate_log_path() {
    static const std::string path = [] {
        const char * raw = std::getenv("LLAMA_SPEC_DGATE_LOG");
        if (raw == nullptr || *raw == '\0') {
            return std::string();
        }
        std::string p(raw);
        LOG_WRN("spec: LLAMA_SPEC_DGATE_LOG enabled: %s\n", p.c_str());
        return p;
    }();
    return path;
}

inline bool common_spec_dgate_log_enabled() {
    return !common_spec_dgate_log_path().empty();
}

struct common_spec_dgate_logger {
    bool        enabled       = false;
    bool        write_warned  = false;
    uint64_t    next_round_id = 0;
    std::string path;

    // Indexed by seq_id: pending (qmax, qkept) pairs for the in-flight draft round, and buffered output lines.
    std::vector<std::vector<std::pair<float, float>>> pending;
    std::vector<std::string>                          buf;

    common_spec_dgate_logger() = default;
    common_spec_dgate_logger(const common_spec_dgate_logger &) = delete;
    common_spec_dgate_logger & operator=(const common_spec_dgate_logger &) = delete;
    common_spec_dgate_logger(common_spec_dgate_logger &&) = default;
    common_spec_dgate_logger & operator=(common_spec_dgate_logger &&) = default;
    ~common_spec_dgate_logger() {
        flush_all();
    }

    void init(uint32_t n_seq) {
        path = common_spec_dgate_log_path();
        enabled = !path.empty();
        if (!enabled) {
            return;
        }
        pending.assign(n_seq, {});
        buf.assign(n_seq, {});
    }

    void clear_pending(llama_seq_id seq_id) {
        if (!enabled || seq_id < 0 || (size_t) seq_id >= pending.size()) {
            return;
        }
        pending[(size_t) seq_id].clear();
    }

    void set_pending(llama_seq_id seq_id, std::vector<std::pair<float, float>> && slots) {
        if (!enabled || seq_id < 0) {
            return;
        }
        const size_t idx = (size_t) seq_id;
        if (idx >= pending.size()) {
            pending.resize(idx + 1);
            buf.resize(idx + 1);
        }
        pending[idx] = std::move(slots);
    }

    void on_accept(llama_seq_id seq_id, uint16_t n_accepted, int32_t n_drafted) {
        if (!enabled || seq_id < 0 || (size_t) seq_id >= pending.size()) {
            return;
        }
        const size_t idx = (size_t) seq_id;
        auto & slots = pending[idx];
        if (slots.empty()) {
            return;
        }
        if (n_drafted >= 0 && (size_t) n_drafted < slots.size()) {
            slots.resize((size_t) n_drafted);
        }
        if (slots.empty()) {
            return;
        }
        const size_t n_d = slots.size();
        const size_t n_a = std::min<size_t>(n_accepted, n_d);

        std::string & out = buf[idx];
        char tmp[64];
        std::snprintf(tmp, sizeof(tmp), "%" PRIu64 " %zu", next_round_id++, n_d);
        out.append(tmp);
        for (const auto & p : slots) {
            std::snprintf(tmp, sizeof(tmp), " %.6f %.6f", (double) p.first, (double) p.second);
            out.append(tmp);
        }
        std::snprintf(tmp, sizeof(tmp), " %zu\n", n_a);
        out.append(tmp);

        slots.clear();
    }

    void flush_seq(llama_seq_id seq_id) {
        if (!enabled || seq_id < 0) {
            return;
        }
        const size_t idx = (size_t) seq_id;
        if (idx < pending.size()) {
            pending[idx].clear();
        }
        if (idx >= buf.size() || buf[idx].empty()) {
            return;
        }
        write_bytes(buf[idx]);
        buf[idx].clear();
    }

    void flush_all() {
        if (!enabled) {
            return;
        }
        for (auto & p : pending) {
            p.clear();
        }
        for (auto & b : buf) {
            if (!b.empty()) {
                write_bytes(b);
                b.clear();
            }
        }
    }

private:
    static std::mutex & file_mutex() {
        static std::mutex mtx;
        return mtx;
    }

    void write_bytes(const std::string & data) {
        if (data.empty() || path.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(file_mutex());
        std::ofstream ofs(path, std::ios::out | std::ios::app | std::ios::binary);
        if (!ofs) {
            if (!write_warned) {
                write_warned = true;
                LOG_WRN("spec: LLAMA_SPEC_DGATE_LOG failed to open '%s' for append\n", path.c_str());
            }
            return;
        }
        ofs.write(data.data(), (std::streamsize) data.size());
        if (!ofs && !write_warned) {
            write_warned = true;
            LOG_WRN("spec: LLAMA_SPEC_DGATE_LOG failed writing to '%s'\n", path.c_str());
        }
    }
};
