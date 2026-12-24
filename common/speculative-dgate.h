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
//   Key sK (alias dropK) sets the threshold checked BEFORE keeping slot K: if the gate trips at sK, the round ends
//   with slots 1..K-1 kept. The drafter has already computed q_K at that point (one draft step is paid), so this is a
//   "drop draft K" gate in cost terms: it saves the verify position, not the draft step.
//   Preset "g7" expands to: s3=0.25,s4=0.25,s5=0.25,s6=0.3,s7=0.3 (drop-only form of the schedule, kept as before).
//
// Stop gates (stopK, K = 1..14) and the deepest-draft gate (droplast), added for MEGAK3-DGATE:
//   stopK=t   checked right AFTER keeping slot K: if P(K) < t the round ends with K kept and slot K+1 is never drafted
//             (saves the draft step and the verify position). P(K) is the running product through slot K in the
//             configured mode (kept: prod q_i(d_i), top1: prod max_x q_i(x), i = 1..K). Every factor belongs to a slot
//             that is already kept, so the decision uses only information known before d_{K+1} is drawn: exact.
//   droplast=t  extra drop gate on the round's deepest slot (K == the round's draft cap, known before the round's
//             last draw): trips when P(K-1) * max_x q_K(x) < max(sK, t). Pre-draw like sK, so exact.
//   Preset "g7sd" (stop and drop schedule, top-1 product):
//     mode=top1, stop2=0.25, stop3=0.25, stop4=0.25, s5=0.3, stop5=0.3, stop6=0.3, droplast=0.4
//     = stop after drafts 2-4 below 0.25, drop draft 5 below 0.3, stop after drafts 5-6 below 0.3,
//       drop the deepest draft below 0.4. Later keys override it (e.g. "g7sd,mode=kept,stop3=0.2").
//   Order inside a round: drop gate for slot K (sK / droplast), keep K, stop gate for K (stopK), then slot K+1.
//   Post-draw rules on q_K(d_K) alone are still NOT allowed (see the exactness rule above).
//   Tuning: scripts/spec-dgate-tune.py replays LLAMA_SPEC_DGATE_LOG or LLAMA_SPEC_TOKLOG files and prints a
//   LLAMA_SPEC_DGATE string for the best predicted tokens per ms.
//
// Note on CUDA graph rebuilds: variable draft widths benefit from LLAMA_SPEC_VGRAPH=1 so each depth
// change does not pay a graph rebuild.
//
// Per-round tuning log (LLAMA_SPEC_DGATE_LOG=<path>, independent of LLAMA_SPEC_DGATE):
//   Buffered per sequence in memory and appended at slot end (and on begin/free safety nets).
//   One space-separated line per verified speculative round:
//     <round_id> <n_drafted> <qmax_1> <qkept_1> ... <qmax_N> <qkept_N> <n_accepted> [<cap>]
//   where <cap> (optional, written only when the drafter reports it) is the round's draft cap n_max, and qmax_k = max_x q_k(x), qkept_k = q_k(d_k) (-1.000000 if no drafter probability is available),
//   and n_accepted is the count accepted by verification.

#include "llama.h"
#include "log.h"
#include "speculative-confcal.h"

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
    // Stop gates, indexed by 1-based kept slot K (1..MAX_SLOT-1): after keeping K, end the round if P(K) < stop[K].
    std::array<float, MAX_SLOT + 1> stop = {};
    // Drop gate on the round's deepest slot (K == cap), combined with thr[K] by max.
    float drop_last = 0.0f;

    // drop gate threshold checked before keeping slot K (is_last: K is the round's draft cap)
    float threshold(int slot_1based, bool is_last = false) const {
        if (!enabled || slot_1based < MIN_SLOT || slot_1based > MAX_SLOT) {
            return 0.0f;
        }
        const float t = thr[(size_t) slot_1based];
        return is_last ? std::max(t, drop_last) : t;
    }

    // stop gate threshold checked after keeping slot K
    float stop_threshold(int slot_1based) const {
        if (!enabled || slot_1based < 1 || slot_1based >= MAX_SLOT) {
            return 0.0f;
        }
        return stop[(size_t) slot_1based];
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
        for (int k = 1; k < MAX_SLOT; ++k) {
            if (stop[(size_t) k] > 0.0f) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), ", stop%d=%.4g", k, (double) stop[(size_t) k]);
                out += buf;
            }
        }
        if (drop_last > 0.0f) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), ", droplast=%.4g", (double) drop_last);
            out += buf;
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
        } else if (tok == "g7sd") {
            // Preset g7sd: stop after drafts 2-4 below 0.25, drop draft 5 below 0.3, stop after drafts 5-6 below 0.3,
            // drop the deepest draft below 0.4, on the top-1 running product
            cfg.mode      = COMMON_SPEC_DGATE_MODE_TOP1;
            cfg.stop[2]   = 0.25f;
            cfg.stop[3]   = 0.25f;
            cfg.stop[4]   = 0.25f;
            cfg.thr[5]    = 0.3f;
            cfg.stop[5]   = 0.3f;
            cfg.stop[6]   = 0.3f;
            cfg.drop_last = 0.4f;
        } else {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                err = "expected key=value or preset 'g7' / 'g7sd', got '" + tok + "'";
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
            } else {
                // slot keys: sK / dropK (drop gate before keeping K, K = 2..15), stopK (stop after keeping K,
                // K = 1..14), droplast (drop gate on the round's deepest slot)
                int kind = -1; // 0 = drop, 1 = stop, 2 = droplast
                std::string digits;
                if (key == "droplast") {
                    kind = 2;
                } else if (key.rfind("stop", 0) == 0) {
                    kind = 1;
                    digits = key.substr(4);
                } else if (key.rfind("drop", 0) == 0) {
                    kind = 0;
                    digits = key.substr(4);
                } else if (key[0] == 's') {
                    kind = 0;
                    digits = key.substr(1);
                }
                if (kind < 0) {
                    err = "unknown key '" + key + "' (expected s2..s15, drop2..drop15, stop1..stop14, droplast, mode, "
                          "or preset 'g7' / 'g7sd')";
                    return false;
                }
                int slot = 0;
                if (kind != 2) {
                    const int lo = kind == 1 ? 1 : common_spec_dgate_config::MIN_SLOT;
                    const int hi = kind == 1 ? common_spec_dgate_config::MAX_SLOT - 1 : common_spec_dgate_config::MAX_SLOT;
                    if (digits.empty() || digits.size() > 2 || digits[0] < '1' || digits[0] > '9') {
                        err = "invalid slot key '" + key + "'";
                        return false;
                    }
                    for (char ch : digits) {
                        if (ch < '0' || ch > '9') {
                            err = "invalid slot key '" + key + "'";
                            return false;
                        }
                        slot = slot * 10 + (ch - '0');
                    }
                    if (slot < lo || slot > hi) {
                        err = "slot key '" + key + "' out of range (" + (kind == 1 ? "stop1..stop14" : "s2..s15") + ")";
                        return false;
                    }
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
                if (kind == 0) {
                    cfg.thr[(size_t) slot] = t;
                } else if (kind == 1) {
                    cfg.stop[(size_t) slot] = t;
                } else {
                    cfg.drop_last = t;
                }
            }
        }

        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }

    bool any_active = cfg.drop_last > 0.0f;
    for (int k = 1; k <= common_spec_dgate_config::MAX_SLOT; ++k) {
        if (cfg.thr[(size_t) k] > 0.0f || cfg.stop[(size_t) k] > 0.0f) {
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

// Reference replay of one logged round under cfg (the semantics the drafter sites implement; used by the unit
// test and mirrored by scripts/spec-dgate-tune.py). qmax/qkept: the round's n logged slots (slot K at index K-1),
// cap: the round's draft cap (<= 0: unknown, taken as n). Returns the number of slots kept (0..n);
// *n_steps (optional) gets the number of draft steps computed (a drop at K computes K steps and keeps K-1).
// A slot with an unknown probability (< 0) passes every gate and resets nothing (the runtime has a q there).
inline int common_spec_dgate_replay_len(const common_spec_dgate_config & cfg, int n, const float * qmax,
        const float * qkept, int cap, int * n_steps = nullptr) {
    if (cap <= 0) {
        cap = n;
    }
    double prod = 1.0;
    int kept = 0;
    int steps = 0;
    for (int k = 1; k <= n; ++k) {
        ++steps;
        const float qm = qmax[k - 1];
        const float qk = cfg.mode == COMMON_SPEC_DGATE_MODE_TOP1 ? qm : qkept[k - 1];
        if (qm >= 0.0f) {
            const float thr = cfg.threshold(k, k == cap);
            if (thr > 0.0f && prod * (double) qm < (double) thr) {
                break;
            }
        }
        kept = k;
        if (qk >= 0.0f) {
            prod *= (double) qk;
        }
        if (k < cap && k < n && qk >= 0.0f) {
            const float st = cfg.stop_threshold(k);
            if (st > 0.0f && prod < (double) st) {
                break;
            }
        }
    }
    if (n_steps) {
        *n_steps = steps;
    }
    return kept;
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
    // LLAMA_SPEC_CONF_CAL: feed every verified round to the calibrator (no file needed)
    common_spec_confcal * cc  = nullptr;
    bool                  cc_top1 = false; // calibrate x_j on the top-1 product (LLAMA_SPEC_DGATE mode=top1), else the kept product
    std::vector<int64_t>  t_start; // per seq: wall time at the start of the in-flight round (us), 0 = unknown
    uint64_t    next_round_id = 0;
    std::string path;

    // Indexed by seq_id: pending (qmax, qkept) pairs for the in-flight draft round, and buffered output lines.
    std::vector<std::vector<std::pair<float, float>>> pending;
    std::vector<int>                                  pending_cap; // round draft cap, -1 = not reported
    std::vector<std::string>                          buf;

    common_spec_dgate_logger() = default;
    common_spec_dgate_logger(const common_spec_dgate_logger &) = delete;
    common_spec_dgate_logger & operator=(const common_spec_dgate_logger &) = delete;
    common_spec_dgate_logger(common_spec_dgate_logger &&) = default;
    common_spec_dgate_logger & operator=(common_spec_dgate_logger &&) = default;
    ~common_spec_dgate_logger() {
        flush_all();
    }

    void init(uint32_t n_seq, common_spec_confcal * calib = nullptr, bool calib_top1 = false) {
        path = common_spec_dgate_log_path();
        cc = calib;
        cc_top1 = calib_top1;
        enabled = !path.empty() || cc != nullptr;
        if (!enabled) {
            return;
        }
        pending.assign(n_seq, {});
        pending_cap.assign(n_seq, -1);
        buf.assign(n_seq, {});
        t_start.assign(n_seq, 0);
    }

    void stamp(llama_seq_id seq_id, int64_t now_us) {
        if (!enabled || seq_id < 0) {
            return;
        }
        if ((size_t) seq_id >= t_start.size()) {
            t_start.resize((size_t) seq_id + 1, 0);
        }
        t_start[(size_t) seq_id] = now_us;
    }

    void clear_pending(llama_seq_id seq_id) {
        if (!enabled || seq_id < 0 || (size_t) seq_id >= pending.size()) {
            return;
        }
        pending[(size_t) seq_id].clear();
        pending_cap[(size_t) seq_id] = -1;
        if ((size_t) seq_id < t_start.size()) {
            t_start[(size_t) seq_id] = 0;
        }
    }

    void set_pending(llama_seq_id seq_id, std::vector<std::pair<float, float>> && slots, int cap = -1) {
        if (!enabled || seq_id < 0) {
            return;
        }
        const size_t idx = (size_t) seq_id;
        if (idx >= pending.size()) {
            pending.resize(idx + 1);
            pending_cap.resize(idx + 1, -1);
            buf.resize(idx + 1);
        }
        pending[idx] = std::move(slots);
        pending_cap[idx] = cap;
    }

    void on_accept(llama_seq_id seq_id, uint16_t n_accepted, int32_t n_drafted, int64_t now_us = 0) {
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

        const int64_t t0 = idx < t_start.size() ? t_start[idx] : 0;
        if (idx < t_start.size()) {
            t_start[idx] = 0;
        }
        if (cc != nullptr && n_d <= 64) { // rounds longer than 64 slots do not occur (n_max <= 16)
            // x_j = prod_{i<j} q_i(d_i) * max q_j (pre-draw confidence of slot j; top1 mode: prod_{i<j} max q_i * max q_j),
            // the same product the gate compares; skip rounds without drafter probabilities
            float  xs[64];
            float  prod = 1.0f;
            bool   ok = true;
            for (size_t j = 0; j < n_d && ok; ++j) {
                const float qa = slots[j].first, qb = slots[j].second;
                if (!(std::isfinite(qa) && qa >= 0.0f && qa <= 1.001f && std::isfinite(qb) && qb >= 0.0f && qb <= 1.001f)) { // softmax rounding may give 1.0000001
                    ok = false;
                    break;
                }
                xs[j] = std::min(1.0f, prod * slots[j].first);
                prod *= std::min(1.0f, cc_top1 ? slots[j].first : slots[j].second);
            }
            if (ok) {
                cc->observe(xs, (int) n_d, (int) n_a, (t0 > 0 && now_us > t0) ? now_us - t0 : -1);
            }
        }
        if (path.empty()) {
            slots.clear();
            pending_cap[idx] = -1;
            return;
        }

        std::string & out = buf[idx];
        char tmp[64];
        std::snprintf(tmp, sizeof(tmp), "%" PRIu64 " %zu", next_round_id++, n_d);
        out.append(tmp);
        for (const auto & p : slots) {
            std::snprintf(tmp, sizeof(tmp), " %.6f %.6f", (double) p.first, (double) p.second);
            out.append(tmp);
        }
        if (pending_cap[idx] > 0) {
            std::snprintf(tmp, sizeof(tmp), " %zu %d\n", n_a, pending_cap[idx]);
        } else {
            std::snprintf(tmp, sizeof(tmp), " %zu\n", n_a);
        }
        out.append(tmp);

        slots.clear();
        pending_cap[idx] = -1;
    }

    void flush_seq(llama_seq_id seq_id) {
        if (!enabled || seq_id < 0) {
            return;
        }
        const size_t idx = (size_t) seq_id;
        if (idx < pending.size()) {
            pending[idx].clear();
            pending_cap[idx] = -1;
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
