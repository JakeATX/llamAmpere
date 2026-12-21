#pragma once

#include "llama.h"
#include "json.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct server_loop_guard {
    std::array<llama_token, 64> history = {};
    std::array<uint64_t, 64> matches = {};
    int next = 0;
    int size = 0;
    int period = 0;
    double repeats = 0;

    bool accept(llama_token tok, int reps, int span) {
        if (reps == 0) {
            return false;
        }
        bool stopped = false;
        for (int p = 1; p <= size; ++p) {
            auto & count = matches[p - 1];
            count = tok == history[(next + 64 - p) % 64] ? count + 1 : 0;
            const uint64_t stretch = count + p;
            if (!stopped && count > 0 && (stretch >= uint64_t(reps)*p || (stretch >= uint64_t(span) && stretch >= uint64_t(4)*p))) {
                period = p;
                repeats = double(stretch)/p;
                stopped = true;
            }
        }
        history[next] = tok;
        next = (next + 1) % 64;
        if (size < 64) {
            ++size;
        }
        return stopped;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Agent failure-loop guard (multi-turn). OFF by default (--agent-loop-guard, per request "agent_loop_guard").
//
// The server is stateless, but every chat request carries the whole history: assistant tool_calls and the tool results
// that answered them. This detector reads that history and finds a tool call that the agent keeps repeating without
// getting anywhere. A call is identified by tool name + canonical arguments (object key order does not matter).
// Failure evidence is only: the result is an explicit error, or the result is identical to the same call's previous
// result. A different result (polling that progresses, a retry that succeeded) restarts the count. A call whose result
// is missing is never counted. Pure CPU code, no server state, never throws.
//
// A call is only ever BLOCKED when its repeated outcomes include an explicit error; identical successful results can
// warn but are never cut.
//  - repeat: the same call in each of the last N tool-calling assistant messages (each call judged alone, so parallel
//    calls in one message do not hide or implicate each other).
//  - cycle: the last N periods of 2..6 flattened calls repeat (A,B,A,B...), each call with the same result as one period ago.
//
// Limits: only the last 64 tool-calling assistant messages are kept, so a cycle of p calls can be seen at most 64/p times
// (thresholds above that never fire for it). Analysis budget: 256 calls, 256 results, ids <= 256 bytes, arguments <= 64 KiB
// each and 1 MiB in all (a larger one is hashed raw, or detection is skipped), no parsing of strings with > 2,000 ':'.
// Count N = number of consecutive attempts that carry the evidence. warn_at 3: two identical failed tries can be a
// legitimate retry, the third is not. block_at 5: leaves the model two more tries after the warning before a call is cut.
// ---------------------------------------------------------------------------------------------------------------------
namespace agent_loop {

enum mode_t { MODE_OFF = 0, MODE_WARN = 1, MODE_BLOCK = 2 };
enum level_t { LEVEL_NONE = 0, LEVEL_WARN = 1, LEVEL_BLOCK = 2 };

struct config {
    int mode     = MODE_OFF;
    int warn_at  = 3;
    int block_at = 5;
};

struct stuck_call {
    uint64_t    sig = 0;
    std::string name;
    int         count = 0;
    bool        cycle = false;
};

struct report {
    level_t                 level = LEVEL_NONE;
    int                     count = 0;      // highest evidence count found
    bool                    cycle = false;  // the top finding is a cycle, not a single repeated call
    std::string             reason;         // short text for logs and the response field
    std::string             note;           // text to append to the end of the prompt when level >= WARN
    std::vector<stuck_call> blocked;        // calls at or above block_at: a new call with this signature is blocked
};

inline uint64_t fnv(uint64_t h, const char * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= (unsigned char) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}
inline uint64_t fnv(uint64_t h, const std::string & s) { return fnv(h, s.data(), s.size()); }
static constexpr uint64_t FNV0 = 1469598103934665603ULL;
static constexpr size_t MAX_STRUCTURED = 64 * 1024;   // larger results are not parsed
static constexpr size_t MAX_ARG_BYTES = 64 * 1024, MAX_ARG_TOTAL = 1024 * 1024, MAX_COLONS = 2000;   // arguments: see canonical_args

// canonical text of a JSON value: object keys sorted, no whitespace
inline void canonical(const common_json & j, std::string & out, bool & ok, int depth = 0) {
    if (depth > 64) { ok = false; return; }   // too deep: the caller must not use this text as an equality key
    if (j.is_object()) {
        std::vector<std::pair<std::string, const common_json *>> kv;
        for (const auto & e : j.items()) {
            kv.emplace_back(e.k, &e.v);
        }
        std::stable_sort(kv.begin(), kv.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        out += '{';
        for (const auto & p : kv) {
            out += common_json::make(p.first).dump_safe();
            out += ':';
            canonical(*p.second, out, ok, depth + 1);
            out += ',';
        }
        out += '}';
    } else if (j.is_array()) {
        out += '[';
        for (size_t i = 0; i < j.size(); ++i) {
            canonical(j.at(i), out, ok, depth + 1);
            out += ',';
        }
        out += ']';
    } else {
        out += j.dump_safe();
    }
}

// arguments arrive as a JSON string (OpenAI) or already as an object; false = not canonicalisable (too deep)
inline size_t count_colons(const std::string & t) {
    size_t n = 0;
    for (char c : t) { n += (c == ':'); }
    return n;
}

// bytes of argument text looked at (summed by the caller against MAX_ARG_TOTAL)
inline bool canonical_args(const common_json & args, std::string & out, size_t * bytes = nullptr) {
    bool ok = true;
    if (args.is_string()) {
        const std::string raw = args.get<std::string>();
        if (bytes) { *bytes += raw.size(); }
        const size_t b = raw.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) {
            out = "{}";
            return true;
        }
        // one argument string over 64 KiB, or wider than 2,000 members: raw bytes are hashed, nothing is parsed
        if (raw.size() > MAX_ARG_BYTES || count_colons(raw) > MAX_COLONS) {
            out = "raw:" + raw;
            return true;
        }
        common_json parsed = common_json::parse_no_throw(raw);
        if (parsed.is_discarded()) {
            out = "raw:" + raw;
            return true;
        }
        canonical(parsed, out, ok);
    } else if (args.is_null()) {
        out = "{}";
    } else if (args.is_object() && args.size() > MAX_COLONS) {   // key count, no copy
        out = "rawobj:" + args.dump_safe();
    } else {
        canonical(args, out, ok);
    }
    return ok;
}

// false when the arguments are deeper than the limit: such a call is excluded from matching
inline bool signature(const std::string & name, const common_json & args, uint64_t & sig, size_t * bytes = nullptr) {
    std::string c;
    if (!canonical_args(args, c, bytes)) { return false; }
    uint64_t h = fnv(FNV0, name);
    h = fnv(h, "\0", 1);
    sig = fnv(h, c);
    return true;
}

struct event {
    uint64_t    sig = 0;
    uint64_t    res = 0;
    bool        has_res = false;
    bool        err = false;
    std::string name;
};

// the same call, and its result repeats or both are explicit errors
inline bool same_outcome(const event & a, const event & b) {
    // the error status must match: a change of status starts a new chain
    return a.sig == b.sig && a.has_res && b.has_res && a.err == b.err && (a.err || a.res == b.res);
}


// analysis budget (checked before any work; over budget = detection skipped, no error)
static constexpr size_t MAX_CALLS = 256, MAX_RESULTS = 256, MAX_ID_BYTES = 256;

// a structured value that really signals an error: not null, not empty, not false, not 0
inline bool meaningful(const common_json & v) {
    if (v.is_null()) { return false; }
    if (v.is_boolean()) { return v.get<bool>(); }
    if (v.is_string()) { return v.get<std::string>().find_first_not_of(" \t\r\n") != std::string::npos; }
    if (v.is_number()) { return v.dump() != "0" && v.dump() != "0.0"; }
    return !v.empty();
}

// result text -> explicit failure? JSON objects are read by key (success:true wins; "error":null is no error);
// anything that is not JSON is judged by its first words only.
inline bool text_is_error(const std::string & text) {
    const size_t b = text.find_first_not_of(" \t\r\n");
    if (b != std::string::npos && (text[b] == '{' || text[b] == '[')) {
        if (text.size() <= MAX_STRUCTURED && count_colons(text) <= MAX_COLONS) {
            common_json j = common_json::parse_no_throw(text);
            if (!j.is_discarded()) {
                if (!j.is_object()) { return false; }
                if (j.contains("is_error") && j.at("is_error").is_boolean()) { return j.at("is_error").get<bool>(); }   // explicit flag wins
                for (const char * k : {"success", "ok"}) {
                    if (j.contains(k) && j.at(k).is_boolean()) {
                        if (j.at(k).get<bool>()) { return false; }   // explicit success wins
                        return true;
                    }
                }
                if (j.contains("is_error") && meaningful(j.at("is_error"))) { return true; }
                if (j.contains("error") && meaningful(j.at("error"))) { return true; }
                if (j.contains("status") && j.at("status").is_string()) {
                    std::string st = j.at("status").get<std::string>();
                    for (auto & c : st) { c = (char) std::tolower((unsigned char) c); }
                    if (st == "error" || st == "failed" || st == "failure") { return true; }
                }
                return false;
            }
        }
        // JSON too large to read: treated as unstructured text, prefix check only (a '{' start matches no prefix)
    }
    std::string s = text.substr(b == std::string::npos ? text.size() : b, 48);
    for (auto & c : s) { c = (char) std::tolower((unsigned char) c); }
    static const char * const pre[] = { "error", "exception", "traceback", "fatal", "failed" };
    for (const char * p : pre) {
        const size_t n = std::strlen(p);
        // the word must end there: "Error: x" and "error x" count, "Errors: 0" does not
        if (s.rfind(p, 0) == 0 && (s.size() == n || !std::isalnum((unsigned char) s[n]))) { return true; }
    }
    return false;
}

// hash a tool message's content without keeping a copy beyond this call; err = explicit error marker
inline void result_of(const common_json & msg, event & ev) {
    ev.has_res = true;
    uint64_t h = FNV0;
    bool err = false;
    auto add = [&](const std::string & t) {
        if (text_is_error(t)) { err = true; }
        h = fnv(h, t);
        h = fnv(h, "\x1f", 1);
    };
    if (msg.contains("content")) {
        const common_json & c = msg.at("content");
        if (c.is_string()) {
            add(c.get<std::string>());
        } else if (c.is_array()) {
            for (size_t i = 0; i < c.size(); ++i) {
                const common_json & part = c.at(i);
                if (part.is_object() && part.contains("text") && part.at("text").is_string()) {
                    add(part.at("text").get<std::string>());
                } else {
                    add(part.dump_safe());
                }
            }
        } else if (!c.is_null()) {
            add(c.dump_safe());
        }
    }
    ev.res = h;
    ev.err = err;
    // an explicit flag on the message wins over any text reading
    if (msg.contains("is_error") && msg.at("is_error").is_boolean()) {
        ev.err = msg.at("is_error").get<bool>();
    } else if (msg.contains("status") && msg.at("status").is_string()) {
        std::string st = msg.at("status").get<std::string>();
        for (auto & c : st) { c = (char) std::tolower((unsigned char) c); }
        if (st == "error" || st == "failed" || st == "failure") { ev.err = true; }
        else if (st == "ok" || st == "success" || st == "completed") { ev.err = false; }
    }
}

inline std::string role_of(const common_json & m) {
    if (m.is_object() && m.contains("role") && m.at("role").is_string()) {
        return m.at("role").get<std::string>();
    }
    return "";
}

inline std::string clean_name(const std::string & s) {
    std::string o;
    for (char c : s) {
        if ((unsigned char) c >= 32 && c != '`' && o.size() < 64) { o += c; }
    }
    return o;
}

// events of the tool-calling assistant messages after the last user message (at most 64 such messages).
// over_budget = more than MAX_CALLS calls / MAX_RESULTS results in the window or an id longer than MAX_ID_BYTES:
// the caller skips detection.
inline std::vector<std::vector<event>> collect(const common_json & messages, bool & over_budget) {
    std::vector<std::vector<event>> out;
    over_budget = false;
    if (!messages.is_array()) { return out; }
    const size_t n = messages.size();
    size_t lo = n > 512 ? n - 512 : 0;
    for (size_t i = n; i-- > lo;) {
        if (role_of(messages.at(i)) == "user") { lo = i + 1; break; }
    }
    {   // the last 64 tool-calling assistant messages first, then the budget on that window
        std::vector<size_t> at;
        for (size_t i = lo; i < n; ++i) {
            const common_json & m = messages.at(i);
            if (role_of(m) == "assistant" && m.contains("tool_calls") && m.at("tool_calls").is_array()) { at.push_back(i); }
        }
        if (at.size() > 64) { lo = at[at.size() - 64]; }
    }
    size_t arg_bytes = 0;
    {   // budget, cheap counts only
        size_t calls = 0, results = 0;
        for (size_t i = lo; i < n; ++i) {
            const common_json & m = messages.at(i);
            const std::string r = role_of(m);
            if (r == "tool" || r == "function") { ++results; }
            else if (r == "assistant" && m.contains("tool_calls") && m.at("tool_calls").is_array()) { calls += m.at("tool_calls").size(); }
            if (calls > MAX_CALLS || results > MAX_RESULTS) { over_budget = true; return out; }
        }
    }
    auto id_of = [&](const common_json & o, const char * key, std::string & id) -> bool {
        id.clear();
        if (o.is_object() && o.contains(key) && o.at(key).is_string()) {
            id = o.at(key).get<std::string>();
            if (id.size() > MAX_ID_BYTES) { over_budget = true; return false; }
        }
        return true;
    };
    for (size_t i = lo; i < n; ++i) {
        const common_json & m = messages.at(i);
        if (role_of(m) != "assistant" || !m.contains("tool_calls") || !m.at("tool_calls").is_array()) { continue; }
        const common_json & calls = m.at("tool_calls");
        // the consecutive tool/function messages that follow answer this message's calls
        std::vector<const common_json *> results;
        size_t j = i + 1;
        for (; j < n; ++j) {
            const std::string r = role_of(messages.at(j));
            if (r != "tool" && r != "function") { break; }
            results.push_back(&messages.at(j));
        }
        std::vector<bool> used(results.size(), false);
        std::unordered_map<std::string, size_t> by_id;      // first result per id
        std::vector<size_t> idless;                         // results without an id, in order
        std::string id;
        for (size_t r = 0; r < results.size(); ++r) {
            if (!id_of(*results[r], "tool_call_id", id)) { out.clear(); return out; }
            if (id.empty()) { idless.push_back(r); } else { by_id.emplace(id, r); }
        }
        std::vector<int> pick(calls.size(), -1);
        for (size_t c = 0; c < calls.size(); ++c) {                      // pair by id first
            if (!id_of(calls.at(c), "id", id)) { out.clear(); return out; }
            if (id.empty()) { continue; }
            auto it = by_id.find(id);
            if (it != by_id.end() && !used[it->second]) { used[it->second] = true; pick[c] = (int) it->second; }
        }
        size_t next_idless = 0;
        for (size_t c = 0; c < calls.size(); ++c) {                      // then in order, id-less results only
            if (pick[c] >= 0) { continue; }
            while (next_idless < idless.size() && used[idless[next_idless]]) { ++next_idless; }
            if (next_idless < idless.size()) { used[idless[next_idless]] = true; pick[c] = (int) idless[next_idless]; }
        }
        std::vector<event> kept;
        for (size_t c = 0; c < calls.size(); ++c) {
            const common_json & call = calls.at(c);
            if (!call.is_object()) { continue; }
            const common_json * fn = call.contains("function") && call.at("function").is_object() ? &call.at("function") : &call;
            if (!fn->contains("name") || !fn->at("name").is_string()) { continue; }
            event ev;
            ev.name = clean_name(fn->at("name").get<std::string>());
            const common_json args = fn->contains("arguments") ? fn->at("arguments") : common_json();
            const bool sig_ok = signature(fn->at("name").get<std::string>(), args, ev.sig, &arg_bytes);
            if (arg_bytes > MAX_ARG_TOTAL) { over_budget = true; out.clear(); return out; }
            if (sig_ok && pick[c] >= 0) { result_of(*results[pick[c]], ev); }   // too-deep arguments: never matched
            kept.push_back(std::move(ev));
        }
        if (!kept.empty()) {
            out.push_back(std::move(kept));
            if (out.size() > 64) { out.erase(out.begin()); }
        }
        i = j - 1;
    }
    return out;
}

inline report analyze(const common_json & messages, const config & cfg) {
    report rep;
    if (cfg.mode == MODE_OFF) { return rep; }
    try {
        const int warn_at  = std::max(2, cfg.warn_at);
        const int block_at = std::max(warn_at, cfg.block_at);
        bool over = false;
        const auto msgs = collect(messages, over);
        if (over || msgs.empty()) { return rep; }   // over the analysis budget: skip detection, no error
        std::string best_name;
        int best = 0;
        bool best_cycle = false;
        // a call is only ever blocked when its repeated outcomes include a real error; identical SUCCESS results
        // (a poll that does not move) can warn but are never cut
        auto note_block = [&](uint64_t sig, const std::string & name, int cnt, bool cyc) {
            for (auto & b : rep.blocked) { if (b.sig == sig) { return; } }
            rep.blocked.push_back({sig, name, cnt, cyc});
        };
        // first event per signature in each message, indexed once
        // a signature seen twice in one message with different outcomes is ambiguous (nullptr): it ends the chain there
        std::vector<std::unordered_map<uint64_t, const event *>> idx(msgs.size());
        for (size_t k = 0; k < msgs.size(); ++k) {
            for (const auto & e : msgs[k]) {
                auto ins = idx[k].emplace(e.sig, &e);
                if (!ins.second && ins.first->second != nullptr && !same_outcome(*ins.first->second, e)) { ins.first->second = nullptr; }
            }
        }
        const auto & last = msgs.back();
        for (const auto & ev : last) {
            if (!ev.has_res || idx.back().at(ev.sig) == nullptr) { continue; }
            int cnt = 1;
            const event * cur = &ev;
            for (size_t k = msgs.size() - 1; k-- > 0;) {
                auto it = idx[k].find(ev.sig);
                if (it == idx[k].end() || it->second == nullptr || !same_outcome(*it->second, *cur)) { break; }
                cur = it->second;
                ++cnt;
            }
            // hard rule: the most recent result is a real error and the run of errors (a status change ends it) is long enough
            if (cnt >= block_at && ev.err) { note_block(ev.sig, ev.name, cnt, false); }
            if (cnt > best) { best = cnt; best_name = ev.name; best_cycle = false; }
        }
        // cycles of 2..6 flattened calls (calls inside a message are ordered by signature)
        std::vector<event> flat;
        for (const auto & m : msgs) {
            std::vector<event> s = m;
            std::stable_sort(s.begin(), s.end(), [](const event & a, const event & b) { return a.sig < b.sig; });
            flat.insert(flat.end(), s.begin(), s.end());
        }
        const size_t nf = flat.size();
        for (size_t p = 2; p <= 6 && nf >= 2 * p; ++p) {
            size_t run = 0;
            for (size_t j = nf; j-- > p;) {
                if (same_outcome(flat[j - p], flat[j])) { ++run; } else { break; }
            }
            const int reps = 1 + (int) (run / p);
            if (reps < 2) { continue; }
            std::vector<uint64_t> seen;
            std::string names;
            for (size_t j = nf - p; j < nf; ++j) {
                if (std::find(seen.begin(), seen.end(), flat[j].sig) == seen.end()) {
                    seen.push_back(flat[j].sig);
                    names += (names.empty() ? "" : ", ") + flat[j].name;
                }
            }
            if (seen.size() < 2) { continue; }                       // a single call repeating is the repeat rule
            if (reps >= block_at) {
                // a member is cut only when every occurrence of it in the cycle (so its most recent one too) is an error
                const size_t lo = nf - (size_t) reps * p;
                for (uint64_t sg : seen) {
                    bool all_err = true;
                    std::string nm;
                    for (size_t j = lo; j < nf; ++j) { if (flat[j].sig == sg) { all_err = all_err && flat[j].err; nm = flat[j].name; } }
                    if (all_err) { note_block(sg, nm, reps, true); }
                }
            }
            if (reps > best) { best = reps; best_name = names; best_cycle = true; }
        }
        rep.count = best;
        rep.cycle = best_cycle;
        if (best >= warn_at) {
            rep.level = (cfg.mode == MODE_BLOCK && !rep.blocked.empty()) ? LEVEL_BLOCK : LEVEL_WARN;
            if (rep.level != LEVEL_BLOCK) { rep.blocked.clear(); }
            rep.reason = best_cycle ? "cycle of tool calls (" + best_name + ") repeated " + std::to_string(best) + " times with the same results"
                                    : "tool call " + best_name + " repeated " + std::to_string(best) + " times with the same arguments and the same or an error result";
            rep.note = std::string("[Server notice: ") + rep.reason + ". Repeating it again will not change the outcome. "
                     "Change the arguments, try a different approach, or tell the user what is blocking you.]";
        }
    } catch (...) {
        return report();
    }
    return rep;
}

// the stuck_call a newly generated call matches, or nullptr (never for a call with no earlier identical failure)
inline const stuck_call * find_blocked(const report & rep, const std::string & name, const common_json & args) {
    if (rep.level != LEVEL_BLOCK) { return nullptr; }
    try {
        uint64_t s = 0;
        if (!signature(name, args, s)) { return nullptr; }
        for (const auto & b : rep.blocked) { if (b.sig == s) { return &b; } }
    } catch (...) {}
    return nullptr;
}
inline bool is_blocked(const report & rep, const std::string & name, const common_json & args) {
    return find_blocked(rep, name, args) != nullptr;
}

// Warning goes to the END of the prompt only: a text part or suffix on the last tool message, or a new final user
// message. Earlier messages are not edited. (Whether a template re-renders earlier tokens when a user message is
// added is template-specific, which is why tool content is extended in place whenever it can be.)
// Returns false when nothing was added. A trailing assistant message (prefill / continuation) is never followed by
// a notice: that would change the request from a continuation to a new turn.
inline bool apply_warning(common_json & messages, const std::string & note) {
    if (!messages.is_array() || messages.size() == 0) { return false; }
    try {
        common_json & last = messages[messages.size() - 1];
        const std::string role = role_of(last);
        if (role == "assistant") { return false; }
        if (role == "tool") {
            if (!last.contains("content")) { return false; }   // missing field: left to the existing request validation
            if (last.at("content").is_null()) {
                last["content"] = note;
                return true;
            }
            if (last.at("content").is_string()) {
                last["content"] = last.at("content").get<std::string>() + "\n\n" + note;
                return true;
            }
            if (last.at("content").is_array()) {
                last["content"].push_back({{"type", "text"}, {"text", note}});
                return true;
            }
            return false;
        }
        messages.push_back({{"role", "user"}, {"content", note}});
        return true;
    } catch (...) {}
    return false;
}

// Non-streaming OpenAI chat response: remove only the blocked tool calls. If none are left the choice ends with
// finish_reason "stop" and the notice as content. Notice and response field come from the calls really removed.
// Returns the number of calls removed.
inline int filter_response(common_json & resp, const report & rep, std::string * what = nullptr) {
    int removed = 0;
    if (rep.level != LEVEL_BLOCK) { return 0; }
    try {
        if (!resp.is_object() || !resp.contains("choices") || !resp.at("choices").is_array()) { return 0; }
        std::vector<stuck_call> gone;
        for (size_t i = 0; i < resp.at("choices").size(); ++i) {
            common_json & msg = resp["choices"][i]["message"];
            if (!msg.is_object() || !msg.contains("tool_calls") || !msg.at("tool_calls").is_array()) { continue; }
            common_json keep = common_json::array();
            std::vector<stuck_call> here;
            const common_json calls = msg.at("tool_calls");
            for (size_t c = 0; c < calls.size(); ++c) {
                const common_json & call = calls.at(c);
                const stuck_call * hit = nullptr;
                if (call.is_object() && call.contains("function") && call.at("function").is_object()) {
                    const common_json & fn = call.at("function");
                    if (fn.contains("name") && fn.at("name").is_string()) {
                        hit = find_blocked(rep, fn.at("name").get<std::string>(), fn.contains("arguments") ? fn.at("arguments") : common_json());
                    }
                }
                if (hit) { here.push_back(*hit); } else { keep.push_back(call); }
            }
            if (here.empty()) { continue; }
            removed += (int) here.size();
            std::string list;
            for (const auto & h : here) {
                list += (list.empty() ? "" : ", ") + clean_name(h.name) + " (" + std::to_string(h.count) + " identical attempts" + (h.cycle ? ", repeating cycle" : "") + ")";
                gone.push_back(h);
            }
            const std::string text = "[Server notice: blocked repeated tool call: " + list + ". Not executed; change approach.]";
            if (keep.size() == 0) {
                msg.erase("tool_calls");
                std::string old = msg.contains("content") && msg.at("content").is_string() ? msg.at("content").get<std::string>() : "";
                msg["content"] = old.empty() ? text : old + "\n\n" + text;
                resp["choices"][i]["finish_reason"] = "stop";
            } else {
                msg["tool_calls"] = keep;
            }
        }
        if (removed > 0) {
            std::string names;
            int top = 0;
            for (const auto & g : gone) { names += (names.empty() ? "" : ", ") + clean_name(g.name); top = std::max(top, g.count); }
            resp["agent_loop_guard"] = { {"action", "blocked"}, {"blocked_calls", removed}, {"names", names}, {"count", top} };
            if (what) { *what = names + " (up to " + std::to_string(top) + " identical attempts)"; }
        }
    } catch (...) {}
    return removed;
}

// "off" / "warn" / "block"; true = block, false = off; anything else = def
inline int parse_mode(const common_json & v, int def) {
    if (v.is_boolean()) { return v.get<bool>() ? MODE_BLOCK : MODE_OFF; }
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "off") { return MODE_OFF; }
        if (s == "warn") { return MODE_WARN; }
        if (s == "block" || s == "on") { return MODE_BLOCK; }
    }
    return def;
}

} // namespace agent_loop
