#pragma once

#include "llama.h"
#include "json.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>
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
//  - repeat: the same call in each of the last N tool-calling assistant messages (each call judged alone, so parallel
//    calls in one message do not hide or implicate each other).
//  - cycle: the last N periods of 2..6 flattened calls repeat (A,B,A,B...), each call with the same result as one period ago.
//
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

// canonical text of a JSON value: object keys sorted, no whitespace
inline void canonical(const common_json & j, std::string & out, int depth = 0) {
    if (depth > 64) { out += "?"; return; }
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
            canonical(*p.second, out, depth + 1);
            out += ',';
        }
        out += '}';
    } else if (j.is_array()) {
        out += '[';
        for (size_t i = 0; i < j.size(); ++i) {
            canonical(j.at(i), out, depth + 1);
            out += ',';
        }
        out += ']';
    } else {
        out += j.dump_safe();
    }
}

// arguments arrive as a JSON string (OpenAI) or already as an object
inline std::string canonical_args(const common_json & args) {
    std::string out;
    if (args.is_string()) {
        const std::string raw = args.get<std::string>();
        const size_t b = raw.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) {
            return "{}";
        }
        common_json parsed = common_json::parse_no_throw(raw);
        if (parsed.is_discarded()) {
            return "raw:" + raw;
        }
        canonical(parsed, out);
    } else if (args.is_null()) {
        return "{}";
    } else {
        canonical(args, out);
    }
    return out;
}

inline uint64_t signature(const std::string & name, const common_json & args) {
    uint64_t h = fnv(FNV0, name);
    h = fnv(h, "\0", 1);
    return fnv(h, canonical_args(args));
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
    return a.sig == b.sig && a.has_res && b.has_res && ((a.err && b.err) || a.res == b.res);
}

inline bool looks_like_error(const std::string & head) {
    size_t b = head.find_first_not_of(" \t\r\n\"'[{");
    std::string s = head.substr(b == std::string::npos ? head.size() : b, 48);
    for (auto & c : s) { c = (char) std::tolower((unsigned char) c); }
    static const char * const pre[] = { "error", "exception", "traceback", "fatal", "failed" };
    for (const char * p : pre) {
        if (s.rfind(p, 0) == 0) { return true; }
    }
    if (!head.empty() && head[0] == '{') {
        if (head.find("\"error\"") != std::string::npos || head.find("\"is_error\":true") != std::string::npos ||
            head.find("\"is_error\": true") != std::string::npos || head.find("\"success\":false") != std::string::npos ||
            head.find("\"success\": false") != std::string::npos) {
            return true;
        }
    }
    return false;
}

// hash a tool message's content without keeping a copy beyond this call; err = explicit error marker
inline void result_of(const common_json & msg, event & ev) {
    ev.has_res = true;
    uint64_t h = FNV0;
    std::string head;
    auto add = [&](const std::string & s) {
        if (head.size() < 256) { head.append(s, 0, 256 - head.size()); }
        h = fnv(h, s);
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
    ev.err = looks_like_error(head);
    if (msg.contains("is_error") && msg.at("is_error").is_boolean() && msg.at("is_error").get<bool>()) {
        ev.err = true;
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

// events of the tool-calling assistant messages after the last user message (at most 64 such messages)
inline std::vector<std::vector<event>> collect(const common_json & messages) {
    std::vector<std::vector<event>> out;
    if (!messages.is_array()) { return out; }
    const size_t n = messages.size();
    size_t lo = n > 512 ? n - 512 : 0;
    for (size_t i = n; i-- > lo;) {
        if (role_of(messages.at(i)) == "user") { lo = i + 1; break; }
    }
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
        std::vector<event> evs(calls.size());
        std::vector<int> pick(calls.size(), -1);
        auto tc_id = [](const common_json & o, const char * key) -> std::string {
            return o.is_object() && o.contains(key) && o.at(key).is_string() ? o.at(key).get<std::string>() : "";
        };
        for (size_t c = 0; c < calls.size(); ++c) {                      // pair by id first
            const std::string id = tc_id(calls.at(c), "id");
            if (id.empty()) { continue; }
            for (size_t r = 0; r < results.size(); ++r) {
                if (!used[r] && tc_id(*results[r], "tool_call_id") == id) { used[r] = true; pick[c] = (int) r; break; }
            }
        }
        for (size_t c = 0; c < calls.size(); ++c) {                      // then in order, id-less results only
            if (pick[c] >= 0) { continue; }
            for (size_t r = 0; r < results.size(); ++r) {
                if (!used[r] && tc_id(*results[r], "tool_call_id").empty()) { used[r] = true; pick[c] = (int) r; break; }
            }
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
            ev.sig = signature(fn->at("name").get<std::string>(), args);
            if (pick[c] >= 0) { result_of(*results[pick[c]], ev); }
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

inline const event * find_sig(const std::vector<event> & v, uint64_t sig) {
    for (const auto & e : v) { if (e.sig == sig) { return &e; } }
    return nullptr;
}

inline report analyze(const common_json & messages, const config & cfg) {
    report rep;
    if (cfg.mode == MODE_OFF) { return rep; }
    try {
        const int warn_at  = std::max(2, cfg.warn_at);
        const int block_at = std::max(warn_at, cfg.block_at);
        const auto msgs = collect(messages);
        if (msgs.empty()) { return rep; }
        std::string best_name;
        int best = 0;
        bool best_cycle = false;
        auto note_block = [&](uint64_t sig, const std::string & name, int cnt) {
            for (auto & b : rep.blocked) { if (b.sig == sig) { return; } }
            rep.blocked.push_back({sig, name, cnt});
        };
        // repeats: every call of the latest message, judged alone
        const auto & last = msgs.back();
        for (const auto & ev : last) {
            if (!ev.has_res) { continue; }
            int cnt = 1;
            event cur = ev;
            for (size_t k = msgs.size() - 1; k-- > 0;) {
                const event * prev = find_sig(msgs[k], ev.sig);
                if (prev == nullptr || !same_outcome(*prev, cur)) { break; }
                cur = *prev;
                ++cnt;
            }
            if (cnt >= block_at) { note_block(ev.sig, ev.name, cnt); }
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
                for (size_t j = nf - p; j < nf; ++j) { note_block(flat[j].sig, flat[j].name, reps); }
            }
            if (reps > best) { best = reps; best_name = names; best_cycle = true; }
        }
        rep.count = best;
        rep.cycle = best_cycle;
        if (best >= warn_at) {
            rep.level = (cfg.mode == MODE_BLOCK && best >= block_at) ? LEVEL_BLOCK : LEVEL_WARN;
            if (cfg.mode != MODE_BLOCK) { rep.blocked.clear(); }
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

// is a newly generated call one the report says to block? (never true without an earlier identical failure)
inline bool is_blocked(const report & rep, const std::string & name, const common_json & args) {
    if (rep.level != LEVEL_BLOCK) { return false; }
    try {
        const uint64_t s = signature(name, args);
        for (const auto & b : rep.blocked) { if (b.sig == s) { return true; } }
    } catch (...) {}
    return false;
}

// Warning goes to the END of the prompt only: appended to the last tool message, or as a new final user message.
// Everything before it is unchanged, so the prompt cache prefix is untouched.
inline void apply_warning(common_json & messages, const std::string & note) {
    if (!messages.is_array() || messages.size() == 0) { return; }
    try {
        common_json & last = messages[messages.size() - 1];
        if (last.is_object() && role_of(last) == "tool" && last.contains("content") && last.at("content").is_string()) {
            last["content"] = last.at("content").get<std::string>() + "\n\n" + note;
            return;
        }
        messages.push_back({{"role", "user"}, {"content", note}});
    } catch (...) {}
}

// Non-streaming OpenAI chat response: remove only the blocked tool calls. If none are left the choice ends with
// finish_reason "stop" and the notice as content. Returns the number of calls removed.
inline int filter_response(common_json & resp, const report & rep) {
    int removed = 0;
    if (rep.level != LEVEL_BLOCK) { return 0; }
    try {
        if (!resp.is_object() || !resp.contains("choices") || !resp.at("choices").is_array()) { return 0; }
        std::string names;
        for (size_t i = 0; i < resp.at("choices").size(); ++i) {
            common_json & msg = resp["choices"][i]["message"];
            if (!msg.is_object() || !msg.contains("tool_calls") || !msg.at("tool_calls").is_array()) { continue; }
            common_json keep = common_json::array();
            int dropped = 0;
            const common_json calls = msg.at("tool_calls");
            for (size_t c = 0; c < calls.size(); ++c) {
                const common_json & call = calls.at(c);
                bool drop = false;
                if (call.is_object() && call.contains("function") && call.at("function").is_object()) {
                    const common_json & fn = call.at("function");
                    if (fn.contains("name") && fn.at("name").is_string()) {
                        drop = is_blocked(rep, fn.at("name").get<std::string>(), fn.contains("arguments") ? fn.at("arguments") : common_json());
                        if (drop) { names += (names.empty() ? "" : ", ") + clean_name(fn.at("name").get<std::string>()); }
                    }
                }
                if (drop) { ++dropped; } else { keep.push_back(call); }
            }
            if (dropped == 0) { continue; }
            removed += dropped;
            const std::string text = "[Server notice: blocked repeated tool call: " + rep.reason + ". Not executed; change approach.]";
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
            resp["agent_loop_guard"] = { {"action", "blocked"}, {"blocked_calls", removed}, {"names", names}, {"count", rep.count}, {"reason", rep.reason} };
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
