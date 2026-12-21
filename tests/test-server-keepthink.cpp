// CPU unit test for KEEPTHINK (LLAMA_SERVER_KEEP_THINKING): put back the reasoning a slot cache still holds for
// assistant replies a client sends without it. No model weights: templates render on the CPU, tokens come from a
// byte tokenizer or a vocab-only GGUF.
//
// usage: test-server-keepthink [vocab.gguf] [--tmpl <path> <qwen|nano>]...   (run from the source root)
//   with LLAMA_SERVER_KEEP_THINKING=1: re-insert == preserve-thinking render (byte-identical) on every turn of a
//   10-request agent session, skip rules, n_ctx drop-oldest, revalidation, and the oaicompat parse plumbing;
//   with it unset: the parse leaves every prompt as the client sent it.

#include "server-common.h"
#include "server-keepthink.h"

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        g_checks++;                                              \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static const char * TOOLS_JSON = R"([
 {"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
 {"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}},"required":["path","text"]}}}
])";

struct tmpl_case {
    std::string name;
    std::string path;
    std::string kind; // "qwen": prompt ends in <think>\n, reply = reasoning \n</think>\n\n content; "nano": [THINK]..[/THINK]
};

struct sim {
    common_chat_templates_ptr tmpls;
    std::string               src;
    std::string               kind;
    json                      tools = json::parse(TOOLS_JSON);
    keepthink_tokenize_fn     tok;     // a whole prompt
    keepthink_tokenize_fn     tok_gen; // generated text (no BOS)

    std::string render(const std::vector<common_chat_msg> & msgs, const std::map<std::string, std::string> & kw) const {
        common_chat_templates_inputs in;
        in.use_jinja             = true;
        in.add_generation_prompt = true;
        in.messages              = msgs;
        in.tools                 = common_chat_tools_parse_oaicompat(tools);
        in.chat_template_kwargs  = kw;
        return common_chat_templates_apply(tmpls.get(), in).prompt.str();
    }

    std::string gen_text(const common_chat_msg & m) const {
        std::string calls;
        for (const auto & tc : m.tool_calls) {
            if (kind == "nano") {
                calls += "[TOOL_CALLS]" + tc.name + "[ARGS]" + tc.arguments;
            } else {
                calls += "<tool_call>\n<function=" + tc.name + ">\n</function>\n</tool_call>";
            }
        }
        if (kind == "nano") {
            return "[THINK]" + m.reasoning_content + "[/THINK]" + m.content + calls;
        }
        return m.reasoning_content + "\n</think>\n\n" + m.content + calls;
    }
};

static llama_tokens byte_tok(const std::string & s) {
    llama_tokens r;
    r.reserve(s.size());
    for (unsigned char c : s) {
        r.push_back((llama_token) c);
    }
    return r;
}

static common_chat_msg mk(const std::string & role, const std::string & content, const std::string & reasoning = "",
                          const std::vector<common_chat_tool_call> & calls = {}, const std::string & call_id = "") {
    common_chat_msg m;
    m.role              = role;
    m.content           = content;
    m.reasoning_content = reasoning;
    m.tool_calls        = calls;
    m.tool_call_id      = call_id;
    return m;
}

static common_chat_tool_call call(const std::string & id, const std::string & name, const std::string & args) {
    common_chat_tool_call tc;
    tc.id        = id;
    tc.name      = name;
    tc.arguments = args;
    return tc;
}

// a 10-request agent session: 3 user turns, tool loops in between
static std::vector<common_chat_msg> session_script() {
    std::vector<common_chat_msg> s;
    s.push_back(mk("system", "You are a careful coding agent. Use the tools."));
    s.push_back(mk("user", "The build of foo.cpp fails. Find out why and fix it."));
    for (int t = 0; t < 3; ++t) {
        if (t > 0) {
            s.push_back(mk("user", "Thanks. Now do step " + std::to_string(t + 1) + " of the plan and report back."));
        }
        for (int c = 0; c < 2; ++c) {
            const std::string id = "call_" + std::to_string(t) + "_" + std::to_string(c);
            s.push_back(mk("assistant", "", "Turn " + std::to_string(t) + " call " + std::to_string(c) +
                           ": the user wants the build fixed, so first I need to look at the source of foo.cpp and "
                           "the header it includes before changing anything.",
                           { call(id, "read_file", "{\"path\": \"foo" + std::to_string(t * 2 + c) + ".cpp\"}") }));
            s.push_back(mk("tool", "int main() { return missing_symbol_" + std::to_string(t * 2 + c) + "(); }", "", {}, id));
        }
        s.push_back(mk("assistant", "Step " + std::to_string(t + 1) + " is done: the missing symbol is now declared.",
                       "Turn " + std::to_string(t) + " answer: both files show the same missing declaration, so the "
                       "fix is one extern line in the header; I will report that."));
    }
    return s;
}

static std::vector<common_chat_msg> strip(const std::vector<common_chat_msg> & v) {
    auto r = v;
    for (auto & m : r) {
        m.reasoning_content.clear();
    }
    return r;
}

static int n_assistant(const std::vector<common_chat_msg> & v) {
    int n = 0;
    for (const auto & m : v) {
        n += m.role == "assistant";
    }
    return n;
}

struct sim_state {
    keepthink_store              store;
    std::vector<common_chat_msg> preserve; // what a client that sends reasoning back holds after the session
    llama_tokens                 cache;    // slot 0 at the end
    int64_t                      last_gen   = 0; // where the last generation starts in the cache
    int                          n_requests = 0;
    int                          n_engaged  = 0;
};

// run the session through the store the way the server does: render (re-insert), cache = prompt + generation,
// record + revalidate (send_final_response, release), attach (HTTP side parse of the final reply)
static void run_session(const sim & S, sim_state & st, const char * label, int n_ctx = 1 << 20) {
    const auto script = session_script();
    std::vector<common_chat_msg> preserve;
    int task = 0;
    for (size_t i = 0; i < script.size(); ++i) {
        if (script[i].role != "assistant") {
            preserve.push_back(script[i]);
            continue;
        }
        // request: the client strips every earlier reasoning
        std::vector<common_chat_msg>       msgs = strip(preserve);
        std::map<std::string, std::string> kw;
        auto r = keepthink_apply(msgs, kw, S.src, -1, st.store,
                                 [&](const std::vector<common_chat_msg> & m, const std::map<std::string, std::string> & k) { return S.render(m, k); },
                                 S.tok);
        const std::string got  = S.render(msgs, kw);
        const std::string want = S.render(preserve, {});
        const int n_prev = n_assistant(preserve);
        CHECK(got == want, "[%s] request %d: re-inserted prompt differs from the preserve-thinking render (%zu vs %zu bytes)",
              label, st.n_requests, got.size(), want.size());
        CHECK(r.n_reinserted == n_prev, "[%s] request %d: re-inserted %d of %d replies (why: %s, prefix %d, missing %d)",
              label, st.n_requests, r.n_reinserted, n_prev, r.why.c_str(), r.st.n_prefix, r.st.n_missing);
        if (n_prev > 0) {
            CHECK(r.engaged && r.n_tokens_with > r.n_tokens_without && r.n_diverge > 0 && r.n_diverge < r.n_tokens_without,
                  "[%s] request %d: engaged %d with %d without %d diverge %d", label, st.n_requests, r.engaged,
                  r.n_tokens_with, r.n_tokens_without, r.n_diverge);
            st.n_engaged += r.engaged;
        }
        // the slot reads the prompt, then generates
        const llama_tokens toks = S.tok(got);
        if (!st.cache.empty()) {
            size_t lcp = 0;
            while (lcp < toks.size() && lcp < st.cache.size() && toks[lcp] == st.cache[lcp]) {
                lcp++;
            }
            // with the reasoning back, the prompt leaves the cache only after the previous reply's reasoning
            CHECK(n_prev == 0 || lcp >= (size_t) st.last_gen + KEEPTHINK_HEAD,
                  "[%s] request %d: cache reuse %zu, last generation at %lld", label, st.n_requests, lcp, (long long) st.last_gen);
        }
        const llama_tokens gen = S.tok_gen(S.gen_text(script[i]));
        st.cache = toks;
        st.cache.insert(st.cache.end(), gen.begin(), gen.end() - 1); // the last sampled token is never decoded
        const size_t n_head = std::min(KEEPTHINK_HEAD, gen.size());
        st.store.record(0, ++task, n_ctx, (int64_t) toks.size(), keepthink_hash(toks.data(), toks.size()),
                        llama_tokens(gen.begin(), gen.begin() + n_head));
        st.store.revalidate(0, st.cache.size(), [&](size_t k) { return st.cache[k]; });
        st.store.attach(0, task, script[i]);
        st.last_gen = (int64_t) toks.size();
        preserve.push_back(script[i]);
        st.n_requests++;
    }
    st.preserve = preserve;
}

static keepthink_result apply(const sim & S, const keepthink_store & store, std::vector<common_chat_msg> & msgs,
                              std::map<std::string, std::string> & kw, int n_predict = -1) {
    return keepthink_apply(msgs, kw, S.src, n_predict, store,
                           [&](const std::vector<common_chat_msg> & m, const std::map<std::string, std::string> & k) { return S.render(m, k); },
                           S.tok);
}

static void test_template(const sim & S, const std::string & label) {
    sim_state st;
    run_session(S, st, label.c_str());
    CHECK(st.n_requests == 9, "[%s] %d requests", label.c_str(), st.n_requests);
    fprintf(stderr, "[%s] session: %d requests, %d re-inserted, store %zu entries\n", label.c_str(), st.n_requests,
            st.n_engaged, st.store.size());

    // the follow-up after the last answer
    auto history = st.preserve;
    history.push_back(mk("user", "Great, all done?"));
    const int n_prev = n_assistant(history);
    const std::string want = S.render(history, {});

    {   // reference follow-up re-inserts everything, byte-identical
        auto msgs = strip(history);
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw);
        CHECK(r.engaged && r.n_reinserted == n_prev && S.render(msgs, kw) == want, "[%s] follow-up: %d of %d (%s)",
              label.c_str(), r.n_reinserted, n_prev, r.why.c_str());
    }
    {   // the client sends some reasoning itself: those stay, the rest is filled, still byte-identical
        auto msgs = strip(history);
        int n_client = 0;
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].role == "assistant" && (n_client++ % 2) == 0) {
                msgs[i].reasoning_content = history[i].reasoning_content;
            }
        }
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw);
        CHECK(r.engaged && r.n_reinserted == n_prev - (n_prev + 1) / 2 && S.render(msgs, kw) == want,
              "[%s] mixed: %d re-inserted (%s)", label.c_str(), r.n_reinserted, r.why.c_str());
    }
    {   // edited history: the first user message changed -> no reply is re-inserted
        auto msgs = strip(history);
        msgs[1].content += " (edited)";
        const auto before = msgs;
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw);
        CHECK(!r.engaged && r.st.n_prefix == n_prev, "[%s] edited: engaged %d prefix %d", label.c_str(), r.engaged, r.st.n_prefix);
        CHECK(S.render(msgs, kw) == S.render(before, {}), "[%s] edited: messages changed", label.c_str());
    }
    {   // a different answer text: that reply is not matched; the ones before it still are
        auto msgs = strip(history);
        size_t last = 0;
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].role == "assistant") {
                last = i;
            }
        }
        msgs[last].content += " Edited by the client.";
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw);
        CHECK(r.engaged && r.n_reinserted == n_prev - 1 && r.st.n_missing == 1 && msgs[last].reasoning_content.empty(),
              "[%s] changed answer: %d re-inserted, missing %d", label.c_str(), r.n_reinserted, r.st.n_missing);
    }
    {   // a tool call with other arguments (or another id) is not matched
        auto msgs = strip(history);
        size_t first_call = 0;
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].role == "assistant" && !msgs[i].tool_calls.empty()) {
                first_call = i;
                break;
            }
        }
        msgs[first_call].tool_calls[0].id = "call_other";
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw);
        CHECK(!r.engaged || msgs[first_call].reasoning_content.empty(), "[%s] other tool id got reasoning", label.c_str());
        CHECK(r.st.n_missing == 1, "[%s] other tool id: missing %d", label.c_str(), r.st.n_missing);
        // re-serialized arguments (other whitespace) still match the reply: arguments compare as canonical JSON
        msgs = strip(history);
        msgs[first_call].tool_calls[0].arguments = json::parse(msgs[first_call].tool_calls[0].arguments).dump(2);
        kw.clear();
        r = apply(S, st.store, msgs, kw);
        CHECK(r.st.n_missing == 0, "[%s] canonical args: missing %d", label.c_str(), r.st.n_missing);
        // re-serialized with the object keys in another order (a client that round-trips through a map)
        msgs = strip(history);
        {
            const auto obj = nlohmann::ordered_json::parse(msgs[first_call].tool_calls[0].arguments);
            nlohmann::ordered_json rev = nlohmann::ordered_json::object();
            rev["zz_extra_first"] = 1; // force a different first key even for single-key arguments
            for (auto it = obj.rbegin(); it != obj.rend(); ++it) {
                rev[it.key()] = it.value();
            }
            rev.erase("zz_extra_first");
            msgs[first_call].tool_calls[0].arguments = rev.dump();
        }
        kw.clear();
        r = apply(S, st.store, msgs, kw);
        CHECK(r.st.n_missing == 0, "[%s] reordered args: missing %d", label.c_str(), r.st.n_missing);
        // a cleared slot (prompt_clear) drops every entry of that slot
        sim_state st3;
        run_session(S, st3, (label + "/clear").c_str());
        const size_t n_before = st3.store.size();
        st3.store.revalidate(0, 0, [](size_t) { return (llama_token) 0; });
        CHECK(n_before > 0 && st3.store.size() == 0, "[%s] clear: %zu -> %zu entries", label.c_str(), n_before, st3.store.size());
    }
    {   // ambiguous: the same answer text recorded with another reasoning on another task
        sim_state st2;
        run_session(S, st2, (label + "/amb").c_str());
        size_t last = 0;
        for (size_t i = 0; i < history.size(); ++i) {
            if (history[i].role == "assistant") {
                last = i;
            }
        }
        common_chat_msg other = history[last];
        other.reasoning_content = "A different chain of thought that ended in the same words.";
        const llama_tokens head = { 1, 2, 3, 4 };
        st2.cache.insert(st2.cache.end(), head.begin(), head.end());
        st2.store.record(0, 999, 1 << 20, (int64_t) st2.cache.size() - 4,
                         keepthink_hash(st2.cache.data(), st2.cache.size() - 4), head);
        st2.store.attach(0, 999, other);
        auto msgs = strip(history);
        std::map<std::string, std::string> kw;
        auto r = apply(S, st2.store, msgs, kw);
        CHECK(r.st.n_ambiguous == 1 && msgs[last].reasoning_content.empty(), "[%s] ambiguous: %d", label.c_str(), r.st.n_ambiguous);
        CHECK(r.engaged && r.n_reinserted == n_prev - 1, "[%s] ambiguous: others %d", label.c_str(), r.n_reinserted);
    }
    {   // n_ctx: a reserve that leaves room for all but the oldest reasoning drops exactly the oldest
        auto drop1 = history;
        size_t first = 0;
        for (size_t i = 0; i < drop1.size(); ++i) {
            if (drop1[i].role == "assistant") {
                first = i;
                break;
            }
        }
        drop1[first].reasoning_content.clear();
        const int n_ctx     = 1 << 20;
        const int n_drop1   = (int) S.tok(S.render(drop1, {})).size();
        auto msgs = strip(history);
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw, n_ctx - n_drop1);
        CHECK(r.engaged && r.st.n_dropped_ctx == 1 && r.n_reinserted == n_prev - 1 && msgs[first].reasoning_content.empty() &&
              r.n_tokens_with == n_drop1, "[%s] n_ctx drop oldest: engaged %d dropped %d re-inserted %d with %d want %d",
              label.c_str(), r.engaged, r.st.n_dropped_ctx, r.n_reinserted, r.n_tokens_with, n_drop1);
        // no room at all: nothing re-inserted, messages unchanged
        msgs = strip(history);
        kw.clear();
        const int n_without = (int) S.tok(S.render(msgs, {})).size();
        r = apply(S, st.store, msgs, kw, n_ctx - n_without);
        CHECK(!r.engaged && r.st.n_dropped_ctx == n_prev && S.render(msgs, kw) == S.render(strip(history), {}),
              "[%s] n_ctx full: engaged %d dropped %d", label.c_str(), r.engaged, r.st.n_dropped_ctx);
    }
    {   // explicit client choice
        std::map<std::string, std::string> kw = { { "preserve_thinking", "false" } };
        CHECK(keepthink_client_opted_out(kw, false), "[%s] preserve_thinking=false not an opt-out", label.c_str());
        kw = { { "clear_thinking", "true" } };
        CHECK(keepthink_client_opted_out(kw, false), "[%s] clear_thinking=true not an opt-out", label.c_str());
        kw = { { "preserve_thinking", "true" } };
        CHECK(!keepthink_client_opted_out(kw, false), "[%s] preserve_thinking=true is an opt-out", label.c_str());
        CHECK(keepthink_client_opted_out({}, true), "[%s] keep_thinking=false not an opt-out", label.c_str());
        CHECK(!keepthink_client_opted_out({}, false), "[%s] default is an opt-out", label.c_str());
    }
    {   // the slot was reused by another conversation: revalidation drops every entry
        llama_tokens other = S.tok(S.render({ mk("user", "Something else entirely, a new chat.") }, {}));
        const size_t n_drop = st.store.revalidate(0, other.size(), [&](size_t k) { return other[k]; });
        auto msgs = strip(history);
        std::map<std::string, std::string> kw;
        auto r = apply(S, st.store, msgs, kw);
        CHECK(n_drop > 0 && !r.engaged && r.st.n_missing == n_prev, "[%s] reused slot: dropped %zu engaged %d missing %d",
              label.c_str(), n_drop, r.engaged, r.st.n_missing);
    }
}

// oaicompat_chat_params_parse with a real vocab: the flag decides, explicit opt-outs win, __keepthink is never
// taken from the client
static void test_parse(const llama_vocab * vocab, const std::string & tmpl_path, bool on) {
    server_chat_params opt;
    opt.use_jinja         = true;
    opt.prefill_assistant = true;
    opt.reasoning_format  = COMMON_REASONING_FORMAT_AUTO;
    opt.allow_image = opt.allow_audio = opt.allow_video = false;
    opt.tmpls = common_chat_templates_init(nullptr, read_file(tmpl_path));

    server_keepthink_store().clear();
    const json tools = json::parse(TOOLS_JSON);
    const json sys   = { { "role", "system" }, { "content", "You are a careful coding agent." } };
    const json user1 = { { "role", "user" }, { "content", "Read foo.cpp and tell me what it does." } };
    const json asst_strip = { { "role", "assistant" }, { "content", "" },
                              { "tool_calls", json::array({ { { "id", "call_a" }, { "type", "function" },
                                  { "function", { { "name", "read_file" }, { "arguments", "{\"path\":\"foo.cpp\"}" } } } } }) } };
    json asst_full = asst_strip;
    asst_full["reasoning_content"] = "I should read the file before answering, so I call read_file on foo.cpp first.";
    const json tool1 = { { "role", "tool" }, { "tool_call_id", "call_a" }, { "content", "int main() { return 0; }" } };

    auto parse = [&](json body) {
        body["tools"] = tools;
        std::vector<raw_buffer> files;
        common_chat_session     session;
        return oaicompat_chat_params_parse(vocab, body, opt, files, session);
    };

    // request 1, then the slot generates the reply exactly as the preserve render writes it
    json p1 = parse({ { "messages", json::array({ sys, user1 }) } });
    const llama_tokens t1 = common_tokenize(vocab, p1.at("prompt").get<std::string>(), true, true);
    json pp = parse({ { "messages", json::array({ sys, user1, asst_full, tool1 }) } });
    const std::string want = pp.at("prompt");
    const llama_tokens tp = common_tokenize(vocab, want, true, true);
    bool prefix_ok = tp.size() > t1.size() + KEEPTHINK_HEAD && std::equal(t1.begin(), t1.end(), tp.begin());
    CHECK(prefix_ok, "parse: the preserve render of the next request does not extend request 1's tokens");
    if (!prefix_ok) {
        return;
    }
    server_keepthink_store().record(0, 1, 1 << 20, (int64_t) t1.size(), keepthink_hash(t1.data(), t1.size()),
                                    llama_tokens(tp.begin() + t1.size(), tp.begin() + t1.size() + KEEPTHINK_HEAD));
    common_chat_msg reply = common_chat_msgs_parse_oaicompat(json::array({ asst_full }))[0];
    CHECK(server_keepthink_store().attach(0, 1, reply), "parse: attach failed");

    const json strip_msgs = json::array({ sys, user1, asst_strip, tool1 });
    const std::string stripped = parse({ { "messages", strip_msgs }, { "keep_thinking", false } }).at("prompt");
    CHECK(stripped != want, "parse: stripped and preserve renders are equal");
    json p2 = parse({ { "messages", strip_msgs } });
    if (on) {
        CHECK(p2.at("prompt") == want, "parse on: prompt is not the preserve-thinking render");
        CHECK(p2.contains("__keepthink") && p2.at("__keepthink").value("n_reinserted", 0) == 1,
              "parse on: no __keepthink info");
        const int added = p2.at("__keepthink").value("n_tokens_added", 0);
        CHECK(added > 10, "parse on: n_tokens_added %d", added);
    } else {
        CHECK(p2.at("prompt") == stripped, "parse off: prompt changed");
        CHECK(!p2.contains("__keepthink"), "parse off: __keepthink set");
    }
    // explicit client choices win
    json p3 = parse({ { "messages", strip_msgs }, { "chat_template_kwargs", { { "preserve_thinking", false } } } });
    CHECK(p3.at("prompt") != want && !p3.contains("__keepthink"), "parse: preserve_thinking=false re-inserted");
    // preserve_thinking=true from the client is not an opt-out
    json p4 = parse({ { "messages", strip_msgs }, { "chat_template_kwargs", { { "preserve_thinking", true } } } });
    CHECK(p4.at("prompt") == (on ? want : stripped), "parse: preserve_thinking=true");
    // a client-sent __keepthink is dropped when the flag is on and passed through untouched (as today) when off
    json p5 = parse({ { "messages", strip_msgs }, { "keep_thinking", false }, { "__keepthink", { { "n_reinserted", 7 } } } });
    if (on) {
        CHECK(!p5.contains("__keepthink"), "parse on: client __keepthink kept");
    } else {
        CHECK(p5.contains("__keepthink") && p5.at("__keepthink").value("n_reinserted", 0) == 7, "parse off: body changed");
    }
    fprintf(stderr, "[parse %s] %s: request-1 %zu tokens, re-insert prompt %zu tokens\n", on ? "on" : "off",
            tmpl_path.c_str(), t1.size(), tp.size());
}

int main(int argc, char ** argv) {
    const bool on = server_keepthink_enabled();
    fprintf(stderr, "LLAMA_SERVER_KEEP_THINKING is %s\n", on ? "on" : "off");

    std::string              vocab_path;
    std::vector<tmpl_case>   extra;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--tmpl") == 0 && i + 2 < argc) {
            extra.push_back({ argv[i + 1], argv[i + 1], argv[i + 2] });
            i += 2;
        } else {
            vocab_path = argv[i];
        }
    }
    const std::vector<tmpl_case> cases = {
        { "27B-gguf", "models/templates/Qwen-Qwen3.8-27B-gguf.jinja", "qwen" },
        { "27B-repo", "models/templates/Qwen-Qwen3.8-27B.jinja", "qwen" },
        { "Nano",     "models/templates/mistralai-NemoChonk.jinja", "nano" },
    };

    llama_backend_init();
    llama_model * model = nullptr;
    if (!vocab_path.empty()) {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        model = llama_model_load_from_file(vocab_path.c_str(), mp);
        if (!model) {
            fprintf(stderr, "cannot load %s\n", vocab_path.c_str());
            return 1;
        }
    }
    const llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;

    try {
        if (on) {
            for (const auto & c : (extra.empty() ? cases : std::vector<tmpl_case>{})) {
                sim S;
                S.src     = read_file(c.path);
                S.tmpls   = common_chat_templates_init(nullptr, S.src);
                S.kind    = c.kind;
                S.tok     = byte_tok;
                S.tok_gen = byte_tok;
                test_template(S, c.name + "/bytes");
            }
            if (vocab) {
                for (const auto & c : (extra.empty() ? std::vector<tmpl_case>(cases.begin(), cases.begin() + 2) : extra)) {
                    sim S;
                    S.src     = read_file(c.path);
                    S.tmpls   = common_chat_templates_init(nullptr, S.src);
                    S.kind    = c.kind;
                    S.tok     = [&](const std::string & s) { return common_tokenize(vocab, s, true, true); };
                    S.tok_gen = [&](const std::string & s) { return common_tokenize(vocab, s, false, true); };
                    test_template(S, c.name + "/vocab");
                }
            }
        }
        if (vocab && extra.empty()) {
            test_parse(vocab, cases[0].path, on);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL exception: %s\n", e.what());
        g_failures++;
    }

    if (model) {
        llama_model_free(model);
    }
    llama_backend_free();
    fprintf(stderr, "%s: %d checks, %d failures\n", g_failures ? "FAIL" : "OK", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
