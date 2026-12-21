#include "server-loop-guard.h"
#include "server-schema.h"
#include "server-task.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static void periodic(int p, int reps, int span, int stop_at, int group) {
    server_loop_guard guard;
    int n = 0;
    bool stopped = false;
    while (!stopped && n < stop_at + group) {
        // Accepted drafts and the target token go through accept in output order.
        for (int j = 0; j < group; ++j) {
            stopped = guard.accept(n % p, reps, span);
            ++n;
            if (stopped) { break; }
            CHECK(n < stop_at);
        }
    }
    CHECK(n == stop_at);
    CHECK(guard.period == p);
    CHECK(guard.repeats == double(stop_at)/p);
}


// ---- agent failure-loop guard (multi-turn history detector) ----
using J = common_json;
namespace al = agent_loop;

static J P(const std::string & text) { return J::parse(text); }

// one tool-calling turn: calls = {name, args-json-text}, results in the same order
struct tcall { std::string name, args, result; };
static void turn(J & msgs, int & id, const std::vector<tcall> & cs, bool swap_results = false) {
    J calls = J::array();
    std::vector<std::string> ids;
    for (const auto & c : cs) {
        const std::string cid = "call_" + std::to_string(id++);
        ids.push_back(cid);
        calls.push_back(J{{"id", cid}, {"type", "function"}, {"function", J{{"name", c.name}, {"arguments", c.args}}}});
    }
    msgs.push_back(J{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", calls}});
    std::vector<size_t> order(cs.size());
    for (size_t i = 0; i < order.size(); ++i) { order[i] = swap_results ? order.size() - 1 - i : i; }
    for (size_t i : order) {
        msgs.push_back(J{{"role", "tool"}, {"tool_call_id", ids[i]}, {"content", cs[i].result}});
    }
}
static J start() {
    J m = J::array();
    m.push_back(J{{"role", "system"}, {"content", "sys"}});
    m.push_back(J{{"role", "user"}, {"content", "fix it"}});
    return m;
}
static al::report run(const J & m, int mode = al::MODE_BLOCK) {
    al::config c; c.mode = mode;
    return al::analyze(m, c);
}
static const char * ERR = "Error: file not found";
static uint64_t sg(const std::string & n, const J & a) { uint64_t v = 0; CHECK(al::signature(n, a, v)); return v; }

static void agent_loop_tests() {
    // --- true positives
    {   // same failing call: below warn nothing, 3 warn, 5 block
        J m = start(); int id = 0;
        for (int i = 1; i <= 6; ++i) {
            turn(m, id, {{"read", R"({"path":"/a"})", ERR}});
            const auto r = run(m);
            if (i < 3)       { CHECK(r.level == al::LEVEL_NONE); }
            else if (i < 5)  { CHECK(r.level == al::LEVEL_WARN && r.count == i); CHECK(!r.note.empty()); }
            else             { CHECK(r.level == al::LEVEL_BLOCK && r.count == i); }
        }
        const auto r = run(m);
        CHECK(al::is_blocked(r, "read", P(R"({"path":"/a"})")));
        CHECK(al::is_blocked(r, "read", J(std::string(R"({"path":"/a"})"))));   // arguments as a string
        CHECK(!al::is_blocked(r, "read", P(R"({"path":"/b"})")));               // different args: no earlier failure
        CHECK(!al::is_blocked(r, "write", P(R"({"path":"/a"})")));
        CHECK(!run(m, al::MODE_WARN).blocked.size() && run(m, al::MODE_WARN).level == al::LEVEL_WARN);  // warn mode never blocks
        CHECK(run(m, al::MODE_OFF).level == al::LEVEL_NONE);
    }
    {   // same non-error result repeated: warns, never blocks; reordered keys are the same call
        J m = start(); int id = 0;
        turn(m, id, {{"run", R"({"a":1,"b":{"x":1,"y":2}})", "exit 1"}});
        turn(m, id, {{"run", R"({"b":{"y":2,"x":1},"a":1})", "exit 1"}});
        turn(m, id, {{"run", R"({ "a" : 1 , "b" : {"x":1,"y":2} })", "exit 1"}});
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_WARN && r.count == 3);
        for (int i = 0; i < 4; ++i) { turn(m, id, {{"run", R"({"a":1,"b":{"x":1,"y":2}})", "exit 1"}}); }
        CHECK(run(m).level == al::LEVEL_WARN && run(m).count == 7 && run(m).blocked.empty());   // no error evidence: never blocked
    }
    {   // different error texts are still explicit errors
        J m = start(); int id = 0;
        turn(m, id, {{"curl", "{}", "Error: timeout after 3s"}});
        turn(m, id, {{"curl", "{}", "error: timeout after 4s"}});
        turn(m, id, {{"curl", "{}", R"({"error":"timeout"})"}});
        CHECK(run(m).level == al::LEVEL_WARN);
    }
    {   // cycle A,B,A,B: 3 repetitions warn, 5 block; both members blocked
        J m = start(); int id = 0;
        for (int i = 1; i <= 5; ++i) {
            turn(m, id, {{"build", "{}", "Error: link failed"}});
            turn(m, id, {{"clean", R"({"all":true})", "ok done"}});
            const auto r = run(m);
            if (i < 3)       { CHECK(r.level == al::LEVEL_NONE); }
            else if (i < 5)  { CHECK(r.level == al::LEVEL_WARN && r.cycle); }
            else {
                CHECK(r.level == al::LEVEL_BLOCK && r.cycle);
                CHECK(al::is_blocked(r, "build", J::parse("{}")));
                CHECK(!al::is_blocked(r, "clean", P(R"({"all":true})")));   // the cycle member that succeeds is not cut
                CHECK(!al::is_blocked(r, "clean", P(R"({"all":false})")));
            }
        }
    }
    {   // 3-cycle with parallel pair inside one message
        J m = start(); int id = 0;
        for (int i = 0; i < 3; ++i) {
            turn(m, id, {{"a", "{}", "same"}, {"b", "{}", "same2"}});
            turn(m, id, {{"c", "{}", "same3"}});
        }
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_WARN);
    }
    {   // the warning lands at the end only: earlier messages byte-identical
        J m = start(); int id = 0;
        for (int i = 0; i < 3; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        const std::string before = m.dump();
        const size_t n = m.size();
        J w = m; const auto r = run(w);
        al::apply_warning(w, r.note);
        CHECK(w.size() == n);
        J head_a = J::array(), head_b = J::array();
        for (size_t i = 0; i + 1 < n; ++i) { head_a.push_back(m.at(i)); head_b.push_back(w.at(i)); }
        CHECK(head_a.dump() == head_b.dump());
        const std::string last_old = m.at(n - 1).at("content").get<std::string>();
        const std::string last_new = w.at(n - 1).at("content").get<std::string>();
        CHECK(last_new.rfind(last_old, 0) == 0 && last_new.size() > last_old.size());
        J u = start();                                       // last message not a tool message: a new user message
        al::apply_warning(u, "note");
        CHECK(u.size() == 3 && u.at(2).at("role").get<std::string>() == "user");
        CHECK(m.dump() == before);
    }
    {   // block removes only the stuck call from a reply, keeps others; all stuck -> stop
        J m = start(); int id = 0;
        for (int i = 0; i < 5; ++i) { turn(m, id, {{"read", R"({"p":1})", ERR}, {"poll", "{}", "tick " + std::to_string(i)}}); }
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_BLOCK);
        CHECK(al::is_blocked(r, "read", P(R"({"p":1})")) && !al::is_blocked(r, "poll", P("{}")));
        J resp = P(R"({"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[
            {"id":"x","type":"function","function":{"name":"read","arguments":"{\"p\":1}"}},
            {"id":"y","type":"function","function":{"name":"poll","arguments":"{}"}}]}}]})");
        CHECK(al::filter_response(resp, r) == 1);
        CHECK(resp.at("choices").at(0).at("message").at("tool_calls").size() == 1);
        CHECK(resp.at("choices").at(0).at("finish_reason").get<std::string>() == "tool_calls");
        CHECK(resp.contains("agent_loop_guard"));
        J resp2 = P(R"({"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":"hi","tool_calls":[
            {"id":"x","type":"function","function":{"name":"read","arguments":{"p":1}}}]}}]})");
        CHECK(al::filter_response(resp2, r) == 1);
        CHECK(!resp2.at("choices").at(0).at("message").contains("tool_calls"));
        CHECK(resp2.at("choices").at(0).at("finish_reason").get<std::string>() == "stop");
        J resp3 = P(R"({"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"function":{"name":"read","arguments":"{\"p\":2}"}}]}}]})");
        CHECK(al::filter_response(resp3, r) == 0);                                  // different args untouched
        J resp4 = P(R"({"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"function":{"name":"read","arguments":"{\"p\":1}"}}]}}]})");
        CHECK(al::filter_response(resp4, run(m, al::MODE_WARN)) == 0);               // warn mode never filters
    }

    // --- false positives: all of these must stay silent
    {   // polling with a result that changes
        J m = start(); int id = 0;
        for (int i = 0; i < 12; ++i) { turn(m, id, {{"status", R"({"job":7})", "running " + std::to_string(i) + "%"}}); }
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // retry that later succeeds resets; a new identical call afterwards is not blocked
        J m = start(); int id = 0;
        for (int i = 0; i < 4; ++i) { turn(m, id, {{"fetch", "{}", ERR}}); }
        CHECK(run(m).level == al::LEVEL_WARN);
        turn(m, id, {{"fetch", "{}", "<html>fine</html>"}});
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_NONE && r.count == 1);
        CHECK(!al::is_blocked(r, "fetch", J::parse("{}")));
        turn(m, id, {{"fetch", "{}", "<html>fine 2</html>"}});
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // 4 errors then success then 1 more error: no chain
        J m = start(); int id = 0;
        for (int i = 0; i < 6; ++i) { turn(m, id, {{"fetch", "{}", ERR}}); }
        turn(m, id, {{"fetch", "{}", "ok"}});
        turn(m, id, {{"fetch", "{}", ERR}});
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // same tool, different arguments
        J m = start(); int id = 0;
        for (int i = 0; i < 12; ++i) { turn(m, id, {{"read", "{\"path\":\"/f" + std::to_string(i) + "\"}", ERR}}); }
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // same arguments, different non-error results (file edited between reads)
        J m = start(); int id = 0;
        for (int i = 0; i < 12; ++i) { turn(m, id, {{"read", R"({"path":"/a"})", "version " + std::to_string(i)}}); }
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // two identical failures only
        J m = start(); int id = 0;
        turn(m, id, {{"read", "{}", ERR}});
        turn(m, id, {{"read", "{}", ERR}});
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // parallel calls: a changing call beside a stuck one is never implicated
        J m = start(); int id = 0;
        for (int i = 0; i < 6; ++i) { turn(m, id, {{"stuck", "{}", ERR}, {"live", "{}", "v" + std::to_string(i)}}); }
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_BLOCK);
        CHECK(al::is_blocked(r, "stuck", J::parse("{}")));
        CHECK(!al::is_blocked(r, "live", J::parse("{}")));
        // all-different parallel calls every turn
        J k = start(); id = 0;
        for (int i = 0; i < 8; ++i) { turn(k, id, {{"a", "{\"i\":" + std::to_string(i) + "}", ERR}, {"b", "{\"i\":" + std::to_string(i) + "}", ERR}}); }
        CHECK(run(k).level == al::LEVEL_NONE);
        // results delivered in the opposite order, matched by id: a changing result stays attached to its call
        J q = start(); id = 0;
        for (int i = 0; i < 6; ++i) { turn(q, id, {{"x", "{}", "Error: same"}, {"y", "{}", "y" + std::to_string(i)}}, true); }
        const auto rq = run(q);
        CHECK(al::is_blocked(rq, "x", J::parse("{}")) && !al::is_blocked(rq, "y", J::parse("{}")));
    }
    {   // alternating calls whose results change: not a cycle
        J m = start(); int id = 0;
        for (int i = 0; i < 8; ++i) {
            turn(m, id, {{"edit", "{}", "edited " + std::to_string(i)}});
            turn(m, id, {{"test", "{}", "failures: " + std::to_string(8 - i)}});
        }
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // a user message in between starts over
        J m = start(); int id = 0;
        for (int i = 0; i < 4; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        CHECK(run(m).level == al::LEVEL_WARN);
        m.push_back(J{{"role", "user"}, {"content", "try again please"}});
        turn(m, id, {{"read", "{}", ERR}});
        CHECK(run(m).level == al::LEVEL_NONE);
    }
    {   // a call still waiting for its result is never counted
        J m = start(); int id = 0;
        for (int i = 0; i < 6; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        m.push_back(J{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", J::array({J{{"id", "zz"}, {"function", J{{"name", "read"}, {"arguments", "{}"}}}}})}});
        CHECK(run(m).level == al::LEVEL_NONE);
    }

    // --- review round fixes
    {   // structured results: "error":null with changing progress is not a failure
        J m = start(); int id = 0;
        for (int i = 1; i <= 8; ++i) { turn(m, id, {{"status", R"({"job":7})", "{\"success\":true,\"error\":null,\"progress\":" + std::to_string(i * 10) + "}"}}); }
        CHECK(run(m).level == al::LEVEL_NONE);
        // byte-identical SUCCESS polling may warn but is never blocked
        J k = start(); id = 0;
        for (int i = 0; i < 9; ++i) { turn(k, id, {{"status", "{}", R"({"success":true,"error":null,"progress":10})"}}); }
        const auto rk = run(k);
        CHECK(rk.level == al::LEVEL_WARN && rk.blocked.empty() && !al::is_blocked(rk, "status", J::parse("{}")));
        // a real structured error does count and can block
        J e = start(); id = 0;
        for (int i = 0; i < 5; ++i) { turn(e, id, {{"x", "{}", R"({"error":"boom","code":2})"}}); }
        CHECK(run(e).level == al::LEVEL_BLOCK);
        J f = start(); id = 0;
        for (int i = 0; i < 5; ++i) { turn(f, id, {{"x", "{}", R"({"success":false})"}}); }
        CHECK(run(f).level == al::LEVEL_BLOCK);
        // success:true beats an error key; empty / false / 0 error values are not errors
        for (const char * ok : {R"({"success":true,"error":"none yet"})", R"({"error":""})", R"({"error":false})", R"({"error":0})", R"({"error":[]})", "[1,2]"}) {
            CHECK(!al::text_is_error(ok));
        }
        CHECK(al::text_is_error(R"({"error":{"code":1}})") && al::text_is_error(R"({"status":"Failed"})") && al::text_is_error("Traceback (most recent call last)"));
        CHECK(!al::text_is_error("all good, no error here"));
    }
    {   // continuation: a trailing assistant message gets no notice, and the request is left alone
        J m = start(); int id = 0;
        for (int i = 0; i < 4; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        m.push_back(J{{"role", "assistant"}, {"content", "I will now"}});
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_WARN);
        const std::string before = m.dump();
        CHECK(!al::apply_warning(m, r.note));
        CHECK(m.dump() == before);
    }
    {   // array content gets a text part, not a new user message
        J m = start(); int id = 0;
        for (int i = 0; i < 3; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        m.push_back(J{{"role", "tool"}, {"tool_call_id", "q"}, {"content", J::array({J{{"type", "text"}, {"text", "t"}}})}});
        const size_t n = m.size();
        CHECK(al::apply_warning(m, "note"));
        CHECK(m.size() == n && m.at(n - 1).at("content").size() == 2);
        J empty = J::array();
        CHECK(!al::apply_warning(empty, "x"));
    }
    {   // arguments deeper than the limit are excluded from matching, never compared by a truncated key
        auto deep = [](int levels, const std::string & leaf) {
            std::string s = "\"" + leaf + "\"";
            for (int i = 0; i < levels; ++i) { s = "{\"a\":" + s + "}"; }
            return s;
        };
        J m = start(); int id = 0;
        for (int i = 0; i < 6; ++i) { turn(m, id, {{"deep", deep(70, "one"), ERR}}); }
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_NONE);
        uint64_t v = 0;
        CHECK(!al::signature("deep", P(deep(70, "two")), v));
        CHECK(!al::is_blocked(r, "deep", P(deep(70, "two"))));
        CHECK(al::signature("deep", P(deep(20, "two")), v));   // within the limit: fine
    }
    {   // removal notice and response field describe the calls really removed
        J m = start(); int id = 0;
        for (int i = 0; i < 6; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        for (int i = 0; i < 5; ++i) { turn(m, id, {{"read", "{}", ERR}, {"write", "{}", "Error: denied"}}); }
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_BLOCK);
        J resp = P(R"({"choices":[{"finish_reason":"tool_calls","message":{"content":null,"tool_calls":[{"function":{"name":"write","arguments":"{}"}}]}}]})");
        CHECK(al::filter_response(resp, r) == 1);
        const std::string note = resp.at("choices").at(0).at("message").at("content").get<std::string>();
        CHECK(note.find("write") != std::string::npos && note.find("read") == std::string::npos);
        CHECK(resp.at("agent_loop_guard").at("names").get<std::string>() == "write");
        CHECK(resp.at("agent_loop_guard").at("count").get<int>() == 5);
        // a multi-choice reply: each choice filtered
        J two = P(R"({"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"function":{"name":"write","arguments":"{}"}}]}},
                                 {"finish_reason":"tool_calls","message":{"tool_calls":[{"function":{"name":"other","arguments":"{}"}}]}}]})");
        CHECK(al::filter_response(two, r) == 1);
        CHECK(two.at("choices").at(1).at("message").at("tool_calls").size() == 1);
    }

    // --- review round 2
    {   // identical content, error status changes: the run restarts, nothing is blocked
        J m = start(); int id = 0;
        for (int i = 0; i < 5; ++i) {
            turn(m, id, {{"finish", "{}", "done"}});
            m[m.size() - 1]["is_error"] = (i == 0);
        }
        const auto r = run(m);
        CHECK(r.level != al::LEVEL_BLOCK && r.blocked.empty() && !al::is_blocked(r, "finish", J::parse("{}")));
        // five real errors in a row do block
        J e = start(); id = 0;
        for (int i = 0; i < 5; ++i) { turn(e, id, {{"finish", "{}", "done"}}); e[e.size() - 1]["is_error"] = true; }
        CHECK(run(e).level == al::LEVEL_BLOCK);
        // error x4 then success: most recent result is not an error
        J f = start(); id = 0;
        for (int i = 0; i < 5; ++i) { turn(f, id, {{"finish", "{}", "done"}}); f[f.size() - 1]["is_error"] = (i < 4); }
        CHECK(!al::is_blocked(run(f), "finish", J::parse("{}")));
        // four identical successes, then the same content flagged as an error: one error only, a new chain
        J g = start(); id = 0;
        for (int i = 0; i < 5; ++i) { turn(g, id, {{"finish", "{}", "done"}}); g[g.size() - 1]["is_error"] = (i == 4); }
        CHECK(run(g).blocked.empty() && run(g).level == al::LEVEL_NONE);
    }
    {   // cycle [A err, B ok, A ok] x5: A's most recent result succeeded, nothing is cut
        J m = start(); int id = 0;
        for (int i = 0; i < 5; ++i) {
            turn(m, id, {{"a", "{}", "Error: x"}});
            turn(m, id, {{"b", "{}", "fine"}});
            turn(m, id, {{"a", "{}", "fine again"}});
        }
        const auto r = run(m);
        CHECK(r.blocked.empty() && r.level != al::LEVEL_BLOCK);
        CHECK(!al::is_blocked(r, "a", J::parse("{}")) && !al::is_blocked(r, "b", J::parse("{}")));
    }
    {   // budget, decided directly: more than 256 small parallel calls with a detectable failing suffix are skipped
        J m = start(); int id = 0;
        for (int i = 0; i < 5; ++i) {
            std::vector<tcall> par;
            for (int c = 0; c < 60; ++c) { par.push_back({"t" + std::to_string(c), "{}", "Error: x"}); }
            turn(m, id, par);
        }
        bool over = false;
        al::collect(m, over);
        CHECK(over);                                   // 300 calls > 256
        CHECK(run(m).level == al::LEVEL_NONE);         // skipped, no error
        J ok = start(); id = 0;
        for (int i = 0; i < 5; ++i) {
            std::vector<tcall> par;
            for (int c = 0; c < 50; ++c) { par.push_back({"t" + std::to_string(c), "{}", "Error: x"}); }
            turn(ok, id, par);
        }
        al::collect(ok, over);
        CHECK(!over);                                  // 250 calls: inside
        const auto r = run(ok);
        CHECK(r.level == al::LEVEL_BLOCK && r.blocked.size() == 50);
        // a 1 MiB id (result side and call side) is over budget
        J k = start(); id = 0;
        for (int i = 0; i < 6; ++i) { turn(k, id, {{"read", "{}", ERR}}); }
        k.push_back(J{{"role", "tool"}, {"tool_call_id", std::string(1 << 20, 'z')}, {"content", "x"}});
        al::collect(k, over);
        CHECK(over && run(k).level == al::LEVEL_NONE);
        J q = start(); id = 0;
        for (int i = 0; i < 6; ++i) { turn(q, id, {{"read", "{}", ERR}}); }
        q.push_back(J{{"role", "assistant"}, {"tool_calls", J::array({J{{"id", std::string(1 << 20, 'q')}, {"function", J{{"name", "read"}, {"arguments", "{}"}}}}})}});
        al::collect(q, over);
        CHECK(over && run(q).level == al::LEVEL_NONE);
        // arguments: over 1 MiB in all = skipped; one over 64 KiB = raw bytes hashed (still matches itself, differs from a neighbour)
        J a = start(); id = 0;
        const std::string pad(60 * 1024, 'p');
        for (int i = 0; i < 20; ++i) { turn(a, id, {{"read", "{\"p\":\"" + pad + "\"}", ERR}}); }
        al::collect(a, over);
        CHECK(over && run(a).level == al::LEVEL_NONE);                 // 20 x 60 KiB > 1 MiB
        J b = start(); id = 0;
        const std::string wide(70 * 1024, 'w');
        for (int i = 0; i < 6; ++i) { turn(b, id, {{"read", "{\"p\":\"" + wide + "\"}", ERR}}); }
        const auto rb = run(b);
        CHECK(rb.level == al::LEVEL_BLOCK);
        uint64_t s1 = 0, s2 = 0;
        CHECK(al::signature("read", J(std::string("{\"p\":\"" + wide + "\"}")), s1) && al::signature("read", J(std::string("{\"p\":\"" + wide + "x\"}")), s2) && s1 != s2);
        // a string argument with more than 2,000 ':' is hashed raw, not parsed (key order then matters, equal text still matches)
        std::string manykeys = "{";
        for (int i = 0; i < 3000; ++i) { manykeys += std::string(i ? "," : "") + "\"k" + std::to_string(i) + "\":1"; }
        manykeys += "}";
        J w = start(); id = 0;
        for (int i = 0; i < 6; ++i) { turn(w, id, {{"read", manykeys, ERR}}); }
        CHECK(run(w).level == al::LEVEL_BLOCK);
        // a result with more than 2,000 ':' is read as text only (a structured error inside is not seen)
        std::string manyres = "{\"success\":false";
        for (int i = 0; i < 2100; ++i) { manyres += ",\"k" + std::to_string(i) + "\":1"; }
        manyres += "}";
        CHECK(!al::text_is_error(manyres));
        const std::string bigjson = "{\"success\":false,\"pad\":\"" + std::string(70000, 'p') + "\"}";
        CHECK(!al::text_is_error(bigjson));
    }
    {   // 4: the last 64 tool-calling turns count first: 130 turns x 2 calls, the last 5 a failing loop
        J m = start(); int id = 0;
        for (int i = 0; i < 125; ++i) { turn(m, id, {{"p" + std::to_string(i), "{}", "v" + std::to_string(i)}, {"q" + std::to_string(i), "{}", "w"}}); }
        for (int i = 0; i < 5; ++i) { turn(m, id, {{"read", "{}", ERR}, {"write", "{}", "Error: denied"}}); }
        bool over = false;
        al::collect(m, over);
        CHECK(!over);
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_BLOCK && al::is_blocked(r, "read", J::parse("{}")) && al::is_blocked(r, "write", J::parse("{}")));
    }
    {   // 1: parallel duplicates with different outcomes end the chain for that call
        J m = start(); int id = 0;
        for (int i = 0; i < 5; ++i) { turn(m, id, {{"read", "{}", "Error: timeout"}, {"read", "{}", "ok"}}); }
        const auto r = run(m);
        CHECK(r.level == al::LEVEL_NONE && r.blocked.empty() && !al::is_blocked(r, "read", J::parse("{}")));
        // identical duplicates in one message are not ambiguous: the chain still counts
        J k = start(); id = 0;
        for (int i = 0; i < 5; ++i) { turn(k, id, {{"read", "{}", ERR}, {"read", "{}", ERR}}); }
        CHECK(run(k).level == al::LEVEL_BLOCK);
    }
    {   // 3: an explicit boolean wins; prefixes need a word boundary
        CHECK(!al::text_is_error("Errors: 0, processed 10") && al::text_is_error("Error: x") && al::text_is_error("error x") && al::text_is_error("Error"));
        CHECK(!al::text_is_error("failures: 2") && al::text_is_error("Failed to open") && !al::text_is_error("Exceptional"));
        CHECK(!al::text_is_error(R"({"is_error":false,"error":"leftover"})") && al::text_is_error(R"({"is_error":true})"));
        for (int variant = 0; variant < 4; ++variant) {          // changing / identical results, with and without is_error:false
            J m = start(); int id = 0;
            for (int i = 0; i < 8; ++i) {
                const bool same = variant & 1;
                turn(m, id, {{"mon", "{}", "Errors: 0, processed " + std::string(same ? "10" : std::to_string(10 * (i + 1)))}});
                if (variant & 2) { m[m.size() - 1]["is_error"] = false; }
            }
            const auto r = run(m);
            CHECK(r.level != al::LEVEL_BLOCK && r.blocked.empty());
        }
        J m = start(); int id = 0;                              // is_error:false beats text that reads like an error
        for (int i = 0; i < 6; ++i) { turn(m, id, {{"x", "{}", "Error: expected output"}}); m[m.size() - 1]["is_error"] = false; }
        CHECK(run(m).blocked.empty());
    }
    {   // 6: a tool message without content is left alone and gets no notice; explicit null content does
        J m = start(); int id = 0;
        for (int i = 0; i < 3; ++i) { turn(m, id, {{"read", "{}", ERR}}); }
        m.push_back(J{{"role", "tool"}, {"tool_call_id", "nope"}});
        const std::string before = m.dump();
        CHECK(!al::apply_warning(m, "note") && m.dump() == before);
        J n = start(); n.push_back(J{{"role", "tool"}, {"content", nullptr}});
        CHECK(al::apply_warning(n, "note") && n.at(n.size() - 1).at("content").get<std::string>() == "note");
    }

    // --- untrusted input must not throw
    {
        const char * bad[] = {
            "null", "42", "\"str\"", "{}", "[]", "[1,2,null,\"x\"]",
            R"([{"role":"assistant","tool_calls":"nope"},{"role":"tool"}])",
            R"([{"role":7,"tool_calls":[{}]},{"role":"tool","content":5}])",
            R"([{"role":"assistant","tool_calls":[{"function":{"name":5}},{"function":{"arguments":"{"}},null,3]},{"role":"tool","content":[1,{"text":2},null]}])",
            R"([{"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":"{not json"}}]},{"role":"tool","content":null},
                {"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":"{not json"}}]},{"role":"tool"},
                {"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":"{not json"}}]},{"role":"tool","content":"x"}])",
        };
        for (const char * b : bad) { (void) run(P(b)); }
        // missing ids and ids that do not match: results pair by position, and still detect a real loop
        J m = start();
        for (int i = 0; i < 5; ++i) {
            m.push_back(P(R"({"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":"{}"}}]})"));
            m.push_back(P(R"({"role":"tool","content":"Error: nope"})"));
        }
        CHECK(run(m).level == al::LEVEL_BLOCK);
        CHECK(sg("a", J::parse("{}")) == sg("a", J(std::string(""))));   // empty args = {}
        J d = P(R"({"a":[1,{"z":1,"y":2}]})"), e = P(R"({"a":[1,{"y":2,"z":1}]})"), f = P(R"({"a":[{"y":2,"z":1},1]})");
        CHECK(sg("t", d) == sg("t", e) && sg("t", d) != sg("t", f));
    }

    // mode parsing
    CHECK(al::parse_mode(J(true), 0) == al::MODE_BLOCK && al::parse_mode(J(false), 2) == al::MODE_OFF);
    CHECK(al::parse_mode(J(std::string("warn")), 0) == al::MODE_WARN && al::parse_mode(J(std::string("junk")), 1) == 1 && al::parse_mode(J(5), 2) == 2);
}

int main() {
    agent_loop_tests();
    for (int p : {1, 2, 6, 18, 64}) {
        int stop_at = std::min(100*p, std::max(400, 4*p));
        for (int group : {1, 3, 8}) {
            periodic(p, 100, 400, stop_at, group);
        }
        periodic(p, 100, INT_MAX, 100*p, 5);
    }
    periodic(1, 4096, 12802, 4096, 8);
    periodic(18, 4096, 12802, 12802, 8);
    server_loop_guard guard;
    for (int i = 0; i < 198; ++i) { CHECK(!guard.accept(i % 2, 100, 400)); }
    CHECK(guard.accept(0, 100, 400) == false);
    CHECK(guard.accept(1, 100, 400));
    guard = {};
    for (int i = 0; i < 99; ++i) { CHECK(!guard.accept(7, 100, 400)); }
    CHECK(!guard.accept(8, 100, 400)); // mismatch resets the stretch
    for (int i = 0; i < 99; ++i) { CHECK(!guard.accept(7, 100, 400)); }
    guard = {};
    for (int i = 0; i < 10000; ++i) { CHECK(!guard.accept(7, 0, 1)); }
    for (int i = 0; i < 10000; ++i) { CHECK(!guard.accept(i, 100, 400)); }
    server_loop_guard other;
    guard = {};
    for (int i = 0; i < 99; ++i) {
        CHECK(!guard.accept(7, 100, 400));
        CHECK(!other.accept(i, 100, 400));
    }
    CHECK(guard.accept(7, 100, 400));
    CHECK(!other.accept(7, 100, 400));

    common_params base;
    CHECK(base.loop_guard_reps == 100 && base.loop_guard_span == 400);
    const auto defaults = server_schema::eval_llama_cmpl_schema(nullptr, base, {}, {});
    CHECK(defaults.loop_guard && defaults.loop_guard_reps == 100);
    CHECK(task_params{}.loop_guard_reps == 100);
    base.loop_guard_reps = 123;
    const auto params = server_schema::eval_llama_cmpl_schema(nullptr, base, {}, {{"loop_guard", false}, {"loop_guard_reps", 0}});
    CHECK(!params.loop_guard && params.loop_guard_reps == 0);
    CHECK(server_schema::eval_llama_cmpl_schema(nullptr, base, {}, {}).loop_guard_reps == 123);
    bool rejected = false;
    try { server_schema::eval_llama_cmpl_schema(nullptr, base, {}, {{"loop_guard_reps", -1}}); }
    catch (const std::exception &) { rejected = true; }
    CHECK(rejected);

    for (auto type : {TASK_RESPONSE_TYPE_NONE, TASK_RESPONSE_TYPE_OAI_CMPL, TASK_RESPONSE_TYPE_OAI_CHAT}) {
        for (bool stream : {false, true}) {
            server_task_result_cmpl_final res{};
            res.res_type = type;
            res.stream = stream;
            res.include_usage = stream;
            res.is_updated = true;
            res.stop = STOP_TYPE_LOOP;
            res.stats.stopped_loop = true;
            res.stats.loop_period = 18;
            res.stats.loop_repeats = 400.0/18;
            auto data = res.to_json();
            auto last = data.is_array() ? data.back() : data;
            CHECK(last.at("stopped_loop") == true);
            CHECK(last.at("loop_period") == 18);
            CHECK(last.at("loop_repeats") == 400.0/18);
            CHECK(res.stats.to_json().at("stopped_loop") == true);
            if (type == TASK_RESPONSE_TYPE_NONE) {
                CHECK(last.at("finish_reason") == "stop");
                CHECK(last.at("stop_type") == "loop");
            } else {
                const auto & finished = data.is_array() ? data.at(data.size() - 2) : data;
                CHECK(finished.at("choices").at(0).at("finish_reason") == "stop");
            }
        }
    }
    std::puts("loop guard tests passed");
}
