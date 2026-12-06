// Tests for common_tool_args_repair (cut-off tool-call arguments).
//
// 1. Every valid call (compact, pretty-printed, unicode-escaped) is returned UNCHANGED and byte-identical.
// 2. Each of 4 realistic calls is cut at every byte position; a REPAIRED result must only append closing characters
//    (after dropping at most an incomplete escape / UTF-8 tail), must parse, and must match the tool's schema.
// 3. Hand-made cuts whose closed text parses but breaks the schema must be REJECTED.

#include "tool-args-repair.h"
#include "chat.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

struct tool_case {
    const char * name;
    const char * schema;
    const char * call; // a valid, realistic arguments string
};

static const tool_case k_tools[] = {
    { "read_file",
      R"({"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},"end_line":{"type":"integer"}},"required":["path"],"additionalProperties":false})",
      R"({"path": "src/llama-model.cpp", "start_line": 120, "end_line": 180})" },
    { "web_search",
      R"({"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer"},"recency":{"type":"string","enum":["day","week","month","year"]}},"required":["query"]})",
      R"({"query": "RTX 5070 \"sm_120\" CUDA 13 support", "max_results": 5, "recency": "month"})" },
    { "edit_file",
      R"({"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","items":{"type":"object","properties":{"old":{"type":"string"},"new":{"type":"string"}},"required":["old","new"]}},"dry_run":{"type":"boolean"}},"required":["path","edits"]})",
      R"({"path": "docs/README.md", "edits": [{"old": "café — v0.5", "new": "café — v0.5.2"}, {"old": "line1\nline2", "new": "x"}], "dry_run": false})" },
    { "run_command",
      R"({"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string"},"timeout_s":{"type":"integer"},"env":{"type":"object","additionalProperties":{"type":"string"}}},"required":["command"]})",
      R"({"command": "cmake --build build -j 16", "cwd": "/home/u/llamAmpere", "timeout_s": 600, "env": {"CUDA_VISIBLE_DEVICES": "0"}})" },
};

static int g_failures = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                   \
            fprintf(stderr, "\n");                          \
            g_failures++;                                   \
        }                                                   \
    } while (0)

static common_json schema_of(const char * name) {
    for (const auto & t : k_tools) {
        if (std::string(t.name) == name) {
            return common_json::parse(t.schema);
        }
    }
    abort();
}

int main() {
    // 1. valid calls stay byte-identical
    std::vector<std::pair<const char *, std::string>> valid;
    for (const auto & t : k_tools) {
        valid.push_back({ t.name, t.call });
        valid.push_back({ t.name, common_json::parse(t.call).dump(2) });           // pretty-printed
        valid.push_back({ t.name, std::string("  \n") + t.call + "\n\t " });        // surrounding whitespace
    }
    valid.push_back({ "edit_file", R"({"path":"a","edits":[{"old":"café","new":"—😀"}]})" });
    valid.push_back({ "read_file", R"({"path":"x","extra":1})" }); // parses: untouched even though it breaks the schema
    int n_valid = 0;
    for (const auto & [name, text] : valid) {
        const auto r = common_tool_args_repair(text, schema_of(name));
        CHECK(r.status == COMMON_TOOL_ARGS_UNCHANGED && r.text == text, "valid %s call changed: %s", name, text.c_str());
        n_valid++;
    }

    // 2. cut every call at every byte position
    int n_cut = 0, n_repaired = 0, n_rejected = 0;
    std::map<std::string, int> reasons;
    for (const auto & t : k_tools) {
        const std::string full   = t.call;
        const common_json schema = common_json::parse(t.schema);
        int rep = 0, rej = 0;
        for (size_t len = 1; len < full.size(); len++) {
            const std::string cut = full.substr(0, len);
            const auto r = common_tool_args_repair(cut, schema);
            n_cut++;
            CHECK(r.status != COMMON_TOOL_ARGS_UNCHANGED, "%s cut at %zu reported unchanged", t.name, len);
            if (r.status == COMMON_TOOL_ARGS_REPAIRED) {
                rep++;
                // only closing characters are appended, after dropping at most a 6-byte incomplete tail
                size_t keep = cut.size();
                while (keep > 0 && r.text.compare(0, keep, cut, 0, keep) != 0) {
                    keep--;
                }
                CHECK(cut.size() - keep <= 6, "%s cut at %zu: repair rewrote more than the tail", t.name, len);
                CHECK(r.text.find_first_not_of("\"]}", keep) == std::string::npos,
                      "%s cut at %zu: repair appended something other than closers: %s", t.name, len, r.text.c_str());
                const common_json parsed = common_json::parse_no_throw(r.text);
                CHECK(!parsed.is_discarded(), "%s cut at %zu: repaired text does not parse", t.name, len);
                std::string why;
                CHECK(common_tool_args_schema_match(parsed, schema, why), "%s cut at %zu: schema %s", t.name, len, why.c_str());
            } else {
                rej++;
                reasons[r.reason.substr(0, r.reason.find(':', 8))]++;
                CHECK(r.text.empty(), "%s cut at %zu: rejected result carries text", t.name, len);
            }
        }
        printf("%-12s %3zu bytes: %3d cuts, %3d repaired, %3d rejected\n", t.name, full.size(), rep + rej, rep, rej);
        n_repaired += rep;
        n_rejected += rej;
    }

    printf("rejection reasons over all cuts:\n");
    for (const auto & [k, v] : reasons) {
        printf("  %4d  %s\n", v, k.c_str());
    }

    // 3. repairs that parse but break the schema must be rejected
    struct bad_case { const char * tool; const char * cut; };
    const bad_case bad[] = {
        { "read_file",   R"({"path": "a.txt", "start_line": "12)" },        // string where an integer is required
        { "read_file",   R"({"path": "a.txt", "bogus": "y)" },              // additionalProperties: false
        { "read_file",   R"({"start_line": 3, "end_line": 9, "path": ["a.txt)" }, // array where a string is required
        { "web_search",  R"({"query": "x", "recency": "mon)" },             // cut enum value
        { "web_search",  R"({"max_results": 5, "recency": "week)" },        // required "query" missing
        { "edit_file",   R"({"path": "x", "edits": [{"old": "a)" },          // item missing required "new"
        { "edit_file",   R"({"path": "x", "edits": {"old": "a", "new": "b)" }, // object where an array is required
        { "edit_file",   R"({"path": "x", "edits": [{"old": "a", "new": "b"}], "dry_run": "fal)" }, // string for boolean
        { "run_command", R"({"cwd": "/tmp", "env": {"A": "1)" },            // required "command" missing
        { "run_command", R"({"command": "ls", "timeout_s": "6)" },          // string for integer
    };
    int n_bad = 0;
    for (const auto & b : bad) {
        const auto r = common_tool_args_repair(b.cut, schema_of(b.tool));
        CHECK(r.status == COMMON_TOOL_ARGS_REJECTED, "%s schema-breaking cut was not rejected: %s", b.tool, b.cut);
        printf("schema-break %-12s -> %s (%s)\n", b.tool, r.status == COMMON_TOOL_ARGS_REJECTED ? "rejected" : "ACCEPTED", r.reason.c_str());
        n_bad++;
    }

    // 3b. rejection reasons for cuts outside a string: a literal ending in 'e' is not a number; a cut right after a
    //     complete pair or array element is refused (later items may be missing)
    struct reason_case { const char * tool; const char * cut; const char * reason; };
    const reason_case why_cases[] = {
        { "edit_file", R"({"path": "x", "edits": [{"old": "a", "new": "b"}], "dry_run": false)", "cut outside a string value" },
        { "edit_file", R"({"path": "x", "edits": [{"old": "a", "new": "b"}], "dry_run": true )", "cut outside a string value" },
        { "edit_file", R"({"path": "x", "edits": [{"old": "a", "new": "b"})",                    "cut outside a string value" },
        { "read_file", R"({"path": "a.txt")",                                                    "cut outside a string value" },
        { "read_file", R"({"path": "a.txt", "start_line": 1e)",                                  "cut inside a number" },
        { "read_file", R"({"path": "a.txt", "start_line": -)",                                   "cut inside a number" },
        { "read_file", R"({"path": "a.txt", "start_line": 12)",                                  "cut inside a number" },
    };
    for (const auto & w : why_cases) {
        const auto r = common_tool_args_repair(w.cut, schema_of(w.tool));
        CHECK(r.status == COMMON_TOOL_ARGS_REJECTED && r.reason.rfind(w.reason, 0) == 0,
              "%s: want rejected '%s', got status %d '%s'", w.cut, w.reason, (int) r.status, r.reason.c_str());
        n_bad++;
    }

    // 4. through the chat template path (common/chat.cpp func_args_not_string), opt-in by LLAMA_TOOL_ARGS_REPAIR=1
    {
        std::ifstream f("models/templates/Qwen3.5-4B.jinja");
        std::stringstream ss;
        ss << f.rdbuf();
        CHECK(!ss.str().empty(), "template models/templates/Qwen3.5-4B.jinja not found (run from the source dir)");
        auto tmpls = common_chat_templates_init(nullptr, ss.str());

        auto apply = [&](const std::string & args, std::string & err) -> std::string {
            common_chat_templates_inputs in;
            common_chat_msg u;  u.role = "user"; u.content = "read a.txt";
            common_chat_msg a;  a.role = "assistant";
            a.tool_calls.push_back({ "read_file", args, "call_1" });
            common_chat_msg t;  t.role = "tool"; t.content = "ok"; t.tool_call_id = "call_1";
            in.messages = { u, a, t };
            in.tools    = { { "read_file", "read a file", schema_of("read_file").dump() } };
            in.use_jinja = true;
            try {
                return common_chat_templates_apply(tmpls.get(), in).prompt.str();
            } catch (const std::exception & e) {
                err = e.what();
                return "";
            }
        };

        const std::string cut = R"({"path": "src/llama-mo)";
        const std::string fix = R"({"path": "src/llama-mo"})";
        const std::string bad = R"({"path": "a.txt", "start_line": "12)"; // repair would break the schema

        unsetenv("LLAMA_TOOL_ARGS_REPAIR");
        std::string err;
        const std::string ref_valid = apply(fix, err);
        CHECK(!ref_valid.empty(), "valid call failed to render: %s", err.c_str());
        err.clear();
        apply(cut, err);
        CHECK(!err.empty(), "default (off): a cut-off call must still be refused");

        setenv("LLAMA_TOOL_ARGS_REPAIR", "1", 1);
        err.clear();
        const std::string on_valid = apply(fix, err);
        CHECK(on_valid == ref_valid, "on: a valid call must render byte-identically");
        err.clear();
        const std::string on_cut = apply(cut, err);
        CHECK(err.empty() && on_cut == ref_valid, "on: the cut-off call must render as the closed call (%s)", err.c_str());
        err.clear();
        apply(bad, err);
        CHECK(!err.empty(), "on: a schema-breaking repair must still be refused");
        const auto c = common_tool_args_repair_get_counts();
        CHECK(c.n_repaired == 1 && c.n_rejected == 1, "counts: repaired %llu rejected %llu", (unsigned long long) c.n_repaired, (unsigned long long) c.n_rejected);
        unsetenv("LLAMA_TOOL_ARGS_REPAIR");
        printf("chat path: off refuses, on repairs 1 / refuses 1, valid call byte-identical\n");
    }

    printf("\ncases: %d valid (all must be unchanged), %d cuts (%d repaired, %d rejected), %d schema-breaking (all must be rejected)\n",
           n_valid, n_cut, n_repaired, n_rejected, n_bad);
    printf("total cases: %d, failures: %d\n", n_valid + n_cut + n_bad, g_failures);
    return g_failures == 0 ? 0 : 1;
}
