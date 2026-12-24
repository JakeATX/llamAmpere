// UPSYNC-P2f: the upstream chat request rules behind LLAMA_CHAT_UPSTREAM. The test reads the flag of its own process and
// checks the matching behavior, so ctest runs it twice: once without the variable (our default, nothing changes) and
// once with LLAMA_CHAT_UPSTREAM=1 (upstream rules). Usage: test-chat-upstream-rules <vocab.gguf>, run from the source root.
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "sampling.h"
#include "server-chat.h"
#include "server-common.h"

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fails = 0;

static void check(bool ok, const std::string & what) {
    fprintf(stderr, "%s %s\n", ok ? "OK  " : "FAIL", what.c_str());
    g_fails += !ok;
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static json two_tools() {
    auto fn = [](const std::string & name) {
        return json{
            { "type", "function" },
            { "function",
              { { "name", name },
                { "description", "test tool " + name },
                { "parameters",
                  { { "type", "object" },
                    { "properties", { { "arg1", { { "type", "integer" } } } } },
                    { "required", json::array({ "arg1" }) } } } } },
        };
    };
    return json::array({ fn("special_function"), fn("other_function") });
}

// --ignore-eos together with --grammar: upstream refuses it at parse time
static void test_arg_ignore_eos_grammar(bool up) {
    std::vector<std::string> args = { "test", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos" };
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    common_params params;
    bool parsed = false;
    try {
        parsed = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_COMMON);
    } catch (const std::exception &) {
        parsed = false;
    }
    check(parsed == !up, std::string("arg: --grammar + --ignore-eos ") + (up ? "rejected" : "accepted"));
}

// a -INFINITY bias on an EOG token together with a grammar (what ignore_eos does): upstream throws in the sampler
static void test_sampler_eog_ban(bool up, const llama_model * model) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token eog = llama_vocab_eos(vocab);
    if (eog == LLAMA_TOKEN_NULL) {
        eog = llama_vocab_eot(vocab);
    }
    check(eog != LLAMA_TOKEN_NULL && llama_vocab_is_eog(vocab, eog), "sampler: vocab has an EOG token");

    common_params_sampling sp;
    sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= \"ok\"");
    sp.logit_bias.push_back({ eog, -INFINITY });
    bool threw = false;
    try {
        common_sampler * smpl = common_sampler_init(const_cast<llama_model *>(model), sp);
        common_sampler_free(smpl);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw == up, std::string("sampler: EOG ban + grammar ") + (up ? "throws" : "builds"));

    // a finite EOG bias and a ban without a grammar are fine either way
    common_params_sampling ok1;
    ok1.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= \"ok\"");
    ok1.logit_bias.push_back({ eog, -5.0f });
    common_params_sampling ok2;
    ok2.logit_bias.push_back({ eog, -INFINITY });
    for (auto * p : { &ok1, &ok2 }) {
        bool built = true;
        try {
            common_sampler_free(common_sampler_init(const_cast<llama_model *>(model), *p));
        } catch (const std::exception &) {
            built = false;
        }
        check(built, p == &ok1 ? "sampler: finite EOG bias + grammar builds" : "sampler: EOG ban without grammar builds");
    }
}

static server_chat_params nano_opt() {
    server_chat_params opt;
    opt.tmpls            = common_chat_templates_init(nullptr, read_file("models/templates/mistralai-NemoChonk.jinja"));
    opt.use_jinja        = true;
    opt.enable_thinking  = false;
    opt.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    return opt;
}

static json nano_body(const json & tool_choice) {
    json body = {
        { "messages", json::array({ json{ { "role", "user" }, { "content", "call a tool" } } }) },
        { "tools", two_tools() },
    };
    if (!tool_choice.is_null()) {
        body["tool_choice"] = tool_choice;
    }
    return body;
}

// Nano (NemoChonk template, Ministral parser): the default tool path is the same with and without the flag; a named
// tool_choice object narrows the grammar to that tool only with the flag (off: it is read as "auto")
static void test_nano_tool_choice(bool up) {
    struct res {
        std::string grammar;
        bool        lazy;
        common_chat_msg msg;
    };
    auto run = [](const json & tool_choice, const std::string & output) {
        auto opt  = nano_opt();
        json body = nano_body(tool_choice);
        std::vector<raw_buffer> files;
        common_chat_session     session;
        oaicompat_chat_params_parse(nullptr, body, opt, files, session);
        common_params_sampling sp;
        session.apply_sampling(sp);
        res r;
        r.grammar = session.grammar();
        r.lazy    = sp.grammar_lazy;
        r.msg     = session.finish(common_chat_input(output));
        return r;
    };
    const std::string call_special = R"([TOOL_CALLS]special_function[ARGS]{"arg1": 1})";

    // auto (the agentic default): lazy grammar on [TOOL_CALLS], both tools, call parsed
    {
        auto r = run(json(), call_special);
        check(r.lazy, "nano auto: grammar is lazy");
        check(r.grammar.find("special_function") != std::string::npos && r.grammar.find("other_function") != std::string::npos,
              "nano auto: grammar has both tools");
        check(r.msg.tool_calls.size() == 1 && r.msg.tool_calls[0].name == "special_function" &&
                  r.msg.tool_calls[0].arguments == R"({"arg1": 1})",
              "nano auto: tool call parsed");
    }
    // required: not lazy, both tools
    {
        auto r = run(json("required"), call_special);
        check(!r.lazy, "nano required: grammar not lazy");
        check(r.grammar.find("other_function") != std::string::npos, "nano required: grammar has both tools");
        check(r.msg.tool_calls.size() == 1 && r.msg.tool_calls[0].name == "special_function", "nano required: tool call parsed");
    }
    // plain content with tools offered
    {
        auto r = run(json(), "Hello, world!");
        check(r.msg.tool_calls.empty() && r.msg.content == "Hello, world!", "nano auto: plain content parsed");
    }
    // named
    {
        const json named = { { "type", "function" }, { "function", { { "name", "special_function" } } } };
        auto r = run(named, call_special);
        if (up) {
            check(!r.lazy, "nano named (upstream): grammar not lazy (required)");
            check(r.grammar.find("special_function") != std::string::npos && r.grammar.find("other_function") == std::string::npos,
                  "nano named (upstream): grammar has only the named tool");
        } else {
            check(r.lazy, "nano named (default): read as auto, grammar lazy");
            check(r.grammar.find("other_function") != std::string::npos, "nano named (default): grammar has both tools");
        }
        check(r.msg.tool_calls.size() == 1 && r.msg.tool_calls[0].name == "special_function", "nano named: tool call parsed");
    }
}

// the ship templates (27B qwen3-coder, Gemma 4, Inkling, Nano): off, a named tool_choice object is read as "auto" (same
// grammar as auto); on, the grammar keeps only the named tool, and allowed_tools (auto mode) keeps only the allowed ones
static void test_named_all_templates(bool up) {
    const char * templates[] = {
        "models/templates/Qwen3-Coder.jinja",
        "models/templates/google-gemma-4-31B-it.jinja",
        "models/templates/thinkingmachines-Inkling.jinja",
        "models/templates/thinkingmachines-Inkling-2-Small.jinja",
        "models/templates/mistralai-NemoChonk.jinja",
    };
    auto grammar_of = [](const std::string & path, const json & tool_choice) {
        server_chat_params opt;
        opt.tmpls            = common_chat_templates_init(nullptr, read_file(path));
        opt.use_jinja        = true;
        opt.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        json body = nano_body(tool_choice);
        std::vector<raw_buffer> files;
        common_chat_session     session;
        oaicompat_chat_params_parse(nullptr, body, opt, files, session);
        return session.grammar();
    };
    const json named   = { { "type", "function" }, { "function", { { "name", "special_function" } } } };
    const json allowed = { { "type", "allowed_tools" },
                           { "allowed_tools", { { "mode", "auto" },
                                                { "tools", json::array({ json{ { "type", "function" }, { "function", { { "name", "special_function" } } } } }) } } } };
    for (const char * path : templates) {
        const std::string name = path;
        const std::string g_auto  = grammar_of(path, json());
        const std::string g_named = grammar_of(path, named);
        const std::string g_allow = grammar_of(path, allowed);
        check(!g_auto.empty() && !g_named.empty(), name + ": tool grammars built");
        if (up) {
            check(g_named.find("special_function") != std::string::npos && g_named.find("other_function") == std::string::npos,
                  name + ": named -> only the named tool in the grammar");
            check(g_allow.find("other_function") == std::string::npos, name + ": allowed_tools auto -> other tool not in the grammar");
        } else {
            check(g_named == g_auto, name + ": named read as auto (same grammar)");
            check(g_allow == g_auto, name + ": allowed_tools read as auto (same grammar)");
        }
    }
}

// tools together with response_format: upstream rejects the request
static void test_tools_with_schema(bool up) {
    auto opt  = nano_opt();
    json body = nano_body(json());
    body["response_format"] = { { "type", "json_object" } };
    std::vector<raw_buffer> files;
    common_chat_session     session;
    bool threw = false;
    try {
        oaicompat_chat_params_parse(nullptr, body, opt, files, session);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw == up, std::string("tools + response_format ") + (up ? "rejected" : "accepted"));
}

// Anthropic tool_choice {"type": "tool", "name": ...}
static void test_anthropic_named_tool(bool up) {
    json body = {
        { "model", "x" },
        { "max_tokens", 16 },
        { "messages", json::array({ json{ { "role", "user" }, { "content", "hi" } } }) },
        { "tools", json::array({ json{ { "name", "special_function" }, { "input_schema", { { "type", "object" } } } } }) },
        { "tool_choice", { { "type", "tool" }, { "name", "special_function" } } },
    };
    const json oai = server_chat_convert_anthropic_to_oai(body);
    const json & tc = oai.at("tool_choice");
    if (up) {
        check(tc.is_object() && tc.value("type", "") == "function" && tc.at("function").value("name", "") == "special_function",
              "anthropic tool -> named function (upstream)");
    } else {
        check(tc == "required", "anthropic tool -> required (default)");
    }
    body["tool_choice"] = { { "type", "any" } };
    check(server_chat_convert_anthropic_to_oai(body).at("tool_choice") == "required", "anthropic any -> required");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s vocab.gguf (run from the source root)\n", argv[0]);
        return 1;
    }
    const bool up = common_chat_upstream_enabled();
    fprintf(stderr, "LLAMA_CHAT_UPSTREAM is %s\n", up ? "on" : "off");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }

    try {
        test_arg_ignore_eos_grammar(up);
        test_sampler_eog_ban(up, model);
        test_nano_tool_choice(up);
        test_named_all_templates(up);
        test_tools_with_schema(up);
        test_anthropic_named_tool(up);
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL exception: %s\n", e.what());
        g_fails++;
    }

    llama_model_free(model);
    llama_backend_free();
    fprintf(stderr, "%s (%d failed)\n", g_fails ? "FAILED" : "All tests passed", g_fails);
    return g_fails ? 1 : 0;
}
