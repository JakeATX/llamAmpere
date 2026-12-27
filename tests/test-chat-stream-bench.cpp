// Streams long replies through the server's task_result_state one token-sized chunk at a time, parsing from scratch on every chunk and incrementally, checks that both give the same diffs and message, and reports the time each takes.

#include "chat.h"
#include "common.h"
#include "log.h"
#include "server-task.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open " + path);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static std::string repeat(const std::string & piece, size_t count) {
    std::string out;
    out.reserve(piece.size() * count);
    for (size_t i = 0; i < count; ++i) {
        out += piece;
    }
    return out;
}

// 3-5 byte chunks that never split a UTF-8 sequence, about one token each
static std::vector<common_chat_input> token_chunks(const std::string & text) {
    static const size_t sizes[] = { 4, 3, 5, 4 };
    std::vector<common_chat_input> chunks;
    size_t pos = 0;
    for (size_t i = 0; pos < text.size(); ++i) {
        size_t end = std::min(text.size(), pos + sizes[i % 4]);
        while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) {
            end++;
        }
        chunks.emplace_back(text.substr(pos, end - pos));
        pos = end;
    }
    return chunks;
}

static common_chat_tool make_tool(const std::string & name, const std::string & parameters) {
    common_chat_tool tool;
    tool.name        = name;
    tool.description = name;
    tool.parameters  = parameters;
    return tool;
}

struct stream_run {
    double                            ms = 0;
    std::vector<common_chat_msg_diff> diffs;
    common_chat_msg                   msg;
    size_t                            deltas = 0;
};

static stream_run run_stream(const common_chat_templates * tmpls, const common_chat_templates_inputs & inputs,
                             const std::vector<common_chat_input> & chunks, bool incremental) {
    common_chat_session_params params;
    params.incremental = incremental;
    task_result_state state(common_chat_session(tmpls, nullptr, inputs, params));

    stream_run run;
    run.diffs.reserve(chunks.size() + 64);
    std::vector<common_chat_msg_diff> diffs;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i <= chunks.size(); ++i) {
        const bool last = i == chunks.size();
        diffs.clear();
        state.update_chat_msg(last ? common_chat_input() : chunks[i], !last, diffs);
        run.deltas += state.chat_session.last_delta() ? 1 : 0;
        run.diffs.insert(run.diffs.end(), std::make_move_iterator(diffs.begin()), std::make_move_iterator(diffs.end()));
    }
    const auto t1 = std::chrono::steady_clock::now();
    run.ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    run.msg = state.chat_msg;
    return run;
}

// tool call ids are random, rename them by order of first appearance
static void normalize_ids(stream_run & run) {
    std::map<std::string, std::string> names;
    auto rename = [&](std::string & id) {
        if (!id.empty()) {
            auto it = names.emplace(id, "id" + std::to_string(names.size())).first;
            id      = it->second;
        }
    };
    for (auto & d : run.diffs) {
        rename(d.tool_call_delta.id);
    }
    for (auto & tc : run.msg.tool_calls) {
        rename(tc.id);
    }
}

static bool same_stream(stream_run a, stream_run b) {
    normalize_ids(a);
    normalize_ids(b);
    if (a.msg != b.msg || a.diffs.size() != b.diffs.size()) {
        return false;
    }
    for (size_t i = 0; i < a.diffs.size(); ++i) {
        if (!(a.diffs[i] == b.diffs[i]) || a.diffs[i].reasoning_content_delta != b.diffs[i].reasoning_content_delta) {
            return false;
        }
    }
    return true;
}

int main() {
    common_log_set_verbosity_thold(-1);

    const std::string unicode = "caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80 ";
    const std::string think   = repeat("Let me reason about the file layout step by step, " + unicode + "then decide what to change.\n", 75);
    const std::string prose   = repeat("Here is the plan: update the parser and keep every streamed delta identical. " + unicode + "\n", 75);
    const std::string code    = repeat("    if (x == \"a\\\\b\") { printf(\"%s\\n\", name.c_str()); } // " + unicode + "\n", 120);

    auto json_escape = [](const std::string & s) {
        const auto dumped = common_json(s).dump();
        return dumped.substr(1, dumped.size() - 2);
    };

    const auto edit_tool = make_tool("edit", R"({
        "type": "object",
        "properties": {
            "filename": { "type": "string" },
            "oldString": { "type": "string" },
            "newString": { "type": "string" }
        },
        "required": ["filename", "oldString", "newString"]
    })");

    struct scenario {
        std::string                                         name;
        std::string                                         template_path;
        std::function<void(common_chat_templates_inputs &)> setup;
        std::string                                         output;
    };

    const std::vector<scenario> scenarios = {
        { "Qwen3.5: thinking + prose + XML tool call", "models/templates/Qwen3.5-4B.jinja",
          [](common_chat_templates_inputs & in) {
              in.enable_thinking  = true;
              in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
          },
          think + "\n</think>\n\n" + prose + "\n<tool_call>\n<function=edit>\n<parameter=filename>\nsrc/main.cpp\n</parameter>\n"
                  "<parameter=oldString>\n" + code + "\n</parameter>\n<parameter=newString>\n" + code + "    return 0;\n"
                  "</parameter>\n</function>\n</tool_call>" },
        { "Hermes 2 Pro: prose + JSON tool call", "models/templates/NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja",
          [](common_chat_templates_inputs &) {},
          think + prose + "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"filename\": \"src/main.cpp\", \"oldString\": \"" +
              json_escape(code) + "\", \"newString\": \"" + json_escape(code + "    return 0;\n") + "\"}}</tool_call>" },
    };

    int failures = 0;
    for (const auto & sc : scenarios) {
        auto tmpls = common_chat_templates_init(nullptr, read_file(sc.template_path));

        common_chat_msg user;
        user.role    = "user";
        user.content = "Please fix the parser.";

        common_chat_templates_inputs inputs;
        inputs.messages              = { user };
        inputs.add_generation_prompt = true;
        inputs.tools                 = { edit_tool };
        sc.setup(inputs);

        const auto chunks = token_chunks(sc.output);
        printf("%s: %zu bytes in %zu chunks\n", sc.name.c_str(), sc.output.size(), chunks.size());

        stream_run full;
        stream_run inc;
        for (int rep = 0; rep < 3; ++rep) {
            full = run_stream(tmpls.get(), inputs, chunks, false);
            inc  = run_stream(tmpls.get(), inputs, chunks, true);
            printf("  run %d: from scratch %9.2f ms, incremental %7.2f ms (%zu of %zu chunks extended an open node)\n", rep + 1,
                   full.ms, inc.ms, inc.deltas, chunks.size());
        }

        const bool same = same_stream(full, inc);
        printf("  final message and %zu diffs identical: %s, %zu tool call(s), %zu reasoning / %zu content bytes\n",
               full.diffs.size(), same ? "yes" : "NO", inc.msg.tool_calls.size(), inc.msg.reasoning_content.size(),
               inc.msg.content.size());
        if (!same || inc.msg.tool_calls.size() != 1) {
            failures++;
        }
    }
    return failures == 0 ? 0 : 1;
}
