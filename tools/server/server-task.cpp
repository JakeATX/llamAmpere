#include "server-task.h"
#include "server-keepthink.h"

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"
#include "server-prompt-cache-evict.h"
#include "server-prefix-borrow.h"

#include <sstream>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>


//
// task_params
//

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"loop_guard",                loop_guard},
            {"loop_guard_reps",           loop_guard_reps},
            {"loop_passes",               loop_passes},
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_format)},
            {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      lora},
        };
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    return json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"loop_guard",                loop_guard},
        {"loop_guard_reps",           loop_guard_reps},
        {"loop_passes",               loop_passes},
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_format)},
        {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      lora},
    };
}

//
// task_result_state
//
task_result_state::task_result_state(common_chat_session session)
    : chat_session(std::move(session))
    , chat_msg(chat_session.msg())
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
}

const common_chat_msg & task_result_state::update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    const auto & new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added);
    if (!new_msg.empty()) {
        std::vector<common_chat_msg_diff> all_diffs;
        if (const auto & delta = chat_session.last_delta()) {
            // the message only grew by this diff, skip copying and comparing the whole message
            chat_msg.apply_delta(*delta);
            if (!filter_tool_calls) {
                diffs.clear();
                if (!delta->empty()) {
                    diffs.push_back(*delta);
                }
                return chat_msg;
            }
            if (!delta->empty()) {
                all_diffs.push_back(*delta);
            }
        } else {
            common_chat_msg msg_prv = std::move(chat_msg);
            chat_msg = new_msg;
            chat_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
            all_diffs = common_chat_msg_diff::compute_diffs(msg_prv, chat_msg);
        }

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:   return "eos";
        case STOP_TYPE_WORD:  return "word";
        case STOP_TYPE_LOOP:  return "loop";
        case STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    json res;
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            res = to_json_non_oaicompat(); break;
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            res = to_json_oaicompat(); break;
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            res = stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat(); break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            res = stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp(); break;
        case TASK_RESPONSE_TYPE_OAI_ASR:
            res = to_json_oaicompat_asr(); break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            res = stream ? to_json_anthropic_stream() : to_json_anthropic(); break;
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
    if (stats.stopped_loop) {
        json & final = res.is_array() ? res.back() : res;
        json & body = final.contains("data") ? final["data"] : final;
        body["stopped_loop"] = true;
        if (res_type == TASK_RESPONSE_TYPE_NONE) {
            body["finish_reason"] = "stop";
        }
        body["loop_period"] = stats.loop_period;
        body["loop_repeats"] = stats.loop_repeats;
    }
    if (pit_on) {
        json & final = res.is_array() ? res.back() : res;
        json & body = final.contains("data") ? final["data"] : final;
        body["pit"] = pit_to_json();
    }
    return res;
}

// served-distribution calibration gate: one entry per generated token. u is null where no value could be taken
// (see status); status counts say why. A nonzero out_of_support count is itself a finding (a token the sampled
// distribution gives probability 0).
json server_task_result_cmpl_final::pit_to_json() const {
    json u = json::array();
    json p = json::array();
    json st = json::array();
    json counts = {
        {"ok", 0}, {"no_logits", 0}, {"out_of_support", 0}, {"unsupported", 0}, {"replaced", 0}, {"not_captured", 0}, {"forced", 0},
    };
    static const char * names[] = { "ok", "no_logits", "out_of_support", "unsupported", "replaced", "not_captured", "forced" };
    for (const auto & v : pit_log) {
        const int32_t s = v.status >= 0 && v.status <= COMMON_PIT_FORCED ? v.status : COMMON_PIT_NOT_CAPTURED;
        counts[names[s]] = counts[names[s]].get<int>() + 1;
        st.push_back(s);
        if (s == COMMON_PIT_OK) {
            u.push_back(v.u);
            p.push_back(v.p);
        } else {
            u.push_back(nullptr);
            p.push_back(nullptr);
        }
    }
    return json {
        {"enabled", pit_active},
        {"note",    pit_note},
        {"n",       pit_log.size()},
        {"counts",  counts},
        // which verify rows were read ("cpu_full": full-vocabulary rows; "gpu_topk": GPU top-K candidate rows, the shipped q88 verify path)
        {"rows",    json {{"cpu_full", pit_rows_full}, {"gpu_topk", pit_rows_topk}}},
        // the sampler's direct counts, next to the PIT result: mb_kept = draft tokens kept although the exact acceptance test rejected them
        {"verify",  json {{"mb_on", pit_mb_on}, {"pq_positions", pit_pq_pos}, {"mb_kept_tokens", pit_pq_mb_kept},
                          {"extra_accepted", pit_pq_extra},
                          {"mb_kept_share", n_decoded > 0 ? (double) pit_pq_mb_kept / (double) n_decoded : 0.0}}},
        {"status",  st}, // 0 ok, 1 no_logits, 2 out_of_support, 3 unsupported, 4 replaced(unused), 5 not_captured, 6 forced
        {"u",       u},
        {"p",       p},
    };
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content.text},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    return json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS || stop == STOP_TYPE_LOOP) {
        finish_reason = "stop";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS || stop == STOP_TYPE_LOOP) {
        finish_reason = stop == STOP_TYPE_LOOP || msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS || stop == STOP_TYPE_LOOP) {
        finish_reason = stop == STOP_TYPE_LOOP || oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (stats.is_set()) {
        deltas.back()["timings"] = stats.to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<json> output;

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

// the events of a piece of answer text in a Responses stream, started: the message item is open
static void push_oaicompat_resp_text(std::vector<json> & events, const std::string & message_id, size_t output_index, const std::string & delta, bool & started) {
    if (!started) {
        events.push_back(json {
            {"event", "response.output_item.added"},
            {"data", json {
                {"type", "response.output_item.added"},
                {"output_index", output_index},
                {"item", json {
                    {"content", json::array()},
                    {"id",      message_id},
                    {"role",    "assistant"},
                    {"status",  "in_progress"},
                    {"type",    "message"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.content_part.added"},
            {"data", json {
                {"type",    "response.content_part.added"},
                {"item_id", message_id},
                {"output_index", output_index},
                {"content_index", 0},
                {"part", json {
                    {"type", "output_text"},
                    {"text", ""},
                }},
            }},
        });
        started = true;
    }
    events.push_back(json {
        {"event", "response.output_text.delta"},
        {"data", json {
            {"type",    "response.output_text.delta"},
            {"item_id", message_id},
            {"output_index", output_index},
            {"content_index", 0},
            {"delta",   delta},
        }},
    });
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    std::vector<json> server_sent_events;
    std::vector<json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        for (const auto & diff : oaicompat_msg_diffs) {
            if (!diff.content_delta.empty()) {
                push_oaicompat_resp_text(server_sent_events, oai_resp_message_id, item_output_index, diff.content_delta, text_block_started);
            }
        }
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const size_t item_output_index = output_index++;
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", "response.completed"},
        {"data", json {
            {"type", "response.completed"},
            {"response", json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.is_set()) {
        server_sent_events.back().at("data")["timings"] = stats.to_json();
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS || stop == STOP_TYPE_LOOP) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS || stop == STOP_TYPE_LOOP) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    // the blocks that earlier chunks opened are not opened again
    bool thinking_block_started = this->thinking_block_started;
    bool text_block_started     = this->text_block_started;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

void server_task_result_cmpl_final::keepthink_attach() const {
    if (server_keepthink_enabled()) {
        server_keepthink_store().attach(id_slot, id, oaicompat_msg);
    }
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content.text},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.is_set()) {
            last_json["timings"] = stats.to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.to_json();
        }
    }

    return deltas;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", 0},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"output_index", 0},
                    {"content_index", 0},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            push_oaicompat_resp_text(events, oai_resp_message_id, anthropic_has_reasoning ? 1 : 0, diff.content_delta, text_block_started);
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (stats.is_set()) {
            data["timings"] = stats.to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.to_json();
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    json event = json {
        {"type", "transcript.text.delta"},
        {"delta", content.text},
    };
    return event;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_tts
//
json server_task_result_realtime::to_json() {
    return json {
        {"text",          content.text},
        {"n_samples",     audio.size()},
        {"response_done", response_done},
        {"cancelled",     cancelled},
        {"n_decoded",     n_decoded},
    };
}

json server_task_result_tts::to_json() {
    return json {
        {"sample_rate", sample_rate},
        {"n_bytes",     audio.size()},
        {"final",       final},
    };
}

//
// server_task_result_decision
//
json server_task_result_decision::to_json() {
    return json {
        {"index",            index},
        {"scores",           scores},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_slots::to_json() {
    return slots_data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string server_task_result_metrics::to_metrics() {
    const std::vector<metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        },
    };

    const std::vector<metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per llama_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << item.value       << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    // prompt-cache disk tier: writes skipped by the free-space floor (they fail no request, so count them here)
    if (disk_enabled) {
        add_items("counter", {
            { "prompt_cache_disk_guard_skips_total",       "Prompt-cache disk tier: writes skipped because the disk is at its free-space floor", (double) disk_guard_skips },
            { "prompt_cache_disk_guard_skipped_bytes_total", "Prompt-cache disk tier: bytes not written because of the free-space floor",        (double) disk_guard_skip_bytes },
        });
        add_items("gauge", {
            { "prompt_cache_disk_guard_active", "Prompt-cache disk tier: 1 while writes are being skipped at the free-space floor", disk_guard_active ? 1.0 : 0.0 },
            { "prompt_cache_disk_free_bytes",   "Prompt-cache disk tier: free bytes on the cache filesystem (-1 = unknown)",       disk_free_bytes },
            { "prompt_cache_disk_floor_bytes",  "Prompt-cache disk tier: free-space floor in bytes; writes are skipped below it",   disk_floor_bytes },
        });
    }

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//
// fork: checkpoint hand-over keeps vector capacity, not just its current length.
static size_t server_prompt_ram_add(size_t total, size_t part) {
    return part > SIZE_MAX - total ? SIZE_MAX : total + part;
}

static size_t server_prompt_checkpoint_ram(const common_prompt_checkpoint & checkpoint) {
    size_t total = server_prompt_ram_add(checkpoint.data_tgt.capacity(), checkpoint.data_dft.capacity());
    return server_prompt_ram_add(total, checkpoint.data_spec.capacity());
}

void server_prompt_cache::configure(std::unique_ptr<server_prompt_cache> & cache, int32_t limit_mib, size_t n_ctx, bool fit_ram) {
    cache.reset();
    if (limit_mib > 0) {
        cache = std::make_unique<server_prompt_cache>(limit_mib, n_ctx);
        cache->fit_ram = fit_ram;
        if (fit_ram) {
            cache->spare_max_n = 0;
        }
    }
}

size_t server_prompt_cache::live_ram_budget() const {
    if (!fit_ram) {
        return SIZE_MAX;
    }
    uint64_t total = 0, available = 0;
    if (available_ram) {
        available = available_ram();
    } else if (!common_host_memory(total, available)) {
        return 0;
    }
    const uint64_t floor = 5ull << 30;
    const uint64_t spare = available > floor ? available - floor : 0;
    return (size_t) std::min<uint64_t>(SIZE_MAX, spare - spare / 5);
}

size_t server_prompt_cache::disk_read_budget() const {
    if (!fit_ram) {
        return SIZE_MAX;
    }
    size_t used = server_prompt_ram_add(size(), spare_size());
    if (disk_async) {
        // entries queued for the background writer are RAM the cache does not list
        used = server_prompt_ram_add(used, (size_t) std::min<uint64_t>(SIZE_MAX, disk_async->pending_spill_bytes()));
    }
    return std::min(limit_size > used ? limit_size - used : 0, live_ram_budget());
}

bool server_prompt_cache::reserve_ram(size_t extra) {
    if (!fit_ram) {
        return true;
    }
    if (extra > limit_size) {
        return false;
    }
    spare.clear();
    while (!states.empty() && size() > limit_size - extra) {
        evict_front();
    }
    return extra <= disk_read_budget();
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (!fit_ram) {
            res += state.size();
            continue;
        }
        for (const size_t part : {state.data.main.capacity(), state.data.drft.capacity(), state.data.spec.capacity(),
                state.prompt.tokens.capacity() * sizeof(llama_token), state.prompt.tokens.media_placeholder_ram_bytes(),
                state.prompt.lora_scales.capacity() * sizeof(float),
                sizeof(server_prompt_cache_state) + 2 * sizeof(void *)}) {
            res = server_prompt_ram_add(res, part);
        }
        res = server_prompt_ram_add(res, checkpoints_ram(state.prompt.checkpoints));
    }

    return res;
}

size_t server_prompt_cache::checkpoints_ram(const std::list<common_prompt_checkpoint> & list) const {
    size_t res = 0;
    for (const auto & checkpoint : list) {
        if (!fit_ram) {
            res += checkpoint.size();
            continue;
        }
        res = server_prompt_ram_add(res, server_prompt_checkpoint_ram(checkpoint));
        res = server_prompt_ram_add(res, sizeof(checkpoint) + 2 * sizeof(void *));
    }
    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

bool server_prompt_cache::holds(const server_prompt_cache_state * state) const {
    for (const auto & s : states) {
        if (&s == state) {
            return true;
        }
    }
    return false;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft,
        std::list<common_prompt_checkpoint> * hand_over, std::vector<uint8_t> state_data_spec) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() &&
                (it->prompt.loop_passes <= 0 || prompt.loop_passes <= 0 || it->prompt.loop_passes == prompt.loop_passes)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // the checkpoints the RAM entry keeps (--cache-ram-checkpoints), and their size to see if it will fit with the prompt
    const auto ckpt_kept = server_prompt_keep_checkpoints(prompt.checkpoints, prompt.n_tokens(), ram_ckpt_keep);
    const bool ckpt_thin = ckpt_kept.size() < prompt.checkpoints.size();
    size_t checkpoints_size     = 0;
    size_t checkpoints_size_all = 0;
    size_t checkpoints_ram_size = 0;
    for (const auto * ckpt : ckpt_kept) {
        checkpoints_size += ckpt->size();
        checkpoints_ram_size = server_prompt_ram_add(checkpoints_ram_size,
                fit_ram ? server_prompt_checkpoint_ram(*ckpt) : ckpt->size());
    }
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size_all += ckpt.size();
    }

    const size_t state_size_spec = fit_ram ? state_data_spec.capacity() : state_data_spec.size();
    size_t state_size_new = 0;
    for (const size_t part : {state_size_tgt, state_size_dft, state_size_spec, checkpoints_ram_size}) {
        if (part > SIZE_MAX - state_size_new) {
            return nullptr;
        }
        state_size_new += part;
    }
    if (fit_ram) {
        // Cached media prompts store placeholder chunks only (id + size, no pixel/audio buffers).
        for (const size_t part : {prompt.tokens.size() * sizeof(llama_token), prompt.tokens.media_placeholder_ram_bytes(),
                prompt.lora_scales.size() * sizeof(float),
                sizeof(server_prompt_cache_state) + 2 * sizeof(void *),
                ckpt_kept.size() * (sizeof(common_prompt_checkpoint) + 2 * sizeof(void *))}) {
            if (part > SIZE_MAX - state_size_new) {
                return nullptr;
            }
            state_size_new += part;
        }
        if (!reserve_ram(state_size_new)) {
            SRV_WRN("%s", "prompt cache save skipped to keep its RAM budget and leave 5 GiB free\n");
            return nullptr;
        }
    }

    // skip over-limit entries to avoid disturbing the cache; with a disk tier they go straight to disk instead
    if (limit_size > 0 && state_size_new > limit_size) {
        if (disk_enabled()) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, staging for the disk tier\n",
                    state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));

            try {
                staging.prompt.tokens      = prompt.tokens.clone_placeholders();
                staging.prompt.checkpoints = prompt.checkpoints;
                staging.prompt.lora_scales = prompt.lora_scales;
                staging.prompt.loop_passes = prompt.loop_passes;
                staging.data.main.resize(state_size_tgt);
                staging.data.drft.resize(state_size_dft);
                staging.data.spec = std::move(state_data_spec);
            } catch (const std::bad_alloc & e) {
                SRV_ERR("failed to allocate memory for the staged prompt state: %s\n", e.what());
                staging = server_prompt_cache_state();
                staging_pending = false;

                return nullptr;
            }

            staging_pending = true;

            return &staging;
        }

        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (it->prompt.loop_passes == prompt.loop_passes && len == (int) it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    // note: disk entries that are a prefix of this prompt are kept until this prompt itself reaches the
    // disk tier (server_prompt_disk_tier::write supersedes them then), so a restart never loses both

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        trim_spare(state_size_new);
        while (!states.empty() && size() + state_size_new > limit_size) {
            int64_t pick_idx   = -1;
            double  pick_score = 0.0;
            auto it = pick_evict(&pick_idx, &pick_score, evict_protect_back_room);
            SRV_WRN(" - making room for prompt cache entry, removing %s (size = %.3f MiB)\n",
                    evict_label(pick_idx), it->size() / (1024.0 * 1024.0));

            evict_entry(it, pick_idx, pick_score);
        }
    }

    std::vector<uint8_t> state_data_tgt;
    std::vector<uint8_t> state_data_dft;
    std::list<common_prompt_checkpoint> checkpoints_ram;

    // check if we can allocate enough memory for the new state
    try {
        // a thinned entry copies the kept checkpoints; the slot keeps its full list (no hand-over by move then)
        if (ckpt_thin) {
            for (const auto * ckpt : ckpt_kept) {
                checkpoints_ram.push_back(*ckpt);
            }
        }
        state_data_tgt = take_buffer(state_size_tgt);
        state_data_dft = take_buffer(state_size_dft);
        trim_spare(state_size_new);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    if (ckpt_thin) {
        n_ram_ckpt_dropped     += prompt.checkpoints.size() - ckpt_kept.size();
        bytes_ram_ckpt_dropped += checkpoints_size_all - checkpoints_size;
        SRV_TRC(" - RAM entry keeps %zu of %zu context checkpoints (%.3f of %.3f MiB)\n", ckpt_kept.size(),
                prompt.checkpoints.size(), checkpoints_size / (1024.0 * 1024.0), checkpoints_size_all / (1024.0 * 1024.0));
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone_placeholders(),
            /*.checkpoints =*/ ckpt_thin ? std::move(checkpoints_ram) : hand_over ? std::move(*hand_over) : prompt.checkpoints,
            /*.lora_scales =*/ prompt.lora_scales,
            /*.loop_passes =*/ prompt.loop_passes,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
            /*.spec =*/ std::move(state_data_spec),
        },
    });
    if (hand_over && !ckpt_thin) {
        hand_over->clear(); // moved-from: make it empty for sure
    }

    return &states.back();
}

bool server_prompt_cache::restore(server_prompt_cache_state & state, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, common_speculative * spec,
        bool keep, llama_pos pos_end) {
    // [RADIX-PFX] pos_end > 0: place only the cells below pos_end (0 = the plain restore)
    // The drafter gets pos_end only when the target really stopped there: an SJ-KVaRN / recurrent target restores whole,
    // and a drafter cut alone would leave the two contexts at different lengths (the caller then gives the share up).
    const auto set_data = [&pos_end](llama_context * ctx, const std::vector<uint8_t> & data, int32_t seq) {
        return pos_end > 0 ? llama_state_seq_set_data_upto(ctx, data.data(), data.size(), seq, 0, pos_end)
                           : llama_state_seq_set_data_ext(ctx, data.data(), data.size(), seq, 0);
    };
    if (state.data.main.empty()) {
        // GH #245: an entry without target state bytes can restore nothing, but an empty read "succeeds" with 0 == 0 bytes
        // (after logging "unexpectedly reached end of buffer") and left the slot with cached tokens and an empty KV
        SRV_WRN("%s", "failed to restore state: the cache entry holds no target state\n");
        return false;
    }
    if (!common_speculative_restore_state(spec, id_slot, state.data.spec)) {
        SRV_WRN("%s", "failed to restore speculative prompt state\n");
        return false;
    }
    {
        auto & data = state.data.main;

        const size_t size = data.size();
        const size_t n = set_data(ctx_tgt, data, id_slot);
        if (n != size) {
            SRV_ERR("failed to restore state with size %zu\n", size);

            return false;
        }
        if (pos_end > 0 && llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot) >= pos_end) {
            pos_end = 0; // [RADIX-PFX] the target restored whole: restore the drafter whole too
        }
    }

    {
        auto & data = state.data.drft;

        if (!data.empty()) {
            GGML_ASSERT(ctx_dft);

            const size_t size = data.size();
            const size_t n = set_data(ctx_dft, data, id_slot);
            if (n != size) {
                SRV_WRN("failed to restore state with size %zu\n", size);

                return false;
            }

            if (!keep) {
                recycle(data);
            }
        }
    }

    if (!keep) {
        // only now that the whole entry restored: a failure above must leave the buffers intact (GH #245)
        recycle(state.data.main);
        state.data.spec.clear();
    }
    return true;
}

// [CKSYS] minimum pinned-checkpoint length for a cache hit below the 25% rule; 0 disables
static int64_t pin_hit_min() {
    static const int64_t v = [] {
        const char * e = getenv("LLAMA_CKPT_PIN_HIT_MIN");
        return (int64_t) (e && *e ? std::max(0LL, atoll(e)) : 2048LL);
    }();
    return v;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, common_speculative * spec, int32_t n_ctx_max,
        int64_t * t_kv_nonempty_us, int32_t * n_prompt_prev, int32_t required_loop_passes,
        const std::function<void(size_t)> * make_room) {
    // --slot-ctx: an entry larger than the slot's cap would hold cells the slot does not own
    const auto too_big = [n_ctx_max](size_t n_tokens) { return n_ctx_max > 0 && n_tokens > (size_t) n_ctx_max; };
    const auto loop_mismatch = [required_loop_passes](int32_t entry_passes) {
        return required_loop_passes > 0 && entry_passes > 0 && entry_passes != required_loop_passes;
    };
    // GH #143: LLAMA_CACHE_SKIP_UNRESUMABLE=0 disables the partial-prefix resumability guard (default on)
    const bool skip_unresumable = [] {
        const char * e = getenv("LLAMA_CACHE_SKIP_UNRESUMABLE");
        return !(e && e[0] == '0');
    }();
    const auto can_resume_ram = [&](const server_prompt & p, int lcp_cur) -> bool {
        if (!skip_unresumable || !require_ckpt_on_cut) {
            return true;
        }
        if (lcp_cur <= 0) {
            return false;
        }
        const size_t n_ent = p.tokens.size();
        if ((size_t) lcp_cur == n_ent && (size_t) lcp_cur < tokens_new.size()) {
            return true; // exact continuation from the end of the cached live state
        }
        const llama_pos pos_end  = p.tokens.pos_next();
        const llama_pos pos_next = p.tokens.pos_next(lcp_cur);
        const llama_pos pos_eval = pos_next - ((size_t) lcp_cur < tokens_new.size() ? 0 : 1);
        if (live_cut_max > 0 && (pos_end - pos_eval) <= live_cut_max) {
            return true;
        }
        if (n_swa_window > 0 && live_cut_max > 0 && pos_end <= n_swa_window) {
            return true;
        }
        for (const auto & cp : p.checkpoints) {
            if ((cp.pos_max < pos_eval || (cp.pos_min == 0 && cp.pos_max <= pos_next)) &&
                    cp.n_tokens <= lcp_cur && !cp.data_tgt.empty() &&
                    (!ckpt_needs_dft || !cp.data_dft.empty())) {
                return true;
            }
        }
        return false;
    };
    const auto can_resume_disk = [&](const server_prompt_disk_entry & e, size_t lcp_cur) -> bool {
        if (!skip_unresumable || !require_ckpt_on_cut) {
            return true;
        }
        if (lcp_cur == 0) {
            return false;
        }
        const size_t n_ent = e.tokens.size();
        if (lcp_cur == n_ent && lcp_cur < tokens_new.size()) {
            return true;
        }
        if (e.media == nullptr) {
            const int64_t pos_end  = (int64_t) n_ent;
            const int64_t pos_eval = (int64_t) lcp_cur - (lcp_cur < tokens_new.size() ? 0 : 1);
            if (live_cut_max > 0 && (pos_end - pos_eval) <= live_cut_max) {
                return true;
            }
            if (n_swa_window > 0 && live_cut_max > 0 && pos_end <= n_swa_window) {
                return true;
            }
        }
        for (const int64_t cp_n : e.checkpoint_n_tokens) {
            if (cp_n > 0 && (size_t) cp_n <= lcp_cur) {
                return true;
            }
        }
        return false;
    };

    // 08:#9 entry admission (LLAMA_SERVER_ENTRY_ADMISSION=1): an entry whose state cannot all be restored is skipped
    // before any mutation
    size_t n_refused = 0;
    const auto admitted = [&](const server_prompt_cache_state & state, const char * where) {
        if (!admit) {
            return true;
        }
        const pc_admit::reason r = admit(state.prompt, state.data.main.size(), state.data.drft.size(), !state.data.spec.empty(), id_slot, spec);
        if (r == pc_admit::reason::ok) {
            return true;
        }
        n_refused++;
        n_admit_refused++;
        SRV_INF(" - cache admission: refused %s entry with %d tokens: %s\n", where, state.prompt.n_tokens(), pc_admit::reason_str(r));
        return false;
    };
    const auto admission_line = [&](const char * outcome) {
        if (admit) {
            SRV_INF(" - cache admission ENGAGED (entries): %zu refused this load (%zu total), %s\n", n_refused, n_admit_refused, outcome);
        }
    };

    if (disk_async) {
        disk_async->poll(); // finished background writes become disk entries
    }

    const bool slot_loop_bad = loop_mismatch(prompt.loop_passes);
    int lcp_best = slot_loop_bad ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = (!slot_loop_bad && prompt.tokens.size() > 0) ? float(lcp_best) / prompt.tokens.size() : -1.0f; // empty or mismatched-loop slot: any compatible cache entry wins
    float f_sim_best  = slot_loop_bad ? -1.0f : float(lcp_best) / tokens_new.size();
    const int   initial_lcp  = lcp_best;
    const float initial_keep = f_keep_best;

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best      = states.end();
    auto it_best_disk = disk.entries.end();
    bool best_pin_hit = false; // [CKSYS] the RAM pick passed only through its pinned checkpoint: copy it, keep the entry

    // [RADIX] LLAMA_CACHE_RADIX=1: the common prefix of every text-only RAM entry from one walk of the prefix index
    const std::unordered_map<uint64_t, size_t> radix_hits = server_prefix_radix_enabled() ? radix_lcp(tokens_new)
                                                                                           : std::unordered_map<uint64_t, size_t>();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (loop_mismatch(it->prompt.loop_passes)) {
            continue;
        }
        const auto radix_hit = radix_hits.find(it->uid);
        const int lcp_cur = radix_hit != radix_hits.end() ? (int) radix_hit->second : (int) it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // [CKSYS] LLAMA_CKPT_PIN_HIT_MIN (default 2048, 0 = off): a new chat that shares a cached prompt's prefix may load
        // it below the 25% rule when the entry holds any valid saved checkpoint of at least that many tokens inside the
        // common prefix (parity with the disk tier rule): the slot copies the entry without destroying it and resumes
        // from that checkpoint instead of re-reading the shared part (GH #143, many tabs)
        bool pin_hit = false;
        if (f_keep_cur < 0.25f && pin_hit_min() > 0) {
            const llama_pos pos_next = it->prompt.tokens.pos_next(lcp_cur);
            for (const auto & cp : it->prompt.checkpoints) {
                if (cp.n_tokens >= pin_hit_min() && cp.n_tokens <= lcp_cur &&
                        cp.pos_max <= pos_next && !cp.data_tgt.empty() &&
                        (!ckpt_needs_dft || !cp.data_dft.empty())) {
                    pin_hit = true;
                    break;
                }
            }
        }

        // don't trash large prompts
        if ((f_keep_cur < 0.25f && !pin_hit) || too_big(it->prompt.tokens.size())) {
            continue;
        }

        const bool beats_best =
            server_prompt_cache_is_better_match((size_t) lcp_cur, f_keep_cur, (size_t) lcp_best, f_keep_best, initial_keep, (size_t) initial_lcp) ||
            (pin_hit && lcp_cur > lcp_best && f_sim_best < f_sim_cur);
        if (beats_best) {
            if (!can_resume_ram(it->prompt, lcp_cur)) {
                SRV_INF(" - skipping unresumable RAM prompt cache entry (%zu tokens, lcp %d, f_keep %.3f, %zu checkpoints): no usable checkpoint at or before common prefix\n",
                        it->prompt.tokens.size(), lcp_cur, f_keep_cur, it->prompt.checkpoints.size());
                continue;
            }
            if (!admitted(*it, "RAM")) {
                continue;
            }
            if (pin_hit) {
                SRV_INF(" - [CKSYS] cached prompt with %zu tokens shares %d tokens up to a saved checkpoint (f_keep %.3f < 0.25)\n",
                        it->prompt.tokens.size(), lcp_cur, f_keep_cur);
            }
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp_best    = lcp_cur;

            it_best = it;
            best_pin_hit = pin_hit;
        }
    }

    bool use_staging = false;

    if (staging_pending && !loop_mismatch(staging.prompt.loop_passes)) {
        const int lcp_cur = staging.prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / staging.prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        if (!too_big(staging.prompt.tokens.size()) &&
                server_prompt_cache_is_better_match((size_t) lcp_cur, f_keep_cur, (size_t) lcp_best, f_keep_best, initial_keep, (size_t) initial_lcp) &&
                can_resume_ram(staging.prompt, lcp_cur) && admitted(staging, "staged")) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp_best    = lcp_cur;

            it_best     = states.end();
            use_staging = true;
        }
    }

    // entry admission: a refused disk entry falls back to the best RAM / staged pick made before the disk scan
    const auto  it_best_pre     = it_best;
    const bool  use_staging_pre = use_staging;
    const float f_keep_pre      = f_keep_best;
    const float f_sim_pre       = f_sim_best;
    const int   lcp_best_pre    = lcp_best;

    // the disk tier competes under the same rule; a RAM entry wins ties
    if (disk_enabled() && !admit_refused_disk.empty()) {
        // forget refused files the disk tier no longer holds (evicted or superseded)
        std::unordered_set<std::string> live;
        for (const auto & e : disk.entries) {
            if (admit_refused_disk.count(e.file)) {
                live.insert(e.file);
            }
        }
        admit_refused_disk.swap(live);
    }
    if (disk_async) {
        // a write still queued for the background writer that would be the best hit: wait for it (rare) and index it
        disk_async->settle_for(tokens_new, f_keep_best, f_sim_best, n_ctx_max, loop_mismatch,
                lcp_best, initial_keep, initial_lcp);
    }
    if (disk_enabled()) {
        for (auto it = disk.entries.begin(); it != disk.entries.end(); ++it) {
            if (admit && admit_refused_disk.count(it->file)) {
                continue; // refused before: not read again
            }
            if (!it->match || loop_mismatch(it->loop_passes)) {
                continue; // another model, KV configuration, or loop pass count
            }

            // fork: scan the index without a full token copy before RAM admission.
            const size_t lcp_cur = server_prompt_disk_lcp(*it, tokens_new);

            const float f_keep_cur = float(lcp_cur) / it->tokens.size();
            const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

            SRV_TRC("   - disk prompt with length %7zu, lcp = %7zu, f_keep = %.3f, f_sim = %.3f\n", it->tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

            // [CKSYS] GH #143: allow disk prompt-cache hits below the 25% rule when the disk entry holds
            // a non-empty saved checkpoint of at least pin_hit_min() tokens inside the common prefix
            // (reading a disk entry never destroys the file on disk, so sibling tabs reuse shared prefixes).
            bool disk_pin_hit = false;
            if (f_keep_cur < 0.25f && pin_hit_min() > 0) {
                for (const int64_t cp_n : it->checkpoint_n_tokens) {
                    if (cp_n >= pin_hit_min() && (size_t) cp_n <= lcp_cur) {
                        disk_pin_hit = true;
                        break;
                    }
                }
            }

            if ((f_keep_cur < 0.25f && !disk_pin_hit) || too_big(it->tokens.size())) {
                continue;
            }

            const bool beats_best =
                server_prompt_cache_is_better_match(lcp_cur, f_keep_cur, (size_t) lcp_best, f_keep_best, initial_keep, (size_t) initial_lcp) ||
                (disk_pin_hit && (int) lcp_cur > lcp_best && f_sim_best < f_sim_cur);
            if (beats_best) {
                if (!can_resume_disk(*it, lcp_cur)) {
                    SRV_INF(" - skipping unresumable disk prompt cache entry (%zu tokens, lcp %zu, f_keep %.3f, %zu checkpoints): no usable checkpoint at or before common prefix\n",
                            it->tokens.size(), lcp_cur, f_keep_cur, it->checkpoint_n_tokens.size());
                    continue;
                }
                if (disk_pin_hit) {
                    SRV_INF(" - [CKSYS] disk prompt with %zu tokens shares %zu tokens up to a saved checkpoint (f_keep %.3f < 0.25)\n",
                            it->tokens.size(), lcp_cur, f_keep_cur);
                }
                f_keep_best = f_keep_cur;
                f_sim_best  = f_sim_cur;
                lcp_best    = (int) lcp_cur;

                it_best      = states.end();
                it_best_disk = it;
                use_staging  = false;
            }
        }
    }

    // read a disk entry into a cache state (the file stays on disk: it is evicted, or superseded once a longer prompt with this prefix is written)
    const auto read_disk = [&](std::list<server_prompt_disk_entry>::iterator it, server_prompt_cache_state & state) {
        server_prompt_disk_record rec;
        // the state goes to the slot and never joins the RAM entries: free host RAM bounds it, not the room under --cache-ram
        const size_t budget = live_ram_budget();
        const int64_t t_read = ggml_time_us();
        bool read_ok = false;
        if (!(fit_ram && budget == 0)) {
            if (disk_async) {
                const auto reading = disk_async->sync_read(); // read priority over the background writer
                read_ok = disk.read(it, rec, budget);
            } else {
                read_ok = disk.read(it, rec, budget);
            }
        }
        if (!read_ok) {
            SRV_WRN("%s", " - failed to read prompt from the disk tier\n");

            return false;
        }
        if (server_prompt_disk_timing()) {
            SRV_INF("prompt cache disk tier TIMING: restore read (synchronous read) blocked the main loop %.1f ms (%zu tokens)\n",
                    (ggml_time_us() - t_read) / 1000.0, rec.tokens.size());
        }

        // keep the slot's projector flag (set at slot init when an mmproj is loaded), so media chunks can still follow
        // the restored text prefix. The request's flag is false for a raw-string /completion or token-array prompt (chat
        // requests carry true), and an image request after such a restore aborted in push_back_placeholder.
        try {
            state.prompt.tokens = server_tokens::deserialize(rec.tokens, prompt.tokens.has_mtmd);
        } catch (const std::exception & e) {
            SRV_WRN(" - failed to restore prompt tokens from the disk tier: %s\n", e.what());
            return false;
        }
        state.prompt.checkpoints = std::move(rec.checkpoints);
        state.prompt.lora_scales = std::move(rec.lora_scales);
        state.prompt.loop_passes = rec.loop_passes;
        state.data.main          = std::move(rec.main);
        state.data.drft          = std::move(rec.drft);
        state.data.spec          = std::move(rec.spec);
        return true;
    };

    // entry admission: a winning disk entry is read and checked first; refused = remembered, the pre-disk pick restores
    server_prompt_cache_state disk_state;
    bool disk_ready = false;
    const int64_t t_disk = ggml_time_us();
    if (admit && it_best_disk != disk.entries.end()) {
        if (!read_disk(it_best_disk, disk_state)) {
            return false;
        }
        if (admitted(disk_state, "disk")) {
            disk_ready = true;
        } else {
            admit_refused_disk.insert(it_best_disk->file);
            disk_state   = server_prompt_cache_state();
            it_best_disk = disk.entries.end();
            it_best      = it_best_pre;
            use_staging  = use_staging_pre;
            f_keep_best  = f_keep_pre;
            f_sim_best   = f_sim_pre;
            lcp_best     = lcp_best_pre;
        }
    }

    admission_line(use_staging ? "hit (staged)" : it_best_disk != disk.entries.end() ? "hit (disk, admitted after the read)" :
            it_best != states.end() ? "hit (RAM)" : "miss");

    if (use_staging) {
        SRV_INF(" - found better prompt in the disk-tier staging area with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

        const bool ok = restore(staging, ctx_tgt, ctx_dft, id_slot, spec);

        server_prompt staged = std::move(staging.prompt);
        const int64_t staged_t_kv = staging.t_kv_nonempty_us;
        const int32_t staged_prev = staging.n_prompt_prev;
        staging = server_prompt_cache_state();
        staging_pending = false;

        if (!ok) {
            return false;
        }

        prompt = std::move(staged);
        // fork (ELASTICMEM): restore conversation age from staged RAM entry
        if (t_kv_nonempty_us) { *t_kv_nonempty_us = staged_t_kv; }
        if (n_prompt_prev)    { *n_prompt_prev    = staged_prev; }

        return true;
    }

    if (it_best_disk != disk.entries.end()) {
        SRV_INF(" - found better prompt on disk with f_keep = %.3f, f_sim = %.3f (%zu tokens, %.3f MiB), restoring\n",
                f_keep_best, f_sim_best, it_best_disk->tokens.size(), it_best_disk->size / (1024.0 * 1024.0));

        const int64_t t_start = disk_ready ? t_disk : ggml_time_us();

        server_prompt_cache_state state;
        if (disk_ready) {
            state = std::move(disk_state);
        } else if (!read_disk(it_best_disk, state)) {
            return false;
        }

        if (!restore(state, ctx_tgt, ctx_dft, id_slot, spec)) {
            SRV_WRN("%s", " - failed to restore prompt from the disk tier\n");

            return false;
        }

        SRV_INF(" - restored prompt from disk in %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        disk.touch(it_best_disk);

        prompt = std::move(state.prompt);
        if (t_kv_nonempty_us) { *t_kv_nonempty_us = 0; }
        if (n_prompt_prev)    { *n_prompt_prev    = 0; }

        return true;
    }

    // RESTORE-ORDER: the caller frees KV cells for the pick; the pick is held out of `states` meanwhile, so a save the caller
    // makes (and any eviction it triggers) cannot take it. It comes back at the back (most recently used).
    const auto room_for_pick = [&]() {
        if (make_room == nullptr || !*make_room || it_best == states.end()) {
            return;
        }
        std::list<server_prompt_cache_state> held;
        held.splice(held.begin(), states, it_best);
        (*make_room)(it_best->prompt.tokens.size());
        states.splice(states.end(), held, it_best);
    };

    if (it_best != states.end() && best_pin_hit) {
        // [CKSYS] a sibling chat's entry shared only up to its pinned checkpoint: write a copy into the slot and keep the entry
        // (that chat's own cache stays whole), taking only the checkpoints inside the common prefix
        room_for_pick();
        const int64_t t_start = ggml_time_us();
        if (!restore(*it_best, ctx_tgt, ctx_dft, id_slot, spec, /*keep=*/ true)) {
            states.erase(it_best); // GH #245: see the plain RAM restore below
            return false;
        }
        prompt.tokens = it_best->prompt.tokens.clone();
        prompt.lora_scales = it_best->prompt.lora_scales;
        prompt.loop_passes = it_best->prompt.loop_passes;
        prompt.checkpoints.clear();
        for (const auto & cp : it_best->prompt.checkpoints) {
            if (cp.n_tokens <= lcp_best) {
                prompt.checkpoints.push_back(cp);
            }
        }
        SRV_INF(" - [CKSYS] copied cached prompt (%zu tokens, %zu checkpoints in the shared %d) from RAM in %.2f ms, entry kept\n",
                it_best->prompt.tokens.size(), prompt.checkpoints.size(), lcp_best, (ggml_time_us() - t_start) / 1000.0);
        if (t_kv_nonempty_us) { *t_kv_nonempty_us = 0; }
        if (n_prompt_prev)    { *n_prompt_prev    = 0; }
        states.splice(states.end(), states, it_best); // in use again: the oldest entry is evicted first
        return true;
    }

    if (it_best != states.end()) {
        room_for_pick();
        const int64_t t_start = ggml_time_us();
        const size_t  n_bytes = it_best->size(); // restore() may release the state buffers

        if (!restore(*it_best, ctx_tgt, ctx_dft, id_slot, spec)) {
            // GH #245: a failed restore may have consumed part of the entry; never offer it to the next request
            states.erase(it_best);
            return false;
        }

        SRV_INF(" - restored prompt from RAM with f_keep = %.3f, f_sim = %.3f (%zu tokens, %.3f MiB) in %.2f ms\n",
                f_keep_best, f_sim_best, it_best->prompt.tokens.size(), n_bytes / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0);

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);
        if (t_kv_nonempty_us) { *t_kv_nonempty_us = it_best->t_kv_nonempty_us; }
        if (n_prompt_prev)    { *n_prompt_prev    = it_best->n_prompt_prev; }

        states.erase(it_best);
    }

    return true;
}

std::unordered_map<uint64_t, size_t> server_prompt_cache::radix_lcp(const server_tokens & tokens) {
    // bring the index in line with the RAM entries: by uid, so no code that adds or drops an entry has to tell it
    std::unordered_set<uint64_t> live;
    size_t n_new = 0;
    size_t n_gone = 0;
    for (const auto & s : states) {
        if (s.prompt.tokens.has_media()) {
            continue; // media chunks compare by chunk id, not by token
        }
        live.insert(s.uid);
        if (!radix.contains(s.uid)) {
            // (operator[] and not get_tokens(): that one refuses a server with a projector loaded)
            const size_t n = s.prompt.tokens.size();
            radix.insert(s.uid, n > 0 ? &s.prompt.tokens[0] : nullptr, n);
            n_new++;
        }
    }
    for (const uint64_t id : radix.ids()) {
        if (live.count(id) == 0) {
            radix.erase(id);
            n_gone++;
        }
    }

    std::vector<std::pair<uint64_t, size_t>> hits;
    // the raw token row of the new prompt: a media position holds LLAMA_TOKEN_NULL, which no indexed (text-only)
    // entry contains, so the walk stops there exactly as the comparison does
    const size_t  n_q      = tokens.size();
    const int64_t t_start  = ggml_time_us();
    const size_t  longest  = radix.match(n_q > 0 ? &tokens[0] : nullptr, n_q, hits);
    const int64_t t_walk   = ggml_time_us() - t_start;
    std::unordered_map<uint64_t, size_t> res(hits.begin(), hits.end());
    n_radix_lookups++;

    size_t n_bad = 0;
    if (server_prefix_radix_verify()) {
        for (const auto & s : states) {
            const auto it = res.find(s.uid);
            if (it == res.end()) {
                continue;
            }
            const size_t want = s.prompt.tokens.get_common_prefix(tokens);
            if (it->second != want) {
                n_bad++;
                SRV_ERR("prompt cache radix MISMATCH: entry %llu (%zu tokens) index %zu, comparison %zu\n",
                        (unsigned long long) s.uid, s.prompt.tokens.size(), it->second, want);
                it->second = want;
            }
        }
    }
    // one line per lookup: the engage proof of LLAMA_CACHE_RADIX=1 on this context
    SRV_INF("prompt cache radix ENGAGED: lookup %llu, %zu of %zu RAM entries indexed (%zu nodes, +%zu -%zu), longest shared prefix %zu of %zu tokens, walk %.3f ms%s\n",
            (unsigned long long) n_radix_lookups, radix.size(), states.size(), radix.n_nodes(), n_new, n_gone, longest, n_q, t_walk / 1000.0,
            server_prefix_radix_verify() ? (n_bad == 0 ? ", verify 0 mismatches" : ", verify FAILED") : "");
    return res;
}

const server_prompt_cache_state * server_prompt_cache::share_pick(const server_tokens & tokens_new, size_t have, size_t min_gain,
        bool cut_anywhere, bool need_dft, int32_t n_ctx_max, const common_prompt_checkpoint *& ckpt, size_t & depth,
        int32_t required_loop_passes) {
    ckpt  = nullptr;
    depth = have;
    const server_prompt_cache_state * res = nullptr;
    const auto hits = radix_lcp(tokens_new);
    std::vector<server_prefix_borrow_ckpt>         cand;
    std::vector<const common_prompt_checkpoint *> cand_ptr;
    for (const auto & s : states) {
        const auto hit = hits.find(s.uid);
        // not indexed (media), no state bytes, different loop pass depth, or larger than the slot's cap (--slot-ctx)
        if (hit == hits.end() || s.data.main.empty() ||
                (required_loop_passes > 0 && s.prompt.loop_passes > 0 && s.prompt.loop_passes != required_loop_passes) ||
                (n_ctx_max > 0 && s.prompt.tokens.size() > (size_t) n_ctx_max)) {
            continue;
        }
        const size_t lcp  = hit->second;
        const size_t gain = res == nullptr ? std::max<size_t>(1, min_gain) : 1; // a later entry only has to be deeper
        if (lcp <= depth || lcp - have < gain) {
            continue;
        }
        if (cut_anywhere) {
            depth = lcp;
            ckpt  = nullptr;
            res   = &s;
            continue;
        }
        // the same rule as the borrow between live slots: the largest checkpoint that lies fully inside the common
        // prefix and leaves one prompt token to evaluate
        cand.clear();
        cand_ptr.clear();
        for (const auto & c : s.prompt.checkpoints) {
            server_prefix_borrow_ckpt v;
            v.n_tokens   = c.n_tokens;
            v.pos_min    = c.pos_min;
            v.pos_max    = c.pos_max;
            v.restorable = !c.data_tgt.empty() && (!need_dft || !c.data_dft.empty());
            cand.push_back(v);
            cand_ptr.push_back(&c);
        }
        const int pick = server_prefix_borrow_pick(cand, s.prompt.tokens.size(), lcp, depth, depth == have ? gain : 1);
        if (pick >= 0) {
            depth = (size_t) cand[pick].n_tokens;
            ckpt  = cand_ptr[pick];
            res   = &s;
        }
    }
    return res;
}

bool server_prompt_cache::share_restore(const server_prompt_cache_state * entry, llama_context * ctx_tgt, llama_context * ctx_dft,
        int32_t id_slot, common_speculative * spec, llama_pos pos_end) {
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it != entry) {
            continue;
        }
        if (!restore(*it, ctx_tgt, ctx_dft, id_slot, spec, true, pos_end)) {
            return false;
        }
        states.splice(states.end(), states, it); // in use again: the oldest entry is evicted first
        return true;
    }
    return false;
}

size_t server_prompt_cache::spare_size() const {
    size_t res = 0;
    for (const auto & buf : spare) {
        res += buf.capacity();
    }
    return res;
}

std::vector<uint8_t> server_prompt_cache::take_buffer(size_t n) {
    std::vector<uint8_t> res;
    if (n == 0) {
        return res;
    }
    size_t best = spare.size();
    for (size_t i = 0; i < spare.size(); ++i) {
        if (spare[i].capacity() >= n && (best == spare.size() || spare[i].capacity() < spare[best].capacity())) {
            best = i;
        }
    }
    if (best < spare.size()) {
        res = std::move(spare[best]);
        spare.erase(spare.begin() + best);
        res.resize(n); // within capacity: only the bytes past the old size are written
        return res;
    }
    common_buf_resize(res, n, fit_ram ? n : n + n/8);
    return res;
}

void server_prompt_cache::recycle(std::vector<uint8_t> & buf) {
    // only multi-MiB state buffers are worth keeping; the rest go back to the allocator
    if (buf.capacity() < 16ull*1024*1024 || spare_max_n == 0) {
        buf.clear();
        buf.shrink_to_fit();
        return;
    }
    spare.push_back(std::move(buf));
    buf = std::vector<uint8_t>();
    while (spare.size() > spare_max_n) {
        // drop the smallest: the large ones are the expensive ones to fault in again
        size_t i_min = 0;
        for (size_t i = 1; i < spare.size(); ++i) {
            if (spare[i].capacity() < spare[i_min].capacity()) {
                i_min = i;
            }
        }
        spare.erase(spare.begin() + i_min);
    }
    trim_spare(0);
}

void server_prompt_cache::trim_spare(size_t extra) {
    if (limit_size == 0) {
        return;
    }
    while (!spare.empty() && size() + spare_size() + extra > limit_size) {
        size_t i_max = 0;
        for (size_t i = 1; i < spare.size(); ++i) {
            if (spare[i].capacity() > spare[i_max].capacity()) {
                i_max = i;
            }
        }
        spare.erase(spare.begin() + i_max);
    }
}

void server_prompt_cache::update() {
    trim_spare(0);

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            int64_t pick_idx   = -1;
            double  pick_score = 0.0;
            auto it = pick_evict(&pick_idx, &pick_score);
            SRV_WRN(" - cache size limit reached, removing %s (size = %.3f MiB)\n", evict_label(pick_idx), it->size() / (1024.0 * 1024.0));

            evict_entry(it, pick_idx, pick_score);
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            int64_t pick_idx   = -1;
            double  pick_score = 0.0;
            auto it = pick_evict(&pick_idx, &pick_score);
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing %s (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, evict_label(pick_idx), it->size() / (1024.0 * 1024.0));

            evict_entry(it, pick_idx, pick_score);
        }
    }

    if (disk_enabled()) {
        if (staging_pending) {
            disk_spill_evicted(staging);

            staging = server_prompt_cache_state();
            staging_pending = false;
        }
    }

    // one line per update at info level: the cache is the largest host allocation the server makes,
    // and its size has to be visible in ordinary logs
    SRV_INF("prompt cache: %zu prompts, %.1f MiB + %zu spare buffers %.1f MiB (limit %.1f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), spare.size(), spare_size() / (1024.0 * 1024.0),
            limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);
    if (ram_ckpt_keep > 0) {
        SRV_INF("prompt cache: RAM checkpoint thinning (newest %zu + one per doubling): %zu checkpoints, %.1f MiB not stored so far\n",
                ram_ckpt_keep, n_ram_ckpt_dropped, bytes_ram_ckpt_dropped / (1024.0 * 1024.0));
    }

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// prompt cache disk tier (format and file handling in server-prompt-cache-disk.cpp)
//

bool server_prompt_cache::disk_open(const std::string & dir, const std::string & key, size_t limit_bytes, std::string & err, bool async_enabled) {
    disk_async.reset(); // joins the thread and finishes queued writes into the old directory first
    if (!disk.open(dir, key, limit_bytes, err)) {
        return false;
    }

    SRV_INF("prompt cache disk tier: %s, %zu entries for this model and KV config, %zu in total, %.1f MiB (limit %s)\n",
            dir.c_str(), disk.n_match(), disk.entries.size(), disk.size() / (1024.0 * 1024.0),
            limit_bytes > 0 ? string_format("%.0f MiB", limit_bytes / (1024.0 * 1024.0)).c_str() : "none, free-space guard only");

    // --cache-disk-async / --no-cache-disk-async (default on when disk tier is enabled; LLAMA_CACHE_DISK_ASYNC=0/1 overrides)
    {
        server_prompt_disk_async::config ac;
        if (server_prompt_disk_async::config_from_env(ac, async_enabled)) {
            if (!ac.queue_explicit && limit_size > 0) {
                ac.queue_bytes = std::min<uint64_t>(ac.queue_bytes, limit_size / 4); // queued spills are RAM outside the cache
            }
            // one evicted entry (it came out of --cache-ram) may still use an empty queue, but not in fit-ram mode:
            // there the queue counts against the read budget and an exception entry would make saves fail
            ac.single_max = fit_ram ? 0 : limit_size;
            const double bound_mib = (fit_ram || limit_size == 0) ? -1.0 :
                    (ac.noblock ? std::max<double>((double) ac.single_max, (double) ac.queue_bytes + (double) std::min(ac.queue_bytes, ac.single_max)) :
                                  std::max<double>((double) ac.queue_bytes, (double) ac.single_max)) / (1024.0 * 1024.0);
            disk_async = std::make_unique<server_prompt_disk_async>(disk, ac);
            SRV_INF("prompt cache disk tier: async spill ENGAGED: background writer, write limit %s, nominal queue cap %.2f MiB; %s; "
                    "queued bytes (file size; held buffers can be a little larger) above --cache-ram: %s; full queue: %s; watch the 'sync fallback' counter\n",
                    ac.bytes_per_s > 0 ? string_format("%.1f MiB/s", ac.bytes_per_s / (1024.0 * 1024.0)).c_str() : "none",
                    ac.queue_bytes / (1024.0 * 1024.0),
                    fit_ram ? "no one-entry exception (fit-ram: the read budget follows live host RAM)" :
                              "one entry up to --cache-ram is also taken when the queue is empty",
                    bound_mib < 0 ? "bounded by live host RAM (fit-ram) or unlimited cache" :
                            string_format("at most %.0f MiB", bound_mib).c_str(),
                    !ac.noblock ? "policy: older rule, a full queue means a synchronous write (LLAMA_CACHE_DISK_ASYNC_FULL=off)" :
                    fit_ram ? "policy: soft (no overshoot in fit-ram mode): a full queue means a synchronous write" :
                              "policy: soft: a queue below its cap takes one entry over it if that entry is no larger than the cap, else a synchronous write");
        }
    }

    // the free-space guard skips writes without failing a request: say so up front when it will
    const auto si = disk.space_check();
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    switch (si.state) {
        case server_prompt_disk_tier::SPACE_BELOW:
            SRV_WRN("prompt cache disk tier: WRITES DISABLED: %.1f GiB free of %.1f GiB is at or below the free-space floor of %.1f GiB "
                    "(%s); nothing will be written until space is freed or --cache-disk-min-free is lowered\n",
                    si.available / GiB, si.capacity / GiB, si.reserve / GiB, disk.guard_rule().c_str());
            break;
        case server_prompt_disk_tier::SPACE_NEAR:
            SRV_WRN("prompt cache disk tier: low free space: %.1f GiB free of %.1f GiB, floor %.1f GiB; only %.1f GiB can be written "
                    "before writes are skipped (the tier wants %.1f GiB more)\n",
                    si.available / GiB, si.capacity / GiB, si.reserve / GiB, (si.available - si.reserve) / GiB, si.want / GiB);
            break;
        case server_prompt_disk_tier::SPACE_OK:
            SRV_INF("prompt cache disk tier: %.1f GiB free, floor %.1f GiB\n", si.available / GiB, si.reserve / GiB);
            break;
        case server_prompt_disk_tier::SPACE_UNKNOWN:
            SRV_WRN("%s", "prompt cache disk tier: cannot query free space, the free-space floor is not enforced\n");
            break;
    }

    return true;
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::pick_evict(int64_t * pick_idx, double * pick_score, bool protect_back) {
    auto it = states.begin();
    if (pick_idx) {
        *pick_idx = -1;
    }
    if (pick_score) {
        *pick_score = 0.0;
    }

    if (evict_value && states.size() > 1) {
        // --cache-evict value: least prompt tokens saved per resident byte first; the newest entry in the list
        // goes last (while a save makes room that is the previous save, the new entry is not in the list yet).
        // protect_back = false (W-REC-4 F3, LLAMA_SERVER_CACHE_EVICT_PROTECT_BACK=0 in alloc() / reserve_ram()):
        // the newest entry competes on value like the others
        // the RAM entry the pending load would pick (load()'s RAM rule without the --slot-ctx cap: protecting one more
        // entry than load() takes is harmless)
        auto it_pending = states.end();
        if (evict_pending && pending_tokens && pending_base && pending_tokens->size() > 0) {
            const int lcp_base = pending_base->get_common_prefix(*pending_tokens);
            int   lcp_best    = lcp_base;
            float f_keep_best = pending_base->size() > 0 ? float(lcp_base) / pending_base->size() : -1.0f;
            const int   initial_lcp  = lcp_base;
            const float initial_keep = f_keep_best;
            for (auto cur = states.begin(); cur != states.end(); ++cur) {
                const int   lcp    = cur->prompt.tokens.get_common_prefix(*pending_tokens);
                const float f_keep = cur->prompt.tokens.size() > 0 ? float(lcp) / cur->prompt.tokens.size() : 0.0f;
                if (server_prompt_cache_is_better_match((size_t) lcp, f_keep, (size_t) lcp_best, f_keep_best, initial_keep, (size_t) initial_lcp)) {
                    f_keep_best = f_keep;
                    lcp_best    = lcp;
                    it_pending  = cur;
                }
            }
        }
        std::vector<pc_evict::evict_item> items;
        items.reserve(states.size());
        uint64_t age = states.size();
        for (auto cur = states.begin(); cur != states.end(); ++cur) {
            pc_evict::evict_item item;
            item.recompute = (double) cur->prompt.n_tokens();
            item.bytes     = cur->size();
            item.in_use    = (protect_back && std::next(cur) == states.end()) || cur == it_pending;
            item.age       = age--;
            items.push_back(item);
        }
        const int64_t pick = pc_evict::evict_pick(items);
        if (it_pending != states.end()) {
            // ENGAGED only when the protection changed the pick: without it, value eviction would take the pending entry
            const int64_t i_pending = (int64_t) std::distance(states.begin(), it_pending);
            const bool    newest    = protect_back && (size_t) i_pending + 1 == states.size();
            auto unprotected = items;
            unprotected[i_pending].in_use = newest;
            if (pc_evict::evict_pick(unprotected) == i_pending && pick != i_pending) {
                SRV_INF(" - cache evict pending ENGAGED: kept the entry the pending request loads (%d tokens), evicting entry %lld instead\n",
                        (int) it_pending->prompt.n_tokens(), (long long) pick);
            }
        }
        if (pick >= 0 && (size_t) pick < items.size()) {
            std::advance(it, pick);
            // W-REC-4 F3: a value choice (pick_idx set, ENGAGED logged, counted) only when >= 2 unprotected entries
            // competed; a forced pick (one unprotected entry, or a protected one as the last resort) is not
            if (pick_idx && pc_evict::n_unprotected(items) >= 2) {
                *pick_idx = pick;
            }
            if (pick_score) {
                *pick_score = pc_evict::evict_score(items[pick]);
            }
        }
    }

    return it;
}

void server_prompt_cache::evict_entry(std::list<server_prompt_cache_state>::iterator it, int64_t pick_idx, double pick_score) {
    if (pick_idx >= 0) {
        n_evict_value++;
        SRV_INF(" - cache evict by value ENGAGED: entry %lld of %zu, %d tokens, %.3f MiB, %.3g tokens saved per MiB (%zu by value so far)\n",
                (long long) pick_idx, states.size(), (int) it->prompt.n_tokens(), it->size() / (1024.0 * 1024.0),
                pick_score * 1024.0 * 1024.0, n_evict_value);
    }

    if (disk_enabled()) {
        disk_spill_evicted(*it);
    }

    states.erase(it);
}

void server_prompt_cache::evict_front() {
    if (states.empty()) {
        return;
    }

    int64_t pick_idx   = -1;
    double  pick_score = 0.0;
    auto it = pick_evict(&pick_idx, &pick_score, evict_protect_back_room); // reserve_ram(): making room, as alloc()
    evict_entry(it, pick_idx, pick_score);
}

bool server_prompt_cache::disk_spill_ok(const server_prompt_cache_state & state, size_t & ram_budget) {
    if (state.data.main.empty()) {
        return false;
    }

    const size_t budget = live_ram_budget();
    const size_t token_bytes = server_prompt_ram_add(
            state.prompt.tokens.size() * sizeof(llama_token),
            state.prompt.tokens.media_placeholder_ram_bytes());
    // Check before get_text_tokens() copies the slot tokens or the writer scans/allocates.
    if (fit_ram && (token_bytes > budget || budget - token_bytes < (4u << 20) + 8192)) {
        SRV_WRN("%s", "prompt cache disk spill skipped to leave 5 GiB free\n");
        return false;
    }
    ram_budget = fit_ram ? budget - token_bytes : SIZE_MAX;
    return true;
}

bool server_prompt_cache::disk_spill(const server_prompt_cache_state & state) {
    size_t ram_budget = SIZE_MAX;
    if (!disk_spill_ok(state, ram_budget)) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    const bool media = state.prompt.tokens.has_media();
    const bool res = disk.write(media ? llama_tokens() : state.prompt.tokens.get_text_tokens(), state.data.main, state.data.drft,
            state.prompt.checkpoints, state.data.spec, state.prompt.lora_scales, ram_budget,
            media ? &state.prompt.tokens : nullptr, state.prompt.loop_passes);
    if (server_prompt_disk_timing()) {
        SRV_INF("prompt cache disk tier TIMING: spill (synchronous) blocked the main loop %.1f ms (%.1f MiB state, %s)\n",
                (ggml_time_us() - t0) / 1000.0, state.size() / (1024.0 * 1024.0), res ? "written" : "skipped");
    }
    return res;
}

bool server_prompt_cache::disk_spill_evicted(server_prompt_cache_state & state) {
    if (!disk_async) {
        return disk_spill(state);
    }
    size_t ram_budget = SIZE_MAX;
    if (!disk_spill_ok(state, ram_budget)) {
        return false;
    }
    const bool media = state.prompt.tokens.has_media();
    server_prompt_disk_async::spill_payload p;
    llama_tokens tokens = media ? llama_tokens() : state.prompt.tokens.get_text_tokens();
    const int32_t loop_passes = state.prompt.loop_passes;
    p.main        = std::move(state.data.main);
    p.drft        = std::move(state.data.drft);
    p.spec        = std::move(state.data.spec);
    p.checkpoints = std::move(state.prompt.checkpoints);
    p.lora_scales = state.prompt.lora_scales;
    return disk_async->spill(std::move(tokens), loop_passes, std::move(p), ram_budget,
                             media ? &state.prompt.tokens : nullptr);
}

void server_prompt_cache::flush_to_disk() {
    if (!disk_enabled()) {
        return;
    }

    if (disk_async) {
        disk_async->drain(); // queued writes land and are indexed first, so the dedupe below sees them
    }

    size_t n = 0;
    const size_t n_total = states.size() + (staging_pending ? 1 : 0);
    const size_t n_guard_skips0 = disk.n_guard_skips;
    for (const auto & state : states) {
        n += disk_spill(state) ? 1 : 0;
    }

    if (staging_pending) {
        n += disk_spill(staging) ? 1 : 0;

        staging = server_prompt_cache_state();
        staging_pending = false;
    }

    SRV_INF("prompt cache: flushed %zu of %zu prompts to the disk tier (%zu entries, %.1f MiB on disk)\n",
            n, n_total, disk.entries.size(), disk.size() / (1024.0 * 1024.0));
    if (disk_async) {
        SRV_INF("prompt cache disk tier async: %s\n", disk_async->summary().c_str());
    }
    if (disk.n_guard_skips > n_guard_skips0) {
        SRV_WRN("prompt cache: %zu of %zu prompts NOT flushed: the disk is at its free-space floor (%zu writes skipped since start)\n",
                disk.n_guard_skips - n_guard_skips0, n_total, disk.n_guard_skips);
    }
}
