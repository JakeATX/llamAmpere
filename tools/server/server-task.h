#pragma once

#include "common.h"
#include "pit.h"
#include "llama.h"
#include "prompt-cache-admission.h"

#include <functional>
#include <atomic>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <map>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "server-prompt-cache-disk.h"
#include "server-prefix-radix.h"
#include "mtmd-helper.h"


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_DECISION,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_TRANSCRIBE_RT,
    SERVER_TASK_TYPE_REALTIME, // a conversation over /v1/realtime, see server-realtime.cpp
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
    SERVER_TASK_TYPE_TTS,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

// what a silent stream sends to keep the connection alive. The Messages API has an event for it, which a client counts as life;
// a comment, as the other formats get, is dropped by many SSE readers before the client sees it
std::string server_sse_ping(task_response_type res_type);

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LOOP,
    STOP_TYPE_LIMIT,
};

enum server_control_action {
    SERVER_CONTROL_ACTION_NONE,
    SERVER_CONTROL_ACTION_REASONING_END,
    SERVER_CONTROL_ACTION_AUDIO_APPEND, // push control_audio into the slot's audio stream
    SERVER_CONTROL_ACTION_AUDIO_COMMIT, // flush the audio stream, more audio can follow
    SERVER_CONTROL_ACTION_AUDIO_END,    // flush the audio stream and end it
    // realtime conversations (SERVER_TASK_TYPE_REALTIME), applied in order with the audio actions
    SERVER_CONTROL_ACTION_TEXT_APPEND,     // append control_text to the conversation
    SERVER_CONTROL_ACTION_RESPONSE_CREATE, // generate after control_text, see control_response
    SERVER_CONTROL_ACTION_RESPONSE_CANCEL, // stop the response being generated
    SERVER_CONTROL_ACTION_CLEAR,           // drop the conversation
};

// a response of a realtime conversation
struct server_control_response {
    mtmd_helper_gen_audio_out_mode out_mode  = MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    common_params_sampling         sampling;       // of the text tokens: tool call grammar and preserved tokens
    int32_t                        n_predict = -1; // text tokens and audio frames, -1: until the context is full
    std::string                    lang;           // empty: model default
    std::string                    voice;          // empty: model default
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool cvec_think      = false; // --cvec-think: the control vector acts on this request
    bool return_tokens   = false;
    bool receipt         = false; // [#230] add timings.receipt: hash of the generated token ids + cache state
    bool return_progress = false;

    // warm prefill (--warm-prefill): a background prompt-only task that fills the
    // slot's cache with the next turn's known prefix and then releases the slot
    // without sampling or sending a result
    bool    warm          = false;
    int32_t warm_src_task = -1; // id of the completed task whose reply this warms

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    bool    loop_guard = true;
    int32_t loop_guard_reps = 100;

    // dynamic loop-adapter pass scaling (Issue #182): 0 = model default or reasoning_effort map
    int32_t     loop_passes = 0;
    std::string reasoning_effort;

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    // eval-cache builder (--eval-cache-build): snapshot the prompt state at the start of the prompt batch that
    // contains this token count; if it fits in the first batch, use a physical batch boundary before the logits tail, 0 = off
    int32_t eval_cache_save_at = 0;

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;
    bool pit                 = false; // served-distribution calibration gate: per-token PIT values in the final response (needs LLAMA_SERVER_PIT=1)

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    server_control_action control_action = SERVER_CONTROL_ACTION_NONE;
    std::string           control_cmpl_id;
    std::vector<float>    control_audio; // PCM F32 samples for SERVER_CONTROL_ACTION_AUDIO_APPEND
    std::string           control_text;  // raw text, special tokens are parsed
    server_control_response control_response;

    // reported in generation_settings, parsing itself is owned by the chat session
    common_chat_format      chat_format      = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // [FUREUSE] the chat request ends with a user message (a new turn, not a tool result); set only with LLAMA_CKPT_FUREUSE=1
    bool fureuse_turn_start = false;

    // [KEEPTHINK] the chat parse put earlier reasoning back (LLAMA_SERVER_KEEP_THINKING=1); 0 = not engaged
    int32_t keepthink_n_reinserted = 0;
    int32_t keepthink_n_added      = 0; // prompt tokens added by the re-inserted reasoning
    int32_t keepthink_n_without    = 0; // prompt tokens the client's own messages render to
    int32_t keepthink_n_diverge    = 0; // common prefix of the two prompts (where the stripped prompt leaves the cache)
    int32_t keepthink_id_slot      = -1;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// The content blocks (Anthropic) or output items (OpenAI Responses) of a streamed reply, numbered in the order they are opened.
// Text can come after a tool call, so a number never follows from the kind of the block.
struct server_stream_blocks {
    static constexpr size_t NONE = (size_t) -1;

    struct call {
        size_t      index;
        std::string id;
        std::string name;
    };

    size_t            count     = 0;
    size_t            reasoning = NONE;
    size_t            content   = NONE;
    std::vector<call> calls;

    // Opens what the diffs need, msg is the message after them. with_prefill: thinking that came with the request gets a block too
    void add(const std::vector<common_chat_msg_diff> & diffs, const common_chat_msg & msg, bool with_prefill);
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_session chat_session; // owns all parsing for this generation
    common_chat_msg chat_msg;
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    server_stream_blocks blocks;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;

    task_result_state(common_chat_session session = {});

    // parse partial tool calls and update the internal state
    const common_chat_msg & update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct decision {
        std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;
        // if set, the prompt must be the only sequence of its batch
        bool                     no_batching = false;

        // if set, the outputs are the pooled embeddings of the sequence, one score per class
        bool                     pooled = false;

        // first prompt position that is read, -1 if none
        int32_t pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            for (size_t i = 0; i < order.size(); i++) {
                if (order[i] != 0) {
                    return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
                }
            }
            return pos;
        }

        // for a joint head: one value per prompt token, see llama_batch_ext_set_decision_order()
        // the scores are the first n_scores rows of the embeddings
        std::vector<int32_t> order;
        int32_t              n_scores = 0;
    };
    decision decision;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    // used by SERVER_TASK_TYPE_TTS
    mtmd_helper::gen_audio::inp tts_inp;

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.markers.empty() || !decision.order.empty() || decision.pooled;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.labels.empty();
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void apply_chat_session(const common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        params.message_spans = tokens.find_message_spans(session.message_delimiters());
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;
    common_pit_value pit; // served-distribution calibration gate (only set while task_params::pit is active)

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    common_chat_input content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;

    // served-distribution calibration gate (task_params::pit): one entry per generated token, in order
    bool pit_on = false;
    bool pit_active = false; // computed for this request (false: asked for, but not computed; see pit_note)
    std::string pit_note; // what distribution the values refer to, or why the request's sampler chain could not be replayed
    std::vector<common_pit_value> pit_log;
    uint64_t pit_rows_full = 0, pit_rows_topk = 0; // which verify rows the values came from
    bool     pit_mb_on = false;                    // mode-biased acceptance requested for this slot
    uint64_t pit_pq_pos = 0, pit_pq_mb_kept = 0, pit_pq_extra = 0; // the sampler's direct p/q counters
    json pit_to_json() const;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    size_t first_cut_call = std::string::npos; // the tool calls from here on are cut off, see common_chat_session

    // Streaming state copied from task_result_state: the blocks, and how many of them earlier chunks opened
    server_stream_blocks blocks;
    size_t               n_blocks_open = 0;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs);
        keepthink_attach(); // [KEEPTHINK]

        first_cut_call = state.chat_session.first_cut_call();

        n_blocks_open = state.blocks.count;
        state.blocks.add(oaicompat_msg_diffs, oaicompat_msg, res_type == TASK_RESPONSE_TYPE_OAI_RESP);
        blocks = state.blocks;

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    // the reason to end when nothing cut the reply: a client may run the calls only when all of them are whole
    bool ends_in_tool_calls() const {
        return stop != STOP_TYPE_LOOP && !oaicompat_msg.tool_calls.empty() && first_cut_call == std::string::npos;
    }

    void keepthink_attach() const; // [KEEPTHINK] hand the parsed reply to the reasoning store

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    common_chat_input content;
    llama_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    bool audio_commit_drained = false; // realtime: non-final commit has fully decoded
    completion_token_output prob_output;
    server_slot_stats stats;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state: the blocks, and how many of them earlier chunks opened
    server_stream_blocks blocks;
    size_t               n_blocks_open = 0;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

// one event of a realtime conversation: text and audio of the response being generated, or its end
struct server_task_result_realtime : server_task_result {
    common_chat_input  content;             // the text with its token
    std::vector<float> audio;               // PCM F32 at the sample rate of mtmd_gen_audio_get_info()
    bool               response_done = false;
    bool               cancelled     = false;
    int32_t            n_decoded     = 0;

    virtual bool is_stop() override {
        return false; // the session ends when the client leaves, the task is cancelled then
    }

    virtual json to_json() override;
};

struct server_task_result_tts : server_task_result {
    std::string audio; // raw bytes for this chunk (WAV or PCM, per request's out_type)
    int32_t     sample_rate = 0;
    bool        final = false; // true for the last chunk of a request

    virtual bool is_stop() override { return final; }

    virtual json to_json() override;
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_decision : server_task_result {
    std::vector<float> scores; // one raw model output per option

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    server_metrics metrics;

    // prompt-cache disk tier free-space guard (only rendered when the disk tier is on)
    bool     disk_enabled          = false;
    bool     disk_guard_active     = false;
    uint64_t disk_guard_skips      = 0;
    uint64_t disk_guard_skip_bytes = 0;
    double   disk_free_bytes       = -1.0;
    double   disk_floor_bytes      = -1.0;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

struct server_prompt {
    server_tokens tokens;

    // Slots own their checkpoint lists; cloned checkpoints share their target and draft payloads.
    std::list<common_prompt_checkpoint> checkpoints;

    // scale of each --lora adapter when this KV state was computed
    std::vector<float> lora_scales;

    // loop pass count active when this KV state was computed (0 = default / unset)
    int32_t loop_passes = 0;

    // the draft model failed on this text: the draft context does not have it (never set in a cache entry)
    bool draft_lost = false;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        lora_scales.clear();
        loop_passes = 0;
        draft_lost  = false;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora_scales,
            loop_passes,
            draft_lost,
        };
    }
};

struct common_speculative;

struct server_prompt_data {
    std::vector<uint8_t> main;
    std::vector<uint8_t> drft;
    std::vector<uint8_t> spec;

    size_t size() const {
        return main.size() + drft.size() + spec.size();
    }
};

// [RADIX] a number no other cache entry of this process has: the key of an entry in the token-prefix index
inline uint64_t server_prompt_cache_state_uid() {
    static std::atomic<uint64_t> next { 0 };
    return ++next;
}

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;
    uint64_t uid = server_prompt_cache_state_uid();
    // fork (ELASTICMEM): original conversation KV age (us) and prior prompt length carried across RAM cache save/restore
    int64_t t_kv_nonempty_us = 0;
    int32_t n_prompt_prev    = 0;
    llama_pos cut_min        = -1; // [CHATWIN] the restored state can be cut at any position from here on without a checkpoint; -1 = not known

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt.size();
        }

        return res;
    }
};

// [CKPLAN] Adaptive divergence-point checkpoint hint helpers (GH #143).
// Snap a divergence hint down to the ubatch boundary <= hint relative to plan_base.
// Returns -1 when hint is invalid, <= plan_base, snaps <= plan_base, snaps >= n_task,
// or on a cold read (plan_base == 0) snaps below n_ubatch.
inline int64_t server_ckpt_plan_div_target(int64_t plan_base, int64_t n_task, int32_t n_ubatch, int64_t hint) {
    if (hint <= 0 || n_ubatch <= 0 || n_task <= 0) {
        return -1;
    }
    const int64_t base = std::max<int64_t>(0, plan_base);
    if (hint <= base) {
        return -1;
    }
    const int64_t snapped = base + ((hint - base) / n_ubatch) * n_ubatch;
    if (snapped <= base || snapped >= n_task) {
        return -1;
    }
    if (base == 0 && snapped < n_ubatch) {
        return -1;
    }
    return snapped;
}

// Returns true when an incoming prompt shares a substantial prefix (>= max(2048, n_ubatch))
// with the slot's previous prompt yet had to restart below the snapped ubatch boundary <= common_prefix.
inline bool server_ckpt_div_should_hint(int64_t common_prefix, int64_t resumed_at, int64_t n_task, int32_t n_ubatch) {
    const int64_t min_prefix = std::max<int64_t>(2048, (int64_t) std::max<int32_t>(0, n_ubatch));
    if (common_prefix < min_prefix || resumed_at >= common_prefix) {
        return false;
    }
    return server_ckpt_plan_div_target(std::max<int64_t>(0, resumed_at), n_task, n_ubatch, common_prefix) > 0;
}

// Insert one pinned divergence-point target (pos, div_kind) into `targets` unless a target
// already exists at that position or server_ckpt_plan_div_target returns -1.
// Returns the inserted position, or -1 if skipped.
inline int64_t server_ckpt_plan_insert_div_target(
        std::vector<std::pair<int64_t, int>> & targets,
        int64_t plan_base, int64_t n_task, int32_t n_ubatch, int64_t hint, int div_kind = 5) {
    const int64_t pos = server_ckpt_plan_div_target(plan_base, n_task, n_ubatch, hint);
    if (pos < 0) {
        return -1;
    }
    for (const auto & t : targets) {
        if (t.first == pos) {
            return -1;
        }
    }
    targets.emplace_back(pos, div_kind);
    return pos;
}

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    static void configure(std::unique_ptr<server_prompt_cache> & cache, int32_t limit_mib, size_t n_ctx, bool fit_ram);

    bool fit_ram = false;
    bool   evict_value   = false; // --cache-evict value, see evict_front()
    size_t n_evict_value = 0;     // entries evicted by value so far
    // BC-65 LLAMA_SERVER_CACHE_EVICT_PENDING=1 (default off; only with evict_value): while pending_tokens is set (the save
    // right before a load), the RAM entry load() would restore for those tokens over pending_base (the slot's prompt) is
    // protected from value eviction, as the newest entry is
    bool evict_pending = false;
    const server_tokens * pending_tokens = nullptr;
    const server_tokens * pending_base   = nullptr;
    // W-REC-4 F3: while a save or a load makes room (alloc(), reserve_ram()), protect the newest entry in the list
    // (the previous save) from value eviction, as commit 63d19dc4e intended (default true).
    // LLAMA_SERVER_CACHE_EVICT_PROTECT_BACK=0 (only with evict_value): no protection there, so the previous save
    // competes on value; update() always protects the entry a save just pushed.
    bool evict_protect_back_room = true;
    // which entry the "prompt cache drops" log line names: in value mode "entry picked by value" only when at
    // least two unprotected entries competed (pick_idx >= 0), else the pick was forced
    const char * evict_label(int64_t pick_idx) const {
        if (!evict_value || states.size() <= 1) {
            return "oldest entry";
        }
        return pick_idx >= 0 ? "entry picked by value" : "only unprotected entry";
    }
    std::function<uint64_t()> available_ram;
    // 08:#9 entry admission (LLAMA_SERVER_ENTRY_ADMISSION=1; unset = off): load() restores only the RAM / staged / disk
    // entries this returns ok for, checked before any context is mutated (a disk entry after its read; a refused disk
    // entry falls back to the best RAM / staged pick and is not read again); prompt_save asks it before alloc().
    // Arguments: the entry's prompt, its target / draft state bytes, whether it holds a speculative blob.
    std::function<pc_admit::reason(const server_prompt & prompt, uint64_t bytes_tgt, uint64_t bytes_dft, bool spec_blob,
            int32_t id_slot, common_speculative * spec)> admit;
    size_t n_admit_refused = 0;
    std::unordered_set<std::string> admit_refused_disk; // disk entry files refused once
    bool reserve_ram(size_t extra, size_t held = 0); // held: bytes of `extra` that are allocated already
    size_t disk_read_budget() const;
    size_t live_ram_budget(size_t freed = 0) const; // freed: bytes given back since free RAM was read

    // LLAMA_CACHE_RAM_FOLLOW=1 (default off), only with the automatic --cache-ram size: see server-prompt-cache-ram.h
    bool     ram_follow  = false;
    size_t   limit_base  = 0;          // the size chosen at the start
    size_t   limit_most  = SIZE_MAX;   // set when an allocation failed: the limit stays under it
    bool     ram_short   = false;      // entries are being dropped because free RAM is short
    uint64_t ram_floor   = 5ull << 30; // host memory that stays free
    size_t   full_tokens = 0;          // tokens of one full slot more than there are slots
    double   token_bytes = 0.0;        // bytes a token takes in the entry that was cheapest per token so far, 0 = none yet
    int64_t  t_ram_check = 0;
    uint64_t ram_available() const;
    void     ram_follow_limit();
    void     ram_give_back(int64_t now_us); // free RAM under the floor: drop entries; looks at most once a second

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // disk tier: RAM evictions are spilled here and consulted on a RAM miss (see server-prompt-cache-disk.h)
    server_prompt_disk_tier disk;

    // --cache-disk-async / --no-cache-disk-async (default on when disk tier is enabled; LLAMA_CACHE_DISK_ASYNC=0/1 overrides):
    // background spill writer over `disk`. Declared after `disk` so it is destroyed (thread joined, queued writes finished) first.
    std::unique_ptr<server_prompt_disk_async> disk_async;

    // --cache-ram-checkpoints: context checkpoints a RAM entry keeps, the newest ram_ckpt_keep plus one each time
    // the distance from the end doubles (server_prompt_keep_checkpoints); 0 = all. The slot keeps its full list.
    size_t ram_ckpt_keep          = 0;
    size_t n_ram_ckpt_dropped     = 0; // checkpoints not stored in RAM entries
    size_t bytes_ram_ckpt_dropped = 0;

    // GH #143: partial-prefix resume guard for hybrid/recurrent/SWA models whose live KV cannot be cut arbitrarily.
    // Configured once at model load; when require_ckpt_on_cut is true, load() skips RAM/staged/disk entries whose
    // common prefix would discard the entire restored state and fall back to token 0.
    bool    require_ckpt_on_cut = false;
    int32_t live_cut_max        = 0;
    int32_t n_swa_window        = 0;
    bool    ckpt_needs_dft      = false;

    // [#187] state buffers of restored entries, kept for the next save. A fresh multi-GiB buffer costs
    // ~0.4-0.5 s/GiB in first-touch page faults (1.4 s of the 1.7 s save of a 100K tq5_0/turbo4 state);
    // a recycled one only costs the D2H copy. Counted against limit_size, dropped first under pressure.
    std::vector<std::vector<uint8_t>> spare;
    size_t spare_max_n = 4;

    size_t spare_size() const;

    // [#187] a buffer of `n` bytes for a new state: the smallest spare that holds it, else a fresh one
    // reserved with 1/8 headroom so the same conversation's next, slightly longer save fits it again
    std::vector<uint8_t> take_buffer(size_t n);

    // [#187] keep a released state buffer for reuse (no-op for small ones)
    void recycle(std::vector<uint8_t> & buf);

    // [#187] free spares until size() + spare_size() + extra fits limit_size
    void trim_spare(size_t extra);

    // a prompt too large for the RAM budget is staged here and spilled straight to disk on the next update()
    server_prompt_cache_state staging;
    bool                      staging_pending = false;

    // open the disk tier; on failure the cache stays RAM-only and `err` says why
    bool disk_open(const std::string & dir, const std::string & key, size_t limit_bytes, std::string & err, bool async_enabled = true);

    bool disk_enabled() const { return disk.enabled(); }

    size_t size() const;

    // [XFER] what size() counts for these checkpoints when they sit in an entry: capacity + list node under fit_ram,
    // else size(). A slot that copied checkpoints sizes its reservation with this, so both use one rule.
    size_t checkpoints_ram(const std::list<common_prompt_checkpoint> & list) const;

    size_t n_tokens() const;

    // [#187] hand_over: the entry takes these checkpoints by move instead of copying them (the caller is about to
    // replace or cut its prompt); see server_slot::prompt_reclaim_checkpoints for the way back
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft,
            std::list<common_prompt_checkpoint> * hand_over = nullptr, std::vector<uint8_t> state_data_spec = {},
            std::vector<uint8_t> * filled = nullptr); // filled: the target and draft bytes, already written (taken by move)

    // [#187] true while `state` is a RAM entry of this cache (not loaded, evicted or staged)
    bool holds(const server_prompt_cache_state * state) const;

    // n_ctx_max > 0 (--slot-ctx): entries with more tokens than the slot's cap are never loaded
    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, common_speculative * spec = nullptr, int32_t n_ctx_max = 0,
            int64_t * t_kv_nonempty_us = nullptr, int32_t * n_prompt_prev = nullptr, int32_t required_loop_passes = 0,
            const std::function<void(size_t)> * make_room = nullptr);
    // RESTORE-ORDER: make_room (optional) runs right before a RAM entry is restored, with that entry's token count, so the
    // caller can free KV cells first; the picked entry is held out of `states` meanwhile (no eviction can take it).
    // Staged and disk picks do not call it.

    void update();

    // [RADIX] LLAMA_CACHE_RADIX=1 (default off): token-prefix index of the text-only RAM entries, keyed by entry uid.
    // radix_lcp brings the index in line with `states` (new entries in, gone entries out) and returns the common
    // prefix length of every indexed entry with `tokens` from one walk of the tree. Entries with media are not
    // indexed: the caller compares those as before.
    server_prefix_radix radix;
    uint64_t            n_radix_lookups = 0;
    std::unordered_map<uint64_t, size_t> radix_lcp(const server_tokens & tokens);

    // [RADIX] LLAMA_CACHE_RADIX_SHARE=1 (default off). share_pick: the text-only RAM entry that lets a slot resume
    // deepest into `tokens_new`, when that beats `have` (what the slot can already reuse) by `min_gain` tokens.
    // `depth` is the resume point: the entry's largest prompt checkpoint inside the common prefix (`ckpt`), or the
    // common prefix itself when `cut_anywhere` (then `ckpt` stays null). nullptr = no such entry.
    // share_restore: write a copy of that entry's state into the slot's sequence. The entry keeps its bytes and
    // moves to the young end of the list (evicted last).
    const server_prompt_cache_state * share_pick(const server_tokens & tokens_new, size_t have, size_t min_gain, bool cut_anywhere,
            bool need_dft, int32_t n_ctx_max, const common_prompt_checkpoint *& ckpt, size_t & depth,
            int32_t required_loop_passes = 0);
    // pos_end > 0 [RADIX-PFX]: only the attention cells at positions < pos_end are placed (see llama_state_seq_set_data_upto)
    bool share_restore(const server_prompt_cache_state * entry, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
            common_speculative * spec = nullptr, llama_pos pos_end = 0);

    // write every RAM entry (and the staging area) to the disk tier, oldest first; used at shutdown and
    // before sleeping so that a restarted server finds them. The RAM entries are kept.
    void flush_to_disk();

private:
    // move a RAM entry's state into the slot's contexts; clears the entry's data on success
    // keep [RADIX]: the entry keeps its buffers (a shared entry is restored again later)
    bool restore(server_prompt_cache_state & state, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, common_speculative * spec = nullptr,
            bool keep = false, llama_pos pos_end = 0);

    // pick the entry to evict (states.begin() in lru mode; least value per byte when evict_value && states.size() > 1)
    std::list<server_prompt_cache_state>::iterator pick_evict(int64_t * pick_idx = nullptr, double * pick_score = nullptr,
                                                              bool protect_back = true);

    // drop a picked RAM entry, spilling it to disk first when the disk tier is enabled
    void evict_entry(std::list<server_prompt_cache_state>::iterator it, int64_t pick_idx, double pick_score, const char * reason);

    // drop the oldest RAM entry, spilling it to disk first when the disk tier is enabled
    // with evict_value (--cache-evict value): the entry with the least prompt work saved per resident byte instead
    void evict_front(const char * reason = "to make room for another chat");

    bool disk_spill(const server_prompt_cache_state & state);
    // false = this entry is not to be spilled; else ram_budget is what the writer may use, and token_bytes the size of its tokens
    bool disk_spill_ok(const server_prompt_cache_state & state, size_t & ram_budget);
    // an entry that is about to leave RAM: with the async writer its buffers are moved into the queue
    bool disk_spill_evicted(server_prompt_cache_state & state);
};

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};
