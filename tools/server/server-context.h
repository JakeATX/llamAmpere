#pragma once

#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-loop-guard.h"

#include "json.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <set>

struct server_context_impl; // private implementation
struct server_task;

using server_slot_state_callback_t = std::function<void(
        int /* replica_id */,
        int /* local_id_slot */,
        bool /* is_processing */,
        const llama_tokens * /* prompt_tokens */,
        int64_t /* t_last_used */)>;

using server_ram_cache_callback_t = std::function<void(
        int /* replica_id */,
        const llama_tokens & /* prompt_tokens */)>;

using server_slot_contexts_callback_t = std::function<void(
        int /* replica_id */,
        const std::vector<int32_t> & /* slot_n_ctx */)>;

struct server_replica_lease {
    int replica_id = -1;
    virtual ~server_replica_lease() = default;
    virtual void release() = 0;
};

struct server_replica_router {
    virtual ~server_replica_router() = default;

    virtual int size() const = 0;
    virtual int total_slots() const = 0;

    virtual std::unique_ptr<server_replica_lease> acquire_for_prompt(
            const llama_tokens & prompt_tokens,
            int global_id_slot,
            int required_slots,
            const std::string & cmpl_id,
            int & out_replica_id,
            int & out_local_id_slot) = 0;

    virtual std::unique_ptr<server_replica_lease> acquire_least_loaded(int & out_replica_id) = 0;

    virtual bool resolve_global_slot(int global_id_slot, int & out_replica_id, int & out_local_id_slot) const = 0;

    virtual int lookup_cmpl_replica(const std::string & cmpl_id) const = 0;
    virtual void forget_cmpl(const std::string & cmpl_id) = 0;

    virtual struct server_context & replica(int replica_id) = 0;

    virtual json collect_slots(const std::function<bool()> & should_stop, int & out_n_idle) = 0;
    virtual server_task_result_metrics collect_metrics(const std::function<bool()> & should_stop, bool & out_ok) = 0;
    virtual json set_lora_all(const std::map<int, float> & lora, const std::function<bool()> & should_stop, json & out_error) = 0;
    virtual void post_warm_task(int global_id_slot, server_task && task) = 0;
};

struct server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    std::vector<std::string> model_output_modalities; // output modalities for GET /models
    bool has_mtmd;
    bool has_inp_image;
    bool has_inp_audio;
    bool has_inp_video;
    bool has_cap_chat;
    bool has_cap_tts;
    bool has_audio_stream; // realtime transcription, see mtmd_support_audio_stream()
    std::vector<std::string> tts_voices; // predefined voices of the audio generation model
    json json_ui_settings;
    int slot_n_ctx;
    int slot_n_ctx_min;                  // --slot-ctx: the smallest slot cap (slot_n_ctx when unset)
    std::vector<int> slot_n_ctx_list;    // --slot-ctx: every slot's cap; empty when unset
    enum llama_pooling_type pooling_type;

    // chat params
    server_chat_params & chat_params;
    json chat_template_caps;

    // tokens
    std::string bos_token_str;
    std::string eos_token_str;
    llama_token fim_pre_token;
    llama_token fim_sub_token;
    llama_token fim_mid_token;
    llama_token fim_pad_token;
    llama_token fim_rep_token;
    llama_token fim_sep_token;

    // sampling
    std::vector<llama_logit_bias> logit_bias_eog;

    // model meta
    enum llama_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
    std::string model_ftype;

    // dynamic loop-adapter pass count bounds (1 when no scalable loop adapter is loaded)
    int32_t loop_passes_min     = 1;
    int32_t loop_passes_default = 1;
    int32_t loop_passes_max     = 1;
};

using server_state_callback_t = std::function<void(server_state, json /* payload */)>;

struct server_context {
    std::unique_ptr<server_context_impl> impl;

    server_context();
    ~server_context();

    // load the model and initialize llama_context
    // returns true on success
    bool load_model(common_params & params);

    // this function will block main thread until termination
    void start_loop();

    // terminate main loop (will unblock start_loop)
    void terminate();

    // get the underlaying llama_context, can return nullptr if sleeping
    // not thread-safe, should only be used from the main thread
    llama_context * get_llama_context() const;

    // get a new response reader, used by CLI application
    server_response_reader get_response_reader();

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    server_context_meta get_meta() const;

    // note: must be set before load_model() is called
    void set_state_callback(server_state_callback_t callback);

    // multi-replica hooks (replica_id = -1 disables offset/callbacks in single-instance mode)
    void set_replica_info(int replica_id, int slot_id_offset);
    void set_slot_state_callback(server_slot_state_callback_t callback);
    void set_slot_contexts_callback(server_slot_contexts_callback_t callback);
    void set_ram_cache_callback(server_ram_cache_callback_t callback);

    int get_replica_id() const;
    int get_slot_id_offset() const;

    server_queue & get_queue_tasks();
    server_response & get_queue_results();

    const llama_vocab * get_vocab() const;
    mtmd_context * get_mtmd_context() const;
    const mtmd_helper_init_opt & get_init_opt() const;
    const common_params & get_params() const;
    std::vector<int32_t> get_slot_contexts() const;
    bool has_cap_chat() const;
    bool has_cap_tts() const;
    server_metrics get_metrics() const;
    void reset_metrics_bucket();
};


// forward declarations
struct server_res_generator;
struct server_warm_worker;

struct server_routes {
    server_routes(const common_params & params, server_context & ctx_server, server_replica_router * replica_router = nullptr);

    void init_routes();

    // note: this is not thread-safe and can only when ctx_http.is_ready is false
    void update_meta(const server_context & ctx_server) {
        this->meta = std::make_unique<server_context_meta>(ctx_server.get_meta());
    }
    void update_meta_multi(const server_context & primary, const std::vector<int32_t> & all_slot_ctxs);

    // handlers using lambda function, so that they can capture `this` without `std::bind`
    // they won't be called until ctx_http.is_ready is set to true
    server_http_context::handler_t get_health;
    server_http_context::handler_t get_metrics;
    server_http_context::handler_t get_experts;
    server_http_context::handler_t get_slots;
    server_http_context::handler_t post_slots;
    server_http_context::handler_t get_props;
    server_http_context::handler_t post_props;
    server_http_context::handler_t post_infill;
    server_http_context::handler_t post_completions;
    server_http_context::handler_t post_completions_oai;
    server_http_context::handler_t post_chat_completions;
    server_http_context::handler_t post_chat_completions_tok;
    server_http_context::handler_t post_control;
    server_http_context::handler_t post_responses_oai;
    server_http_context::handler_t post_responses_tok_oai;
    server_http_context::handler_t post_transcriptions_oai;
    server_http_context::ws_handler_t ws_realtime;
    server_http_context::handler_t post_anthropic_messages;
    server_http_context::handler_t post_anthropic_count_tokens;
    server_http_context::handler_t post_apply_template;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_tokenize;
    server_http_context::handler_t post_detokenize;
    server_http_context::handler_t post_embeddings;
    server_http_context::handler_t post_embeddings_oai;
    server_http_context::handler_t post_rerank;
    server_http_context::handler_t post_tts;
    server_http_context::handler_t post_speech_oai;
    server_http_context::handler_t post_systemone;
    server_http_context::handler_t get_lora_adapters;
    server_http_context::handler_t post_lora_adapters;

    // to be used in router mode
    json get_model_info() const;

private:
    std::unique_ptr<server_res_generator> handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            std::shared_ptr<const json> warm_src = nullptr,
            const common_chat_session & chat_session = {},
            std::shared_ptr<const agent_loop::report> agent_loop_rep = nullptr);
    std::unique_ptr<server_res_generator> handle_slots_save(const server_http_req & req, int id_slot, int replica_id = -1);
    std::unique_ptr<server_res_generator> handle_slots_restore(const server_http_req & req, int id_slot, int replica_id = -1);
    std::unique_ptr<server_res_generator> handle_slots_erase(const server_http_req &, int id_slot, int replica_id = -1);
    std::unique_ptr<server_res_generator> handle_embeddings_impl(const server_http_req & req, task_response_type res_type);
    std::unique_ptr<server_res_generator> handle_rerank_impl(const server_http_req & req);
    std::unique_ptr<server_res_generator> handle_tts_impl(const server_http_req & req, json body);
    std::unique_ptr<server_res_generator> handle_count_tokens(const server_http_req & req, task_response_type res_type);

    // using unique_ptr to allow late initialization of const
    std::unique_ptr<const server_context_meta> meta;

    const common_params & params;
    server_context_impl & ctx_server;
    server_replica_router * replica_router = nullptr;

    server_queue & queue_tasks;
    server_response & queue_results;
    std::unique_ptr<server_res_generator> create_response(bool bypass_sleep = false);
    std::unique_ptr<server_res_generator> create_response_for(
            int replica_id,
            std::unique_ptr<server_replica_lease> lease = nullptr,
            bool bypass_sleep = false);
    std::unique_ptr<server_res_generator> create_response_least_loaded(
            int & out_replica_id,
            bool bypass_sleep = false);

    // cached responses, to be used during sleep
    std::mutex     mutex_cache;
    json           cached_models  = nullptr;
    json           cached_props   = nullptr;
    server_metrics cached_metrics;
    // set when a scrape during sleep already reported the throughput buckets
    bool           should_reset_buckets = false;
    // call right before sleep to update the cached responses
    void update_cached_responses(bool is_sleeping);

    // --warm-prefill: renders the next turn's known prefix off the request path and posts it
    std::shared_ptr<server_warm_worker> warm_worker;
    std::shared_ptr<const json> warm_source(const json & body) const;
    void warm_build_and_post(const json & body, const json & reply, int id_slot, int id_task);
};
