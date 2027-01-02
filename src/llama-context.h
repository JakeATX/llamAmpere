#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-spec-dev-accept.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mtp-vocab.h"
#include "llama-moe-cache.h"
#include "llama-moe-ram-tier.h"
#include "llama-kv-moe-lend.h"
#include "llama-moe-og-exact.h"
#include "llama-peer-experts.h"
#include "llama-d1.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"
#include "ggml-mtp-draft-ahead.h"

#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;
class llama_ink_stream;
class llama_ink_headloan;
class llama_b1;
class llama_moe_dual_prefill;
class llama_ple_prefetch;
struct llama_ple_hinter;
struct llama_moe_output;
class llama_kv_cache;
class llama_vram_ledger;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
class  llama_memory_recurrent;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve(bool suspend_prompt_cache = false);
    void sched_setup(bool configure_moe, int moe_cache_mode, bool borrow_experts, const char * caller); // PPRETRY-PARITY
    bool pp_retry_forced = false; // PPRETRY-PARITY: LLAMA_PPRETRY_FORCE already used on this context
    // fork (MOEOOM): the first reserve of the constructor; with an automatic MoE cache that leaves no room for the
    // prompt compute buffer it shrinks the cache to what the measured buffer allows and reserves again
    void sched_reserve_boot();
    // fork (MOEOOM): the pp reserve failed with a MoE cache: measure the buffer; throws llama_moe_boot_oom while armed
    // (an automatic cache the boot retry can shrink), else logs why an explicit cache cannot fit
    void moe_boot_reserve_failed(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool preserve_cache);
    void detach_compute_borrower(bool stream_only = false);

    // release the backend scheduler and hand its compute buffers back to the
    // backend allocator; the next encode()/decode() re-reserves them
    void sched_release();
    bool sched_release_stream(ggml_backend_dev_t dev);
    bool sched_mark_stream_reserve();
    bool cuda_graph_reset_scoped(ggml_backend_t backend, bool stream_only);
    size_t cuda_pool_trim_scoped(ggml_backend_t backend, bool stream_only);
    void set_vram_reclaim(llama_vram_reclaim_cb cb, void * user_data); // fork (VISROT)
    llama_vram_borrow_result vram_borrow_begin(ggml_backend_dev_t dev, size_t need_bytes, size_t margin_bytes);
    size_t vram_borrow_end(uint64_t token);
    void vram_borrow_try_restore();

    void synchronize();
    // [EXACTHEAD] reader sync (llama_get_logits_ith, llama_get_sampler_output_ith, llama_get_sampled_*_ith): the GPU
    // and host work as synchronize(), but async d1 rows (LLAMA_D1_FUSED=1) are not drained here: the per-row wait is
    // d1->on_read_row(). Writers and full-buffer readers keep synchronize(). Same as synchronize() when no rows are async.
    void synchronize_read();
    bool og_active() const; // fork (NANODEF): a ONEGRAPH cache is live in this context
    bool moe_stream_on() const; // fork (MOESTREAM): the prompt expert streamer exists
    void og_check_result(); // fork (ONEGRAPH): abort if a lookup of the synchronized work timed out (no-op without ONEGRAPH)
    void synchronize_impl(bool drain_d1);

    // [#250] PARSAMPLE: set by llama_synchronize_hold after a full synchronize; synchronize() is a no-op while it is set
    std::atomic<bool> sync_held{false};
    ggml_backend_t sj_kvarn_backend(ggml_backend_buffer_t buffer) const;
    bool maintain_sj_kvarn();
    bool b1_seal_sj_kvarn(int32_t il0, int32_t il1); // [B1] seal the current ubatch's groups in layers [il0, il1) only
    int32_t compress_sj_kvarn_idle(llama_seq_id seq_id, llama_pos accepted_end, llama_pos keep_from = -1);


    LLAMA_API const llama_model   & get_model()   const;
    LLAMA_API const llama_cparams & get_cparams() const;
    bool is_graph_reuse_disabled() const { return graph_reuse_disable; }

    LLAMA_API ggml_backend_sched_t get_sched() const;
    LLAMA_API size_t moe_cache_allocated_bytes() const;
    ggml_backend_sched_t get_tree_commit_sched(size_t min_nodes);
    LLAMA_API int b1_status() const;
    bool prompt_small_card() const { return small_prompt_card; }

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;
    bool is_gdn_replay() const;
    // [FOLDAHEAD] see llama_gdn_fold_ahead / llama_gdn_fold_wait
    int32_t gdn_fold_ahead(const llama_seq_id * seqs, int32_t n_seqs);
    void    gdn_fold_wait();
    void    gdn_fold_log_counts() const;

    bool set_cal_layer_slice(int32_t mode, int32_t layer_idx, float * h_out_buf, size_t h_out_cap_floats, int32_t * out_rows_written);
    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;
    LLAMA_API const llama_sj_kvarn_config * get_sj_kvarn() const;

    // return the *effective* K/V cache tensor types currently in use by the memory object.
    // this can differ from what was requested via llama_context_params.type_k/type_v because
    // some memory implementations silently rewrite the requested type (e.g. TurboQuant
    // auto-asymmetric upgrades K to q8_0 for high-GQA-ratio models - see llama_kv_cache ctor).
    // returns GGML_TYPE_COUNT if the memory object has no single meaningful K/V type
    // (e.g. pure recurrent memory, or a composite cache like DSV4 whose sub-caches can
    // legitimately hold different types).
    enum ggml_type get_kv_type_k() const;
    enum ggml_type get_kv_type_v() const;

    // return true if the memory was updated
    bool memory_update(bool optimize, bool * success = nullptr, bool allow_noreserve = true);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);
    void    apply_loopcd_ith(int32_t i, bool is_thinking);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);
    void set_mtp_confidence(bool enabled);
    float get_mtp_confidence(int32_t i);
    bool copy_embeddings_nextn(float * dst, int32_t first, int32_t count);
    bool release_embeddings_nextn(int32_t first, int32_t count);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_layer_inp_dev_for_dev(ggml_backend_dev_t dev) const;
    // tokens and largest ubatch of the last decode call
    int32_t       last_call_tokens = 0;
    int32_t       last_call_ubatch = 0;
    int32_t       get_layer_inp_dev_rows() const { return layer_inp_dev ? (int32_t) layer_inp_dev->ne[1] : 0; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }
    ggml_backend_dev_t get_h_nextn_dev_dev() const { return h_nextn_dev_dev; }
    int64_t       get_h_nextn_dev_rows() const { return h_nextn_dev ? h_nextn_dev->ne[1] : 0; }
    int64_t       get_h_nextn_dev_batch_cap() const {
        return h_nextn_dev_batch_cap > 0 ? std::min<int64_t>(cparams.n_batch, h_nextn_dev_batch_cap) : (int64_t) cparams.n_batch;
    }
    bool          get_h_nextn_dev_last_valid() const { return h_nextn_dev != nullptr && h_nextn_dev_last_written; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);
    float         get_sampled_pick_ith (int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    llama_sampler_output get_sampler_output_ith(int32_t idx);

    // [V082-TOOLSAMP] On-demand single-row GPU grammar-masked top-K/argmax directly on last GPU logits
    bool sample_row_masked_gpu(
                     int32_t   idx,
              const uint32_t * bitmask,
                     int32_t   n_words,
        const llama_logit_bias * biases,
                      size_t   n_biases,
               const int32_t * pen_ids,
               const int32_t * pen_counts,
                     int32_t   n_pen,
                       float   pen_repeat,
                       float   pen_freq,
                       float   pen_present,
                     int32_t   top_k,
                 llama_token * out_ids,
                       float * out_logits,
                     int32_t * out_count);

    // [V082-TOOLSAMP] On-demand single-row raw logits D2H fallback
    bool get_logits_row_on_demand(int32_t idx, float * dst, int32_t n_vocab);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);
    void set_decode_phase(enum llama_decode_phase phase);

    void    reserve_again() { sched_need_reserve = true; } // after a step that failed: its buffers may be gone
    void    test_fail_nth(int32_t n, bool by_throw) { test_fail_n = n; test_fail_throw = by_throw; }
    int32_t test_fail_left() const { return test_fail_n; }
    // PP-1: generation phase with the expert cache refill on a helper thread (LLAMA_PP_OVERLAP=1)
    void set_decode_phase_async(enum llama_decode_phase phase);
    bool prompt_warm_join();
    bool take_target_refill_failed();
    bool prompt_warm_running() const { return pp_warm_thread.joinable(); }
    LLAMA_API size_t moe_cache_bytes() const;
    bool moe_cache_xbyte_row_stats(uint64_t * misses, uint64_t * bytes, uint64_t * lookups, int32_t n_rows) const; // [XBYTE]
    void set_next_decode_phase(enum llama_decode_phase phase);
    // fork PPLAN: one-shot count of the prompt rows that follow the next decode() in later calls (llama_set_next_prompt_rows)
    void set_next_prompt_rows(int32_t n_rows_after);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    int32_t set_loop_passes(int32_t n_passes);
    int32_t get_loop_passes() const;
    void set_embeddings_nextn(bool value, bool masked);
    // a drafter context that leaves media rows out: accept a forward position jump at a batch start
    void set_pos_jump_ok(bool ok);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    void set_embeddings_layer_inp_hc_mean(bool value);
    bool get_embeddings_layer_inp_hc_mean() const;

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool set_embeddings_nextn_dev_cap(int64_t max_batch_rows);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);
    bool copy_h_nextn_dev(int64_t dst_row, int64_t src_row, int64_t n_rows);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_dspark_walk(int32_t n);
    void set_dspark_ids_out(bool on);
    void set_dspark_sample(int32_t k, float temp, const float * noise, size_t n);
    void set_mtp_chain(bool value);
    void set_mtp_chain_sampling(int32_t top_k, float temp, float top_p, float min_p, const float * u, int32_t n_u); // [#69]
    bool supports_mtp_batch_draft() const;
    int32_t mtp_chain_vocab_limit() const;
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    bool set_adapter_cvec_ex(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   n_dir,
                int32_t   il_start,
                int32_t   il_end,
   enum llama_cvec_mode   mode,
                  float   scale);

    bool set_adapter_cvec_glp(const llama_cvec_glp_params * params);

    void set_adapter_cvec_rows(bool limited, const llama_cvec_row_range * ranges, size_t n_ranges);

    void set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * user_data);
    void set_pre_alloc_callback(llama_pre_alloc_callback cb_pre_alloc, void * user_data);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret,
                              bool   allow_moe_verify = false);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    bool mtp_prefill_init();
    void mtp_prefill_reset(llama_seq_id seq);
    int mtp_prefill_decode(llama_context & target, llama_batch batch, const float * const * carry, uint32_t n_seq);
    void mtp_prefill_capture(ggml_tensor * hidden, const llama_ubatch & ubatch);
    void mtp_prefill_input(llm_graph_input_embd_h & input, const llama_ubatch & ubatch);
    void mtp_prefill_place(llm_graph_result & res);
    // [PREFILLFAST] LLAMA_MTP_B1_HANDOFF=1: per-ubatch device handoff of the target's hidden rows to the helper
    bool mtp_handoff_init();
    void mtp_handoff_capture(ggml_tensor * hidden, const llama_ubatch & ubatch);
    bool mtp_handoff_ready(int32_t first, int32_t count) const;
    bool mtp_handoff_row(float * dst, int32_t row) const;
    void mtp_handoff_release();
    void set_ubatch_rows_callback(void (*cb)(void * user, int32_t first, int32_t count), void * user);
    // fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1: in-graph Qwen4exp MTP prompt K/V pass
    bool mtp_ingraph_can_use(const llama_context & draft) const;
    bool mtp_ingraph_begin(llama_context & draft, llama_seq_id seq_id, llama_pos pos0, int64_t keep_from,
            const float * carry_host, const llama_pos * ckpt_spots, int32_t n_ckpt_spots);
    void mtp_ingraph_end(bool ok, float * carry_out, int32_t * n_skipped_out, int32_t * n_kept_out);
    bool mtp_ingraph_ckpt_carry(int32_t idx, float * carry_out) const;
    bool mtp_ingraph_ubatch_prepare(const llama_ubatch & ubatch, int32_t n_out, bool & applied, llama_pos & pos0);
    void mtp_ingraph_ubatch_commit(const llama_ubatch & ubatch);
    void mtp_ingraph_ubatch_rollback(bool applied, llama_pos pos0);
    // VERIFY-PRESTAGE (llama-verify-prestage.cpp): one-shot hook of the next verify ubatch, run between set_inputs and submit
    bool set_verify_prestage(bool (*cb)(void * user, llama_seq_id seq_id, llama_pos pos0, int32_t n_tokens, llama_token * tokens), void * user);
    void verify_prestage_run(llm_graph_result * res, const llama_ubatch & ubatch);
    bool (*verify_prestage_cb)(void * user, llama_seq_id seq_id, llama_pos pos0, int32_t n_tokens, llama_token * tokens) = nullptr;
    void * verify_prestage_cb_user = nullptr;
    uint64_t n_verify_prestage = 0; // ubatches whose ids the hook replaced
    int mtp_handoff_decode(llama_context & target, llama_batch batch, int32_t first, const float * carry);
    void (*ubatch_rows_cb)(void * user, int32_t first, int32_t count) = nullptr;
    // checked before every ubatch of a decode but the first (ordinary path only); true = stop the decode as aborted
    bool (*ubatch_abort_cb)(void * user) = nullptr;
    void * ubatch_abort_cb_user = nullptr;
    void * ubatch_rows_cb_user = nullptr;
    bool mtp_device_feedback_init();
    int mtp_device_feedback_decode(llama_batch batch, bool use_previous);
    int mtp_device_feedback_decode_ext(const llama_batch_ext & batch);
    void mtp_device_feedback_set_src_row(int32_t src_row);
    void mtp_device_feedback_stats(uint32_t * n_continue, uint32_t * n_small_upload, uint32_t * n_host_extract) const {
        if (n_continue) { *n_continue = mtp_feedback.n_continue; }
        if (n_small_upload) { *n_small_upload = mtp_feedback.n_small_upload; }
        if (n_host_extract) { *n_host_extract = mtp_feedback.n_host_extract; }
    }
    void mtp_device_feedback_capture(ggml_tensor * hidden, const llama_ubatch & ubatch);
    void mtp_device_feedback_input(llm_graph_input_embd_h & input, const llama_ubatch & ubatch);
    bool mtp_pipe_init();
    int  mtp_pipe_decode(llama_batch batch, bool use_previous, bool defer);
    bool mtp_pipe_supply(llama_token token);
    // [RTPORT] early PLE page reads, see llama_ple_hint()
    void ple_hint_add(const llama_token * window, int32_t n_window);
    bool ple_hint_needed() const;
    void mtp_pipe_cancel();
    bool mtp_pipe_step_ok();
    bool mtp_pipe_stats(uint64_t * n_steps, uint64_t * n_deferred, uint64_t * n_cancel) const;
    void mtp_pipe_input(llm_graph_input_embd_h & input);
    void mtp_pipe_publish(uint32_t seq, llama_token token);

    // GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1, default OFF)
    bool mtp_ahead_init(llama_context & target);
    bool mtp_ahead_is_enabled() const { return mtp_ahead.enabled && !mtp_ahead.failed; }
    bool mtp_ahead_arm_verify(llama_seq_id seq_id, llama_pos base_pos, llama_token tok_0,
            const llama_token * draft_ids, int32_t n_draft,
            const ggml_mtp_ahead_pq_input * pq_in = nullptr);
    bool mtp_ahead_launch(llama_context & target, const float * host_carry_h);
    bool mtp_ahead_in_flight() const { return mtp_ahead.in_flight; }
    bool mtp_ahead_try_consume(llama_seq_id seq_id, int32_t actual_accepted, llama_token actual_anchor,
            llama_pos actual_draft_pos, int32_t n_cap, bool single_slot, bool stopped_or_eos,
            bool prefill_interrupted, bool grammar_or_mask_changed, bool vocab_or_sampler_changed,
            int32_t * out_sample_idx);
    void mtp_ahead_discard(int32_t miss_reason);
    void mtp_ahead_invalidate_carry() {
        mtp_ahead.carry_h_valid = false;
        mtp_ahead.carry_h_pos   = -1;
    }
    void mtp_ahead_log_stats(bool force) const;
    bool mtp_ahead_ensure_mask(const llama_memory_context_i * mctx);
    bool mtp_ahead_prep_launch(const llama_memory_context_i * mctx);
    void mtp_ahead_capture_verify(const llm_graph_result * res, const llama_ubatch & ubatch,
            ggml_tensor * t_h_nextn, bool write_h_nextn);

    // [SPLITOVL] LLAMA_SPLIT_OVERLAP=1: overlapped verify windows under -sm layer on 2+ cards (see llama-split-overlap.cpp)
    bool    split_overlap_init();
    int32_t split_overlap_decode(const llama_batch & batch, int32_t slot);
    bool    split_overlap_wait(int32_t slot);
    float * split_overlap_logits_ith(int32_t slot, int32_t i);
    void    split_overlap_swap_outputs();
    bool    split_overlap_set_window(int32_t n_rows);
    bool    split_overlap_wait_row(int32_t i); // true = row i is ready and synchronize() was not needed
    void    split_overlap_record_window(bool ok, int64_t n_rows_end);
    int32_t dspine_pipe_mode() const;

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_get_data_part(llama_seq_id seq_id, uint8_t * dst, size_t size, size_t lo, size_t hi);
    // [CKPTASYNC] LLAMA_CKPT_ASYNC=1: a PARTIAL_ONLY checkpoint whose state is all in device buffers is copied with async
    // D2H copies on the compute stream into pinned staging; the bytes land in dst at the next synchronize() (or state
    // call). 0: not taken (caller falls back to the synchronous copy).
    size_t state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, bool land);
    // land (LLAMA_STATE_SEQ_FLAGS_LAND): a helper thread waits for the copies and fills dst; ckpt_landing names it, 0 = no helper
    void   ckpt_async_finish(); // every copy has landed
    void   ckpt_async_sync();   // every copy without a helper has landed
    uint64_t ckpt_landing = 0;
    ggml_backend_dev_t ckpt_async_gpu() const; // nullptr: such copies are not made
    void   ckpt_async_reserve(llama_seq_id seq_id, llama_state_seq_flags flags);
    static bool ckpt_async_enabled();
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out,
 llama_state_seq_flags   flags = 0);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count,
 llama_state_seq_flags   flags = 0);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();
    void perf_print_gdn_state_dst(const char * fn) const;

    llama_memory_breakdown memory_breakdown() const;
    size_t ub_reserve_pool_bytes() const; // see llama_get_ub_reserve_pool_bytes
    std::map<ggml_backend_buffer_type_t, size_t> kv_tier_unmapped_growth() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs, int32_t n_tokens = 0);

    // re-run the reservation for the rows reserved so far, so that a configuration change
    // (e.g. enabling nextn embeddings) grows the pinned buffers at setup time, not inside a request
    void output_reserve_grow();

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;
    ggml_backend_dev_t layer_inp_reader_dev() const;
    ggml_tensor * resolve_layer_inp_src() const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    // cpu_lite: the graph's CPU part is only light ops over a few rows (llama-host-pipe.h), run it on one thread
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, bool cpu_lite = false);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    bool                        logit_filter_supported() const;
    bool                        set_logit_filter(llama_seq_id seq_id, const llama_logit_filter_config * cfg);
    llama_logit_filter_row_view get_logit_filter_row_ith(int32_t idx);
    // fork SAMPKEEP: see sampler_changed() in llama-context.cpp
    void        sampler_changed();
    std::string sampler_signature() const;
    void        sampler_reserve_check();
    bool        sampler_set_dirty = false;
    std::string sampler_sig_reserved;
    std::vector<std::string> sampler_sigs_measured; // [SAMPSET] every composition a reserve has measured, newest last

    // parse a `llama-mtp-vocab-v1` map and upload it to the head's device (throws on error)
    // the last `n_hot` entries become adaptive slots, see llama_draft_vocab_observe/refresh
    // dry_bytes != nullptr: size the id map + compact head only (no_alloc fit pass of a single-card MTP drafter), no allocation
    void init_draft_vocab(const char * path, int32_t n_hot, size_t * dry_bytes = nullptr);
    // [NANO-SHORTLIST] opt-in LLAMA_NANO_DRAFT_SHORTLIST=<K|file> for nemochonk MTP draft contexts (0 extra weight VRAM)
    void init_nano_draft_shortlist(int32_t n_hot, size_t * dry_bytes = nullptr);
    // low-rank screen of the full draft head (LLAMA_DRAFT_HEAD_PCA=1, DFlash2); keeps the normal head when it does not apply
    void init_draft_head_pca();

    // adaptive draft-vocabulary tail (request granularity, must not race with a graph)
    void    draft_vocab_observe(const llama_token * toks, size_t n);
    int32_t draft_vocab_observe_live(const llama_token * toks, size_t n);
    int32_t draft_vocab_refresh();
    int32_t draft_vocab_reset();
    int32_t draft_vocab_apply(const std::vector<llama_mtp_hot_vocab::replacement> & reps);
    int32_t draft_vocab_write(const std::vector<llama_mtp_hot_vocab::replacement> & reps); // converts every row
    void    draft_vocab_check();
    // [VOCABDEF #134] share of `toks` in the shortlist as it is now (static part + hot slots), -1 without a shortlist
    float   draft_vocab_coverage(const llama_token * toks, size_t n);
    // [VOCABDEF #134] bypass: the draft graphs score the full head until it is cleared; the map, its hot tail and
    // the compact head stay loaded. Returns true when the state changed (the allocated draft graphs are dropped).
    bool    draft_vocab_set_bypass(bool bypass);
    bool    draft_vocab_bypassed()     const { return draft_vocab.bypass; }
    int32_t draft_vocab_n_hot()        const { return draft_vocab.n_hot; }
    size_t  draft_vocab_n_candidates() const { return draft_vocab.hot.cands.size(); }

    // [D0] d1 rescore counters since the previous call; empty without d1
    std::string d1_counters_delta() { return d1 ? d1->summary_delta() : std::string(); }

    // fork (INKCACHEUX): a request finished; per-request cache line and heat save (no-op with the flags unset)
    bool moe_cache_verify(int32_t root, int32_t width, int32_t kept);
    void moe_cache_request_end();

private:
    llm_graph_result * get_gf_res_prev(int slot = -1);
    llm_graph_result * get_gf_res_vg(int slot);
    void vgraph_log_vram(const char * what, int slot, int rows);
    int  vgraph_users_slot(const llama_ubatch & ubatch); // [VGRAPH-USERS]

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);
    static bool sched_copy_mtp_inputs(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // fork PPLAN: before a prompt ubatch whose KV keeps growing, size the compute buffers once for the depth the prompt
    // reaches (this batch + the rows the caller says follow), so the later ubatches allocate without a re-plan
    // (each re-plan waits for the device and re-runs the allocator: ~10-17 ms of idle card per ubatch). Returns true
    // when it sized; the caller checks that the real graph then allocated without a re-plan.
    bool prompt_plan(const llama_ubatch & ubatch, const llama_memory_context_i * mctx, llm_graph_result * res,
            const llm_graph_params & gparams);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    struct kv_stream_phase_arena_owner {
        struct layout {
            size_t kv_bytes = 0;
            size_t compute_offset = 0;
            size_t compute_bytes = 0;
            uint32_t ring_slots = 0;
            uint32_t resident_pages_per_layer = 0;
            std::vector<size_t> backend_sizes;
        };

        void * arena = nullptr;
        void (*free_fn)(void *) = nullptr;
        bool (*set_compute_fn)(void *, size_t, size_t) = nullptr;
        ggml_backend_buffer_type_t (*buffer_type_fn)(void *) = nullptr;
        bool (*graph_reset_fn)(ggml_backend_t) = nullptr;
        ggml_backend_dev_t device = nullptr;
        ggml_backend_buffer_type_t buffer_type = nullptr;
        size_t arena_bytes = 0;
        size_t page_bytes = 0;
        size_t conversion_bytes = 0;
        uint32_t layer_count = 0;
        uint32_t minimum_ring_slots = 8;
        size_t backend_index = SIZE_MAX;
        size_t max_nodes = 0;
        size_t current_kv_bytes = 0;
        size_t current_compute_offset = 0;
        size_t current_compute_bytes = 0;
        uint32_t current_ring_slots = 0;
        bool decode = false;
        bool configured = false;
        layout prefill;
        layout token_generation;

        ~kv_stream_phase_arena_owner() {
            if (arena != nullptr) {
                free_fn(arena);
            }
        }
    };

    bool kv_stream_switch_phase(bool decode, uint32_t active_tokens);

    // Declared before memory and scheduler so their arena leases are released first.
    kv_stream_phase_arena_owner kv_stream_phase_arena;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_cvec_rows cvec_rows;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;

public:
    // TREELITE-b (llama_spec_leaf_set / llama_spec_leaf_end, llama-spec-leaf.cpp): while spec_leaf_skip > 0, a
    // one-sequence ubatch whose last row sits at spec_leaf_pos runs as a leaf ubatch; spec_leaf_hits counts them
    int32_t   spec_leaf_skip = 0;
    llama_pos spec_leaf_pos  = -1;
    int32_t   spec_leaf_hits = 0;

    // self-draft (llama-selfdraft.cpp), adapter == nullptr = off
    struct selfdraft_state {
        const llama_adapter_lora * adapter = nullptr;
        bool                two_pass = false;
        llama_solo_schedule sched;

        // one-pass: the next decode of armed_seq that starts at armed_pos carries the draft rows
        llama_seq_id armed_seq = -1;
        llama_pos    armed_pos = -1;

        llama_solo_layout cur;  // of the running decode, inactive = an ordinary one
        llama_solo_layout last; // of the round whose draft ids are kept, inactive = none
        llama_seq_id      last_seq  = -1;
        bool              last_host = false; // no ids came from the card: they were picked from the logits

        ggml_backend_buffer_ptr ids_buf; // pinned if the device has such a type
        int32_t *               ids = nullptr;
    } selfdraft;

    std::string selfdraft_init(const llama_adapter_lora * adapter, int32_t n_draft_max, bool two_pass);
    void        selfdraft_free();
    bool        selfdraft_takes(const llama_batch_ext & batch) const;
    int         selfdraft_decode(const llama_batch_ext & batch);
    int         selfdraft_run(llama_seq_id seq, const llama_token * tokens, const llama_solo_layout & lay);
    void        selfdraft_read_ids(const ggml_tensor * t);
    int32_t     selfdraft_draft(llama_seq_id seq, llama_token id_last, llama_pos pos0, llama_token * out, int32_t n_max);

    // fork (NANO-EXACT-PF B5/S2/Blocker #5/#6): per-sequence armed verify metadata and submitted/detached owners
    llama_moe_cache * get_moe_cache() const { return moe_cache.get(); }
    bool     moe_verify_collect(const llama_ubatch & ubatch, const llm_graph_result & res);
    uint64_t moe_verify_begin(llama_seq_id seq_id, int32_t n_guaranteed, int32_t n_total);
    uint64_t moe_verify_begin_ex(llama_seq_id seq_id, int32_t n_skip_prefix, int32_t n_guaranteed, int32_t n_total, bool is_replay);
    bool     moe_verify_commit(llama_seq_id seq_id, uint64_t token, int32_t n_accepted_rows);

private:
    bool inkkv_dual_reserve(uint32_t n_tokens, uint32_t n_seqs) const; // graph_reserve sizes a one- and a several-sequence graph
    bool inkkv_dual_reserve_busy = false; // graph_reserve: INKKV v2 one- + several-sequence reserve in progress
    // Declared before moe_cache: ONEGRAPH's destructor synchronizes these backends.
    std::vector<ggml_backend_ptr> backends;
    llama_moe_cache_ptr moe_cache;
    std::unique_ptr<llama_peer_experts> moe_peer; // [PEERX] GGML_PEER_EXPERTS second-card expert tier, or nullptr

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};
    buffer_view<float> mtp_confidence = {nullptr, 0};

    // opt-in LoopCD-Logits reference output buffer (empty when disabled)
    std::vector<float>   logits_ref;
    std::vector<uint8_t> logits_ref_applied;
    void apply_loopcd_row(int64_t j, bool is_thinking);

    // [D1] exact rescore of the coarse head (LLAMA_D1_HEAD); nullptr when off for this context
    std::unique_ptr<llama_d1_ctx> d1;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};
        buffer_view<float>       pick       = {nullptr, 0}; // the logit of `sampled`, 0 = not known

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // [V082-TOOLSAMP] Context-owned GPU logits snapshot for on-demand grammar-masked fallback
    // (allocated lazily ONLY when an attached backend sampler needs full logits for grammar/rbudget fallback)
    struct last_logits_info {
        std::mutex              fb_mtx;
        ggml_context_ptr        snap_ctx;
        ggml_backend_buffer_ptr snap_buf;
        ggml_tensor *           snap_tensor   = nullptr; // [n_vocab, snap_cap_rows] F32 on `snap_backend`
        ggml_backend_t          snap_backend  = nullptr;
        int32_t                 snap_cap_rows = 0;
        std::vector<int32_t>    gpu_row;     // output index j -> row in `snap_tensor` (-1 if not in `snap_tensor`)
        std::vector<uint8_t>    host_copied; // 1 if row j is already present in host `logits.data`

        // Lazily allocated reusable 1-row GPU masked fallback graph (0 VRAM if never triggered)
        ggml_context_ptr     fb_ctx;
        ggml_gallocr_ptr     fb_allocr;
        ggml_backend_t       fb_backend   = nullptr;
        int32_t              fb_n_vocab   = 0;
        int32_t              fb_n_biases  = 0;
        int32_t              fb_cap_pen   = 0;
        int32_t              fb_top_k     = -1;
        ggml_tensor *        fb_row_alias = nullptr;
        ggml_tensor *        fb_bitmask   = nullptr;
        ggml_tensor *        fb_bias_vals = nullptr;
        ggml_tensor *        fb_bias_idxs = nullptr;
        ggml_tensor *        fb_pen_meta  = nullptr;
        ggml_tensor *        fb_pen_base  = nullptr;
        ggml_tensor *        fb_pen_node  = nullptr;
        ggml_tensor *        fb_out_ids   = nullptr;
        ggml_tensor *        fb_out_vals  = nullptr;
        ggml_cgraph *        fb_gf        = nullptr;
    } last_logits;

    // [BLF] Single-sync batched GPU logit filter state (zero sched_need_reserve, ~66 KiB pinned host buffer).
    struct blf_state {
        std::map<llama_seq_id, llama_logit_filter_config> configs;
        ggml_backend_buffer_ptr host_buf;
        void                  * host_ptr        = nullptr;
        ggml_backend_dev_t      host_dev        = nullptr;
        bool                    active_batch    = false;
        int32_t                 out_cap         = 0;
        int32_t                 n_filtered_rows = 0;
        std::vector<int32_t>    row_slot;        // output index j -> slot in host_ptr (-1 if not GPU-filtered)
        bool                    direct_valid    = false;
        ggml_tensor             direct_t        = {};
        ggml_backend_t          direct_backend  = nullptr;
        std::vector<int32_t>    direct_gpu_row;  // output index j -> row in direct_t (-1 if unavailable)
        mutable bool            proc_checked    = false;
        mutable bool         (* enabled_fn)()   = nullptr;
        mutable bool         (* async_fn)(ggml_backend_t, const ggml_tensor *, const ggml_blf_batch_params *, void *) = nullptr;
    } blf;

    // draft-only vocabulary shortlist (MTP draft contexts): persistent I32 map, compact index -> token id.
    // Owned here so graphs reference a fixed device tensor instead of uploading an input per eval.
    struct draft_vocab_info {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor           * ids = nullptr; // [n_sel]
        // [#81] compact resident draft head [n_embd, n_sel] (row i scores token ids[i]) and the head it was built
        // from; set for EXL3 heads (or LLAMA_DRAFT_VOCAB_COMPACT=1), see llama-draft-vocab-compact.h
        ggml_tensor           * compact     = nullptr;
        const ggml_tensor     * compact_src = nullptr;
        // [NANO-SHORTLIST] zero-copy prefix slice [0, n_sel) of this head tensor via ggml_view_2d (0 extra weight VRAM)
        const ggml_tensor     * prefix_src  = nullptr;
        bool                    compact_raw = false; // [DSPINE2] compact rows are raw copies of compact_src rows
        bool                    compact_ai  = false; // [DRAFT-HOT-AI] compact rows refresh from local-slab AI+ compact_src
        // fork (Q4ARCH-G4): no_alloc fit estimate for Q4 compact head outside draft_one_card_dev
        size_t                     compact_est_bytes = 0;
        ggml_backend_buffer_type_t compact_est_buft  = nullptr;
        std::vector<int32_t>    host;          // same ids, host copy
        int32_t                 n_hot = 0;     // trailing adaptive slots (0 = fully static map)
        llama_mtp_hot_vocab     hot;           // ranking policy for those slots
        bool                    hot_stale = false; // [HOTKEEP] `hot` was reset, `host` and the device still hold the old tail
        mutable std::atomic<uint32_t> warned{0}; // full-head fallback reasons already logged (llm_graph_params)
        // [VOCABDEF #134] membership table of `host` for draft_vocab_coverage, rebuilt after the hot slots change
        std::vector<uint8_t>    listed;
        bool                    listed_stale = true;
        bool                    bypass = false; // graphs are built without the shortlist while set
    };

    draft_vocab_info draft_vocab;

    // low-rank draft head screen: basis and screen on the device of the head, null when off
    struct {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        llm_draft_head_pca      graph;
    } draft_head_pca;

    // [TSPLITVOCAB] LLAMA_TSPLIT_DRAFT_VOCAB=1 under -sm tensor: the map is built after the backends exist (path kept
    // here), and its head copy lives on this backend's card (the sampler card), or nullptr
    std::string    draft_vocab_tsplit_path;
    int32_t        draft_vocab_tsplit_hot     = 0;
    ggml_backend_t draft_vocab_tsplit_backend = nullptr;

    // [CPYNODE] per-context engagement state and build counts for LLAMA_GDN_STATE_DST
    mutable llm_gdn_state_dst_stats gdn_state_dst_stats;

    // dynamic loop-adapter pass count override (0 = model default)
    int32_t n_loop_passes = 0;

    // [#69] sampled MTP chain inputs: the packed sampling params, then one uniform per chain step
    std::vector<float> dspark_noise; // INKSPEC: fixed capacity, so the graph input pointer stays valid
    std::vector<float> mtp_chain_samp;
    bool mtp_chain_qwen4exp_reserve = false;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    // MTP catch-up translation storage (LLAMA_MTP_COMPAT_REUSE=1, opt-in until gated), at most 128 MiB hidden payload.
    // Independent from ubatch/output memory; decode's allocr copies its contents.
    std::unique_ptr<llama_batch_ext> mtp_compat_reuse;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // another context of the same model whose compute buffers this context shares (target <-> MTP);
    // the two never compute at the same time, each synchronizes the other before computing
    llama_context * compute_peer = nullptr;

    // LLAMA_MTP_STRICT_SYNC=1: the other context of a target/MTP pair on any number of devices, nullptr = off
    llama_context * mtp_strict_peer = nullptr;
    void mtp_strict_sync();

    // [Q4P_ROUND] device-side shared-compute peer ordering, clean-sync elision, and lazy chain h_nextn staging
    ggml_backend_event_ptr ev_peer_compute;
    ggml_backend_t         ev_peer_backend = nullptr;
    bool                   ev_peer_compute_recorded = false;
    bool                   ev_peer_h_nextn_only = false;
    bool                   sched_sync_pending = true;
    ggml_backend_sched_t   sched_last_used    = nullptr; // last scheduler (this or compute_peer) to use the shared compute pool
    void                   clear_sched_last_used(ggml_backend_sched_t old_sched = nullptr);
    // [DEVACCEPT] LLAMA_SPEC_DEV_ACCEPT=1: pinned-host async upload ring for next-round metadata
    llama_spec_async_upload_ring spec_async_upload;
    std::vector<ggml_backend_t>  spec_upload_backends;
    struct {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor *           rows    = nullptr;
        ggml_backend_t          backend = nullptr;
        int64_t                 n_rows  = 0;
        int64_t                 offset  = 0;
        bool                    pending = false;
    } mtp_chain_h;
    ggml_backend_t single_cuda_backend() const;
    void mtp_chain_h_materialize();

    // fork: Private MTP storage permits target/draft stream overlap without sharing scratch allocations.
    bool mtp_prefill_async = false;
    bool mtp_reserve_tight = false;
    bool mtp_scratch_enabled = false;
    bool mtp_scratch_active = false;
    llama_context * mtp_scratch_target = nullptr;
    std::vector<llama_context *> mtp_scratch_clients;
    llama_kv_cache * mtp_scratch_cache = nullptr;
    ggml_backend_t mtp_scratch_backend = nullptr;
    std::vector<ggml_backend_buffer_ptr> mtp_scratch_views;
    void mtp_scratch_prepare(bool kv_only, const llama_memory_context_i * mctx = nullptr, const llama_ubatch * ubatch = nullptr);
    void mtp_scratch_end();
    bool compute_is_shared() const;
    struct {
        bool enabled = false;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * rows = nullptr;
        ggml_backend_t backend = nullptr;
        ggml_backend_event_ptr ready;
        ggml_backend_event_ptr consumed;
        bool consuming = false;
        std::vector<bool> captured;
        std::vector<llama_pos> carry_pos;
        bool ring = false;        // [PREFILLFAST] handoff staging holds one ubatch (rows [0, n_ubatch) + one carry row per seq)
        int64_t ring_first = -1;  // batch index of staged row 0, or -1
        int32_t ring_rows = 0;
    } mtp_hidden;
    llama_context * mtp_hidden_source = nullptr; // scoped to mtp_prefill_decode
    std::vector<int32_t> mtp_hidden_rows;
    // fork: Within-round helper carry only. The speculative sidecar keeps the accepted target hidden row.
    struct {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * rows = nullptr;
        ggml_backend_t backend = nullptr;
        bool (*upload_small)(ggml_backend_t, const void *, ggml_tensor *, size_t) = nullptr;
        llama_pos pos = -1;
        bool valid = false;
        bool active = false;
        bool use_previous = false;
        bool capture_only = false;
        int32_t src_row = -1;
        int32_t next_src_row = -1;
        // [GEMMA4-FB] counters read by the test hook and the one-shot ENGAGED log
        uint32_t n_continue = 0;      // continuation steps that ran from the staged row
        uint32_t n_small_upload = 0;  // step-0 uploads done by the stream-ordered small upload
        uint32_t n_host_extract = 0;  // host hidden-row extractions (the download the staged row replaces)
        bool engaged_logged = false;
    } mtp_feedback;
    // fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1: persistent 1-row device carry + per-call prompt pass state
    struct {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * carry = nullptr;
        ggml_backend_t backend = nullptr;
        bool active = false;
        llama_context * ctx_dft = nullptr;
        llama_seq_id seq_id = -1;
        int64_t keep_from = 0;
        llm_mtp_ingraph_params::mode_t cur_mode = llm_mtp_ingraph_params::MODE_OFF;
        bool cur_crop_carry_only = false;
        llama_memory_context_ptr cur_mctx_dft;
        bool wrote_dft = false;
        bool dft_synced = false;
        int32_t n_skipped = 0;
        int32_t n_kept = 0;
        std::vector<llama_pos> ckpt_spots;
        std::vector<std::vector<float>> ckpt_carries;
        std::vector<bool> ckpt_have;
    } mtp_ingraph;
    // [RTPORT] LLAMA_MTP_PIPELINE: guess steps queued before their token is known (see llama_mtp_pipe_decode)
    struct {
        bool enabled = false;
        bool active  = false;   // inside a pipe decode: the graph takes its token row from the stream
        bool pending = false;   // the last queued step waits for its token
        bool failed  = false;   // a step timed out; the pipeline stays off for this context
        uint32_t seq = 0;       // sequence number of the last queued step (0 = none)
        ggml_backend_buffer_ptr host;   // pinned: flag[2], status[2], rows[2][n_embd]
        uint32_t * flag   = nullptr;
        uint32_t * status = nullptr;
        float    * rows   = nullptr;
        int64_t n_embd = 0;
        const ggml_tensor * tok_embd_w = nullptr;
        ggml_backend_t backend = nullptr;
        ggml_backend_event_ptr ev[2];   // recorded after each step's output copies
        bool need_slot_sync[2] = { false, false }; // slot was cancelled while async; sync ev before reusing
        bool (*row_wait)(ggml_backend_t, ggml_tensor *, const uint32_t *, uint32_t, const float *, uint32_t *, uint64_t) = nullptr;
        uint64_t n_steps = 0, n_deferred = 0, n_cancel = 0;
    } mtp_pipe;
    // GPU Tail Speculative Draft-Ahead source snapshot on ctx_tgt (LLAMA_MTP_DRAFT_AHEAD=1, default OFF)
    struct {
        bool armed_next_decode = false;
        bool captured          = false;
        llama_seq_id seq_id    = 0;
        llama_pos    base_pos  = -1;
        llama_token  tok_0     = LLAMA_TOKEN_NULL;
        int32_t      n_draft   = 0;
        llama_token  draft_ids[GGML_MTP_AHEAD_MAX_DRAFT] = {};
        llama_context *         dft_peer = nullptr;
        ggml_backend_t          backend = nullptr;
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor *           t_verify_ids     = nullptr; // I32 [GGML_MTP_AHEAD_MAX_DRAFT + 1]
        ggml_tensor *           t_verify_h       = nullptr; // F32 [n_embd, GGML_MTP_AHEAD_MAX_DRAFT + 1]
        ggml_tensor *           t_verify_p_probs = nullptr; // F32 [GGML_MTP_AHEAD_PQ_MAX_K * (MAX_DRAFT + 1)] (when EXACT_PQ=1)
        ggml_tensor *           t_verify_p_cands = nullptr; // I32 [GGML_MTP_AHEAD_PQ_MAX_K * (MAX_DRAFT + 1)] (when EXACT_PQ=1)
        bool                    pq_captured      = false;
        bool                    pq_armed         = false;
        int32_t                 pq_k             = 0;
        ggml_mtp_ahead_pq_input pq_host          = {};
        ggml_backend_event_ptr  ev_verify_done;
    } mtp_ahead_src;
    // GPU Tail Speculative Draft-Ahead private scratch & state on ctx_dft (LLAMA_MTP_DRAFT_AHEAD=1, default OFF)
    struct {
        bool enabled         = false;
        bool failed          = false;
        bool active          = false; // true only while draft-ahead decode() is building/submitting on stream_dft
        bool in_flight       = false; // true while GPU draft-ahead is executing or waiting to be consumed/discarded
        bool carry_h_valid   = false;
        llama_pos carry_h_pos = -1;   // verify base_pos for which t_carry_h holds h[base_pos - 1]
        bool has_embd_gather = false;
        bool tok_embd_host   = false;
        bool exact_pq        = false; // true when LLAMA_MTP_AHEAD_EXACT_PQ=1
        bool pq_active       = false; // true for current launch when exact p/q inputs are captured & uploaded
        llama_context * tgt  = nullptr;
        ggml_backend_t  backend = nullptr;
        ggml_context_ptr        ctx_scratch;
        ggml_backend_buffer_ptr buf_scratch;
        ggml_tensor *           t_tokens   = nullptr; // I32 [GGML_MTP_AHEAD_MAX_ROWS]
        ggml_tensor *           t_embd     = nullptr; // F32 [n_embd, GGML_MTP_AHEAD_MAX_ROWS]
        ggml_tensor *           t_h        = nullptr; // F32 [n_embd, GGML_MTP_AHEAD_MAX_ROWS]
        ggml_tensor *           t_carry_h  = nullptr; // F32 [n_embd]
        ggml_tensor *           t_meta_dev = nullptr; // I32 [sizeof(ggml_mtp_ahead_meta) / 4]
        ggml_tensor *           t_pq_in    = nullptr; // I32 [sizeof(ggml_mtp_ahead_pq_input) / 4] (when EXACT_PQ=1)
        ggml_context_ptr        ctx_mask;
        ggml_backend_buffer_ptr buf_mask;
        ggml_tensor *           t_mask     = nullptr; // F16 [mask_n_kv_cap, GGML_MTP_AHEAD_MAX_ROWS]
        int32_t                 mask_n_kv_cap = 0;
        ggml_backend_buffer_ptr buf_meta_host;
        ggml_mtp_ahead_meta *   h_meta_pinned = nullptr;
        ggml_backend_event_ptr  ev_done;
        bool (*prep_fn)(
                ggml_backend_t, const ggml_mtp_ahead_params *,
                const int32_t *, const float *, const float *,
                const void *, bool,
                ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
                ggml_mtp_ahead_meta *, ggml_mtp_ahead_meta *,
                const float *, const int32_t *, const ggml_mtp_ahead_pq_input *) = nullptr;
        bool (*upload_small)(ggml_backend_t, const void *, ggml_tensor *, size_t) = nullptr;
        void (*upload_flush)(ggml_backend_t) = nullptr;
        void (*unmap_host_fn)(void *, int32_t) = nullptr;
        const void * tok_embd_dev_ptr     = nullptr;
        void *       tok_embd_cleanup_ptr = nullptr;
        int32_t      tok_embd_cleanup_mode = 0;
        llama_seq_id seq_id       = 0;
        llama_pos    base_pos     = -1;
        llama_token  tok_0        = LLAMA_TOKEN_NULL;
        int32_t      n_draft      = 0;
        int32_t      scratch_cell = -1;
        llama_token  draft_ids[GGML_MTP_AHEAD_MAX_DRAFT] = {};
        uint64_t n_launches    = 0;
        uint64_t n_pq_launches = 0;
        uint64_t n_hits        = 0;
        uint64_t n_misses      = 0;
        uint64_t n_miss_reasons[GGML_MTP_AHEAD_MISS_COUNT] = {};
    } mtp_ahead;
    std::vector<ggml_backend_buffer_ptr> mtp_input_uploads;
    size_t mtp_input_upload_next = 0;
    ggml_backend_event_ptr mtp_input_upload_done;
    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // reserves the buffers of the draft model that shares this context's; without room for them it does so at its next decode
    void peer_reserve();

    // tests only (llama_test_fail_nth)
    bool test_fail_hit();
    int32_t test_fail_n     = 0;
    bool    test_fail_throw = false;
    llama_pre_alloc_callback cb_pre_alloc = nullptr;
    void * cb_pre_alloc_user_data = nullptr;
    // true when sched_release_stream() released compute buffers and stream-reset CUDA graphs (keeps subsequent sched_reserve stream-scoped)
    bool sched_stream_released = false;
    // scoped flag active throughout post-borrow prompt_buffers_resize() so nested helpers stay stream-scoped even after sched_reserve()
    bool sched_stream_restore_scope = false;
    // fork: limit only the reserved graph, not the caller's physical batch size.
    uint32_t sched_reserve_tokens = 0;
    // true only when the default context entered the dynamic-ub dense boot-reserve ladder (!rotate).
    bool sched_reserve_ubfit = false;
    // true while prompt_buffers_resize can retry a failed reserve with fewer rows
    bool sched_reserve_retry = false;
    // the last prompt_buffers_resize() failed because the buffers do not fit
    bool sched_reserve_short = false;
    // fork (MOEOOM, LLAMA_MOE_CACHE_BOOT_RETRY=0 = off): the single-GPU automatic cache size, kept for the boot retry
    struct {
        bool                auto_sized = false;   // cparams.moe_cache_size came from the automatic sizing
        bool                ploan      = false;   // the cache was built for the prompt streamer's loan
        bool                scope      = false;   // inside sched_reserve_boot(): the constructor's first reserve
        bool                enabled    = true;    // LLAMA_MOE_CACHE_BOOT_RETRY != 0
        double              margin_mib = 0.0;     // free VRAM the first sizing kept beside the buffer: fit target (+128 guard) / SMALLFIT margin
        bool                armed      = false;   // inside sched_reserve_boot(): a failed pp reserve may measure and throw
        ggml_backend_dev_t  dev        = nullptr; // the cache's GPU
        double              later_mib  = 0.0;     // drafter + vision projector + KV-tier reserve (allocated after this context)
        bool                one_keep   = false;   // (ONEKEEP) the cache took room that used to stay free: always retried
    } moe_boot;
    // The scheduler owns expert residency independently of its compute allocator.
    // Reuse it for graph-shape changes while its fixed capacity/configuration fits.
    size_t sched_node_capacity = 0;
    int sched_cache_mode = -1;
    size_t sched_cache_budget_mib = 0;
    bool sched_pipeline_parallel = false;
    bool sched_op_offload = false;
    // [PP-PIPE] Prefill-only pipeline parallelism (sched->n_copies = 2) on multi-GPU layer split with PP-DIRECT.
    // Decode always runs at n_copies = 1 (cparams.pipeline_parallel stays false).
    bool pp_pipe_capable = false;
    bool pipe_pp_active = false;
    bool pp_pipe_oom_failed = false;
    uint32_t pp_pipe_max_ub = 2048u;
    bool pp_pipe_gpu_vram_ok() const;
    bool pp_pipe_set_active(bool on, const char * reason);
    bool prompt_buffers_resize(uint32_t n_tokens, const llama_batch_ext * batch,
            enum llama_decode_phase phase = LLAMA_DECODE_PHASE_UNKNOWN);

    // fork (INKSTREAM): prompt expert streamer (see llama-ink-stream.h). take: suspend the MoE cache and arm the
    // streamer for a prompt call; release: disarm, shrink the prompt scratch and refill the cache (before decode).
    std::unique_ptr<llama_ink_stream> ink_stream;
    std::unique_ptr<llama_ink_headloan> ink_headloan; // [HEADLOAN] (#247) LLAMA_INK_HEAD_LOAN=1
    struct ckpt_async_slot { ggml_backend_buffer_t buf = nullptr; ggml_backend_event_t ev = nullptr; uint8_t * dst = nullptr; size_t size = 0; bool pending = false; uint64_t landing = 0; };
    std::array<ckpt_async_slot, 2> ckpt_async; // [CKPTASYNC] two in flight (the prompt-end pair)
    mutable llama_pinned_upload_ring pf_upload; // [PF-WAVE1] 4-slot pinned async H2D ring for packed prefill inputs
    // [FOLDAHEAD] LLAMA_GDN_FOLD_AHEAD=1: the fold graph runs on its own backend instance (own lowest-priority
    // stream, own allocator) on the GPU of the recurrent rows; ctx holds the graph's tensors until the fold is waited
    struct gdn_fold_slot {
        ggml_backend_t        backend = nullptr;
        struct ggml_gallocr * galloc  = nullptr;
        ggml_context        * ctx     = nullptr;
        bool                  pending = false;
        bool                  off     = false; // set once when the fold cannot run here (logged)
        uint64_t              n_seq   = 0;     // folded seqs
        uint64_t              n_round = 0;     // launched fold graphs
    } gdn_fold;
    uint32_t ink_head_retry = 0; // [HEADLOAN] rate limit of the upload retry after a failed restore
    uint32_t ink_rung_changes = 0, ink_rung_hold = 0; // [RUNG] ceiling changes this prompt; checks a lowered ceiling holds
    double   ink_rung_hold_free = 0.0;                // [RUNG] free VRAM when the ceiling was lowered
    bool     ink_stream_take(uint32_t n_tokens = 0, llama_seq_id seq = -1);
    bool     ink_stream_release(const char * why);
    // fork (PLOAN, LLAMA_INK_PLOAN=1): the take keeps the MoE cache bank bytes the prompt does not need (need: the two
    // slots, the compute reserve at the prompt's ladder rung, the INKB1 scratch, LLAMA_INK_PLOAN_MARGIN_MIB); anything
    // the kept banks would cut (a reserve that fails, the pool rows, the B1 group size) first gets them back in full
    std::map<uint32_t, size_t> ink_ploan_reserve; // measured GPU compute buffer of an armed prompt reserve, by rows
    size_t   ink_ploan_b1_bytes(uint32_t rows, uint32_t n_tokens, llama_seq_id seq) const;
    void     ink_ploan_give_back(const char * why);
    uint64_t ink_stream_tokens = 0;  // prompt tokens streamed since the last take
    int64_t  ink_stream_t0_us  = 0;
    uint32_t ink_stream_rows_max = 0; // largest ubatch run while armed
    int      ink_stream_fails = 0;    // arm failures in a row; at 2 the streamer stops trying
    bool     ink_rows_cap = false;    // Inkling/Qwen4 with host experts: prompt rows stay at 512 unless the streamer is armed
    bool     moe_boot_rows_cap = false; // single-GPU host-offloaded MoE with dynamic ub: boot reserve capped at 512 rows, prompt grows via ub_fit_rows
    bool     nano_b1_cap  = false;    // Nano with default-ON LLAMA_NANO_B1_PREFILL: keep full decode MoE cache at -ub 2048/4096
    // fork (CACHELOAN): after a streamed prompt, decode keeps a small reserve and the MoE cache takes the rest of the card
    bool     ink_loan       = false;  // LLAMA_INK_CACHE_LOAN=0 = off
    bool     ink_loan_grown = false;  // the cache holds the loan (sized from free VRAM at the small reserve)
    // fork (PROMPTROWS, LLAMA_MOE_CACHE_PROMPT_RELEASE=1): the cache is released and the prompt is read without the streamer
    bool     ink_prompt_released = false;
    bool     ink_prompt_release(uint32_t n_tokens, bool alone);
    bool     ink_loan_regrown = false; // fork (ING-S1c, LLAMA_MOE_KVTAIL_REGROW): the loan came back by a take-again from the floor
    uint32_t ink_loan_rows  = 32;     // reserve while grown (LLAMA_INK_DECODE_ROWS); short prompts run in chunks of it
    size_t   ink_loan_boot  = 0;      // cache bytes at boot
    double   ink_loan_chunk_ms  = 0;  // measured: one chunk of a short prompt at the small reserve
    double   ink_loan_pass_ms   = 0;  // measured: one streamed prompt ubatch
    double   ink_loan_take_ms   = 0;  // measured: lend the cache and arm the streamer
    double   ink_loan_refill_ms = 0;  // measured: refill (resize, upload, reserve)
    int64_t  ink_loan_chunk_t0  = 0;
    uint32_t ink_loan_chunk_n   = 0;
    uint32_t ink_loan_cross(uint32_t ink_min) const;
    void     ink_loan_shrink(const char * why);
    // fork (SWA-GROW, LLAMA_INK_SWA_GROW=1, off by default; llama-kv-swa-grow.cpp): while the loan is grown the window
    // cache holds n_swa + the loan rows (padded to 256) instead of n_swa + -ub, and the cells it frees go to the MoE
    // cache; it is back at its boot size before any call above the loan rows (prompt, shared slots, state read)
    llama_kv_cache * ink_swa_kv = nullptr;
    bool     ink_swa_small = false;
    uint32_t ink_swa_boot  = 0;     // cells at boot (n_swa + n_ubatch, padded)
    uint32_t ink_swa_dec   = 0;     // cells while the loan is grown
    void     ink_swa_init();
    bool     ink_swa_set(bool small, const char * why);
    void     ink_swa_full(const char * why); // boot size, giving the loan back first if it holds the VRAM
    // fork (UBLOAN, LLAMA_UBLOAN=1, off by default; llama-kv-ubloan.cpp): the SJ-KVaRN ring and the plain window cache
    // are created for ubloan_dec ubatch rows (the decode size); a streamed prompt grows them in the lent MoE cache up to
    // the rows it needs (at most -ub) and the switch back to decode returns them before CACHELOAN sizes the regrow
    llama_kv_cache * ubloan_sj  = nullptr;
    llama_kv_cache * ubloan_swa = nullptr; // plain window cache resized with it (SWA-GROW resize), or none
    uint32_t ubloan_dec = 0, ubloan_cur = 0, ubloan_top = 0; // ubatch rows: boot/decode, now, -ub
    uint32_t ubloan_ctx_cells = 0; // cells of the full-attention cache (the window cache never exceeds them)
    bool     ubloan_off = false;   // created for it but the loan is not there: held at -ub
    uint32_t ubloan_swa_cells(uint32_t rows) const;
    void     ubloan_init();
    bool     ubloan_set(uint32_t rows, const char * why);
    bool     ubloan_fit(uint32_t rows, const char * why); // the KV holds ubatches of `rows` (grows if needed)
    void     ubloan_release(const char * why);           // back to the decode size
    bool     ubloan_full(const char * why);              // -ub size (the loan goes back first if it holds the VRAM)
    size_t   ubloan_grow_bytes(uint32_t rows) const;     // KV bytes to hold `rows` ubatch rows beyond the current size
    uint32_t ubloan_outputs_max() const;                 // output rows a reserve carries (n_seq_max in a streamed prompt)
    bool     ubloan_out_full = false;                    // this call has more outputs: full output reserves
    bool     ubloan_regrow = false;                      // a state read took the loan back: refill on the next call
    void     ubloan_graphs_reset();                      // sync + CUDA graphs + reused graph results (K/V or cache moved)
    // fork (SURGE-cache, elastic KV, LLAMA_ELASTIC_KV=1; llama-kv-elastic.cpp): before a decode call, map the KV record
    // pages it may reach (shrinking the grown MoE cache if VRAM is short) and unmap the pages past it (lent to the cache
    // at its next refill). make_room frees `bytes` of VRAM by shrinking the cache, never below its boot size.
    llama_kv_cache * elastic_kv     = nullptr;
    llama_kv_cache * elastic_idx_kv = nullptr; // 8-bit indexer KV VMM buffer (LLAMA_KV_MOE_LEND=1)
    llama_kv_moe_lender kv_moe_lender;         // on-demand KV -> MoE cache lending controller (v0.9.3)
    void     kv_moe_lend_init_boot();
    void     kv_moe_lend_rearm(const char * why);
    void     kv_moe_lend_try_return(ggml_backend_dev_t dev, bool full_reset, const char * why);
    // fork (VISDYN): active temporary VRAM borrow state (token-owned, stream-scoped, strictly reversible)
    struct vram_borrow_state_t {
        bool               active               = false;
        uint64_t           token                = 0;
        ggml_backend_dev_t dev                  = nullptr;
        bool               moe_cache_suspended  = false;
        size_t             moe_orig_size        = 0;
        size_t             moe_suspended_bytes  = 0;
    } vram_borrow_state;
    uint64_t vram_borrow_next_token = 1;
    // Retained recovery state if cache restoration failed or had to step down on vram_borrow_end()
    struct vram_borrow_pending_t {
        bool               moe_cache_pending    = false;
        size_t             moe_orig_size        = 0;
        ggml_backend_dev_t dev                  = nullptr;
        int64_t            last_retry_us        = 0;
        bool any() const { return moe_cache_pending; }
    } vram_borrow_pending;

    // fork (ELASTICMEM): per-device VRAM ledger and unified give-back chain (llama-vram-ledger.{h,cpp})
    std::unique_ptr<llama_vram_ledger> vram_ledger;
    std::vector<uint64_t>              vram_peer_entries; // entries this peer registered on compute_peer->vram_ledger
    uint64_t                           vram_test_calls = 0;
    void     vram_ledger_init();
    void     vram_ledger_attach_peer(llama_context * target);
    void     vram_ledger_detach_peer();
    bool     elastic_kv_prepare(const llama_batch_ext & batch);
    bool     elastic_kv_make_room(ggml_backend_dev_t dev, size_t bytes);
    bool     elastic_kv_make_room_prepare(ggml_backend_dev_t dev, size_t bytes); // capped below PRIO_COMPUTE_ROWS
    bool     elastic_kv_make_room_loan(ggml_backend_dev_t dev, size_t bytes); // the loan / PLOAN / KVTAIL / compute-row give-backs
    bool     elastic_kv_evict(size_t want_free, ggml_backend_dev_t dev = nullptr);      // ELASTICON: expert-cache pages below the boot size, down to none
    bool     prompt_oom_cut(const char * where, uint32_t rows, int try_n, bool reset_results); // PROMPTOOM
    size_t   prompt_oom_extra = 0; // PROMPTOOM: extra refill margin once a cut was needed
    bool     elastic_kv_shrink_compute(size_t bytes, ggml_backend_dev_t dev = nullptr);
    size_t   elastic_kv_give_back_kvtail(size_t bytes);
    size_t   elastic_kv_give_back_cache_loan(size_t bytes, ggml_backend_dev_t dev);
    uint32_t elastic_boot_rows = 0; // compute reserve rows at boot (fitted with every KV page mapped)
    // fork (WIN0LOAN, llama-context-dloan.cpp): the MTP draft context's window loan. The draft window cache boots at
    // its floor (what the fit counted); dloan_tick() (run by the target before each of its decodes) grows its cells
    // into free device memory above the keep line while the cells limit the window, and gives them back when the
    // device runs short; dloan_give_back() is the call for a cache that needs the memory (elastic KV records).
    llama_kv_cache * dloan_kv = nullptr;
    int64_t  dloan_last_us       = 0;
    int64_t  dloan_check_last_us = 0;
    size_t   dloan_keep    = 0; // free device bytes the loan never takes
    uint32_t dloan_step    = 0; // positions of look-ahead per sequence when growing
    uint64_t dloan_grows = 0, dloan_shrinks = 0, dloan_ticks = 0;
    void     dloan_init();
    void     dloan_tick(bool allow_grow = true);
    size_t   dloan_give_back(size_t bytes, const char * why);
    bool     dloan_resize(uint32_t cells, const char * why);
    // fork (SURGE-cache, MCDET): LLAMA_MOE_CACHE_DET=1, the output of a request does not depend on what earlier
    // requests left in the MoE cache (fixed prompt crossover; see llama-moe-cache.cpp for the cache side)
    bool     moe_cache_det = false;
    bool dynamic_ubatch = false;
    // fork DEFPATH: LLAMA_UBDEFAULT=0 restores the pre-UBDEFAULT ladder (on only with LLAMA_DEEPCTX_LADDER=1, boot
    // reserve at the ceiling, free-memory heuristic for every prompt rung, no exact fit, no KV-tail loan)
    bool ubdefault = true;
    // fork UBDEFAULT: prompt compute lent from the unused KV tail (Jake 11-20: start high, give the space back when
    // the context needs it). Active only between a prompt reserve and the next reserve; LLAMA_UB_KV_LOAN=0 off.
    std::vector<ggml_backend_buffer_ptr> ub_loan_views;
    llama_kv_cache * ub_loan_cache = nullptr;
    // fork (Q4ARCH-G4): optional draft KV cache co-borrowed during Qwen4 MTP mixed KV-tail loans
    llama_kv_cache * ub_loan_peer_cache = nullptr;
    ggml_backend_t ub_loan_backend = nullptr;
    bool ub_loan_active = false;
    bool ub_path_logged = false;
    // fork UBDEFAULT: a prompt reserve above the fit rows is sized over the used cells of the main cache plus the
    // cells the prompt can still add (ub_bound_next, for the next reserve), not over the whole context; ub_bound_cells
    // is what the current reserve covers (0 = whole cache). A call that could address more cells re-reserves first.
    llama_kv_cache * ub_bound_cache = nullptr, * ub_bound_next_cache = nullptr;
    uint32_t ub_bound_cells = 0, ub_bound_next = 0;
    // rows of the first (boot) compute reserve; prompt_buffers_resize starts from them (0 = not reserved yet)
    uint32_t ub_boot_rows = 0;
    bool prompt_host_primed = false;
    void prime_prompt_host_buffer(ggml_backend_buffer_type_t buft, size_t boot_bytes, uint32_t boot_rows);
    uint32_t ub_memo_want = 0, ub_memo_rows = 0, ub_memo_bound = 0; // last exact fit that stepped down (want -> rows)
    bool ub_memo_alone = false; // no other sequence had cells then: the KV tail could be borrowed
    uint64_t ub_memo_pp_direct_sig = 0; // [PP-DIRECT] cold<->warm signature invalidating stale 60s ub memo
    int64_t ub_memo_us = 0;
    std::vector<ggml_backend_dev_t> ub_kv_tier_protect_full_devs; // physical GPUs where current promoted ub protects full Stage 1 KV
    bool kv_tier_has_active() const;
    bool kv_tier_ub_pressure(uint32_t pending_tokens, const uint32_t * seq_pending = nullptr, size_t n_seq_pending = 0) const;
    // fork (VISROT): caller GPU memory (a resident vision projector) ub_fit_rows may evict before stepping down
    llama_vram_reclaim_cb vram_reclaim_cb = nullptr;
    void * vram_reclaim_ud = nullptr;
    uint32_t vram_reclaim_log_rows = 0; // last logged prompt ubatch rows (log only)
    bool vram_reclaim_log_held = false; // projector residency at that log (log only)
    bool vram_reclaim_held() const { return vram_reclaim_cb != nullptr && vram_reclaim_cb(vram_reclaim_ud, false) > 0; }
    // fork (UBSTEP, LLAMA_UB_STEP_FINE=1): owned chunks topping up a loan the KV tails cannot hold alone (freed at
    // ub_loan_end); owned_budget = 0 keeps the base loan. *why gets the decline reason (log only).
    std::vector<ggml_backend_buffer_ptr> ub_loan_owned;
    uint32_t ub_warn_first = 0, ub_warn_rows = 0; // last "-ub not honored" warning (one line per change)
    bool ub_cap_logged = false;           // UBSTEP: "prompt ubatch capped" logged once per context
    size_t ub_loan_log_key[4] = {0, 0, 0, 0}; // UBSTEP: last engaged-loan shape (WARN on change)
    bool ub_loan_begin(uint32_t rows, uint32_t n_tokens, size_t gpu, size_t bytes, ggml_cgraph * gf,
            size_t owned_budget = 0, const char ** why = nullptr);
    bool ub_loan_begin_fine(uint32_t rows, llama_kv_cache * cache, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
            size_t bytes, size_t largest, uint32_t guard, size_t owned_budget, const char ** why,
            size_t max_chunks = 16, size_t slack = 0, llama_kv_cache * peer_cache = nullptr, bool q4_mix_fill = false);
    void ub_loan_end();
    uint32_t ub_fit_rows(uint32_t rows, uint32_t floor, uint32_t n_tokens, bool allow_loan = true,
            const uint32_t * seq_pending = nullptr, size_t n_seq_pending = 0);
    size_t ub_fit_need_mib = 0; // the last exact fit: need with headroom at the rows it returned
    size_t ub_fit_free_mib = 0; // and what was free for it
    // fork (UBPEER): an MTP helper that shares this context's compute cannot use a lent (KV-tail) buffer, so during the
    // loan it allocates its own compute buffer; its reserve size per backend, measured once (0 = not measured yet)
    std::vector<size_t> ub_peer_need;
    uint32_t ub_peer_rows = 0;     // the helper's prompt rows while the loan is out (= the rows it was measured at)
    int      ub_peer_tries = 0;    // failed measurements (3 = give up for this context)
    bool ub_peer_need_measure(uint32_t rows);
    // draft context: bytes per backend its prompt graph needs, by rows
    std::map<uint32_t, std::vector<size_t>> draft_pp_bytes;
    // target context: what the draft context's prompt graph needs on the device and what both hold there now (one shared
    // buffer); false = no draft context, or its memory comes from the expert cache
    bool draft_buffer(ggml_backend_dev_t dev, size_t & need, size_t & held) const;
    int64_t draft_room(ggml_backend_dev_t dev) const; // bytes still missing for it
    bool draft_keeps_buffer() const;                  // the draft context needs all of the shared buffer
    uint32_t dynamic_ubatch_rows = 0;
    int64_t dynamic_ubatch_pp_check_us = 0;
    // per-backend compute buffer bytes and rows of the last prompt-sized reserve (LLAMA_UB_LADDER_HOLD)
    std::vector<size_t> dynamic_ubatch_pp_bytes;
    uint32_t dynamic_ubatch_pp_rows = 0;
    int64_t dynamic_ubatch_decode_check_us = 0;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;
    llama_moe_ram_tier_upload ram_upload; // persists across ubatches: the RAM tier and the backend of the expert copies still queued

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    // fork PPLAN state: every reserve and re-plan of the scheduler bumps pp_plan_gen; the plan made by prompt_plan()
    // holds while pp_plan_gen == pp_plan_at and covers n_kv up to pp_plan_base / pp_plan_swa at pp_plan_rows rows
    uint64_t pp_plan_gen   = 0;
    uint64_t pp_plan_at    = UINT64_MAX;
    uint32_t pp_plan_base  = 0;
    uint32_t pp_plan_swa   = 0;
    uint32_t pp_plan_rows  = 0;
    int32_t  pp_plan_fails = 0;     // plans in a row that the real graph did not fit (topology differs): 2 turn it off
    bool     pp_plan_off   = false;
    bool     pp_hinted     = false; // the caller sent a prompt-rows hint at least once (only such contexts plan)
    int32_t  next_prompt_rows = 0;  // one-shot hint for the next decode()
    int32_t  call_prompt_rows = 0;  // the hint of the decode() in progress
    uint32_t pp_plan_count = 0;

    ggml_backend_t backend_cpu = nullptr;
    // [TSPLITBS] tensor split: a single-card backend (the meta device's first card) for the backend sampler chains,
    // owned by backends; nullptr unless LLAMA_TSPLIT_BACKEND_SAMPLER=1
    ggml_backend_t backend_tsplit_sampler = nullptr;
    // [TSPVOCAB] LLAMA_TSPLIT_TOPK_SHARD=1: first vocab id of each card's head slice (empty = off)
    std::vector<float> tsplit_shard_offs;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;
    uint64_t           gf_res_prev_epoch  = 0; // ggml_backend_sched_get_alloc_epoch when gf_res_prev_active was allocated
    // fork ROUNDPREP (LLAMA_MTP_PLAN_SLOTS=1): the helper keeps its catch-up graph (slot 0) and its guess-step graph
    // (slot 1) allocated in two scheduler plans, so the first guess step of a round reuses last round's graph
    // VGRAPH (LLAMA_SPEC_VGRAPH=1 or the one-slot qwen35 -sm tensor default) widens this to one slot per speculative verify width (slot = n_tokens - 1)
    static constexpr int LLAMA_PLAN_SLOTS_MAX = 64; // matches GGML_SCHED_MAX_PLANS
    std::array<llm_graph_result *, LLAMA_PLAN_SLOTS_MAX> plan_res    = {};
    std::array<uint64_t, LLAMA_PLAN_SLOTS_MAX>           plan_epoch  = {};
    std::array<uint64_t, LLAMA_PLAN_SLOTS_MAX>           plan_serial = {};
    std::array<llm_graph_result_ptr, LLAMA_PLAN_SLOTS_MAX> gf_res_vg; // VGRAPH graph results, slot >= 1
    int      vg_slot         = -1; // VGRAPH slot of the ubatch being processed (-1 off)
public:
    bool     vg_wide_on      = false; // llama_context_set_vgraph_wide
private:
    uint64_t vg_logged_alloc = 0;
    uint64_t vg_logged_reuse = 0;
    size_t   vg_free0        = 0;
    uint64_t           backend_buf_exp_epoch = 0; // ggml_backend_sched_get_alloc_epoch when backend_buf_exp_size was taken

    // [MTPKVC] mixed MTP graph counters (printed at context destruction when nonzero)
    uint64_t n_mtp_mixed_builds       = 0;
    uint64_t n_mtp_mixed_evals        = 0;
    uint64_t n_mtp_mixed_catchup_rows = 0;
    uint64_t n_mtp_mixed_output_rows  = 0;

    // [B1] layer-major prefill (LLAMA_B1=1, opt-in; see llama-b1.h). Declared after the backends so it is
    // destroyed first; the destructor also resets it explicitly.
    std::unique_ptr<llama_b1> b1;
    // Hybrid dual-engine interactive prefill (128..16K prompt regime; see llama-moe-dual-prefill.h).
    std::unique_ptr<llama_moe_dual_prefill> moe_dual_pf;
    bool dual_pf_call_active = false;
    // [PLEPF] PLE page prefetch (LLAMA_PLE_PREFETCH=<threads>, default 4, 0 = off; see llama-ple-prefetch.h)
    std::unique_ptr<llama_ple_prefetch> ple_pf;
    bool ple_pf_tried = false;
    void ple_pf_init();
public:
    void ple_pf_hint(const llama_token * tokens, size_t n, llama_pos pos0);
private:
    // [RTPORT] early PLE page reads for the next check (LLAMA_PLE_HINT=1, opt-in; see llama_ple_hint)
    std::unique_ptr<llama_ple_hinter> ple_hint;
    bool ple_hint_tried = false;
    bool b1_env   = false; // LLAMA_B1 set
    bool b1_tried = false; // b1 construction attempted
    bool small_prompt_card = false; // card headroom before KV/cache allocation
    int8_t small_card_vram_cache = -1; // cached GPU total VRAM < 16 GiB check (-1 = uninitialized)
    int8_t ub_keep_experts       = -1; // no experts, or all of them on the card (-1 = uninitialized)
    bool b1_ffn_scratch_active = false;
    bool b1_layer_scratch_active = false;
    bool b1_kv_scratch_enabled = false;
    uint32_t b1_kv_prompt_cells = 0;
    uint32_t b1_kv_outputs = 1;
    ggml_backend_t b1_kv_backend = nullptr;
    std::vector<size_t> b1_layer_compute_bytes;
    std::vector<ggml_backend_buffer_ptr> b1_kv_views;
    ggml_backend_buffer_ptr b1_kv_owned;
    size_t b1_legacy_deficit = 0; // VRAM the last legacy layer reservation lacked (re-plan lends that much more)
    bool b1_lend_scratch = false; // the layer graph may also use the lent, unused B1 VRAM (opt-in: LLAMA_B1_LEND_SCRATCH=1)
    std::vector<ggml_backend_buffer_ptr> b1_lend_views; // refilled with the lent tensors, never cleared here
    bool b1_kv_scratch_release();
    bool b1_kv_scratch_bind(int32_t l0, int32_t l1, bool preflight = false);

    bool b1_off_logged = false; // the once-per-context note on why B1 is not used was printed
    bool b1_mc_suspended = false; // this call freed the scheduler MoE expert cache's pool (made again in b1_end)
    bool b1_ctx_moe_suspended = false; // this call suspended the context MoE cache for layer-major prefill (resumed in b1_cache_resume)
    bool b1_ctx_moe_resume_pending = false; // retry context MoE cache resume on next eligible boundary if an earlier resume stepped down/failed
    uint32_t b1_ctx_moe_retry_ctr = 0;
    size_t b1_ctx_moe_orig_size = 0; // original context MoE cache size before B1 suspension
    void b1_trim_gpu_pools();
    void b1_cache_resume_pending(uint32_t n_tokens_all);
    struct {
        bool          active = false;   // the graph being built is a B1 graph (memory already applied)
        int32_t       il0    = 0;
        int32_t       il1    = -1;
        ggml_tensor * carry  = nullptr;
        const llm_b1_ffn * ffn = nullptr;
        int ffn_phase = 0;
        int32_t       seal_il = -1;     // [INKB1] the cache slot this one-visit graph seals (-1: [il0, il1))
    } b1_cur;

    // Layer-by-layer streaming calibration slice state (llama-amp-cal --stream-layers).
    struct cal_slice_state {
        int32_t   mode             = 0; // llama_cal_slice_mode
        int32_t   layer_idx        = -1;
        float *   h_out_buf        = nullptr;
        size_t    h_out_cap_floats = 0;
        int32_t * out_rows_written = nullptr;
        ggml_tensor * last_out     = nullptr;
        bool active() const { return mode != 0; }
    } cal_slice;

    // fork (INKB1): layer-major prompt of a looped model (LLAMA_INK_B1=1, Inkling 2 Mini on the INKSTREAM streamer).
    // Every ubatch of the call is applied and saved up front; a group of G ubatches then runs one visit at a time for
    // all of them (graph position p, carry rows from model.ink_b1_carry_rows()), so each visit's experts cross PCIe
    // once per group instead of once per ubatch. The per-ubatch masks and relative positions are made by the first
    // graph of each ubatch that reads them and kept on the card for its later graphs.
    struct ink_b1_input {
        ggml_backend_buffer_ptr buf;
        bool    filled  = false;
        ggml_type type  = GGML_TYPE_COUNT;
        int64_t ne[GGML_MAX_DIMS] = {};
        int64_t far_end = 0;
    };
    struct {
        bool    active  = false;        // this decode call runs layer-major
        size_t  n_ub    = 0;
        size_t  G       = 0;            // ubatches per group
        size_t  slot    = 0;            // the group slot of the graph being built
        llama_seq_id seq = -1;
        ggml_backend_t backend = nullptr; // the GPU backend of the carries and the input copies
        ggml_context_ptr        ctx;    // the carry tensors, one per ubatch (slot u % G)
        ggml_backend_buffer_ptr carry_buf;
        std::vector<ggml_tensor *> carry;
        std::vector<std::array<ink_b1_input, 5>> inputs; // per slot, by llm_graph_input_mem_hybrid_iswa_rel role
        // per prompt (take to release of the streamer)
        uint64_t calls = 0, groups = 0, ubatches = 0, graphs = 0, bound = 0, normal_calls = 0, reallocs = 0;
        size_t   g_max = 0;
        size_t   carry_bytes_max = 0, input_bytes_max = 0;
        size_t   input_budget = 0; // card bytes of kept inputs per group slot that the group size was planned for
        size_t   n_started = 0;    // one-visit graphs of this call that set their inputs (the KV / state data may change)
        const char * normal_why = nullptr;
    } ink_b1;
    int  ink_b1_prepare(llama_memory_context_i * mctx, const llama_batch_ext & batch_inp);
    bool ink_b1_run_prefix(llama_memory_context_i * mctx, size_t ub0, ggml_status & status);
    bool ink_b1_next(llama_memory_context_i * mctx, size_t i);
    void ink_b1_bind(llm_graph_result * res);
    void ink_b1_capture(llm_graph_result * res);
    void ink_b1_end();
    bool ink_b1_abandon(llama_memory_context_i * mctx) noexcept;
    void ink_b1_log_prompt();

    // returns 1 when this decode call runs layer-major (every ubatch applied and saved, the plan made),
    // 2 to retry smaller ubatches before state apply, 3 for opt-in short-tail retries down to 512 rows,
    // 0 for the normal path, < 0 for a decode error code
    int  b1_prepare(llama_memory_context_i * mctx, const llama_batch_ext & batch_inp, uint32_t n_tokens_all, int64_t n_outputs_all);
    bool b1_reserve_legacy_layers(const std::vector<uint32_t> & sizes, int64_t n_outputs_all);
    // runs layers [0, n_layer - 1) of every ubatch of the group that starts at ub0, then seeks back to ub0 with
    // the last layer's experts ready; false on failure (status set)
    bool b1_run_prefix(llama_memory_context_i * mctx, size_t ub0, ggml_status & status);
    // ends the B1 call (b1->end) and gives the MoE expert cache back if the call suspended it
    void b1_end(bool failed);
    bool b1_cache_graph_reset();
    void b1_debug_check_cache(const char * when); // LLAMA_B1_DEBUG_CHECK=1
    bool b1_cache_kept = false; // [B1SPLIT] layer-major beside the context expert cache: its layer graphs do not use it
    void b1_cache_resume();
    int64_t b1_final_rows(int64_t n_out, int64_t n_tok) const;

    // fork: opt-in prompt routing counts use layer IDs, never temporary B1 weight addresses.
    bool b1_cache_warm_enabled = false;
    bool b1_cache_collect = false;
    static bool b1_cache_collect_wanted();
    bool b1_cache_needs_refresh = false;
    bool b1_cache_profile_attempted = false;
    std::atomic<bool> b1_cache_device_pending{false};
    std::atomic<bool> b1_cache_device_active{false}; // F1: device expert dispatch is on (last prepare had ready > 0, none pending)
    void b1_cache_begin();
    ggml_tensor * b1_cache_user_node = nullptr;
    std::vector<std::vector<uint64_t>> b1_cache_counts;
    uint64_t b1_cache_readbacks = 0;
    int64_t b1_compute_submit_us = 0;
    // LLAMA_PP_LAYERS split of the B1 per-graph host time: input fill vs scheduler submit (input copies + launches)
    int64_t b1_pp_inputs_us = 0;
    int64_t b1_pp_submit_us = 0;
    static bool b1_cache_eval(ggml_tensor * tensor, bool ask, void * user_data);
    static bool og_checked_eval(ggml_tensor * tensor, bool ask, void * user_data); // fork (ONEGRAPH B1)
    struct b1_warm_job;
    bool b1_cache_warm_prepare(b1_warm_job & job);
    void b1_cache_profile_load();
    void b1_cache_warm();
    void b1_cache_device_prepare();
    // PP-1: refill thread state. pp_warm_async is set only while set_decode_phase_async() runs.
    std::thread pp_warm_thread;
    std::atomic<bool> pp_warm_pools_sized{false};
    std::atomic<bool> pp_warm_done{false};
    std::atomic<bool> pp_warm_failed{false};
    bool pp_warm_failed_peer = false; // a step of this helper context found the refill of its target failed
    std::atomic<bool> pp_warm_overlap_held{false};
    bool pp_warm_async = false;
    bool pp_overlap_pending_loan = false;
    bool pp_overlap_need_peer_resync = false;
    void pp_warm_start();

public:
    // in-call checkpoints (llama_state_seq_capture_arm)
    struct ckpt_write {
        ggml_tensor * t;
        size_t        offset;   // in the tensor
        size_t        size;
        size_t        blob_off; // in the blob
        int32_t       il;       // layer of the tensor
    };
    struct ckpt_capture {
        llama_pos n_tokens = 0; // copied after the ubatch whose last position is n_tokens - 1
        llama_pos pos_min  = -1;
        llama_pos pos_max  = -1;
        std::vector<uint8_t>    blob;   // the bytes state_seq_get_data(PARTIAL_ONLY) would write at that spot
        std::unique_ptr<llama_moe_output> blob_file;
        uint8_t * blob_data();
        const uint8_t * blob_data() const;
        size_t blob_size() const;
        std::vector<ckpt_write> writes; // where the blob's tensor rows come from
        std::vector<uint8_t>    layer_done;
        bool laid_out = false;
        bool failed   = false;
    };

    int32_t capture_arm(llama_seq_id seq_id, const llama_pos * n_tokens, int32_t n);
    int32_t capture_min_tail() const;
    size_t  capture_size() const { return ckpt_size_hint.load(std::memory_order_acquire); }
    bool    capture_select(int32_t k, llama_pos * pos_min, llama_pos * pos_max);

private:
    llama_seq_id              ckpt_seq   = -1;
    bool                      ckpt_armed = false; // set by capture_arm, consumed by the next decode
    int32_t                   ckpt_sel   = -1;
    std::vector<ckpt_capture> ckpt_caps;
    std::atomic<size_t>       ckpt_size_hint{0}; // largest laid-out capture blob, read by other threads

    // the recurrent memory whose PARTIAL_ONLY state the captures copy, nullptr when unsupported
    const llama_memory_recurrent * capture_mem() const;
    const llama_kv_cache *         capture_swa() const;
    // after a ubatch graph over layers [il0, il1) (il1 < 0: to the last layer) ran: copy the rows of a capture
    // whose spot this ubatch ends
    void capture_ubatch(const llama_ubatch & ubatch, int32_t il0, int32_t il1);

    // host buffer for the model output (logits and embeddings)
    std::unique_ptr<llama_moe_output> output_file;
    ggml_backend_buffer_ptr buf_output;

    // host buffer for the backend sampling outputs (sampled ids, and the optional logits/probs/candidates)
    // kept separate from buf_output so that installing/removing a backend sampler never reallocates the
    // (much larger) logits/embeddings block
    ggml_backend_buffer_ptr buf_sampling;

    // [SPLITOVL] two output sets so a queued verify window does not overwrite the window still being read: the
    // live members above always describe the set the last decode wrote, `stash` the other one. Off (enabled false)
    // unless llama_split_overlap_init() succeeded, and then nothing else in the context changes.
    struct {
        bool    enabled = false;
        int32_t active  = 0;    // slot whose outputs the live members hold
        struct {
            ggml_backend_buffer_ptr          buf_output;
            std::unique_ptr<llama_moe_output> output_file;
            buffer_view<float>               logits     = {nullptr, 0};
            buffer_view<float>               embd       = {nullptr, 0};
            buffer_view<float>               embd_nextn = {nullptr, 0};
            std::vector<buffer_view<float>>  embd_layer_inp;
            std::vector<int32_t>             output_ids;
            uint32_t                         n_outputs = 0;
        } stash;
        std::vector<ggml_backend_event_ptr> ev[2];     // one per GPU backend, recorded after the slot's decode
        std::vector<ggml_backend_t>         ev_backend;
        bool    recorded[2] = {false, false};
        uint64_t n_decodes = 0;
        // verify windows inside one decode (llama_split_overlap_set_window): the batch runs as ubatches of at most
        // `window` rows, pipelined over the cards; reading a row waits only for the window that holds it
        uint32_t window      = 0;
        bool     win_pending = false;                       // windows of the last decode not all waited yet
        bool     win_ok      = false;                       // the decode in progress records windows
        std::vector<int64_t> win_end;                       // per window: output rows [.., end)
        std::vector<std::vector<ggml_backend_event_ptr>> win_ev; // per window, per GPU backend (grown on demand)
        size_t   win_waited  = 0;                           // windows [0, win_waited) are done
        uint64_t n_win_reads = 0;                           // row reads served without a full synchronize
    } split_ovl;

    // largest number of output rows reserved so far; output_reserve() never sizes below it, so the pinned
    // buffers only ever grow (each growth is a cudaFreeHost/cudaMallocHost pair)
    uint32_t n_outputs_reserved = 0;
    bool output_buffer_reuse = true;
    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;
    bool layer_inp_dev_call         = false;
    bool pipe_inject_pending        = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;
    int64_t h_nextn_dev_batch_cap    = 0;
    bool h_nextn_dev_in_decode       = false;
    bool h_nextn_dev_write_cur       = false;
    bool h_nextn_dev_last_written    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // sticky KV-stream phase (llama_set_decode_phase). Does not change model math.
    enum llama_decode_phase decode_phase =
        LLAMA_DECODE_PHASE_AUTOMATIC;

    // one-shot tag for the next decode, and the tag of the decode in progress
    enum llama_decode_phase next_decode_phase = LLAMA_DECODE_PHASE_UNKNOWN;
    enum llama_decode_phase decode_call_phase = LLAMA_DECODE_PHASE_UNKNOWN;

    // #217 trunk map is lossy: install it only while decode_call_phase is GENERATION.
    // Prompt, untagged, and encode calls clear it. #215 draft keep (MTP) stays installed.
    // compute_splits copies the scheduler policy into thread-local storage on every
    // compute, and the CPU MUL_MAT_ID mask is rebuilt from that. The policy is not part
    // of the ggml graph or the CUDA graph key, so a reused graph cannot carry an old tag.
    void sync_moe_keep();
    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;
    bool hadamard_verified_stream = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
    // HOSTOVL LLAMA_HOST_LITE1: per graph result, whether its CPU part is lite (set when the graph is built)
    std::vector<std::pair<const void *, bool>> host_lite_res;
    bool host_lite_logged = false;
    // HOSTOVL LLAMA_DSPARK_EMBD_DEV: the device copy of the target's token embeddings (cparams.tok_embd_dev)
    ggml_context_ptr        embd_dev_ctx;
    ggml_backend_buffer_ptr embd_dev_buf;
    // Mirrored copy of ctx_other's Meta-split output head (cparams.output_dev) for DFlash/DSpine under -sm tensor.
    ggml_context_ptr        output_dev_ctx;
    ggml_backend_buffer_ptr output_dev_buf;
    // Single-card in-model MTP drafter under -sm tensor (GGML_TS_DRAFT_ONE_CARD=<dev index>):
    // reassembled split MTP weights + zero-copy aliases of MIRRORED Meta weights on one GPU.
    ggml_backend_dev_t                                     draft_one_card_dev = nullptr;
    ggml_context_ptr                                       draft_one_card_ctx;
    ggml_backend_buffer_ptr                                draft_one_card_buf;
    size_t                                                 draft_one_card_mirrored_bytes = 0;
    size_t                                                 draft_one_card_vocab_est_bytes = 0; // fit pass: shortlist bytes on that GPU
    size_t                                                 draft_one_card_aliased_count  = 0;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> draft_one_card_weights;
    // target Meta devices a single-card Gemma 4 assistant skipped; re-added if its shared KV was not all mirrored
    std::vector<ggml_backend_dev_t>                        draft_meta_skipped;

    // TREE1SEQ: dedicated lightweight scheduler for recurrent commit replay (declared after backends
    // so it is destroyed first; lazily created on first commit so off/chain runs allocate 0 bytes)
    ggml_backend_sched_ptr  tree_commit_sched;
    size_t                  tree_commit_sched_max_nodes = 0;

    // [SLOT_GAP] which part of a split reply step the ubatch is (-1: none was split so far)
    int  gap_ub    = -1;
    bool gap_plans = false;

    // LLAMA_UB_DRAFT_ROWS: the prompt rows were taken because they need no more than the draft model's prompt buffer
    bool ub_rows_in_draft_buffer = false;
    bool ub_memo_in_draft_buffer = false; // the same for ub_memo_rows

    // [VGRAPH-USERS] kept check-pass graphs with several slots: the shape of each plan slot and when it was used last
    std::array<uint64_t, 32> vg_shape = {};
    std::array<uint64_t, 32> vg_used  = {};
    uint64_t                 vg_clock = 0;

    // graphs run in the kept slots of check passes (LLAMA_SPEC_VGRAPH, _USERS) and of split draft steps (LLAMA_SLOT_GAP=3)
    struct { uint64_t check = 0, check_kept = 0, gap = 0, gap_kept = 0; } kept_graphs;
};
