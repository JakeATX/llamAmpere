#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "ggml-logit-filter.h"
#include "llama-arch.h"

#include <cctype>
#include <cstdio>
#include <mutex>
#include <set>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

// fork V1-GENERIC: the tuned graph family of the builder that `arch_name` is registered with (llama_model::graph_family), as an
// architecture name. Equal to arch_name when the architecture has its own builder; "" when the library does not know the name.
LLAMA_API std::string llama_arch_graph_family(const std::string & arch_name);
// whether that builder has the MTP draft graph (LLM_GRAPH_TYPE_DECODER_MTP, for the model's nextn layers)
LLAMA_API bool llama_arch_has_mtp_graph(const std::string & arch_name);
// ... and takes a model with this many MTP blocks
LLAMA_API bool llama_arch_mtp_graph_takes(const std::string & arch_name, uint32_t n_layers);
// fork V1-GENERIC: false with LLAMA_ARCH_BYNAME=0 (measurement only): every default chosen by a model's name is off (arch
// table rows and twins, the Qwen4 / Flash-Next runtime tables, the by-name drafter rows); structural rules stay.
LLAMA_API bool llama_arch_byname();

// Last load error recorded in llama_model_load() on the calling thread (empty on success or pre-load failure).
LLAMA_API const char * llama_model_last_load_error();

// fork: apply the queued memory copies/shifts now and wait for the device, so the source sequence may change
// afterwards. Invalidates graph outputs (logits, embeddings) of the last decode.
// Returns true on success, including when nothing was queued; false on failure.
LLAMA_API bool llama_memory_update(llama_context * ctx);

// Sequence whose copy-on-write page reservation failed during batch preparation, or -1.
LLAMA_API llama_seq_id llama_kv_cow_write_failure(llama_context * ctx);
LLAMA_API bool llama_kv_cow_enabled(llama_context * ctx);

// fork (gh-135 RAMTIER F1): the cgroup memory limit of this process (the tightest memory.max / memory.high, or
// memory.limit_in_bytes of cgroup v1, from its group up to the root) and the room left under it (limit - non-file usage), as the expert arena reads them.
// false = no limit found (no cgroup, no limit, LLAMA_RAM_AVAIL_SOURCE=meminfo, or not Linux): use /proc/meminfo alone.
LLAMA_API bool llama_host_ram_cgroup(uint64_t * limit, uint64_t * room);

// Borrowed outputs for one row, valid until the next decode, reserve, reorder, or state restore.
// Missing sampled arrays have zero counts. Candidates keep the full-vocabulary fallback.
struct llama_sampler_output {
    llama_token token = LLAMA_TOKEN_NULL;
    const float * probs = nullptr;
    const float * logits = nullptr;
    const llama_token * candidates = nullptr;
    const float * raw_logits = nullptr;
    uint32_t probs_count = 0;
    uint32_t logits_count = 0;
    uint32_t candidates_count = 0;
    uint32_t raw_logits_count = 0;
};

// Synchronizes this context once. Raw logits are returned only when CPU sampling needs them.
LLAMA_API llama_sampler_output llama_get_sampler_output_ith(struct llama_context * ctx, int32_t idx);

// fork HOSTCPU-2: optional LLAMA_BOOKKEEP_TIMING diagnostics, aggregated for all contexts of ctx's type
// (default target or MTP), for the life of this process. Disabled/null ctx returns zeros.
// Take before/after snapshots and subtract; concurrent reads are not a coherent transaction.
// Host times are inclusive diagnostics nested in phase/native round times; do not sum them.
// Copy time excludes its public wrapper's synchronize; release includes its nested synchronize.
// Copy calls include invalid/empty requests; bytes count completed copies only. Release calls
// include only validated file-backed reclaim attempts, excluding disabled/invalid early returns.
struct llama_bookkeep_context_perf {
    uint64_t sync_calls = 0;
    uint64_t sync_host_us = 0;
    uint64_t copy_calls = 0;
    uint64_t copy_bytes = 0;
    uint64_t copy_host_us = 0;
    uint64_t release_calls = 0;
    uint64_t release_host_us = 0;
    // The five detail intervals are disjoint within process_ubatch; sync/copy/release above
    // can overlap them. Memory includes decode's memory_update/init_batch and the ubatch's
    // apply/layout/maintenance before graph preparation. Graph preparation includes retries;
    // rebuild/reuse calls count attempts. Submission includes any backend input-copy waits,
    // not the complete asynchronous GPU execution. These fields do not partition all decode.
    uint64_t memory_init_layout_host_us = 0;
    uint64_t graph_prepare_host_us = 0;
    uint64_t set_inputs_host_us = 0;
    uint64_t peer_sync_host_us = 0;
    uint64_t graph_submit_host_us = 0;
    uint64_t graph_rebuild_calls = 0;
    uint64_t graph_reuse_calls = 0;
    // session, transition, input-copy, nested user-input-sync, CPU/GPU/other compute host time (us),
    // then CPU/GPU/other split counts (scheduler, during graph submission)
    uint64_t backend_submit[10] = {};
    // counter bucket these totals came from: 0 = default (target and every non-MTP context, e.g. a
    // separate draft model), 1 = MTP, -1 = disabled or null ctx. Two contexts with the same bucket share
    // one set of totals. Totals are process-wide: with several slots each slot's deltas include the others.
    int32_t bucket = -1;
};
LLAMA_API llama_bookkeep_context_perf llama_perf_bookkeep_context(const struct llama_context * ctx);

// fork HOSTCPU-2: optional CPU sampler detail (LLAMA_BOOKKEEP_TIMING=1); empty when off.
struct llama_sampler_child_perf {
    const char * name;
    int64_t time_us;
    uint64_t calls;
};
LLAMA_API std::vector<llama_sampler_child_perf> llama_perf_sampler_children(const struct llama_sampler * sampler);

// fork: Opt-in logical-batch MTP hidden staging. Returns -4 when the ordinary input path is required.
LLAMA_API bool llama_mtp_prefill_init(struct llama_context * target);
LLAMA_API void llama_mtp_prefill_reset(struct llama_context * target, llama_seq_id seq);
LLAMA_API int llama_mtp_prefill_decode(struct llama_context * draft, struct llama_context * target,
        struct llama_batch batch, const float * const * carry, uint32_t n_seq);

// [PREFILLFAST] LLAMA_MTP_B1_HANDOFF=1: the target stages each ubatch's hidden rows on its device and calls
// cb(user, first, count) after the ubatch (batch indices), so the helper can consume them before the next one.
// While a callback is set, rows of a staged ubatch other than its last are not copied to the host, except in the
// call's final ubatch; the callback must consume every staged range (llama_mtp_handoff_decode).
LLAMA_API bool llama_mtp_handoff_init(struct llama_context * target);
LLAMA_API void llama_set_ubatch_rows_callback(struct llama_context * target,
        void (*cb)(void * user, int32_t first, int32_t count), void * user);
// VERIFY-PRESTAGE: one-shot hook of the target's next verify ubatch (2..16 token rows of one sequence, every row an
// output). It runs after the ubatch's inputs are set and before its graph is submitted: cb(user, seq_id, pos0,
// n_tokens, tokens) may replace tokens[1..n_tokens-1] with valid ids and return true, and the context then uploads
// them (row 0 must stay). The caller of the decode must have built the batch with the same rows and positions.
// The hook is cleared when it fires; cb == NULL clears it. Returns false when the context cannot take the hook
// (only the Inkling 2 target graphs do), true otherwise.
typedef bool (*llama_verify_prestage_cb)(void * user, llama_seq_id seq_id, llama_pos pos0, int32_t n_tokens, llama_token * tokens);
LLAMA_API bool llama_set_verify_prestage(struct llama_context * target, llama_verify_prestage_cb cb, void * user);
LLAMA_API bool llama_mtp_handoff_ready(struct llama_context * target, int32_t first, int32_t count);
// copy one host row of the staged ubatch without reordering outputs (safe inside the target's decode call)
LLAMA_API bool llama_mtp_handoff_row(struct llama_context * target, float * dst, int32_t row);
// One sequence; token i reads the target row first + i - 1, token 0 reads carry when carry != NULL. -4 = use the host path.
LLAMA_API int llama_mtp_handoff_decode(struct llama_context * draft, struct llama_context * target,
        struct llama_batch batch, int32_t first, const float * carry);
// fork: Sequential MTP feedback. Start each draft round with use_previous=false and the accepted target hidden row.
// These calls keep helper hidden rows on device; get_embeddings_nextn does not return their output.
LLAMA_API bool llama_mtp_device_feedback_init(struct llama_context * draft);
LLAMA_API int llama_mtp_device_feedback_decode(struct llama_context * draft, struct llama_batch batch, bool use_previous);
// Supply step 0 hidden row directly from ctx_state_src->h_nextn_dev[src_row] on GPU (cleared after next decode; -1 disables).
// [GEMMA4-FB] test hook: continuation steps run from the staged row, and step-0 uploads that used the stream-ordered small upload
LLAMA_API void llama_mtp_device_feedback_stats(struct llama_context * draft, uint32_t * n_continue, uint32_t * n_small_upload, uint32_t * n_host_extract);
LLAMA_API void llama_mtp_device_feedback_set_src_row(struct llama_context * draft, int32_t src_row);
// Fused catch-up + step 0 decode: batch has 1..16 tokens with embd_state_row set and only the last token marked output;
// captures the single output hidden row into the device feedback buffer for subsequent steps (use_previous=true).
LLAMA_API int llama_mtp_device_feedback_decode_ext(struct llama_context * draft, const struct llama_batch_ext * batch);

// fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1: run the Qwen4exp MTP K/V prompt pass inside the target ubatch graph
// and crop skipped chunks before prompt_len - W down to the single carry row.
LLAMA_API bool llama_mtp_ingraph_can_use(struct llama_context * target, struct llama_context * draft);
LLAMA_API bool llama_mtp_ingraph_begin(struct llama_context * target, struct llama_context * draft,
        llama_seq_id seq_id, llama_pos pos0, int64_t keep_from, const float * carry_host,
        const llama_pos * ckpt_spots, int32_t n_ckpt_spots);
LLAMA_API void llama_mtp_ingraph_end(struct llama_context * target, bool ok, float * carry_out,
        int32_t * n_skipped_out, int32_t * n_kept_out);
LLAMA_API bool llama_mtp_ingraph_ckpt_carry(struct llama_context * target, int32_t idx, float * carry_out);
// [RTPORT] LLAMA_MTP_PIPELINE=1 (needs feedback): queue a 1-row helper step whose token is published later, so the
// next guess step is already on the card while the host samples the current one.
// pipe_decode with defer=false publishes batch.token[0] itself; with defer=true the step waits on the card for
// pipe_supply (or pipe_cancel). While a step waits, llama_synchronize and the output getters wait only for the step
// before it. pipe_step_ok synchronizes and returns false when the last step timed out (its outputs are garbage).
LLAMA_API bool llama_mtp_pipe_init(struct llama_context * draft);
LLAMA_API int  llama_mtp_pipe_decode(struct llama_context * draft, struct llama_batch batch, bool use_previous, bool defer);
LLAMA_API bool llama_mtp_pipe_supply(struct llama_context * draft, llama_token token);
LLAMA_API void llama_mtp_pipe_cancel(struct llama_context * draft);
LLAMA_API bool llama_mtp_pipe_step_ok(struct llama_context * draft);
// [RTPORT] LLAMA_PLE_HINT=1 (opt-in, qwen4exp lazily mapped PLE table only, else a no-op): the next decode on this
// target context will hold window[n_window - 1], preceded by window[0 .. n_window - 2] (newest last). Starts the page
// reads of that token's n-gram rows on a worker thread and returns at once.
LLAMA_API void llama_ple_hint(struct llama_context * target, const llama_token * window, int32_t n_window);
LLAMA_API bool llama_ple_hint_needed(const struct llama_context * target);
LLAMA_API void llama_ple_refresh_prefetch_budget(const struct llama_model * model);
// steps run, steps queued ahead of their token, queued steps released unused; false if off or stopped by a timeout
LLAMA_API bool llama_mtp_pipe_stats(struct llama_context * draft, uint64_t * n_steps, uint64_t * n_deferred, uint64_t * n_cancel);
// GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1, default OFF):
// Chains a 1-CTA GPU prep kernel + MTP draft step 0 directly behind target GPU verification on the draft stream
// (strictly in private scratch; never mutates committed KV cache or recurrent states), overlapping verify->host
// bookkeeping with the next cycle's MTP forward pass.
struct ggml_mtp_ahead_pq_input;
LLAMA_API bool llama_mtp_ahead_init(struct llama_context * draft, struct llama_context * target);
LLAMA_API bool llama_mtp_ahead_is_enabled(const struct llama_context * draft);
LLAMA_API bool llama_mtp_ahead_arm_verify(struct llama_context * target, llama_seq_id seq_id, llama_pos base_pos,
        llama_token tok_0, const llama_token * draft_ids, int32_t n_draft);
LLAMA_API bool llama_mtp_ahead_arm_verify_pq(struct llama_context * target, llama_seq_id seq_id, llama_pos base_pos,
        llama_token tok_0, const llama_token * draft_ids, int32_t n_draft,
        const struct ggml_mtp_ahead_pq_input * pq_in);
LLAMA_API bool llama_mtp_ahead_launch(struct llama_context * draft, struct llama_context * target, const float * host_carry_h);
LLAMA_API bool llama_mtp_ahead_in_flight(const struct llama_context * draft);
LLAMA_API bool llama_mtp_ahead_try_consume(struct llama_context * draft, llama_seq_id seq_id,
        int32_t actual_accepted, llama_token actual_anchor, llama_pos actual_draft_pos,
        int32_t n_cap, bool single_slot, bool stopped_or_eos, bool prefill_interrupted,
        bool grammar_or_mask_changed, bool vocab_or_sampler_changed, int32_t * out_sample_idx);
LLAMA_API void llama_mtp_ahead_discard(struct llama_context * draft, int32_t miss_reason);
LLAMA_API void llama_mtp_ahead_invalidate_carry(struct llama_context * draft);
LLAMA_API void llama_mtp_ahead_log_stats(const struct llama_context * draft, bool force);
// [SPLITOVL] LLAMA_SPLIT_OVERLAP=1 (default off): overlapped verify windows under -sm layer on 2+ cards.
// init returns false (and changes nothing) unless the flag is set, the model is layer split over 2+ devices, the
// scheduler is pipeline parallel and no backend sampler is attached. split_overlap_decode decodes into output slot
// 0 or 1 without waiting for the other slot's window; split_overlap_logits_ith waits for that slot's window only and
// returns the logits of batch index i of that window. A slot's rows stay valid until the next decode into the same
// slot. Rollback after a miss: llama_synchronize(), then llama_memory_seq_rm (the rollback ring must hold both
// windows, i.e. n_rs_seq >= the two windows' rows minus one).
LLAMA_API bool    llama_split_overlap_init(struct llama_context * ctx);
LLAMA_API int32_t llama_split_overlap_decode(struct llama_context * ctx, struct llama_batch batch, int32_t slot);
LLAMA_API bool    llama_split_overlap_wait(struct llama_context * ctx, int32_t slot);
LLAMA_API float * llama_split_overlap_logits_ith(struct llama_context * ctx, int32_t slot, int32_t i);
// verify windows inside one llama_decode (after a successful init): a single-sequence batch longer than n_rows runs
// as ubatches of at most n_rows rows, pipelined over the cards, and llama_get_logits_ith(i) waits only for the
// window holding row i (the last window's read synchronizes fully). 0 = off. false if split overlap is not on.
LLAMA_API bool    llama_split_overlap_set_window(struct llama_context * ctx, int32_t n_rows);

LLAMA_API bool    llama_context_uses_pipeline_parallel(const struct llama_context * ctx);
LLAMA_API bool    llama_context_vgraph_enabled(const struct llama_context * ctx);
// LLAMA_SPEC_VGRAPH_WIDE=2 and a context whose wide verify graphs (16, 24, 32 rows) the caller should try and decide on
LLAMA_API bool    llama_context_vgraph_wide_trial(const struct llama_context * ctx);
LLAMA_API void    llama_context_set_vgraph_wide(struct llama_context * ctx, bool on);

// [INKCACHEUX] a request finished on ctx: with LLAMA_MOE_CACHE_REQ_STATS=1 logs that request's MoE cache hits,
// misses and uploads (WARN level); with LLAMA_MOE_CACHE_HEAT set, saves the expert heat profile (at most every
// LLAMA_MOE_CACHE_HEAT_SAVE_S seconds). No-op without a MoE cache or with both unset.
LLAMA_API void    llama_moe_cache_request_end(struct llama_context * ctx);

// fork: width 0 resets the view and returns whether tracking is enabled. Register each linear span by batch index with kept 0, then report its kept count including the root.
LLAMA_API bool    llama_moe_cache_verify(struct llama_context * ctx, int32_t root, int32_t width, int32_t kept);

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Tokenizer identity used to pick a built-in draft vocabulary shortlist (--spec-draft-vocab-map auto):
// FNV-1a 64 over every token string and BPE merge, see src/llama-mtp-vocab-builtin.h.
LLAMA_API uint64_t llama_model_tokenizer_fingerprint(const struct llama_model * model);

// true when an MTP draft context given `vocab_map` would find a draft-only word list, judged from the model file's
// metadata alone (before any load): a map file, or an "auto" form with a built-in list for this tokenizer.
// by_tokenizer: count the list a model without one of its own takes from its tokenizer (LLAMA_DRAFT_LIST_TOKENIZER=1)
struct gguf_context;
LLAMA_API bool llama_draft_list_known(const struct gguf_context * meta, const char * vocab_map, bool by_tokenizer);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Rows of the largest ubatch of the last decode call, and in n_tokens (may be null) the tokens of that call
LLAMA_API int32_t llama_last_call_ubatch(const struct llama_context * ctx, int32_t * n_tokens);

// fork: use the same Nano tail selection for tensor marking, graph construction and cache keys.
LLAMA_API bool llama_model_nano_hc_tail_enabled(const llama_model * model);

struct llama_moe_tensor_info {
    enum ggml_type type;
    size_t expert_size;
    int64_t n_input;
    int64_t n_output;
    int64_t n_expert;
    // Transformer block index parsed from the tensor name ("blk.<N>..."),
    // or -1 when the layer cannot be determined.
    int64_t layer;
};

LLAMA_API size_t llama_model_get_moe_tensor_info(
        const struct llama_model * model,
        struct llama_moe_tensor_info * info,
        size_t capacity);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

// The model's own weight tensor called <name> (the one in its weights buffer), or NULL. Tools that meet a scheduler
// copy of a host weight ("<backend>#<name>#<copy>", made when a GPU runs the op of a CPU-resident weight) use it to
// reach the weight itself.
LLAMA_API struct ggml_tensor * llama_model_get_weight_tensor(const struct llama_model * model, const char * name);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// What the prompt rows above 512 of a boot reserve that llama_context_params.n_ubatch_reserve enlarged take on the device
// outside the compute buffer (0 = no such rows). For the memory fit.
LLAMA_API size_t llama_get_ub_reserve_pool_bytes(const struct llama_context * ctx);

// LLAMA_FIT_CACHE_MARGIN=1: device memory the driver takes only behind a long text, after everything has been fitted. It is the stack
// ("local memory") of a kernel for every thread the card can run. Measured with Muse-Glimmer 30B behind 99,460 tokens on an RTX 3090 Ti:
// 44 MiB at the first launch of the general attention kernel (384 bytes a thread), 46 MiB in all. The cache gives up cells behind it, so only
// what then lacks below the margin is counted here, up to the next page a layer (26 MiB). A kernel of the same
// stack launched at the start with one thread took nothing. The memory fit and the tiered KV cache leave this much free beside their margin.
static constexpr size_t LLAMA_LATE_DRIVER_BYTES = 48ull << 20;

// A tiered KV cache that is wholly on a card of this size starts to move its oldest cells to host memory when less than this is free
// dev: with what llama_kv_tier_set_keep_free() asks for on this card beyond the reserve
LLAMA_API size_t llama_kv_tier_spill_line(int64_t total_vram_bytes, ggml_backend_dev_t dev = nullptr);

// Unmapped Stage 1 Dynamic Tiered KV growth bytes per device buffer type (full Stage 1 KV minus boot-mapped pages).
LLAMA_API std::map<ggml_backend_buffer_type_t, size_t> llama_get_kv_tier_unmapped_growth(const struct llama_context * ctx);

// Device memory the sparse attention index of this context holds, per buffer type. A context without memory of its own (no_alloc)
// allocates it all the same while its graphs are reserved, so the free memory read beside it is lower by that much.
LLAMA_API std::map<ggml_backend_buffer_type_t, size_t> llama_get_lsa_held_bytes(const struct llama_context * ctx);

// LLAMA_FIT_COUNT_GROWTH=1 (off until tested): the memory fit counts what a full context needs, not what its start needs: the cells a
// tiered KV cache keeps on the card at least, the metadata of every record, and the sparse attention index by its own size.
// 2: and with several users and no -c the whole cache, so that no cell crosses the bus.
LLAMA_API bool llama_fit_count_growth();

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// fork: full-vocabulary confidence for sequential Nano MTP drafting.
LLAMA_API void  llama_mtp_set_confidence(struct llama_context * ctx, bool enabled);
LLAMA_API float llama_mtp_get_confidence(struct llama_context * ctx, int32_t idx);

// llama_set_embeddings_nextn, llama_set_nextn_layer_offset: declared in llama.h since the v1.0 merge

// What the memory fit measured on the fullest card besides weights and caches (compute buffer, drafter), 0 = not measured.
// --kv-tier auto keeps this and 512 MiB free where that is more than its fixed 2 GiB; dry runs of the fit do not read it.
LLAMA_API void   llama_kv_tier_set_compute(size_t bytes);
// device memory an automatically sized MoE cache must leave free (the fit's measured compute buffer + margin), 0 = no limit
LLAMA_API void   llama_moe_cache_set_auto_keep_free(size_t bytes);

// the sparse-attention map that a card preset chose and a model load dropped, nullptr if none
LLAMA_API const char * llama_lsa_dropped_map();
LLAMA_API size_t llama_moe_cache_get_auto_keep_free(void);
// (ONEKEEP) --fit-target as the user gave it, in MiB (0 = the default): the expert cache never keeps less than it free
LLAMA_API void   llama_moe_cache_set_keep_target(size_t mib);
LLAMA_API size_t llama_kv_tier_compute();
// The fit could not place the whole cache of the asked context beside the layers: --kv-tier auto then moves old cells to
// host memory, even where its own limit would still call the cache small enough.
LLAMA_API void   llama_kv_tier_set_fit_short(bool on);
LLAMA_API bool   llama_kv_tier_fit_short();
// Memory the user wants to stay free on each card (--fit-target). A cache with old cells in host memory keeps the larger of
// this and its own reserve free, as far as the card has it. An explicit LLAMA_KV_TIER_RESERVE_MIB wins. 0 = the reserve alone.
// Each card has its own value; dev = nullptr forgets them all.
LLAMA_API void   llama_kv_tier_set_keep_free(ggml_backend_dev_t dev, size_t bytes);
// Why the last fit with llama_kv_tier_set_fit_short(true) did not move cells: the host memory they need and what is there
// beyond the part kept free, in bytes (need = 0: it was not the host memory; have < 0: unknown).
LLAMA_API void   llama_kv_tier_set_host_short(int64_t need, int64_t have);
LLAMA_API void   llama_kv_tier_get_host_short(int64_t * need, int64_t * have);

LLAMA_API bool llama_model_supports_mtp_chain(const struct llama_model * model);

// fork: the draft rounds of this model's own MTP block can keep their hidden rows on the card (see llama_model::mtp_rounds)
LLAMA_API bool llama_model_mtp_rounds(const struct llama_model * model);
// a layer adds a bias to its keys: TurboQuant types lose far more on such keys
LLAMA_API bool llama_model_attn_k_bias(const struct llama_model * model);

// True when this context can run batched multi-slot chained MTP drafting (LLAMA_MTP_BATCH_DRAFT=1):
// Qwen3.5 MTP context with unified KV cache, plain mask (no fused_kv_rows), causal attention,
// and no embeddings/training/pipeline-parallel.
LLAMA_API bool llama_supports_mtp_batch_draft(const struct llama_context * ctx);

// Effective logit row width seen by in-graph MTP chain sampling (min of shortlist/sub-head/full head).
LLAMA_API int32_t llama_mtp_chain_vocab_limit(const struct llama_context * ctx);

// True only for architectures whose "draft" is a same-position early-exit of the
// target's own trunk (gemma4-assistant), where every drafted token in a round shares
// llama_pos n_past. A dedicated trained NextN/MTP head (qwen35, qwen4exp, deepseek, ...)
// still needs an incrementing position per draft step even when it shares KV memory
// with the target (no separate -md model given).
LLAMA_API bool llama_model_uses_shared_position_draft(const struct llama_model * model);

// Run the DECODER_MTP graph in chained mode: the batch's first row carries the
// real (token, h) inputs and each following row's inputs come from the previous
// row's in-graph argmax and hidden state. One decode drafts n_tokens tokens.
LLAMA_API void llama_set_mtp_chain(struct llama_context * ctx, bool value);

// [#69] Sampled chain: top_k > 0 makes each chain step draw its token in-graph from the draft sampler chain
// top_k -> top_p -> min_p -> temperature, with u[j] (in [0, 1), drawn by the caller) as the inverse-CDF
// uniform of step j. Chain rows become LLAMA_MTP_CHAIN_ROW(top_k) floats (llama-mtp-chain-sample.h), and the
// caller re-derives each step with llama_mtp_chain_rederive. top_k <= 0 restores the argmax chain. n_u must
// cover the chain rows of the next decode. top_k <= LLAMA_MTP_CHAIN_TOP_K_MAX, temp > 0.
LLAMA_API void llama_set_mtp_chain_sampling(struct llama_context * ctx, int32_t top_k, float temp, float top_p, float min_p,
                                            const float * u, int32_t n_u);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// llama_get_embeddings_nextn, llama_get_embeddings_nextn_ith: declared in llama.h since the v1.0 merge

// Release completed file-backed rows from RAM; later getters retain the original bytes.
extern "C" LLAMA_API bool llama_release_embeddings_nextn(struct llama_context * ctx, int32_t first, int32_t count);

// Copy unmasked rows without exposing the backing storage to the MTP driver.
extern "C" LLAMA_API bool llama_copy_embeddings_nextn(struct llama_context * ctx, float * dst, int32_t first, int32_t count);

// layer_inp getters/setters, llama_supports_embd_row, llama_batch_ext_add_embd_row, llama_get_ctx_other,
// llama_set/get_embeddings_nextn_dev/_rows, llama_set_ctx_state_src (was llama_set_embd_state_src),
// llama_batch_ext_set_embd_state_row: declared in llama.h since the v1.0 merge

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

//
// backend sampling on row blocks (speculative verification)
//

// True if the sampler (or every member of a chain) can run its backend graph on a [n_cand, n_rows] block,
// i.e. sample all output rows of a sequence (speculative verification) in one graph and return only ids.
LLAMA_API bool llama_sampler_backend_supports_rows(const struct llama_sampler * sampler);

// True if the chain has been initialized on a backend (llama_set_sampler) and every member runs there.
LLAMA_API bool llama_sampler_chain_is_backend(const struct llama_sampler * sampler);
// supports_rows, and (for a chain) every sampler was offloaded by backend_init: safe for multi-row sampling
LLAMA_API bool llama_sampler_backend_rows_ready(const struct llama_sampler * sampler);

// [V082-TOOLSAMP] LLAMA_SAMPLER_TOOL_GPU=1 (default ON; =0 kill switch): keeps GPU top-K / greedy sampling
// active for tool-calling / JSON grammars, reasoning budgets, and multi-row speculative penalties.
LLAMA_API bool llama_sampler_tool_gpu_enabled(void);

// Grammar inspection & packed 32-bit allowed-token bitmask builder (bit b of word w == 1 iff token 32*w+b is allowed).
LLAMA_API bool llama_sampler_grammar_is_awaiting_trigger(const struct llama_sampler * smpl);
LLAMA_API bool llama_sampler_grammar_fill_bitmask(const struct llama_sampler * smpl, uint32_t * bitmask, int32_t n_vocab);

// Multi-row speculative penalties support: pass the upcoming linear verify draft tokens [d_0..d_{n_draft-1}]
// to any penalties sampler inside a backend sampler chain, and export current penalties state for on-demand GPU fallback.
LLAMA_API bool llama_sampler_chain_set_verify_draft(struct llama_sampler * chain, const llama_token * draft, size_t n_draft);
LLAMA_API bool llama_sampler_penalties_export_state(
        const struct llama_sampler * smpl,
                           int32_t * n_vocab_out,
                             float * repeat_out,
                             float * freq_out,
                             float * present_out,
                           int32_t * ids_out,
                           int32_t * counts_out,
                           int32_t   cap,
                           int32_t * n_active_out);

// Mark/query a backend sampler chain as requiring full unpruned logits (e.g. grammar/rbudget fallback).
LLAMA_API void llama_sampler_chain_set_needs_full_logits(struct llama_sampler * chain, bool needs_full);
LLAMA_API bool llama_sampler_chain_needs_full_logits(const struct llama_sampler * chain);

// fork: set before backend initialization. The export layout is fixed for the lifetime of an attached chain.
// LLAMA_SAMPLE_IDS=1 enables single-row export of the sampled id and its raw logit for the NaN guard.
LLAMA_API bool llama_sample_ids_enabled(void);
LLAMA_API void llama_sampler_chain_set_ids_only(struct llama_sampler * chain, bool ids_only);
LLAMA_API bool llama_sampler_chain_ids_only(const struct llama_sampler * chain);

// Apply only samplers [start_idx .. chain_n) of a CPU sampler chain (used when GPU topk_backend already applied
// leading logit-bias and/or penalties on the card).
LLAMA_API void llama_sampler_chain_apply_from(struct llama_sampler * chain, int32_t start_idx, llama_token_data_array * cur_p);

// On-demand single-row GPU grammar-bitmask + optional finite-bias + optional penalties + top-K (top_k > 0) or
// greedy argmax (top_k == 0) directly on the last decoded GPU logits row (zero full-vocab D2H).
LLAMA_API bool llama_context_sample_row_masked_gpu(
        struct llama_context * ctx,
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

// On-demand single-row raw logits D2H fallback for row idx (used only if GPU masked fallback is unavailable).
LLAMA_API bool llama_context_get_logits_row_on_demand(
        struct llama_context * ctx,
                     int32_t   idx,
                       float * dst,
                     int32_t   n_vocab);

// One-shot tag for the next llama_decode() on ctx. The call reads it on entry and
// resets it to LLAMA_DECODE_PHASE_UNKNOWN when it returns, including on error.
// UNKNOWN (0, same value as LLAMA_DECODE_PHASE_AUTOMATIC) means no tag. Encoder
// entry points ignore it. This does not change llama_set_decode_phase().
// The #217 trunk keep map is applied only when the tag is GENERATION.
LLAMA_API void llama_set_next_decode_phase(struct llama_context * ctx, enum llama_decode_phase phase);

// One-shot hint for the next llama_decode() on ctx: the prompt rows (all sequences) that later calls of the same
// prompt will add after it. The context then plans its compute buffers once for the depth the prompt reaches,
// instead of re-planning them on every ubatch while the KV grows (opt-in: LLAMA_PROMPT_PLAN=1). 0 = no hint.
// Read on entry of the next llama_decode() and cleared when it returns.
LLAMA_API void llama_set_next_prompt_rows(struct llama_context * ctx, int32_t n_rows_after);

// PP-1 (LLAMA_PP_OVERLAP=1, off by default): like llama_set_decode_phase(GENERATION), but the expert
// cache refill that follows a long prompt runs on a helper thread. It returns once every cache pool has
// its final size, so the caller can run the MTP helper's catch-up while the expert copies stream in.
// Without the flag, or for any other phase, it is llama_set_decode_phase(). Every later decode, phase
// change and state save/load of this context waits for the refill first; llama_prompt_warm_join()
// waits explicitly and returns false if the refill failed.
LLAMA_API void llama_set_decode_phase_async(struct llama_context * ctx, enum llama_decode_phase phase);
LLAMA_API bool llama_prompt_warm_join(struct llama_context * ctx);

// whether the last error a step of this helper context threw was the failed refill of its target's expert cache (read once)
LLAMA_API bool llama_target_refill_failed(struct llama_context * ctx);
LLAMA_API bool llama_prompt_overlap_enabled(void);

// Expert keep map parser (#217, --moe-keep-map): "N" (every layer) or a comma list of "L:N", "A-B:N", "*:N".
// keep_layer is empty when no explicit layer is listed; otherwise it has n_layer entries (-1 = keep every expert).
// Returns false and sets error on bad input.
#include <string>
#include <vector>
LLAMA_API bool llama_parse_moe_keep_map(const char * text, int32_t n_layer, int32_t & keep_default,
                                        std::vector<int32_t> & keep_layer, std::string & error);

// Planned cached verify limit, available before deferred tables are initialized; zero without a provider.
LLAMA_API int32_t llama_moe_cache_decode_capacity(const struct llama_context * ctx);
// [XBYTE] (LLAMA_SPEC_XBYTE=1, default off) cumulative MoE cache counters of decode lookups (<= 8 rows) split by row
// index: row r is charged the experts it selects that were not resident and not selected by an earlier row of the same
// lookup (misses, bytes that lookup copies for it) and the layer lookups that contained it. Arrays of n_rows (rows past 8
// read 0). Read after decode synchronization. False without a cache, on EP2 (separate per-card LRUs), or with the flag off.
LLAMA_API bool    llama_moe_cache_xbyte_row_stats(const struct llama_context * ctx, uint64_t * misses, uint64_t * bytes,
                                                  uint64_t * lookups, int32_t n_rows);
// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

// fork: called before every ubatch of a decode except the first (ordinary path; not the layer-major B1 path).
// Returning true stops the decode before that ubatch: its positions are removed from memory, earlier ubatches stay,
// and llama_decode returns 2. nullptr clears it. Used by the server to stop a long prompt read of a cancelled request.
LLAMA_API void llama_set_ubatch_abort_callback(struct llama_context * ctx, bool (*cb)(void * user), void * user);
// true when the context's recurrent or hybrid memory uses GDN ingredient replay (--gdn-replay)
LLAMA_API bool llama_gdn_replay_enabled(const struct llama_context * ctx);

// fork: on/off switch value. "0" = off, "1" = on, unset or empty = def, anything else = def and *bad.
static inline bool llama_env_01_from(const char * v, bool def, bool * bad) {
    const bool set = v != nullptr && v[0] != '\0';
    const bool on  = set && v[0] == '1' && v[1] == '\0';
    const bool off = set && v[0] == '0' && v[1] == '\0';
    if (bad != nullptr) {
        *bad = set && !on && !off;
    }
    return on || (!off && def);
}

// the same for an environment variable, with one warning per name for a value that is not 0 or 1
inline bool llama_env_01(const char * name, bool def) {
    const char * v = std::getenv(name);
    bool bad = false;
    const bool res = llama_env_01_from(v, def, &bad);
    if (bad) {
        static std::mutex mtx;
        static std::set<std::string> warned;
        std::lock_guard<std::mutex> lock(mtx);
        if (warned.insert(name).second) {
            std::fprintf(stderr, "warning: %s='%s' ignored (expected 0 or 1); using %d\n", name, v, def ? 1 : 0);
        }
    }
    return res;
}

// fork (ELASTICMEM): shared case-insensitive parser for LLAMA_ELASTIC_KV_MU (0/off/false/no = off,
// 1/on/true/yes = on, unset = default: off on Windows until VMM probe + Windows smoke exist, on elsewhere).
static inline bool llama_elastic_kv_mu_enabled(bool * explicit_out = nullptr) {
    if (const char * e = std::getenv("LLAMA_ELASTIC_KV_MU"); e != nullptr && e[0] != '\0') {
        std::string v(e);
        for (char & c : v) { c = (char) std::tolower((unsigned char) c); }
        if (v == "0" || v == "off" || v == "false" || v == "no") { if (explicit_out) { *explicit_out = true; } return false; }
        if (v == "1" || v == "on"  || v == "true"  || v == "yes") { if (explicit_out) { *explicit_out = true; } return true; }
    }
    if (explicit_out) { *explicit_out = false; }
#if defined(_WIN32)
    return false;
#else
    return true;
#endif
}

// total bytes of host-resident routed MoE experts (used by common auto-ub sizing for Qwen4 streaming)
LLAMA_API size_t llama_model_host_expert_bytes(const struct llama_model * model);

// fork (MOESTREAM): LLAMA_MOE_STREAM_ANY=1 and the expert tensors let the prompt expert streamer serve this model
LLAMA_API bool llama_model_moe_stream_by_structure(const struct llama_model * model);
LLAMA_API bool llama_context_moe_stream_on(const struct llama_context * ctx); // the prompt expert streamer exists

// true (once) if a no-alloc measurement since the last call put a weight on the CPU that no buffer can run
LLAMA_API bool llama_model_take_cpu_unsupported_measured();
// total bytes of all routed MoE experts (host + GPU, looped layers counted once)
LLAMA_API size_t llama_model_total_expert_bytes(const struct llama_model * model);
LLAMA_API bool   llama_model_is_nano(const struct llama_model * model);
LLAMA_API bool   llama_model_nano_b1_eligible(const struct llama_model * model, const struct llama_context_params * cparams);
LLAMA_API bool   llama_context_nano_b1_eligible(const struct llama_context * ctx);
// bytes of open SJ-KVaRN rows in an exact checkpoint taken after an ubatch of n_new more cells (0: another cache)
LLAMA_API size_t llama_sj_kvarn_open_bytes(struct llama_context * ctx, llama_seq_id seq_id, uint32_t n_new);
// [CKPTBACK] The largest n for LLAMA_STATE_SEQ_FLAGS_BACK(n) on seq_id now; seq_id < 0: what the memory can keep. 0: not possible
LLAMA_API int32_t llama_state_seq_back_max(const struct llama_context * ctx, llama_seq_id seq_id);
// [CKPTASYNC] The state of seq_id with these flags is about the size of the first checkpoint: make the host buffer it is copied through now
LLAMA_API void    llama_state_seq_async_reserve(struct llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags);
// [SJLAZY] An exact checkpoint saved with LLAMA_STATE_SEQ_FLAGS_SJ_LAZY leaves its open rows, cells [lo, hi), in the ring of the
// cache. The caller copies those that are about to be overwritten to host memory (each once, whatever number of checkpoints
// need it) and hands them back before it loads such a checkpoint.
// `life`: a number that changes when the ring no longer continues what it held (clear, load, copy).
struct llama_sj_kvarn_rows {
    int32_t         from, to; // cells [from, to)
    const uint8_t * data;     // per layer the K rows, then the V rows
};
// The open rows of seq_id now; false: another cache, or its rows cannot be left where they are
LLAMA_API bool    llama_sj_kvarn_rows_open(struct llama_context * ctx, llama_seq_id seq_id, uint64_t * life, int32_t * lo, int32_t * hi);
// How many cells can follow in seq_id before the row of cell lo is overwritten; < 0: it is gone
LLAMA_API int32_t llama_sj_kvarn_rows_left(struct llama_context * ctx, llama_seq_id seq_id, uint64_t life, int32_t lo);
// Rows [from, to) from the ring: the bytes needed (dst == nullptr) or written, 0: they are not all there
LLAMA_API size_t  llama_sj_kvarn_rows_get(struct llama_context * ctx, llama_seq_id seq_id, uint64_t life, int32_t from, int32_t to, uint8_t * dst, size_t size);
// Before llama_state_seq_set_data_ext of a checkpoint with open rows [lo, hi): rows [lo, next) back into the ring, from `rows`
// (ascending); [next, hi) must still be there. False: not possible, nothing was changed
LLAMA_API bool    llama_sj_kvarn_rows_put(struct llama_context * ctx, llama_seq_id seq_id, uint64_t life, int32_t lo, int32_t hi, int32_t next,
        const struct llama_sj_kvarn_rows * rows, size_t n_rows);
// The checkpoint with its rows, as saved without the flag, for a file: the bytes needed (dst == nullptr) or written, 0: rows missing
LLAMA_API size_t  llama_sj_kvarn_ckpt_join(const uint8_t * data, size_t size, int32_t lo, int32_t hi,
        const struct llama_sj_kvarn_rows * rows, size_t n_rows, uint8_t * dst, size_t dst_size);
LLAMA_API bool   llama_nano_b1_mu_enabled(void);
LLAMA_API int64_t llama_nano_b1_mu_min_tokens(void);
LLAMA_API bool   llama_nano_b1_mu_yield_writers(void);
LLAMA_API int64_t llama_nano_b1_tail_tokens(void); // default tail checkpoint rung of the layer-major path, 0 = off
LLAMA_API bool   llama_nano_b1_full_tail_enabled(void); // LLAMA_B1_FULL_TAIL: the layer-major call may run to the prompt end
// true = skip the end checkpoint 4 tokens before the prompt end and let this call run to the end (see llama_b1::should_sweep_full_tail)
LLAMA_API bool   llama_nano_b1_full_tail_sweep(bool b1_eligible, bool ckpt_reply, bool need_embd, bool warm,
                                               int64_t eval_cache_end, int64_t call_tokens);
LLAMA_API int64_t llama_nano_b1_mu_writer_min_tokens(void);
LLAMA_API int64_t llama_nano_b1_mu_pass_tokens(int64_t remaining); // rows of the next pass, 0 = no cap
LLAMA_API bool   llama_model_nano_anon_loaded(const struct llama_model * model);   // the Nano auto default loaded the experts into anonymous (pinnable) memory
LLAMA_API bool   llama_context_og_active(const struct llama_context * ctx);        // a ONEGRAPH expert cache is live in this context // Nano 95B-A7B only (not Flash); see llama-model.h

// self-draft: a suffix LoRA lets the target model draft for itself, see src/llama-selfdraft.h
struct llama_selfdraft_info {
    int32_t     mask_token_id = -1;
    int32_t     width         = 0; // mask rows the adapter was trained with, 0 = unknown
    int32_t     rank          = 0;
    float       alpha         = 0.0f;
    std::string mode;              // "onepass", "twopass" or empty
};

// false: the adapter has no self-draft metadata
LLAMA_API bool llama_adapter_selfdraft_info(const struct llama_adapter_lora * adapter, struct llama_selfdraft_info * info);

// rows of the largest decode for drafts of up to n_draft_max tokens: n_batch, n_ubatch and n_outputs_max must hold them
LLAMA_API int32_t llama_selfdraft_n_rows(int32_t n_draft_max, bool two_pass);

// Turn self-draft on for a context with n_seq_max = 1. The adapter must outlive it and must not be set with llama_set_adapters_lora.
// Returns an empty string, or the reason why the target, the context or the adapter cannot run it (nothing is changed then).
LLAMA_API std::string llama_selfdraft_init(struct llama_context * ctx, const struct llama_adapter_lora * adapter, int32_t n_draft_max, bool two_pass);
LLAMA_API void        llama_selfdraft_free(struct llama_context * ctx);

// Draft up to n_max tokens that follow id_last, the last sampled token, not decoded yet, at position pos0.
// one-pass: takes them from the draft rows of the previous round and lets the next decode, which must be
// [id_last, drafts ...] at pos0 with all outputs, carry the draft rows of the round after it. 0 on the first round.
// two-pass: runs the draft pass now.
// Returns the number of drafts, or < 0 on error.
LLAMA_API int32_t llama_selfdraft_draft(struct llama_context * ctx, llama_seq_id seq_id, llama_token id_last, llama_pos pos0, llama_token * out, int32_t n_max);

// [DEVACCEPT] true when LLAMA_SPEC_DEV_ACCEPT=1 is set (opt-in device-side accept & async next-round upload)
LLAMA_API bool llama_spec_dev_accept_is_enabled();
// true when llama_synchronize_hold(ctx, true) is currently active on ctx
LLAMA_API bool llama_synchronize_is_held(const struct llama_context * ctx);

// [BLF] Single-sync batched GPU logit filter (top_k<=256, leading min_p, leading top_p, <=32 rows).
// Attaching/detaching does NOT trigger sched_need_reserve or graph rebuild.
struct llama_logit_filter_config {
    uint32_t mode     = GGML_BLF_MODE_NONE; // ggml_blf_mode
    int32_t  top_k    = 0;
    int32_t  min_keep = 1;
    float    top_p    = 1.0f;
    float    min_p    = 0.0f;
    int32_t  n_bans   = 0;
    int32_t  bans[GGML_BLF_MAX_BANS] = {};
};

struct llama_logit_filter_row_view {
    int32_t         count     = 0; // >0: valid survivors; -1: overflow/fallback needed; 0: not filtered
    uint32_t        flags     = 0; // ggml_blf_flags
    float           max_logit = 0.0f;
    const int32_t * ids       = nullptr;
    const float   * logits    = nullptr;
};

// The rows a loaded control vector acts on: with limited, only those whose first sequence and position are in one of the
// ranges, until the next call. limited = false (the default): every row. A batch without such a row runs the graph of a
// context without a vector. The caller sets the ranges before each llama_decode that needs other ones.
struct llama_cvec_row_range {
    llama_seq_id seq_id;
    llama_pos    p0; // first position
    llama_pos    p1; // one behind the last
};
LLAMA_API void llama_set_adapter_cvec_rows(struct llama_context * ctx, bool limited, const struct llama_cvec_row_range * ranges, size_t n_ranges);

// after a failed decode: its compute buffers may be gone, so the next decode reserves them again
LLAMA_API void llama_reserve_again(struct llama_context * ctx);

// tests only: let the n-th decode (or buffer reserve) of this context from now on fail, 1 = the next one, 0 = off.
// by_throw: it throws, as a reserve that does not fit; otherwise the decode returns -2
LLAMA_API void    llama_test_fail_nth(struct llama_context * ctx, int32_t n, bool by_throw);
LLAMA_API int32_t llama_test_fail_left(const struct llama_context * ctx); // 0 = it has failed, or off

LLAMA_API bool llama_logit_filter_supported(const struct llama_context * ctx);
LLAMA_API bool llama_set_logit_filter(struct llama_context * ctx, llama_seq_id seq_id, const struct llama_logit_filter_config * cfg);
LLAMA_API struct llama_logit_filter_row_view llama_get_logit_filter_row_ith(struct llama_context * ctx, int32_t idx);

// Layer-by-layer streaming calibration API (llama-amp-cal --stream-layers).
// Executes only the embedding step, a single Transformer layer [il, il+1), or the final norm+head
// using cached F32 hidden states passed via llama_batch::embd, so only one layer's weights and KV
// slice need to reside on GPU at a time (zero ABI change to llama_context_params).
enum llama_cal_slice_mode {
    LLAMA_CAL_SLICE_OFF   = 0,
    LLAMA_CAL_SLICE_EMBED = 1,
    LLAMA_CAL_SLICE_LAYER = 2,
    LLAMA_CAL_SLICE_HEAD  = 3,
};

LLAMA_API bool llama_cal_set_layer_slice(
        struct llama_context * ctx,
        enum llama_cal_slice_mode mode,
        int32_t layer_idx,
        float * h_out_buf,
        size_t  h_out_cap_floats,
        int32_t * out_rows_written);

// Creates a llama_context whose KV cache allocates only `kv_layer_idx` (when >= 0) to slash VRAM by n_layer x.
// Pass kv_layer_idx = -1 for normal full-model KV allocation.
LLAMA_API struct llama_context * llama_cal_init_layer_context(
        struct llama_model * model,
        struct llama_context_params params,
        int32_t kv_layer_idx);

// Collects all unique weight tensors belonging to layer `layer_idx` (or output_norm/output when layer_idx == n_layer)
// for single-layer GPU staging during streaming calibration.
LLAMA_API bool llama_cal_get_layer_tensors(
        struct llama_model * model,
        int32_t layer_idx,
        std::vector<struct ggml_tensor *> & out);

// Thread-local single-layer KV filter query (internal helper shared by llama-context.cpp and llama-model.cpp).
LLAMA_API int32_t llama_cal_single_kv_layer_current(void);

// Internal helpers for low-bit legacy scalar trunk quantization notice (kept out of public llama.h).
LLAMA_API bool llama_type_is_trellis_or_ampint(enum ggml_type type);
LLAMA_API bool llama_type_is_low_bit_legacy_scalar_quant(enum ggml_type type);
LLAMA_API bool llama_model_is_scalar_quant(const struct llama_model * model);
