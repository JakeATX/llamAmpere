#pragma once

#include "llama.h"
#include "common.h"

#include <vector>

struct common_speculative;

// Resolve the cutoff on the MTP implementation's private copy of the draft parameters.
bool common_speculative_mtp_head_confidence(common_params_speculative_draft & draft, const char * arch);

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// cut a draft after its first end-of-generation token: nothing after it can be kept, so it is not worth verifying.
// draft_q (per-token candidates, may be shorter or empty) follows. Returns the number of tokens removed.
template <typename IsEog>
size_t common_speculative_cut_after_eog(llama_tokens & draft, std::vector<std::vector<llama_token_data>> & draft_q,
        IsEog && is_eog) {
    size_t n = 0;
    while (n < draft.size() && !is_eog(draft[n])) {
        ++n;
    }
    if (n + 1 >= draft.size()) {
        return 0;
    }
    const size_t removed = draft.size() - (n + 1);
    draft.resize(n + 1);
    if (draft_q.size() > draft.size()) {
        draft_q.resize(draft.size());
    }
    return removed;
}

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// return true when any active drafter implementation uses causal block attention
bool common_speculative_is_causal(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

// UZU-1T (LLAMA_SPEC_TREE): per-depth candidates of the last draft of seq_id, nullptr when the drafter has none
struct common_spec_tree_marg;
const common_spec_tree_marg * common_speculative_get_tree_marg(const common_speculative * spec, llama_seq_id seq_id);
// XTREE (--spec-tree): the exact tree of the last draft of seq_id (nullptr = none: verify the chain) and its calibration
struct common_spec_xtree;
struct common_spec_xtree_calib;
const common_spec_xtree * common_speculative_get_xtree(const common_speculative * spec, llama_seq_id seq_id);
common_spec_xtree_calib * common_speculative_get_xtree_calib(common_speculative * spec, llama_seq_id seq_id);

// MTP drafter KV cache types over a SJ-KVaRN trunk when DSJ is off and --spec-draft-type-k/-v are not given ({K, V}).
// Provisional: one line to change (tq6_0/tq6_0 once its fused verify-width kernel lands).
inline constexpr ggml_type COMMON_SJKVARN_MTP_DRAFT_KV[2] = { GGML_TYPE_TQ5_0, GGML_TYPE_TURBO4_0 };

common_params common_base_params_to_speculative(const common_params & params);

// fork: nullptr when the parameters allow DSJ; otherwise the existing validation error.
const char * common_speculative_draft_sj_kvarn_error(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// copy mode (--spec-copy-tail): lookup tokens a draft can carry past the drafter's block (0 = off);
// the caller adds it to the draft width when it sizes the verify batch
int32_t common_speculative_copy_tail(const common_params_speculative * spec);

// hybrid 4-gram prompt-lookup relay (--spec-hybrid-ngram / LLAMA_SPEC_HYBRID_NGRAM):
// max span width when enabled with a compatible neural drafter (0 = off)
int32_t common_speculative_hybrid_ngram_max(const common_params_speculative * spec);

// true when the drafter type enables hybrid 4-gram by default (DFlash / built-in MTP; DSpark is opt-in)
bool common_speculative_hybrid_ngram_default_on(common_speculative_type type);

// true when the drafter type tightens cold_min from 8 to 16 at >= 32K context (DFlash / built-in MTP)
bool common_speculative_hybrid_ngram_deep_cold_16(common_speculative_type type);

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

// INKSPEC_LOG (see speculative.cpp)
// an accessor, not an extern variable: data exported from a Windows DLL needs dllimport at the use site (LNK2019)
std::vector<std::vector<float>> & common_inkspec_dft_logits();
bool common_inkspec_log_on();

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // (optional) exact p/q drafting: the target's request sampling parameters, and where an implementation
    // that samples its draft from a matching distribution records that distribution per draft position
    // (candidate ids with normalised probabilities, aligned with *result; an empty row means id-match)
    const common_params_sampling * sampling = nullptr;
    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash (DFlash2 only) sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // upstream #27694 fields (probabilistic draft sampling): read by DFlash2 drafts (--spec-draft-sampling
    // probabilistic); for the other drafters the exact p/q path above (LLAMA_SPEC_PQ=1, `sampling`) is the sampled draft.
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // Shared position-keyed Philox Gumbel-max drafting (LLAMA_SPEC_SHARED_GUMBEL=1):
    // output position index of draft slot 0, matched against target verify row 0.
    uint64_t gumbel_pos    = 0;
    bool     shared_gumbel = false;

    // A shared verify budget can require fewer drafts than the configured minimum.
    int32_t n_min = -1;

    // copy mode: cap on the whole draft, model block plus lookup tail (<= 0: no tail for this sequence).
    // n_max above bounds the model drafter only; this is what still fits the context and the request.
    int32_t n_max_total = -1;

    // copy mode: cap on the lookup tail alone (< 0: none). The server sets it to the recurrent snapshots the
    // target keeps, so a miss inside the tail can always be rolled back in place.
    int32_t n_tail_max = -1;

    // copy-first: cap on a lookup span verified instead of the drafter's block (<= 0: no span for this sequence).
    // The server sets it to what the context and the request still allow, capped at --spec-copy-first.
    int32_t n_first_max = -1;
    // copy-first: history tokens a span may be copied from (the request prompt; < 0: the whole history)
    int32_t n_first_src = -1;

    // hybrid 4-gram prompt-lookup relay: per-round span cap (<= 0: disabled for this sequence) and
    // in-place rollback cap on recurrent targets (< 0: non-RS target)
    int32_t n_hybrid_ngram_max    = -1;
    int32_t n_hybrid_ngram_rs_cap = -1;

    // VERIFY-PRESTAGE (LLAMA_SPEC_VERIFY_PRESTAGE=1): the caller allows placeholder draft tokens for this sequence this
    // round. It must then verify *result unchanged (it may only shorten it) in the next target decode, as one batch
    // [id_last, draft...] of this sequence alone with every row an output, and after that decode ask
    // common_speculative_prestage_patched() and take the tokens from *result again.
    bool prestage = false;

    // draft length produced earlier in this round (e.g. hybrid n-gram / copy-first) before neural drafting
    int32_t round_draft_len = 0;

    // LLAMA_SPEC_COUPLED_GUMBEL=1: seed and counter of the target's next keyed draw, read from the live sampler every round
    // (the first drafted token is drawn with noise_pos). Drafts are then verified by token id only.
    bool     coupled    = false;
    uint64_t noise_seed = 0;
    uint64_t noise_pos  = 0;

    void apply_mtp_min(int32_t minimum, bool batch_draft, bool head_confidence) const {
        // fork: dropping a sampled prefix based on a later confidence stop would bias rejection sampling.
        if ((batch_draft || head_confidence) && result_q && !result_q->empty() && !result_q->front().empty()) {
            return;
        }
        if (result->size() < (size_t) (n_min >= 0 ? n_min : minimum)) {
            result->clear();
            if (result_q) {
                result_q->clear();
            }
        }
    }

};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// [MTPPROMPT] before a prompt's prefill: its token count (LLAMA_MTP_PROMPT_KEEP limits the MTP catch-up to its tail)
void common_speculative_set_prompt_len(common_speculative * spec, llama_seq_id seq_id, int32_t n_prompt);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// VERIFY-PRESTAGE: whether LLAMA_SPEC_VERIFY_PRESTAGE=1 is set, and, after the target decode of a round whose draft
// params had .prestage set, the number of leading draft rows of seq_id whose placeholder tokens (and q) were replaced
// in *result / *result_q and in the decoded batch (read once; 0 = the draft was returned or left as it is).
bool common_speculative_verify_prestage_enabled();
int32_t common_speculative_prestage_patched(common_speculative * spec, llama_seq_id seq_id);

// Whether process() reads target features strictly on device and can run before llama_synchronize(ctx_tgt).
bool common_speculative_can_pipe_process(const common_speculative * spec, const common_batch & batch);

// Process MTP prompt ranges while target hidden rows still cover the full batch.
bool common_speculative_supports_process_range(const common_speculative * spec);

// --spec-grammar-forced without a draft model: true when forced text is the only source of drafts
bool common_speculative_grammar_only(const common_speculative * spec);
// true when a draft that the drafters left empty may be filled with forced text; n_forced > 0 records such a draft of seq_id,
// n_rows its length with filler
bool common_speculative_note_forced(common_speculative * spec, llama_seq_id seq_id, int32_t n_forced, int32_t n_rows = 0);
bool common_speculative_process_range(common_speculative * spec, const common_batch & batch, int32_t first, int32_t count);
// [PREFILLFAST] LLAMA_MTP_B1_HANDOFF=1: the MTP helper can catch up per ubatch from the target's device rows
bool common_speculative_handoff_enabled(const common_speculative * spec);

// fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1: run Qwen4exp MTP prompt K/V pass inside the target ubatch graph
bool common_speculative_prompt_skip_enabled(const common_speculative * spec);
bool common_speculative_ingraph_begin(common_speculative * spec, llama_seq_id seq_id, llama_pos pos0,
        const llama_pos * ckpt_spots = nullptr, int32_t n_ckpt_spots = 0);
void common_speculative_ingraph_end(common_speculative * spec, bool ok);
bool common_speculative_ingraph_ckpt_state(const common_speculative * spec, llama_seq_id seq_id, int32_t idx,
        std::vector<uint8_t> & data);

// GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1, default OFF)
struct ggml_mtp_ahead_pq_input;
bool common_speculative_draft_ahead_enabled(const common_speculative * spec);
bool common_speculative_draft_ahead_arm_verify(common_speculative * spec, llama_seq_id seq_id, llama_pos base_pos,
        llama_token tok_0, const llama_token * draft_ids, int32_t n_draft);
bool common_speculative_draft_ahead_arm_verify_pq(common_speculative * spec, llama_seq_id seq_id, llama_pos base_pos,
        llama_token tok_0, const llama_token * draft_ids, int32_t n_draft,
        const struct ggml_mtp_ahead_pq_input * pq_in);
bool common_speculative_draft_ahead_launch(common_speculative * spec);
void common_speculative_draft_ahead_invalidate(common_speculative * spec, int32_t miss_reason);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
// n_accepted_ctrl >= 0 caps what the adaptive depth controller sees (e.g. LLAMA_SPEC_MB_CTRL=exact passes the exact
// rule's count under mode-biased MTP); -1 = n_accepted (default beat kept count).
// n_drafted keeps the attempted width across a checkpoint restore (-1 uses the drafter's current state).
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted, int32_t n_accepted_ctrl = -1, int32_t n_drafted = -1);
// [XBYTE] (LLAMA_SPEC_XBYTE=1, default off) the cost-aware draft depth of seq_id's coming round, in [0, cap]: 0 = run a
// plain step (no draft), > 0 = draft at most that many tokens. Call once at the start of each round of the slot (the
// call also closes the previous round's timing). -1 = off or no drafter with it (use the usual depth). cap < 0: this
// round starts without a pick (reused draft); its timing is dropped.
int32_t common_speculative_xbyte_plan(common_speculative * spec, llama_seq_id seq_id, int32_t cap);
void common_speculative_set_accepted_real(common_speculative * spec, llama_seq_id seq_id, int32_t n_real);

// [Q4S-TREE] commit a winning tree leaf column into the MTP drafter before common_speculative_accept():
// rewrites the drafter's row at pos_leaf from the rejected chain token to leaf_tok (keeping parent_col's
// target hidden state) and directs the next accept() call to hand off target hidden row leaf_col.
bool common_speculative_commit_tree_leaf(common_speculative * spec, llama_seq_id seq_id,
        llama_pos pos_leaf, llama_token leaf_tok, int32_t parent_col, int32_t leaf_col);

// whether the round last passed to common_speculative_accept for seq_id verified a copy-first span (not the drafter)
bool common_speculative_last_round_copy(const common_speculative * spec, llama_seq_id seq_id);

// feed measured verify/draft latency (ms) into the online lattice cost EMA when enabled (LLAMA_SPEC_COST_EMA=1)
void common_speculative_observe_round_ms(common_speculative * spec, llama_seq_id seq_id,
        int32_t verify_rows, float verify_ms, float draft_ms = -1.0f);

// [MUPLAN] verify wall time (ms) of one target pass in which n_seq sequences each verified rows_per_seq rows (one ubatch
// pass, no prompt rows); draft_ms = the round's draft call (< 0 = unknown). Feeds the multi-sequence width planner.
void common_speculative_observe_round_mu(common_speculative * spec, int32_t n_seq, int32_t rows_per_seq,
        float verify_ms, float draft_ms = -1.0f);

// XTREE tree-or-chain selector: tokens committed by the round that just ended (n_chain = accepted drafts + the next token,
// n_branch = tokens won on a tree branch after them, 0 for a chain round) and its wall time
void common_speculative_observe_round_tokens(common_speculative * spec, llama_seq_id seq_id, int32_t n_chain, int32_t n_branch, float round_ms);
// XTREE multi-user lockstep selector: aggregate tokens committed across n_seq concurrent slots and round wall time
void common_speculative_observe_round_tokens_mu(common_speculative * spec, int32_t n_seq, int32_t n_tokens_sum, float round_ms);
// target top-1 probabilities (request-matched) of the tokens one verify round committed; feeds the CDEPTH history.
// Call once per verify round, not for the re-decode after a checkpoint restore. Unknown entries are negative.
void common_speculative_note_target_conf(common_speculative * spec, llama_seq_id seq_id, const float * p, size_t n);

// (optional) get/set internal state
// Serialized bytes without allocating a snapshot; SIZE_MAX means the size is not safe.
size_t common_speculative_get_state_size(common_speculative * spec, llama_seq_id seq_id);
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);
// Full slot carryover; does not affect partial-checkpoint eligibility.
bool common_speculative_get_resume_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
bool common_speculative_set_resume_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);


// Restore a snapshot only if the current implementation accepts its complete state.
bool common_speculative_restore_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// drop the in-flight round's calibration feed for a sequence (the draft was edited after drafting, e.g. grammar-forced tokens)
void common_speculative_discard_log(common_speculative * spec, llama_seq_id seq_id);

// flush any buffered LLAMA_SPEC_DGATE_LOG lines for seq_id (no-op when logging is off)
void common_speculative_dgate_flush(common_speculative * spec, llama_seq_id seq_id);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

// adaptive draft-vocabulary tail (--spec-draft-vocab-hot): fold one request's tokens into the hot
// statistics, and re-rank/upload the hot slots. Both are no-ops without a hot tail and must be
// called from the decoding thread at a request boundary.
void    common_speculative_observe(common_speculative_init_result * spec, const llama_tokens & toks);

// stop (or resume) mirroring seq_id's target rows into the draft in common_speculative_process()
void common_speculative_set_seq_muted(common_speculative * spec, llama_seq_id seq_id, bool muted);

// after a failed step of the draft model: drop all draft state of seq_id. Not decoded again, so nothing can fail here
void common_speculative_forget(common_speculative * spec, llama_seq_id seq_id);

// the sequences whose text rows were lost with a failed decode of the draft model that carried them, also after it threw.
// They can be others than the ones it drafted for (read once)
std::vector<llama_seq_id> common_speculative_rows_lost(common_speculative * spec);

// whether every drafter of spec can start in the middle of a text, without the rows before it (fewer drafts are kept at
// first, the replies are the same)
bool common_speculative_start_late_ok(const common_speculative * spec);

// whether the draft model has no cache of its own text and reads the one of the target (Gemma 4)
bool common_speculative_reads_target_cache(const common_speculative * spec);
// VISSPEC-DRAFT (common/visspec.h): true when the slot has a block drafter (DFlash family) or an MTP head and no drafter that
// needs every target row (simple, Eagle3); n-gram drafters hold no cache and do not matter
bool common_speculative_media_jump_ok(const common_speculative * spec);
int32_t common_speculative_refresh(common_speculative_init_result * spec);
int32_t common_speculative_vocab_reset(common_speculative_init_result * spec);
// [VOCABDEF] true when a DSpark drafter takes the built-in Inkling 2 shortlist for "auto" (LLAMA_DSPARK_VOCAB_AUTO)
bool    common_speculative_dspark_vocab_auto();

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

// Each admitted sequence needs one target row. Retained drafts must stay whole; -1 means a fresh draft.
// A result of -1 defers the sequence. A zero result must skip drafting, not set draft_params.n_max to zero.
std::vector<int32_t> common_speculative_row_budget(const std::vector<int32_t> & requested,
        const std::vector<int32_t> & retained, int32_t capacity, size_t first,
        const std::vector<std::vector<double>> & acceptance = {});
