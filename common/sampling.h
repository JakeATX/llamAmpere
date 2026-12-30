#pragma once

#include "llama.h"

#include "common.h"

#include <memory>
#include <functional>
#include <random>
#include <string>
#include <vector>

// common_sampler extends llama_sampler with additional functionality:
//
//  - grammar support
//  - custom sampler logic based on the parameters
//  - history of the last accepted tokens
//  - performance metrics
//
// This goal is to have a common implementation of the sampling logic shared across the examples.
// For example, depending on the temperature, the sampling chain can be very simple (greedy) or more
// complex (top-k, top-p, etc).
//
// Another example is related to the grammar. In general, the grammar constraints applied on the full
// vocabulary can be very taxing. To improve performance, the grammar can be applied only to the sampled
// token in order to verify if it fits the grammar. And only if the token doesn't fit the grammar, the
// grammar constraints are applied to the full vocabulary and the token is resampled.
//
// The common_sampler also maintains a container with the last accepted tokens. In the future, this can
// be moved into the core llama library.
//
// For convenience, the common_sampler also maintains a container with the current candidate tokens.
// This can be used to access the probabilities of the rest of the non-sampled tokens.
//
// TODO: measure grammar performance
//

struct common_sampler;

// fork HOSTCPU-2: diagnostic intervals overlap (fused_topk_us is inside prepare_us). Zero
// unless LLAMA_BOOKKEEP_TIMING is set; neither counter changes sampler state.
struct common_sampler_prep_perf {
    uint64_t prepare_calls = 0;
    int64_t prepare_us = 0;
    uint64_t fused_topk_calls = 0;
    int64_t fused_topk_us = 0;
};
common_sampler_prep_perf common_sampler_get_prep_perf(const struct common_sampler * gsmpl);

// llama_sampler API overloads

// note: can mutate params in some cases
// [DRAFTFAST] the top k of n logits as {id, logit, 0}, in exactly the order llama_sampler_top_k leaves them for
// k <= 128 (std::partial_sort over the full array, equal logits included), without building the n-entry array.
void common_sampler_topk_exact(const float * logits, int32_t n, int32_t k, std::vector<llama_token_data> & out);

// fork: the candidates {id, logit, 0} that llama_sampler_min_p keeps of n logits, in id order, without building the n-entry array.
// For 0 < p <= 1 it returns the largest logit, and keeps nothing only if every logit is -inf or NaN.
// If nothing is kept, use the full candidate array.
float common_sampler_min_p_exact(const float * logits, int32_t n, float p, std::vector<llama_token_data> & out);

// Only repeated -INFINITY bans preserve full-vocabulary and compact-candidate semantics for duplicate ids.
bool common_sampler_topk_biases_supported(const std::vector<llama_logit_bias> & biases);

// Select using supported biases, but leave raw logits for the leading bias sampler to apply once.
// Invalid token ids are ignored, as in the full-vocabulary bias sampler. Scratch is reused between calls.
// Returns false without changing the candidates if a ban would produce a NaN; use the full candidate path.
bool common_sampler_topk_exact_biased(
        const float * logits, int32_t n, int32_t k, const std::vector<llama_logit_bias> & biases,
        std::vector<float> & scratch, std::vector<llama_token_data> & out);

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params);

void common_sampler_free(struct common_sampler * gsmpl);

// if is_generated is true, the token is accepted by the sampling chain, the reasoning budget sampler, and the grammar sampler
void                    common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated);
void                    common_sampler_reset (struct common_sampler * gsmpl);

// Number of tokens, the last accepted ones, that decide the state of a sampler fed with prompt tokens only (is_generated == false): the longest window of the
// penalties, DRY and the list of previous tokens. Negative: all of them. A long conversation needs no more than these after a reset.
int32_t                 common_sampler_n_history(const struct common_sampler * gsmpl);
struct common_sampler * common_sampler_clone (struct common_sampler * gsmpl);
void                    common_sampler_copy  (const struct common_sampler * src, struct common_sampler * dst);

// arguments can be nullptr to skip printing
void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl);

// get the underlying llama_sampler_chain
struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl);

// Returns nullptr unless the chain is equivalent to greedy sampling, possibly behind logit biases.
// The returned chain is [greedy], or [logit-bias, greedy] when the request carries logit biases (this is
// how the server expresses ignore_eos) or the model declares suppress tokens. The bias is applied to the
// logit rows on the backend, in front of the argmax, exactly as the CPU chain does. Owned by gsmpl.
// LLAMA_RTB_HASHSAMPLE=1 test mode: the final draw is keyed by (seed, output index, token id) (sampling-hash.h)
bool common_sampler_rtb_hash_enabled();

// LLAMA_SPEC_SHARED_GUMBEL=1 (opt-in): shared position-keyed Philox-4x32-10 Gumbel-max sampling
// between drafter and verifier (speculative-gumbel.h) for token-exact T>0 plain==spec identity.
bool                   common_sampler_shared_gumbel_enabled();
struct llama_sampler * common_sampler_init_shared_gumbel(uint32_t seed, uint64_t start_pos = 0, uint32_t domain = 0);
uint64_t               common_sampler_shared_gumbel_pos(const struct common_sampler * gsmpl);

// LLAMA_SPEC_COUPLED_GUMBEL=1 (default 0): noise-coupled speculation. The target draws argmax(logit / temp + G(seed, n, id))
// over the candidates its chain keeps (ties: lowest id), the drafter scores its candidates with the same G, and drafts are
// verified by token id, so the output is the one plain decoding with the same seed gives. Requests without a seed get a random one.
bool common_sampler_coupled_gumbel_enabled();

// the keyed final sampler (counter starts at 0 and counts accepted tokens)
struct llama_sampler * common_sampler_init_keyed_dist(uint64_t seed);

// seed and counter of the next draw, read from the live chain; false when the chain does not end in the keyed sampler
bool common_sampler_chain_keyed_state(const struct llama_sampler * chain, uint64_t & seed, uint64_t & n);
bool common_sampler_get_keyed_state(const struct common_sampler * gsmpl, uint64_t & seed, uint64_t & n);

// true when drafts must be verified by token id even if the drafter reported its q (keyed draws have no p/q rule)
bool common_sampler_id_match_only(const struct common_sampler * gsmpl);

bool common_sampler_supports_greedy_backend(const common_params_sampling & params);

// the bias set that chain applies in front of its argmax: the request's logit_bias followed by the model's
// suppress tokens at -INFINITY (vocab may be null to skip the latter), with repeated tokens summed so that
// the single backend bias row matches the CPU sampler, which adds every entry. Exposed for tests.
std::vector<llama_logit_bias> common_sampler_greedy_biases(
        const common_params_sampling & params, const struct llama_vocab * vocab);

struct llama_sampler * common_sampler_get_greedy_backend(struct common_sampler * gsmpl, const struct llama_model * model);

// after llama_set_sampler: true if the greedy chain can verify on the backend. A bare [greedy] chain always
// can (the graph emits one argmax over the output rows for it); a biased chain must have been offloaded.
bool common_sampler_greedy_backend_ready(const struct common_sampler * gsmpl);

// sampled (temp > 0) speculative verification on the backend: true if the chain built from these params
// runs entirely on the backend for all verification rows at once (temp, top-k, top-p, min-p, logit bias,
// dist; penalties/DRY only while inactive; no grammar, mirostat, n_probs, typical/xtc/top-n-sigma/adaptive-p)
bool common_sampler_supports_backend_verify(const common_params_sampling & params);

// returns the sampler chain to install with llama_set_sampler for sampled backend verification, or nullptr
// if the sampler is not eligible. The chain is owned by gsmpl.
struct llama_sampler * common_sampler_get_backend_verify(struct common_sampler * gsmpl);

// [V08-C1] LLAMA_SAMPLE_IDS=1 (default off): for a plain (non-speculative) slot whose whole chain can run on the backend
// (same sampler rules as backend verification: temp > 0, top-k in 1..64, top-p / min-p / temp, no grammar, no reasoning budget,
// no active penalties / dry / xtc / typical / top-n-sigma / mirostat, n_probs == 0), marks the chain ids-only and returns
// it for llama_set_sampler; nullptr otherwise. The chain samples exactly as with --backend-sampling (same graph, same
// dist RNG draws); only the export shrinks to the sampled id (+ its raw logit).
struct llama_sampler * common_sampler_get_ids_backend(struct common_sampler * gsmpl);

// after llama_set_sampler: true if every sampler of the chain runs on the backend (a partially offloaded
// chain cannot sample a verification row block and must fall back to CPU verification)
bool common_sampler_backend_verify_ready(const struct common_sampler * gsmpl);

// Card-side top-K candidate download for CPU p/q verification: the card keeps the K best logits of every
// verification row (K >= the request's top-k) and only those ids and logits are copied to the host, where the
// unchanged CPU chain finishes the sampling. Returns the chain to install with llama_set_sampler, or nullptr
// when the request is not eligible (no leading top-k, grammar, greedy). The chain is owned by gsmpl.
struct llama_sampler * common_sampler_get_topk_backend(struct common_sampler * gsmpl, const struct llama_model * model);
// True when an attached reasoning-budget sampler has reached REASONING_BUDGET_DONE and can only
// ban single-token start sequences (-INFINITY); populates `bans` with those token IDs.
bool common_sampler_reasoning_done_bans(const struct common_sampler * gsmpl, std::vector<llama_token> & bans);
// Re-arm the card-side top-K candidate download once an attached reasoning-budget sampler reaches
// REASONING_BUDGET_DONE with only single-token -INFINITY start-tag bans (exact match with CPU apply).
// Caller MUST detach any previously installed topk_backend via llama_set_sampler(..., nullptr) first.
struct llama_sampler * common_sampler_rearm_topk_backend(struct common_sampler * gsmpl, const struct llama_model * model);
bool common_sampler_topk_backend_ready(const struct common_sampler * gsmpl);

// [BLF] Single-sync batched GPU logit filter config (LLAMA_GPU_LOGIT_FILTER=1 default ON, =0 disables).
// Supports leading [bans,] top_k (<=256), leading [bans,] min_p (min_keep<=1), or leading [bans,] top_p (<1.0).
bool common_sampler_gpu_logit_filter_enabled();
bool common_sampler_get_logit_filter(const struct common_sampler * gsmpl, const struct llama_model * model,
        struct llama_logit_filter_config * out_cfg);

// [V082-TOOLSAMP] Notify any active GPU backend sampler (topk_backend / greedy_backend) of the upcoming
// speculative linear verify draft tokens [draft[0..n_draft-1]] so multi-row GPU penalties match CPU exactly.
void common_sampler_prepare_backend(struct common_sampler * gsmpl, const llama_token * draft, size_t n_draft);
bool common_sampler_has_tool_gpu_features(const struct common_sampler * gsmpl);

// extended sampling implementation:
//
// - set logits
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
//
// if grammar_first is true, the grammar is applied before the samplers (slower)
// useful in cases where all the resulting candidates (not just the sampled one) must fit the grammar
//
llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first = false);

// generalized version of common_sampler_sample
//
// will cross-reference the sampled tokens with a batch of draft tokens and accept those that match
// if the sampler disagrees at some point, we stop and return the accepted tokens up to now
//
//      common_sampler_sample_n(gsmpl, ctx, { idx }, {});
//
// is equivalent to
//
//      common_sampler_sample(gsmpl, ctx, idx);
//      common_sampler_accept(gsmpl, token, true);
//
// requires: idxs.size() == draft.size() + 1
//
// returns at least 1 token, up to idxs.size()
//
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first = false, const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

// as above, but verifies by rejection sampling; draft_q holds the draft's candidates per token
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false);

// assume idxs == [ 0, 1, 2, ..., draft.size() ]
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first = false, const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

// exact speculative verification: rejection sampling of each draft token against the distribution it was
// sampled from (draft_q[i]: candidate ids with normalised probabilities), so the output distribution stays
// exactly the target chain's. Acceptance per position is sum_x min(p(x), q(x)) instead of p(draft[i]).
// An empty draft_q[i] (or an unsupported chain, see common_sampler_pq_supported) falls back to id-match
// for that position and the following ones.
struct common_sampler_pq_stats {
    size_t n_pos          = 0; // draft positions verified with p/q
    size_t n_match        = 0; // accepted because the target sample equalled the draft token
    size_t n_extra        = 0; // accepted by the residual acceptance test (id-match would have rejected)
    size_t n_rej          = 0; // rejected: token drawn from the residual distribution norm(max(p - q, 0))
    size_t n_lossy        = 0; // rejected by the exact test but kept because p(draft) >= p(replacement)
    size_t n_mb_weighted  = 0; // draft positions verified with the weighted mb-MTP rule (--spec-mb-kappa / --spec-mb-alpha)
    size_t n_mb_no_consec = 0; // draft positions forced exact by --spec-mb-no-consec right after a rescue
    size_t n_rbudget_pos  = 0; // draft positions verified with p/q under rbudget (LLAMA_Q4S_DQ)
    size_t n_grammar_pos  = 0; // draft positions verified with p/q under a grammar (always exact, no mode bias)
    size_t n_grammar_full = 0; // of those, positions that needed the full-vocab grammar pass
    double sum_p_d        = 0; // sum of p(draft[i]): the id-match acceptance probability
    double sum_min        = 0; // sum of sum_x min(p(x), q(x)): the p/q acceptance probability
};

struct common_sampler_pq_result {
    llama_token id;
    llama_token replacement = LLAMA_TOKEN_NULL;
    double p_replacement = -1.0;
    bool accepted = false;
    bool rescued = false;
};

// Bounded-KL mode-biased rescue policy. Defaults (kappa <= 1, alpha == 1) select the classic rule p(d) >= p(y) and its
// existing code path. kappa > 1 or alpha != 1 selects the weighted rule (see common_params_sampling::spec_mb_kappa).
struct common_sampler_mb_params {
    double kappa      = 0.0;   // <= 1: classic rule; > 1: likelihood-ratio cap
    double alpha      = 1.0;   // rescue only if p(d) >= alpha * p(y)
    bool   pos_weight = false; // scale log(kappa) by the position's continuation value
    bool   no_consec  = false; // no rescue right after a rescue within one draft round

    bool weighted() const { return kappa > 1.0 || alpha != 1.0; }
};

// position-weighted kappa_j for draft position pos of n_draft (geometric mean over positions == kappa)
double common_sampler_mb_effective_kappa(const common_sampler_mb_params & mb, size_t pos, size_t n_draft);

// Verify one position from the already filtered target distribution. Does not apply samplers or copy data.
common_sampler_pq_result common_sampler_verify_pq(const llama_token_data_array & p, const std::vector<llama_token_data> & q,
        llama_token draft, llama_token target, std::mt19937 & rng, bool beat, common_sampler_pq_stats & stats,
        const llama_vocab * vocab = nullptr, const std::function<bool(llama_token)> & is_stop = {},
        const common_sampler_mb_params & mb = {});

// Exact sequential without-replacement multi-draft verification against target distribution p (100% exact law p):
// tests (qs[m], drafts[m]) in order, updating residual r <- norm(max(0, r - qs[m])) on each rejection,
// and draws fallback from the final residual if all drafts reject.
common_sampler_pq_result common_sampler_verify_pq_multi(const llama_token_data_array & p,
        const std::vector<std::vector<llama_token_data>> & qs, const std::vector<llama_token> & drafts,
        llama_token target, std::mt19937 & rng, common_sampler_pq_stats & stats);

// true when the chain samples on the CPU at temperature > 0 without mirostat. A grammar or an active reasoning budget is
// supported too, unless LLAMA_SPEC_PQ_GRAMMAR=0
bool common_sampler_pq_supported(const struct common_sampler * gsmpl);

// Peek the next n_draws sequential uniform_real_distribution<double>(0.0, 1.0) draws from pq_rng
// WITHOUT mutating gsmpl->pq_rng. Returns false when GPU p/q prediction is ineligible
// (temp <= 0, grammar, active non-DONE rbudget, rtb-hash, or unsupported chain).
bool common_sampler_peek_pq_draws(const struct common_sampler * gsmpl, double * out_draws, int32_t n_draws);

// LLAMA_Q4S_DQ=1 (default off): keep exact p/q verification active under rbudget (without grammar)
bool common_sampler_q4s_dq_enabled();

// The server re-decodes a verified prefix with a saved post-verification sampler; it does not re-decide tokens.
// Where a tree walk stands for the chain's mode-biased accept rule: pos and n_draft as in the chain (draft position, drafts
// of the chain), rescued = the last position kept its draft by a rescue (--spec-mb-no-consec).
struct common_sampler_mb_walk {
    size_t pos     = 0;
    size_t n_draft = 0;
    bool   rescued = false;
};

// XTREE (common/spec-xtree.h): one tree column. x ~ p at logits row idx; with a drafted child d and its proposal q
// (sorted by id, as the draft walk drew it) the exact p/q rule (common_sampler_verify_pq) picks the emitted token, else
// x is emitted. Accepts the emitted token. p_out (optional) is the filtered target distribution of the row (under a grammar:
// before the grammar check, unless the row needed the full-vocab grammar pass).
// Opt-in LLAMA_SPEC_XTREE_MB_STRICT (default 0 = exact): when mb_strict >= 1, applies strict mode-biased rescue
// (p_candidate >= p_replacement, never EOG/stop; mode 1 = drawn + verified tree children in alt_children, mode 2 = drawn only).
// Opt-in LLAMA_SPEC_XTREE_MB (default 0 = exact): with chain_mb the drafted child is accepted by the rule of
// common_sampler_sample_and_accept_n_pq with the sampler's own settings (--spec-mb-mtp, kappa, alpha, ...), so a tree
// without branches gives what the chain gives. Other children take no part in the rule. Not together with mb_strict.
llama_token common_sampler_sample_verify_col(struct common_sampler * gsmpl, struct llama_context * ctx, int idx,
        const std::vector<llama_token_data> * q, llama_token d, const std::function<bool(llama_token)> & is_stop,
        const llama_token_data_array ** p_out = nullptr,
        const std::vector<llama_token> * alt_children = nullptr,
        int mb_strict = 0,
        common_sampler_mb_walk * chain_mb = nullptr);

// Multi-drawn XTREE variant of common_sampler_sample_verify_col: verifies ordered sequential without-replacement
// drawn children (qs[m], drafts[m]) via exact residual updates (100% exact when mb_strict == 0).
llama_token common_sampler_sample_verify_col_multi(struct common_sampler * gsmpl, struct llama_context * ctx, int idx,
        const std::vector<std::vector<llama_token_data>> * qs, const std::vector<llama_token> * drafts,
        const std::function<bool(llama_token)> & is_stop,
        const llama_token_data_array ** p_out = nullptr,
        const std::vector<llama_token> * alt_children = nullptr,
        int mb_strict = 0);

std::vector<llama_token> common_sampler_sample_and_accept_n_pq(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false, bool replay = false, int32_t seq = -1, int64_t generated = -1,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

// [DEVACCEPT] Coalesced single-fence speculative accept & RNG/sampling bookkeeping (LLAMA_SPEC_DEV_ACCEPT=1).
// Preserves exact bit- and seed-identical token selection, p/q rejection sampling, mode-biased rescue, and RNG state.
struct common_sampler_dev_accept_row {
    llama_token_data_array p;
    llama_token            x        = LLAMA_TOKEN_NULL;
    bool                   cpu_p    = true;
    float                  top1     = -1.0f;
};

struct common_sampler_dev_accept_result {
    std::vector<llama_token> tokens;
    std::vector<float>       top1_trace;
    std::vector<float>       pq_trace;
    int32_t                  first_rescue = -1;
};

common_sampler_dev_accept_result common_sampler_dev_accept_batch_pq(
        const std::vector<common_sampler_dev_accept_row> & rows,
        const llama_tokens & draft,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        std::mt19937 & rng,
        bool spec_lossy,
        const common_sampler_mb_params & mb_base,
        common_sampler_pq_stats & stats,
        const llama_vocab * vocab = nullptr,
        bool replay = false,
        bool record_pq_trace = false,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

std::vector<llama_token> common_sampler_sample_and_accept_dev_pq(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q,
        bool grammar_first = false, bool replay = false, int32_t seq = -1, int64_t generated = -1,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

std::vector<llama_token> common_sampler_sample_and_accept_dev(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first = false,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

// [Q4S-TREE] exact multi-candidate without-replacement p/q verification over chain + sibling leaves
struct common_q4s_tree_plan;

struct common_sampler_pq_multi_result {
    llama_token id           = LLAMA_TOKEN_NULL;
    int32_t     accepted_idx = -1; // -1 = all rejected (residual replacement); 0 = chain c_0; >= 1 = leaf c_j
    bool        rescued      = false;
};

common_sampler_pq_multi_result common_sampler_verify_pq_multi(
        const llama_token_data_array & p,
        const std::vector<llama_token_data> & q_base,
        const llama_token * cands, size_t n_cands,
        llama_token target, std::mt19937 & rng, bool beat, common_sampler_pq_stats & stats,
        const llama_vocab * vocab = nullptr, const std::function<bool(llama_token)> & is_stop = {},
        const common_sampler_mb_params & mb = {});

struct common_sampler_tree_pq_result {
    std::vector<llama_token> tokens;          // committed tokens (size >= 1)
    std::vector<int32_t>     keep_cols;       // root-to-node verified columns to commit (size == tokens.size())
    bool                     leaf_won       = false; // true if a leaf candidate was accepted
    bool                     leaf_committed = false; // true if leaf won and was not EOG/stop (bonus sampled from leaf_col)
    int32_t                  leaf_col       = -1;    // winning leaf column in tree (> draft.size())
    int32_t                  leaf_depth     = -1;    // chain depth (0 or 1) where leaf replaced draft[depth]
    llama_token              leaf_tok       = LLAMA_TOKEN_NULL;
};

common_sampler_tree_pq_result common_sampler_sample_and_accept_tree_pq(
        struct common_sampler * gsmpl, struct llama_context * ctx,
        int32_t b0, const llama_tokens & draft,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        const common_q4s_tree_plan & plan,
        bool grammar_first = false, int32_t seq = -1, int64_t generated = -1,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop = {});

const common_sampler_pq_stats & common_sampler_get_pq_stats(const struct common_sampler * gsmpl);

// Marginal token law of mode-biased p/q verification at one fixed prefix. Output follows p's
// order; p and q must be normalized. This is a local sampler diagnostic, not sequence KL.
// mb.weighted() gives the law of the weighted rule; otherwise the classic one.
std::vector<double> common_sampler_pq_mode_distribution(const llama_token_data_array & p,
        const std::vector<llama_token_data> & q, const std::function<bool(llama_token)> & is_stop = {},
        const common_sampler_mb_params & mb = {});

// top-1 probability of the target distribution at each position the last common_sampler_sample_and_accept_n_pq
// call sampled from (request-matched, after the sampler chain; -1 where the chain sampled on the backend).
// Entries 0..accepted belong to the committed tokens; later entries do not exist (the call stops at a rejection).
const std::vector<float> & common_sampler_get_top1_trace(const struct common_sampler * gsmpl);
// MTPPUNCT: per position of the last sample_and_accept_n_pq call, [p(d), sum_x min(p(x), q(x))]; -1 = id-match row
const std::vector<float> & common_sampler_get_pq_trace(const struct common_sampler * gsmpl);

// [MBFIX] draft position where the last common_sampler_sample_and_accept_n_pq call first kept a draft token that the
// exact rule had rejected (mode-biased MTP rescue); -1 when it made none. The exact rule would have accepted this many.
int32_t common_sampler_get_first_rescue(const struct common_sampler * gsmpl);

// Grammar-checked speculative draft (--spec-grammar-forced, default off). With an active grammar, walks the draft
// on a copy of the grammar state (the sampler itself is not changed):
//   1. cuts the draft after the first token the grammar rejects. That token itself stays, for the p/q test must see every
//      token drawn from its q; without draft_q (id-match) it goes too, unless it is the first
//   2. while the draft is shorter than n_max, appends the tokens of the text the grammar forces next (the text is forced
//      when exactly one character, and no end-of-generation, can follow; optional whitespace between the parts of a JSON
//      reply is guessed from the reply so far)
// draft_q (if not empty) is kept one entry per draft token; an appended token gets a one-hot entry.
// An empty draft stays empty unless fill_empty is set (no drafter, or n-gram drafters that found nothing).
// Verification is unchanged: every draft token is still checked against the target.
struct common_sampler_grammar_draft_stats {
    int32_t n_cut    = 0; // draft tokens removed because the grammar rejects them
    int32_t n_forced = 0; // tokens appended from forced text
    int64_t t_us     = 0; // time spent
};

// Vocabulary lookups the fill needs (piece -> token, single-byte pieces). Owned by the caller, whose lifetime must not
// outlast the model (the server keeps one per loaded model); built on first use and rebuilt if the vocab differs.
struct common_grammar_draft_vocab;
using common_grammar_draft_vocab_ptr = std::shared_ptr<common_grammar_draft_vocab>;

common_sampler_grammar_draft_stats common_sampler_grammar_draft(struct common_sampler * gsmpl, const struct llama_vocab * vocab, llama_tokens & draft, std::vector<std::vector<llama_token_data>> & draft_q, int32_t n_max, common_grammar_draft_vocab_ptr & vocab_cache, bool fill_empty = false);

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl);

// force the reasoning budget sampler (if any) to begin forcing its end sequence now.
bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl);

// fork NOCUTOFF: answer reserve (never cut off the answer at max_tokens or a full context)
// tokens kept for the answer under a limit of `limit` generated tokens; reserve -1 = auto, 0 = off
int32_t common_answer_reserve(int32_t limit, int32_t reserve);
// passthrough tracker of the think block (prefill included); it is not in any chain and never changes logits, so
// the fast sampling paths stay on. nullptr when the request has no think tags or (unless forced) the reserve is off
llama_sampler * common_reasoning_tracker_init(const struct llama_model * model, const common_params_sampling & params, bool force = false);
// close the think block now: force the chain's own budget sampler or, if the chain has none, move *tracker into the
// chain and force it. Before a move the caller must drop any backend sampler of the sequence (llama_set_sampler
// nullptr): the chain is replaced by a CPU copy. true when forcing started
bool common_sampler_reasoning_close(struct common_sampler * gsmpl, llama_sampler ** tracker);

// true while the think block is open (the budget sampler in the chain, else the tracker, is counting think tokens);
// false when neither exists
bool common_sampler_reasoning_in_think(const struct common_sampler * gsmpl, const llama_sampler * tracker);
// after common_sampler_reasoning_close: keep the think block closed (its one-token start tag is banned from then on)
bool common_sampler_reasoning_block_reopen(struct common_sampler * gsmpl);
// an end-of-generation token sampled inside an open think block would end the reply with no answer: close the think
// block instead (same rules as common_sampler_reasoning_close) and return the token to emit in its place, which the
// chain has accepted; LLAMA_TOKEN_NULL when the think block is not open
llama_token common_sampler_reasoning_rescue_eog(struct common_sampler * gsmpl, llama_sampler ** tracker);
// true while the sampler's reasoning budget (or external think tracker) is inside an open think block
bool common_sampler_is_thinking(const struct common_sampler * gsmpl, const struct llama_sampler * tracker);

// helpers

// access the internal list of current candidate tokens
// if do_sort == true, the candidates are guaranteed to be sorted afterwards (in descending order of probability)
// the .sorted flag of the result indicates whether the returned candidates are sorted
llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort);

// get the last accepted token
llama_token common_sampler_last(const struct common_sampler * gsmpl);

// print the sampler chain into a string
std::string common_sampler_print(const struct common_sampler * gsmpl);

// get a string representation of the last accepted tokens
std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx, int n);

char        common_sampler_type_to_chr(enum common_sampler_type cnstr);
std::string common_sampler_type_to_str(enum common_sampler_type cnstr);

std::vector<enum common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum common_sampler_type> common_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers);

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab,
                const char * grammar_kind, const char * grammar_data);

// Served-distribution calibration gate (PIT, see common/pit.h). Fills (ids, weights) with the distribution the request's
// sampler chain draws from at one full-vocabulary logits row: the chain run up to its final dist sampler, then the
// softmax of the surviving candidates (weights are unnormalised, any order). Returns false, with a reason in *why,
// when the chain is not stateless (penalties, DRY, XTC, mirostat, grammar, greedy tail). Does not touch the sampler.
bool common_sampler_pit_chain_supported(const struct llama_sampler * chain, std::string * why = nullptr);
bool common_sampler_pit_chain_dist(struct llama_sampler * chain, const float * logits, int32_t n_vocab,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why = nullptr,
        std::vector<llama_token_data> * scratch = nullptr);
bool common_sampler_pit_chain_dist_cands(struct llama_sampler * chain, int32_t start, const llama_token * cand_ids,
        const float * cand_logits, int32_t n, std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why = nullptr,
        std::vector<llama_token_data> * scratch = nullptr);
bool common_sampler_pit_supported(struct common_sampler * gsmpl, std::string * why = nullptr);
bool common_sampler_pit_dist(struct common_sampler * gsmpl, const float * logits, int32_t n_vocab,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why = nullptr,
        std::vector<llama_token_data> * scratch = nullptr);
// the same on a GPU top-K candidate row (ids + logits as the card returned them); ids/weights are in candidate order
bool common_sampler_pit_dist_topk(struct common_sampler * gsmpl, const llama_token * cand_ids, const float * cand_logits, int32_t n,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why = nullptr,
        std::vector<llama_token_data> * scratch = nullptr);
// true when a reasoning budget is active in this (production) sampler, e.g. after a forced think-block close
bool common_sampler_has_rbudget(const struct common_sampler * gsmpl);

struct common_sampler_deleter {
    void operator()(common_sampler * s) { common_sampler_free(s); }
};

typedef std::unique_ptr<common_sampler, common_sampler_deleter> common_sampler_ptr;
