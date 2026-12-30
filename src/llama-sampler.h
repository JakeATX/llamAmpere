#pragma once

#include "llama.h"

#include <vector>
#include <utility>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    // fork HOSTCPU-2: per-child (host us, calls); filled only under LLAMA_BOOKKEEP_TIMING=1
    std::vector<std::pair<int64_t, uint64_t>> child_perf;

    // [V082-TOOLSAMP] Disables hot/cold head pruning when grammar/rbudget fallback may need full vocab logits
    bool needs_full_logits = false;

    // [V08-C1] LLAMA_SAMPLE_IDS: when the whole chain ran on the backend (it produced a sampled id), export only the
    // sampled id and its raw logit (for the host NaN guard); the probs / logits / candidate rows stay on the card
    bool ids_only = false;

};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// RAII scope binding the active cgraph for per-graph backend sampler inputs (required when
// VGRAPH keeps multiple allocated graphs alive simultaneously on the same sampler instance).
struct llama_sampler_backend_graph_scope {
    const ggml_cgraph * prev;
    explicit llama_sampler_backend_graph_scope(const ggml_cgraph * gf);
    ~llama_sampler_backend_graph_scope();
};

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);

// Stateless greedy chains can sample every output row in one graph.
bool llama_sampler_is_greedy_chain(const llama_sampler * sampler);

// Chains whose backend graph produces only token ids: [greedy], or [logit-bias..., greedy].
// A bare greedy chain shares one argmax over all output rows; a biased one needs its own row block,
// because the bias has to be added to its rows before the argmax.
bool llama_sampler_is_argmax_chain(const llama_sampler * sampler);

// True when all members of the chain run on the backend and it is safe for exact hot/cold head pruning:
//   > 0 : exact top-K sufficient (greedy -> 1, or backend chain starting with top-k(K))
//   -2  : pure backend full-vocab chain without top-k prefix (safe only in mass mode)
//   -1  : exact full logits required (CPU tail, penalties, logit-bias, or unsupported chain)
int32_t llama_sampler_hotcold_budget(const llama_sampler * sampler);

// [TSPVOCAB] K when the chain's only live member is a backend top-k(K) (empty samplers and disabled penalties are skipped),
// else 0. Such a chain reads only the K best logits of each row, so a top-K of per-shard top-Ks gives it the same input.
int32_t llama_sampler_topk_only_k(const llama_sampler * sampler);
int32_t llama_sampler_topk_only_k_shape(const llama_sampler * sampler); // [TSPVOCAB] same test without backend_init
