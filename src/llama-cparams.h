#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_parallel;      // fork (ELASTICMEM): parallel slot count (0 -> n_seq_max)
    uint32_t fit_margin_free_mib = 0; // remaining single-GPU free margin from common_fit_params (0 = unset)
    int32_t  dspine_pipe_mode = -1;   // per-context LLAMA_DSPINE_PIPE override (-1 = read env, 0..2 = explicit)
    bool     no_lsa = false;          // fork (DRAFTLSA): draft context, LSA never runs here (llama_context_params::no_lsa)
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     gdn_replay;      // DRC: ingredient-replay rollback instead of full K-snapshots (opt-in)
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;
    int32_t  dspark_walk        = 0; // Inkling2 DSpark: markov head steps per block (0 = the whole block)
    bool     dspark_ids_out     = false; // Inkling2 DSpark: walked slots output argmax ids in h_nextn, no logits
    // INKSPEC sampled DSpark walk (ids_out only): each walked slot samples from softmax(logit/T) over its top K with
    // host Gumbel noise (dspark_noise, F32 [K, n_blocks, walk]) instead of taking the argmax; K = 0: argmax
    int32_t  dspark_sample_k    = 0;
    float    dspark_sample_t    = 1.0f;
    const float * dspark_noise  = nullptr;

    enum llama_moe_cache_mode moe_cache_mode;
    size_t moe_cache_budget_mib;
    int32_t moe_skip_tail;
    bool moe_skip_mass;
    int32_t moe_prefetch;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool mtp_confidence = false; // fork: return one full-vocabulary top-1 probability per draft output
    bool mtp_chain;               // DECODER_MTP: chain rows in-graph from the first row's inputs
    bool mtp_chain_merge;         // [V08-M] LLAMA_MTP_CHAIN_MERGE=1: catch-up rows and the first chain row share one block
    int32_t mtp_chain_top_k;      // [#69] 0: the chain drafts by argmax; > 0: it samples over this many candidates
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    bool kq_mask_packed = false; // fork: opt-in binary attention masks
    int  kq_mask_packed_prompt = 0; // the same for prompt batches only (LLAMA_KQ_MASK_PROMPT_BITS): 1 = of one stream, 2 = of any number of streams
    int  kq_mask_packed_window = 0; // and for the layers without a window of a window cache with SJ-KVaRN (LLAMA_KQ_MASK_PROMPT_BITS): 1 (=2) = pairs of 128-wide heads, 2 (=3) = all
    // LLAMA_PRUNE_SHARED, layers behind the last one that writes a cache: 0 = take every row, 1 = the output rows with one user,
    // 2 = with several users too (LLAMA_DEFAULTS=legacy: 1), 3 = for tests: 2 with output rows repeated up to the rows of the whole batch,
    // which must give what 0 gives. Fewer rows change the rounding of the logits, by less than another batch width does
    int  prune_shared = 2;
    uint8_t kq_maskfree = 0;     // LLAMA_KQ_MASKFREE: max sequences of a position-descriptor mask (0 = dense masks)
    uint32_t kv_stream_arena_mib;
    size_t moe_cache_size;
    bool   moe_cache_auto; // fork (INKSMALL2): moe_cache_size 0 was passed (not SIZE_MAX = off), the context may size the cache
    float  moe_cache_cpu_share;
    size_t compact_draft_moe_cache_bytes = 0; // compact partial MoE drafter hot-expert GPU cache budget (0 = off)
    bool   compact_draft_moe_mtp_only    = false;
    uint32_t n_ubatch_reserve = 0; // prompt rows of the first compute reserve on the dynamic ubatch path (0 = 512)

    // expert keep policy (#215/#217): keep_default for layers past the table, -1 = keep every expert
    int32_t              moe_keep_default = -1;
    std::vector<int32_t> moe_keep_layer;
    // fork (SWP-DRAFTEXP, LLAMA_SPEC_DRAFT_TOPK=N): MTP draft context only, the MoE router keeps its top N experts
    // (weights renormalised); 0 = off. The target verify context never reads it, so the output is unchanged.
    int32_t              moe_draft_topk = 0;

    // MTP draft context attention window (0 = full attention) and sink positions
    uint32_t draft_attn_window = 0;
    uint32_t draft_attn_sink   = 0;
    // fork (WIN0LOAN): the window may grow at runtime up to this (0 = fixed window; UINT32_MAX = whole context)
    uint32_t draft_attn_window_max = 0;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_hc_mean = false; // opt-in hc_mean residual tap for HyperConn targets (dflash.tap_mode=hc_mean)
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // HOSTOVL LLAMA_DSPARK_EMBD_DEV=1: a device copy of ctx_other's token embeddings for a DFlash/DSpark draft graph
    // (its lookup then runs on the card instead of a CPU split); nullptr = use the target's tensor
    struct ggml_tensor * tok_embd_dev = nullptr;

    // Mirrored copy of ctx_other's Meta-split output head for DFlash/DSpine drafters under -sm tensor.
    struct ggml_tensor * output_dev = nullptr;
    struct ggml_tensor * output_s_dev = nullptr;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
