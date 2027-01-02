#ifndef LLAMA_H
#define LLAMA_H

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-opt.h"
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#ifdef LLAMA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef LLAMA_BUILD
#            define LLAMA_API __declspec(dllexport)
#        else
#            define LLAMA_API __declspec(dllimport)
#        endif
#    else
#        define LLAMA_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define LLAMA_API
#endif

#ifdef __GNUC__
#    define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define DEPRECATED(func, hint) func
#endif

#define LLAMA_DEFAULT_SEED 0xFFFFFFFF

#define LLAMA_TOKEN_NULL -1

#define LLAMA_FILE_MAGIC_GGLA 0x67676c61u // 'ggla'
#define LLAMA_FILE_MAGIC_GGSN 0x6767736eu // 'ggsn'
#define LLAMA_FILE_MAGIC_GGSQ 0x67677371u // 'ggsq'

#define LLAMA_SESSION_MAGIC   LLAMA_FILE_MAGIC_GGSN
#define LLAMA_SESSION_VERSION 11

#define LLAMA_STATE_SEQ_MAGIC   LLAMA_FILE_MAGIC_GGSQ
#define LLAMA_STATE_SEQ_VERSION 4

#ifdef __cplusplus
extern "C" {
#endif

    //
    // C interface
    //
    // TODO: show sample usage
    //

    struct llama_vocab;
    struct llama_model;
    struct llama_context;
    struct llama_sampler;

    typedef struct llama_memory_i * llama_memory_t;

    typedef int32_t llama_pos;
    typedef int32_t llama_token;
    typedef int32_t llama_seq_id;

    enum llama_vocab_type {
        LLAMA_VOCAB_TYPE_NONE   = 0, // For models without vocab
        LLAMA_VOCAB_TYPE_SPM    = 1, // LLaMA tokenizer based on byte-level BPE with byte fallback
        LLAMA_VOCAB_TYPE_BPE    = 2, // GPT-2 tokenizer based on byte-level BPE
        LLAMA_VOCAB_TYPE_WPM    = 3, // BERT tokenizer based on WordPiece
        LLAMA_VOCAB_TYPE_UGM    = 4, // T5 tokenizer based on Unigram
        LLAMA_VOCAB_TYPE_RWKV   = 5, // RWKV tokenizer based on greedy tokenization
        LLAMA_VOCAB_TYPE_PLAMO2 = 6, // PLaMo-2 tokenizer based on Aho-Corasick with dynamic programming
        LLAMA_VOCAB_TYPE_TEST   = 7, // Dummy tokenizer for testing: rolling hash of fixed-size chunks -> tokens, tokens -> hex
        LLAMA_VOCAB_TYPE_PLAMO3 = 8, // PLaMo-3 tokenizer with pre-segmentation and dynamic programming
    };

    enum llama_rope_type {
        LLAMA_ROPE_TYPE_NONE   = -1,
        LLAMA_ROPE_TYPE_NORM   = 0,
        LLAMA_ROPE_TYPE_NEOX   = GGML_ROPE_TYPE_NEOX,
        LLAMA_ROPE_TYPE_MROPE  = GGML_ROPE_TYPE_MROPE,
        LLAMA_ROPE_TYPE_IMROPE = GGML_ROPE_TYPE_IMROPE,
        LLAMA_ROPE_TYPE_VISION = GGML_ROPE_TYPE_VISION,
    };

    enum llama_token_type { //TODO: remove, required until per token attributes are available from GGUF file
        LLAMA_TOKEN_TYPE_UNDEFINED    = 0,
        LLAMA_TOKEN_TYPE_NORMAL       = 1,
        LLAMA_TOKEN_TYPE_UNKNOWN      = 2,
        LLAMA_TOKEN_TYPE_CONTROL      = 3,
        LLAMA_TOKEN_TYPE_USER_DEFINED = 4,
        LLAMA_TOKEN_TYPE_UNUSED       = 5,
        LLAMA_TOKEN_TYPE_BYTE         = 6,
    };

    enum llama_token_attr {
        LLAMA_TOKEN_ATTR_UNDEFINED    = 0,
        LLAMA_TOKEN_ATTR_UNKNOWN      = 1 << 0,
        LLAMA_TOKEN_ATTR_UNUSED       = 1 << 1,
        LLAMA_TOKEN_ATTR_NORMAL       = 1 << 2,
        LLAMA_TOKEN_ATTR_CONTROL      = 1 << 3,  // SPECIAL?
        LLAMA_TOKEN_ATTR_USER_DEFINED = 1 << 4,
        LLAMA_TOKEN_ATTR_BYTE         = 1 << 5,
        LLAMA_TOKEN_ATTR_NORMALIZED   = 1 << 6,
        LLAMA_TOKEN_ATTR_LSTRIP       = 1 << 7,
        LLAMA_TOKEN_ATTR_RSTRIP       = 1 << 8,
        LLAMA_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
    };

    // model file types
    enum llama_ftype {
        LLAMA_FTYPE_ALL_F32              = 0,
        LLAMA_FTYPE_MOSTLY_F16           = 1,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_0          = 2,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_1          = 3,  // except 1d tensors
        // LLAMA_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4,  // tok_embeddings.weight and output.weight are F16
        // LLAMA_FTYPE_MOSTLY_Q4_2       = 5,  // support has been removed
        // LLAMA_FTYPE_MOSTLY_Q4_3       = 6,  // support has been removed
        LLAMA_FTYPE_MOSTLY_Q8_0          = 7,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_0          = 8,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_1          = 9,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K          = 10, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_S        = 11, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_M        = 12, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_L        = 13, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_S        = 14, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_M        = 15, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_S        = 16, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_M        = 17, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_K          = 18, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XXS       = 19, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XS        = 20, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K_S        = 21, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XS        = 22, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XXS       = 23, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_S         = 24, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_NL        = 25, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_S         = 26, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_M         = 27, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_S         = 28, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_M         = 29, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_XS        = 30, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_M         = 31, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_BF16          = 32, // except 1d tensors
        //LLAMA_FTYPE_MOSTLY_Q4_0_4_4      = 33, // removed from gguf files, use Q4_0 and runtime repack
        //LLAMA_FTYPE_MOSTLY_Q4_0_4_8      = 34, // removed from gguf files, use Q4_0 and runtime repack
        //LLAMA_FTYPE_MOSTLY_Q4_0_8_8      = 35, // removed from gguf files, use Q4_0 and runtime repack
        LLAMA_FTYPE_MOSTLY_TQ1_0         = 36, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_TQ2_0         = 37, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_MXFP4_MOE     = 38, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_NVFP4         = 39, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q1_0          = 40, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_0          = 41, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_PQ2_0     = 141, // except 1d tensors (Prism group-128 Q2_0; matches published PQ2_0 ggufs)
        LLAMA_FTYPE_MOSTLY_PQ2_0_LEGACY = 142, // pre-rename value for the same format, still found in published ggufs
        LLAMA_FTYPE_MOSTLY_PTQ1_0    = 143, // except 1d tensors (Prism group-128 ternary, 1.75 bpw)
        LLAMA_FTYPE_MOSTLY_Q8_CR         = 42, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_TQ3_1S        = 43, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_TQ4_1S        = 44, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_CR         = 45, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_CR         = 46, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_EXL3          = 47, // exllamav3 trellis weights (GGML_TYPE_EXL3_2..8), except 1d tensors
        LLAMA_FTYPE_MOSTLY_AI4           = 52, // AI+ trellis weights, except 1d tensors
        LLAMA_FTYPE_MOSTLY_F8_E4M3       = 53, // except 1d tensors (local ID: upstream uses 42 = our Q8_CR)
        LLAMA_FTYPE_MOSTLY_AI8H          = 55, // Hadamard-rotated 8-bit integer slabs, except 1d/embd tensors
        LLAMA_FTYPE_MOSTLY_S4G64         = 56, // Signed INT4 tensor-core group-64 slabs, except 1d/embd tensors
        LLAMA_FTYPE_MOSTLY_AI65NL        = 54, // AI6.5NL Base-45 paired INT8 weights, except 1d tensors
        LLAMA_FTYPE_MOSTLY_AIF25_V3      = 59, // 2.5-bit zero-SMEM Irwin-Hall slabs (SPAN=256/128), except 1d/embd tensors
        LLAMA_FTYPE_MOSTLY_AIF35_V3      = 60, // 3.5-bit zero-SMEM Irwin-Hall slabs (SPAN=256/128), except 1d/embd tensors

        LLAMA_FTYPE_GUESSED = 1024, // not specified in the model file
    };

    // Get the model file type (quantization) as a string, e.g. "Q8_0" or "Q4_K - Medium"
    LLAMA_API const char * llama_ftype_name(enum llama_ftype ftype);

    enum llama_rope_scaling_type {
        LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
        LLAMA_ROPE_SCALING_TYPE_NONE        = 0,
        LLAMA_ROPE_SCALING_TYPE_LINEAR      = 1,
        LLAMA_ROPE_SCALING_TYPE_YARN        = 2,
        LLAMA_ROPE_SCALING_TYPE_LONGROPE    = 3,
        LLAMA_ROPE_SCALING_TYPE_MAX_VALUE   = LLAMA_ROPE_SCALING_TYPE_LONGROPE,
    };

    enum llama_pooling_type {
        LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
        LLAMA_POOLING_TYPE_NONE = 0,
        LLAMA_POOLING_TYPE_MEAN = 1,
        LLAMA_POOLING_TYPE_CLS  = 2,
        LLAMA_POOLING_TYPE_LAST = 3,
        LLAMA_POOLING_TYPE_RANK = 4, // used by reranking models to attach the classification head to the graph
    };

    enum llama_attention_type {
        LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1,
        LLAMA_ATTENTION_TYPE_CAUSAL      = 0,
        LLAMA_ATTENTION_TYPE_NON_CAUSAL  = 1,
    };

    enum llama_flash_attn_type {
        LLAMA_FLASH_ATTN_TYPE_AUTO     = -1,
        LLAMA_FLASH_ATTN_TYPE_DISABLED = 0,
        LLAMA_FLASH_ATTN_TYPE_ENABLED  = 1,
    };

    LLAMA_API const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type);

    enum llama_split_mode {
        LLAMA_SPLIT_MODE_NONE    = 0, // single GPU
        LLAMA_SPLIT_MODE_LAYER   = 1, // split layers and KV across GPUs
        LLAMA_SPLIT_MODE_ROW     = 2, // split layers and KV across GPUs, use tensor parallelism if supported
        LLAMA_SPLIT_MODE_TENSOR  = 3,
        LLAMA_SPLIT_MODE_REPLICA = 4, // llama-server only: one full replica per GPU
    };

    enum llama_load_mode {
        LLAMA_LOAD_MODE_AUTO       = -1, // auto-detect based on device capabilities
        LLAMA_LOAD_MODE_NONE       =  0, // no special loading mode
        LLAMA_LOAD_MODE_MMAP       =  1, // memory map the model
        LLAMA_LOAD_MODE_MLOCK      =  2, // force system to keep model in RAM rather than swapping or compressing
        LLAMA_LOAD_MODE_MMAP_MLOCK =  3, // mmap + force system to keep model in RAM rather than swapping or compressing
        LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
    };

    LLAMA_API const char * llama_load_mode_name(enum llama_load_mode load_mode);
    LLAMA_API enum llama_load_mode llama_load_mode_from_str(const char * str);

    enum llama_lazy_mode {
        LLAMA_LAZY_MODE_OFF  = 0, // always read the whole tensor up front
        LLAMA_LAZY_MODE_AUTO = 1, // lazy only for marked tensors larger than 4 GiB (requires mmap)
        LLAMA_LAZY_MODE_ON   = 2, // read the rows of tensors marked by the arch on demand (requires mmap)
    };

    enum llama_context_type {
        LLAMA_CONTEXT_TYPE_DEFAULT = 0,
        LLAMA_CONTEXT_TYPE_MTP     = 1,
    };

    enum llama_moe_cache_mode {
        LLAMA_MOE_CACHE_MODE_UNSPECIFIED = -1,
        LLAMA_MOE_CACHE_MODE_OFF = 0,
        LLAMA_MOE_CACHE_MODE_AUTO = 1,
        LLAMA_MOE_CACHE_MODE_ON = 2,
    };

    // the head on the block of a DFlash draft model
    enum llama_dflash_variant {
        LLAMA_DFLASH_VARIANT_NONE     = -1, // not a DFlash draft model
        LLAMA_DFLASH_VARIANT_DFLASH   = 0,
        LLAMA_DFLASH_VARIANT_DFLASH2  = 1,
        LLAMA_DFLASH_VARIANT_DSPARK   = 2,
        LLAMA_DFLASH_VARIANT_LILICORR = 3,
    };

    // TODO: simplify (https://github.com/ggml-org/llama.cpp/pull/9294#pullrequestreview-2286561979)
    typedef struct llama_token_data {
        llama_token id; // token id
        float logit;    // log-odds of the token
        float p;        // probability of the token
    } llama_token_data;

    typedef struct llama_token_data_array {
        // TODO: consider SoA
        // NOTE: this pointer can be modified by the samplers
        llama_token_data * data;
        size_t size;
        int64_t selected; // this is the index in the data array (i.e. not the token id)
        bool sorted;      // note: do not assume the data is sorted - always check this flag
    } llama_token_data_array;

    typedef bool (*llama_progress_callback)(float progress, void * user_data);

    // Input data for llama_encode/llama_decode
    // A llama_batch object can contain input about one or many sequences
    // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
    //
    // - token  : the token ids of the input (used when embd is NULL)
    // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
    // - pos    : the positions of the respective token in the sequence
    //            (if set to NULL, the token position will be tracked automatically by llama_encode/llama_decode)
    // - seq_id : the sequence to which the respective token belongs
    //            (if set to NULL, the sequence ID will be assumed to be 0)
    // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
    //            (if set to NULL:
    //               - if embeddings: all tokens are output
    //               - if not:        only the last token is output
    //            )
    //
    // [DEPRECATED] use llama_batch_ext instead
    typedef struct llama_batch {
        int32_t n_tokens;

        llama_token  *  token;
        float        *  embd;
        llama_pos    *  pos;
        int32_t      *  n_seq_id;
        llama_seq_id ** seq_id;
        int8_t       *  logits;
    } llama_batch;

    enum llama_model_kv_override_type {
        LLAMA_KV_OVERRIDE_TYPE_INT,
        LLAMA_KV_OVERRIDE_TYPE_FLOAT,
        LLAMA_KV_OVERRIDE_TYPE_BOOL,
        LLAMA_KV_OVERRIDE_TYPE_STR,
    };

    enum llama_model_meta_key {
        LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE,
        LLAMA_MODEL_META_KEY_SAMPLING_TOP_K,
        LLAMA_MODEL_META_KEY_SAMPLING_TOP_P,
        LLAMA_MODEL_META_KEY_SAMPLING_MIN_P,
        LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY,
        LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD,
        LLAMA_MODEL_META_KEY_SAMPLING_TEMP,
        LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N,
        LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,
    };

    enum llama_process_type {
        LLAMA_PROCESS_TYPE_ENCODE,
        LLAMA_PROCESS_TYPE_DECODE,
    };

    struct llama_model_kv_override {
        enum llama_model_kv_override_type tag;

        char key[128];

        union {
            int64_t val_i64;
            double  val_f64;
            bool    val_bool;
            char    val_str[128];
        };
    };

    struct llama_model_tensor_buft_override {
        const char * pattern;
        ggml_backend_buffer_type_t buft;
    };

    struct llama_model_params {
        // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
        ggml_backend_dev_t * devices;

        // NULL-terminated list of buffer types to use for tensors that match a pattern
        const struct llama_model_tensor_buft_override * tensor_buft_overrides;

        int32_t n_gpu_layers; // number of layers to store in VRAM, a negative value means all layers
        enum llama_split_mode split_mode; // how to split the model across multiple GPUs
        enum llama_load_mode  load_mode;  // how to load the model

        enum llama_lazy_mode lazy_mode; // on-demand reading of tensors marked by the arch

        // the GPU that is used for the entire model when split_mode is LLAMA_SPLIT_MODE_NONE
        int32_t main_gpu;

        // proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()
        const float * tensor_split;

        // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
        // If the provided progress_callback returns true, model loading continues.
        // If it returns false, model loading is immediately aborted.
        llama_progress_callback progress_callback;

        // context pointer passed to the progress callback
        void * progress_callback_user_data;

        // override key-value pairs of the model meta data
        const struct llama_model_kv_override * kv_overrides;

        // Optional donor for identical output/embedding tensors; storage remains alive with the borrower.
        const struct llama_model * tensor_borrow_from;

        // Optional directory for retaining prepared host safetensors across launches (Linux only).
        const char * repack_cache;

        // Optional directory holding a mirror copy of model shard files for dual-NVMe cold-expert striping.
        const char * moe_mirror_dir;

        // Keep the booleans together to avoid misalignment during copy-by-value.
        bool vocab_only;      // only load the vocabulary, no weights
        bool check_tensors;   // validate model tensor data
        bool use_extra_bufts; // use extra buffer types (used for weight repacking)
        bool no_host;         // bypass host buffer allowing extra buffers to be used
        bool no_alloc;        // only load metadata and simulate memory allocations
        bool load_mtp;        // whether to load MTP layers
        bool fit_ram;         // cap optional model read-ahead using available host RAM
        bool fit_ram_full_arena; // fork: launcher RAM-only fit may keep the full expert arena when RAM has headroom
        bool sj_kvarn;        // an SJ-KVaRN KV cache is planned: mirror the attention subgraph under SPLIT_MODE_TENSOR
        bool sjkv_heads_veto; // fork (SJKVG4): the caller found a setting the default head-split SJ-KVaRN attention cannot
                              // serve (-nkvo, SJ edge layers, WUSH, a drafter off the -sm tensor cards): keep it replicated
        bool moe_cache_expected; // fork (NANODEF): the caller says the VRAM expert cache will be built for this load (default false = unknown); appended, offsets of the fields above unchanged
        uint8_t compact_draft_moe_mode; // 0 = off, 1/2 = MTP/ext host-tiered, 3/4 = MTP/ext in-VRAM Q2_K, 5/6 = MTP/ext host-tiered Q2_K
        // fork: routed experts that n_gpu_layers and tensor_buft_overrides put on the GPU stay there when they fit in its
        // free memory (default true). false = the caller has decided the expert placement itself: the page-locked host
        // storage takes all experts unless LLAMA_MOE_ARENA=off. Appended, the fields above keep their offsets
        bool moe_keep_on_gpu;
        // fork: the caller has placed whole layers of routed experts in host memory by overrides and checked that the others
        // fit on the GPU: page-lock those in host memory, leave the others where they are (default false). Needs 4 GiB of
        // RAM to stay available, otherwise they stay in model file pages. LLAMA_MOE_ARENA=off does not switch this off
        bool moe_lock_host_experts;
    };

    struct llama_sampler_seq_config {
        llama_seq_id           seq_id;
        struct llama_sampler * sampler;
    };

    // NOTE: changing the default values of parameters marked as [EXPERIMENTAL] may cause crashes or incorrect results in certain configurations
    //       https://github.com/ggml-org/llama.cpp/pull/7544
    struct llama_context_params {
        uint32_t n_ctx;                 // text context, 0 = from model
        uint32_t n_batch;               // logical maximum batch size that can be submitted to llama_decode
        uint32_t n_ubatch;              // physical maximum batch size
        uint32_t n_seq_max;             // max number of sequences (i.e. distinct states for recurrent models)
        uint32_t n_rs_seq;              // number of recurrent-state snapshots per seq for rollback (0 = no rollback) [EXPERIMENTAL]
        bool     gdn_replay;            // ingredient-replay rollback instead of full K-snapshots when n_rs_seq > 0 [EXPERIMENTAL]
        uint32_t n_outputs_max;         // max outputs in a ubatch (0 = n_batch)
        uint32_t n_outputs_max_per_seq; // max outputs per sequence (0 = n_outputs_max)
        int32_t  n_threads;             // number of threads to use for generation
        int32_t  n_threads_batch;       // number of threads to use for batch processing

        enum llama_context_type      ctx_type;          // set the context type (e.g. MTP)
        enum llama_rope_scaling_type rope_scaling_type; // RoPE scaling type, from `enum llama_rope_scaling_type`
        enum llama_pooling_type      pooling_type;      // whether to pool (sum) embedding results by sequence id
        enum llama_attention_type    attention_type;    // attention type to use for embeddings
        enum llama_flash_attn_type   flash_attn_type;   // when to enable Flash Attention

        // ref: https://github.com/ggml-org/llama.cpp/pull/2054
        float    rope_freq_base;   // RoPE base frequency, 0 = from model
        float    rope_freq_scale;  // RoPE frequency scaling factor, 0 = from model
        float    yarn_ext_factor;  // YaRN extrapolation mix factor, negative = from model
        float    yarn_attn_factor; // YaRN magnitude scaling factor
        float    yarn_beta_fast;   // YaRN low correction dim
        float    yarn_beta_slow;   // YaRN high correction dim
        uint32_t yarn_orig_ctx;    // YaRN original context size

        ggml_backend_sched_eval_callback cb_eval;
        void * cb_eval_user_data;

        enum ggml_type type_k; // data type for K cache [EXPERIMENTAL]
        enum ggml_type type_v; // data type for V cache [EXPERIMENTAL]
        enum ggml_type type_s; // data type for the gated delta-net recurrent state cache: f32 (default), bf16, f16 or q8_0 [EXPERIMENTAL]

        enum llama_moe_cache_mode moe_cache_mode; // runtime MoE expert cache mode
        int32_t moe_prefetch;                     // experimental: 0 off, -1 auto, 1..3 future layers
        size_t moe_cache_budget_mib;               // 0 uses the provider's available-memory budget
        int32_t moe_skip_tail;                     // LOSSY: 0 off; 1..9 = leave out a non-resident expert that every token of a single-sequence decode window ranks at this position or later [EXPERIMENTAL]
        bool moe_skip_mass;                        // LOSSY: enable the configured weight-budget policy independently of route rank
        size_t moe_cache_size;      // device cache in bytes for the experts kept in host memory, split among the devices like the layers, 0 = auto-size (one GPU, host experts; LLAMA_MOE_CACHE_AUTO=0 = off), SIZE_MAX = off [EXPERIMENTAL]
        float  moe_cache_cpu_share; // share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded [EXPERIMENTAL]

        // Expert keep policy for CPU-held MoE experts (#215/#217) [EXPERIMENTAL]
        int32_t      moe_draft_keep; // MTP draft context only, lossless for the output: leave out experts at route rank >= N that are not resident on the device (-1 = off)
        const char * moe_keep_map;   // non-MTP contexts, LOSSY (changes answers): "N" or "a-b:N,c:M,..." per model layer, same rule as moe_draft_keep (NULL or "" = off)

        // Abort callback
        // if it returns true, execution of llama_decode() will be aborted
        // currently works only with CPU execution
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;

        // SJ-KVaRN attention cache: F16, Q8_0 or TQ6_0 sink + tail, sealed low-bit body.
        // bits_k/bits_v > 0 enable it; flash attention is required.
        uint32_t sj_kvarn_bits_k; // 0 = off
        uint32_t sj_kvarn_bits_v; // 0 = off
        uint32_t sj_kvarn_tail;   // recent positions kept unsealed (multiple of 128, default 4096)
        uint32_t sj_kvarn_sink;   // leading positions kept unsealed (multiple of 64)
        enum ggml_type sj_kvarn_body_type; // F32 sentinel = SJ-KVaRN scalar records, I16 sentinel = SJ-KVaRN with trellis-coded payloads (built-in codebooks), COUNT = auto (trellis for the 3/3, 3/2, 2/2 pairs, scalar otherwise), TURBO4_0 = stored-domain Turbo4
        enum ggml_type sj_kvarn_sink_type; // COUNT (default) inherits staging (required with Q8_0); F16 keeps a separate sink and needs TQ6_0 staging
        enum ggml_type sj_kvarn_staging_type; // stored-domain Q8_0 (default; LLAMA_SJKVARN_Q8_STAGING=0 restores TQ6_0), TQ6_0 or F16 for the tail (and an inheriting sink)
        uint32_t sj_kvarn_tail_max; // 0 = fixed tail; otherwise batch compression between tail and tail_max (default 4864 with Q8_0, 8192 with LLAMA_SJKVARN_Q8_STAGING=0)
        uint32_t sj_kvarn_edge_layers; // tiered body: KV layers within the first and last N model layers seal at sj_kvarn_edge_bits_k/v (0 = uniform)
        uint32_t sj_kvarn_edge_bits_k; // edge-tier body bits (default 4/4)
        uint32_t sj_kvarn_edge_bits_v;
        enum ggml_type sj_kvarn_edge_body_type; // edge-tier codec: COUNT = auto (trellis only for a trellis pair when sj_kvarn_body_type is trellis/auto), F32 scalar, I16 trellis
        uint32_t sj_kvarn_flush_chunk; // adaptive tail: max groups sealed per small (decode) ubatch; 0 = whole flush at once
        uint32_t kv_gpu_tokens; // fork: QSA resident KV cells with SJ-KVaRN; 0 = keep the full body on device
        const char * sj_kvarn_transform; // EXPERIMENTAL (arXiv 2609.38121 WUSH-KV): per-layer K/V transform file replacing the Hadamard; NULL = off

        // Keep the booleans together and at the end of the struct to avoid misalignment during copy-by-value.
        bool embeddings;  // if true, extract embeddings (together with logits, except for a pooling type other than NONE)
        bool offload_kqv; // offload the KQV ops (including the KV cache) to GPU
        bool no_perf;     // measure performance timings
        bool op_offload;  // offload host tensor operations to device
        bool swa_full;    // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
                          // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
                          //       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
        bool kv_unified;  // use a unified buffer across the input sequences when computing the attention
                          // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
                          // ref: https://github.com/ggml-org/llama.cpp/pull/14363

        // [EXPERIMENTAL]
        // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
        // note: the samplers must be sampler chains (i.e. use llama_sampler_chain_init)
        struct llama_sampler_seq_config * samplers;
        size_t                            n_samplers;

        // a source/target/parent context
        // can be utilized in various ways, for example by sharing results or llama_memory between 2 contexts
        struct llama_context * ctx_other;

        // [EXPERIMENTAL] draft-only vocabulary shortlist for MTP draft contexts: path to a
        // `llama-mtp-vocab-v1` map. The draft head then scores only the listed token rows and the
        // backend draft sampler maps its picks back to real token ids. NULL = full vocabulary.
        const char * draft_vocab_map;

        // [EXPERIMENTAL] number of trailing entries of `draft_vocab_map` that are adaptive "hot"
        // slots: the runtime may repoint them at token ids seen in recent requests (see
        // llama_draft_vocab_observe / llama_draft_vocab_refresh). 0 = the map is fully static.
        int32_t draft_vocab_hot;

        // [EXPERIMENTAL] block-granular KV cache streaming: total shared CUDA
        // arena (compute workspace + resident KV pages + transfer ring), in
        // MiB. 0 disables streaming.
        // Appended here (not with the other [EXPERIMENTAL] fields above) so
        // a caller built against a pre-streaming header keeps the same
        // offsets for every field before it.
        uint32_t kv_stream_arena_mib;

        // [EXPERIMENTAL] MTP draft contexts only: attention window over the drafter's own KV.
        // > 0 = the draft KV cache keeps only the last draft_attn_window positions plus the first
        // draft_attn_sink positions (a sliding-window ring). 0 = full attention (default).
        int32_t draft_attn_window;
        int32_t draft_attn_sink;

        // SJ-KVaRN with kv_unified (one shared record pool): the most cells one sequence may hold (--slot-ctx, the
        // largest slot cap). The worst-case graph is reserved over this many cells instead of the whole pool.
        // 0 = whole pool (default).
        uint32_t n_ctx_seq_cap;

        // fork (WIN0LOAN) MTP draft contexts with draft_attn_window > 0 and several sequences only: the draft window
        // may grow at runtime past draft_attn_window (the floor, which the fit and the boot size count) up to this many
        // positions while the device has free memory, and shrinks back toward the floor when that memory is needed.
        // 0 = off (the window stays draft_attn_window); < 0 = up to the whole context.
        int32_t draft_attn_window_max;

        // fork (ELASTICMEM): number of parallel slots (server -np); 0 = infer from n_seq_max.
        // Keys the paged MU elastic KV default so -np 1 with extra sequences (SPEC_TREE, CFG) keeps the fixed pool.
        uint32_t n_parallel;

        // Remaining device free margin (MiB) verified by common_fit_params on single-GPU runs (0 = unset).
        // Used by dynamic ub sizing on small cards (<20 GB) to avoid growing into headed/headless VRAM caps.
        uint32_t fit_margin_free_mib;

        // Per-context LLAMA_DSPINE_PIPE override (-1 = read LLAMA_DSPINE_PIPE env, 0..2 = explicit mode).
        int32_t dspine_pipe_mode;

        // Per-context Dynamic Tiered KV mode (-1 = read LLAMA_KV_TIER env, 0 = auto, 1 = on, 2 = off).
        // Under auto (default), Dynamic Tiered KV engages ONLY when the requested context exceeds available
        // GPU VRAM (or when a sub-context --kv-gpu-tokens ceiling is active), staying on standard all-VRAM KV otherwise.
        int32_t kv_tier_mode;

        // True when --kv-gpu-tokens / LLAMA_ARG_KV_GPU_TOKENS was explicitly set by the caller
        // (distinguishes explicit GPU-only --kv-gpu-tokens 0 from implicit default clearing).
        bool kv_gpu_tokens_explicit;

        // Compact partial MoE drafter: bounded hot-expert GPU cache budget in bytes (0 = off).
        // When compact_draft_moe_mtp_only is true, scopes the cache to built-in MTP layers (il >= n_layer());
        // otherwise caches all host-resident MoE layers of an external -md draft model.
        size_t compact_draft_moe_cache_bytes;
        bool   compact_draft_moe_mtp_only;

        // Draft contexts: LSA (LLAMA_LSA_*) never runs on this context's KV cache and its LSA checks are skipped, so a
        // target-only LSA setup (e.g. LLAMA_LSA_RESIDENT) does not refuse a plain drafter cache. DFlash/DSpark/EAGLE3
        // models are exempt without it; MTP contexts keep their own rule.
        bool no_lsa;

        // Dynamic ubatch: the prompt rows the first compute reserve is sized for (0 = 512, at most n_ubatch). Larger prompt
        // batches than this run only while free memory allows it. The memory fit sets it when it keeps room for them
        // (LLAMA_MOEPLACE_UB); LLAMA_UB_FIT_ROWS goes first when it is set.
        uint32_t n_ubatch_reserve;
    };

    struct llama_model_tensor_override {
        const char * pattern;
        enum ggml_type type;
    };

    struct llama_model_imatrix_data {
        const char * name;
        const float * data;
        size_t size;
    };

    // model quantization parameters
    typedef struct llama_model_quantize_params {
        int32_t nthread;                                            // number of threads to use for quantizing, if <=0 will use std::thread::hardware_concurrency()
        enum llama_ftype ftype;                                     // quantize to this llama_ftype
        enum ggml_type output_tensor_type;                          // output tensor type
        enum ggml_type token_embedding_type;                        // token embeddings tensor type
        bool allow_requantize;                                      // allow quantizing non-f32/f16 tensors
        bool quantize_output_tensor;                                // quantize output.weight
        bool only_copy;                                             // only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored
        bool pure;                                                  // quantize all tensors to the default type
        bool keep_split;                                            // quantize to the same number of shards
        bool dry_run;                                               // calculate and show the final quantization size without performing quantization
        const struct llama_model_imatrix_data * imatrix;            // pointer to importance matrix data
        const struct llama_model_kv_override * kv_overrides;        // pointer to kv overrides
        const struct llama_model_tensor_override * tt_overrides;    // pointer to tensor overrides
        const int32_t * prune_layers;                               // pointer to layer indices to prune
        size_t max_buf_size;                                        // max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)
        const struct llama_model_imatrix_data * activations;        // pointer to activations data
        const struct llama_model_imatrix_data * statistics;         // pointer to statistics data
        const char * const * stats_schema;                          // pointer to statistics schema names
        float target_bpw;                                           // target bits per weight (bpw)
        int64_t target_size;                                        // target file size in bytes
        const char * state_file;                                    // pointer to bpw state file
        const enum ggml_type * target_exclude;                      // pointer to excluded GGML_TYPEs
        ggml_abort_callback abort_callback;                         // callback to abort quantization
        void * abort_callback_data;                                 // pointer to user data for abort_callback
    } llama_model_quantize_params;

    typedef struct llama_logit_bias {
        llama_token token;
        float bias;
    } llama_logit_bias;

    typedef struct llama_sampler_chain_params {
        bool no_perf; // whether to measure performance timings
    } llama_sampler_chain_params;

    // used in chat template
    typedef struct llama_chat_message {
        const char * role;
        const char * content;
    } llama_chat_message;

    // lora adapter
    struct llama_adapter_lora;

    LLAMA_API const char * llama_version(void);

    // Helpers for getting default parameters
    // TODO: update API to start accepting pointers to params structs (https://github.com/ggml-org/llama.cpp/discussions/9172)
    LLAMA_API struct llama_model_params          llama_model_default_params(void);
    LLAMA_API struct llama_context_params        llama_context_default_params(void);
    LLAMA_API struct llama_sampler_chain_params  llama_sampler_chain_default_params(void);
    LLAMA_API struct llama_model_quantize_params llama_model_quantize_default_params(void);

    // Initialize the llama + ggml backend
    // Call once at the start of the program
    LLAMA_API void llama_backend_init(void);

    // Call once at the end of the program - currently only used for MPI
    LLAMA_API void llama_backend_free(void);

    // Optional: enable numa optimizations
    // TODO: deprecate and make part of llama_backend_init()
    LLAMA_API void llama_numa_init(enum ggml_numa_strategy numa);

    // Optional: an auto threadpool gets created in ggml if not passed explicitly
    LLAMA_API void llama_attach_threadpool(
            struct llama_context * ctx,
               ggml_threadpool_t   threadpool,
               ggml_threadpool_t   threadpool_batch);

    LLAMA_API void llama_detach_threadpool(struct llama_context * ctx);

    typedef void (*llama_model_set_tensor_data_t)(struct ggml_tensor * tensor, void * userdata);

    // Create a new model from GGUF metadata as well as a function to set the tensor data
    //   - tensors are created as GGML_TYPE_F32 by default,
    //     override by adding a tensor with the same name but a different name to the context
    LLAMA_API struct llama_model * llama_model_init_from_user(
                    struct gguf_context * metadata,
          llama_model_set_tensor_data_t   set_tensor_data,    // function to initialize tensor data with
                                   void * set_tensor_data_ud, // userdata for function
              struct llama_model_params   params);

    // Load a model from a file (GGUF or native safetensors model directory)
    // If the file is split into multiple parts, the file name must follow this pattern: <name>-%05d-of-%05d.gguf
    // If the split file name does not follow this pattern, use llama_model_load_from_splits
    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
              struct llama_model_params   params);

    // Load only GGUF metadata (supports both GGUF files and native safetensors directories)
    LLAMA_API struct gguf_context * llama_model_load_metadata(
                             const char * path);

    // Load a model from an open FILE pointer
    // The GGUF is read from the current position, so it can be embedded in a larger file
    // mmap needs the GGUF data section at a file offset to be aligned to the CPU tensor alignment (32 bytes)
    LLAMA_API struct llama_model * llama_model_load_from_file_ptr(
                                   FILE * file,
              struct llama_model_params   params);

    // Load a model from multiple splits (support custom naming scheme)
    // The paths must be in the correct order
    LLAMA_API struct llama_model * llama_model_load_from_splits(
                             const char ** paths,
                                 size_t    n_paths,
              struct llama_model_params    params);

    LLAMA_API void llama_model_save_to_file(
            const struct llama_model * model,
                        const char * path_model);

    LLAMA_API void llama_model_free(struct llama_model * model);

    LLAMA_API struct llama_context * llama_init_from_model(
                     struct llama_model * model,
            struct llama_context_params   params);

    // Frees all allocated memory
    LLAMA_API void llama_free(struct llama_context * ctx);

    LLAMA_API int64_t llama_time_us(void);

    LLAMA_API size_t llama_max_devices(void);
    LLAMA_API size_t llama_max_parallel_sequences(void);
    LLAMA_API size_t llama_max_tensor_buft_overrides(void);

    LLAMA_API bool llama_supports_mmap       (void);
    LLAMA_API bool llama_supports_mlock      (void);
    LLAMA_API bool llama_supports_gpu_offload(void);
    LLAMA_API bool llama_supports_rpc        (void);

    // NOTE: After creating a llama_context, it is recommended to query the actual values using these functions
    //       In some cases the requested values via llama_context_params may differ from the actual values used by the context
    //       ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    LLAMA_API uint32_t llama_n_ctx      (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ctx_seq  (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_batch    (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ubatch   (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_seq_max  (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_rs_seq   (const struct llama_context * ctx);

    // TREE1SEQ [EXPERIMENTAL]: tree verify in one sequence (common/spec-tree1seq.h has the layout and the walk).
    // llama_tree1seq_unsupported: NULL when the context's memory can take a tree, else why not (recurrent or hybrid
    //   memory needs the tree recurrence kernel; SJ-KVaRN, SWA, multi-stream and transposed-V caches are not handled).
    // llama_tree1seq_set: the next llama_decode carries a tree as the LAST n_cols tokens of seq in the batch, one
    //   ubatch, columns in depth-first pre-order: parent[0] = -1, parent[c] < c, position of column c = position of
    //   column 0 + depth(c). Attention inside the tree then sees a node's ancestors and itself only.
    // llama_tree1seq_commit: after that decode, keep the root path path_cols[0..n) of seq's tree (path_cols[0] = 0, each
    //   the parent's child): its K/V rows move to positions column-0 + 0..n-1 and every other tree cell is freed.
    //   One tree per sequence and decode; several sequences may each carry one. n_cols = 0 drops an arm.
    // llama_tree1seq_declined: after that decode, NULL when the tree was verified as a tree, else why it fell back to
    //   its chain (columns 0..L, parent[c] = c - 1): split over ubatches or non-consecutive cells. Only the chain rows'
    //   logits are exact then, and commit takes a chain prefix only. A batch that breaks the layout above (tree split
    //   over llama_decode calls, a tree row in two sequences, wrong positions) drops the arm at llama_decode instead,
    //   and the decode refuses the batch (-1) if its positions fall. Each reason logs one "[TREE1SEQ] declined" line.
    LLAMA_API const char * llama_tree1seq_unsupported(struct llama_context * ctx);
    LLAMA_API bool llama_tree1seq_set   (struct llama_context * ctx, llama_seq_id seq, const int32_t * parent, int32_t n_cols);
    LLAMA_API bool llama_tree1seq_commit(struct llama_context * ctx, llama_seq_id seq, const int32_t * path_cols, int32_t n);
    LLAMA_API const char * llama_tree1seq_declined(struct llama_context * ctx, llama_seq_id seq);
    // TREELITE-b (light tree verify, src/llama-spec-leaf.h). Arms a tree leaf for the decode calls that follow: the
    // ubatch whose last row sits at position leaf_pos runs that row as a leaf, a token whose context is the cache plus
    // the rows before the n_skip rows in front of it (n_skip >= 1: the other branch, which the leaf does not see).
    // The leaf is stored at leaf_pos like a chain row; the caller removes it again (llama_memory_seq_rm from leaf_pos)
    // before the sequence continues. Returns false, with nothing armed, when the context cannot run a leaf (only the
    // Inkling 2 hybrid memory with one sequence per decode, no LSA). Never armed: no code path changes.
    LLAMA_API bool     llama_spec_leaf_set(struct llama_context * ctx, llama_pos leaf_pos, int32_t n_skip);
    // disarms; returns how many ubatches ran with the leaf since llama_spec_leaf_set (the caller expects exactly 1,
    // anything else means the leaf row was decoded as a plain chain row and must not be used)
    LLAMA_API int32_t  llama_spec_leaf_end(struct llama_context * ctx);
    // Token-based verification uses distinct symbols from the old tokenless ABI. Rebuild callers with this header.
    // Begin returns zero when disabled or ineligible. Commit requires the owning sequence and token.
    // Accepted rows exclude any previously credited replay prefix. Zero cancels the transaction.
    LLAMA_API uint64_t llama_moe_verify_begin_v2 (struct llama_context * ctx, llama_seq_id seq_id, int32_t n_guaranteed, int32_t n_total);
    // Blocker #6: extended arm carrying already-accounted replay prefix rows [0..n_skip_prefix) and replay mode
    // so checkpoint-restored accepted rows commit sequentially one-by-one without double-crediting prefix rows.
    LLAMA_API uint64_t llama_moe_verify_begin_ex(
            struct llama_context * ctx,
            llama_seq_id           seq_id,
            int32_t                n_skip_prefix,
            int32_t                n_guaranteed,
            int32_t                n_total,
            bool                   is_replay);
    LLAMA_API bool     llama_moe_verify_commit_v2(struct llama_context * ctx, llama_seq_id seq_id, uint64_t token, int32_t n_accepted_rows);
    // [FOLDAHEAD] LLAMA_GDN_FOLD_AHEAD=1 only (a no-op returning 0 otherwise, or without --gdn-replay): fold the
    // accepted prefix of each listed seq's pending GDN replay into its checkpoint, launched asynchronously on a
    // separate (lowest-priority) stream of the GPU that holds the recurrent rows, so it overlaps what the caller runs
    // next (the drafter, on its own context). Returns the number of seqs folded. llama_gdn_fold_wait() blocks until
    // the fold is done; decode, encode, synchronize and every state call of the context wait for it first.
    LLAMA_API int32_t  llama_gdn_fold_ahead(struct llama_context * ctx, const llama_seq_id * seqs, int32_t n_seqs);
    LLAMA_API void     llama_gdn_fold_wait (struct llama_context * ctx);
    // bytes one more recurrent-state snapshot (n_rs_seq + 1) costs per sequence on this model: conv state + full
    // recurrent state per recurrent layer at type_s, or with gdn_replay the per-token replay ingredients instead of
    // the state; 0 for a model without recurrent layers
    LLAMA_API size_t   llama_model_rs_seq_bytes(const struct llama_model * model, enum ggml_type type_s, bool gdn_replay);
    // widest batch (tokens per sequence) whose whole length can be rolled back in place on a recurrent/hybrid
    // context (LLAMA_RS_KEEP_BASE=1, ring layout); 0 = not available
    LLAMA_API uint32_t llama_n_rs_keep_base(void);
    // Ask a recurrent/hybrid context to keep the recurrent state from before the next decode on the device. That decode
    // must be one ubatch of exactly n_tokens tokens of one sequence, n_tokens > n_rs_seq + 1. Afterwards
    // llama_memory_seq_rm() can take back up to n_rs_seq - 1 tokens, or the whole batch, without a saved state.
    // false = this context cannot do it (save the state instead). n_tokens = 0 ends the request: call it after the decode.
    LLAMA_API bool     llama_rs_keep_next    (struct llama_context * ctx, uint32_t n_tokens);
    LLAMA_API uint32_t llama_rs_keep_next_max(struct llama_context * ctx); // widest n_tokens it takes, 0 = none

    LLAMA_API const struct llama_model * llama_get_model   (const struct llama_context * ctx);
    LLAMA_API           llama_memory_t   llama_get_memory  (const struct llama_context * ctx);
    LLAMA_API  enum llama_pooling_type   llama_pooling_type(const struct llama_context * ctx); // TODO: rename to llama_get_pooling_type

    // Return the *effective* K/V cache tensor type currently used by the context's memory.
    // This can differ from the type_k/type_v requested via llama_context_params: some memory
    // implementations silently rewrite the requested type at construction time (e.g. TurboQuant
    // "auto-asymmetric" upgrades K to q8_0 for models with GQA ratio >= 6 when a symmetric turbo
    // K+V cache was requested, to avoid catastrophic quality loss - see llama_kv_cache's ctor and
    // its "auto-asymmetric" LLAMA_LOG_WARN).
    //
    // Returns GGML_TYPE_COUNT if ctx is NULL, if the memory has no K/V cache at all (e.g. pure
    // recurrent/Mamba-style memory), or if the memory is a composite of multiple sub-caches that
    // can legitimately hold different effective types (e.g. DSV4's raw/CSA/HCA/indexer caches).
    LLAMA_API enum ggml_type llama_get_kv_cache_type_k(const struct llama_context * ctx);
    LLAMA_API enum ggml_type llama_get_kv_cache_type_v(const struct llama_context * ctx);

    LLAMA_API const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model);
    LLAMA_API enum llama_rope_type       llama_model_rope_type(const struct llama_model * model);

    LLAMA_API int32_t llama_model_n_ctx_train  (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd       (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_inp   (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_out   (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_nextn (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer      (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer_nextn(const struct llama_model * model);

    // Residual stream copies carried per token between layers (hyper-connection models), 1 for all other models
    LLAMA_API int32_t llama_model_n_residual_streams(const struct llama_model * model);

    // Dynamic loop-adapter pass count bounds for this model (1 when no scalable loop adapter is loaded)
    LLAMA_API int32_t llama_model_loop_passes_min    (const struct llama_model * model);
    LLAMA_API int32_t llama_model_loop_passes_default(const struct llama_model * model);
    LLAMA_API int32_t llama_model_loop_passes_max    (const struct llama_model * model);
    // fork (SJKVG4): the model was loaded for an SJ-KVaRN cache (sj_kvarn), and whether its -sm tensor attention is
    // head-split (false = replicated or not tensor-split); a drafter that reads its cache in place must match the layout
    LLAMA_API bool    llama_model_sj_kvarn_planned(const struct llama_model * model);
    LLAMA_API bool    llama_model_sjkv_heads_split(const struct llama_model * model);
    // device that holds the weights of layer il (nullptr if il is out of range)
    LLAMA_API ggml_backend_dev_t llama_model_dev_layer(const struct llama_model * model, int32_t il);
    // deterministic hex digest of resolved layer/output/tensor device and buffer-type placement;
    // returns length written (excluding NUL) or -1 if placement is unallocated or cannot be resolved
    LLAMA_API int32_t llama_model_placement_digest(const struct llama_model * model, char * buf, size_t buf_size);
    LLAMA_API int32_t llama_model_n_layer_swa  (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_head       (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_head_kv    (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_swa        (const struct llama_model * model);

    // Get the model's RoPE frequency scaling factor
    LLAMA_API float llama_model_rope_freq_scale_train(const struct llama_model * model);

    // Returns the number of classifier outputs (only valid for classifier models)
    // Undefined behavior for non-classifier models
    LLAMA_API uint32_t llama_model_n_cls_out(const struct llama_model * model);

    // Returns label of classifier output by index (<n_cls_out). Returns nullptr if no label provided
    LLAMA_API const char * llama_model_cls_label(const struct llama_model * model, uint32_t i);

    LLAMA_API enum llama_vocab_type llama_vocab_type(const struct llama_vocab * vocab);

    LLAMA_API int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab);

    // Functions to access the model's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_model_meta_count(const struct llama_model * model);

    // Get sampling metadata key name. Returns nullptr if the key is invalid
    LLAMA_API const char * llama_model_meta_key_str(enum llama_model_meta_key key);

    // Get metadata key name by index
    LLAMA_API int32_t llama_model_meta_key_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_model_meta_val_str_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // GGUF metadata arrays of strings
    // currently, only these keys are support:
    // - tokenizer.tts_dicts
    // - tokenizer.tts_dict.*

    // Get the number of elements, or -1 if there is no such array
    LLAMA_API int32_t llama_model_meta_arr_n(const struct llama_model * model, const char * key);

    // Get element i, owned by the model; nullptr if not found
    LLAMA_API const char * llama_model_meta_arr_str(const struct llama_model * model, const char * key, int32_t i);

    // Get a string describing the model type
    LLAMA_API int32_t llama_model_desc(const struct llama_model * model, char * buf, size_t buf_size);

    // Get the model file type (quantization), e.g. LLAMA_FTYPE_MOSTLY_Q8_0
    LLAMA_API enum llama_ftype llama_model_ftype(const struct llama_model * model);

    // Returns the total size of all the tensors in the model in bytes
    LLAMA_API uint64_t llama_model_size(const struct llama_model * model);
    // Resident pinned expert storage, excluded from prompt-cache RAM budgets.
    LLAMA_API uint64_t llama_model_moe_arena_size(const struct llama_model * model);
    // Expert bytes an expert-arena model left unpinned in file pages because RAM was short at load (0 when pinned).
    LLAMA_API uint64_t llama_model_moe_unpinned_size(const struct llama_model * model);
    // Deferred host RAM bytes that an active Stage 1 Dynamic Tiered KV cache will pin upon Stage 2 cutover.
    LLAMA_API uint64_t llama_kv_tier_planned_host_bytes(const struct llama_context * ctx);
    // Pause/resume dynamic KV tier cutover and Stage 3 shrinking during transient GPU swaps (e.g. mmproj-vram-swap).
    LLAMA_API void     llama_kv_tier_pause_push(void);
    LLAMA_API void     llama_kv_tier_pause_pop(void);

    // Get the default chat template. Returns nullptr if not available
    // If name is NULL, returns the default chat template
    LLAMA_API const char * llama_model_chat_template(const struct llama_model * model, const char * name);

    // Returns the total number of parameters in the model
    LLAMA_API uint64_t llama_model_n_params(const struct llama_model * model);

    // Returns true if the model contains an encoder that requires llama_encode() call
    LLAMA_API bool llama_model_has_encoder(const struct llama_model * model);

    // Returns true if the model contains a decoder that requires llama_decode() call
    LLAMA_API bool llama_model_has_decoder(const struct llama_model * model);

    // For encoder-decoder models, this function returns id of the token that must be provided
    // to the decoder to start generating output sequence. For other models, it returns -1.
    LLAMA_API llama_token llama_model_decoder_start_token(const struct llama_model * model);

    // Returns true if the model is recurrent (like Mamba, RWKV, etc.)
    LLAMA_API bool llama_model_is_recurrent(const struct llama_model * model);

    // Returns true if the model is hybrid (like Jamba, Granite, etc.)
    LLAMA_API bool llama_model_is_hybrid(const struct llama_model * model);

    // Returns true if the model is diffusion-based (like LLaDA, Dream, etc.)
    LLAMA_API bool llama_model_is_diffusion(const struct llama_model * model);

    // Returns 0 on success
    LLAMA_API uint32_t llama_model_quantize(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);

    //
    // NextN / speculative draft model queries
    //

    // the DFlash variant the model loader picked from the head of the draft
    LLAMA_API enum llama_dflash_variant llama_model_dflash_variant(const struct llama_model * model);

    // DFlash2 selector: number of candidate tokens the draft keeps per block position from its logits
    // (the packed lattice also holds the top_k x top_k pairwise transition scores); 0 if the model has no selector head
    LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);
    // true when the drafter carries the DFlash-2 selector tensors (not DSpine)
    LLAMA_API bool    llama_model_dflash_has_selector(const struct llama_model * model);

    // returns pointer to the target-model layer indices
    LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
    // returns the number of extracted layers from target model
    LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

    //
    // Adapters
    //

    // Load a LoRA adapter from file
    // The adapter is valid as long as the associated model is not freed
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init(
            struct llama_model * model,
            const char * path_lora);

    // Load a LoRA adapter from an open FILE pointer, reading from its current position
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(
            struct llama_model * model,
            FILE * file);

    // Functions to access the adapter's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_adapter_meta_val_str(const struct llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_adapter_meta_count(const struct llama_adapter_lora * adapter);

    // Get metadata key name by index
    LLAMA_API int32_t llama_adapter_meta_key_by_index(const struct llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_adapter_meta_val_str_by_index(const struct llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size);

    // Manually free a LoRA adapter
    // NOTE: loaded adapters that are not manually freed will be freed when the associated model is deleted
    LLAMA_API void llama_adapter_lora_free(struct llama_adapter_lora * adapter);

    // Get the invocation tokens if the current lora is an alora
    LLAMA_API uint64_t            llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter);
    LLAMA_API const llama_token * llama_adapter_get_alora_invocation_tokens  (const struct llama_adapter_lora * adapter);

    // The following functions operate on a llama_context, hence the naming: llama_verb_...

    // Set LoRa adapters on the context. Will only modify if the adapters currently in context are different.
    LLAMA_API int32_t llama_set_adapters_lora(
            struct llama_context * ctx,
            struct llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales);

    // Control vector application mode.
    enum llama_cvec_mode {
        LLAMA_CVEC_MODE_ADD         = 0, // additive: x <- x + v
        LLAMA_CVEC_MODE_PROJECT     = 1, // orthogonal projection: x <- x - scale * sum_j (x . d_j) d_j
        LLAMA_CVEC_MODE_PROJECT_POS = 2, // positive half-space projection: x <- x - scale * sum_j max(0, x . d_j) d_j
    };

    // Apply a loaded control vector to a llama_context, or if data is NULL, clear
    // the currently loaded vector.
    // n_embd should be the size of a single layer's control, and data should point
    // to an n_embd x n_layers buffer starting from layer 1.
    // il_start and il_end are the layer range the vector should apply to (both inclusive)
    // See llama_control_vector_load in common to load a control vector.
    LLAMA_API int32_t llama_set_adapter_cvec(
            struct llama_context * ctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   il_start,
                         int32_t   il_end);

    // Extended control vector setter supporting orthogonal projection modes and
    // multi-direction bases (n_dir >= 1).
    // data stores per-layer blocks of (n_embd * n_dir) floats starting at layer 1,
    // laid out as n_dir contiguous direction vectors of length n_embd per layer.
    // In projection modes, non-zero directions per layer are Gram-Schmidt orthonormalized
    // automatically and scaled linearly by scale.
    LLAMA_API int32_t llama_set_adapter_cvec_ex(
            struct llama_context * ctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   n_dir,
                         int32_t   il_start,
                         int32_t   il_end,
            enum llama_cvec_mode   mode,
                           float   scale);

    // How a control vector reads a residual with several stream copies [n_embd, n_streams, n_tokens].
    // All conventions are the same operation on models with one residual stream.
    enum llama_cvec_stream_convention {
        LLAMA_CVEC_STREAM_PER_STREAM = 0, // every stream is edited independently
        LLAMA_CVEC_STREAM_SINGLE     = 1, // only stream 0 is edited
        LLAMA_CVEC_STREAM_MEAN       = 2, // the mean over the streams is read once, the same delta is subtracted from every stream
        LLAMA_CVEC_STREAM_CONCAT     = 3, // the streams are read as one vector of n_streams * n_embd values
    };

    // Per-layer, per-direction control vector (GLP files). Every array starts at layer 0.
    // For each active layer: x <- x - sum_j alpha_j * phi(w_j . x - b_j) * v_j
    // phi is the identity (PROJECT) or max(0, .) (PROJECT_POS). ADD mode: x <- x + sum_j alpha_j * v_j
    // The directions are used exactly as given, they are not orthonormalized.
    struct llama_cvec_glp_params {
        const float   * directions; // v: [n_layer][n_dir][width]
        const float   * probes;     // w: [n_layer][n_dir][width], NULL = same as directions
        const float   * alphas;     // [n_layer][n_dir], a layer with only zeros is not edited
        const float   * biases;     // b: [n_layer][n_dir], NULL = 0
        const uint8_t * layer_mask; // [n_layer], 1 = the arrays hold data for this layer

        int32_t width;    // n_embd, or n_streams * n_embd for LLAMA_CVEC_STREAM_CONCAT
        int32_t n_dir;
        int32_t n_layer;
        int32_t il_start; // first layer to edit, 0-based, inclusive
        int32_t il_end;   // last layer to edit, inclusive

        enum llama_cvec_mode              mode;
        enum llama_cvec_stream_convention stream_convention;
    };

    // Replaces the current control vector. params == NULL clears it.
    // Returns 0 on success. On invalid parameters the current control vector is kept.
    LLAMA_API int32_t llama_set_adapter_cvec_glp(
            struct llama_context * ctx,
            const struct llama_cvec_glp_params * params);

    // Dynamically set or clear the graph evaluation callback on an existing context.
    LLAMA_API void llama_set_eval_callback(
            struct llama_context * ctx,
            ggml_backend_sched_eval_callback cb_eval,
            void * user_data);

    // Optional hook invoked immediately before ggml_backend_sched_alloc_graph(sched, gf).
    // When unset (nullptr), inference and graph allocation are completely unaffected.
    typedef void (*llama_pre_alloc_callback)(struct ggml_cgraph * gf, void * user_data);

    LLAMA_API void llama_set_pre_alloc_callback(
            struct llama_context * ctx,
            llama_pre_alloc_callback cb_pre_alloc,
            void * user_data);

    //
    // Memory
    //

    // Clear the memory contents
    // If data == true, the data buffers will also be cleared together with the metadata
    LLAMA_API void llama_memory_clear(
            llama_memory_t mem,
                      bool data);

    // Removes all tokens that belong to the specified sequence and have positions in [p0, p1)
    // Returns false if a partial sequence cannot be removed. Removing a whole sequence never fails
    // seq_id < 0 : match any sequence [TAG_LLAMA_SEQ_ID_NEG]
    // p0 < 0     : [0,  p1]
    // p1 < 0     : [p0, inf)
    LLAMA_API bool llama_memory_seq_rm(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1);

    // Copy all tokens that belong to the specified sequence to another sequence
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_cp(
            llama_memory_t mem,
              llama_seq_id seq_id_src,
              llama_seq_id seq_id_dst,
                 llama_pos p0,
                 llama_pos p1);

    // Removes all tokens that do not belong to the specified sequence
    LLAMA_API void llama_memory_seq_keep(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Adds relative position "delta" to all tokens that belong to the specified sequence and have positions in [p0, p1)
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_add(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1,
                 llama_pos delta);

    // Integer division of the positions by factor of `d > 1`
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_div(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1,
                       int d);

    // Returns the smallest position present in the memory for the specified sequence
    // This is typically non-zero only for SWA caches
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    LLAMA_API llama_pos llama_memory_seq_pos_min(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Returns the largest position present in the memory for the specified sequence
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    LLAMA_API llama_pos llama_memory_seq_pos_max(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Exclusive end of the sealed SJ-KVaRN body, or -1 if this cache is not SJ-KVaRN.
    // Removing a nonempty prefix below this boundary requires clearing the cache.
    // With several sequences (--parallel N) this is the largest sealed end over all sequences; use
    // llama_sj_kvarn_seq_sealed_end for one sequence.
    LLAMA_API int32_t llama_sj_kvarn_sealed_end(struct llama_context * ctx);

    // Unsealed positions one SJ-KVaRN sequence can hold beside the record pool (sink + ring rows), or -1 if this
    // cache is not SJ-KVaRN. Under --kv-unified all sequences together hold at most n_ctx + n_seq * this.
    LLAMA_API int32_t llama_sj_kvarn_seq_unsealed_max(struct llama_context * ctx);

    // Exclusive end of the sealed SJ-KVaRN body of one sequence, or -1 (not SJ-KVaRN, or seq_id out of range).
    LLAMA_API int32_t llama_sj_kvarn_seq_sealed_end(struct llama_context * ctx, llama_seq_id seq_id);

    // Compress an adaptive SJ-KVaRN tail during an idle period. Does not evaluate model layers.
    // accepted_pos_end is the exclusive end of accepted, materialized positions.
    // The caller must resolve speculative rollback and discard checkpoints before calling.
    // Works per sequence (its own stream). Returns 1 if compressed, 0 if no work, -1 on failure.
    LLAMA_API int32_t llama_sj_kvarn_compress_idle(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
                       llama_pos   accepted_pos_end);

    // Like llama_sj_kvarn_compress_idle, but leaves keep_from and the tail positions behind it unsealed: the turn the
    // next request is likely to re-render (from keep_from on) stays exact, and a re-prefill from there keeps the same
    // exact window as a fresh prefill. keep_from < 0 = no bound.
    LLAMA_API int32_t llama_sj_kvarn_compress_idle_keep(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
                       llama_pos   accepted_pos_end,
                       llama_pos   keep_from);

    // Largest position <= pos that llama_memory_seq_rm(mem, seq, p, -1) can truncate the SJ-KVaRN cache to. Sealed
    // groups whose staging rows are still in the ring are reopened (any pos works); below that only whole groups can
    // be dropped, so pos rounds down to a group boundary. Kept records stay bit-identical, nothing is re-quantised.
    // Returns pos when the context has no SJ-KVaRN cache.
    LLAMA_API llama_pos llama_sj_kvarn_rm_floor(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos);

    // Same floor for a cut that follows a prompt-checkpoint restore: only the full-attention cache is checked. On an
    // iSWA model with SJ-KVaRN on both halves the checkpoint brings the sliding-window half back, so the live window
    // (which llama_sj_kvarn_rm_floor checks and answers 0 for) does not limit the cut.
    LLAMA_API llama_pos llama_sj_kvarn_ckpt_rm_floor(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos);

    // The SJ-KVaRN group boundary at or below pos (pos itself when pos <= sink or the context has no SJ-KVaRN cache).
    // A checkpoint taken at a boundary stays reachable by seq_rm after the rows behind it are sealed.
    LLAMA_API llama_pos llama_sj_kvarn_group_floor(struct llama_context * ctx, llama_pos pos);

    // The prompt-checkpoint boundary at or below pos: the group floor of the seal-grid (n_ubatch) point at or below pos
    // when the grid schedule is on (default), else the group floor. A prefill that breaks only on these points has the
    // same ubatch boundaries cold and after a checkpoint restore, so the restored turn computes bit-identically.
    LLAMA_API llama_pos llama_sj_kvarn_ckpt_floor(struct llama_context * ctx, llama_pos pos);

    // [D0] log the d1 rescore counters since the previous call ("d1 req: <tag> ..."); no-op without d1
    LLAMA_API void llama_d1_log_counters(struct llama_context * ctx, const char * tag);

    // Call before re-prefilling seq_id from pos (a prompt restored from the prompt cache or a context checkpoint, pos on
    // the seal grid, see llama_sj_kvarn_ckpt_floor): puts the SJ-KVaRN cache into the state a cold prefill of [0, pos)
    // has there (reopens groups sealed after that point, drops an unfinished decode flush), so the re-prefill computes
    // bit-identically to a cold one. No-op (false) off the grid, without SJ-KVaRN, or when nothing changes.
    LLAMA_API bool llama_sj_kvarn_prefill_cut(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos);

    // [#240] For a state blob saved with LLAMA_STATE_SEQ_FLAGS_SJ_EXACT: the sealed end it restores (written in its last
    // bytes) and, in *pos_end, its cell count n (the position end for text; M-RoPE image tokens share a position, so
    // the cell count is larger after an image). -1 when the blob carries no SJ-KVaRN exact section. The restore needs the
    // live cache to still hold the sealed records below that end (llama_sj_kvarn_seq_sealed_end() >= the result).
    LLAMA_API int32_t llama_sj_kvarn_ckpt_sealed_end(const uint8_t * data, size_t size, llama_pos * pos_end);

    // fork (ELASTICMEM): when the last decode returned 1 because the paged elastic KV pool had no VRAM for a
    // sequence's next records (after give-backs), returns that sequence id; -1 otherwise.
    LLAMA_API llama_seq_id llama_elastic_kv_oom_seq(struct llama_context * ctx);

    // GH #237: when the last decode returned 1 because Dynamic Tiered KV rejected growth (e.g. Stage 1 hit
    // the VRAM cap while Stage 2 was vetoed by the host RAM floor, or an explicit hot ceiling / metadata limit
    // was reached), returns a non-zero rejection code (0 = none) and a human-readable message explaining the
    // KV-tier capacity limit (distinct from --ctx-size).
    LLAMA_API int32_t      llama_kv_tier_last_reject_code(const struct llama_context * ctx);
    LLAMA_API const char * llama_kv_tier_last_reject_message(const struct llama_context * ctx);

    // fork (ELASTICMEM): new record groups seq_id needed in the last batch that failed elastic KV mapping (0 if none),
    // the current mapped record-pool capacity in positions (0 if paged elastic KV is off), the real record-pool
    // capacity under the keep line (mapped + still-mappable groups, 0 if unavailable), sealed record positions
    // owned exclusively by seq_id (refcount == 1; excludes shared/copied records), and record-pool positions
    // occupied by records not owned by any single active sequence (shared refcount > 1, lent scratch up to capacity_pos,
    // idle/non-active sequences; optionally outputs per-active shared record positions and per-slot fixed sink + tail rows).
    LLAMA_API int32_t  llama_elastic_kv_oom_seq_delta(struct llama_context * ctx, llama_seq_id seq_id);
    LLAMA_API uint32_t llama_elastic_kv_mapped_pos(struct llama_context * ctx);
    LLAMA_API uint32_t llama_elastic_kv_capacity_pos(struct llama_context * ctx);
    LLAMA_API uint32_t llama_elastic_kv_seq_owned_pos(struct llama_context * ctx, llama_seq_id seq_id);
    LLAMA_API uint32_t llama_elastic_kv_unowned_pos(
            struct llama_context * ctx, uint32_t capacity_pos, const llama_seq_id * active_seqs, int32_t n_active,
            uint32_t * active_shared_pos, uint32_t * fixed_slot_pos);

    // The tokens of the next prompt call on one sequence, starting at pos0, before it is decoded: models with a disk-mapped
    // per-layer embedding table start reading the rows it will need now. A following llama_decode of these tokens (or of
    // a prefix of them) at pos0 continues those reads. No-op for other models and for short calls.
    LLAMA_API void llama_ple_prefetch_hint(struct llama_context * ctx, const llama_token * tokens, int32_t n_tokens, llama_pos pos0);

    // Check if the memory supports shifting
    LLAMA_API bool llama_memory_can_shift(llama_memory_t mem);

    //
    // State / sessions
    //

    // Returns the *actual* size in bytes of the state
    // (logits, embedding and memory)
    // Only use when saving the state, not when restoring it, otherwise the size may be too small.
    LLAMA_API size_t llama_state_get_size(struct llama_context * ctx);

    // Copies the state to the specified destination address.
    // Destination needs to have allocated enough memory.
    // Returns the number of bytes copied
    LLAMA_API size_t llama_state_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size);

    // Set the state reading from the specified address
    // Returns the number of bytes read
    LLAMA_API size_t llama_state_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size);

    // Save/load session file
    LLAMA_API bool llama_state_load_file(
            struct llama_context * ctx,
                      const char * path_session,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

    LLAMA_API bool llama_state_save_file(
            struct llama_context * ctx,
                      const char * path_session,
               const llama_token * tokens,
                          size_t   n_token_count);

    // Get the exact size needed to copy the state of a single sequence
    LLAMA_API size_t llama_state_seq_get_size(
            struct llama_context * ctx,
                    llama_seq_id   seq_id);

    // Copy the state of a single sequence into the specified buffer
    LLAMA_API size_t llama_state_seq_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id);

    // Copy the sequence data (originally copied with `llama_state_seq_get_data`) into the specified sequence
    // Returns:
    //  - Positive: Ok
    //  - Zero: Failed to load
    LLAMA_API size_t llama_state_seq_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id);

    LLAMA_API size_t llama_state_seq_save_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   seq_id,
               const llama_token * tokens,
                          size_t   n_token_count);

    // If tokens_out is NULL, only the token count is reported through n_token_count_out and no state is loaded
    LLAMA_API size_t llama_state_seq_load_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   dest_seq_id,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

#define LLAMA_STATE_SEQ_FLAGS_NONE 0

// for backwards-compat
#define LLAMA_STATE_SEQ_FLAGS_SWA_ONLY 1

// work only with partial states, such as SWA KV cache or recurrent cache (e.g. Mamba)
#define LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1

// Keeps the tensor data on device buffers (i.e. not accessible in host memory, but faster save/load).
// Getting the state for a seq_id with this flag invalidates all prior states gotten for that seq_id with this flag.
#define LLAMA_STATE_SEQ_FLAGS_ON_DEVICE 2

// [EVALFLAG] save every cell of the sequence (also SWA-masked ones) with its cell index and the cache head, and on
// load put each cell back at the same index when that cell is free. A sequence restored into a clean slot then has
// the same cell layout as the prefill that produced it, so attention adds its terms in the same order (byte-identical
// continuation on sliding-window models). Both the save and the load must use it; the data is not compatible with
// states saved without it.
#define LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT 4

// [#240] SJ-KVaRN exact checkpoint: with PARTIAL_ONLY, a hybrid model's SJ-KVaRN attention cache adds a section with
// its seal state and the open staging rows [sealed end, n) to the partial state, so a restore puts the attention cache
// back exactly as it was at n (any n, not only the seal grid). The load needs no flag: the section is a suffix that
// is read when present (older checkpoints without it load as before). On a plain SJ-KVaRN cache (no recurrent part)
// the flag saves/loads that section alone. See llama_sj_kvarn_ckpt_sealed_end().
#define LLAMA_STATE_SEQ_FLAGS_SJ_EXACT 8

// [CKPTASYNC] with LLAMA_CKPT_ASYNC=1 in the environment, llama_state_seq_get_data_ext may return before the bytes are
// in dst (async device copies into pinned staging); they land at the next llama_synchronize, llama_state_seq_flush
// or state call. The caller keeps dst alive and unread until then. Without the env (or where it cannot apply) the
// copy is synchronous as usual.
#define LLAMA_STATE_SEQ_FLAGS_ASYNC 16

// [GH171] with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY on a qwen4exp memory with the rolling indexer key ring: also save the
// raw indexer keys of the newest cells, so a restore can cut the live caches back to the checkpoint's end after the
// ring has moved on (server prompt checkpoints). The load needs no flag: the section is read when present.
#define LLAMA_STATE_SEQ_FLAGS_IDX_TAIL 32

// [SJLAZY] with LLAMA_STATE_SEQ_FLAGS_SJ_EXACT: the open rows stay in the ring of the live cache, the section holds the
// seal state alone. It can be loaded into the same sequence while the ring has the rows; see llama_sj_kvarn_rows_open().
#define LLAMA_STATE_SEQ_FLAGS_SJ_LAZY 64

// [CKPT_LAND] with LLAMA_STATE_SEQ_FLAGS_ASYNC: a helper thread copies the bytes into dst, and llama_synchronize no longer
// waits for them, nor does llama_state_seq_flush. The caller waits itself before it reads, resizes or frees dst:
// llama_state_seq_landing() right after the save, llama_state_seq_landing_wait() with its result later.
#define LLAMA_STATE_SEQ_FLAGS_LAND 128

// [CHATWIN] a full state whose sliding-window half under SJ-KVaRN leaves out the cells that are older than the window (other
// window caches do so without the flag). The load needs no flag; such a state cannot be cut back without a checkpoint.
#define LLAMA_STATE_SEQ_FLAGS_WINDOW 256

// [CKPTBACK] with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY: the state as it was n tokens ago, from the rollback snapshots of the
// recurrent memory or the older rows of a sliding-window cache. Save only; n at most llama_state_seq_back_max()
#define LLAMA_STATE_SEQ_FLAGS_BACK(n) ((llama_state_seq_flags) (n) << 24)

    typedef uint32_t llama_state_seq_flags;

    LLAMA_API size_t llama_state_seq_get_size_ext(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    // [CKPTASYNC] land every pending LLAMA_STATE_SEQ_FLAGS_ASYNC copy in its destination, except those of a helper thread
    LLAMA_API void llama_state_seq_flush(struct llama_context * ctx);

    // [CKPT_LAND] the copy that the last llama_state_seq_get_data_ext() of ctx left to its helper thread, 0 if none. Waiting
    // for it is possible from any thread, also after ctx is gone; a copy that is done, or 0, returns at once
    LLAMA_API uint64_t llama_state_seq_landing(const struct llama_context * ctx);
    LLAMA_API void     llama_state_seq_landing_wait(uint64_t landing);

    LLAMA_API size_t llama_state_seq_get_data_ext(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    // Copy the state of an idle sequence in pieces, between decodes of other sequences. `dst` ends up with the bytes
    // llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0) would write; `size` is llama_state_seq_get_size_ext(ctx, seq_id, 0).
    // Call with [lo, hi) = [0, a), [a, b), ... up to size. The first call writes all headers and cell positions, every later
    // one compares them. Returns size, or 0 when the sequence changed since the first call (start again from 0).
    LLAMA_API size_t llama_state_seq_get_data_part(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id,
                          size_t   lo,
                          size_t   hi);

    LLAMA_API size_t llama_state_seq_set_data_ext(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id,
           llama_state_seq_flags   flags);

    // [RADIX-PFX] llama_state_seq_set_data_ext that places only the attention cells at positions < pos_end (the rows
    // of the others are read and discarded), so a restore that is cut at pos_end right after needs no room for the
    // tail. Applies to plain single-sequence KV caches that no other cache mirrors; SJ-KVaRN, recurrent and partial
    // state is restored whole. pos_end <= 0 = llama_state_seq_set_data_ext.
    LLAMA_API size_t llama_state_seq_set_data_upto(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id,
           llama_state_seq_flags   flags,
                       llama_pos   pos_end);

    // llama_state_seq_save_file / llama_state_seq_load_file with state flags
    LLAMA_API size_t llama_state_seq_save_file_ext(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   seq_id,
               const llama_token * tokens,
                          size_t   n_token_count,
           llama_state_seq_flags   flags);

    LLAMA_API size_t llama_state_seq_load_file_ext(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   dest_seq_id,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out,
           llama_state_seq_flags   flags);
    // In-call checkpoints: copy the partial state (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) of seq_id as it stands after
    // the first n_tokens[i] tokens, while the next llama_decode runs, so one call can hold the prompt checkpoints that
    // would otherwise each end a call. Each n_tokens[i] must end a ubatch of that call and the batch must hold seq_id
    // only. The next decode consumes the request; n = 0 drops it. Returns 0 when armed, -1 when the memory has no
    // partial state this can copy.
    LLAMA_API int32_t llama_state_seq_capture_arm(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
               const llama_pos   * n_tokens,
                         int32_t   n);

    // The fewest tokens that must follow a capture spot in the same call (the ubatch split keeps that many trailing
    // tokens together, so a spot closer to the end of the call does not end a ubatch); -1 when unsupported.
    LLAMA_API int32_t llama_state_seq_capture_min_tail(struct llama_context * ctx);

    // Byte size of the largest capture laid out so far by the armed decode (0 until the first one is laid out, reset
    // by llama_state_seq_capture_arm). Safe to call from another thread while the decode runs.
    LLAMA_API size_t llama_state_seq_capture_size(struct llama_context * ctx);

    // After the decode: true when capture k is complete. It then sets pos_min/pos_max to the memory's range at that
    // spot, and until llama_state_seq_capture_select(ctx, -1, ...) llama_state_seq_get_size_ext/get_data_ext with
    // LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY return the captured state instead of the live one.
    LLAMA_API bool llama_state_seq_capture_select(
            struct llama_context * ctx,
                         int32_t   k,
                     llama_pos   * pos_min,
                     llama_pos   * pos_max);

    //
    // Decoding
    //

    // Return batch for single sequence of tokens
    // The sequence ID will be fixed to 0
    // The position of the tokens will be tracked automatically by llama_decode
    //
    // NOTE: this is a helper function to facilitate transition to the new batch API - avoid using it
    //
    DEPRECATED(LLAMA_API struct llama_batch llama_batch_get_one(
                  llama_token * tokens,
                      int32_t   n_tokens),
            "use llama_batch_ext_init and llama_batch_ext_add_token instead");

    // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
    // Each token can be assigned up to n_seq_max sequence ids
    // The batch has to be freed with llama_batch_free()
    // If embd != 0, llama_batch.embd will be allocated with size of n_tokens * embd * sizeof(float)
    // Otherwise, llama_batch.token will be allocated to store n_tokens llama_token
    // The rest of the llama_batch members are allocated with size n_tokens
    // All members are left uninitialized
    DEPRECATED(LLAMA_API struct llama_batch llama_batch_init(
            int32_t n_tokens,
            int32_t embd,
            int32_t n_seq_max),
            "use llama_batch_ext_init instead");

    // Frees a batch of tokens allocated with llama_batch_init()
    DEPRECATED(LLAMA_API void llama_batch_free(struct llama_batch batch),
            "use llama_batch_ext_free instead");

    // Process a batch of tokens.
    // In contrast to llama_decode() - this call does not use KV cache.
    // For encode-decoder contexts, processes the batch using the encoder.
    // Can store the encoder output internally for later use by the decoder's cross-attention layers.
    //   0 - success
    // < 0 - error. the memory state is restored to the state before this call
    DEPRECATED(LLAMA_API int32_t llama_encode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_process with LLAMA_PROCESS_TYPE_ENCODE instead");

    // Process a batch of tokens.
    // Requires the context to have a memory.
    // For encode-decoder contexts, processes the batch using the decoder.
    // Positive return values does not mean a fatal error, but rather a warning.
    // Upon fatal-error or abort, the ubatches that managed to be been processed will remain in the memory state of the context
    //   To handle this correctly, query the memory state using llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
    // Upon other return values, the memory state is restored to the state before this call
    //    0 - success
    //    1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
    //    2 - aborted     (processed ubatches will remain in the context's memory)
    //   -1 - invalid input batch
    // < -1 - fatal error (processed ubatches will remain in the context's memory)
    DEPRECATED(LLAMA_API int32_t llama_decode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_process with LLAMA_PROCESS_TYPE_DECODE instead");

    // Describes the role of subsequent llama_decode() batches for
    // phase-specialized memory allocators. It does not change model math.
    // LLAMA_DECODE_PHASE_UNKNOWN is 0, the same value as AUTOMATIC. The one-shot
    // tag llama_set_next_decode_phase() (llama-ext.h) uses UNKNOWN for "no tag".
    enum llama_decode_phase {
        LLAMA_DECODE_PHASE_AUTOMATIC  = 0,
        LLAMA_DECODE_PHASE_UNKNOWN    = LLAMA_DECODE_PHASE_AUTOMATIC,
        LLAMA_DECODE_PHASE_PROMPT     = 1,
        LLAMA_DECODE_PHASE_GENERATION = 2,
    };

    // The selected phase remains active until changed. AUTOMATIC preserves
    // the traditional token-count heuristic for callers without phase state.
    LLAMA_API void llama_set_decode_phase(
        struct llama_context * ctx, enum llama_decode_phase phase);

    //
    // Extended batch API
    //

    struct llama_batch_ext;

    struct llama_embd {
        const float * data;
        size_t n_rows; // number of embedding rows in data
        size_t n_embd; // size of one row
    };

    LLAMA_API struct llama_batch_ext * llama_batch_ext_init (struct llama_context * ctx);
    LLAMA_API void                     llama_batch_ext_free (struct llama_batch_ext * batch);
    LLAMA_API void                     llama_batch_ext_clear(struct llama_batch_ext * batch);

    // Add an input token to the batch, with default values:
    //     id = LLAMA_TOKEN_NULL
    //     embd = nullptr
    //     pos = not set, the caller must set it with llama_batch_ext_set_pos()
    // Returns the batch index (>= 0)
    // On error:
    //     -1: batch is full
    //     -2: token is invalid (id == LLAMA_TOKEN_NULL or invalid embd)
    //     -3: invalid sequence id
    LLAMA_API int32_t llama_batch_ext_add      (struct llama_batch_ext * batch, llama_seq_id seq_id);

    // Add an input token to the batch, with a specified token ID or token embedding
    LLAMA_API int32_t llama_batch_ext_add_token(struct llama_batch_ext * batch, llama_seq_id seq_id, llama_token id);
    LLAMA_API int32_t llama_batch_ext_add_embd (struct llama_batch_ext * batch, llama_seq_id seq_id, struct llama_embd embd);

    // Add the token at index idx in the batch to another sequence id. The position will stays the same.
    // Note: this should be called before other _set() functions
    LLAMA_API bool llama_batch_ext_add_seq(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                          llama_seq_id   seq_id);

    // Set the token embedding for the token at index idx in the batch
    // use it after llama_batch_ext_add_token() to have an entry with both a token id and an embedding
    LLAMA_API bool llama_batch_ext_set_embd_token(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                     struct llama_embd   embd);

    // Set the "state" embedding for the token at index idx in the batch
    // "state" here means extra hidden state carried over from a previous stage, e.g.:
    //   - MTP: state from N layers of the target model
    //   - Qwen3 VL (deepstack): state from N layers of the vision encoder
    //   - LiliCorr: context embeddings for the transformers
    // Returns false if the context does not take a state embedding (MTP and LiliCorr contexts do)
    LLAMA_API bool llama_batch_ext_set_embd_state(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                     struct llama_embd   embd);

    // Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
    // All entries of the batch must be of this kind. Positions are set with llama_batch_ext_set_pos(), n_pos_per_embd of them.
    // Returns the batch index (>= 0), or the llama_batch_ext_add() error codes.
    LLAMA_API int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);

    // The state of entry idx is row `row` of the h_nextn device buffer of the context set with llama_set_ctx_state_src().
    // All entries of a batch have a state row, or none.
    LLAMA_API bool llama_batch_ext_set_embd_state_row(struct llama_batch_ext * batch, int32_t idx, int32_t row);

    // Set if output embeddings should be available for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output logits
    LLAMA_API bool llama_batch_ext_set_output_embd(
                                struct llama_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set output logits for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output embd
    LLAMA_API bool llama_batch_ext_set_output_logits(
                                struct llama_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set custom position for the token at index idx in the batch
    // For M-RoPE models:
    //     - Embedding tokens must have n_pos_per_embd positions per token, in order [t, y, x, z]; t is also the KV cache position
    //     - Text token only requires one single position per token
    LLAMA_API bool llama_batch_ext_set_pos(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                       const llama_pos * pos);

    // TODO: implement get_embeddings() and get_logits() for llama_batch_ext

    // Return values are the same as llama_decode()
    LLAMA_API int32_t llama_process(
                                struct llama_context * ctx,
                             enum llama_process_type   type,
                              struct llama_batch_ext * batch);

    // Set the number of threads used for decoding
    // n_threads is the number of threads used for generation (single token)
    // n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
    LLAMA_API void llama_set_n_threads(struct llama_context * ctx, int32_t n_threads, int32_t n_threads_batch);

    // Get the number of threads used for generation of a single token.
    LLAMA_API int32_t llama_n_threads(struct llama_context * ctx);

    // Get the number of threads used for prompt and batch processing (multiple token).
    LLAMA_API int32_t llama_n_threads_batch(struct llama_context * ctx);

    // Set whether the context outputs embeddings or not
    // TODO: rename to avoid confusion with llama_get_embeddings()
    LLAMA_API void llama_set_embeddings(struct llama_context * ctx, bool embeddings);

    // Set whether to use causal attention or not
    // If set to true, the model will only attend to the past tokens
    LLAMA_API void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn);

    // Returns whether the context is currently using causal attention
    LLAMA_API bool llama_get_causal_attn(const struct llama_context * ctx);

    // Override the active loop-adapter pass count for subsequent decodes on this context.
    // Values <= 0 reset to the model default; values outside [min, max] are clamped.
    // Returns the effective pass count now active on the context.
    LLAMA_API int32_t llama_set_loop_passes(struct llama_context * ctx, int32_t n_passes);
    LLAMA_API int32_t llama_get_loop_passes(const struct llama_context * ctx);

    // Set abort callback
    LLAMA_API void llama_set_abort_callback(struct llama_context * ctx, ggml_abort_callback abort_callback, void * abort_callback_data);

    // Wait until all computations are finished
    // This is automatically done when using one of the functions below to obtain the computation results
    // and is not necessary to call it explicitly in most cases
    LLAMA_API void llama_synchronize(struct llama_context * ctx);

    // [#250] PARSAMPLE: after llama_synchronize, hold = true makes the output readers below skip their own synchronize
    // until hold = false, so several threads may read the finished outputs of one decode at once (llama-server
    // LLAMA_SERVER_PAR_SAMPLE). No decode may be submitted while held. Default: not held.
    LLAMA_API void llama_synchronize_hold(struct llama_context * ctx, bool hold);

    // Release the compute-graph scheduler and hand its buffers back to the
    // backend allocator. Those buffers hold only per-ubatch scratch, which is
    // idle between requests and can be gigabytes at a large context, so this
    // lets another consumer - a vision encoder, say - borrow the VRAM.
    // The next llama_encode() / llama_decode() re-reserves from the same
    // worst-case graph; no weights or KV cache are touched.
    LLAMA_API void llama_sched_release(struct llama_context * ctx);

    // fork (VISROT): a caller-owned GPU memory user the prompt ubatch ladder may evict, e.g. a resident vision
    // projector (llama-server --mmproj-rotate). cb(user_data, false) returns the bytes it holds on the GPU now
    // (0 = nothing to give back); cb(user_data, true) frees them and returns the bytes freed. The ladder calls it
    // (on the thread that runs llama_decode) only when a prompt ubatch rung fits neither in free memory nor in the
    // KV loan, before it steps down. cb = NULL unregisters. Default: none.
    typedef size_t (*llama_vram_reclaim_cb)(void * user_data, bool evict);
    LLAMA_API void llama_set_vram_reclaim(struct llama_context * ctx, llama_vram_reclaim_cb cb, void * user_data);

    // Cooperative temporary GPU VRAM borrow for transient external GPU work (e.g. dynamic vision encoding).
    // Only borrows strictly reversible memory (idle compute, temp pools, evictable expert caches);
    // never drops active prompt KV cache or draft KV history.
    struct llama_vram_borrow_result {
        uint64_t token;           // ownership token (>0 iff this call owns an active borrow; 0 = no borrow owned)
        size_t   free_before;     // device free bytes before borrowing
        size_t   free_after;      // device free bytes after borrowing
        size_t   borrowed_bytes;  // net device bytes freed / lent for this borrow
        size_t   margin_bytes;    // safety margin enforced
        bool     sufficient;      // true iff free_after >= need_bytes + margin_bytes
        bool     sched_released;  // true if idle compute scheduler buffers were actually released
        bool     pool_trimmed;    // true if GPU backend temporary pool was trimmed
        bool     moe_suspended;   // true if MoE expert cache banks were suspended
    };

    // Borrow temporary GPU VRAM from `ctx` for `need_bytes` (+ `margin_bytes` safety cushion) on `dev`
    // (NULL = primary GPU device of `ctx`). Never drops active prompt KV. Pair with
    // llama_vram_borrow_end(ctx, result.token) (a safe no-op when token == 0 or mismatched).
    LLAMA_API struct llama_vram_borrow_result llama_vram_borrow_begin(
            struct llama_context * ctx,
            ggml_backend_dev_t     dev,
            size_t                 need_bytes,
            size_t                 margin_bytes);

    // Return VRAM borrowed by llama_vram_borrow_begin() matching `token` back to `ctx`
    // (restores any trimmed/suspended expert caches or retired kvtail slots; compute buffers
    // re-reserve lazily on next decode). Returns bytes restored to caches (0 if token == 0 or mismatch).
    LLAMA_API size_t llama_vram_borrow_end(struct llama_context * ctx, uint64_t token);

    // Token logits obtained from the last call to llama_decode()
    // The logits for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // Rows: number of tokens for which llama_batch.logits[i] != 0
    // Cols: n_vocab
    // TODO: deprecate in favor of llama_get_logits_ith() (ref: https://github.com/ggml-org/llama.cpp/pull/14853#issuecomment-3113143522)
    LLAMA_API float * llama_get_logits(struct llama_context * ctx);

    // Logits for the ith token. For positive indices, Equivalent to:
    // llama_get_logits(ctx) + ctx->output_ids[i]*n_vocab
    // Negative indices can be used to access logits in reverse order, -1 is the last logit.
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);

    // Apply opt-in LoopCD-Logits contrastive adjustment to the ith output row when enabled.
    // No-op when LoopCD-Logits is off or already applied to this row.
    LLAMA_API bool llama_loopcd_is_active(const struct llama_context * ctx);
    LLAMA_API void llama_loopcd_apply_ith(struct llama_context * ctx, int32_t i, bool is_thinking);

    // Get all output token embeddings.
    // when pooling_type == LLAMA_POOLING_TYPE_NONE or when using a generative model,
    // the embeddings for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // shape: [n_outputs*n_embd]
    // Otherwise, returns NULL.
    // TODO: deprecate in favor of llama_get_embeddings_ith() (ref: https://github.com/ggml-org/llama.cpp/pull/14853#issuecomment-3113143522)
    LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);

    // Get the embeddings for the ith token. For positive indices, Equivalent to:
    // llama_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
    // Negative indices can be used to access embeddings in reverse order, -1 is the last embedding.
    // shape: [n_embd] (1-dimensional)
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);

    // Get the embeddings for a sequence id
    // Returns NULL if pooling_type is LLAMA_POOLING_TYPE_NONE
    // when pooling_type == LLAMA_POOLING_TYPE_RANK, returns float[n_cls_out] with the rank(s) of the sequence
    // otherwise: float[n_embd] (1-dimensional)
    LLAMA_API float * llama_get_embeddings_seq(struct llama_context * ctx, llama_seq_id seq_id);

    //
    // NextN / speculative decoding API
    //

    // Set whether the context outputs nextn embeddings or not
    // If masked == true,  output the embeddings only for the tokens with batch.logits != 0
    // If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
    LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

    // A drafter context that never receives the media (image/audio) rows of a prompt: let a batch start past the
    // last stored position of its sequence (the media span stays a gap in its cache). Positions must still increase.
    // Default false: positions must stay consecutive (Y = X + 1), as before. M-RoPE contexts already allow the jump.
    LLAMA_API void llama_set_pos_jump_ok(struct llama_context * ctx, bool ok);

    // Select which appended NextN block the DECODER_MTP graph runs (offset past
    // the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
    // chain multiple trained NextN heads. Default 0 (first head).
    LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

    // Inkling2 DSpark draft context: run the markov head over block slots 1..n only (0 = the whole block)
    LLAMA_API void llama_set_dspark_walk(struct llama_context * ctx, int32_t n);
    // Inkling2 DSpark: the walked slots return their argmax token id in h_nextn (element markov_rank, as float) and no logits
    LLAMA_API void llama_set_dspark_ids_out(struct llama_context * ctx, bool on);
    // INKSPEC: sampled DSpark walk (needs ids_out). k > 0: each walked slot draws from softmax(logit/temp) over its top k
    // by Gumbel-max with the given noise (F32 [k, n_blocks, walk], copied); the slot row of h_nextn then carries
    // [state(rank), id, k candidate ids, k candidate logits]. k = 0: argmax walk.
    LLAMA_API void llama_set_dspark_sample(struct llama_context * ctx, int32_t k, float temp, const float * noise, size_t n);

    // Get all nextn embeddings, mirroring llama_get_embeddings()
    LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

    // Get the nextn embeddings for the ith token, mirroring llama_get_embeddings_ith()
    LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

    // Set whether the context outputs the input embeddings of a specific layer
    LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

    // Get the input embeddings of a specific layer, mirroring llama_get_embeddings()
    LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

    // Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
    // Row r holds the token at batch index r, layers in ascending layer id order.
    LLAMA_API void llama_set_embeddings_layer_inp_dev(struct llama_context * ctx, bool value);

    // Opt-in tap mode for HyperConn target architectures (e.g. qwen4exp): when enabled,
    // layer_inp[il] taps the mean of the completed wide residual stream across HC streams
    // before layer il's PLE instead of the pre-normed folded attention input. Default false.
    LLAMA_API void llama_set_embeddings_layer_inp_hc_mean(struct llama_context * ctx, bool value);
    LLAMA_API bool llama_get_embeddings_layer_inp_hc_mean(const struct llama_context * ctx);

    // Whether decode accepts entries added with llama_batch_ext_add_embd_row()
    // (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
    LLAMA_API bool llama_supports_embd_row(const struct llama_context * ctx);

    // Row capacity of the layer input device buffer (0 when disabled or not allocated).
    LLAMA_API int32_t llama_layer_inp_dev_rows(const struct llama_context * ctx);

    // Resolved LLAMA_DSPINE_PIPE mode: 0 = off, 1 = full pipeline (DFlash2 2-slot reuse + async CUDA
    // event wait + early process() overlap + 64-row layer_inp_dev fallback when tight), 2 = 2-slot reuse + fallback only.
    LLAMA_API int32_t llama_dspine_pipe_mode(void);
    LLAMA_API int32_t llama_context_dspine_pipe_mode(const struct llama_context * ctx);

    // Write the unmasked h_nextn rows (see llama_set_embeddings_nextn) of each decode to a device buffer
    // [n_embd_out, n_batch + n_seq_max] instead of host memory: row r < n_batch is the token at batch index r of the last decode,
    // row n_batch + s is free for the caller, e.g. for seq s (see llama_set_embeddings_nextn_rows()).
    // Returns false if the buffer cannot be used, the rows are then extracted to host memory.
    LLAMA_API bool llama_set_embeddings_nextn_dev(struct llama_context * ctx, bool value);
    // Enable h_nextn_dev with a capped batch-row region (<= n_batch, e.g. 64 for decode-only zero-copy while prefill uses handoff).
    LLAMA_API bool llama_set_embeddings_nextn_dev_cap(struct llama_context * ctx, int64_t max_batch_rows);
    LLAMA_API int64_t llama_h_nextn_dev_batch_cap(const struct llama_context * ctx);
    LLAMA_API bool llama_h_nextn_dev_last_valid(const struct llama_context * ctx);

    // Copy rows of the h_nextn device buffer to or from host memory, ordered after the last decode and its readers
    LLAMA_API bool llama_get_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, float * out);
    LLAMA_API bool llama_set_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, const float * data);
    // Copy non-overlapping rows within this context's h_nextn device buffer on the GPU stream.
    LLAMA_API bool llama_copy_embeddings_nextn_dev(struct llama_context * ctx, int64_t dst_row, int64_t src_row, int64_t n_rows);
    LLAMA_API int64_t llama_h_nextn_dev_rows(const struct llama_context * ctx);

    // Read the state rows of batches (see llama_batch_ext_set_embd_state_row()) from the h_nextn device buffer of ctx_src.
    // Returns whether decode accepts batches with state rows.
    LLAMA_API bool llama_set_ctx_state_src(struct llama_context * ctx, struct llama_context * ctx_src);

    // The paired context (llama_context_params::ctx_other), e.g. the target context of a draft context; may be nullptr
    LLAMA_API struct llama_context * llama_get_ctx_other(struct llama_context * ctx);

    //
    // backend sampling API [EXPERIMENTAL]
    // note: use only if the llama_context was created with at least one llama_sampler_seq_config
    //

    // Get the backend sampled token for the ith token.
    // With multiple outputs, sampler state advances when the token is accepted,
    // not when it is read through this function.
    // When accepting multiple outputs, accept a contiguous prefix in output order.
    // Returns LLAMA_TOKEN_NULL if no token was sampled.
    LLAMA_API llama_token llama_get_sampled_token_ith(struct llama_context * ctx, int32_t i);

    // The logit of that token where a chain without a distribution picked it (greedy, with or without a logit bias):
    // NaN or +inf = the pass went wrong and the token means nothing. 0 if there is none (LLAMA_PICK_CHECK)
    LLAMA_API float llama_get_sampled_pick_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled probabilities for the ith token
    // The index matches llama_get_sampled_token_ith().
    // Returns NULL if no probabilities were generated.
    LLAMA_API float *  llama_get_sampled_probs_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t llama_get_sampled_probs_count_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled logits for the ith token
    // Returns NULL if no logits were sampled.
    LLAMA_API float *  llama_get_sampled_logits_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t llama_get_sampled_logits_count_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled candidates (token ids) for the ith token
    // These are needed to map probability/logit indices to vocab token ids.
    // Returns NULL if no candidates were sampled.
    LLAMA_API llama_token * llama_get_sampled_candidates_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t      llama_get_sampled_candidates_count_ith(struct llama_context * ctx, int32_t i);

    //
    // Vocab
    //

    LLAMA_API const char * llama_vocab_get_text(const struct llama_vocab * vocab, llama_token token);

    LLAMA_API float llama_vocab_get_score(const struct llama_vocab * vocab, llama_token token);

    LLAMA_API enum llama_token_attr llama_vocab_get_attr(const struct llama_vocab * vocab, llama_token token);

    // Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)
    LLAMA_API bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token);

    // Identify if Token Id is a control token or a render-able token
    LLAMA_API bool llama_vocab_is_control(const struct llama_vocab * vocab, llama_token token);

    // Special tokens
    LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab); // beginning-of-sentence
    LLAMA_API llama_token llama_vocab_eos(const struct llama_vocab * vocab); // end-of-sentence
    LLAMA_API llama_token llama_vocab_eot(const struct llama_vocab * vocab); // end-of-turn
    LLAMA_API llama_token llama_vocab_sep(const struct llama_vocab * vocab); // sentence separator
    LLAMA_API llama_token llama_vocab_nl (const struct llama_vocab * vocab); // next-line
    LLAMA_API llama_token llama_vocab_pad(const struct llama_vocab * vocab); // padding
    LLAMA_API llama_token llama_vocab_mask(const struct llama_vocab * vocab); // mask

    LLAMA_API bool llama_vocab_get_add_bos(const struct llama_vocab * vocab);
    LLAMA_API bool llama_vocab_get_add_eos(const struct llama_vocab * vocab);
    LLAMA_API bool llama_vocab_get_add_sep(const struct llama_vocab * vocab);

    // model-specific suppress tokens (gguf key: tokenizer.ggml.suppress_tokens)
    LLAMA_API const llama_token * llama_vocab_get_suppress_tokens(const struct llama_vocab * vocab, int32_t * n_suppress_tokens);

    LLAMA_API llama_token llama_vocab_fim_pre(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_suf(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_mid(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_pad(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_rep(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_sep(const struct llama_vocab * vocab);

    //
    // Tokenization
    //
    // The API is thread-safe.
    //

    /// @details Convert the provided text into tokens.
    /// @param tokens The tokens pointer must be large enough to hold the resulting tokens.
    /// @return Returns the number of tokens on success, no more than n_tokens_max
    /// @return Returns a negative number on failure - the number of tokens that would have been returned
    /// @return Returns INT32_MIN on overflow (e.g., tokenization result size exceeds int32_t limit)
    /// @param add_special Allow to add BOS and EOS tokens if model is configured to do so.
    /// @param parse_special Allow tokenizing special and/or control tokens which otherwise are not exposed and treated
    ///                      as plaintext. Does not insert a leading space.
    LLAMA_API int32_t llama_tokenize(
        const struct llama_vocab * vocab,
                      const char * text,
                         int32_t   text_len,
                     llama_token * tokens,
                         int32_t   n_tokens_max,
                            bool   add_special,
                            bool   parse_special);

    // Token Id -> Piece.
    // Uses the vocabulary in the provided context.
    // Does not write null terminator to the buffer.
    // User can skip up to 'lstrip' leading spaces before copying (useful when encoding/decoding multiple tokens with 'add_space_prefix')
    // @param special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_token_to_piece(
              const struct llama_vocab * vocab,
                           llama_token   token,
                                  char * buf,
                               int32_t   length,
                               int32_t   lstrip,
                                  bool   special);

    /// @details Convert the provided tokens into text (inverse of llama_tokenize()).
    /// @param text The char pointer must be large enough to hold the resulting text.
    /// @return Returns the number of chars/bytes on success, no more than text_len_max.
    /// @return Returns a negative number on failure - the number of chars/bytes that would have been returned.
    /// @return Returns INT32_MIN on overflow (e.g., detokenization result size exceeds int32_t limit)
    /// @param remove_special Allow to remove BOS and EOS tokens if model is configured to do so.
    /// @param unparse_special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_detokenize(
        const struct llama_vocab * vocab,
               const llama_token * tokens,
                         int32_t   n_tokens,
                            char * text,
                         int32_t   text_len_max,
                            bool   remove_special,
                            bool   unparse_special);

    //
    // Chat templates
    //

    /// Apply chat template. Inspired by hf apply_chat_template() on python.
    ///
    /// NOTE: This function does not use a jinja parser. It only support a pre-defined list of template. See more: https://github.com/ggml-org/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template
    /// @param tmpl A Jinja template to use for this chat.
    /// @param chat Pointer to a list of multiple llama_chat_message
    /// @param n_msg Number of llama_chat_message in this chat
    /// @param add_ass Whether to end the prompt with the token(s) that indicate the start of an assistant message.
    /// @param buf A buffer to hold the output formatted prompt. The recommended alloc size is 2 * (total number of characters of all messages)
    /// @param length The size of the allocated buffer
    /// @return The total number of bytes of the formatted prompt. If is it larger than the size of buffer, you may need to re-alloc it and then re-apply the template.
    LLAMA_API int32_t llama_chat_apply_template(
                            const char * tmpl,
       const struct llama_chat_message * chat,
                                size_t   n_msg,
                                  bool   add_ass,
                                  char * buf,
                               int32_t   length);

    // Get list of built-in chat templates
    LLAMA_API int32_t llama_chat_builtin_templates(const char ** output, size_t len);

    //
    // Sampling API
    //
    // Sample usage:
    //
    //    // prepare the sampling chain at the start
    //    auto sparams = llama_sampler_chain_default_params();
    //
    //    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    //
    //    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(50));
    //    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9, 1));
    //    llama_sampler_chain_add(smpl, llama_sampler_init_temp (0.8));
    //
    //    // typically, the chain should end with a sampler such as "greedy", "dist" or "mirostat"
    //    // this sampler will be responsible to select the actual token
    //    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    //
    //    ...
    //
    //    // decoding loop:
    //    while (...) {
    //        ...
    //
    //        llama_decode(ctx, batch);
    //
    //        // sample from the logits of the last token in the batch
    //        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
    //
    //        ...
    //    }
    //
    //    llama_sampler_free(smpl);
    //

    typedef void * llama_sampler_context_t;

    struct llama_sampler_data {
        struct ggml_tensor * logits;
        struct ggml_tensor * probs;
        struct ggml_tensor * sampled;
        struct ggml_tensor * candidates;
    };

    // user code can implement the interface below in order to create custom llama_sampler
    struct llama_sampler_i {
        const char *           (*name)  (const struct llama_sampler * smpl);                                 // can be NULL
        void                   (*accept)(      struct llama_sampler * smpl, llama_token token);              // can be NULL
        void                   (*apply) (      struct llama_sampler * smpl, llama_token_data_array * cur_p); // required
        void                   (*reset) (      struct llama_sampler * smpl);                                 // can be NULL
        struct llama_sampler * (*clone) (const struct llama_sampler * smpl);                                 // can be NULL if ctx is NULL
        void                   (*free)  (      struct llama_sampler * smpl);                                 // can be NULL if ctx is NULL

        // [EXPERIMENTAL]
        // backend sampling interface:

        // return true if the backend supports all ops needed by the sampler and can handle up to n_outputs_max_per_seq outputs per sequence
        // note: call once per sampler
        bool (*backend_init)(
                struct llama_sampler       * smpl,
                ggml_backend_buffer_type_t   buft,
                uint32_t                     n_outputs_max_per_seq);

        // call after .backend_apply()
        void (*backend_accept)(
                struct llama_sampler * smpl,
                struct ggml_context  * ctx,
                struct ggml_cgraph   * gf,
                struct ggml_tensor   * selected_token);

        // call after .backend_init()
        void (*backend_apply)(
                struct llama_sampler      * smpl,
                struct ggml_context       * ctx,
                struct ggml_cgraph        * gf,
                struct llama_sampler_data * data);

        // called before graph execution to set inputs for the current ubatch
        void (*backend_set_input)(struct llama_sampler * smpl);

        // called before rebuilding a sampling graph to clear any internal sampler state
        void (*backend_reset)(struct llama_sampler * smpl);

        // copy mutable state from src into dst while keeping dst's references to the current sampling graph
        // src and dst must have the same type and configuration
        void (*copy_state)(const struct llama_sampler * src, struct llama_sampler * dst);
    };

    struct llama_sampler {
        struct llama_sampler_i * iface;

        llama_sampler_context_t ctx;
    };

    // [EXPERIMENTAL]
    // attach a sampler to the context
    // note: prefer initializing the context with llama_context_params.samplers when possible
    LLAMA_API bool llama_set_sampler(struct llama_context * ctx, llama_seq_id seq_id, struct llama_sampler * smpl);

    //
    // Adaptive draft vocabulary tail [EXPERIMENTAL]
    //
    // The last `llama_context_params.draft_vocab_hot` entries of the loaded shortlist are slots that
    // can be repointed at token ids seen in recent traffic. Both calls are request-granularity and
    // must be made from the thread that decodes, with no graph in flight. The state is per context
    // and is not persisted.
    //

    // fold one request's tokens (a prompt, or a finished response) into the hot statistics
    // no-op when the context has no shortlist or draft_vocab_hot == 0
    LLAMA_API void llama_draft_vocab_observe(struct llama_context * ctx, const llama_token * toks, size_t n);

    // promote any unseen OOV tokens immediately into rolling hot slots and upload the changed rows/ids;
    // returns the number of replaced slots (0 without synchronizing when all tokens are already covered)
    LLAMA_API int32_t llama_draft_vocab_observe_live(struct llama_context * ctx, const llama_token * toks, size_t n);

    // re-rank the hot slots and upload the changed ids; returns the number of replaced slots
    LLAMA_API int32_t llama_draft_vocab_refresh(struct llama_context * ctx);

    // forget all earlier requests: the hot slots go back to their load-time ids and the statistics are
    // cleared (same call rules as refresh); returns the number of slots rewritten. It also drops what other
    // sequences contributed, so call it only when no other request is in flight on this context
    LLAMA_API int32_t llama_draft_vocab_reset(struct llama_context * ctx);

    // number of hot slots (0 when the tail is disabled) and of tracked candidate ids
    LLAMA_API int32_t llama_draft_vocab_n_hot(const struct llama_context * ctx);
    LLAMA_API size_t  llama_draft_vocab_n_candidates(const struct llama_context * ctx);

    // share (0..1) of `toks` that the shortlist holds right now, hot slots included; -1 when the context has no
    // shortlist. Same call rules as observe/refresh.
    LLAMA_API float llama_draft_vocab_coverage(struct llama_context * ctx, const llama_token * toks, size_t n);

    // bypass the shortlist: while set the draft scores the full head, as a context without a map does (text in a
    // language the map does not cover). The map and its hot slots stay loaded and keep updating. Call it between
    // decodes from the thread that decodes; it waits for queued work and the next decode rebuilds its graph.
    // Returns true when the state changed; a no-op (false) on a context without a shortlist.
    LLAMA_API bool llama_draft_vocab_set_bypass(struct llama_context * ctx, bool bypass);
    LLAMA_API bool llama_draft_vocab_bypassed(const struct llama_context * ctx);

    // mirror of llama_sampler_i:
    LLAMA_API struct llama_sampler * llama_sampler_init  (      struct llama_sampler_i * iface, llama_sampler_context_t ctx);
    LLAMA_API const char *           llama_sampler_name  (const struct llama_sampler * smpl);
    LLAMA_API void                   llama_sampler_accept(      struct llama_sampler * smpl, llama_token token);
    LLAMA_API void                   llama_sampler_apply (      struct llama_sampler * smpl, llama_token_data_array * cur_p);
    LLAMA_API void                   llama_sampler_reset (      struct llama_sampler * smpl);
    LLAMA_API struct llama_sampler * llama_sampler_clone (const struct llama_sampler * smpl);
    LLAMA_API void                   llama_sampler_copy  (const struct llama_sampler * src, struct llama_sampler * dst);
    // important: do not free if the sampler has been added to a llama_sampler_chain (via llama_sampler_chain_add)
    LLAMA_API void                   llama_sampler_free  (      struct llama_sampler * smpl);

    // llama_sampler_chain
    // a type of llama_sampler that can chain multiple samplers one after another

    LLAMA_API struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params params);

    // important: takes ownership of the sampler object and will free it when llama_sampler_free is called
    LLAMA_API void                   llama_sampler_chain_add(      struct llama_sampler * chain, struct llama_sampler * smpl);

    // return NULL if:
    //   - the sampler is NULL
    //   - the sampler is not a llama_sampler_chain
    //   - the index is out of bounds, unless i == -1
    //   - if i == -1, returns the chain itself (can be used to check if the sampler is a chain)
    LLAMA_API struct llama_sampler * llama_sampler_chain_get(      struct llama_sampler * chain, int32_t i);

    // the total number of samplers in the chain
    LLAMA_API int32_t                llama_sampler_chain_n  (const struct llama_sampler * chain);

    // after removing a sampler, the chain will no longer own it, and it will not be freed when the chain is freed
    LLAMA_API struct llama_sampler * llama_sampler_chain_remove(   struct llama_sampler * chain, int32_t i);

    // available samplers:

    LLAMA_API struct llama_sampler * llama_sampler_init_greedy(void);

    /// seed == LLAMA_DEFAULT_SEED to use a random seed.
    LLAMA_API struct llama_sampler * llama_sampler_init_dist(uint32_t seed);

    /// @details Top-K sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    /// Setting k <= 0 makes this a noop
    LLAMA_API struct llama_sampler * llama_sampler_init_top_k      (int32_t k);

    /// @details Nucleus sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    LLAMA_API struct llama_sampler * llama_sampler_init_top_p      (float   p, size_t min_keep);

    /// @details Minimum P sampling as described in https://github.com/ggml-org/llama.cpp/pull/3841
    LLAMA_API struct llama_sampler * llama_sampler_init_min_p      (float   p, size_t min_keep);

    /// @details Locally Typical Sampling implementation described in the paper https://arxiv.org/abs/2202.00666.
    LLAMA_API struct llama_sampler * llama_sampler_init_typical    (float   p, size_t min_keep);

    /// #details Updates the logits l_i` = l_i/t. When t <= 0.0f, the maximum logit is kept at it's original value, the rest are set to -inf
    LLAMA_API struct llama_sampler * llama_sampler_init_temp       (float   t);

    /// @details Dynamic temperature implementation (a.k.a. entropy) described in the paper https://arxiv.org/abs/2309.02772.
    LLAMA_API struct llama_sampler * llama_sampler_init_temp_ext   (float   t, float   delta, float exponent);

    /// @details XTC sampler as described in https://github.com/oobabooga/text-generation-webui/pull/6335
    LLAMA_API struct llama_sampler * llama_sampler_init_xtc        (float   p, float   t,     size_t min_keep, uint32_t seed);

    /// @details Top n sigma sampling as described in academic paper "Top-nσ: Not All Logits Are You Need" https://arxiv.org/pdf/2411.07641
    LLAMA_API struct llama_sampler * llama_sampler_init_top_n_sigma(float   n);

    /// @details Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param m The number of tokens considered in the estimation of `s_hat`. This is an arbitrary value that is used to calculate `s_hat`, which in turn helps to calculate the value of `k`. In the paper, they use `m = 100`, but you can experiment with different values to see how it affects the performance of the algorithm.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API struct llama_sampler * llama_sampler_init_mirostat(
                             int32_t   n_vocab,
                            uint32_t   seed,
                               float   tau,
                               float   eta,
                             int32_t   m);

    /// @details Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API struct llama_sampler * llama_sampler_init_mirostat_v2(
                            uint32_t   seed,
                               float   tau,
                               float   eta);

    /// @details Initializes a GBNF grammar, see grammars/README.md for details.
    /// @param vocab The vocabulary that this grammar will be used with.
    /// @param grammar_str The production rules for the grammar, encoded as a string. Returns an empty grammar if empty. Returns NULL if parsing of grammar_str fails.
    /// @param grammar_root The name of the start symbol for the grammar.
    LLAMA_API struct llama_sampler * llama_sampler_init_grammar(
            const struct llama_vocab * vocab,
                          const char * grammar_str,
                          const char * grammar_root);

    /// @details Lazy grammar sampler, introduced in https://github.com/ggml-org/llama.cpp/pull/9639
    /// @param trigger_patterns A list of patterns that will trigger the grammar sampler. Pattern will be matched from the start of the generation output, and grammar sampler will be fed content starting from its first match group.
    /// @param trigger_tokens A list of tokens that will trigger the grammar sampler. Grammar sampler will be fed content starting from the trigger token included.
    LLAMA_API struct llama_sampler * llama_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens);


    /// NOTE: Avoid using on the full vocabulary as searching for repeated tokens can become slow. For example, apply top-k or top-p sampling first.
    LLAMA_API struct llama_sampler * llama_sampler_init_penalties(
                             int32_t   n_vocab,
                             int32_t   penalty_last_n,   // last n tokens to penalize (0 = disable penalty)
                               float   penalty_repeat,   // must be > 0.0, 1.0 = disabled
                               float   penalty_freq,     // must be finite, 0.0 = disabled
                               float   penalty_present); // must be finite, 0.0 = disabled

    /// maximum number of distinct DRY sequence breakers, duplicates not counted
    /// processing each breaker scans the entire vocabulary, so the init cost is O(num_breakers x n_vocab)
    #define LLAMA_DRY_MAX_SEQ_BREAKERS 64

    ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982
    LLAMA_API struct llama_sampler * llama_sampler_init_dry(
            const struct llama_vocab *  vocab,
                               float    dry_multiplier,
                               float    dry_base,
                             int32_t    dry_allowed_length,
                             int32_t    dry_penalty_last_n, // last n tokens to penalize (0 = disable penalty)
                          const char ** seq_breakers,
                              size_t    num_breakers);

    /// adaptive-p: select tokens near a configurable target probability over time.
    ///
    /// the adaptive-p sampler transforms the token probability distribution to favor tokens
    /// that fall near a user-configurable probability target.
    ///
    /// internally, the sampler maintains an exponential moving average of the *ORIGINAL*
    /// probabilities of selected tokens at each sampling step. it uses this EMA to compute an
    /// adapted target probability at each sampling step, thus maintaining the desired target
    /// probability over time.
    ///
    /// adaptive-p selects a token ID rather than just mutating candidates, so it must be last
    /// in the sampler chain (like mirostat, dist, greedy).
    ///
    /// only mild truncation before this sampler is recommended. we suggest applying min-p
    /// before adaptive-p as the only other active sampler in the chain.
    ///
    /// @param target select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    /// @param decay  EMA decay for adaptation; history ≈ 1/(1-decay) tokens (valid range 0.0 - 0.99)
    /// @param seed   RNG seed
    ///
    /// ref: https://github.com/ggml-org/llama.cpp/pull/17927
    ///
    LLAMA_API struct llama_sampler * llama_sampler_init_adaptive_p(
                               float   target,
                               float   decay,
                            uint32_t   seed);

    LLAMA_API struct llama_sampler * llama_sampler_init_logit_bias(
                             int32_t   n_vocab,
                             int32_t   n_logit_bias,
              const llama_logit_bias * logit_bias);

    // this sampler is meant to be used for fill-in-the-middle infilling
    // it's supposed to be used after top_k + top_p sampling
    //
    // 1. if the sum of the EOG probs times the number of candidates is higher than the sum of the other probs -> pick EOG
    // 2. combine probs of tokens that have the same prefix
    //
    // example:
    //
    // - before:
    //   "hel":   0.5
    //   "hell":  0.2
    //   "hello": 0.1
    //   "dummy": 0.1
    //
    // - after:
    //   "hel":   0.8
    //   "dummy": 0.1
    //
    // 3. discard non-EOG tokens with low prob
    // 4. if no tokens are left -> pick EOT
    //
    LLAMA_API struct llama_sampler * llama_sampler_init_infill(const struct llama_vocab * vocab);

    // Returns the seed used by the sampler if applicable, LLAMA_DEFAULT_SEED otherwise
    LLAMA_API uint32_t llama_sampler_get_seed(const struct llama_sampler * smpl);

    /// @details Sample and accept a token from the idx-th output of the last evaluation
    // For multiple outputs from one sampler, call this function in output order without gaps.
    //
    // Shorthand for:
    //    const auto * logits = llama_get_logits_ith(ctx, idx);
    //    llama_token_data_array cur_p = { ... init from logits ... };
    //    llama_sampler_apply(smpl, &cur_p);
    //    auto token = cur_p.data[cur_p.selected].id;
    //    llama_sampler_accept(smpl, token);
    //    return token;
    // Returns the sampled token
    LLAMA_API llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx);

    // TODO: extend in the future
    //LLAMA_API void llama_decode_with_sampler(struct llama_context * ctx, struct llama_sampler * smpl, struct llama_batch batch, ...);

    //
    // Model split
    //

    /// @details Build a split GGUF final path for this chunk.
    ///          llama_split_path(split_path, sizeof(split_path), "/models/ggml-model-q4_0", 2, 4) => split_path = "/models/ggml-model-q4_0-00002-of-00004.gguf"
    //  Returns the split_path length.
    LLAMA_API int32_t llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int32_t split_no, int32_t split_count);

    /// @details Extract the path prefix from the split_path if and only if the split_no and split_count match.
    ///          llama_split_prefix(split_prefix, 64, "/models/ggml-model-q4_0-00002-of-00004.gguf", 2, 4) => split_prefix = "/models/ggml-model-q4_0"
    //  Returns the split_prefix length.
    LLAMA_API int32_t llama_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int32_t split_no, int32_t split_count);

    // Print system information
    LLAMA_API const char * llama_print_system_info(void);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    // The logger state is global so these functions are NOT thread safe.
    LLAMA_API void llama_log_get(ggml_log_callback * log_callback, void ** user_data);
    LLAMA_API void llama_log_set(ggml_log_callback   log_callback, void *  user_data);

    //
    // Performance utils
    //
    // NOTE: Used by llama.cpp examples/tools, avoid using in third-party apps. Instead, do your own performance measurements.
    //

    struct llama_perf_context_data {
        // ms == milliseconds
        double t_start_ms;  // absolute start time
        double t_load_ms;   // time needed for loading the model
        double t_p_eval_ms; // time needed for processing the prompt
        double t_eval_ms;   // time needed for generating tokens

        int32_t n_p_eval;   // number of prompt tokens
        int32_t n_eval;     // number of generated tokens
        int32_t n_reused;   // number of times a ggml compute graph had been reused
        int32_t n_reallocs_same; // number of graph reallocations during inference with an unchanged graph size
        int32_t n_reallocs_diff; // number of graph reallocations during inference with a changed graph size
    };

    struct llama_perf_sampler_data {
        double t_sample_ms; // time needed for sampling in ms

        int32_t n_sample;   // number of sampled tokens
    };

    LLAMA_API struct llama_perf_context_data llama_perf_context      (const struct llama_context * ctx);
    LLAMA_API void                           llama_perf_context_print(const struct llama_context * ctx);
    LLAMA_API void                           llama_perf_context_reset(      struct llama_context * ctx);

    // NOTE: the following work only with samplers constructed via llama_sampler_chain_init
    LLAMA_API struct llama_perf_sampler_data llama_perf_sampler      (const struct llama_sampler * chain);
    LLAMA_API void                           llama_perf_sampler_print(const struct llama_sampler * chain);
    LLAMA_API void                           llama_perf_sampler_reset(      struct llama_sampler * chain);

    //
    // training
    //

    // function that returns whether or not a given tensor contains trainable parameters
    typedef bool (*llama_opt_param_filter)(const struct ggml_tensor * tensor, void * userdata);

    // always returns true
    LLAMA_API bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata);

    struct llama_opt_params {
        uint32_t n_ctx_train; // assumed context size post training, use context size specified in llama_context if 0

        llama_opt_param_filter param_filter; // callback for determining which tensors contain trainable parameters
        void * param_filter_ud;              // userdata for determining which tensors contain trainable parameters

        ggml_opt_get_optimizer_params get_opt_pars; // callback for calculating optimizer parameters
        void * get_opt_pars_ud;                     // userdata for calculating optimizer parameters

        enum ggml_opt_optimizer_type optimizer_type;
    };

    LLAMA_API void llama_opt_init(struct llama_context * lctx, struct llama_model * model, struct llama_opt_params lopt_params);

    LLAMA_API void llama_opt_epoch(
            struct llama_context    * lctx,
            ggml_opt_dataset_t        dataset,
            ggml_opt_result_t         result_train,
            ggml_opt_result_t         result_eval,
            int64_t                   idata_split,
            ggml_opt_epoch_callback   callback_train,
            ggml_opt_epoch_callback   callback_eval);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_H
