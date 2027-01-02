// Various helper functions and utilities

#pragma once

#include "llama-cpp.h"

#include "ggml-opt.h"
#include "ggml.h"
#include "llama.h"

#include <array>
#include <atomic>
#include <functional>
#include <list>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include <map>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__APPLE__)
#include <sys/mman.h>
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#ifdef _WIN32
#define DIRECTORY_SEPARATOR '\\'
#else
#define DIRECTORY_SEPARATOR '/'
#endif // _WIN32

#define COMMON_RECURSIVE_LIMIT 128

#define COM_DBG(fmt, ...) LOG_DBG("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_TRC(fmt, ...) LOG_TRC("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_INF(fmt, ...) LOG_INF("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_WRN(fmt, ...) LOG_WRN("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_ERR(fmt, ...) LOG_ERR("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define die(msg)          do { fputs("error: " msg "\n", stderr);                exit(1); } while (0)
#define die_fmt(fmt, ...) do { fprintf(stderr, "error: " fmt "\n", __VA_ARGS__); exit(1); } while (0)

struct common_time_meas {
    common_time_meas(int64_t & t_acc, bool disable = false);
    ~common_time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

struct common_adapter_lora_info {
    std::string path;
    float scale;

    std::string task_name;
    std::string prompt_prefix;

    struct llama_adapter_lora * ptr;
};

using llama_tokens = std::vector<llama_token>;

struct common_control_vector_load_info;

//
// CPU utils
//

struct common_cpu_params {
    int      n_threads                   = -1;
    bool     cpumask[GGML_MAX_N_THREADS] = {false}; // CPU affinity mask.
    bool     mask_valid                  = false;   // Default: any CPU
    enum ggml_sched_priority  priority   = GGML_SCHED_PRIO_NORMAL;  // Scheduling prio : (0 - normal, 1 - medium, 2 - high, 3 - realtime)
    bool     strict_cpu                  = false;   // Use strict CPU placement
    uint32_t poll                        = 50;      // Polling (busywait) level (0 - no polling, 100 - mostly polling)
};

int32_t common_cpu_get_num_physical_cores();
int32_t common_cpu_get_num_math();

//
// Common params
//

enum llama_example {
    LLAMA_EXAMPLE_BATCHED,
    LLAMA_EXAMPLE_DEBUG,
    LLAMA_EXAMPLE_COMMON,
    LLAMA_EXAMPLE_SPECULATIVE,
    LLAMA_EXAMPLE_COMPLETION,
    LLAMA_EXAMPLE_CLI,
    LLAMA_EXAMPLE_EMBEDDING,
    LLAMA_EXAMPLE_PERPLEXITY,
    LLAMA_EXAMPLE_RETRIEVAL,
    LLAMA_EXAMPLE_PASSKEY,
    LLAMA_EXAMPLE_IMATRIX,
    LLAMA_EXAMPLE_BENCH,
    LLAMA_EXAMPLE_SERVER,
    LLAMA_EXAMPLE_CVECTOR_GENERATOR,
    LLAMA_EXAMPLE_EXPORT_LORA,
    LLAMA_EXAMPLE_MTMD,
    LLAMA_EXAMPLE_LOOKUP,
    LLAMA_EXAMPLE_PARALLEL,
    LLAMA_EXAMPLE_TTS,
    LLAMA_EXAMPLE_DIFFUSION,
    LLAMA_EXAMPLE_FINETUNE,
    LLAMA_EXAMPLE_FIT_PARAMS,
    LLAMA_EXAMPLE_RESULTS,
    LLAMA_EXAMPLE_EXPORT_GRAPH_OPS,
    LLAMA_EXAMPLE_DOWNLOAD,
    LLAMA_EXAMPLE_TOKENIZE,

    LLAMA_EXAMPLE_COUNT,
};

enum common_sampler_type {
    COMMON_SAMPLER_TYPE_NONE        = 0,
    COMMON_SAMPLER_TYPE_DRY         = 1,
    COMMON_SAMPLER_TYPE_TOP_K       = 2,
    COMMON_SAMPLER_TYPE_TOP_P       = 3,
    COMMON_SAMPLER_TYPE_MIN_P       = 4,
  //COMMON_SAMPLER_TYPE_TFS_Z       = 5,
    COMMON_SAMPLER_TYPE_TYPICAL_P   = 6,
    COMMON_SAMPLER_TYPE_TEMPERATURE = 7,
    COMMON_SAMPLER_TYPE_XTC         = 8,
    COMMON_SAMPLER_TYPE_INFILL      = 9,
    COMMON_SAMPLER_TYPE_PENALTIES   = 10,
    COMMON_SAMPLER_TYPE_TOP_N_SIGMA = 11,
    COMMON_SAMPLER_TYPE_ADAPTIVE_P  = 12,
};

// dimensionality reduction methods, used by cvector-generator
enum dimre_method {
    DIMRE_METHOD_PCA,
    DIMRE_METHOD_MEAN,
};

enum common_conversation_mode {
    COMMON_CONVERSATION_MODE_DISABLED = 0,
    COMMON_CONVERSATION_MODE_ENABLED  = 1,
    COMMON_CONVERSATION_MODE_AUTO     = 2,
};

enum common_grammar_trigger_type {
    COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN,
    COMMON_GRAMMAR_TRIGGER_TYPE_WORD,
    COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN,
    COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL,
};

struct common_grammar_trigger {
    common_grammar_trigger_type type;
    std::string value;
    llama_token token = LLAMA_TOKEN_NULL;
};

enum common_params_sampling_config : uint64_t {
    COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS        = 1 << 0,
    COMMON_PARAMS_SAMPLING_CONFIG_TOP_K           = 1 << 1,
    COMMON_PARAMS_SAMPLING_CONFIG_TOP_P           = 1 << 2,
    COMMON_PARAMS_SAMPLING_CONFIG_MIN_P           = 1 << 3,
    COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY = 1 << 4,
    COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD   = 1 << 5,
    COMMON_PARAMS_SAMPLING_CONFIG_TEMP            = 1 << 6,
    COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N  = 1 << 7,
    COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT  = 1 << 8,
    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT        = 1 << 9,
    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU    = 1 << 10,
    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA    = 1 << 11,
};

enum common_speculative_type {
    COMMON_SPECULATIVE_TYPE_NONE,          // no speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,  // standalone draft model speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,  // Eagle3 speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_MTP,     // Multi-token prediction
    COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, // MTP with adaptive draft depth
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,  // DFlash speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,  // DSpark speculative decoding (DFlash + Markov head)
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,  // simple self-speculative decoding based on n-grams
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,   // self-speculative decoding with n-gram keys only
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, // self-speculative decoding with n-gram keys and 4 m-gram values
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,   // self-speculative decoding with 3-level n-gram cache
    COMMON_SPECULATIVE_TYPE_GRAMMAR,       // forced text of a grammar only (--spec-grammar-forced without a draft model), not a --spec-type
    COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT, // the target drafts for itself with a suffix LoRA (self-draft)
    COMMON_SPECULATIVE_TYPE_COUNT          // number of types, unknown type
};

// speculative settings the user set explicitly (command line, environment, config or preset file);
// the per-family defaults of spec-defaults.h never override them
enum common_params_speculative_user_field : uint32_t {
    COMMON_PARAMS_SPECULATIVE_USER_TYPE                 = 1 << 0, // --spec-type (any value, including none)
    COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX          = 1 << 1, // --spec-draft-n-max, --spec-chain N
    COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE = 1 << 2, // --spec-draft-n-min-adaptive
    COMMON_PARAMS_SPECULATIVE_USER_DRAFT_P_MIN          = 1 << 3, // --spec-draft-p-min
    COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP      = 1 << 4, // --spec-draft-vocab-map
    COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT      = 1 << 5, // --spec-draft-vocab-hot
    COMMON_PARAMS_SPECULATIVE_USER_DRAFT_SAMPLING       = 1 << 6, // --spec-draft-sampling
    COMMON_PARAMS_SPECULATIVE_USER_COPY_FIRST           = 1 << 7, // --spec-copy-first
    COMMON_PARAMS_SPECULATIVE_USER_COPY_JSON            = 1 << 8, // --spec-copy-json
    COMMON_PARAMS_SPECULATIVE_USER_HYBRID_NGRAM         = 1 << 9, // --[no-]spec-hybrid-ngram
};

// Grammar type enumeration
enum common_grammar_type {
    COMMON_GRAMMAR_TYPE_NONE,           // no grammar set
    COMMON_GRAMMAR_TYPE_USER,           // user-provided GBNF (--grammar / "grammar" API field)
    COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT,  // auto-generated from JSON schema (--json-schema / "json_schema" API field)
    COMMON_GRAMMAR_TYPE_TOOL_CALLS,     // auto-generated by chat template parser for function calling
};

// Grammar variant struct with type and grammar string
struct common_grammar {
    common_grammar_type type = COMMON_GRAMMAR_TYPE_NONE;
    std::string grammar;

    // Default constructor - no grammar
    common_grammar() = default;

    // Constructor with type and grammar string
    common_grammar(common_grammar_type t, std::string g) : type(t), grammar(std::move(g)) {
        GGML_ASSERT(type != COMMON_GRAMMAR_TYPE_NONE || !grammar.empty());
    }

    // Check if a grammar is set
    bool empty() const { return type == COMMON_GRAMMAR_TYPE_NONE || grammar.empty(); }
};

// Returns the raw grammar string, or empty string if no grammar is set.
inline const std::string & common_grammar_value(const common_grammar & g) {
    return g.grammar;
}

// Returns true when the generation_prompt should be prefilled into the grammar sampler.
// Only output-format and tool-call grammars need prefill; user-supplied grammars must not be prefilled.
inline bool common_grammar_needs_prefill(const common_grammar & g) {
    return g.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT
        || g.type == COMMON_GRAMMAR_TYPE_TOOL_CALLS;
}

// sampling parameters
struct common_params_sampling {
    uint32_t seed = LLAMA_DEFAULT_SEED; // the seed used to initialize llama_sampler

    int32_t n_prev             = 64;     // number of previous tokens to remember
    int32_t n_probs            = 0;      // if greater than 0, output the probabilities of top n_probs tokens.
    int32_t min_keep           = 0;      // 0 = disabled, otherwise samplers should return at least min_keep tokens
    int32_t top_k              = 40;     // <= 0 to use vocab size
    float   top_p              = 0.95f;  // 1.0 = disabled
    float   min_p              = 0.05f;  // 0.0 = disabled
    float   xtc_probability    = 0.00f;  // 0.0 = disabled
    float   xtc_threshold      = 0.10f;  // > 0.5 disables XTC
    float   typ_p              = 1.00f;  // typical_p, 1.0 = disabled
    float   temp               = 0.80f;  // <= 0.0 to sample greedily, 0.0 to not output probabilities
    float   dynatemp_range     = 0.00f;  // 0.0 = disabled
    float   dynatemp_exponent  = 1.00f;  // controls how entropy maps to temperature in dynamic temperature sampler
    int32_t penalty_last_n     = 64;     // last n tokens to penalize (0 = disable penalty)
    float   penalty_repeat     = 1.00f;  // 1.0 = disabled
    float   penalty_freq       = 0.00f;  // 0.0 = disabled
    float   penalty_present    = 0.00f;  // 0.0 = disabled
    float   dry_multiplier     = 0.0f;   // 0.0 = disabled;      DRY repetition penalty for tokens extending repetition:
    float   dry_base           = 1.75f;  // 0.0 = disabled;      multiplier * base ^ (length of sequence before token - allowed length)
    int32_t dry_allowed_length = 2;      // tokens extending repetitions beyond this receive penalty
    int32_t dry_penalty_last_n = 64;     // how many tokens to scan for repetitions (0 = disable penalty)
    float   adaptive_target    = -1.0f;  // select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    float   adaptive_decay     = 0.90f;  // EMA decay for adaptation; history ≈ 1/(1-decay) tokens (0.0 - 0.99)
    int32_t mirostat           = 0;      // 0 = disabled, 1 = mirostat, 2 = mirostat 2.0
    float   top_n_sigma        = -1.00f; // -1.0 = disabled
    float   mirostat_tau       = 5.00f;  // target entropy
    float   mirostat_eta       = 0.10f;  // learning rate
    bool    ignore_eos         = false;
    bool    no_perf            = false;  // disable performance metrics
    bool    timing_per_token   = false;

    uint64_t user_sampling_config = 0; // bitfield to track user-specified samplers

    std::vector<std::string> dry_sequence_breakers = {"\n", ":", "\"", "*"};     // default sequence breakers for DRY

    std::vector<enum common_sampler_type> samplers = {
        COMMON_SAMPLER_TYPE_PENALTIES,
        COMMON_SAMPLER_TYPE_DRY,
        COMMON_SAMPLER_TYPE_TOP_N_SIGMA,
        COMMON_SAMPLER_TYPE_TOP_K,
        COMMON_SAMPLER_TYPE_TYPICAL_P,
        COMMON_SAMPLER_TYPE_TOP_P,
        COMMON_SAMPLER_TYPE_MIN_P,
        COMMON_SAMPLER_TYPE_XTC,
        COMMON_SAMPLER_TYPE_TEMPERATURE,
    };

    common_grammar                      grammar;          // optional grammar constraint (user / output-format / tool-calls)
    bool                                grammar_lazy = false;
    std::vector<common_grammar_trigger> grammar_triggers; // optional triggers (for lazy grammars)
    std::set<llama_token>               preserved_tokens;

    std::vector<llama_logit_bias> logit_bias;     // logit biases to apply
    std::vector<llama_logit_bias> logit_bias_eog; // pre-calculated logit biases for EOG tokens

    // The assistant generation prompt already prefilled into the prompt.
    // Fed to the grammar sampler (to advance past pre-existing tokens) and used
    // to determine the reasoning budget sampler's initial state.
    // Only applied when the grammar is of output-format or tool-calls type.
    std::string generation_prompt;

    // reasoning budget sampler parameters
    // these are populated by the server/CLI based on chat template params
    int32_t                   reasoning_budget_tokens   = -1;  // -1 = disabled, >= 0 = token budget
    std::vector<llama_token>  reasoning_budget_start;          // start tag token sequence
    std::vector<llama_tokens> reasoning_budget_end;            // end tag token sequences; the first tag is used as the forcing sequence
    std::vector<llama_token>  reasoning_budget_forced;         // forced sequence (message + first end tag)
    std::string               reasoning_budget_message;        // message injected before end tag when budget exhausted
    bool                      reasoning_control = false;       // create the budget sampler on demand so reasoning can be ended at runtime
    int32_t                   reasoning_answer_reserve = -1;   // fork NOCUTOFF: tokens kept for the answer when thinking nears the token limit (-1 = auto, 0 = off)

    bool backend_sampling = false;

    // Keep a rejected non-ending draft if its target probability is at least the non-ending replacement's probability.
    bool spec_lossy = false;
    bool spec_lossy_explicit = false; // --spec-mb-mtp / --no-spec-mb-mtp (or LLAMA_ARG_SPEC_MB_MTP) was given; otherwise MTP drafting turns it on

    // Bounded-KL mode-biased MTP (--spec-mb-kappa / --spec-mb-alpha / --spec-mb-pos-weight / --spec-mb-no-consec).
    // Default spec_mb_kappa = 3.0 bounds the emitted law pointwise: p(x) / kappa <= p_mb(x) <= kappa * p(x).
    // Passing --spec-mb-kappa 0 (or <= 1) with alpha == 1 selects the classic unbounded verifier path;
    // --no-spec-mb-mtp disables mode-biased acceptance entirely for 100% exact sampling.
    // kappa > 1 keeps a rejected draft d over the replacement y with probability
    //   w(d, y) = I[p(d) >= alpha * p(y)] * min(1, (kappa - 1) / (max(0, q(d)/p(d) - 1) + kappa * (1 - q(y)/p(y))))
    // which bounds the emitted law pointwise: p(x) / kappa <= p_mb(x) <= kappa * p(x).
    float spec_mb_kappa      = 3.0f;  // <= 1: classic unbounded rule; > 1: likelihood-ratio cap (default: 3.0)
    float spec_mb_alpha      = 1.0f;  // rescue only when p(draft) >= alpha * p(replacement) (1 = off)
    bool  spec_mb_pos_weight = false; // scale log(kappa) by the draft position's continuation value
    bool  spec_mb_no_consec  = false; // no rescue right after a rescue within one draft round

    // print the parameters into a string
    std::string print() const;
};

struct common_params_model {
    std::string path        = ""; // model local path
    std::string url         = ""; // model url to download
    std::string hf_repo     = ""; // HF repo
    std::string hf_file     = ""; // HF file
    std::string docker_repo = ""; // Docker repo

    std::vector<std::string> shards;

    std::vector<std::string> get_paths() const {
        std::vector<std::string> paths = { path };
        for (const auto & shard : shards) {
            if (std::find(paths.begin(), paths.end(), shard) == paths.end()) {
                paths.push_back(shard);
            }
        }
        return paths;
    }

    std::string get_name() const {
        if (!hf_repo.empty()) {
            return hf_repo;
        }
        if (!docker_repo.empty()) {
            return docker_repo;
        }
        return path;
    }

    bool empty() const {
        return get_name().empty();
    }
};

// draft-model-based speculative decoding parameters
struct common_params_speculative_draft {
    std::string named_file; // the draft file as the user named it (-md): the server does not start if it cannot be opened

    int32_t n_max = 3; // maximum number of tokens to draft during speculative decoding
    int32_t n_min = 0; // minimum number of draft tokens to use for speculative decoding
    int32_t n_min_adaptive = 3; // minimum adaptive MTP draft depth (also the starting depth)
    int32_t n_max_solo = 0;     // LLAMA_SPEC_ROW_COST raised n_max: what one user drafting alone keeps (0 = not raised)
    int32_t dspark_n_max_prev = 0;   // INKSPEC2: n_max before the DSpark mb default raised it (0 = not raised); non-Inkling DSpark drafters restore it
    int32_t dspark_inkdepth_legacy = 0; // INKDEPTH: the fixed DSpark depth the per-round depth replaces (0 = INKDEPTH not set up)
    bool    dspark_adaptive = false; // INKSPEC2: DSpark drafts at the streak-controller depth in [n_min_adaptive, n_max] (with --spec-draft-n-min-adaptive, or mb on with no depth flags and LLAMA_DSPARK_ADAPT=1)

    // CDEPTH (draft-mtp-adaptive only): "streak" = the streak controller (default); "cdepth" = per-token confidence
    // rule inside each round between n_min_adaptive and n_max (see common/speculative-cdepth.h)
    std::string depth_policy = "streak";
    std::string depth_model;       // CDEPTH coefficient file ("" = built-in table)
    float       depth_theta = 1.0f; // multiplier on the CDEPTH stop thresholds (>1 stops earlier)

    float p_split = 0.1f; // speculative decoding split probability
    float p_min   = 0.0f; // minimum speculative decoding probability (greedy)
    bool  p_min_cli = false; // an explicit cutoff, including zero, overrides the MTP environment

    bool chain = false; // chained drafting: all n_max tokens in one GPU decode (MTP only)
    bool backend_sampling = true; // offload draft sampling to the backend (default: on)

    std::string vocab_map = "auto"; // draft-only vocabulary shortlist for the MTP draft head: auto, auto:N, none or a map file
    int32_t vocab_hot = 0; // trailing entries of that map kept adaptive: repointed at ids seen in recent requests
    // [#134 VOCABDEF] server: a slot whose text has more than this share of tokens outside the shortlist drafts over
    // the full head, and returns to the shortlist when the share falls under half of it (negative = never, the default)
    float   vocab_bypass = -1.0f;

    bool probabilistic = false; // sample the draft and verify by rejection, instead of argmax and match

    common_params_model mparams;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    int32_t n_gpu_layers = -1; // number of layers to store in VRAM for the draft model (-1 - use default)

    // KV cache data types of the draft context; GGML_TYPE_COUNT = not set, inherit the main context's
    // cache_type_k / cache_type_v (resolved in common_base_params_to_speculative)
    ggml_type cache_type_k = GGML_TYPE_COUNT; // KV cache data type for the K
    ggml_type cache_type_v = GGML_TYPE_COUNT; // KV cache data type for the V
    bool      cache_type_k_row = false; // cache_type_k comes from a row of the table of architectures, not from the user
    bool      cache_type_sj_kvarn_default = false; // set on the resolved copy: an unset type took the SJ-KVaRN-trunk default
    bool sj_kvarn = false; // inherit the trunk's SJ-KVaRN body, sink and tail for MTP
    bool sj_kvarn_explicit = false; // fork: distinguish an explicit off from an unset DSJ option

    common_cpu_params cpuparams;
    common_cpu_params cpuparams_batch;

    std::vector<ggml_backend_dev_t> devices; // devices to use for offloading

    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;

    bool    eagle3                = false; // use EAGLE3 speculative decoding
    bool    dflash                = false; // use DFlash speculative decoding
    bool    dflash_defer_injection = true;  // defer encoder KV injection to draft time (set false for higher acceptance on some models)
    int32_t n_ctx                 = 0;     // draft context size
    int32_t n_ubatch              = -1;    // MTP draft physical microbatch: -1 = auto (2048 for an MTP draft file loaded with -md), 0 = main's -ub, N > 0 = at most N
    int32_t n_ubatch_auto_cap     = 0;     // fork UBDEFAULT: main ub before the 24 GB auto ceiling; an auto (-1) draft ub stays at most this

    // MTP drafter attention window (default off)
    int32_t attn_window = 0;     // > 0: the MTP drafter attends only to its last attn_window positions (+ sinks)
    bool    attn_window_set = false; // true when --spec-draft-window was explicitly passed by the user
    int32_t attn_sink   = -1;    // sink positions kept with attn_window (-1 = default 128)
    // fork (WIN0LOAN): > attn_window = the window may grow at runtime up to this while device memory is free and gives
    // it back (several slots, unified KV); -1 = up to the whole context; 0 = fixed window (default)
    int32_t attn_window_max = 0;
    int32_t dspark_window      = 0;  // fork (DSPARKWIN): > 0: the DSpark drafter's full-attention layers keep a ring of the last N positions (+ sinks)
    int32_t dspark_window_sink = -1; // sink positions kept with dspark_window (-1 = default 128)
    int32_t file_mtp_window    = 0;  // fork (DRAFTCAP): > 0: attention window for an MTP head shipped as a draft file (set only by the
                                     // default 262144 cap when the slot ctx is above it; --spec-draft-window still acts on the in-model head)
    bool    dflash2_tune       = false; // per-instance Qwen4 DFlash 2 tuning defaults (zero process-wide env pollution)
    bool    dflash2_glimmer_tune = false; // per-instance Muse Glimmer 1.5 DFlash 2 tuning (opt-in LLAMA_GLIMMER_DFLASH2_TUNE=1)
    float   draft_temp_scale   = 1.0f;  // proposal temperature scale for probabilistic DFlash-2 (exact p/q allows > 0)
    bool    draft_temp_scale_set = false; // true when --draft-temp-scale / LLAMA_DFLASH2_TSCALE was explicitly provided
    bool    cost_ema           = false; // online EMA update of lattice verify/draft latency model (LLAMA_SPEC_COST_EMA=1)
    std::string dflash2_cost_prior;     // optional "rows:ms,..." prior overriding Qwen4's default table when dflash2_tune is active
    float   dflash2_draft_ms_prior = -1.0f; // optional draft_ms prior (>= 0) overriding Qwen4's default when dflash2_tune is active

    // Compact partial MoE drafter (10-12 GB cards, LLAMA_COMPACT_MOE_DRAFTER=auto|1|0):
    // keeps non-expert drafter weights + hot drafter experts inside ~0.35-0.45 GiB VRAM
    // (either 100% in-VRAM Q2_K when all experts fit, or hot-GPU cache + cold pinned host RAM).
    bool     compact_moe             = false;
    uint8_t  compact_moe_load_mode   = 0;
    uint32_t compact_moe_cache_mib   = 0;
    uint32_t compact_moe_reserve_mib = 0;
    uint32_t compact_moe_non_exp_mib = 0;
    uint32_t compact_moe_exp_mib     = 0;

};

struct common_params_speculative_ngram_mod {
    int32_t n_match = 24;

    int32_t n_max = 64;
    int32_t n_min = 48;
};

struct common_params_speculative_ngram_map {
    uint16_t size_n   = 12; // ngram size for lookup
    uint16_t size_m   = 48; // mgram size for speculative tokens
    uint16_t min_hits = 1;  // minimum hits at ngram/mgram lookup for mgram to be proposed
};

struct common_params_speculative_ngram_cache {
    std::string lookup_cache_static;  // path of static ngram cache file for lookup decoding
    std::string lookup_cache_dynamic; // path of dynamic ngram cache file for lookup decoding

    int32_t n_max = 0; // maximum number of tokens to draft (0 = the built-in default of the ngram-cache drafter)
    int32_t n_min = 0; // shorter drafts are discarded, the next implementation then drafts (0 = keep every draft)

    float   hot_frac = 0.0f; // read-only cache fraction kept in RAM; zero loads the whole file

    bool    save_dynamic          = false;   // write the dynamic cache back to lookup_cache_dynamic (checkpoints and shutdown)
    int32_t save_dynamic_interval = 300;     // seconds between checkpoints of the dynamic cache (0 = only at shutdown)
    int32_t max_ngrams_dynamic    = 1000000; // live dynamic n-gram key limit; saves also prune by utility (0 = unlimited)
    bool max_ngrams_dynamic_explicit = false;

    // Automatic count quotas bound file loads, live dynamic growth and each slot's context cache.
    uint64_t load_max_entries_static        = UINT64_MAX;
    uint64_t load_max_continuations_static  = UINT64_MAX;
    uint64_t load_max_entries_dynamic       = UINT64_MAX;
    uint64_t load_max_continuations_dynamic = UINT64_MAX;
    uint64_t max_entries_context            = UINT64_MAX;
    uint64_t max_continuations_context      = UINT64_MAX;

    // adaptive draft depth: the per-round draft cap moves in [n_min_adaptive, n_max] with the acceptance history
    // (the draft-mtp-adaptive controller, common/speculative-adaptive.h)
    bool    adaptive       = false;
    int32_t n_min_adaptive = 3;

    // identity of the target vocab, stored in saved cache files and checked at load (0 = unknown, no check)
    uint32_t vocab_n_tokens = 0;
    uint64_t vocab_hash     = 0;
};

struct common_params_speculative_selfdraft {
    static constexpr int32_t N_MAX_DEFAULT = 5;  // V + D = 16 rows per round
    static constexpr int32_t N_MAX_LIMIT   = 20;

    std::string adapter;             // GGUF of the suffix LoRA
    std::string mode = "one-pass";   // one-pass or two-pass

    struct llama_adapter_lora * lora = nullptr; // loaded by common_init_from_params

    bool two_pass() const { return mode == "two-pass"; }
};

bool common_spec_tree_light(); // spec-tree-light.h: LLAMA_SPEC_TREE_LIGHT=1 and LLAMA_SPEC_TREE off

struct common_params_speculative {
    std::vector<enum common_speculative_type> types = { COMMON_SPECULATIVE_TYPE_NONE };

    uint32_t user_set = 0; // bitfield of common_params_speculative_user_field

    double synth_len = -1.0;
    std::vector<double> synth_rates;

    // used by Simple, MTP, Eagle3, etc. - all methods that require some kind of draft model
    common_params_speculative_draft draft;

    common_params_speculative_ngram_mod ngram_mod;
    common_params_speculative_ngram_map ngram_simple;
    common_params_speculative_ngram_map ngram_map_k;
    common_params_speculative_ngram_map ngram_map_k4v;

    common_params_speculative_ngram_cache ngram_cache;

    common_params_speculative_selfdraft selfdraft;

    bool uses_selfdraft() const {
        return std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_SELFDRAFT) != types.end();
    }

    bool grammar_forced = false; // --spec-grammar-forced: cut drafts at the first grammar-rejected token, append forced tokens
    static constexpr int32_t GRAMMAR_FORCED_N_MAX = 7; // longest draft of forced text without a drafter (8 rows with the sampled token)

    bool has_dft() const {
        return !draft.mparams.empty();
    }

    bool has_synth() const {
        return synth_len != -1.0 || !synth_rates.empty();
    }

    // recurrent-state snapshots requested per sequence (-1 = derive from the drafters, see need_n_rs_seq())
    int32_t n_rs_seq_override = -1;

    // copy mode: context-lookup tokens appended after the model drafter's block (0 = off), see speculative-copy.h.
    // -1 = auto (default): off unless LLAMA_SPEC_COPY opts in; an explicit --spec-copy-tail N wins.
    // copy_rs = false keeps need_n_rs_seq() as it is (no VRAM; the server caps the tail at n_rs_seq so a tail miss
    // rolls back in place, and only a block miss of a wide round restores a checkpoint); true adds one
    // recurrent-state snapshot per tail token so every rollback is in place and the tail is not capped.
    int32_t copy_tail = -1;
    bool    copy_rs   = false;

    // copy-first (--spec-copy-first N): a lookup span of up to N tokens verified INSTEAD of the drafter's block when
    // the last tokens repeat earlier text (DFlash/DSpark drafters, see speculative-copy.h). -1 = auto (default): off
    // (opt-in: edit/quote work); LLAMA_SPEC_COPY_FIRST=N turns it on for a DSpark drafter with one slot, 0 = off.
    int32_t copy_first = -1;

    // LLAMA_RTB_GDNSNAP (server, default off; speculative-copy-snap.h): copy-first spans roll back with one pre-span
    // state snapshot instead of one snapshot per span token, so copy_first does not raise need_n_rs_seq(), and a span
    // may stand in for the built-in MTP head
    bool    copy_snap  = false;

    // --spec-copy-json / LLAMA_SPEC_COPY_JSON=1 (default off): JSON-escape-aware 8-gram copy-spec for tool calls /
    // structured code edits when exact token copy-first misses on \n / \" / \\ escaping or BPE boundary shifts.
    bool    copy_json  = false;

    // --spec-hybrid-ngram / --no-spec-hybrid-ngram (LLAMA_SPEC_HYBRID_NGRAM=0/1):
    // per-slot 4-gram prompt-lookup relay ahead of DFlash2 / built-in MTP / DSpark with AIMD sizing and cooldown.
    // -1 = auto, 0 = off, 1 = on.
    int32_t hybrid_ngram = -1;

    // True when a built-in MTP family default was applied automatically (no explicit user spec choice).
    bool        auto_family_default         = false;
    bool        auto_base_default           = false; // ... of an unlisted architecture: it must never cost context (V1-GENERIC)
    bool        auto_coverage_rule          = false; // the family drops its default drafter when few experts are on the card
    bool        auto_file_default           = false; // a drafter file found beside the model was switched on by the arch table
    bool        default_dropped             = false; // the memory fit removed a defaulted drafter

    // Auto-enabled DFlash 2 companion state for qwen4exp: retains pre-auto settings so VRAM fit can cleanly
    // fall back to built-in MTP if headroom is tight (zero error on small cards or multi-user deep ctx).
    bool        auto_qwen4_dflash2          = false;
    uint32_t    auto_qwen4_n_nextn          = 0;
    bool        auto_qwen4_saved_prob       = false;
    int32_t     auto_qwen4_saved_n_max      = 3;
    int32_t     auto_qwen4_saved_copy_first = -1;
    int32_t     auto_qwen4_saved_copy_tail  = -1;
    bool                            auto_qwen4_saved_copy_json  = false;
    std::string                     auto_qwen4_saved_vocab_map  = "auto";
    std::vector<ggml_backend_dev_t> auto_qwen4_saved_devices;

    bool copy_json_enabled() const {
        if (const char * e = std::getenv("LLAMA_SPEC_COPY_JSON"); e != nullptr && e[0] != '\0') {
            return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 &&
                   std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
        }
        return copy_json;
    }

    // rows one user adds to a decode round in the usual case: the sampled token and the draft. A drafter that adapts its depth starts at and
    // mostly stays near its least depth; the n-gram drafters have no draft in most rounds
    int32_t usual_round_tokens() const {
        int32_t n = 0;
        for (auto t : types) {
            switch (t) {
                case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
                    n = std::max(n, std::min(std::max(1, draft.n_min_adaptive), draft.n_max));
                    break;
                case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                    n = std::max(n, draft.dspark_adaptive ? std::min(std::max(1, draft.n_min_adaptive), draft.n_max) : draft.n_max);
                    break;
                case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
                case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
                case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                    n = std::max(n, draft.n_max);
                    break;
                default:
                    break;
            }
        }
        return 1 + std::max(0, n);
    }

    // per-token recurrent-state snapshots the target context must keep so that a partial draft
    // acceptance can roll the GDN/SSM state back in place (COMMON_CONTEXT_SEQ_RM_TYPE_RS).
    // Without them a hybrid/recurrent target falls back to a full checkpoint restore + replay
    // decode pass on every partial acceptance (COMMON_CONTEXT_SEQ_RM_TYPE_FULL), which on the
    // n-gram drafters showed up as a fixed ~50 ms per drafted pass on Qwen3.5-27B.
    // n-gram drafters are capped at 8 snapshots (each snapshot is a full S state, ~144 MiB on
    // Qwen3.5-27B); a rollback deeper than the cap still works through the checkpoint path.
    uint32_t need_n_rs_seq() const {
        if (n_rs_seq_override >= 0) {
            return (uint32_t) n_rs_seq_override;
        }

        constexpr uint32_t n_rs_seq_ngram_max = 8;

        uint32_t n = 0;
        for (auto t : types) {
            switch (t) {
                case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
                case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
                case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                    n = std::max(n, (uint32_t) draft.n_max);
                    break;
                case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                    // 8 = the drafter's built-in default width (common_speculative_impl_ngram_cache::N_DRAFT_DEFAULT)
                    n = std::max(n, std::min(n_rs_seq_ngram_max, ngram_cache.n_max > 0 ? (uint32_t) ngram_cache.n_max : 8u));
                    break;
                case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                    n = std::max(n, std::min(n_rs_seq_ngram_max, (uint32_t) ngram_simple.size_m));
                    break;
                case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                    n = std::max(n, std::min(n_rs_seq_ngram_max, (uint32_t) ngram_map_k.size_m));
                    break;
                case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                    n = std::max(n, std::min(n_rs_seq_ngram_max, (uint32_t) ngram_map_k4v.size_m));
                    break;
                case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                    n = std::max(n, std::min(n_rs_seq_ngram_max, (uint32_t) std::max(0, ngram_mod.n_max)));
                    break;
                default:
                    break;
            }
        }

        // [ENGAGEPATH] TREELITE-b: the leaf is one more row rolled back in place (the server arms it only while
        // draft + 1 <= n_rs_seq), so a full-width draft needs one snapshot past n-max
        if (n > 0 && common_spec_tree_light()) {
            n += 1;
        }

        if (copy_rs && copy_tail > 0 && n > 0) {
            n += (uint32_t) std::min(copy_tail, 16); // common_speculative_copy_params::TAIL_MAX
        }

        // copy-first: one snapshot per span token, so every partial span accept rolls back in place (the server caps
        // the span at n_rs_seq); a recurrent snapshot of the targets it serves (Inkling2 short conv) is small.
        // Opt-in LLAMA_SPEC_COPY_FIRST_DECOUPLE (0/unset=off, 1=cap 4, 2..8=explicit cap): allow copy-first spans
        // to exceed MTP's draft.n_max (e.g. PIPESTOP_NMAX=3, copy_first=4 on shift-layout targets) without raising
        // MTP's own draft width.
        if (copy_first > 0 && n > 0) {
            if (!copy_snap) {
                n = std::max(n, (uint32_t) std::min(copy_first, 128)); // common_speculative_copy_params::FIRST_MAX
            } else if (const int32_t dcap = copy_first_decouple_cap(); dcap > 0) {
                n = std::max(n, (uint32_t) std::min(copy_first, dcap));
            }
        }

        return n;
    }

    static int32_t copy_first_decouple_cap() {
        const char * e = std::getenv("LLAMA_SPEC_COPY_FIRST_DECOUPLE");
        if (!e || !*e) {
            return 0;
        }
        errno = 0;
        char * end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (errno != 0 || end == e || *end != '\0' || v <= 0) {
            return 0;
        }
        return v == 1 ? 4 : (int32_t) std::min<long>(v, 8);
    }
};

struct common_params_diffusion {
    int32_t steps         = 128;
    bool    visual_mode   = false;

    float   eps           = 0;        // epsilon for timesteps
    int32_t block_length  = 0;        // block length for generation

    int32_t algorithm     = 4;        // default algorithm: low-confidence
    float   alg_temp      = 0.0f;     // algorithm temperature

    float   cfg_scale     = 0;        // classifier-free guidance scale
    bool    add_gumbel_noise = false; // add gumbel noise to the logits if temp > 0.0
};

// reasoning API response format (not to be confused as chat template's reasoning format)
// only used by server
enum common_reasoning_format {
    COMMON_REASONING_FORMAT_NONE,
    COMMON_REASONING_FORMAT_AUTO,            // Same as deepseek, using `message.reasoning_content`
    COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY, // Extract thinking tag contents and return as `message.reasoning_content`, or leave inline in <think> tags in stream mode
    COMMON_REASONING_FORMAT_DEEPSEEK,        // Extract thinking tag contents and return as `message.reasoning_content`, including in streaming deltas.
    // do not extend this enum unless you absolutely have to
    // in most cases, use COMMON_REASONING_FORMAT_AUTO
    // see: https://github.com/ggml-org/llama.cpp/pull/15408
};


struct lr_opt {
    float    lr0          = 1e-5; // learning rate at first epoch
    float    lr_min       = -1;
    float    decay_epochs = -1;   // if >0, the learning rate starts at lr0 and decays to lr_min after this many epochs
    float    scale_epoch  = 0;
    float    wd           = 0;
    unsigned epochs       = 2;

    unsigned epoch; // set by optimizer outer (epochs) loop
    // learning rate decay - constant LR per epoch only for now
    float get_lr(float e) const;
    float get_lr() const { return get_lr(epoch); }
    // must call after arg parse, before get_lr
    void init();
};

struct ggml_opt_optimizer_params common_opt_lr_pars(void * userdata);

enum common_moe_cache_mode {
    COMMON_MOE_CACHE_MODE_OFF,
    COMMON_MOE_CACHE_MODE_AUTO,
    COMMON_MOE_CACHE_MODE_ON,
    COMMON_MOE_CACHE_MODE_SOFT,
};

struct common_moe_cache_params {
    common_moe_cache_mode mode = COMMON_MOE_CACHE_MODE_AUTO;
    size_t budget_mib          = 0;
    bool mode_explicit         = false;
    bool user_off              = false; // the user's own --moe-cache off / 0: wins over every cache size set at the same or a lower layer (config < env < CLI); the fit's internal "off" does not set it
    int  parse_layer           = 0;     // arg parser phase while handlers run: 0 config.ini, 1 environment, 2 command line
    int  off_layer             = -1;    // layer of the --moe-cache off that set user_off
    int  size_layer            = -1;    // highest layer that gave the MAIN cache a size (--moe-cache-mib / -dev-mib / -slots)
    int  draft_layer           = -1;    // highest layer that gave the DRAFT model's cache a size (--moe-cache-draft-mib); tracked apart from size_layer
    bool user_off_draft        = false; // user_off as it applies to the draft model's cache (copied into the draft params by common_base_params_to_speculative)
    bool fit_selected          = false;
    uint32_t auto_reserve_mib  = 0;
    int32_t skip_tail          = 0; // --moe-skip-tail: 0 off, 1..9 lossy route-rank cutoff for missed experts
    bool    skip_tail_explicit = false;
    int     skip_preset        = -1; // --moe-skip: -1 unset, 0 off, 1 recommended
    float   skip_budget        = 0.0f; // --moe-skip-budget: 0 off, (0, 0.25] lossy summed-weight budget for missed experts
    bool    skip_budget_explicit = false;
    int32_t skip_rank_floor    = -1; // --moe-skip-rank-floor: protected routes in cumulative mode, -1 uses the environment
};

// --cache-ram not given: pick the prompt-cache RAM budget from the host's memory at startup
#define COMMON_CACHE_RAM_AUTO (-2)
#define COMMON_MMPROJ_CACHE_AUTO    (-1)
#define COMMON_MMPROJ_CACHE_MAX_MIB 1024

struct common_params {
    bool feature_status_server        = false; // set by llama-server: the features block describes the prompt cache
    bool feature_status_force_visible = false; // set by llama-cli (default log level): show the features block anyway
    std::string card_preset;
    bool card_preset_auto_none = false; // --preset auto found no preset for this card size: a plain start
    std::string card_drafter = "auto"; // fork (INKSMALL2): *ink presets: auto (8/10/12ink off, 24ink on), on, off
    std::string card_preset_flags;
    bool card_preset_kv_default = true;
    bool card_preset_ctx_default = false;
    // fork (DRAFTCAP): when the default draft window cap made the draft KV larger, the windows the fit steps down to
    // (largest first, the old window last); empty = not engaged. common_init consumes it.
    std::vector<int32_t> draft_window_ladder;
    bool card_preset_headless = false;
    bool card_preset_fit_target = false;
    bool card_preset_from_auto = false; // --preset auto chose it
    bool card_preset_no_auto   = false; // parse --preset auto as "no preset" (a value did not go with its choice)
    bool card_preset_plain_start = false; // the preset came from LLAMA_SMALL_CARD_MOE_PRESET, not from --preset
    std::shared_ptr<struct common_params> card_preset_today; // what to load if the chosen preset does not fit or load
    std::vector<std::string> card_preset_env_added; // the preset's variables that were not in the launch environment
    // fork: a several-users start on a small card with experts in host memory (LLAMA_SMALL_CARD_MU_STREAM): the prompt
    // rows and -b taken from the card size's preset after the fit (0 = not taken), and its upload variables
    int32_t users_stream_ubatch = 0;
    int32_t users_stream_batch  = 0;
    std::vector<std::pair<std::string, std::string>> users_stream_env;
    int32_t n_predict             =    -1; // max. number of new tokens to predict, -1 == no limit
    int32_t n_ctx                 =     0; // context size, 0 == context the model was trained with
    int32_t n_batch               =  2048; // logical batch size for prompt processing (must be >=32 to use BLAS)
    int32_t n_ubatch              =   512; // physical batch size for prompt processing (must be >=32 to use BLAS)
    bool    n_ubatch_auto         = false; // fork UBDEFAULT: -ub/-b not given: common_init raises the ceiling on 24 GB cards
    bool    ub_auto               = true;  // fork (UBALL): --no-ub-auto = the v0.8.0.1 ub rule (presets fixed; no preset / 24dense -np 1 = UBDEFAULT)
    std::string n_ubatch_fixed_why;        // fork (UBALL): why the dynamic ub ceiling is off (log only; empty = auto)
    std::string n_ubatch_cap_src;          // fork (UBALL): source of a preset peak cap (log/report only; empty = arch table)
    int32_t n_keep                =     0; // number of tokens to keep from initial prompt
    int32_t n_chunks              =    -1; // max number of chunks to process (-1 = unlimited)
    int32_t n_parallel            =     1; // number of parallel sequences to decode
    bool    n_parallel_explicit   = false; // true if -np/--parallel was passed on the command line
    bool    n_parallel_defaulted  = false; // the server picked one slot by itself: drafter settings stay as with auto slots
    bool    sj_kvarn_set_by_default = false; // SJ-KVaRN 4/4 comes from the default of the model, not from an argument
    std::string sj_kvarn_logged;             // the model the SJ-KVaRN default was last logged for
    bool    sj_kvarn_default       = false; // SJ-KVaRN was taken by default, not asked for: F16 if KV ends up on the CPU
    // for the one warning of the features block (common/feature-status.cpp): defaults the user's own arguments turned off
    std::string sj_kvarn_lost_by;            // the argument(s) without which SJ-KVaRN 4/4 would be the KV cache; empty = nothing lost
    int32_t     ub_ceiling_lost     = 0;     // the automatic ubatch ceiling an explicit -ub/-b turned off; 0 = nothing lost
    std::string ub_lost_by;                  // that argument
    bool    kv_default_plain       = false; // this tool measures logits or has no decode loop: keep the plain F16 default
    bool    kv_cache_type_explicit = false; // true if -ctk/-ctv or --sjkvarn-bits-* was explicitly set
    int32_t n_sequences           =     1; // number of sequences to decode
    int32_t n_outputs_max         =     0; // max outputs in a batch (0 = n_batch)
    bool    gdn_replay            = false; // DRC: ingredient-replay rollback for GDN models instead of full K-snapshots [EXPERIMENTAL]
    int32_t n_outputs_max_per_seq =     1; // max outputs per sequence
    int32_t grp_attn_n            =     1; // group-attention factor
    int32_t grp_attn_w            =   512; // group-attention width
    int32_t n_print               =    -1; // print token count every n tokens (-1 = disabled)
    float   rope_freq_base        =  0.0f; // RoPE base frequency
    float   rope_freq_scale       =  0.0f; // RoPE frequency scaling factor
    float   yarn_ext_factor       = -1.0f; // YaRN extrapolation mix factor
    float   yarn_attn_factor      = -1.0f; // YaRN magnitude scaling factor
    float   yarn_beta_fast        = -1.0f; // YaRN low correction dim
    float   yarn_beta_slow        = -1.0f; // YaRN high correction dim
    int32_t yarn_orig_ctx         =     0; // YaRN original context length

    // offload params
    std::vector<ggml_backend_dev_t> devices; // devices to use for offloading

    int32_t n_gpu_layers       = -1;    // number of layers to store in VRAM, -1 is auto, <= -2 is all
    int32_t main_gpu           = 0;     // the GPU that is used for scratch and small tensors
    float   tensor_split[128]  = {0};   // how split tensors should be distributed across GPUs
    bool    fit_params         = true;  // whether to fit unset model/context parameters to free device memory
    bool    fit_ram_only       = false; // fork: launcher host RAM budget without device auto-fit (LLAMA_LAUNCHER_FIT_RAM=1)
    bool    n_cpu_moe_auto     = false; // --n-cpu-moe auto: fit resident expert layers into free VRAM (#224)
    bool    n_cpu_moe_set      = false; // numeric --n-cpu-moe, including 0 (which adds no overrides)
    bool    fit_params_print   = false; // print the estimated required memory to run the model
    int32_t fit_params_min_ctx = 4096;  // minimum context size to set when trying to reduce memory use
    int32_t min_free_vram_mib  = -1;    // minimum free dedicated VRAM after load in MiB (-1 = platform default: 512 Windows / 256 Linux, 0 = disabled)

    // margin per device in bytes for fitting parameters to free memory:
    std::vector<size_t> fit_params_target = std::vector<size_t>(llama_max_devices(), 1024 * 1024*1024);
    std::vector<size_t> fit_params_mmproj = std::vector<size_t>(llama_max_devices(), 0);
    bool fit_params_target_explicit = false;

    enum llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER; // how to split the model across GPUs
    int32_t replicas                 = -1;    // llama-server only: -1 = auto, 0 = off, N >= 1 = exact replica count
    bool split_mode_explicit         = false; // true when --split-mode / LLAMA_ARG_SPLIT_MODE was set
    bool gdn_replay_explicit         = false;
    bool ubatch_size_explicit        = false;
    bool batch_size_explicit         = false;
    bool all_logits_tool             = false; // true for embedding/perplexity/imatrix (requests logits on all batch tokens)
    bool spec_draft_depth_explicit   = false;
    bool spec_draft_window_explicit  = false;
    enum llama_load_mode  load_mode  = LLAMA_LOAD_MODE_AUTO; // how to load the model

    enum llama_lazy_mode lazy_mode = LLAMA_LAZY_MODE_AUTO; // on-demand reading of tensors marked by the arch
    std::string repack_cache; // retain prepared host safetensors only when explicitly requested
    std::string moe_mirror_dir; // optional second-NVMe mirror directory for cold-expert direct-I/O striping


    common_cpu_params cpuparams;
    common_cpu_params cpuparams_batch;

    ggml_backend_sched_eval_callback cb_eval = nullptr;
    void * cb_eval_user_data                 = nullptr;

    ggml_numa_strategy numa = GGML_NUMA_STRATEGY_DISABLED;

    enum llama_rope_scaling_type rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
    enum llama_pooling_type      pooling_type      = LLAMA_POOLING_TYPE_UNSPECIFIED; // pooling type for embeddings
    enum llama_attention_type    attention_type    = LLAMA_ATTENTION_TYPE_UNSPECIFIED; // attention type for embeddings
    enum llama_flash_attn_type   flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_AUTO; // whether to use Flash Attention

    struct common_params_sampling    sampling;
    struct common_params_speculative speculative;
    struct common_params_diffusion   diffusion;

    struct common_params_model model;

    std::set<std::string> model_alias;     // model aliases                                                 // NOLINT
    std::set<std::string> model_tags;      // model tags (informational, not used for routing)              // NOLINT
    std::string hf_token             = ""; // HF token (aka bearer token)                                   // NOLINT
    std::string prompt               = "";                                                                  // NOLINT
    std::string system_prompt        = "";                                                                  // NOLINT
    std::string prompt_file          = ""; // store the external prompt file name                           // NOLINT
    std::string path_prompt_cache    = ""; // path to file for saving/loading prompt eval state             // NOLINT
    std::string input_prefix         = ""; // string to prefix user inputs with                             // NOLINT
    std::string input_suffix         = ""; // string to suffix user inputs with                             // NOLINT
    std::string logits_file          = ""; // file for saving *all* logits                                  // NOLINT
    std::string path_prompts_log_dir = ""; // directory with logged prompts                                 // NOLINT

    // llama-debug specific options
    std::string logits_output_dir = "data"; // directory for saving logits output files                     // NOLINT
    bool        save_logits       = false;  // whether to save logits to files                              // NOLINT
    std::vector<std::string> tensor_filter; // filter tensor names for debug output (regex)                 // NOLINT

    std::vector<std::string> in_files;   // all input files
    std::vector<std::string> antiprompt; // strings upon which more user input is prompted (a.k.a. reverse prompts)
    std::vector<llama_model_kv_override> kv_overrides;
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;

    bool lora_init_without_apply = false; // only load lora to memory, but do not apply it to ctx (user can manually apply lora later using llama_adapter_lora_apply)
    std::vector<common_adapter_lora_info> lora_adapters; // lora adapter path with user defined scale

    std::vector<common_control_vector_load_info> control_vectors; // control vector with user defined scale

    int32_t verbosity                  = 3;  // LOG_LEVEL_INFO
    int32_t control_vector_layer_start = -1; // layer range for control vector
    int32_t control_vector_layer_end   = -1; // layer range for control vector
    enum llama_cvec_mode control_vector_mode = LLAMA_CVEC_MODE_ADD;
    int32_t control_vector_think_start    = -1;    // server: the vector acts inside the thinking block only, behind this many of its tokens (-1 = on every token)
    int32_t control_vector_think_deadline = -1;    // and up to this one (-1 = to the end of the block)
    bool    control_vector_think_all      = false; // also for requests that do not ask for it
    std::string decensor_spec;                  // "", "auto", "pull[:family]", "hf:repo:file", or "<path.gguf>"
    std::string decensor_dir;                   // optional cache directory override for --decensor
    std::string decensor_repo;                  // optional HF repo (owner/repo) for --decensor pull
    float       decensor_strength      = 1.0f;  // linear projection strength for --decensor
    bool        decensor_strength_explicit = false; // --decensor-strength was given, it replaces the default strength of a GLP file
    bool    offline                    = false;

    int32_t ppl_stride      = 0;     // stride for perplexity calculations. If left at 0, the pre-existing approach will be used.
    int32_t ppl_output_type = 0;     // = 0 -> ppl output is as usual, = 1 -> ppl output is num_tokens, ppl, one per line
                                     //                                       (which is more convenient to use for plotting)
                                     //
    bool   hellaswag        = false; // compute HellaSwag score over random tasks from datafile supplied in prompt
    size_t hellaswag_tasks  = 400;   // number of tasks to use when computing the HellaSwag score

    bool   winogrande       = false; // compute Winogrande score over random tasks from datafile supplied in prompt
    size_t winogrande_tasks = 0;     // number of tasks to use when computing the Winogrande score. If 0, all tasks will be computed

    bool   multiple_choice  = false;  // compute TruthfulQA score over random tasks from datafile supplied in prompt
    size_t multiple_choice_tasks = 0; // number of tasks to use when computing the TruthfulQA score. If 0, all tasks will be computed

    bool   kl_divergence    = false; // compute KL divergence

    bool check             = false; // check rather than generate results for llama-results

    bool usage             = false; // print usage
    bool completion        = false; // print source-able completion script
    bool use_color         = false; // use color to distinguish generations and inputs
    bool special           = false; // enable special token output
    bool interactive       = false; // interactive mode
    bool interactive_first = false; // wait for user input immediately
    bool prompt_cache_all  = false; // save user input and generations to prompt cache
    bool prompt_cache_ro   = false; // open the prompt cache read-only and do not update it

    bool escape            = true;  // escape "\n", "\r", "\t", "\'", "\"", and "\\"
    bool multiline_input   = false; // reverse the usage of `\`
    bool simple_io         = false; // improves compatibility with subprocesses and limited consoles
    bool cont_batching     = true;  // insert new sequences for decoding on-the-fly
    bool no_perf           = false; // disable performance metrics
    bool show_timings      = true;  // show timing information on CLI
    bool ctx_shift         = false; // context shift on infinite text generation
    bool swa_full          = false; // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
    bool kv_unified        = false; // enable unified KV cache
    bool kv_unified_set    = false; // --kv-unified or --no-kv-unified was set
    int32_t n_seq_tree     = 0;     // UZU-1T (LLAMA_SPEC_TREE): extra target sequences for tree verify paths (server sets it, 0 = none)

    bool input_prefix_bos  = false; // prefix BOS to user inputs, preceding input_prefix
    bool verbose_prompt    = false; // print prompt tokens before generation
    bool display_prompt    = true;  // print prompt before generation
    bool no_kv_offload     = false; // disable KV offloading
    bool warmup            = true;  // warmup run
    bool warmup_ckpt       = false; // the server: also make the host buffer that its first checkpoint is copied through
    bool check_tensors     = false; // validate tensor data
    bool no_op_offload     = false; // globally disable offload host tensor operations to device
    bool op_offload_explicit = false; // --op-offload / --no-op-offload was explicitly set by user
    bool no_extra_bufts    = false; // disable extra buffer types (used for weight repacking)
    common_moe_cache_params moe_cache;
    int moe_prefetch = 0; // 0 off, -1 auto, 1..3 future layers
    bool no_host           = false; // bypass host buffer allowing extra buffers to be used
    bool load_mtp          = false; // load MTP/NextN layers

    bool single_turn       = false; // single turn chat conversation

    ggml_type cache_type_k = GGML_TYPE_F16; // KV cache data type for the K
    ggml_type cache_type_v = GGML_TYPE_F16; // KV cache data type for the V
    uint32_t kv_stream_arena_mib = 0;        // shared CUDA KV + compute arena, 0 = disabled [EXPERIMENTAL]

    // SJ-KVaRN region-aware cache (-ctk sj_kvarnN -ctv sj_kvarnM): 0 = off; sink/tail positions kept unsealed
    uint32_t sj_kvarn_bits_k = 0;
    uint32_t sj_kvarn_bits_v = 0;
    uint32_t sj_kvarn_tail   = 4096;
    uint32_t sj_kvarn_sink   = 128;
    ggml_type sj_kvarn_staging_type = GGML_TYPE_Q8_0;  // intermediate tail precision; LLAMA_SJKVARN_Q8_STAGING=0 restores legacy tq6_0
    ggml_type sj_kvarn_sink_type = GGML_TYPE_COUNT;    // inherits staging (q8_0); a separate F16 sink with TQ6 staging, --sjkvarn-sink-type f16 or LLAMA_SJKVARN_3TIER=1
    bool      sj_kvarn_sink_type_set = false;          // --sjkvarn-sink-type given explicitly
    bool      sj_kvarn_staging_type_set = false;       // --sjkvarn-staging-type (or --tiered-tq) given explicitly
    bool      sj_kvarn_tail_from_preset = false;       // staging/sink type came from a card preset (not explicit)
    ggml_type sj_kvarn_body_type = GGML_TYPE_F32; // F32 sentinel selects scalar SJ-KVaRN records; I16 = trellis body; COUNT = auto (see llama.h)
    uint32_t sj_kvarn_tail_max = 4864;   // adaptive tail ceiling (4096..4864 by default, matched VRAM to legacy TQ6+8192; 8192 with LLAMA_SJKVARN_3TIER=1); 0 = fixed tail
    bool     sj_kvarn_tail_max_set = false; // --sjkvarn-tail-max given explicitly
    uint32_t sj_kvarn_edge_layers = 0; // tiered body: first/last N cache layers sealed at sj_kvarn_edge_bits_k/v
    uint32_t sj_kvarn_edge_bits_k = 4;
    uint32_t sj_kvarn_edge_bits_v = 4;
    std::string sj_kvarn_transform;  // EXPERIMENTAL WUSH-KV transform file (--sjkvarn-transform)
    uint32_t sj_kvarn_flush_chunk = 0; // groups per decode step while an adaptive-tail flush drains (0 = one flush)
    uint32_t kv_gpu_tokens = 32768; // fork: QSA layers keep this many KV cells on the GPU; 0 = keep all of them there
    bool     kv_gpu_tokens_set = false; // --kv-gpu-tokens given explicitly (KVGPU: else the fit keeps a Qwen4 body on the card when it fits)
    bool     kv_gpu_tokens_explicit = false; // --kv-gpu-tokens / LLAMA_ARG_KV_GPU_TOKENS given explicitly
    int32_t  kv_tier_mode = -1; // --kv-tier auto|on|off (-1 = read LLAMA_KV_TIER env, 0 = auto, 1 = on, 2 = off)
    ggml_type cache_type_s = GGML_TYPE_F32; // recurrent (gated delta-net) state cache data type

    size_t moe_cache_size      = 0;     // GPU cache size in bytes for the MoE experts kept in the CPU, split among the GPUs like the layers
    float  moe_cache_cpu_share = 0.0f;  // share of the MoE cache misses computed on the CPU instead of uploaded

    int32_t     moe_draft_keep = -1; // --spec-moe-keep: MTP draft leaves out non-resident experts at route rank >= N (lossless)
    std::string moe_keep_map;        // --moe-keep-map: LOSSY per-layer expert keep map for the main model (empty = off)

    common_conversation_mode conversation_mode = COMMON_CONVERSATION_MODE_AUTO;

    // multimodal models (see tools/mtmd)
    struct common_params_model mmproj;
    bool mmproj_use_gpu = true;                 // use GPU for multimodal model
    bool mmproj_host_weights = false;           // keep projector weights in pinned host memory, compute on GPU
    ggml_backend_dev_t mmproj_device = nullptr; // GPU device to use for multimodal model
    bool mmproj_device_explicit = false;        // true when -mmdev / --mmproj-device / MTMD_BACKEND_DEVICE was explicitly set
    // Encode images on the GPU even when the projector does not fit alongside
    // the model: hand the LLM's idle compute buffers back for the duration of
    // the encode (llama_sched_release()), run the projector there, then give
    // the memory straight back. Only meaningful with mmproj_use_gpu = false.
    bool mmproj_vram_swap = false;
    // fork (VISROT): the projector stays on the GPU while nothing else wants the memory, the prompt ubatch ladder
    // evicts it when a larger prompt chunk needs the space, and the next image puts it back (one reload). Needs
    // mmproj_use_gpu; counted in the memory fit like an offloaded projector. LLAMA_MMPROJ_ROTATE=0 is the kill switch.
    bool mmproj_rotate = false;
    // [GH172] with mmproj_rotate: evict the projector only when the prompt still to be read is at least this many
    // tokens (0 = always evict, the v0.8.2.3 behaviour). Break-even from the numbers in issue #172 (reporter's RTX 3090 Ti,
    // 27B 24dense): reload 0.6 s, prompt reading 1,585 tok/s at 512 rows vs 1,815 tok/s at 2048 rows, so 2048-row chunks
    // save 1/1585 - 1/1815 = 0.0000799 s per token and pay for the reload at 0.6 / 0.0000799 = ~7,500 tokens, rounded
    // up to 8192. Worst case: it assumes another image follows.
    int32_t mmproj_rotate_min_tokens = 8192;
    // fork (VISDYN): keep the vision projector at 0 MiB GPU VRAM on text turns (weights off-GPU,
    // 0 MiB compute workspace). On image arrival, query exact needed VRAM (weights + exact token-sized
    // workspace), cooperatively borrow temporary VRAM from the LLM if needed without dropping active
    // prompt KV, encode on GPU, and immediately free/return VRAM back to the LLM (or fall back safely
    // to CPU with zero OOM). Default ON for vision-only GPU projectors; --no-mmproj-dynamic or
    // LLAMA_VISION_DYNAMIC=0 forces it off (pins vision in VRAM).
    bool mmproj_dynamic = true;
    // --mmproj-on-demand: 0 B of projector device memory between media turns. With --mmproj-host-weights the
    // weights stay in pinned host RAM and the compute buffers are released after every encode; otherwise the
    // server loads the projector on the GPU only for an encode and frees it right after (VISDYN, never kept)
    bool mmproj_on_demand = false;
    // --mmproj-stream: projector weights stay in pinned host RAM and go through a small staging buffer on the GPU, layer
    // by layer, during each image encode; 0 B between encodes. Replaces mmproj_dynamic, mmproj_rotate and mmproj_on_demand
    bool mmproj_stream = false;
    bool no_mmproj = false;                     // explicitly disable multimodal model
    std::vector<std::string> image;             // path to image file(s) ; TODO: change the name to "media"
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    int mtmd_batch_max_tokens = 1024;
    bool    mmproj_reuse      = true;           // decode a picture that an earlier request had only if it has to be encoded
    int32_t mmproj_cache_mib  = COMMON_MMPROJ_CACHE_AUTO; // host memory for encoder outputs kept between requests, 0 = off

    // for video input
    float       video_fps                   = 4.0f;
    int64_t     video_timestamp_interval_ms = 5000;
    std::string video_ffmpeg_bin_dir        = "";

    // finetune
    struct lr_opt lr;
    enum ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    float val_split = 0.05f; // fraction of the data used for the validation set

    // embedding
    bool embedding         = false; // get only sentence embedding
    int32_t embd_normalize = 2;     // normalisation for embeddings (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)
    std::string embd_out   = "";    // empty = default, "array" = [[],[]...], "json" = openai style, "json+" = same "json" + cosine similarity matrix
    std::string embd_sep   = "\n";  // separator of embeddings
    std::string cls_sep    = "\t";  // separator of classification sequences

    // server params
    int32_t loop_guard_reps     = 100; // 0 disables repetition stopping
    int32_t loop_guard_span     = 400; // stop long stretches with at least four repeats
    int32_t agent_loop_mode     = 0;  // --agent-loop-guard: 0 off, 1 warn, 2 warn + block repeated failing tool calls
    int32_t agent_loop_warn     = 3;  // identical failing tool-call attempts before a warning is appended
    int32_t agent_loop_block    = 5;  // identical failing attempts before a new identical call is blocked
    std::string loop_effort_map;       // --loop-effort-map: optional reasoning_effort -> loop pass count map (e.g. default=1,low=1,medium=2,high=3)
    int32_t port                = 8080;          // server listens on this network port
    bool    reuse_port          = false;         // allow multiple sockets to bind to the same port
    int32_t timeout_read        = 3600;          // http read timeout in seconds
    int32_t timeout_write       = timeout_read;  // http write timeout in seconds
    int32_t sse_ping_interval   = 30;            // SSE ping interval in seconds
    bool    sse_ping_queued     = false;         // start a queued streaming request with SSE pings after one ping interval
    int32_t slot_stall_timeout  = 0;             // report a busy slot with no progress for this many seconds (0 = disabled)
    bool    slot_stall_cancel   = false;         // also fail the stalled request so that its client is released
    int32_t n_threads_http      = -1;    // number of threads to process HTTP requests (TODO: support threadpool)
    int32_t n_cache_reuse       = 0;     // min chunk size to reuse from the cache via KV shifting
    bool    cache_prompt        = true;  // whether to enable prompt caching
    bool    cache_idle_slots    = true;  // save and clear idle slots upon starting a new task
    bool    warm_prefill        = false; // after a chat reply, prefill the next turn's shared prefix in the background (opt-in)
    int32_t n_ctx_checkpoints   = 32;    // max number of context checkpoints per slot
    int32_t kv_unified_per_slot = 0;     // max context per parallel slot; 0 = unset
    std::vector<int32_t> slot_ctx;       // --slot-ctx: reserved context per slot (needs --kv-unified); empty = unset
    int32_t checkpoint_min_step = 8192;  // minimum spacing between context checkpoints
    int32_t cache_ram_mib       = COMMON_CACHE_RAM_AUTO; // auto = sized from host RAM (see common_prompt_cache_ram_auto_mib),
                                                             // -1 = half of the free host memory, 0 = disable, N = N MiB
    bool        cache_disk      = true;  // prompt-cache disk tier (--no-cache-disk turns it off)
    bool        cache_disk_async = true; // background prompt-cache disk writes (--no-cache-disk-async turns it off)
    std::string cache_disk_path;         // disk tier directory (empty = common_prompt_cache_default_dir())
    int32_t cache_disk_mib      = 16384; // disk tier size limit in MiB, -1 = no limit (free-space guard only), 0 = disable
    int32_t cache_disk_max_age_days = 0; // disk tier entries not written or restored for this many days are deleted, 0 = keep
    int32_t cache_disk_min_free_mib = -1; // [#187] free space the disk tier leaves on its filesystem in MiB (-1 = 5% of the filesystem in [8 GiB, 32 GiB])
    float   cache_disk_min_free_pct = -1.0f; // ... or as a percentage of the filesystem (-1 = unset; set by --cache-disk-min-free N%)
    int32_t heat_gate_high   = 0; // [#236] --heat-gate: pause between prompt chunks while the GPU is at or above this temperature (C), 0 = off
    int32_t heat_gate_low    = 0; // [#236] ... until it is at or below this temperature (C)
    int32_t heat_gate_device = 0; // [#236] GPU read by the heat gate: index among the server's GPU devices (CUDA order), matched to NVML by PCI bus id
    int32_t cache_ram_ckpt      = 4;     // RAM tier: newest context checkpoints kept per entry (+ log-spaced older), 0 = all
    int32_t park_mib            = -1;    // [PARK] server slot park pool MiB; -1 = from LLAMA_SERVER_PARK_MIB (default off), replicas get a share
    std::string eval_cache_path;          // --eval-cache DIR: read-mostly folder of pre-built prompt states (empty = off)
    bool        eval_cache_build = false; // --eval-cache-build: requests may add entries to the eval-cache folder
    bool    cache_admission     = false; // --cache-admission: restore a context checkpoint only when pc_admit::check() finds all of its state restorable
    bool    cache_evict_value   = false; // --cache-evict value: evict RAM prompt-cache entries by prompt work saved per resident byte (default lru)
    bool    cache_ram_explicit  = false; // set by --cache-ram, decision models disable the cache otherwise

    // llama-connect params
    bool        server_connect      = false;
    std::string server_connect_code = "";

    std::string public_path   = "";                                                                         // NOLINT
    std::string api_prefix    = "";                                                                         // NOLINT
    std::string chat_template = "";                                                                         // NOLINT
    std::vector<std::string> hostnames = {"127.0.0.1"};
    bool use_jinja = true;                                                                                  // NOLINT

    // server CORS params
    std::string cors_origins = "*";
    std::string cors_methods = "GET, POST, DELETE, OPTIONS";
    std::string cors_headers = "*";
    bool cors_credentials = true;
    bool cors_origins_explicit = false; // for --agent option

    bool enable_chat_template = true;
    bool force_pure_content_parser = false;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    int enable_reasoning = -1; // -1 = auto, 0 = disable, 1 = enable
    bool anthropic_think_on_request = true; // /v1/messages: think only when the request has "thinking" (Anthropic semantics)
    bool prefill_assistant = true; // if true, any trailing assistant message will be prefilled into the response
    int sleep_idle_seconds = -1;   // if >0, server will sleep after this many seconds of idle time
    double keep_warm_seconds = 0.0; // if >0, keep GPU clocks warm for this many seconds after each request (0 = off)

    std::vector<std::string> api_keys;

    std::string ssl_file_key  = "";                                                                         // NOLINT
    std::string ssl_file_cert = "";                                                                         // NOLINT

    std::map<std::string, std::string> default_template_kwargs;
    bool preserve_reasoning_specified = false;

    // CLI params
    std::string server_base; // if set, connect to this server instead of starting a new one

    // UI configs
    bool ui = true;
    bool ui_mcp_proxy = false;
    std::string ui_config_json;

    // "advanced" endpoints are disabled by default for better security
    bool endpoint_slots   = true;
    bool endpoint_props   = false; // only control POST requests, not GET
    bool endpoint_metrics = false;
    bool endpoint_experts = false; // GET /experts: live MoE routing statistics

    // enable built-in tools
    std::vector<std::string> server_tools;
    std::string server_tools_runtime;
    bool server_tools_allow_unauth = false; // allow tools/MCP on a non-loopback address without API key

    // MCP server configs (Cursor-compatible JSON)
    std::string mcp_servers_config;   // path to JSON file with MCP server definitions
    std::string mcp_servers_json;     // inline JSON with MCP server definitions

    // router server configs
    std::string models_dir    = "";     // directory containing models for the router server
    std::string models_preset = "";     // directory containing model presets for the router server
    int models_max = 4;                 // maximum number of models to load simultaneously
    int models_memory_margin = 0;       // MiB of device memory to keep free when loading models (0 = no memory accounting)
    bool models_autoload = true;        // automatically load models when requested via the router server
    std::string models_preset_hf = "";  // show a warning about remote presets on router loaded (if not empty)

    bool log_json = false;

    std::string slot_save_path;
    std::string media_path; // path to directory for loading media files
    bool media_allow_private_urls = false; // allow http(s) media URLs on local or private addresses

    float   slot_prompt_similarity        = 0.1f;
    float   slot_cache_key_similarity     = 0.5f;
    int32_t slot_cache_key_min_prefix     = 32;

    // batched-bench params
    bool is_pp_shared   = false;
    bool is_tg_separate = false;

    std::vector<int32_t> n_pp;
    std::vector<int32_t> n_tg;
    std::vector<int32_t> n_pl;

    // retrieval params
    std::vector<std::string> context_files; // context files to embed

    int32_t chunk_size = 64; // chunk size for context embedding

    std::string chunk_separator = "\n"; // chunk separator for context embedding

    // passkey params
    int32_t n_junk = 250; // number of times to repeat the junk text
    int32_t i_pos  = -1;  // position of the passkey in the junk text

    // imatrix params
    int32_t n_out_freq  = 10; // output the imatrix every n_out_freq iterations
    int32_t n_save_freq =  0; // save the imatrix every n_save_freq iterations
    int32_t i_chunk     =  0; // start processing from this chunk
    int8_t  imat_dat    =  0; // whether the legacy imatrix.dat format should be output (gguf <= 0 < dat)

    bool process_output         = false; // collect data for the output tensor
    bool compute_ppl            = true;  // whether to compute perplexity
    bool show_statistics        = false; // show imatrix statistics per tensor
    bool activation_statistics  = false; // generate data to calculate activation based statistics
    bool parse_special          = false; // whether to parse special tokens during imatrix tokenization

    // cvector-generator params
    int n_pca_batch = 100;
    int n_pca_iterations = 1000;
    dimre_method cvector_dimre_method = DIMRE_METHOD_PCA;
    std::string cvector_positive_file = "tools/cvector-generator/positive.txt";
    std::string cvector_negative_file = "tools/cvector-generator/negative.txt";

    bool spm_infill = false; // suffix/prefix/middle pattern for infill

    // batched-bench params
    bool batched_bench_output_jsonl = false;

    // tokenize params
    bool tokenize_ids        = false; // if true, only print the token IDs
    bool tokenize_stdin      = false; // if true, read the prompt from stdin
    bool tokenize_no_bos     = false; // if true, do not add the BOS token
    bool tokenize_show_count = false; // if true, print the total token count

    // common params
    std::string out_file; // output filename for all example programs
    // optional callback for model loading progress and cancellation:
    // called with a progress value between 0.0 and 1.0.
    // return false from callback to abort model loading or true to continue
    llama_progress_callback load_progress_callback = NULL;
    void *                  load_progress_callback_user_data = NULL;
    bool no_alloc = false; // Don't allocate model buffers

    // TTS params
    std::string tts_lang = "";
    std::string tts_voice = "";
    std::string tts_speaker_file = "";

    bool is_gen_docs = false; // whether we are running inside llama-gen-docs

    static constexpr int32_t n_parallel_auto_slots = 4;

    bool kv_unified_for_auto_slots() const {
        return kv_unified_set ? kv_unified : !slot_ctx.empty() || kv_unified_per_slot > 0;
    }
};

// call once at the start of a program if it uses libcommon
// initializes the logging system and prints info about the build
void common_init();

void common_params_print_info(const common_params & params, bool print_devices = true);
std::string common_params_get_system_info(const common_params & params);

bool parse_cpu_range(const std::string & range, bool(&boolmask)[GGML_MAX_N_THREADS]);
bool parse_cpu_mask(const std::string & mask, bool(&boolmask)[GGML_MAX_N_THREADS]);
void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model = nullptr);
bool set_process_priority(enum ggml_sched_priority prio);

//
// String utils
//

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LLAMA_COMMON_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LLAMA_COMMON_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LLAMA_COMMON_ATTRIBUTE_FORMAT(...)
#endif

LLAMA_COMMON_ATTRIBUTE_FORMAT(1, 2)
std::string string_format(const char * fmt, ...);

std::string string_strip(const std::string & str);
std::string string_get_sortable_timestamp();
std::string string_lcs(std::string_view a, std::string_view b);

std::string string_join(const std::vector<std::string> & values, const std::string & separator);
std::vector<std::string> string_split(const std::string & str, const std::string & delimiter);
std::string string_repeat(const std::string & str, size_t n);

void string_replace_all(std::string & s, const std::string & search, const std::string & replace);

std::string regex_escape(const std::string & s);

template<class T>
static std::vector<T> string_split(const std::string & str, char delim) {
    static_assert(!std::is_same<T, std::string>::value, "Please use the specialized version for std::string");
    std::vector<T> values;
    std::istringstream str_stream(str);
    std::string token;
    while (std::getline(str_stream, token, delim)) {
        T value;
        std::istringstream token_stream(token);
        if (!(token_stream >> value)) {
            throw std::invalid_argument("invalid value: \"" + token + "\"");
        }
        values.push_back(value);
    }
    return values;
}

template<>
inline std::vector<std::string> string_split<std::string>(const std::string & str, char delim)
{
    std::vector<std::string> parts;
    size_t begin_pos = 0;
    size_t delim_pos = str.find(delim);
    while (delim_pos != std::string::npos) {
        std::string part = str.substr(begin_pos, delim_pos - begin_pos);
        parts.emplace_back(part);
        begin_pos = delim_pos + 1;
        delim_pos = str.find(delim, begin_pos);
    }
    parts.emplace_back(str.substr(begin_pos));
    return parts;
}

// remove when moving to c++20
inline bool string_starts_with(std::string_view str, std::string_view prefix) {
    return str.size() >= prefix.size() &&
           str.compare(0, prefix.size(), prefix) == 0;
}

// remove when moving to c++20
inline bool string_starts_with(std::string_view str, char prefix) {
    return !str.empty() && str.front() == prefix;
}

// remove when moving to c++20
inline bool string_ends_with(std::string_view str, std::string_view suffix) {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool string_remove_suffix(std::string & str, std::string_view suffix) {
    if (string_ends_with(str, suffix)) {
        str.resize(str.size() - suffix.size());
        return true;
    }
    return false;
}

inline size_t string_find_partial_stop(std::string_view str, std::string_view stop) {
    if (!str.empty() && !stop.empty()) {
        const size_t max_len = std::min(str.size(), stop.size());
        const char last_char = str.back();
        for (size_t len = max_len; len > 0; --len) {
            if (stop[len - 1] == last_char) {
                if (string_ends_with(str, stop.substr(0, len))) {
                    return str.size() - len;
                }
            }
        }
    }
    return std::string::npos;
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides);
void string_process_escapes(std::string & input);

std::string string_from(bool value);
std::string string_from(const std::vector<int> & values);
std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens);

bool glob_match(const std::string & pattern, const std::string & str);

//
// Unicode utils
//

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str);
#endif

//
// Environment utils
//

// portable environment access, an unset variable reads as an empty string
// and setting an empty value unsets the variable
std::string common_get_env(const std::string & name);
void        common_set_env(const std::string & name, const std::string & value);

// snapshot/restore transient fit and placement environment variables across per-GPU replica loads
struct common_fit_env_snapshot {
    struct entry {
        std::string name;
        bool        was_set = false;
        std::string value;
    };

    std::vector<entry> entries;
    std::string        moe_cache_auto_reserve_g;
    bool               slot_reserve_applied = false;
    // the structural base's early drafter switches: a trial without the drafter unsets them
    std::vector<std::pair<std::string, std::string>> drafter_env;

    void save();
    void restore() const;
};

// probe whether params_in (typically pinned to one GPU with LLAMA_SPLIT_MODE_NONE) fits wholly in VRAM
// without evicting layers/experts to host memory or shrinking context below minimum
bool common_fit_probe_single_gpu_replica(const common_params & params_in);
bool common_mmproj_dynamic_effective(const common_params & params);
// true when --mmproj-on-demand is set and both the projector and the model run on the GPU
bool common_mmproj_on_demand_effective(const common_params & params);
// true when --mmproj-stream is set and the projector runs on the GPU
bool common_mmproj_stream_effective(const common_params & params);

//
// Filesystem utils
//

bool fs_validate_filename(const std::string & filename, bool allow_subdirs = false);
bool fs_is_directory(const std::string & path);

// some old libstdc++ versions don't follow symlinks here, so adding a trailing "/" fixes it: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=101510
inline bool common_create_directories(const std::filesystem::path & path, std::error_code & ec) {
#if defined(__linux__)
    return std::filesystem::create_directories(path / "", ec);
#else
    return std::filesystem::create_directories(path, ec);
#endif
}

std::filesystem::path fs_get_cache_directory();
std::filesystem::path fs_get_cache_file(const std::string & filename);

//
// Prompt-cache defaults (llama-server)
//

// total and available host memory in bytes (MemTotal / MemAvailable on Linux); false if unknown
bool common_host_memory(uint64_t & total, uint64_t & available);

// RAM budget of the prompt cache when --cache-ram is not given, from the host's total memory:
//   < 16 GB -> 2048 MiB, >= 16 -> 4096, >= 32 -> 8192, >= 64 -> 12288, >= 96 -> 16384, >= 128 -> 20480
// A machine sold as N GB reports a little less than N GiB (firmware and iGPU reservations), so a tier is
// reached once total memory is within 10% below its nominal size. The result is clamped to half of the
// available memory. `why` receives a one-line explanation for the log.
int32_t common_prompt_cache_ram_auto_mib(uint64_t total, uint64_t available, std::string & why);

// default disk-tier directory: $XDG_CACHE_HOME/llamampere/prompt-cache, else ~/.cache/llamampere/prompt-cache
// (~/Library/Caches/llamampere/prompt-cache on macOS, %LOCALAPPDATA%\llamampere\prompt-cache on Windows)
std::filesystem::path common_prompt_cache_default_dir();
std::filesystem::path fs_get_config_directory();

void fs_write_atomic(const std::filesystem::path & path, const std::string & data);

//
// TTY utils
//

// Auto-detect if colors can be enabled based on terminal and environment
bool tty_can_use_colors();
bool tty_enable_ansi(); // false when stdout or stderr is a console that cannot render ANSI sequences

// Check if the given file is attached to a terminal
bool common_is_tty(FILE * file);

//
// Model utils
//

struct common_sampler;

// typed decision models, see "<arch>.decision.type" in the model metadata
enum common_decision_type {
    COMMON_DECISION_TYPE_NONE,    // not a decision model
    COMMON_DECISION_TYPE_OPENJEV, // logits of one label token per option, read at the last prompt token
    COMMON_DECISION_TYPE_LEV,     // same as openjev, noul is read from a rating scale
    COMMON_DECISION_TYPE_KEV,     // dot product of the hidden states of the last token and of one end token per option
    COMMON_DECISION_TYPE_NIMBLE,  // same as openjev, the prompt lists all the questions of the request
    COMMON_DECISION_TYPE_LAYA,    // score of one marker token per option, read from the embeddings output
    COMMON_DECISION_TYPE_CLEF,    // all questions in one prompt, score of option i read from the embeddings output at row i
    COMMON_DECISION_TYPE_PPLX_DECIDER, // same as openjev, label codes of 1 or 2 letters
    COMMON_DECISION_TYPE_VLLM_DECISION2, // score of each option read from the embeddings output, the options of a question are marked in the batch
    COMMON_DECISION_TYPE_VLLM_D3, // same as pplx-decider, non-causal attention
    COMMON_DECISION_TYPE_LFM2_D1, // same as openjev, the labels depend on the question type
    COMMON_DECISION_TYPE_LFM2_D1_OMNI, // same as laya, other prompt layout
    COMMON_DECISION_TYPE_GRANITE_SWITCH, // same as openjev, run by the decision aLoRA of granite switch
    COMMON_DECISION_TYPE_H2O_LIGHTNING, // same as openjev, the labels are read after an answer prefill
    COMMON_DECISION_TYPE_MINICPM_OCR_JEV, // one score per class, the pooled embeddings output of the last token
    COMMON_DECISION_TYPE_LFM3_D1,       // same as lfm2-d1, non-causal, label codes A..Z then AA, AB..
    COMMON_DECISION_TYPE_LFM3_D1_OMNI,  // same as lfm3-d1
    COMMON_DECISION_TYPE_CLEF_OMNI,     // same as clef, with audio input and no video input
    COMMON_DECISION_TYPE_NEMOTRON_DECISION, // option logits at the final mask of a bidirectional read
    COMMON_DECISION_TYPE_UNKNOWN, // a decision model of a type that is not supported
};

common_decision_type common_get_decision_type(const struct llama_model * model);

// metadata of a GGUF file, read without loading the model
struct common_gguf_info {
    common_decision_type decision_type       = COMMON_DECISION_TYPE_UNKNOWN; // UNKNOWN if the file is missing, unreadable, or invalid
    uint32_t             n_ctx_train         = 0;                            // 0 if unknown
    uint32_t             head_k              = 0;                            // <arch>.attention.key_length, 0 if unknown
    uint32_t             n_layer             = 0;                            // <arch>.block_count, 0 if unknown
    uint32_t             n_layer_nextn       = 0;                            // <arch>.nextn_predict_layers, 0 if unknown/absent
    uint32_t             n_embd              = 0;                            // <arch>.embedding_length, 0 if unknown
    uint32_t             n_expert            = 0;                            // <arch>.expert_count, 0 for a dense model
    uint32_t             n_swa               = 0;                            // <arch>.attention.sliding_window, 0 without one
    uint32_t             head_v              = 0;                            // <arch>.attention.value_length (defaults to head_k)
    uint32_t             n_head_kv           = 0;                            // <arch>.attention.head_count_kv (scalar or first entry), 0 if unknown
    bool                 sj_global_pair16    = false;                        // standard window, full layers 128-wide heads, even KV count, 16 heads per KV head
    uint32_t             indexer_top_k       = 0;                            // <arch>.attention.indexer.top_k, 0 if unknown/absent
    uint32_t             indexer_n_head      = 0;                            // <arch>.attention.indexer.head_count, 0 if unknown/absent
    uint32_t             hc_streams          = 0;                            // <arch>.hyper_connection.count, 0 if unknown/absent
    uint32_t             n_vocab             = 0;                            // tokenizer.ggml.tokens count, 0 if unknown/absent
    bool                 has_compress_ratios = false;                        // GGUF declares <arch>.attention.compress_ratios
    bool                 has_ssm_state       = false;                        // recurrent state: <arch>.ssm.state_size
    bool                 has_latent          = false;                        // <arch>.moe_latent_size or expert_latent_length
    bool                 has_qsa_clock_pool  = false;                        // any layer uses a 4-cell QSA CLOCK pool (compress_ratio == 4)
    bool                 has_chat_tmpl       = false;                        // has the default tokenizer.chat_template
    bool                 is_enc_dec          = false;                        // encoder-decoder model, it has a decoder start token
    std::string          arch;                                               // general.architecture, empty if unknown
    std::string          family;                                             // architecture whose defaults this file takes (common_arch_family_of_header); == arch for every architecture with a table row
    // from the tensor shapes of this file (first part of a split one), for common_fit_ctx_floor
    bool                 has_expert_tensors  = false;                        // *_exps.* weights, which can stay in host memory
    uint64_t             card_bytes          = 0;                            // all other weights but the input embeddings
    uint64_t             kv_values           = 0;                            // K + V values per token, over the layers that keep every token
};

common_gguf_info common_get_gguf_info(const std::string & fname);

// Why the model in a GGUF file cannot take the SJ-KVaRN 4/4 KV cache, or "" when it can. Read from the metadata only and
// mirrors the checks of llama_init_from_model and llama_model::create_memory: the default must never make a load fail.
std::string common_sjkvarn_unfit_reason(const std::string & fname);
// with that -ngl at least one layer's KV cache is in host memory
bool common_sjkvarn_kv_on_cpu(int32_t n_gpu_layers, uint32_t n_layer);
// GPU memory taken while the model runs that is in no buffer of the fit: kernel code and streams, and the work buffers of a prompt batch
size_t common_fit_work_bytes(uint32_t n_ubatch, uint32_t n_users);
// LLAMA_FIT_KEEP_CTX (0 to 3, see common_init_result): unset = 3, with LLAMA_DEFAULTS=legacy 0
int common_fit_keep_ctx_mode(const char * env, bool defaults_legacy);
// [FIT-ORDER] the context below which the fit moves the cache or layers instead (all users together, a multiple of 256 a user): 32,768 tokens
// or what the model was trained for; the small-card floor where the experts can give way: the model has experts, and what stays on the card
// (the other weights and that many tokens of KV cache, 4/4 or F16) leaves 2 GiB of the smallest GPU in use free. gpu_total_mib: 0 = unknown
uint32_t common_fit_ctx_floor(const common_gguf_info & info, bool kv_4bit, size_t gpu_total_mib, uint32_t n_slots);

// note: defines the model, context, samplers, ets. lifetimes
struct common_init_result {
    common_init_result(common_params & params, bool model_only = false, bool nano_anon_off = false); // nano_anon_off: retry-local (the mmap fallback), never stored in params
    bool nano_anon_no_cache = false; // fork (NANODEF): the Nano model was loaded anonymously but its context has no ONEGRAPH cache: init stopped right after the context, the caller reloads with mmap
    bool decensor_applied = false;
    std::string decensor_id; // resolved decensor map identity and layer range for prompt-cache keys
    std::string cvec_cache_salt; // set when --control-vector applied a GLP file, for prompt-cache keys
    ~common_init_result();

    llama_model * model();
    llama_context * context();

    common_sampler * sampler(llama_seq_id seq_id);
    void reset_samplers();

    std::vector<llama_adapter_lora_ptr> & lora();

    // free the context (and the samplers that may refer to it), so that context() returns nullptr: used when the
    // context was created but cannot run
    void free_context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_init_result_ptr = std::unique_ptr<common_init_result>;

// NOTE (Nano auto default): with the default expert placement a failed LoRA / context / warmup step can return a live result whose model sits in
// anonymous memory and whose context is null (the server rejects that and exits). Consumers that only need the model (metadata, tokenizer, tools
// without a context) must pass model_only = true: it never takes the anonymous load.
common_init_result_ptr common_init_from_params(common_params & params, bool model_only = false);

// SJTAIL: Gemma 4 SJ-KVaRN tail default (q8_0, sink inherits); every path that turns common_params into a context calls it
bool common_sjkvarn_gemma_q8tail(const std::string & model_path); // arch gemma4 and LLAMA_SJKVARN_GEMMA_Q8TAIL not 0/false/off
bool common_sjkvarn_nanbeige_q8ring(const std::string & model_path); // arch nanbeige and LLAMA_SJKVARN_NANBEIGE_Q8RING not 0/false/off
void common_sjkvarn_tail_default_apply(common_params & params);

// Slots a server opens: -np when given, else 1 for every model (Jake 12-24). The old 4 auto slots stay for
// LLAMA_DEFAULTS=legacy, embedding / rerank servers (inputs are encoded side by side), an explicit --kv-unified /
// --slot-ctx / per-slot context request, and Gemma 4 with LLAMA_GEMMA4_ONE_SLOT=0.
int32_t common_server_default_slots(const common_params & params, bool legacy);

struct llama_model_params   common_model_params_to_llama  (      common_params & params);
struct llama_context_params common_context_params_to_llama(const common_params & params);

// MoE cache size after the user's explicit "--moe-cache off" (that was not overridden by a higher-layer size) is applied: SIZE_MAX (= off, no auto-size) when
// user_off is set, else params.moe_cache_size unchanged. Used by every entry that builds a context or a drafter context.
size_t common_moe_cache_effective_size(const common_params & params);
// n_batch the context will get: raised to n_rs_seq + 2 when a drafter keeps recurrent-state snapshots.
// Size output rows (n_outputs_max) from this, not from params.n_batch, or -b 1 caps verify at one row.
int32_t common_context_n_batch(const common_params & params);

bool common_params_should_fit_device_memory(const common_params & params);

// What one memory-fit run gave. A drafter that was switched on by default must never cost any of these (V1 FIT).
struct common_fit_outcome {
    bool     success         = false; // the fit ran and proved its margin
    uint32_t n_ctx           = 0;
    int32_t  n_gpu_layers    = -1;    // -1 = all
    size_t   n_tbo           = 0;     // buffer type overrides (tensors kept off the card)
    uint32_t n_cpu_moe       = 0;     // expert layers kept in host memory by the fit's placement
    int64_t  kv_over         = 0;     // bytes of a full tiered KV cache the card cannot hold, negative: bytes left over (common_fit_moe_placement)
    int64_t  kv_grow         = 0;     // bytes a tiered KV cache still grows by after the start (one GPU)
    int64_t  left            = 0;     // bytes free after the start for the cells of that cache: beyond the margin and the prompt's work memory (one GPU)
    bool     moe             = false; // routed experts: only the GPU layer count may cost the drafter (host experts are normal)
};

// true: nothing left the card against what was asked for. Context counts only when it was asked for (n_ctx_asked > 0); for
// a model with experts only the GPU layers count.
bool common_fit_outcome_clean(const common_fit_outcome & o, uint32_t n_ctx_asked, int32_t ngl_asked, size_t n_tbo_asked);
// true: `a` keeps more on the card than `b` under the same rules (or b failed and a did not)
bool common_fit_outcome_better(const common_fit_outcome & a, const common_fit_outcome & b, uint32_t n_ctx_asked);

// the prompt rows a start without -ub may go up to on a card below the 24 GB class: LLAMA_UB_SMALL_CARD_CEILING (unset or 0 =
// off, -ub stays as it is), never above the model's own ceiling. 0 = nothing to raise
int32_t common_ub_small_card_ceiling(size_t gpu_total_mib, int32_t arch_ceiling);

// [FIT-SLOTS] the largest context (a multiple of align from n_min on, in at most five fits) whose KV cache stays on the card. n_had: the
// context of a fit that lacks over_had > 0 bytes; over(n): bytes the card lacks at n, <= 0: left over, INT64_MAX: no fit. 0 = none
uint32_t common_fit_slots_ctx(uint32_t n_had, int64_t over_had, uint32_t n_min, uint32_t align, const std::function<int64_t(uint32_t)> & over);

// [FIT-CELLS] LLAMA_FIT_CACHE_MARGIN=1: bytes that lack on the card for the newest `cells` cells of the KV cache, beside the margin and
// COMMON_FIT_CELLS_WORK_BYTES of prompt memory (<= 0: left over, INT64_MAX: no fit). A context nobody asked for shrinks until nothing lacks.
static constexpr uint32_t COMMON_FIT_CELLS_ON_CARD    = 102400;
// ... with a sparse attention map: the cells it always keeps on the card, 51,072 beside 8,320 at both ends, up to one 2 MiB page a layer more
static constexpr uint32_t COMMON_FIT_CELLS_ON_CARD_MAP = 67584;
static constexpr uint32_t COMMON_FIT_CELLS_CTX_MAP     = 262144; // and the largest context chosen then on cards up to 12 GB
int64_t common_fit_cells_lack(const common_fit_outcome & o, uint32_t cells);
// ... for a cache that is wholly on the card: only LLAMA_LATE_DRIVER_BYTES beside the margin (its cells and the prompt are in the fit already)
int64_t common_fit_whole_lack(const common_fit_outcome & o);
// ... but not below this: 204,800 tokens on the 8 GB class, 250,112 on 10 and 12 GB, 262,144 above, or what the model was trained for
uint32_t common_fit_cells_ctx_min(size_t gpu_total_mib, uint32_t n_ctx_train, uint32_t align);
// the largest context to look at: with a map on cards up to 12 GB COMMON_FIT_CELLS_CTX_MAP, else the one the fit had
uint32_t common_fit_cells_ctx_most(size_t gpu_total_mib, uint32_t n_had, bool map);
// the context to take instead of n_had: nothing may lack (lack(n) as above), at least n_min, at most n_most. n_had = keep it
uint32_t common_fit_cells_ctx(uint32_t n_had, uint32_t n_min, uint32_t n_most, uint32_t align, const std::function<int64_t(uint32_t)> & lack);

// true when the active GPU set qualifies for the 24 GB-class per-arch auto ub ceiling:
// - single GPU (or -sm none): that card >= 23,552 MiB
// - multi-GPU dense layer-split (n_gpus > 1, LLAMA_SPLIT_MODE_LAYER, is_dense):
//   combined VRAM >= 23,552 MiB (e.g. 2x12 GB = 24,576 MiB, 3x8 GB = 24,576 MiB),
//   or 2+ 12 GB-class cards under headed/capped VRAM (min >= 11,264 MiB and sum >= 22,528 MiB).
bool common_ub_auto_vram_qualifies(
        size_t min_gpu_mib,
        size_t sum_gpu_mib,
        int    n_gpus,
        enum llama_split_mode split_mode,
        bool   is_dense);

// Multi-GPU dense layer-split balancing plan (maximizes worst-case per-GPU remaining headroom
// across transformer layers + output head when -ts is not explicitly set).
struct common_layer_split_plan {
    std::vector<uint32_t> slots_per_gpu;       // sum == n_layer + 1 (last GPU includes the output slot)
    std::vector<uint64_t> est_bytes_per_gpu;   // estimated weights + KV + output bytes per GPU
    int64_t               default_min_free  = 0;
    int64_t               balanced_min_free = 0;
    bool                  improved          = false;
};

common_layer_split_plan common_balance_dense_layer_split(
        const std::vector<uint64_t> & layer_bytes,
        uint64_t                      output_bytes,
        const std::vector<uint64_t> & gpu_free_bytes,
        const std::vector<uint64_t> * gpu_target_bytes = nullptr,
        const std::vector<float>    * baseline_split   = nullptr);

// The steps tried after the draft-window ladder when a defaulted drafter does not fit, in order.
enum common_fit_drafter_rung {
    COMMON_FIT_RUNG_UBATCH, // price the prompt ubatch at 512 rows (only when something is priced above that)
    COMMON_FIT_RUNG_REPLAY, // --gdn-replay: one recurrent state a user instead of one more for every drafted token
    COMMON_FIT_RUNG_DROP,   // drop the defaulted drafter
};
std::vector<common_fit_drafter_rung> common_fit_drafter_rungs(bool ub_over_512, bool replay = false);

enum common_fit_drafter_choice {
    COMMON_FIT_DRAFTER_KEPT,         // fits as it is
    COMMON_FIT_DRAFTER_KEPT_UBATCH,  // fits with the smaller ubatch
    COMMON_FIT_DRAFTER_KEPT_REPLAY,  // fits with --gdn-replay
    COMMON_FIT_DRAFTER_DROPPED,
    COMMON_FIT_DRAFTER_KEPT_NO_GAIN, // does not fit, but dropping it keeps nothing more on the card
};
// Walks the rungs. `fit(rung)` refits from the pre-fit state with that rung applied (DROP keeps the
// smaller ubatch) and returns the outcome. After DROPPED / KEPT_UBATCH / KEPT_REPLAY the last call
// of `fit` is the chosen one; after KEPT_NO_GAIN the caller must redo the first fit.
common_fit_drafter_choice common_fit_drafter_ladder(const common_fit_outcome & first, uint32_t n_ctx_asked,
        int32_t ngl_asked, size_t n_tbo_asked, const std::vector<common_fit_drafter_rung> & rungs,
        const std::function<common_fit_outcome(common_fit_drafter_rung)> & fit);

struct common_vram_headroom_result {
    bool     below_floor = false;
    bool     refuse      = false;
    int32_t  floor_mib   = 0;
    uint64_t free_bytes  = 0;
    uint64_t total_bytes = 0;
};

int32_t common_default_min_free_vram_mib();
// Resolve --min-free-vram-mib / LLAMA_MIN_FREE_VRAM_MIB (-1 = unset, 0 = disabled).
// CLI value (>= 0) strictly overrides env (even if env is invalid). Sets *out_explicit = true
// only when a non-empty CLI or env value was supplied. Throws std::invalid_argument on invalid/overflow.
int32_t common_resolve_min_free_vram_mib(int32_t cli_mib, const char * env_val, bool * out_explicit = nullptr);
common_vram_headroom_result common_eval_vram_headroom(
        uint64_t free_bytes,
        uint64_t total_bytes,
        int32_t  floor_mib,
        bool     defaults_legacy,
        bool     strict_refuse);
std::vector<ggml_backend_dev_t> common_active_gpu_devs(const common_params & params, bool * has_rpc_out = nullptr);

// apply --fit to mparams and cparams, no-op if params.fit_params is false
void common_fit_apply(common_params & params, struct llama_model_params & mparams, struct llama_context_params & cparams,
        bool * verify_compact_fit_safe = nullptr, size_t * verified_free_min_out = nullptr,
        bool * auto_dflash2_fit_ok_out = nullptr, bool * force_moe_arena_off_out = nullptr,
        common_fit_outcome * outcome_out = nullptr,
        // the context at which host memory had no room for the old cells of the KV cache, kept by the caller between the
        // fits of one start: not tried and not said again. Negative = none
        int64_t * no_host_room_ctx = nullptr);

// Generalized QSA CLOCK paged KV capability & auto-sized GPU page cache helpers (LLAMA_KVGPU_AUTO_SIZE=0 disables)
bool     common_gguf_qsa_clock_capable(const common_gguf_info & info);
uint32_t common_qsa_clock_min_cells(uint32_t sink, uint32_t tail, uint32_t tail_max, uint32_t indexer_top_k = 0);
bool     common_kvgpu_auto_size_enabled();
size_t   common_kvgpu_auto_size_margin_bytes(size_t fit_target_bytes, uint32_t n_seq_max = 1, uint32_t n_ctx = 0);
int      common_default_draft_window_cap(int n_parallel, bool small_card);
bool     common_is_small_card_preset_or_gpu(const common_params & params);

struct common_kvgpu_joint_policy {
    size_t base_margin_bytes          = 0; // safety cushion for compute, dynamic ub, and multi-slot runtime headroom
    size_t expert_cache_reserve_bytes = 0; // VRAM reserved for GPU expert cache before growing GPU KV page cache
    size_t total_min_free_bytes       = 0; // saturating base_margin_bytes + expert_cache_reserve_bytes
    bool   allow_full_gpu_kv          = true;
    bool   allow_auto_grow            = true;
};

common_kvgpu_joint_policy common_kvgpu_compute_joint_policy(
        size_t   fit_target_bytes,
        uint32_t n_seq_max,
        size_t   host_expert_bytes,
        bool     moe_cache_enabled,
        size_t   moe_cache_explicit_bytes,
        bool     moe_arena_active,
        uint32_t n_ctx = 0);

uint32_t common_kvgpu_auto_size_search(
        uint32_t kvgpu_min,
        uint32_t max_ctx,
        size_t   min_free_bytes,
        bool     auto_size_enabled,
        const std::function<bool(uint32_t kv_tokens, size_t & out_free_bytes)> & probe,
        size_t   free_at_min = 0);

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams);

// clear LoRA adapters from context, then apply new list of adapters
void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora);

// model endpoint from env
std::string common_get_model_endpoint();

// for testing purposes
char * common_get_model_or_exit(int, char*[]);

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params);

// apply the MTP drafter attention-window options (--spec-draft-window, --spec-draft-window-sink)
// to the llama_context_params of an MTP draft context; no-op when they are off
void common_speculative_mtp_cparams(const common_params & params, llama_context_params & cparams);
// [LAYERDRAFT] a separate-file MTP drafter under multi-device -sm layer is loaded on the device of the target's last layer
// (no --device-draft, LLAMA_MTP_DRAFT_PIN != 0); _fit points the fit's drafter params at that device (devs/split own the arrays)
bool common_speculative_mtp_pin_wanted(const common_params & params);
void common_speculative_mtp_pin_fit(const common_params & params, llama_model_params & mparams,
                                    std::vector<ggml_backend_dev_t> & devs, std::vector<float> & split);

// fork (DRAFTCAP): apply the default cap window of an MTP head shipped as a draft file (params.speculative.draft.file_mtp_window)
void common_speculative_mtp_file_cparams(const common_params & params, llama_context_params & cparams);
// fork (DSPARKWIN): apply --spec-dspark-window / --spec-dspark-window-sink to the llama_context_params of a DSpark
// draft context (the ring replaces the drafter's full-context full-attention KV); no-op when off
void common_speculative_dspark_cparams(const common_params & params, llama_context_params & cparams);

struct common_threadpools {
    common_threadpools() = default;
    ~common_threadpools();

    common_threadpools(const common_threadpools &) = delete;
    common_threadpools & operator=(const common_threadpools &) = delete;

    void init(llama_context * ctx, const common_params & params);

private:
    ggml_threadpool * threadpool       = nullptr;
    ggml_threadpool * threadpool_batch = nullptr;

    decltype(ggml_threadpool_free) * free_fn = nullptr;
};

//
// Context utils
//

enum common_context_seq_rm_type {
    COMMON_CONTEXT_SEQ_RM_TYPE_NO           = 0, // seq_rm not supported (e.g. no memory module)
    COMMON_CONTEXT_SEQ_RM_TYPE_PART         = 1, // can seq_rm partial sequences
    COMMON_CONTEXT_SEQ_RM_TYPE_FULL         = 2, // can seq_rm full sequences only
    COMMON_CONTEXT_SEQ_RM_TYPE_RS = 3, // can seq_rm partial sequences, bounded by n_rs_seq
};

// check if the llama_context can remove sequences
// note: clears the memory of the context
common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx);

struct common_memory {
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    void init(llama_context * ctx_tgt, llama_context * ctx_dft = nullptr);

    // aborts execution on failure
    void seq_rm (llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const;
    void seq_cp (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const;

    // like seq_rm, but returns false instead of aborting; *who names the context that refused ("target" or "draft")
    bool try_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1, const char ** who = nullptr) const;
};

//
// Batch utils
//

// wrapper around llama_batch_ext that provide getter functions for downstream code
// entries can exceed n_batch, use get_sub_batch() to decode them in chunks
struct common_batch {
    struct token {
        llama_token  id;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        llama_seq_id seq_id; // the first sequence id, see add_seq()
        bool         output;
        llama_embd   embd; // non-owning view of the data passed to add_embd()/set_embd(), data == NULL if none
        llama_embd   state; // non-owning view of the data passed to set_embd_state(), data == NULL if none
        std::vector<llama_seq_id> seq_ids_extra; // see add_seq()
        int32_t      decision_order = 0; // see llama_batch_ext_set_decision_order()
        int32_t      embd_row = -1; // see add_embd_row(), -1 if none
        int32_t      state_row = -1; // see set_embd_state_row(), -1 if none
    };

    std::vector<token> tokens; // mirror of the entries, tokens[i] describes batch index i
    llama_batch_ext_ptr batch;

    int32_t n_pos = 1; // positions per embedding entry, GGML_MROPE_SECTIONS for MROPE/IMROPE

    common_batch() = default;
    common_batch(struct llama_context * ctx);

    llama_batch_ext * get() { return get_sub_batch(0, size()); }

    // render entries [off, off + n) into batch, the result is overwritten by the next call
    llama_batch_ext * get_sub_batch(int32_t off, int32_t n);

    // content type of the batch, all entries carry the same combination
    bool has_token() const { return !tokens.empty() && tokens[0].id != LLAMA_TOKEN_NULL; }
    bool has_embd () const { return !tokens.empty() && tokens[0].embd.data != nullptr; }

    void clear();

    // returns the batch index
    int32_t add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output);

    // same, with the entry shared by all seq_ids (must not be empty)
    int32_t add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output);

    // add the entry at idx to another sequence, tokens[idx].seq_id keeps the first one
    bool add_seq(int32_t idx, llama_seq_id seq_id);

    bool set_output(int32_t idx, bool value);

    // attach a token embedding to the entry at idx, can only be set once per entry
    bool set_embd(int32_t idx, llama_embd embd);

    // attach a state embedding (e.g. the target hidden state for MTP) to the entry at idx, can only be set once per entry
    bool set_embd_state(int32_t idx, llama_embd state);

    // the state of entry idx is row `row` of the h_nextn device buffer of the state source context, see llama_set_ctx_state_src()
    bool set_embd_state_row(int32_t idx, int32_t row);

    // add an embedding-only entry (no token id)
    // pos points to n_pos positions
    int32_t add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output);

    // add an entry whose embedding is row `row` of the layer input device buffer of the context's ctx_other
    // pos points to n_pos positions
    int32_t add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output);

    int32_t size() const { return (int32_t) tokens.size(); }
};

// create a single-sequence batch from a list of tokens
// positions continue from the memory, last token always have output_logits set to true
common_batch common_batch_get_one(struct llama_context * ctx, const llama_token * tokens, int32_t n_tokens);
common_batch common_batch_get_one(struct llama_context * ctx, const llama_tokens & tokens);

// flat llama_batch helpers, still used by the drafter implementations in speculative.cpp
// (their draft-context batches stay on llama_batch + llama_decode)
void common_batch_clear(struct llama_batch & batch);

void common_batch_add(
                 struct llama_batch & batch,
                        llama_token   id,
                          llama_pos   pos,
    const std::vector<llama_seq_id> & seq_ids,
                               bool   logits);

// decodes a single batch of tokens for a prompt and manages session tokens
//
// Note: We save state before the last token so that we can replay it to ensure
// compatibility with all memory types. Recurrent/hybrid models cannot remove
// tokens from memory, so this approach works across all model architectures.
bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state);

// replays the last token after loading state to regenerate logits
// used after loading session state to ensure the sampling context has valid logits
bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos);

//
// Vocab utils
//

// tokenizes a string into a vector of tokens
// should work similar to Python's `tokenizer.encode`
std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special = false);

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special = false);

// tokenizes a token into a piece, optionally renders special/control tokens
// should work similar to Python's `tokenizer.id_to_piece`
std::string common_token_to_piece(
        const struct llama_context * ctx,
                       llama_token   token,
                       bool          special = true);

std::string common_token_to_piece(
          const struct llama_vocab * vocab,
                       llama_token   token,
                       bool          special = true);

// detokenizes a vector of tokens into a string
// should work similar to Python's `tokenizer.decode`
// optionally renders special/control tokens
std::string common_detokenize(
            const struct llama_context * ctx,
        const std::vector<llama_token> & tokens,
                                  bool   special = true);

std::string common_detokenize(
              const struct llama_vocab * vocab,
        const std::vector<llama_token> & tokens,
                                  bool   special = true);

//
// Embedding utils
//

// TODO: replace embd_norm with an enum
void common_embd_normalize(const float * inp, float * out, int n, int embd_norm);

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n);

//
// Control vector utils
//

struct common_control_vector_data {
    int n_embd;
    int n_dir = 1;
    float scale = 1.0f;

    // stores data for layers [1, n_layer] where n_layer = data.size() / (n_embd * n_dir)
    std::vector<float> data;
};

struct common_control_vector_load_info {
    float strength;

    std::string fname;

    bool scale_explicit = false; // strength was given by the user, it replaces the default strength of a GLP file
};

// Load control vectors. In ADD mode, scales each by strength and adds them together.
// In PROJECT / PROJECT_POS mode, accepts 1D [n_embd] or 2D [n_embd, k] direction bases
// and concatenates multiple files as basis columns per layer (scaled linearly by scale).
// Direction layer indices must be in [1, n_layer].
// On error, returns {-1, ...}
common_control_vector_data common_control_vector_load(
        const std::vector<common_control_vector_load_info> & load_infos,
        int32_t n_layer,
        enum llama_cvec_mode mode = LLAMA_CVEC_MODE_ADD);

//
// Split utils
//

namespace {

const char * const LLM_KV_SPLIT_NO            = "split.no";
const char * const LLM_KV_SPLIT_COUNT         = "split.count";
const char * const LLM_KV_SPLIT_TENSORS_COUNT = "split.tensors.count";

}

//
// FFN offload utils
//

// Keep _exps_hot. unmatched so always-resident GPU hot banks ([MOE-BANK] and [B2] hot buckets) stay on GPU
// while monolithic _exps. and [B2] _exps_cold. tensors offload to CPU / [MOE-CACHE].
// Experts in tiers (_exps_b0. to _exps_b7.) leave a layer together, like monolithic ones.
const char * const LLM_FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps(_cold|_b[0-7])?\\.";

const char * const LLM_FFN_DENSE_REGEX = "\\.ffn_(up|down|gate)\\.";

inline std::string llm_ffn_block_regex(int idx, const char * ffn_regex) {
    return string_format("blk\\.%d%s", idx, ffn_regex);
}

inline llama_model_tensor_buft_override llm_ffn_exps_cpu_override() {
    return { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() };
}

inline void llm_add_n_cpu_ffn_overrides(int n, const char * ffn_regex, std::vector<llama_model_tensor_buft_override> & overrides) {
    // keep strings alive and avoid leaking memory by storing them in a static list
    static std::list<std::string> buft_override_strings;
    for (int i = 0; i < n; ++i) {
        buft_override_strings.push_back(llm_ffn_block_regex(i, ffn_regex));
        overrides.push_back({buft_override_strings.back().c_str(), ggml_backend_cpu_buffer_type()});
    }
}

//
// training utils
//

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride);

// "adamw" or "sgd" (case insensitive)
enum ggml_opt_optimizer_type common_opt_get_optimizer(const char *);

//
// prompt utils
//

// leave default-inserted elements uninitialized; callers must fill them before use
template <typename T>
struct common_no_init_allocator : std::allocator<T> {
    template <typename U> struct rebind { using other = common_no_init_allocator<U>; };

    common_no_init_allocator() = default;
    template <typename U> common_no_init_allocator(const common_no_init_allocator<U> &) {}

    template <typename U> void construct(U * p) { ::new ((void *) p) U; }

#if defined(__APPLE__)
    // libmalloc can keep freed pages in the process footprint, munmap returns them at once
    T * allocate(size_t n) {
        void * p = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        return (T *) p;
    }

    void deallocate(T * p, size_t n) {
        munmap(p, n * sizeof(T));
    }
#endif
};

// sequence state data, filled by llama_state_seq_get_data_ext()
using common_state_data = std::vector<uint8_t, common_no_init_allocator<uint8_t>>;

// fork CKPTFAST: resize a host byte buffer like std::vector::resize. When it has to grow a buffer of 32 MiB or more, the
// new storage asks for transparent huge pages before its first touch. For a 205 MiB checkpoint buffer (12 runs on a
// loaded host) the first touch took 39-57 ms with 4 KiB pages and 12-25 ms with huge pages, and pinning it for the D2H
// copy (cudaHostRegister) 10-21 ms vs 2.4-9 ms. cap > n reserves headroom (untouched).
// Opt-in (port, default off): LLAMA_HOST_HUGEPAGES=1; unset or 0 = plain resize (reserve cap, then resize).
void common_buf_resize(std::vector<uint8_t> & buf, size_t n, size_t cap = 0);

// [CKPT_LAND] LLAMA_CKPT_LAND, bits: 1 = a helper thread fills a checkpoint and the reply does not wait for it, 2 = a spare
// buffer is judged by its capacity, a fresh one gets room to grow, and big buffers are freed off the main thread
int  common_ckpt_land();
// is a used buffer of that capacity right for a checkpoint of n bytes: no growth, at most 1/8 waste
bool common_ckpt_spare_fits(const std::vector<uint8_t> & spare, size_t n);
void common_buf_free(std::vector<uint8_t> && buf);

// Snapshots share their bytes until a writer replaces them. Readers must use
// read() so inspecting a checkpoint never detaches it from its siblings.
class common_checkpoint_blob {
    // [CKPT_LAND] a helper thread may still be filling the bytes (LLAMA_STATE_SEQ_FLAGS_LAND): whoever reads, changes or frees
    // them waits for it, whoever asks for their size does not
    struct body {
        std::vector<uint8_t> bytes;
        mutable std::atomic<uint64_t> landing { 0 };

        void wait() const {
            if (const uint64_t l = landing.load()) {
                llama_state_seq_landing_wait(l);
                landing.store(0);
            }
        }
        ~body() { wait(); }
    };
    std::shared_ptr<body> bytes;

    const std::vector<uint8_t> & peek() const {
        static const std::vector<uint8_t> empty;
        return bytes ? bytes->bytes : empty;
    }

public:
    const std::vector<uint8_t> & read() const {
        if (bytes) {
            bytes->wait();
        }
        return peek();
    }

    std::vector<uint8_t> & overwrite() {
        if (!bytes || !bytes.unique()) {
            bytes = std::make_shared<body>();
        }
        bytes->wait();
        return bytes->bytes;
    }

    // the bytes of overwrite() are on their way: llama_state_seq_landing()
    void set_landing(uint64_t landing) { bytes->landing.store(landing); }

    std::vector<uint8_t> take_unique() {
        if (!bytes || !bytes.unique()) {
            return {};
        }
        auto result = std::move(overwrite());
        bytes.reset();
        return result;
    }

    void clear() {
        if (bytes && bytes.unique()) {
            overwrite().clear();
        } else {
            bytes.reset();
        }
    }
    size_t size() const { return peek().size(); }
    size_t capacity() const { return peek().capacity(); }
    bool empty() const { return peek().empty(); }
    const uint8_t * data() const { return read().data(); }

    void assign(size_t count, uint8_t value) { overwrite().assign(count, value); }
    void reserve(size_t count) {
        if (capacity() < count) {
            if (bytes && !bytes.unique()) {
                auto own = std::make_shared<body>();
                own->bytes = read();
                bytes = std::move(own);
            }
            overwrite().reserve(count);
        }
    }

    common_checkpoint_blob & operator=(std::vector<uint8_t> value) {
        overwrite() = std::move(value);
        return *this;
    }

    bool operator==(const common_checkpoint_blob & other) const {
        return bytes == other.bytes || read() == other.read();
    }
    bool operator!=(const common_checkpoint_blob & other) const { return !(*this == other); }
};

// [SJLAZY] open rows of an SJ-KVaRN cache that its ring no longer holds (see llama_sj_kvarn_rows_get): shared by all
// checkpoints that need them
struct common_sj_rows {
    int32_t from = 0; // cells [from, to)
    int32_t to   = 0;
    std::vector<uint8_t> data;
};

struct common_prompt_checkpoint {
    int64_t n_tokens;

    // (optional) id of the task that created the checkpoint
    int id_task = -1;

    // [CKPTDYN] made at a message boundary (LLAMA_SERVER_CKPT_BRANCH / LLAMA_CKPT_MSG): eviction and RAM thinning keep these first
    bool branch = false;

    // [CKMSG] pinned checkpoint (end of first system message, LLAMA_CKPT_MSG): kept by eviction and RAM thinning
    bool pinned = false;

    // [FUREUSE] reply-start checkpoint of a request that ended with a user message (LLAMA_CKPT_FUREUSE=1): a later
    // request whose template drops that turn's reasoning resumes here; kept by eviction like pinned (last few only)
    bool turn_pin = false;

    llama_pos pos_min;
    llama_pos pos_max;

    common_checkpoint_blob data_tgt;
    common_checkpoint_blob data_dft;

    // [SJLAZY] sj_lo >= 0: data_tgt lacks the open rows of the SJ-KVaRN cache, cells [sj_lo, sj_hi): those below sj_next are in
    // sj_rows (ascending), the others still in the ring of the slot that made the checkpoint, while its life is sj_life
    int32_t  sj_lo   = -1;
    int32_t  sj_hi   = -1;
    int32_t  sj_next = -1;
    uint64_t sj_life = 0;
    std::vector<std::shared_ptr<const common_sj_rows>> sj_rows;

    // data_tgt as saved with its rows, for a file; empty if some are still in the ring
    common_checkpoint_blob tgt_joined() const;
    size_t tgt_joined_size() const;

    // (optional) speculative-decoding implementation state stashed with the checkpoint
    // (e.g. eagle3's deferred-boundary g_embd row)
    std::vector<uint8_t> data_spec;

    size_t size() const; // shared rows count by their share

    bool empty() const;
    void clear();

    void update_pos(
            int64_t n_tokens,
            llama_pos pos_min,
            llama_pos pos_max);

    // spare: an optional buffer of an erased checkpoint; when it fits, it takes the place of a fresh allocation
    // (a fresh 150 MiB buffer costs ~60 ms of page faults and zero fill before the copy even starts)
    void update_tgt(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags,
            std::vector<uint8_t> * spare = nullptr);

    void update_dft(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags);

    // return false if the state could not be restored
    bool load_tgt(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags) const;

    bool load_dft(
            llama_context * ctx,
            llama_seq_id seq_id,
            llama_state_seq_flags flags) const;

    void clear_tgt();
    void clear_dft();
};
