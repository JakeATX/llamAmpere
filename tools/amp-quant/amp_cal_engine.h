#pragma once

#include "amp_cal_format.h"
#include "amp_default_calib.h"
#include "amp_depth_sched.h"

#include "llama.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace amp {

struct AmpModelSource {
    std::vector<std::string>        split_paths;
    std::vector<std::string>        base_split_paths;    // Primary/split student/base GGUF files (excludes external --ple)
    std::unordered_set<std::string> tensor_names;
    std::unordered_set<std::string> ple_exclusive_names; // Tensors only present in external --ple GGUF (read-only)
    uint64_t                        total_size_bytes = 0;
};

// Inspect a primary GGUF path, any split shards (`split.count > 1`), and optional external PLE GGUF.
// When `skip_ple_if_present_in_base` is true, appends `ple_path` only if its tensors are absent from base splits.
bool amp_inspect_model_sources(
        const std::string & model_path,
        const std::string & ple_path,
        AmpModelSource & out,
        std::string * err = nullptr,
        bool skip_ple_if_present_in_base = false);

// A .ampcal built from one precision of a model (e.g. Q8_0) is valid for encoding another precision of the same model
// (e.g. exact BF16 weights): the file fingerprint differs by construction. Accepts only when the architecture and layer
// count match, every tensor in the cal topology exists in the target with identical shape, and wherever the tensor type
// differs the TARGET is exact (F32/F16/BF16). Anything else (different shapes, missing tensors, target quantized while the
// cal type differs) is a real mismatch and is rejected with a reason in *err. *note describes the accepted precision change.
bool amp_cal_accepts_cross_precision(
        const AmpCalMetadata & meta,
        const std::string & model_path,
        const std::string & ple_path,
        std::string * note,
        std::string * err);

llama_model * amp_load_model_with_sources(
        const AmpModelSource & src,
        const llama_model_params & mparams);

using AmpProgressCb = std::function<void(const std::string & stage, double fraction, const std::string & detail)>;

enum AmpProbeMetric : uint32_t {
    AMP_PROBE_KLD         = 0, // Default: exact full-vocabulary KLD
    AMP_PROBE_EAR50       = 1, // Variance-additive (1 - EAR@50)^2 over reference top-50
    AMP_PROBE_EAR100      = 2, // Variance-additive (1 - EAR@100)^2 over reference top-100
    AMP_PROBE_SAMPLER_EAR = 3, // Variance-additive (1 - EAR_sampler)^2 with independent runtime sampler
    AMP_PROBE_KL_P999     = 4, // Smooth tail-lumped KL over teacher top tokens covering 99.9% probability mass
};

// Confidence-gated top-K rival margin weighting for flip-aware calibration and smooth Q_flip probes.
// For rival v with teacher margin m_v = z_1 - z_v > 0 and noise scale sigma0 > 0:
//   a_v = c(p1) * (m_v / sigma0^3) * f_nu(m_v / sigma0)
// where c(p1) = smoothstep(p_lo, p_hi, p1) and f_nu is the Student-t density (Gaussian limit for nu >= 1e5).
// Stage-0 empirical defaults: sigma0=0.65, nu=3.5.
struct AmpMarginGate {
    double   sigma0     = 0.65; // Margin noise scale (nats)
    double   nu         = 3.5;  // Student-t degrees of freedom (>= 1e5 selects Gaussian)
    double   p_lo       = 0.80; // Smoothstep lower confidence ramp
    double   p_hi       = 0.90; // Smoothstep upper confidence ramp
    int32_t  top_k      = 8;    // Number of top rivals (clamped to [1, 16])
    double   m_cut_mult = 0.0;  // Optional hard cutoff m > m_cut_mult * sigma0 (0 = disabled)
};

static constexpr int32_t AMP_MARGIN_GATE_MAX_K = 16;

struct AmpCalOptions {
    std::string model_path;
    std::string ple_path;               // Optional external PLE/shard GGUF loaded via llama_model_load_from_splits
    std::string out_path;
    std::string reuse_hess_path;        // Optional existing .ampcal: skip Pass 1 and reuse exact Hessians/topology, re-running Pass 2 probe only!
    std::string calib_text_path;        // Empty -> use built-in 40/25/20/15 + 10% @ 100K multi-domain corpus
    std::string probe_text_path;        // Optional dedicated multi-domain text file for Pass-2 sensitivity probe
    int32_t     cal_layer_min   = -1;   // >=0: accumulate only layers [cal_layer_min, cal_layer_max] (+ non-layer tensors when cal_layer_min == 0)
    int32_t     cal_layer_max   = -1;
    int64_t     n_tokens        = 1048576; // Default 1M tokens (40/25/20/15 mix + 10% @ 100K depth)
    int32_t     chunk_size      = 4096;    // Dynamic ub ceiling (auto-steps 4096 -> 2048 -> 1024 -> 512)
    int32_t     n_gpu_layers    = -1;      // -1 = auto-fit leaving safe VRAM headroom
    bool        cpu_moe         = false;   // --cpu-moe: routed expert tensors stay in host memory, everything else offloaded (-ngl 99 unless given)
    double      vram_budget_gib = 0.0;     // >0 = cap usable VRAM per GPU during auto-ngl
    int32_t     n_threads       = 0;       // 0 = auto CPU threads
    bool        cpu_only        = false;   // Force pure CPU (zero CUDA init)
    bool        compact_cal     = false;   // Store diagonal-only Hessians (tiny disk footprint)
    bool        moe_pool_aligned = true;   // Default ON: layer-pool aligned MoE input Hessians (ffn_up/ffn_gate -> MOE_SHARED_PLUS_DIAG) while keeping private ffn_down_exps separate (DIAG_ONLY); disable via --no-moe-pool-aligned
    int64_t     max_full_k      = 32768;   // Max K for dense full H (above falls back to diag)
    int64_t     moe_small_k_cap = 1024;    // Max K for per-expert full H in MoE MUL_MAT_ID
    double      max_acc_ram_gib = 0.0;     // Host RAM budget for Pass 1 accumulators (0 = auto 60% avail RAM, [4, 96] GiB)
    bool        legacy_mix      = false;   // True -> legacy 25/25/25/25 short-chunk calibration control
    double      deep_frac       = 0.10;    // Share of tokens run at genuine continuous deep context (default 10%)
    int32_t     deep_ctx_len    = 100000;  // Target continuous deep-context depth (clamped to n_ctx_train)
    bool        self_gen            = false;   // Generate on-policy tokens directly from target model and blend in
    int64_t     self_gen_tokens     = 8192;    // On-policy tokens to self-generate when self_gen == true
    std::string self_gen_out_path;             // Optional cache file for self-generated text
    bool        self_gen_allow_reuse = true;   // Allow reusing existing self_gen_out_path cache when >= self_gen_tokens
    bool           run_probe       = true;    // Run fast forward-only single-tensor sensitivity probe
    AmpProbeMetric probe_metric    = AMP_PROBE_KLD; // Default OFF for EAR: exact full-vocab KLD
    int32_t        sampler_top_k   = 20;      // Runtime sampler top_k for AMP_PROBE_SAMPLER_EAR
    double         sampler_temp    = 1.0;     // Runtime sampler temperature for AMP_PROBE_SAMPLER_EAR
    double         sampler_top_p   = 0.95;    // Runtime sampler top_p for AMP_PROBE_SAMPLER_EAR
    double         sampler_min_p   = 0.0;     // Runtime sampler min_p for AMP_PROBE_SAMPLER_EAR
    int64_t        probe_tokens    = 4096;    // Probe sequence tokens (e.g. 16 x 256 across domains)
    int32_t     probe_chunk     = 256;     // Tokens per probe chunk
    int32_t     probe_long_ctx  = 2048;    // Continuous probe window from a single document
    double      probe_long_frac = 0.25;    // Share of scored positions drawn from the long window (default 0.25; 0 = off)
    int32_t     probe_stride    = 4;       // Score every N-th position in probe
    int64_t     probe_max_positions = 512; // Max scored probe positions (default 512; liftable up to RAM budget)
    double      probe_rel_mse   = 0.015;   // Reference noise level (~3.5-bit) for sensitivity probe
    double      probe_diff_mult = 10.0;    // > 1: differenced probe (default 10.0; 0 = off). Each tensor is probed at probe_rel_mse and at mult x probe_rel_mse
                                           // (same noise direction) and the recorded delta is the slope times probe_rel_mse. This cancels
                                           // the KLD floor that rounding in the forward pass adds to any perturbation (activations rounded
                                           // to bf16/q8 for the matmul, quantized KV): that floor is the same at both strengths.
    int32_t     probe_max_count = 0;       // 0 = probe all eligible tensors; >0 = stride/stratified sample
    bool        probe_stratified = false;  // Stratified panel across depth bands x projection roles (up/gate/down/attn/router/shared/ssm/output)
    int32_t     probe_bands      = 4;      // Number of depth bands for --probe-stratified (default 4)
    double      structural_token_weight = 1.0; // >1.0 (e.g. 4.0): boost Hessian & probe weight on tool/JSON/code/<think> tokens
    double      high_entropy_weight     = 1.0; // >1.0 (e.g. 3.0): boost probe weight on high-entropy branching tokens
    double      high_entropy_nats       = 1.5; // Baseline teacher entropy threshold (nats) for high_entropy_weight
    bool        probe_raw_mean          = false; // Default false: 99th-percentile Winsorized weighted mean in Pass-2 probe; true: untrimmed raw weighted mean
    bool          compute_q_flip        = false; // Default OFF: compute smooth quadratic Q_flip per probe tensor and save to probe journal
    AmpMarginGate flip_margin_gate;              // Margin gate used when compute_q_flip == true
    bool        allow_degraded_cal = false; // --allow-degraded-cal: accept repeated corpus text, a missing deep-context slice or short self-gen (loud line)
    bool        cal_all_outputs = false;   // request an output row for every calibration token (default: only for archs whose last FFN is cropped to output rows, e.g. qwen4exp)
    bool        allow_incomplete_routed_cal = false; // --allow-incomplete-routed-cal: write the .ampcal even if routed layers lack groups / route mass / gate mass (loud line)
    // Checkpointing . Pass 1 state goes to
    // <out>.ckpt (atomic: tmp + rename, previous one kept until the new one is whole). A compatible <out>.ckpt found at start is resumed.
    bool        ckpt_enable       = true;    // --no-ckpt = false
    int64_t     ckpt_every_tokens = 0;       // 0 = off by default (only active when explicitly set via --ckpt-every-tokens)
    double      ckpt_every_sec    = 1800.0;  // default wall-clock interval (30 min; 0 = off)
    bool        ckpt_every_sec_explicit = false; // true when --ckpt-every-min was explicitly specified on CLI
    bool        ckpt_auto_resume  = true;    // false (quantizer --no-resume): never pick up an existing <out>.ckpt on its own; it is moved to <out>.ckpt.prev
    bool        source_degraded   = false;   // --source-degraded: treat the --reuse-hess source as degraded although its header lacks the flag (legacy files); the result is flagged
    bool        require_deep      = false;   // --require-deep: the deep-context slice must be allocated and reach >= half of --deep-ctx; --allow-degraded-cal does NOT waive it
    bool        ckpt_keep         = false;   // --keep-ckpt: keep <out>.ckpt after the final .ampcal is written (verify the output first, delete by hand)
    bool        legacy_resources  = false;   // --legacy-resources: pre-checkpoint resource policy (threads = hw/2, no VRAM rebalance, loader's own device split, internal ub ladder untouched)
    bool        ckpt_strict       = false;   // --ckpt-strict: stop safely (error, last checkpoint kept) when a checkpoint cannot be written, instead of carrying on without
    std::string resume_path;                 // --resume <file.ckpt>: explicit checkpoint (must exist and match model/corpus/options)
    // Layer-by-layer streaming GPU calibration (--stream-layers):
    // Runs Pass 0 (embeddings) once, then streams every chunk through one layer at a time with only that layer's
    // weights and KV slice on GPU, writing atomic per-layer checkpoints to <out>.layerckpt/.
    bool        stream_layers     = false;   // --stream-layers
    std::string stream_cache_dir;            // --stream-cache-dir <dir> (default: <out>.streamcache)
    std::string stream_dtype      = "f32";   // --stream-dtype f32|fp16|bf16 (default: f32 for exact parity)
    int32_t     stream_test_stop_after_layer = -1; // internal unit-test hook: stop cleanly after writing layer L checkpoint
    // HESSDOWN: targeted pass. Non-empty = accumulate ONLY full per-expert X^T X for the (layer, expert) ffn_down_exps pairs of
    // this selection file (llama-hessdown-rank output); every other group is off, the probe is off, the output holds MOE_SUBSET_FULL groups
    // only (an overlay for the encoder's --hess-down-full, never a replacement for the main .ampcal).
    std::string hessdown_select_path;
    int32_t     hessdown_shard_i   = 0;      // --hessdown-shard i/n: keep selection ranks r with r % n == i (bounds host RAM per pass)
    int32_t     hessdown_shard_n   = 1;
    int32_t     hessdown_buf_rows  = 128;    // rows buffered per selected expert before one rank-k fp32 update
    bool        verbose         = false;
    AmpProgressCb progress_cb;             // Optional live progress callback (used by interactive TUI)
    // EXTREV-LONGCAL (default OFF = unchanged behaviour): sample Pass-1B Hessians (and, with depth_probe, the
    // Pass-2 probe) only at positions [depth_sched.min_pos, max_pos) of long unpacked documents.
    AmpDepthSchedule depth_sched;
    int32_t     depth_win        = 512;   // Hessian window length inside the band (windows spread evenly over the band)
    bool        depth_probe      = true;  // Also score the Pass-2 probe at deep positions (only when depth_sched.enabled)
    int32_t     depth_probe_span = 1024;  // Contiguous scored span per probe doc (cost per probed tensor = docs x span)
    int32_t     depth_probe_docs = 4;     // Max docs (state snapshots) used by the deep probe
    bool        tmask           = false;   // EXTREV-MTOKLOSS: -f/--probe-file are masked agent sessions (amp_tmask.h);
                                           // Pass-2 probe scores only model-written positions. Pass-1 Hessians unchanged.
};

struct AmpCalSummary {
    bool        ok                        = false;
    std::string arch;
    uint64_t    tokens_processed          = 0;
    uint64_t    deep_tokens_processed     = 0;
    uint64_t    deep_unique_tokens        = 0;
    uint64_t    deep_repeated_tokens      = 0;
    uint64_t    unique_source_tokens      = 0;   // distinct corpus tokens available (self-gen + corpus)
    uint64_t    repeated_tokens           = 0;   // calibration tokens beyond that, i.e. text fed more than once
    uint64_t    deep_shortfall_tokens     = 0;   // deep-context tokens requested but replaced by ordinary short/medium samples
    uint64_t    self_gen_shortfall_tokens = 0;   // --self-gen tokens requested but not generated
    uint64_t    self_gen_tokens_generated = 0;
    uint64_t    depth_sampled_tokens      = 0; // EXTREV-LONGCAL: Hessian tokens taken inside the depth band
    uint64_t    depth_prefill_tokens      = 0; // EXTREV-LONGCAL: forward-only tokens run to reach the band
    uint32_t    depth_docs_used           = 0;
    uint64_t    depth_probe_positions     = 0;
    int32_t     ub_used                   = 0;
    int32_t     deep_ctx_achieved         = 0;
    int32_t     ngl_used                  = 0;
    double      cal_tokens_per_sec        = 0.0;
    uint32_t    n_tensors                 = 0;
    uint32_t    n_hess_groups             = 0;
    uint32_t    n_pis_groups              = 0;
    uint32_t    n_swiglu_trips            = 0;
    uint32_t    n_head_folds              = 0;
    uint32_t    n_probes                  = 0;
    uint32_t    probes_reused             = 0;       // probe outcomes taken from <out>.probes (earlier sessions)
    uint32_t    probes_measured           = 0;       // probe outcomes measured by this session
    double      elapsed_sec               = 0.0;
    bool        resumed                   = false;   // Pass 1 continued from a checkpoint
    uint64_t    resumed_at_tokens         = 0;
    uint32_t    n_ckpts_written           = 0;
    double      ckpt_total_sec            = 0.0;     // wall time spent writing checkpoints this session
    uint64_t    ckpt_last_bytes           = 0;
    bool        wrote_degraded            = false;   // <out>.degraded was written (end-of-run check failed); sum.ok is false
    std::string error_msg;
};

// Runs full native C++/CUDA calibration + graph discovery + optional self-gen + optional forward sensitivity probing,
// writing an atomic indexed `.ampcal` file to `opts.out_path`.
AmpCalSummary amp_run_calibration(const AmpCalOptions & opts);

// Layer-by-layer streaming calibration engine (invoked automatically when opts.stream_layers is true).
AmpCalSummary amp_run_streaming_calibration(const AmpCalOptions & opts);

// Merges two or more disjoint layer-range `.ampcal` files built for the exact same model and token count
// into one complete, verified `.ampcal` file (fails on fingerprint/topology/token mismatch, overlap, or missing groups).
bool amp_merge_calibrations(
        const std::vector<std::string> & in_paths,
        const std::string & out_path,
        std::string * err = nullptr);

// Merges calibrations of the SAME model, layers and options that saw DIFFERENT token ranges (a long calibration split into resumable slices) into
// one .ampcal: every Hessian is the average of the slices weighted by their token count (shared / pooled / FULL_TRIU) or, per expert, by that expert's
// count; token and routing counts and router gate sums are added; probes come from the first slice that has them; any degraded input degrades the
// result. Exact for unweighted runs (--structural-weight 1); with token weighting the per-expert weight is the Kish effective count (approximate).
bool amp_merge_token_slices(
        const std::vector<std::string> & in_paths,
        const std::string & out_path,
        std::string * err = nullptr);

// Diagonal of every expert's packed upper-triangle Hessian [E][K(K+1)/2] as one [E*K] vector (the layout the probe's column tilt expects).
std::vector<double> amp_expert_diag_from_packed_triu_f32(const float * tri, int64_t K, int64_t E);

// ---- routed-expert coverage  -------------------------------------------------------------------
// One routed (3D "_exps") tensor the GGUF says exists. The calibrator must end with a group and positive route mass for each
// of them (except MTP layers, which a trunk forward never routes, and layers outside a --cal-layer-range).
struct AmpRoutedExpected {
    std::string name;
    int32_t     layer      = -1;
    int64_t     n_experts  = 0;
    bool        mtp        = false; // layer >= block_count - nextn_predict_layers
};

// What the calibration measured for one routed tensor (via its Hessian group). has_group=false when no group covers it.
struct AmpRoutedStat {
    bool     has_group   = false;
    int64_t  n_experts   = 0;
    uint64_t raw_total   = 0;     // sum of raw routing hits over all experts
    bool     has_gate    = false; // gate-mass block recorded
    uint64_t gate_events = 0;     // sum of gate hit counts (same events as raw_total when consistent) -- caller fills from its own tally
    double   gate_sum    = 0.0;   // total of the final normalised+scaled gate weights
    double   expected_events = 0.0; // tokens fed x experts used per token for this layer; 0 = not checked (structural pass)
};

// Enumerate every routed tensor of the model (all split shards). Fails if a shard cannot be read.
bool amp_enumerate_routed_tensors(
        const std::vector<std::string> & gguf_paths,
        std::vector<AmpRoutedExpected> & out,
        std::string * err,
        int64_t * expert_used_count = nullptr);   // <arch>.expert_used_count of the first file (0 when absent)

// Pure check, no model needed. layer_min/layer_max >= 0 restrict to a --cal-layer-range (layers outside are not required).
// require_gate_mass: also demand a consistent gate-mass block (v4 producers always have it). Returns false with one line
// per problem (capped) in *err. *n_mtp_skipped = routed tensors of MTP layers that were not required.
bool amp_check_routed_coverage(
        const std::vector<AmpRoutedExpected> & expected,
        const std::unordered_map<std::string, AmpRoutedStat> & stat,
        int32_t layer_min, int32_t layer_max,
        bool require_gate_mass,
        std::string * err,
        size_t * n_mtp_skipped = nullptr);

// Estimate safe GPU layer offload count across all visible GPUs (leaving >= headroom_gib per GPU).
int32_t amp_estimate_auto_ngl(
        const std::string & model_path,
        uint64_t model_file_size,
        bool cpu_only,
        double vram_budget_gib = 0.0,
        double headroom_gib = 2.5);

// Returns true for ANY ggml weight type that supports exact FP32 dequantization + re-quantization
// during calibration & sensitivity probing (F32, F16, BF16, Q8_0, NVFP4, MXFP4, etc.).
bool amp_type_is_calibratable_weight(int32_t ggml_type_id);

// Deterministic block-RMS Gaussian weight perturbation helper for any calibratable ggml weight type
// (F32, F16, BF16, Q8_0, NVFP4, MXFP4, etc.). Exposed for both sensitivity probing and unit tests.
bool amp_cal_perturb_raw_tensor(
        int32_t ggml_type_id,
        const char * tensor_name,
        int64_t K,
        int64_t M,
        int64_t E,
        int64_t D3,
        const std::vector<uint8_t> & clean_bytes,
        const std::vector<double> * h_diag_opt,
        double rel_mse,
        std::vector<uint8_t> & noisy_out,
        int n_threads = 1,
        double * realized_rel_mse = nullptr);

double amp_probe_slope(double delta_lo, double delta_hi, double realized_lo, double realized_hi, double reference);
// Smallest differenced slope distinguishable from the forward-pass floor: the floor over the realized strength gap
// (in units of the reference strength). Infinite when the gap is not positive.
double amp_probe_slope_floor(double noise_floor, double lever);
double amp_probe_retry_strength(double slope, double noise_floor, double high_strength);

// Gather an arbitrarily strided/permuted F32 tensor [K=ne0, ne1, ne2, ne3] with byte strides nb[0..3]
// into a contiguous row-major [ne1 * ne2 * ne3, K] float buffer for exact SYRK accumulation.
bool amp_cal_gather_strided_f32(
        const char * src_bytes,
        size_t src_nbytes,
        int64_t K,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3,
        size_t nb0,
        size_t nb1,
        size_t nb2,
        size_t nb3,
        std::vector<float> & out_contig);

// Format multi-turn calibration messages using a chat template (`llama_chat_apply_template`),
// falling back to `fallback_text` if the template is absent/empty or fails to render.
std::string amp_format_chat_template(
        const char * tmpl,
        const std::vector<AmpChatTurn> & turns,
        bool add_generation_prompt,
        const std::string & fallback_text,
        bool * out_used_template = nullptr);

// Tokenize a structured calibration segment using the model's real chat template + `parse_special=true`,
// handling single-BOS vs template-emitted BOS sinks cleanly without duplicate BOS tokens.
std::vector<llama_token> amp_tokenize_calib_segment(
        const llama_vocab * vocab,
        const char * chat_tmpl,
        const AmpCalibSegment & seg,
        bool * out_used_template = nullptr);

// Classify whether a decoded token piece is a decision/structural boundary token
// (tool-call / XML / thinking tags, chat delimiters, JSON/code syntax delimiters, diff/control keywords).
bool amp_classify_structural_token_piece(const std::string & piece);

// Compute per-token Hessian/probe weights (1.0f for normal tokens, clamped structural_weight for structural tokens).
std::vector<float> amp_compute_token_weights(
        const std::vector<std::string> & pieces,
        double structural_weight);

struct AmpRoutingSample {
    std::string          layer_name; // canonical MUL_MAT_ID weight/op name
    int32_t              top_k = 0;
    std::vector<int32_t> expert_ids; // [n_tok * top_k]
};

struct AmpAgenticGateMetrics {
    double   kld                    = -1.0;
    double   top1_agreement         = -1.0; // [0, 1]
    double   routing_agreement      = -1.0; // [0, 1] mean top-k MoE expert set overlap vs reference
    uint64_t routing_tokens_checked = 0;
    uint32_t routing_layers_checked = 0;
    double   length_ratio           = -1.0; // student_gen_tokens / ref_gen_tokens (>1.0 = inflation)
    uint32_t student_gen_tokens     = 0;
    uint32_t ref_gen_tokens         = 0;
};

// Compute exact mean top-k expert-routing set overlap (|S_ref cap S_cand| / top_k) across matched MoE layers & tokens.
// Returns -1.0 if no matched MoE samples exist.
double amp_compute_routing_agreement(
        const std::vector<AmpRoutingSample> & ref_samples,
        const std::vector<AmpRoutingSample> & cand_samples,
        uint64_t * out_tokens_checked = nullptr,
        uint32_t * out_layers_checked = nullptr);

double amp_smoothstep(double lo, double hi, double x);
double amp_student_t_pdf(double x, double nu);
double amp_margin_gate_weight(double p1, double margin, const AmpMarginGate & gate);

// Precomputed teacher top-K rival margin gate weights for one scored probe position.
struct AmpProbeFlipRef {
    int32_t top1_id  = 0;
    int32_t n_rivals = 0;
    int32_t rival_ids[AMP_MARGIN_GATE_MAX_K]{};
    double  base_margins[AMP_MARGIN_GATE_MAX_K]{};
    float   a_weights[AMP_MARGIN_GATE_MAX_K]{}; // Rival weights after 2 * a_2 union cap
    double  gate_sum = 0.0;
};

void   amp_build_probe_flip_ref(const float * teacher_logits, int32_t n_vocab, const AmpMarginGate & gate, AmpProbeFlipRef & out);
double amp_eval_probe_q_flip(const float * student_logits, int32_t n_vocab, const AmpProbeFlipRef & ref);

// Read per-tensor Mode-A Q_flip measurements from an AMPPROBES2 journal (10-column records),
// a durable <cal>.qflip.tsv sidecar (3-column tensor_name/layer/q_flip with optional # model_sha and # gate headers),
// or a plain 2-column TSV ("<tensor_name>\t<q_flip>"). When expect_model_sha or expect_gate are non-null and the
// matching header comment is present in the file, mismatches fail closed with an error message.
bool amp_cal_read_probe_qflip_file(
        const std::string & path,
        std::unordered_map<std::string, double> & out_qflip,
        std::string * err = nullptr,
        const std::array<uint8_t, 32> * expect_model_sha = nullptr,
        const AmpMarginGate * expect_gate = nullptr);

struct AmpProbeDiagMetrics {
    double   mean_kld      = 0.0;
    double   median_kld    = 0.0; // 50th-percentile KLD across scored positions
    double   trim1_kld     = 0.0; // Mean of smallest 99% of KLD values (excludes top 1% tail spikes)
    double   flip_p90_rate = 0.0; // Confident argmax flip fraction among positions with base_p_top >= 0.90
    double   q_flip        = 0.0; // Smooth quadratic flip-risk proxy: mean_t sum_{v in topK} 0.5 * a_{t,v} * (dm_v)^2
    uint64_t n_positions   = 0;
    uint64_t n_trimmed     = 0;
    uint64_t n_p90         = 0;
    uint64_t n_p90_flips   = 0;
};

// Compute mean KLD, median KLD, 1%-upper-trimmed KLD, confident (base_p_top >= 0.90) argmax flip rate,
// and optional smooth quadratic flip-risk metric Q_flip.
AmpProbeDiagMetrics amp_compute_kld_diag(
        const std::vector<double> & klds,
        const std::vector<float> & base_p_top,
        const std::vector<uint8_t> & same_top,
        const std::vector<double> * q_flips = nullptr);

// Compute outlier-capped (Winsorized) weighted mean: values above the weighted cap_quantile (default 0.99)
// are clamped to that quantile while retaining full weight on all values <= cap_quantile.
double amp_weighted_winsorized_mean(
        const std::vector<double> & vals,
        const std::vector<double> & weights,
        double cap_quantile = 0.99);

// Compute output-length inflation ratio (student_tokens / ref_tokens); returns -1.0 if ref_tokens == 0.
double amp_compute_length_inflation_ratio(uint32_t student_tokens, uint32_t ref_tokens);

struct AmpCalibDocSplit {
    std::string text;
    std::string trailing_control; // Recognized control delimiter preserved across document boundaries (e.g. "<|endoftext|>")
};

// Split a calibration corpus string into cohesive documents using `<|endoftext|>`, `\n\n\n`,
// or paragraph chunking fallback when a custom file has few explicit document markers.
std::vector<std::string> amp_split_calib_text_docs(const std::string & text);
std::vector<AmpCalibDocSplit> amp_split_calib_text_docs_with_delims(const std::string & text, bool split_paragraphs = true);

// Tokenize split calibration documents with `parse_special=true` while preserving recognized trailing control markers.
void amp_tokenize_calib_docs_preserving_controls(
        const llama_vocab * vocab,
        const std::vector<AmpCalibDocSplit> & splits,
        std::vector<std::vector<llama_token>> & docs_out,
        std::vector<llama_token> & flat_tokens_out);

// Pack distinct documents into continuous sequences of length <= seq_cap without repeating any document
// inside a single context window (joins distinct docs using `sep_tok` unless already terminated by control token).
std::vector<std::vector<llama_token>> amp_pack_deep_context_sequences(
        const std::vector<std::vector<llama_token>> & docs,
        size_t seq_cap,
        llama_token sep_tok = -1,
        const std::function<bool(llama_token)> & is_control_fn = nullptr,
        size_t max_seqs = 0);

// Plan Pass-2 probe scored positions across chunks enforcing a hard global quota <= max_pos_budget (<= 16384).
struct AmpProbeSchedule {
    std::vector<size_t>               chunk_starts;
    std::vector<std::vector<int32_t>> chunk_positions;
    std::vector<int32_t>              long_positions;
    int64_t                           total_positions = 0;
};
AmpProbeSchedule amp_plan_probe_schedule(
        const std::vector<size_t> & candidate_chunk_starts,
        int32_t chunk_len,
        size_t pool_end_off,
        int32_t min_stride,
        int64_t max_pos_budget,
        int32_t long_ctx = 0,
        double long_frac = 0.0);

// Select a balanced stratified panel of probe candidate indices covering all `n_bands` depth bands
// and all projection roles (ffn_up, ffn_gate, ffn_down, attn_*, router, shared_exp, ssm_gdn, output).
// Returns sorted subset of `cand_indices` of size <= max_count (or all when max_count <= 0 or >= cand_indices.size()).
std::vector<size_t> amp_select_stratified_probe_indices(
        const std::vector<AmpTensorRecord> & tensors,
        const std::vector<size_t> & cand_indices,
        int32_t n_bands,
        int32_t max_count);

// Pure periodic checkpoint trigger decision (exposed for unit testing).
// Default policy: wall-clock interval (--ckpt-every-min, default 30 min) with an automatic <=5% I/O overhead floor
// (at least 20x the last write duration when the interval was not explicitly overridden). Token-count triggering is
// opt-in only (ckpt_every_tokens > 0) so small-token runs on large models never checkpoint-thrash.
inline bool amp_ckpt_is_due(
        uint64_t tokens_since_ckpt,
        uint64_t upcoming_tokens,
        double   sec_since_ckpt,
        double   last_write_sec,
        int64_t  ckpt_every_tokens,
        double   ckpt_every_sec,
        bool     ckpt_every_sec_explicit) {
    const bool tok_due = (ckpt_every_tokens > 0) &&
                         ((int64_t) (tokens_since_ckpt + upcoming_tokens) > ckpt_every_tokens);
    const double eff_sec = (ckpt_every_sec > 0.0)
        ? (ckpt_every_sec_explicit ? ckpt_every_sec : std::max(ckpt_every_sec, 20.0 * std::max(0.0, last_write_sec)))
        : 0.0;
    const bool time_due = (eff_sec > 0.0) && (sec_since_ckpt >= eff_sec);
    return tok_due || time_due;
}

// Compute SHA-256 config fingerprint for cached automatic calibration (.ampcal.cfg).
std::string amp_compute_cal_cache_hex(
        const std::array<uint8_t, 32> & model_sha,
        const AmpCalOptions & opts);

} // namespace amp
