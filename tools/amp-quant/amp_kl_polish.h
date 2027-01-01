#pragma once

#include "amp_cal_engine.h"
#include "amp_polish_tail.h"
#include "ggml.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace amp {

enum AmpPolishLoss : uint32_t {
    AMP_POLISH_KL         = 0, // Default: KL256+tail = KL over the teacher top-256 plus ONE lumped tail bucket. A lower
                                 // bound on full-vocab KL: it misses p_tail * KL(teacher tail || student tail), the part
                                 // from mass moved INSIDE the tail (see amp_kl_full_vocab / amp_kl_lumped_tail)
    AMP_POLISH_EAR100     = 1, // Smooth bounded Charbonnier EAR against teacher top-100
    AMP_POLISH_EAR50      = 2, // Smooth bounded Charbonnier EAR against teacher top-50
    AMP_POLISH_SAMPLER_KL = 3, // KLD against runtime-sampler-transformed teacher (top-k/temp/top-p/min-p)
    AMP_POLISH_SOFT_EAR20 = 4, // Soft top-k student EAR + cutoff-boundary margin (ranks 15-30) + anti-collapse KL anchor
    AMP_POLISH_KL_P999      = 5, // Tail-lumped KL over teacher top tokens covering 99.9% probability mass
    AMP_POLISH_KL_EAR100    = 6, // Hybrid tail-lumped KL-p999 + w * smooth Charbonnier EAR@100 (spike-safe acceptance)
    AMP_POLISH_KL_TOPK_MASS = 7, // Tail-lumped non-renormalized KL clipped at min(kl_topk, nucleus(kl_mass))
    AMP_POLISH_SYM_KL       = 8, // (1 - rev_kl_w) * KL(p || q) + rev_kl_w * KL(q || p) over the KL256+tail buckets
};

enum AmpPolishNormMode : uint32_t {
    AMP_POLISH_NORM_ADD  = 0, // Legacy additive AdamW update
    AMP_POLISH_NORM_MULT = 1, // Sign-preserving bounded multiplicative AdamW: w = w0 * exp(delta)
};

struct AmpKlPolishOptions {
    std::string   teacher_model_path;       // Unquantized / Q8_0 / native NVFP4 exact parent GGUF
    std::string   student_gguf_path;        // Quantized GGUF to polish (patched atomically to same exact byte size!)
    std::string   ple_path;                 // Optional external PLE/shard GGUF loaded alongside teacher (and student if needed)
    std::string   calib_text_path;          // Optional calibration text (else four-domain built-in snippets)
    std::string   calib_chat_path;          // Optional model-native chat-template / on-policy reasoning traces
    double        chat_mix_frac    = 0.20;  // Fraction [0..0.50] of non-deep seqs drawn from calib_chat_path (default 0.20)
    AmpPolishLoss loss_type        = AMP_POLISH_KL; // Default: KL
    int32_t       sampler_top_k    = 20;    // Runtime sampler top_k (used by sampler-kl / soft-ear20 & val metrics)
    double        sampler_temp     = 1.0;   // Runtime sampler temperature
    double        sampler_top_p    = 0.95;  // Runtime sampler top_p
    double        sampler_min_p    = 0.0;   // Runtime sampler min_p
    double        ear_smooth_eps   = 1e-4;  // Charbonnier smoothing epsilon for smooth EAR
    double        soft_topk_beta   = 4.0;   // Soft top-k sigmoid sharpness around student cutoff midpoint
    double        cutoff_margin_w  = 0.25;  // Weight on ranks [k-6..k-1] vs [k..k+10] cutoff-boundary margin loss
    double        anti_collapse_kl = 0.10;  // Small KL anchor inside soft-ear20 to prevent vanishing grad when q -> 0
    int32_t       n_steps            = 96;     // AdamW optimization steps (default: 96)
    int32_t       warmup_steps       = 4;
    int32_t       min_layer          = 0;
    int32_t       fd_check_seqs      = 0;
    bool          fd_no_fa           = false; // Diagnostic only. Avoid the F16 K/V casts in flash attention.
    double        fd_check_eps_scale = 0.004;
    double        fd_check_eps_norm  = 0.002;
    int32_t       seqs_per_step      = 4;      // Sequences per optimizer step
    int32_t       val_every          = 8;      // Evaluate validation every N steps (default: 8)
    int32_t       seq_len            = 512;    // Tokens per supervised backward window
    double        deep_frac          = 0.35;   // Fraction [0..0.75] of polish seqs run as prefilled long-context windows (default 0.35; pass 0 to opt out)
    AmpDepthSchedule depth_sched;            // EXTREV-LONGCAL (default off): deep polish windows sit at positions [min_pos, max_pos) of long docs
    int32_t       deep_ctx           = 4608;   // Max total context length (prefix + seq_len) for long-context polish windows
    int32_t       loss_start         = 0;      // Deep-tail scoring start position (0 = score all positions; >0 = score abs_pos >= loss_start)
    std::string   recipe;                      // Optional recipe preset (e.g. "nov": 262144 tok, deep_ctx=12288, loss_start=8192, VRAM-capped)
    int64_t       train_tokens       = 196608; // Training token pool for polishing (96 * 4 * 512)
    int64_t       val_tokens         = 32768;  // Disjoint held-out validation tokens (64 seqs @ 512)
    double        val_reject_se      = 1.0;    // Reject validation only when paired mean loss increase > +val_reject_se * SE
    bool          skip_zero_flip_trials = true; // Skip line-search forward evals that flip 0 stored parameters
    double        lr_norms           = 1.8e-3; // Learning rate for 1D norm weights
    double        lr_scales          = 1.5e-3; // Learning rate for per-row FP16 slab log-scales
    double        lr_scales_moe      = 0.0;    // Optional LR for 3D MoE row scales (0.0 = inherit lr_scales)
    double        l2_anchor          = 5e-4;   // Gentle L2 anchor toward pre-polish values (prevents overfitting)
    double        max_scale_delta    = 0.25;  // Max abs log-scale change for per-row FP16 slab scales (default +/-0.25)
    double        hybrid_ear_w       = 1.0;   // Weight on smooth EAR@100 inside AMP_POLISH_KL_EAR100
    double        rev_kl_w           = 0.5;   // Reverse-KL weight in [0, 1] inside AMP_POLISH_SYM_KL
    int32_t       kl_topk            = 100;   // Top-K cap for AMP_POLISH_KL_TOPK_MASS & val_kl_mass telemetry
    double        kl_mass            = 0.99;  // Cumulative mass target in (0, 1] for AMP_POLISH_KL_TOPK_MASS & val_kl_mass
    double        margin_w           = 0.0;   // Opt-in top-1 margin hinge-squared weight (default 0.0 = OFF)
    double        tail_weight_beta   = 0.0;   // High-confidence token weight beta (0.0 = legacy bit-identical; e.g. 2.0..4.0)
    double        tail_weight_tau    = 0.85;  // Sigmoid midpoint on teacher p_top1
    double        tail_weight_temp   = 0.05;  // Sigmoid temperature (> 0)
    double        tail_margin_w      = 0.0;   // Opt-in smooth-gated smooth-rival top-1 margin hinge weight (0.0 = off)
    double        tail_margin_gate_lo = 0.80; // Lower end of smoothstep confidence gate c(p1)
    double        tail_margin_p90_thresh = 0.90; // Upper end of smoothstep confidence gate c(p1)
    double        tail_margin_sigma0 = 1.0;   // Margin noise scale sigma0 (> 0); scales quadratic hinge by 1/sigma0^2
    double        tail_margin_max_gap = 3.0;  // Target margin cap in nats (default 3*sigma0 = 3.0; 0 = uncapped teacher gap)
    int32_t       tail_margin_top_rivals = 8; // Top-K student rivals in smooth log-sum-exp max (1 = hard max)
    double        tail_margin_rival_beta = 2.0; // Sharpness gamma > 0 for smooth top-K rival max
    double        moe_lr_mult        = 1.0;   // MoE routed-expert LR multiplier (1.0 = legacy; e.g. 4.0..8.0)
    bool          moe_lr_hit_norm    = false; // Sqrt-hit-normalized per-expert LR: moe_lr_mult * sqrt(max(1, T_step / hits_e))
    double        moe_lr_max_mult    = 8.0;   // Safe upper clamp on effective MoE per-expert LR multiplier
    bool          guard_val_flip_p90 = false; // Require validation flip_p90 <= baseline + guard_val_flip_p90_tol
    double        guard_val_flip_p90_tol = 0.0; // Allowed absolute flip_p90 rate increase (e.g. 0.0005 = +0.05 pp)
    std::string   guard_coding_text_path;     // Dedicated held-out coding/agentic guard corpus (dual-slice validation)
    std::string   guard_coding_text;          // In-memory coding/agentic guard text (used when guard_coding_text_path is empty)
    int64_t       guard_coding_tokens = 4096; // Tokens scored for per-step coding/agentic guard slice
    bool          guard_coding_kl    = false; // Require coding guard KL <= baseline * (1 + guard_coding_kl_tol)
    double        guard_coding_kl_tol = 0.0;  // Allowed relative coding KL tolerance
    bool          guard_coding_flip_p90 = false; // Require coding guard flip_p90 <= baseline + guard_coding_flip_p90_tol
    double        guard_coding_flip_p90_tol = 0.0; // Allowed absolute coding flip_p90 rate increase
    int32_t       early_stop_patience = 0;    // Stop after N consecutive non-improving validations (0 = off)
    AmpPolishNormMode norm_mode      = AMP_POLISH_NORM_MULT; // Sign-preserving log coordinates by default
    bool          polish_norms       = true;  // Polish 1D RMSNorm / LayerNorm weights
    bool          polish_row_scales  = true;  // Polish per-row FP16 slab scales inside AITk/AIF25/AI65NL tensors
    bool          polish_input_scales = false; // Opt-in: optimize input-side log-scales (suh); folds into float weights, exports sidecar for quantized
    double        lr_input_scales    = 1.5e-3; // Learning rate for opt-in input-side log-scales (suh)
    double        max_input_scale_delta = 0.25; // Max abs log-scale delta for input-side scales (suh)
    std::string   input_scales_out_path;      // Optional JSON sidecar path exporting learned input-side scales (suh)
    bool          polish_biases      = false; // Opt-in: polish 1D F32/F16/BF16 bias tensors (flag-OFF, 0 extra bytes)
    std::string   polish_bias_pattern;        // Optional comma-separated substring filter for --polish-biases
    bool          skip_ssm_layers    = false; // Opt-in: freeze recurrent SSM params (ssm_*, attn_qkv, attn_gate, SSM attn_norm)
    bool          ffn_only           = false; // Opt-in: polish ONLY token-local exact-gradient FFN blocks (ffn_* + post_attention_norm)
    bool          freeze_output      = false; // Opt-in: freeze output.weight row scales (default OFF when row-scale-patchable)
    bool          freeze_output_norm = false; // Opt-in: freeze final output_norm.weight (prevents global logit-temp sharpening)
    bool          guard_val_kl       = true;  // Require validation KL <= pre-polish KL * (1 + guard_val_kl_tol); opt out via --no-guard-val-kl
    double        guard_val_kl_tol   = 0.0;   // Allowed relative val KL256+tail tolerance (e.g. 0.02 = +2%) when guarded
    std::string   guard_text_path;            // Optional general-domain text for TRUE full-vocab rollback guard
    std::string   guard_text;                 // Guard text itself, used when guard_text_path is empty
    double        guard_max_regress_pct = 0.0;// Max allowed general-domain full-vocab KL regression % before alpha-blend / rollback
    int64_t       guard_tokens       = 2048;  // General-domain tokens evaluated for true full-vocab rollback guard
    double        polish_vram_cap_gib = 20.0; // Peak VRAM cap (GiB) enforcing pinned-CPU / packed-mmap streaming when model > cap
    bool          enable_gdn_grad    = true;  // Exact GDN + SSM_CONV reverse-mode backward (false = legacy drop)
    bool          strict_tape        = true;  // Fail cleanly on dropped non-zero grads or missing requested hooks
    int32_t       n_gpu_layers     = -1;
    double        vram_budget_gib  = 0.0;
    int32_t       n_threads        = 0;
    bool          cpu_only         = false;
    bool          verbose          = false;
    AmpProgressCb progress_cb;
    bool          tmask            = false; // EXTREV-MTOKLOSS: calib_text_path is masked agent sessions (amp_tmask.h); train loss
                                            // and validation metrics use model-written positions only
    std::string   ckpt_path;                // Optional atomic best-step checkpoint path (saved on validation updates)
    std::string   ckpt_student_key;         // Optional stable identity hashed in ckpt config SHA when student_gguf_path is a temp copy
    bool          ckpt_resume      = true;  // Resume from ckpt_path when present and config matches
    bool          safe_full_copy   = false; // Use full-file GGUF copy on commit instead of rollback-journal seek-patch
};

struct AmpKlPolishSummary {
    bool        ok                    = false;
    bool        applied               = false; // True iff held-out validation objective strictly improved
    double      val_loss_before       = 0.0;
    double      val_loss_after        = 0.0;
    double      val_kl_before         = 0.0;
    double      val_kl_after          = 0.0;
    double      val_kl_mass_before    = 0.0;
    double      val_kl_mass_after     = 0.0;
    double      val_top1_agree_before = 0.0;
    double      val_top1_agree_after  = 0.0;
    double      val_trim1_kl_before   = 0.0;
    double      val_trim1_kl_after    = 0.0;
    double      val_flip_p90_before   = 0.0;
    double      val_flip_p90_after    = 0.0;
    uint64_t    val_flips_p90_before  = 0;
    uint64_t    val_flips_p90_after   = 0;
    uint64_t    n_val_p90             = 0;
    bool        coding_guard_checked  = false;
    double      val_coding_kl_before  = 0.0;
    double      val_coding_kl_after   = 0.0;
    double      val_coding_flip_p90_before = 0.0;
    double      val_coding_flip_p90_after  = 0.0;
    uint64_t    n_val_coding_p90      = 0;
    bool        early_stopped         = false;
    int32_t     steps_completed       = 0;
    double      val_ear50_before      = 0.0;
    double      val_ear50_after       = 0.0;
    double      val_sampler_ear_before = 0.0;
    double      val_sampler_ear_after  = 0.0;
    double      kl_reduction_pct      = 0.0;  // Positive % reduction in target validation objective
    uint32_t    n_norms_requested     = 0;
    uint32_t    n_norms_captured      = 0;
    uint32_t    n_norms_patched       = 0;
    uint32_t    n_biases_requested    = 0;
    uint32_t    n_biases_captured     = 0;
    uint32_t    n_biases_patched      = 0;
    uint32_t    n_scales_requested    = 0;
    uint32_t    n_scales_captured     = 0;
    uint32_t    n_tensors_scaled      = 0;
    uint32_t    n_scales_updated      = 0;
    uint32_t    n_input_scales_captured = 0;
    uint32_t    n_input_scales_folded   = 0;
    uint32_t    n_input_scales_exported = 0;
    uint32_t    fd_groups              = 0;
    uint32_t    fd_sign_agree          = 0;
    uint32_t    fd_random_agree        = 0;
    uint32_t    steps_accepted         = 0;
    uint32_t    steps_rejected         = 0;
    uint64_t    token_rows_clipped     = 0;
    bool        guard_checked         = false;
    bool        guard_rolled_back     = false;
    double      guard_kl_before       = 0.0;
    double      guard_kl_after        = 0.0;
    double      applied_alpha         = 1.0;
    double      elapsed_sec           = 0.0;
    std::string error_msg;
};

// Cached teacher top-256 logits/probabilities for one sequence position (exposed for finite-difference unit tests).
struct AmpTeacherPosCache {
    std::vector<int32_t> ids;            // [K] sorted descending by teacher logit
    std::vector<float>   logits_shifted; // [K] teacher_logit - max_logit (<= 0, descending)
    std::vector<float>   probs;          // [K] TRUE full-vocab teacher probabilities at temp=1 (sum <= 1)
    double               tail_prob = 0.0; // 1 - sum(probs) (exact full-vocab tail mass outside top-K)
    double               entropy   = 0.0; // -sum p log p - tail_prob * log(tail_prob)
};

AmpTeacherPosCache amp_extract_teacher_pos(const float * logits, int32_t n_vocab, int32_t top_k_cap = 256);

// Compute scalar polish objective and exact analytical dL/dz_v (if grad_z_out != nullptr) for any AmpPolishLoss.
// `tail_weight_norm_scale` scales the per-token tail confidence weight (1.0 for unnormalized single-token eval;
// corpus inv_mean when mean-1.0 normalized across a dataset).
double amp_compute_polish_loss_and_grad_weighted(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out,
        double tail_weight_norm_scale = 1.0);

double amp_compute_polish_loss_and_grad(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out);

// Validation KL256+tail guardrail check (returns true when unguarded or within relative tolerance). The validation
// metric is the lumped-tail KL, a lower bound on full-vocab KL (not the full-vocab KL the old help text named).

// Exact full-vocabulary KL(teacher || student) at temperature 1 from raw logits (FP64 log-sum-exp).
double amp_kl_full_vocab(const float * teacher_logits, const float * student_logits, int32_t n_vocab);
// KL over the teacher's top_k ids plus one lumped tail bucket, i.e. the validation guard's quantity. For any logits
// amp_kl_full_vocab - amp_kl_lumped_tail = p_tail * KL(p_tail* || q_tail*) >= 0 (normalized tail distributions).
double amp_kl_lumped_tail(const float * teacher_logits, const float * student_logits, int32_t n_vocab, int32_t top_k);
bool amp_polish_val_kl_ok(
        double val_kl,
        double val_kl_before,
        bool guard_val_kl,
        double guard_val_kl_tol);

// Exact FP16-rounded multiplicative scale helper (exposed for unit tests).
uint16_t amp_polish_scale_fp16_u16(uint16_t h_raw, float mul);

// =================================================================================================
// S11 Outer-Loop Helpers: Eval Batching, GPU FP32->FP16 Cast, Trial Hash Reuse, Batched Scale Patch
// =================================================================================================

// Configured via AMP_POLISH_EVAL_BATCH (default 4, clamped [1, 8]; 1 disables batching).
int32_t amp_polish_eval_batch_size();

// S12: Configured via AMP_POLISH_STUDENT_BATCH (auto-clamped by VRAM; 1 disables student batching).
// Returns 0 when unset (auto-select from available VRAM), or clamped [1, 8] when explicitly set.
int32_t amp_polish_student_batch_env();

// Configured via AMP_POLISH_TRIAL_REUSE (default ON; "0" disables trial-hash reuse).
bool amp_polish_trial_reuse_enabled();

// Group sequence indices by exact equal (T, pre) shape into chunks of at most `max_batch`.
// Never mixes mismatched T or pre. Deterministic: preserves first-seen shape order and ascending indices.
std::vector<std::vector<size_t>> amp_polish_bucket_eval_seqs(
        const std::vector<std::pair<int32_t, int32_t>> & shapes,
        int32_t max_batch);

// Convert [n_rows, n_cols] FP32 logits to FP16. Uses a ggml GPU backend cast op when `use_gpu` is true
// and a GPU backend is available; falls back cleanly to multi-threaded CPU conversion otherwise.
bool amp_polish_f32_to_f16_rows(
        const float * src,
        uint16_t * dst,
        int64_t n_rows,
        int64_t n_cols,
        bool use_gpu = true,
        bool * used_gpu_out = nullptr);

// Deterministic 128-bit hash of trial parameters (tensor IDs + exact header bits + non-scale encoded bytes).
struct AmpTrialParamHash {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const AmpTrialParamHash & o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const AmpTrialParamHash & o) const { return !(*this == o); }
};

class AmpTrialHashBuilder {
public:
    AmpTrialHashBuilder();
    void feed_bytes(const void * data, size_t nbytes);
    void feed_u64(uint64_t v);
    void feed_u32(uint32_t v);
    void feed_u16(uint16_t v);
    void feed_string_tag(const std::string & tag);
    void feed_u16_slice(const uint16_t * data, size_t count);
    void feed_u32_slice(const uint32_t * data, size_t count);
    void feed_f32_bits_slice(const float * data, size_t count);
    AmpTrialParamHash finish() const;

private:
    uint64_t h0_  = 0;
    uint64_t h1_  = 0;
    uint64_t len_ = 0;
};

class AmpTrialEvalCache {
public:
    explicit AmpTrialEvalCache(bool enabled = true);
    void set_enabled(bool enabled) { enabled_ = enabled; }
    bool enabled() const { return enabled_; }
    void reset(const AmpTrialParamHash & base_hash, double base_loss);
    // Returns true on cache hit (out_loss set; out_is_base true iff matched base_hash).
    bool lookup(const AmpTrialParamHash & h, double & out_loss, bool & out_is_base) const;
    void store(const AmpTrialParamHash & h, double loss);
    uint64_t hits() const { return hits_; }
    uint64_t base_hits() const { return base_hits_; }
    uint64_t misses() const { return misses_; }

private:
    bool enabled_  = true;
    bool has_base_ = false;
    AmpTrialParamHash base_hash_{};
    double base_loss_ = 0.0;
    std::vector<std::pair<AmpTrialParamHash, double>> entries_;
    mutable uint64_t hits_      = 0;
    mutable uint64_t base_hits_ = 0;
    mutable uint64_t misses_    = 0;
};

// Batched single-upload scale header patching (coalesced spans; preserves high 16 bits for hdr_kind == 2).
struct AmpScalePatchSpan {
    size_t offset           = 0;
    size_t size             = 0;
    size_t data_pos         = 0;
    bool   preserve_hi16_u32 = false;
};

struct AmpScalePatchBatch {
    std::vector<uint8_t>           bytes;
    std::vector<AmpScalePatchSpan> spans;
    void clear() { bytes.clear(); spans.clear(); }
    bool empty() const { return spans.empty(); }
    size_t min_offset() const;
    size_t max_end() const;
};

bool amp_polish_build_scale_patch_batch(
        int hdr_kind,
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        size_t tail_off,
        const uint16_t * d0_u16,
        const uint32_t * d0_f32_bits,
        const float * row_mul,
        AmpScalePatchBatch & out,
        const float * prev_row_mul = nullptr);

bool amp_polish_apply_scale_patch_batch(
        uint8_t * dst_base,
        size_t dst_nbytes,
        const AmpScalePatchBatch & batch,
        size_t base_offset = 0);

// Relative 1-ulp step size ulp(|v|)/|v| for a finite non-zero FP16 value (0.0 for zero/non-finite).
double amp_fp16_rel_ulp(uint16_t h_raw);

// Smallest positive |delta| such that amp_polish_scale_fp16_u16(h_raw, exp(sign * |delta|)) != h_raw (0.0 if impossible).
double amp_fp16_min_flip_delta(uint16_t h_raw, int sign);

// Returns a multiplier >= 1.0 so the median active FP16 row moves by >= 1 FP16 ulp (capped at max_mult).
// MUST be called at trust=1.0 (before layer-budget scaling) so halving trust still halves the applied step.
double amp_polish_ulp_step_multiplier(
        const std::vector<double> & row_abs_steps,
        const std::vector<double> & row_rel_ulps,
        double max_mult = 64.0);

// Exact FP16-rounded tied-row scale export helper: computes d'_rg = fp16(d0_rg * exp(alpha * delta_r)).
void amp_polish_round_tied_row_scales_fp16(
        const std::vector<uint16_t> & d0_u16,
        const std::vector<float> & delta_r,
        int64_t n_slabs,
        int64_t n_sp,
        float alpha,
        float max_delta_clamp,
        std::vector<uint16_t> & d_out_u16);

struct AmpPolishTokenStats;

// Input-side log-scale (suh) state and pure math helpers for linear y = (x * exp(delta_in)) @ W^T.
struct AmpInputScaleState {
    std::string        name;
    int64_t            K         = 0;
    int64_t            M         = 0;
    bool               foldable  = false; // true for F32/F16/BF16 weights where column fold is exact (0 extra bytes)
    std::vector<float> delta;             // [K] log-space multiplier delta_in (s_in = exp(clamp(delta, -max, +max)))
    std::vector<float> best_delta;        // [K] best validated delta_in
    std::vector<float> grad;              // [K] accumulated dL/d(delta_in) = sum_t x_scaled[t,c] * g_x[t,c]
    std::vector<float> m;                 // [K] Adam first moment
    std::vector<float> v;                 // [K] Adam second moment
};

// Apply input-side scaling: x_out[t, c] = x[t, c] * exp(clamp(delta_in[c], -max_delta, +max_delta)).
void amp_polish_apply_input_scale_fwd(
        const float * x,
        const float * delta_in,
        int64_t T,
        int64_t K,
        float max_delta,
        float * x_out);

// Accumulate exact analytical input-scale gradient: grad_delta[c] += sum_t x_scaled[t, c] * g_x[t, c].
// When cap_mult > 0, applies per-token outlier capping matching row-scale gradient accumulation.
AmpPolishTokenStats amp_polish_input_scale_grad(
        const float * x_scaled,
        const float * g_x,
        int64_t T,
        int64_t K,
        float * grad_delta_out,
        double cap_mult = 0.0,
        int n_threads = 1);

// One AdamW step in log-space for input-side scales (suh), clamped to [-max_delta, +max_delta].
void amp_polish_input_scale_adam_step(
        AmpInputScaleState & st,
        double lr,
        double l2_anchor,
        float max_delta,
        int32_t step,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double eps   = 1e-8);

// Exact zero-byte column fold into an FP32 weight matrix W [M, K] row-major:
// W[r, c] *= exp(clamp(delta_in[c], -max_delta, +max_delta)).
void amp_polish_fold_input_scales_f32(
        float * W,
        int64_t M,
        int64_t K,
        const float * delta_in,
        float max_delta);

// Export learned input-side scales (exp(clamp(best_delta, -max_delta, +max_delta))) as JSON.
bool amp_polish_save_input_scales_json(
        const std::string & path,
        const std::vector<AmpInputScaleState> & states,
        float max_delta,
        std::string * err_out = nullptr);

// True full-vocabulary general-domain rollback guard with alpha-blend sweep {1.0, 0.75, 0.5}.
// `eval_alpha_fn(alpha)` MUST apply FP16-rounded candidate scales/norms and return mean true full-vocab KL (amp_kl_full_vocab).
struct AmpGuardSelectResult {
    bool   accepted      = false;
    bool   rolled_back   = false;
    double best_alpha    = 0.0;
    double guard_kl      = 0.0;
};
AmpGuardSelectResult amp_polish_select_guarded_alpha(
        double guard_kl_before,
        double max_regress_pct,
        const std::function<double(double alpha)> & eval_alpha_fn,
        const std::vector<double> & alphas = { 1.0, 0.75, 0.5 });

// VRAM-aware streaming planner keeping peak healer VRAM strictly under `vram_cap_gib` (default 20.0 GiB).
struct AmpPolishStreamPlan {
    bool    use_host_weight_stream = false;
    int32_t recommended_ngl        = -1;
    int32_t vocab_chunk_tokens     = 32;
    double  est_vram_gib           = 0.0;
};
AmpPolishStreamPlan amp_plan_polish_streaming(
        uint64_t model_bytes,
        int32_t n_layers,
        int32_t n_vocab,
        int32_t seq_len,
        double vram_cap_gib = 20.0);

struct AmpPolishTokenStats {
    double peak    = 0;
    double median  = 0;
    int64_t index  = -1;
    size_t clipped = 0;
    bool valid     = true;
};

// Accumulate dy * x over [tokens, heads, width]. A zero cap leaves the analytical gradient unchanged.
AmpPolishTokenStats amp_polish_accumulate_rows(
        const float * x, const float * dy, int64_t tokens, int64_t heads, int64_t width,
        float * grad, double cap_mult, int n_threads = 1);

// Replaces each layer's predicted first-order change sum |g * u| with its step fraction. The total budget `loss` is
// split max-min fairly: layers predicting less than an equal share keep their full step and the remainder is shared
// equally by the others, so sum(fraction * predicted) = min(loss, sum(predicted)).
void amp_polish_layer_fractions(std::vector<double> & predicted, double loss);

// Appends step_loss to history and returns min(step_loss, median(history)), so an outlier batch cannot enlarge the step.
double amp_polish_budget_loss(std::vector<double> & history, double step_loss);

// Paired validation comparison using per-sequence losses (reject only above +se_mult * paired SE).
// When cand_seq_counts / best_seq_counts are supplied (e.g. --tmask), pairs with 0 scored tokens in both are
// skipped (never treated as NaN) and mean/SE are token-weighted so mean matches pooled vm.loss - best_vm.loss.
struct AmpPairedValDecision {
    bool    accept    = false; // strictly better mean loss (mean_diff < 0)
    bool    reject    = false; // worse by > +se_mult * paired SE (or > 0 when n_pairs < 2)
    bool    neutral   = false; // within [0, +se_mult * paired SE] noise band
    double  mean_diff = 0.0;
    double  paired_se = 0.0;
    int32_t n_pairs   = 0;
};
AmpPairedValDecision amp_polish_paired_val_compare(
        const std::vector<double> & cand_seq_loss,
        const std::vector<double> & best_seq_loss,
        double se_mult = 1.0,
        const std::vector<size_t> & cand_seq_counts = {},
        const std::vector<size_t> & best_seq_counts = {});

// Step-size trust region of the polish line search. Validation rejects halve trust_cap; two consecutive accepted
// validations recover trust_cap by 1.25x (clamped to [TRUST_FLOOR, 1.0]).
struct AmpPolishTrustState {
    static constexpr double TRUST_FLOOR = 1.0 / 64.0;
    double  trust              = 1.0; // first alpha tried by the next line search
    double  trust_cap          = 1.0; // ceiling of trust
    int32_t consec_val_accepts = 0;   // consecutive accepted validations since last reject/growth

    void on_train_step(double accepted_alpha); // accepted alpha of the line search, 0 when every trial was rejected
    void on_validation_accept();
    void on_validation_reject();
};

// Applies one AdamW step to a 1D parameter vector (add or sign-preserving bounded mult mode).
void amp_apply_norm_adam_step(
        const std::vector<float> & w0,
        std::vector<float> & w,
        std::vector<float> & delta,
        const std::vector<float> & grad,
        std::vector<float> & m,
        std::vector<float> & v,
        float inv_toks,
        float l2_anchor,
        float lr,
        float beta1,
        float beta2,
        float bc1,
        float bc2,
        float eps_adam,
        float max_delta_clamp,
        bool mult_mode);

// Returns true iff `wt` is a 1D F32/F16/BF16 non-norm bias tensor matching `pattern` (comma-separated substrings;
// empty pattern matches standard bias names including ffn_exp_probs_b).
bool amp_polish_is_bias_tensor(
        const std::string & canonical_name,
        const ggml_tensor * wt,
        const std::string & pattern);

// Atomically seek-patches exact-byte-size 1D F32/F16/BF16 tensors in a GGUF (zero extra output bytes).
bool amp_polish_patch_gguf_1d_atomic(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patches,
        std::string * err = nullptr);

// In-place zero-extra-byte FP16 row-scale multiplier for all AmpInt+ v3 slab16 formats
// (AIT2/3/4/5_U/U2/U2_512, AIT5V, AIF25/35_V3, AI65NL, AI8H, S4G64), supporting both 2D (E=1) and 3D MoE (E>1) tensors.
// `row_mul` has length E * M, indexed as e * M + row.
bool amp_scale_v3_tensor_rows_inplace(
        ggml_type type,
        int64_t M,
        int64_t K,
        uint8_t * raw_bytes,
        size_t nbytes,
        const float * row_mul,
        int64_t E = 1);

// Atomic best-step checkpoint serialization for post-encode KL polish resume.
struct AmpPolishCkptParam {
    std::string        name;
    int32_t            dtype = 0;
    int64_t            K     = 0;
    int64_t            M     = 0;
    int64_t            E     = 1;
    std::vector<float> best_w;
    std::vector<float> best_delta;
    std::vector<float> m;
    std::vector<float> v;
};

struct AmpPolishCkptState {
    std::array<uint8_t, 32>         cfg_sha{};
    int32_t                         best_step          = 0;
    int32_t                         last_step          = 0;
    int32_t                         moment_step        = 0;
    uint64_t                        seq_cursor         = 0;
    uint32_t                        steps_accepted     = 0;
    uint32_t                        steps_rejected     = 0;
    uint64_t                        token_rows_clipped = 0;
    double                          trust              = 1.0;
    double                          trust_cap          = 1.0;
    int32_t                         consec_val_accepts = 0;
    double                          best_loss          = 0.0;
    double                          best_kl            = 0.0;
    double                          best_kl_mass       = 0.0;
    double                          best_top1          = 0.0;
    double                          best_trim1_kl      = 0.0;
    double                          best_flip_p90      = 0.0;
    uint64_t                        best_n_p90         = 0;
    double                          best_ear50         = 0.0;
    double                          best_sear          = 0.0;
    std::vector<double>             loss_history;
    std::vector<AmpPolishCkptParam> norms;
    std::vector<AmpPolishCkptParam> biases;
    std::vector<AmpPolishCkptParam> scales;
    bool                            has_moments        = false;
};

bool amp_polish_ckpt_save_atomic(const std::string & path, const AmpPolishCkptState & state, std::string * err = nullptr);
bool amp_polish_ckpt_load(const std::string & path, const std::array<uint8_t, 32> & expected_cfg_sha, AmpPolishCkptState & out, std::string * err = nullptr);

// Runs whole-model post-encode logit-KL polishing sequentially (teacher freed before student loads,
// fitting comfortably on a single 24 GB GPU with full-VRAM or partial offload).
AmpKlPolishSummary amp_run_kl_polish(const AmpKlPolishOptions & opts);

} // namespace amp
