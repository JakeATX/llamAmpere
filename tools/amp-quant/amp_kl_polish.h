#pragma once

#include "amp_cal_engine.h"
#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

namespace amp {

enum AmpPolishLoss : uint32_t {
    AMP_POLISH_KL         = 0, // Default: full-vocab KLD against teacher top-256
    AMP_POLISH_EAR100     = 1, // Smooth bounded Charbonnier EAR against teacher top-100
    AMP_POLISH_EAR50      = 2, // Smooth bounded Charbonnier EAR against teacher top-50
    AMP_POLISH_SAMPLER_KL = 3, // KLD against runtime-sampler-transformed teacher (top-k/temp/top-p/min-p)
    AMP_POLISH_SOFT_EAR20 = 4, // Soft top-k student EAR + cutoff-boundary margin (ranks 15-30) + anti-collapse KL anchor
    AMP_POLISH_KL_P999    = 5, // Tail-lumped KL over teacher top tokens covering 99.9% probability mass
    AMP_POLISH_KL_EAR100  = 6, // Hybrid tail-lumped KL-p999 + w * smooth Charbonnier EAR@100 (spike-safe acceptance)
};

struct AmpKlPolishOptions {
    std::string   teacher_model_path;       // Unquantized / Q8_0 / native NVFP4 exact parent GGUF
    std::string   student_gguf_path;        // Quantized GGUF to polish (patched atomically to same exact byte size!)
    std::string   ple_path;                 // Optional external PLE/shard GGUF loaded alongside teacher (and student if needed)
    std::string   calib_text_path;          // Optional calibration text (else built-in 40/25/20/15 corpus)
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
    int32_t       seqs_per_step      = 4;      // Sequences per optimizer step
    int32_t       val_every          = 8;      // Evaluate validation every N steps (default: 8)
    int32_t       seq_len            = 512;    // Tokens per supervised backward window
    double        deep_frac          = 0.0;    // Opt-in fraction [0..0.75] of polish seqs run as prefilled long-context windows (default OFF)
    AmpDepthSchedule depth_sched;            // EXTREV-LONGCAL (default off): deep polish windows sit at positions [min_pos, max_pos) of long docs
    int32_t       deep_ctx           = 4608;   // Max total context length (prefix + seq_len) for long-context polish windows
    int64_t       train_tokens       = 196608; // Training token pool for polishing (96 * 4 * 512)
    int64_t       val_tokens         = 4096;   // Disjoint held-out validation tokens for strict early-stop/revert guard
    double        lr_norms           = 1.8e-3; // Learning rate for 1D norm weights
    double        lr_scales          = 1.5e-3; // Learning rate for per-row FP16 slab log-scales
    double        l2_anchor          = 5e-4;   // Gentle L2 anchor toward pre-polish values (prevents overfitting)
    double        max_scale_delta    = 0.25;  // Max abs log-scale change for per-row FP16 slab scales (default +/-0.25)
    double        hybrid_ear_w       = 1.0;   // Weight on smooth EAR@100 inside AMP_POLISH_KL_EAR100
    bool          polish_norms       = true;  // Polish 1D RMSNorm / LayerNorm weights
    bool          polish_row_scales  = true;  // Polish per-row FP16 slab scales inside AITk/AIF25/AI65NL tensors
    bool          skip_ssm_layers    = false; // Opt-in: freeze recurrent SSM params (ssm_*, attn_qkv, attn_gate, SSM attn_norm)
    bool          ffn_only           = false; // Opt-in: polish ONLY token-local exact-gradient FFN blocks (ffn_* + post_attention_norm)
    bool          freeze_output_norm = false; // Opt-in: freeze final output_norm.weight (prevents global logit-temp sharpening)
    bool          guard_val_kl       = false; // Opt-in: require validation KL <= pre-polish KL in addition to target loss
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
};

struct AmpKlPolishSummary {
    bool        ok                    = false;
    bool        applied               = false; // True iff held-out validation objective strictly improved
    double      val_loss_before       = 0.0;
    double      val_loss_after        = 0.0;
    double      val_kl_before         = 0.0;
    double      val_kl_after          = 0.0;
    double      val_trim1_kl_before   = 0.0;
    double      val_trim1_kl_after    = 0.0;
    double      val_flip_p90_before   = 0.0;
    double      val_flip_p90_after    = 0.0;
    uint64_t    n_val_p90             = 0;
    double      val_ear50_before      = 0.0;
    double      val_ear50_after       = 0.0;
    double      val_sampler_ear_before = 0.0;
    double      val_sampler_ear_after  = 0.0;
    double      kl_reduction_pct      = 0.0;  // Positive % reduction in target validation objective
    uint32_t    n_norms_requested     = 0;
    uint32_t    n_norms_captured      = 0;
    uint32_t    n_norms_patched       = 0;
    uint32_t    n_scales_requested    = 0;
    uint32_t    n_scales_captured     = 0;
    uint32_t    n_tensors_scaled      = 0;
    uint32_t    n_scales_updated      = 0;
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
double amp_compute_polish_loss_and_grad(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out);

// In-place zero-extra-byte FP16 row-scale multiplier for all AmpInt+ v3 slab16 formats
// (AIT2/3/4/5_U/U2/U2_512, AIF25_V3/128, AI65NL, AI8H), supporting both 2D (E=1) and 3D MoE (E>1) tensors.
// `row_mul` has length E * M, indexed as e * M + row.
bool amp_scale_v3_tensor_rows_inplace(
        ggml_type type,
        int64_t M,
        int64_t K,
        uint8_t * raw_bytes,
        size_t nbytes,
        const float * row_mul,
        int64_t E = 1);

// Runs whole-model post-encode logit-KL polishing sequentially (teacher freed before student loads,
// fitting comfortably on a single 24 GB GPU with full-VRAM or partial offload).
AmpKlPolishSummary amp_run_kl_polish(const AmpKlPolishOptions & opts);

} // namespace amp
