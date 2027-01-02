#pragma once

#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace amp {

// =================================================================================================
// 1. Pure YAQA Kronecker Fisher ALS Math (matches W-ENC-YAQA kron_math.py exactly!)
// =================================================================================================

enum AmpYaqaLevel : uint32_t {
    AMP_YAQA_TOKEN = 0, // Token-level: w_t = x_t^T B x_t, v_t = g_t^T A g_t (high sample count, low variance)
    AMP_YAQA_SEQ   = 1, // Sequence-level: Gam = G^T X, A += Gam B Gam^T, B += Gam^T A Gam (cross-token terms kept)
};

// Accumulate one sequence's contribution (G: T x M output grads, X: T x K inputs) into FP64 accumulators
// A_acc [M x M full] and B_acc [K x K full], given previous factors A [M x M] and B [K x K].
bool amp_kron_accumulate_cpu(
        const float * G, int64_t T, int64_t M,
        const float * X, int64_t K,
        const double * A_prev,
        const double * B_prev,
        AmpYaqaLevel level,
        double * A_acc_f64,
        double * B_acc_f64);

// Accumulate sequence-level pass-0 full output factor A_0 = (G^T X) (G^T X)^T and ||G^T X||_F^2.
bool amp_kron_seq_pass0_full_cpu(
        const float * G, int64_t T, int64_t M,
        const float * X, int64_t K,
        double * A_acc_f64,
        double * emp_trace_acc_out = nullptr);

// Accumulate diagonal-A (and optionally full-B when B_acc_f64 != nullptr) for 2D diag-A or single 3D MoE slice.
bool amp_kron_accumulate_diag_cpu(
        const float * G, int64_t T, int64_t M,
        const float * X, int64_t K,
        const double * A_prev,
        const double * B_prev,
        const float * B_diag_prev,
        bool b_diag_scale_inv_k,
        AmpYaqaLevel level,
        double * A_acc_f64,
        double * B_acc_f64,
        double * emp_trace_acc_out = nullptr,
        int n_threads = 1);

// Finalize one ALS / power-iteration step: returns symmetrized PSD (A_new, B_new) with mean(diag(A_new)) == 1.0
// (overall Fisher scale carried in B_new).
bool amp_kron_finalize_cpu(
        const double * A_acc_f64,
        const double * B_acc_f64,
        int64_t M, int64_t K,
        double n_samples,
        const double * A_prev,
        const double * B_prev,
        std::vector<double> & A_new_out,
        std::vector<double> & B_new_out);

// Direction-only Frobenius distance || A/|A| - A_old/|A_old| ||_F.
double amp_kron_rel_change(const double * A_new, const double * A_old, size_t n);

// Exact CPU reverse-mode VJP helpers for recurrent GDN + causal depthwise SSM_CONV layers.
bool amp_ssm_conv_bwd_cpu(
        const float * g_out,       // [nr, n_t, n_s]
        const float * conv_kernel, // [nc, nr]
        int64_t nc, int64_t ncs, int64_t nr, int64_t n_t, int64_t n_s,
        float * g_src0_out,        // [ncs, nr, n_s]
        int n_threads = 1);

bool amp_gdn_bwd_cpu(
        const float * q,           // [S_v, H_q, T, B_q]
        const float * k,           // [S_v, H_k, T, B_k]
        const float * v,           // [S_v, H, T, B]
        const float * g,           // [G_d, H, T, B] (G_d == 1 or S_v)
        const float * beta,        // [1, H, T, B]
        const float * state_init,  // [S_v, S_v, H, B] or nullptr (zeros)
        const float * g_attn_out,  // [S_v, H, T, B] (prefix of gdn_out)
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        float * gq_out,            // [S_v, H_q, T, B_q]
        float * gk_out,            // [S_v, H_k, T, B_k]
        float * gv_out,            // [S_v, H, T, B]
        float * gg_out,            // [G_d, H, T, B]
        float * gbeta_out,         // [1, H, T, B]
        float * gstate_out = nullptr, // optional [S_v, S_v, H, B]
        int n_threads = 1);

// =================================================================================================
// 2. Shared Native C++/CUDA Reverse-Mode Tape (used by BOTH YAQA Fisher AND Post-Encode KL Polish)
// =================================================================================================

struct AmpBackwardHooks {
    // Called on every linear model weight MUL_MAT (y = W x, W: [K, M] in ggml, X: [T, K], Y: [T, M], G: [T, M]).
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * X, const float * Y, const float * G,
                       int64_t T, int64_t M, int64_t K)> on_linear;

    // Called per active routed expert on 3D MoE MUL_MAT_ID (W: [K, M, E], X_ex: [ns, K], Y_ex: [ns, M], G_ex: [ns, M]).
    // When need_linear_y_fn is set, X_ex may be nullptr and Y_ex contains the routed forward output slices.
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       int32_t expert_idx, const float * X_ex, const float * Y_ex, const float * G_ex,
                       int64_t ns, int64_t M, int64_t K)> on_moe_linear;

    // Called on every 1D norm weight MUL (y = rms_x * norm_w, norm_w: [K], grad_w: [K]).
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * grad_w, int64_t K)> on_norm_weight;

    // Optional hook called on 1D F32/F16/BF16 model weight ADD (y = x + bias, bias: [K], grad_b: [K]).
    // Strictly null-guarded so flag-OFF runs have zero overhead and remain bit-identical.
    // Only differentiable GGML_OP_ADD paths fire this hook (never faked through hard top-k/argsort).
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * grad_b, int64_t K)> on_bias;

    // Replaces on_norm_weight for a 1D norm broadcast. Rows are in token-major, then head-major order.
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * x, const float * grad_out, int64_t n_rows, int64_t K)> on_norm_rows;

    // Optional GPU-side norm-row accumulation callback (avoids full-tensor D2H copies of x and grad_out).
    // Returns true if handled (including clipping telemetry); false falls back to on_norm_rows / on_norm_weight.
    std::function<bool(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * d_x, const float * d_grad_out, int64_t tokens, int64_t heads, int64_t K)> on_norm_rows_gpu;

    // Optional hook receiving pre-accumulated exact row-scale gradient for dense layers (e.g. lm_head or S3 GPU rowdot):
    // g_scale[r] = sum_t g_y[t, r] * y_raw[t, r]. Zero extra weight copies, zero extra GEMMs.
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * g_scale, int64_t M, int64_t K)> on_row_scale_grad;

    // Optional hook receiving pre-accumulated exact row-scale gradient for an active MoE expert (S3 GPU rowdot):
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       int32_t expert_idx, const float * g_scale, int64_t M, int64_t K)> on_moe_row_scale_grad;

    // Optional hook receiving pre-accumulated input-side log-scale gradient [K] (S3 GPU rowdot):
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * g_in_scale, int64_t K)> on_input_scale_grad_vec;

    // Optional predicate returning true if a layer uses per-segment scales (keeps segmented layers on legacy path).
    std::function<bool(const std::string & wname, const ggml_tensor * w_tensor)> is_segmented_scale_fn;

    // When true and on_row_scale_grad (or on_moe_row_scale_grad) is set, prefer the GPU FP64 rowdot hook
    // directly over materializing [T, M] on host for on_linear / on_moe_linear.
    bool prefer_row_scale_grad = false;

    // Optional hook for input-side log-scale (suh) gradient on dense linear MUL_MAT layers:
    // dL/d(delta_in[c]) = sum_t x[t, c] * g_x[t, c], where g_x = g_out @ W is already computed by backward.
    // Strictly null-guarded so disabled runs have zero overhead.
    std::function<void(const std::string & wname, const ggml_tensor * w_tensor,
                       const float * X, const float * G_in, int64_t T, int64_t M, int64_t K)> on_input_scale_grad;

    // Optional hook fired at the start of each draw in run_sequence_backward_draws (strictly null-guarded).
    std::function<void(int32_t draw_idx)> on_draw_begin;

    // Optional hook fired immediately before on_moe_linear with the exact sequence token index [0..T-1]
    // for each of the `ns` active routed slices (strictly null-guarded; zero overhead when unset).
    std::function<void(const int32_t * tok_ids, int64_t ns)> on_moe_slot_tokens;
};

// Maximum elementwise post-processing ops supported in the fused GPU lm_head backward kernel.
static constexpr int AMP_MAX_LOGIT_POST_OPS = 8;

// Elementwise op between the lm_head MUL_MAT and the returned logits (logit scale, tanh softcap).
struct AmpLogitPostOp {
    bool  is_tanh = false; // true: y = tanh(x); false: y = scale * x + bias
    float scale   = 1.0f;
    float bias    = 0.0f;
};

// Recognizes canonical logit scale + tanh softcap chains:
//   [scale(s), scale(1/c), tanh, scale(c)] -> true (s_out=s, c_out=c)  (Muse Glimmer/Spark, Grok, DFlash)
//   [scale(1/c), tanh, scale(c)]           -> true (s_out=1, c_out=c)  (Gemma3, Mistral Large 4)
// Forward: y = c * tanh(s * u / c). Backward: dL/du = s * (1 - (y / c)^2) * dL/dy.
bool amp_match_logit_softcap_chain(const std::vector<AmpLogitPostOp> & ops, double & s_out, double & c_out);

// g[i] *= d logits[i] / d lm_head_out[i] for the forward chain `ops` (applied in order).
// When `raw_u` is non-null, computes the exact forward derivative from raw pre-post-chain logits `u`
// (avoiding catastrophic precision loss from atanh(y/c) near tanh saturation).
void amp_logit_post_chain_backward(const std::vector<AmpLogitPostOp> & ops, const float * logits, float * g, int64_t n,
                                   const float * raw_u = nullptr);

// Runs one forward + exact native reverse-mode backward pass on `toks` [0..T-1] using `lctx` (created with
// `amp_tape_attach_context`), seeding final logit gradients via `logit_grad_fn(t, logits, n_vocab, g_z_out)`.
// Returns mean scalar loss reported by `logit_grad_fn` (or < 0 on error).
using AmpLogitGradFn      = std::function<double(int32_t t, const float * logits, int32_t n_vocab, float * grad_z_out)>;
using AmpMultiLogitGradFn = std::function<double(int32_t t, int32_t draw_idx, const float * logits, int32_t n_vocab, float * grad_z_out)>;

class AmpReverseTape {
public:
    AmpReverseTape();
    ~AmpReverseTape();

    AmpReverseTape(const AmpReverseTape &) = delete;
    AmpReverseTape & operator=(const AmpReverseTape &) = delete;

    void set_allowed_weights(const std::unordered_set<std::string> & names);
    void set_target_weights(const std::unordered_set<std::string> & names); // Optional early-stop set once all targets hit
    void set_use_cuda(bool use_cuda);
    void set_n_threads(int n_threads);
    void set_n_vocab(int32_t n_vocab);
    // EXTREV-LONGCAL: one-shot. The NEXT run_sequence_backward(_draws) call keeps the context memory (KV/SSM state of
    // positions [0, base_pos)) instead of clearing it, prefills its prefix_toks at positions [base_pos, base_pos + n_prefix)
    // and records toks after them. Used to walk several deep windows of one long document with a single prefill.
    // Default (never called) = unchanged behaviour.
    void set_continue_from(int32_t base_pos);
    // EXTREV-LONGCAL: node values above base_val_cap elements (default 16M) are normally not captured. With
    // large_budget_bytes > 0, such nodes (e.g. K/V views of a 50-100K-token cache feeding FLASH_ATTN_EXT) ARE captured
    // while their F32 bytes in one sequence stay within the budget; past it, capture stops (strict tape then fails
    // loudly). Default (never called) = unchanged behaviour.
    void set_capture_limits(int64_t base_val_cap, uint64_t large_budget_bytes);
    void set_enable_gdn_grad(bool enable);
    void set_strict_unhandled(bool strict);
    size_t n_dropped_ops() const;
    void set_parallel_logit_grad(bool enable);
    void set_profile_first_seq(bool enable);
    using AmpNeedLinearYFn = std::function<bool(const std::string & tensor_name, const ggml_tensor * w)>;
    void set_need_linear_y_fn(AmpNeedLinearYFn fn);

    // Optional per-row multiplier callback for polishing where W(delta)[r,c] = mul[r] * W0[r,c],
    // enabling resident GPU FP16 W0 caching (zero per-sequence weight D2H / CPU dequant / H2D!).
    using AmpRowMulFn = std::function<const float *(const std::string & tensor_name, int64_t M)>;
    void set_row_mul_fn(AmpRowMulFn fn);
    void clear_weight_cache();

    // Optional GPU-fused logit loss+grad + lm_head backward callback (skips host G_z_all & CPU vocab loops).
    // Teacher bucket floor inside log(q / p) for reverse KL, shared by the CPU loss and the CUDA kernels.
    static constexpr double REV_KL_P_FLOOR = 1e-12;

    struct CudaLogitTargets {
        int32_t              n_tok      = 0;
        int32_t              n_vocab    = 0;
        int32_t              mode         = 0;  // 0 = tail-lumped KL, 1 = tail-lumped smooth Charbonnier EAR, 2 = hybrid KL-p999 + w * EAR100,
                                                 // 3 = (1 - rev_kl_w) * KL(p || q) + rev_kl_w * KL(q || p) on the mode-0 buckets,
                                                 // 4 = soft-ear20 (soft top-k EAR + cutoff margin + anti-collapse KL anchor)
        double               rev_kl_w     = 0.0; // Reverse-KL weight in [0, 1] when mode == 3
        double               inv_temp     = 1.0;
        double               smooth_eps   = 1e-4;
        double               hybrid_ear_w = 1.0; // Weight on EAR100 term when mode == 2
        int32_t              hybrid_ear_n = 100; // Top-N prefix for EAR term when mode == 2
        std::vector<int32_t> offsets;            // [n_tok + 1]
        std::vector<int32_t> kl_counts;          // [n_tok] prefix length for KL term when mode == 2
        std::vector<int32_t> ids;                // [total_targets]
        std::vector<float>   probs;              // [total_targets] true full-vocab probs on S (or p_soft for mode == 4)
        std::vector<float>   p_tail;             // [n_tok] exact 1 - sum(probs) for primary term (KL in mode 0/2, EAR in mode 1)
        std::vector<float>   token_w;            // EXTREV-MTOKLOSS: optional [n_tok] per-token loss weight (empty = all 1, unchanged)
        // Mode 4 (AMP_POLISH_SOFT_EAR20) parameters:
        int32_t              soft_k              = 0;
        double               soft_beta           = 4.0;
        double               cutoff_margin_w     = 0.25;
        double               anti_collapse_kl    = 0.10;
        std::vector<float>   soft_theta_t;        // [n_tok]
        std::vector<float>   soft_logits_shifted; // [total_targets] aligned with ids
        std::vector<int32_t> soft_anchor_offsets; // [n_tok + 1]
        std::vector<int32_t> soft_anchor_ids;
        std::vector<float>   soft_anchor_probs;
        std::vector<float>   soft_anchor_p_tail;  // [n_tok]
    };
    using AmpBuildCudaTargetsFn = std::function<bool(int32_t n_tok, int32_t n_vocab, CudaLogitTargets & out)>;
    void set_cuda_logit_targets_fn(AmpBuildCudaTargetsFn fn);

    // ggml cb_eval hook to attach to llama_context_params before llama_init_from_model.
    static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data);
    // Keep the same scheduler graph boundaries for teacher, validation, FD and every capture profile.
    static bool unfused_callback(struct ggml_tensor * t, bool ask, void * user_data);
    // Enable fixed graph boundaries, LayerNorm and left padding in the polishing context.
    void set_polish_mode(bool enable);
    // S12: pre-allocation hook flagging S5-live nodes as outputs so ggml_gallocr preserves their memory (copy-free tape).
    static void pre_alloc_callback(struct ggml_cgraph * gf, void * user_data);
    // S12: AMP_POLISH_COPY_FREE_TAPE=0 disables copy-free tape (default ON when GPU tape is active).
    static bool copy_free_tape_env_enabled();
    void set_copy_free_tape(bool enable);
    void detach_copy_free(llama_context * lctx);
    bool last_seq_used_copy_free() const;

    // Run forward pass + exact backward sweep calling `hooks`.
    // Optional `prefix_toks` (length `n_prefix`) are prefilled without recording to populate long-context KV/SSM state
    // before running exact truncated-BPTT backward on `toks[0..n_tok-1]` at positions [n_prefix, n_prefix + n_tok).
    double run_sequence_backward(
            llama_context * lctx,
            const llama_token * toks,
            int32_t n_tok,
            const AmpLogitGradFn & logit_grad_fn,
            const AmpBackwardHooks & hooks,
            std::string * err_out = nullptr,
            const llama_token * prefix_toks = nullptr,
            int32_t n_prefix = 0);

    // S12: run ONE batched forward + exact backward pass over `n_seqs` equal-(n_tok, n_prefix) sequences.
    // Token indices passed to `logit_grad_fn(t_flat, logits, n_vocab, gz)` are in [0, n_seqs * n_tok),
    // ordered sequence-major (`seq_idx = t_flat / n_tok`, `tok_in_seq = t_flat % n_tok`).
    // Returns mean loss per token across all `n_seqs * n_tok` tokens (or < 0 on error).
    double run_batch_backward(
            llama_context * lctx,
            const llama_token * const * toks_ptrs,
            int32_t n_tok,
            int32_t n_seqs,
            const AmpLogitGradFn & logit_grad_fn,
            const AmpBackwardHooks & hooks,
            std::string * err_out = nullptr,
            const llama_token * const * prefix_ptrs = nullptr,
            int32_t n_prefix = 0);

    // Run ONE forward capture followed by `n_draws` independent single-draw backward passes sharing the tape.
    double run_sequence_backward_draws(
            llama_context * lctx,
            const llama_token * toks,
            int32_t n_tok,
            int32_t n_draws,
            const AmpMultiLogitGradFn & logit_grad_fn,
            const AmpBackwardHooks & hooks,
            std::string * err_out = nullptr,
            const llama_token * prefix_toks = nullptr,
            int32_t n_prefix = 0);

    struct CGraphSeed {
        const ggml_tensor * target = nullptr;
        std::vector<float>  grad_out;
    };

    // Execute a standalone ggml_cgraph forward pass under eval_callback + reverse sweep into `out_grads`.
    bool eval_cgraph_backward(
            ggml_backend_sched_t sched,
            struct ggml_cgraph * gf,
            const std::vector<CGraphSeed> & seeds,
            const AmpBackwardHooks & hooks,
            std::unordered_map<const ggml_tensor *, std::vector<float>> & out_grads,
            std::string * err_out = nullptr);

private:
    struct Impl;
    Impl * impl_ = nullptr;
    double run_batch_backward_impl(
            llama_context * lctx,
            const llama_token * const * toks_ptrs,
            int32_t n_tok_per_seq,
            int32_t n_seqs,
            int32_t n_draws,
            const AmpMultiLogitGradFn & logit_grad_fn,
            const AmpBackwardHooks & hooks,
            std::string * err_out,
            const llama_token * const * prefix_ptrs,
            int32_t n_prefix);
};

// =================================================================================================
// 3. YAQA Kronecker Factor File (.ampyaqa) Writer / Reader & Native Collection Driver
// =================================================================================================

struct AmpYaqaFactor {
    std::string        tensor_name;
    int64_t            M             = 0;
    int64_t            K             = 0;
    int64_t            E             = 1;
    bool               a_is_diag            = false; // True when diagonal A (2D M > max_yaqa_m OR 3D MoE [E, M])
    bool               a_is_moe_diag        = false; // True when A_triu_f32 stores [E, M] per-expert diag(H_out)
    bool               a_is_moe_shared_full = false; // True when A_triu_f32 stores shared full triu(A_shared [M,M]) (v5 mode 3)
    double             raw_trace        = 0.0; // Unnormalized expected per-parameter KL Fisher trace tr(F_W)/(E*M*K) (0 if legacy v1/v2)
    double             raw_flip_trace   = 0.0; // Unnormalized expected per-parameter flip-margin trace tr(M_flip,W)/(E*M*K) (0 if v1..v5)
    double             mean_w2          = 0.0; // Mean squared weight entry mean(W^2) for Mode-B whole-tensor Q_flip scaling (0 if v1..v5)
    std::vector<float> A_triu_f32;             // M*(M+1)/2 upper-tri, M diag, or E*M MoE diag (unit mean)
    std::vector<float> B_triu_f32;             // K*(K+1)/2 upper-tri (empty if using .ampcal B)
    std::vector<float> expert_trace_f32;       // [E] empirical-Bayes conditional per-hit KL Fisher trace (mean=1.0 across hits; v3 MoE)
    std::vector<float> expert_freq_f32;        // [E] normalized routing hit frequency pi_e (v3 MoE)
    std::vector<float> expert_margin_trace_f32;// [E] empirical-Bayes ratio-shrunk per-expert margin trace (hit-weighted mean=1.0; v6 MoE)
    double             rel_change_a = 0.0;
    double             rel_change_b = 0.0;
};

// True for 3D MoE projections whose output rows live in the shared residual stream (e.g. ffn_down_exps),
// meaning output profiles CAN pool across aligned experts (unlike ffn_gate_exps / ffn_up_exps).
inline bool amp_is_moe_aligned_output_name(const std::string & name) {
    return name.find("ffn_down_exps") != std::string::npos ||
           name.find("ffn_down_exp.") != std::string::npos ||
           name.find(".down_exps.")   != std::string::npos ||
           name.find(".w2_exps.")     != std::string::npos;
}

// True when a 3D MoE aligned-output tensor (e.g. ffn_down_exps) should collect a single shared full [M, M]
// output curvature matrix (v5 mode 3). Kill switch: AMP_YAQA_MOE_SHARED_A=0.
// Dynamic default max output dimension M for dense M x M YAQA Fisher based on free host RAM.
// Avoids silently downgrading wide dense MLP layers (e.g. M=10,496) on 64+ GiB machines.
inline int64_t amp_auto_max_yaqa_m(uint64_t avail_ram_bytes) {
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    if (avail_ram_bytes >= 192ULL * gib) return 24576;
    if (avail_ram_bytes >= 64ULL * gib)  return 16384;
    if (avail_ram_bytes >= 24ULL * gib)  return 8192;
    return 4096;
}

inline bool amp_moe_use_shared_full_a(const std::string & name, int64_t M, int64_t eff_max_yaqa_m) {
    static const bool enabled = [] {
        const char * v = getenv("AMP_YAQA_MOE_SHARED_A");
        return !(v && v[0] == '0');
    }();
    return enabled && amp_is_moe_aligned_output_name(name) && M > 0 && M <= eff_max_yaqa_m;
}

enum AmpYaqaTarget : uint32_t {
    AMP_YAQA_TARGET_FULL      = 0, // Default: sample y ~ full-vocab softmax(logits)
    AMP_YAQA_TARGET_EAR50     = 1, // Sample y ~ renormalized top-50 distribution (zero tail Fisher noise)
    AMP_YAQA_TARGET_SAMPLER20 = 2, // Sample y ~ runtime-sampler distribution (top-k/temp/top-p/min-p)
};

struct AmpYaqaOptions {
    std::string   model_path;
    std::string   ple_path;                // Optional external PLE/shard GGUF loaded via llama_model_load_from_splits
    std::string   cal_path;                // Existing .ampcal (provides topology + iter-0 B factors)
    std::string   out_path;                // Output .ampyaqa file
    std::string   calib_text_path;         // Optional custom text (else built-in 40/25/20/15 corpus)
    AmpDepthSchedule depth_sched;          // EXTREV-LONGCAL: default off; on = Fisher windows only inside [min_pos, max_pos) of long docs
    AmpYaqaLevel  level           = AMP_YAQA_TOKEN;
    AmpYaqaTarget target          = AMP_YAQA_TARGET_FULL; // Default: full-vocab Fisher
    int32_t       sampler_top_k   = 20;
    double        sampler_temp    = 1.0;
    double        sampler_top_p   = 0.95;
    double        sampler_min_p   = 0.0;
    int32_t       iters           = 2;      // ALS refinement iterations (default 2)
    int64_t       n_tokens        = 262144; // Tokens per YAQA pass (standard desktop default; 1M in moe4m/flagship tiers)
    int32_t       seq_len         = 256;    // Sequence length per backward pass
    int32_t       yaqa_draws      = 2;      // Stochastic softmax label draws per token [1..4] (2 halves variance at zero bias)
    bool          include_moe_diag = true;  // Collect [E, M] per-expert diag(H_out) for 3D MoE experts
    int64_t       max_yaqa_m      = 0;     // 0 = auto-scale with free host RAM (>=16384 when >=64 GiB free); override via --yaqa-max-m / AMP_YAQA_MAX_M
    int32_t       layers_per_pass = 8;     // Max layers per slice (auto-scaled up to 32/64 when host RAM >= 24 GiB!)
    double        max_acc_ram_gib = 0.0;   // Host RAM budget for YAQA accumulators (0 = auto: 45% avail, clamped [2, 192] GiB)
    int32_t       n_gpu_layers    = -1;
    double        vram_budget_gib = 0.0;
    int32_t       n_threads       = 0;
    bool          cpu_only        = false;
    bool          allow_cross_precision_cal = false; // --allow-cross-precision-cal: accept a lower-precision .ampcal of the same model
    bool          keep_cal_b      = true;  // Keep .ampcal B fixed -> exact 1-pass closed-form A* (A-only .ampyaqa)
    bool          enable_gdn_grad = true;  // Exact GDN + SSM_CONV reverse-mode backward (false = legacy drop)
    bool          strict_tape     = true;  // Fail cleanly on dropped non-zero grads or missing active-layer coverage
    double        spike_cap_mult  = 25.0;  // Legacy whole-microbatch gradient-energy spike cap; used only when the per-token cap is off
    double        tok_cap_mult    = 16.0;  // Per-token weighted-energy winsorization (multiple of the running median; <= 0 disables)
    std::string   sens_out_path;           // Optional fused single-pass sensitivity TSV export (per-tensor + EB-shrunk per-expert)
    uint64_t      seed            = 20261208ULL;
    bool          verbose         = false;
    AmpProgressCb progress_cb;
    bool          tmask           = false; // EXTREV-MTOKLOSS: calib_text_path is masked agent sessions (amp_tmask.h); output
                                           // Fisher seeded only at model-written positions, normalized per target token
    // Stage-1 scalable trace-only Fisher downstream sensitivity mode (bypasses coupled-ALS & dense A/B allocation):
    // accumulates scalar R_i = (1/(D*T)) sum ||g||^2 ||x||^2 and per-weight sensitivity s_i = R_i * mean(W_i^2) / (2 * N_i)
    // across all layers in a single pass with O(n_tensors) accumulator memory.
    bool          trace_only      = false;
    bool          include_output_head = false; // Also include output.weight (always on when trace_only == true)
    // Atomic per-slice resumable checkpointing for Pass-2 .ampyaqa collection (--yaqa-only / --yaqa):
    bool          auto_resume     = true;  // Resume from <out_path>.yaqackpt + <out_path>.part when config hash matches
    std::string   ckpt_path;               // Optional explicit checkpoint path (default: <out_path>.yaqackpt)
    int32_t       stop_after_slices = 0;   // for tests: end after this many slices as a kill would, checkpoint and .part stay (0 = off)
    int32_t       ckpt_every_min  = 0;     // 0 = checkpoint after every completed slice (recommended, <1 ms overhead)
    // Flip-aware calibration (default OFF): splits backward draws into draw 0..D-2 = KL and draw D-1 = gated top-K rival margin draw.
    bool          flip_aware_cal       = false;
    bool          flip_aware_force_off = false; // True when CLI explicitly passed --no-flip-aware-cal (overrides AMP_CAL_FLIP_AWARE)
    bool          flip_sigma_cli_set   = false; // True when CLI explicitly passed --flip-cal-sigma (overrides AMP_CAL_FLIP_SIGMA)
    bool          flip_nu_cli_set      = false; // True when CLI explicitly passed --flip-cal-nu (overrides AMP_CAL_FLIP_NU)
    AmpMarginGate margin_gate;                  // Stage-0 fitted defaults (sigma0=0.65, nu=3.5, p_lo=0.80, p_hi=0.90, top_k=8)
};

struct AmpYaqaCkptTocEntry {
    std::string             name;
    int64_t                 M = 0, K = 0, E = 1;
    uint8_t                 a_is_diag      = 0;
    double                  raw_trace      = 0.0;
    double                  raw_flip_trace = 0.0;
    double                  mean_w2        = 0.0;
    uint64_t                off = 0, size = 0;
    std::array<uint8_t, 32> sha{};
};

struct AmpYaqaCkptState {
    std::string cfg_hex;
    int32_t     n_slices            = 0;
    int32_t     next_slice          = 0;
    int32_t     n_layers_done       = 0; // layers in the slices before next_slice
    uint64_t    cursor              = 0;
    double      worst_rel           = 0.0;
    uint32_t    n_tensors           = 0;
    uint32_t    n_full_a            = 0;
    uint32_t    n_moe_shared_full_a = 0;
    uint32_t    n_diag_a            = 0;
    uint32_t    n_moe_diag_a        = 0;
    uint32_t    n_zero_grad         = 0;
    uint64_t    n_spike_clamped     = 0;
    double      max_spike_ratio     = 1.0;
    uint64_t    n_tok_capped        = 0;
    double      max_top1_share      = 0.0;
    std::vector<double>              tok_n_eff_all;
    std::vector<AmpYaqaCkptTocEntry> toc;
};

// Atomic temp -> fsync -> rename checkpoint save/load for Pass-2 YAQA collection.
bool amp_yaqa_ckpt_save_atomic(const std::string & ckpt_path, const AmpYaqaCkptState & st, std::string * err = nullptr);
bool amp_yaqa_ckpt_load(const std::string & ckpt_path, const std::string & expect_cfg_hex, int32_t expect_n_slices,
                        AmpYaqaCkptState & out, std::string * err = nullptr);

struct AmpFisherTraceEntry {
    std::string name;
    std::string group;
    int32_t     layer           = -1;
    int64_t     M               = 0;
    int64_t     K               = 0;
    int64_t     E               = 1;
    uint64_t    hits            = 0;
    double      raw_trace       = 0.0; // R_i / N_i = (1 / (D * T * N_i)) * sum ||g||^2 ||x||^2
    double      mean_w2         = 0.0; // mean(W_i^2)
    double      total_sens      = 0.0; // 0.5 * R_i * mean(W_i^2) (first-order isotropic dKL at unit relative MSE)
    double      per_weight_sens = 0.0; // normalized per-weight sensitivity (ffn_gate/ffn_up param-weighted mean = 1.0)
};

// Score estimator for the sampled output Fisher E[s s^T] = diag(p) - p p^T.
enum AmpYaqaScoreMode : uint32_t {
    AMP_YAQA_SCORE_RAD = 0, // s = sqrt(p) .* r - (sqrt(p) . r) p with i.i.d. Rademacher r (bounded, no 1/p rare-label spikes)
    AMP_YAQA_SCORE_CAT = 1, // legacy categorical label draw s = p - e_y
};

// Per-token input contraction w_t in A = sum_t w_t g_t g_t^T against the fixed input factor B (mean diag 1).
enum AmpYaqaWeightMode : uint32_t {
    AMP_YAQA_WEIGHT_INV  = 0, // w_t = x_t^T (B + lambda I)^-1 x_t / K: matches the input-LDLQ residual covariance
    AMP_YAQA_WEIGHT_KFAC = 1, // w_t = 1
    AMP_YAQA_WEIGHT_FROB = 2, // legacy w_t = x_t^T B x_t (Frobenius-optimal Kronecker step)
};

struct AmpYaqaCollectCfg {
    AmpYaqaScoreMode  score   = AMP_YAQA_SCORE_RAD;
    AmpYaqaWeightMode weight  = AMP_YAQA_WEIGHT_KFAC; // Default: unit-weight K-FAC (best KLD across dense & MoE, zero O(K^3) inverse overhead)
    double            b_damp  = 0.10; // lambda for AMP_YAQA_WEIGHT_INV, relative to mean diag(B) = 1
    double            tok_cap = 16.0; // <= 0: per-token winsorization off, legacy whole-microbatch spike cap instead
};

// opts.tok_cap_mult overridden by AMP_YAQA_SCORE=rad|cat, AMP_YAQA_WEIGHT_MODE=inv|kfac|frob, AMP_YAQA_B_DAMP=<f>,
// AMP_YAQA_TOK_CAP=<f>. Unknown values keep the defaults.
AmpYaqaCollectCfg amp_yaqa_collect_cfg(const AmpYaqaOptions & opts);
std::string       amp_yaqa_collect_tag(const AmpYaqaCollectCfg & cfg);

struct AmpYaqaSummary {
    bool        ok              = false;
    uint32_t    n_tensors       = 0;
    uint32_t    n_full_a            = 0;
    uint32_t    n_moe_shared_full_a = 0;
    uint32_t    n_diag_a            = 0;
    uint32_t    n_moe_diag_a        = 0;
    uint32_t    n_zero_grad     = 0;
    uint64_t    n_spike_clamped = 0;
    double      max_spike_ratio = 1.0;
    uint64_t    n_tok_capped    = 0;   // tokens whose weight the per-token winsorizer reduced
    double      min_n_eff       = 0.0; // smallest per-tensor effective token count (sum h)^2 / sum h^2
    double      median_n_eff    = 0.0;
    double      max_top1_share  = 0.0; // largest single-token share of a tensor's weighted Fisher trace
    double      max_rel_change  = 0.0;
    double      elapsed_sec     = 0.0;
    // Flip-aware margin stream diagnostics (populated only when flip_aware_cal is active):
    uint64_t    n_flip_capped         = 0;
    double      flip_removed_frac     = 0.0; // Max per-tensor fraction of raw flip trace removed by leverage winsorizer
    double      flip_min_n_eff        = 0.0; // Min per-tensor Kish effective token count of margin stream
    double      flip_max_top1_share   = 0.0; // Largest single-token share of margin trace
    double      flip_gate_mass_lt90   = 0.0; // Share of logit-space gate mass at p1 < 0.90
    double      flip_gate_mass_90_99  = 0.0; // Share of logit-space gate mass in [0.90, 0.99)
    double      flip_gate_mass_99_999 = 0.0; // Share of logit-space gate mass in [0.99, 0.999)
    double      flip_gate_mass_gt999  = 0.0; // Share of logit-space gate mass at p1 >= 0.999
    std::string error_msg;
    std::vector<AmpFisherTraceEntry> trace_entries; // populated in trace_only mode (and whenever raw_trace is measured)
};

// Dedicated leverage winsorizer for the flip-aware margin stream (never use the 16x median energy cap on sparse-gated margin draws!).
// Caps per-token Jacobian leverage rho_t = ||g_t||^2 / (2 * sum_v a_v) at cap_mult * gate-weighted median(rho)
// computed strictly over tokens with a nonzero margin gate (2 * sum_v a_v > 0).
struct AmpMarginLeverageCap {
    double   cap_mult      = 16.0;
    size_t   tok_window    = 2048;
    size_t   tok_min_hist  = 64;
    std::vector<std::pair<double, double>> rho_ring; // (capped rho, gate_w = 2*sum(a)) for nonzero-gate tokens ONLY
    size_t   ring_pos      = 0;
    uint64_t n_capped      = 0;
    double   max_ratio     = 1.0;
    double   raw_trace_sum = 0.0;
    double   cap_trace_sum = 0.0;
    double   h_sum         = 0.0;
    double   h_sq_sum      = 0.0;
    double   h_max         = 0.0;

    double n_eff() const { return h_sq_sum > 0.0 ? (h_sum * h_sum) / h_sq_sum : 0.0; }
    double top1_share() const { return h_sum > 0.0 ? h_max / h_sum : 0.0; }
    double removed_frac() const { return raw_trace_sum > 0.0 ? std::max(0.0, 1.0 - cap_trace_sum / raw_trace_sum) : 0.0; }
};

// Computes multiplicative energy scales scale_out[t] in (0, 1] for G [N, M] using leverage rho_t = ||g_t||^2 / two_a[t]
// on tokens with two_a[t] > 0, and optional causal fallback two_a (e.g. max future 2*sum(a)) on upstream tokens with two_a[t] == 0.
uint64_t amp_yaqa_winsorize_margin_leverage(
        AmpMarginLeverageCap & cap,
        const float * G,
        int64_t N,
        int64_t M,
        const double * two_a,
        const double * fallback_two_a,
        float * scale_out,
        uint64_t * n_capped_out = nullptr,
        double * max_ratio_out = nullptr);

// Confidence-gated top-K rival margin Rademacher gradient draw:
//   s_flip[v] = -sqrt(a_v * scale) * r'_v  (for top-K rivals v)
//   s_flip[1] = +sum_v sqrt(a_v * scale) * r'_v
// with union cap sum_v a_v <= 2 * a_2, so E[s_flip] = 0 and E[s_flip s_flip^T] = sum_v (a_v * scale) (e_1 - e_v)(e_1 - e_v)^T.
// Returns effective gate sum (sum_v a_v * scale >= 0), or < 0 on invalid/non-finite input.
double amp_yaqa_sample_margin_grad(
        const float * logits,
        int32_t n_vocab,
        const AmpMarginGate & gate,
        uint64_t rng_seed,
        float * gz_out,
        double * out_gate_sum = nullptr,
        float * out_p1 = nullptr);

// Empirical-Bayes ratio shrinkage for per-expert margin traces:
//   shrunk_flip[e] = (n_e * flip_e + k * ratio_layer * kl_e) / (n_e + k)
// where flip_e and kl_e are per-hit (||g||^2 * ||x||^2) traces and ratio_layer is the layer-wide flip/KL trace ratio.
// Outputs dimensionless expert_margin_trace_out[E] normalized to hit-weighted mean 1.0.
void amp_yaqa_finalize_moe_flip_traces(
        int64_t E,
        const std::vector<double> & expert_flip_gx_acc,
        const std::vector<double> & expert_kl_gx_acc,
        const std::vector<uint64_t> & expert_flip_hits,
        const std::vector<uint64_t> & expert_kl_hits,
        double prior_weight,
        int32_t n_kl_draws,
        std::vector<float> & expert_margin_trace_out);

// Resolve effective flip-aware calibration flag and gate parameters (combining opts with AMP_CAL_FLIP_* env overrides).
void amp_yaqa_effective_flip_cfg(const AmpYaqaOptions & opts, bool & flip_on_out, AmpMarginGate & gate_out);

// Per-tensor microbatch gradient-energy spike cap (default 25x running median after 4 warmup samples).
// Computes e_tok = ||G||_F^2 / T; if e_tok > cap_mult * median, rescales G by sqrt(cap_mult * median / e_tok).
struct AmpGradSpikeCap {
    double              cap_mult    = 25.0;
    size_t              min_samples = 4;
    size_t              max_window  = 256;
    std::vector<double> history;
    uint64_t            n_clamped   = 0;
    double              max_ratio   = 1.0;

    // Per-token winsorizer state (amp_yaqa_winsorize_tok_weights): bounded FIFO of recent token energies and
    // running diagnostics of the capped energies h_t.
    size_t              tok_window   = 2048;
    size_t              tok_min_hist = 64; // below this many recorded tokens the current call's energies join the median
    std::vector<double> tok_ring;
    size_t              tok_ring_pos = 0;
    double              tok_h_sum    = 0.0;
    double              tok_h_sq_sum = 0.0;
    double              tok_h_max    = 0.0;

    double compute_scale(double energy_per_tok);
    double tok_n_eff() const { return tok_h_sq_sum > 0.0 ? (tok_h_sum * tok_h_sum) / tok_h_sq_sum : 0.0; }
    double tok_top1_share() const { return tok_h_sum > 0.0 ? tok_h_max / tok_h_sum : 0.0; }
};

// Returns G untouched (zero-copy) when no spike is triggered; otherwise fills G_buf with scaled G and returns G_buf.data().
const float * amp_apply_grad_spike_cap(
        AmpGradSpikeCap & cap,
        const float * G,
        int64_t T,
        int64_t M,
        std::vector<float> & G_buf);

// Per-token weighted-energy winsorization of token weights w_io [T] for G [T, M]: h_t = w_t * ||g_t||^2 is capped at
// cap.cap_mult * median(h) (median over the running history, joined by this call's tokens while the history is short),
// by scaling w_t alone; other tokens keep their weight. cap.cap_mult <= 1 leaves the weights unchanged but still
// records diagnostics. Returns the number of tokens capped in this call.
uint64_t amp_yaqa_winsorize_tok_weights(
        AmpGradSpikeCap & cap,
        const float * G,
        int64_t T,
        int64_t M,
        float * w_io,
        uint64_t * n_tok_capped_out = nullptr,
        double * max_tok_ratio_out = nullptr);

// Inverse Cholesky factor of the damped input factor: with B_n = sym(B) / mean(diag(B)) and B_d = B_n + damp * I,
// writes lower-triangular row-major Y = L^-1 [K, K] (FP32) where B_d = L L^T, so Y^T Y = B_d^-1 and ||Y x||^2 = x^T B_d^-1 x.
// FP64 Cholesky; a growing ridge is added only if B_d is not numerically SPD.
// Uses the GPU when use_gpu is set and CUDA is available, else a multi-threaded blocked CPU factorization.
bool amp_damped_spd_inv_chol_f64_to_f32(
        const double * B,
        int64_t K,
        double damp,
        std::vector<float> & Y_f32,
        int n_threads = 1,
        bool use_gpu = false);

// Explicit inverse B_d^-1 = Y^T Y of the same damped matrix, FP32 row-major [K, K].
bool amp_invert_damped_spd_f64_to_f32(
        const double * B_norm,
        int64_t K,
        double damp,
        std::vector<float> & B_inv_f32,
        int n_threads = 1);

// Bounded square-root row-weight shrinkage: w_r = clamp(0.5 + 0.5 * sqrt(a_r / mean), lo, hi), renormalized to mean 1.0.
// Prevents extreme dynamic-range row-weight overfitting (e.g. 1e6:1 raw diag(H_out)) while preserving gentle row emphasis.
void amp_yaqa_shrink_row_weights(
        const float * raw_rows,
        int64_t M,
        float * out_rows,
        double lo = 0.5,
        double hi = 2.0);

// Caps extreme row outliers at cap_mult * median (default 10x) before sensitivity aggregation.
uint64_t amp_yaqa_cap_row_outliers(std::vector<float> & rows, double cap_mult = 10.0);

// Pure helpers for multi-draw Fisher score estimation & MoE per-expert diag(H_out) finalization.
// Writes `n_draws` independent single-draw score vectors [n_draws, n_vocab] into `gz_out` (stride `n_vocab`),
// guaranteeing zero 1/D trace bias and exact variance scaling across independent backward sweeps.
double amp_yaqa_sample_fisher_grad_full(
        const float * logits,
        int32_t n_vocab,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out);

double amp_yaqa_sample_fisher_grad_sparse(
        const float * logits,
        int32_t n_vocab,
        AmpYaqaTarget target,
        int32_t sampler_top_k,
        double sampler_temp,
        double sampler_top_p,
        double sampler_min_p,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out);

// Rademacher-sqrt-Fisher score draws (same layout/contract as the categorical samplers above): for each draw
// s = sqrt(p) .* r - (sqrt(p) . r) p, so E[s] = 0 and E[s s^T] = diag(p) - p p^T exactly. Returns the token entropy
// -sum p log p (>= 0), or < 0 on invalid input. The sparse variant uses the EAR50/SAMPLER20 support and temperature.
double amp_yaqa_sample_rademacher_grad_full(
        const float * logits,
        int32_t n_vocab,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out);

double amp_yaqa_sample_rademacher_grad_sparse(
        const float * logits,
        int32_t n_vocab,
        AmpYaqaTarget target,
        int32_t sampler_top_k,
        double sampler_temp,
        double sampler_top_p,
        double sampler_min_p,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out);

void amp_yaqa_finalize_moe_diag_rows(
        int64_t E,
        int64_t M,
        const std::vector<double> & A_acc,
        const std::vector<uint64_t> & expert_hits,
        std::vector<float> & out_em,
        bool align_outputs = true,
        double prior_weight = 64.0,
        int32_t hits_per_event = 1,
        std::vector<float> * expert_trace_out = nullptr,
        std::vector<float> * expert_freq_out = nullptr,
        const std::vector<uint64_t> * freq_hits_override = nullptr,
        const std::vector<double> * expert_w_sum = nullptr,
        const std::vector<double> * expert_w2_sum = nullptr);

// Finalize v5 MoE shared full [M, M] output curvature matrix (symmetrize + unit mean diagonal)
// alongside empirical-Bayes shrunk per-expert trace and normalized routing hit frequency.
bool amp_yaqa_finalize_moe_shared_full_a(
        int64_t E,
        int64_t M,
        std::vector<double> & A_acc_io,
        const std::vector<double> & expert_trace_acc,
        const std::vector<uint64_t> & expert_hits,
        double prior_weight,
        int32_t hits_per_event,
        std::vector<float> * expert_trace_out = nullptr,
        std::vector<float> * expert_freq_out = nullptr,
        const std::vector<uint64_t> * freq_hits_override = nullptr);

AmpYaqaSummary amp_run_yaqa_collection(const AmpYaqaOptions & opts);

// Tag of the sparse-attention / NemoChonk backward policy read from AMP_YAQA_REQUIRE_MASK, AMP_YAQA_M5_OPS and
// AMP_YAQA_MAX_MASK_ELEMS; empty when the M5 policy is off. Part of the YAQA cache key.
std::string amp_yaqa_mask_policy_tag();

std::string amp_compute_yaqa_cache_hex(
        const std::array<uint8_t, 32> & model_sha,
        const std::array<uint8_t, 32> & cal_toc_sha,
        const AmpYaqaOptions & opts);

static constexpr uint32_t AMPYAQ_VERSION_V1 = 1u;
static constexpr uint32_t AMPYAQ_VERSION_V2 = 2u; // v2 adds int64_t E + a_is_diag mode 2 ([E, M] MoE diag H_out)
static constexpr uint32_t AMPYAQ_VERSION_V3 = 3u; // v3 adds TOC raw_trace + MoE [E] expert_trace & [E] expert_freq
static constexpr uint32_t AMPYAQ_VERSION_V4 = 4u; // v4 appends combined external PLE SHA-256 + byte size to TOC
static constexpr uint32_t AMPYAQ_VERSION_V5 = 5u; // v5 adds a_is_diag mode 3 (MoE shared full triu(A_shared [M,M]) + [E] trace/freq)
static constexpr uint32_t AMPYAQ_VERSION_V6 = 6u; // v6 adds TOC raw_flip_trace, MoE [E] expert_margin_trace_f32, and MarginGate trailer
static constexpr uint32_t AMPYAQ_VERSION    = AMPYAQ_VERSION_V6;

// Atomic standalone writer for .ampyaqa v5/v6 files (write_v6=false emits exact v5 layout; write_v6=true emits v6).
bool amp_yaqa_write_factors_file(
        const std::string & out_path,
        uint64_t model_file_size,
        const std::array<uint8_t, 32> & model_sha256,
        uint64_t ple_file_size,
        const std::array<uint8_t, 32> & ple_sha256,
        const std::vector<AmpYaqaFactor> & factors,
        bool write_v6,
        const AmpMarginGate * gate_opt = nullptr,
        std::string * err = nullptr);

class AmpYaqaReader {
public:
    AmpYaqaReader() = default;
    ~AmpYaqaReader();

    bool open(const std::string & path, std::string * err = nullptr);
    void close();

    const std::array<uint8_t, 32> & model_sha256() const { return model_sha256_; }
    const std::array<uint8_t, 32> & ple_sha256() const { return ple_sha256_; }
    const std::array<uint8_t, 32> & toc_sha256() const { return toc_sha256_; }
    uint64_t model_file_size() const { return model_file_size_; }
    uint64_t ple_file_size() const { return ple_file_size_; }
    uint32_t version() const { return version_; }
    bool has_flip_aware() const { return has_flip_aware_; }
    const AmpMarginGate & margin_gate() const { return margin_gate_; }
    bool has_tensor(const std::string & name) const;
    bool tensor_has_full_a(const std::string & name) const;
    bool tensor_has_diag_a(const std::string & name) const;
    bool tensor_has_moe_diag_a(const std::string & name) const;
    bool tensor_has_moe_shared_full_a(const std::string & name) const;
    bool tensor_has_b(const std::string & name) const;
    int64_t tensor_n_experts(const std::string & name) const;
    double tensor_raw_trace(const std::string & name) const;
    double tensor_raw_flip_trace(const std::string & name) const;
    double tensor_mean_w2(const std::string & name) const;
    std::vector<std::string> tensor_names() const;
    bool load_factor(const std::string & name, AmpYaqaFactor & out, std::string * err = nullptr) const;

private:
    struct TocEntry {
        std::string             name;
        int64_t                 M              = 0;
        int64_t                 K              = 0;
        int64_t                 E              = 1;
        uint8_t                 a_is_diag      = 0; // 0=full [M,M], 1=2D diag [M], 2=3D MoE diag [E,M], 3=3D MoE shared full [M,M]+meta
        bool                    has_b          = false;
        double                  raw_trace      = 0.0;
        double                  raw_flip_trace = 0.0;
        double                  mean_w2        = 0.0;
        uint64_t                file_off       = 0;
        uint64_t                byte_size      = 0;
        std::array<uint8_t, 32> sha256{};
    };
    uint32_t                                 version_         = 0;
    bool                                     has_flip_aware_  = false;
    AmpMarginGate                            margin_gate_;
    std::string                              path_;
    uint64_t                                 file_size_       = 0;
    uint64_t                                 model_file_size_ = 0;
    uint64_t                                 ple_file_size_   = 0;
    std::array<uint8_t, 32>                  model_sha256_{};
    std::array<uint8_t, 32>                  ple_sha256_{};
    std::array<uint8_t, 32>                  toc_sha256_{};
    std::vector<TocEntry>                    toc_;
    std::unordered_map<std::string, size_t>  name_to_idx_;
};

#ifdef GGML_USE_CUDA
// GPU FP64 blocked Cholesky of the SPD matrix A [K, K] (row-major, symmetric) and its inverse factor:
// writes Y = L^-1 (row-major lower, FP64) where A = L L^T. Returns 1 on success, 0 if A is not SPD, -1 on CUDA error.
int amp_yaqa_cuda_chol_inverse_f64(const double * A_host, int64_t K, double * Y_host);

// Fast CUDA helpers for YAQA Kronecker accumulation & reverse-mode linear VJP (in amp_yaqa_cuda.cu).
bool amp_yaqa_cuda_gemm_nt(
        const float * A_host, int64_t M, int64_t K, // [M, K] row-major
        const float * B_host, int64_t N,            // [N, K] row-major -> C = A @ B^T [M, N]
        float * C_host);

bool amp_yaqa_cuda_gemm_nn(
        const float * A_host, int64_t M, int64_t K, // [M, K] row-major
        const float * B_host, int64_t N,            // [K, N] row-major -> C = A @ B [M, N]
        float * C_host,
        bool accumulate = false);

bool amp_yaqa_cuda_weighted_syrk_f64(
        const float * X_host,   // [T, D] row-major
        const float * w_host,   // [T] non-negative token weights (or nullptr for uniform 1.0)
        int64_t T, int64_t D,
        double * acc_full_f64); // [D, D] full symmetric FP64 accumulator; unchanged when it returns false
// Test hook for the transactional syrk: n >= 0 fails before tile n, -1 disarms, -2 reads the current value.
int amp_yaqa_cuda_test_syrk_fail_after(int n);

// GPU-resident FP64 accumulator API for Pass-2 weighted outer products (avoids 177 MB/call D2H + host RMW).
// Accumulates upper triangle on GPU into an entry keyed by `key`; finalize symmetrizes and copies/adds back to host.
bool amp_yaqa_cuda_acc_weighted_outer_f64(
        const void * key,
        const float * X_host,   // [T, D] row-major
        const float * w_host,   // [T] non-negative token weights (or nullptr for uniform 1.0)
        int64_t T, int64_t D);
bool amp_yaqa_cuda_acc_has(const void * key);
bool amp_yaqa_cuda_acc_finalize_f64(
        const void * key,
        double * acc_full_f64,
        int64_t D,
        bool add_to_host);
void amp_yaqa_cuda_acc_clear();

// In-place CUDA scale-header patcher for AITk / AIF25_V3 / AIF35_V3 / AI65NL / AI8H / all 8 Vernier (AITVL) formats.
// hdr_kind: 0 = standard 32B d[16] at offset 0; 1 = AI65NL alternating 1664/0; 2 = AI8H 64B uint32 ds[16] (low 16 bits);
//           3 = Vernier FP16 d[16] at tail_off (AIT175V/AIT2V/AIT3V/AIT3V2, n_sp=1);
//           4 = Vernier FP16 d[16][n_seg] row-major at tail_off (AIT25V, n_sp=n_seg);
//           5 = Vernier FP32 d[16] at tail_off (AIT25V2/AIT35V/AIT35V2, n_sp=1).
bool amp_yaqa_cuda_patch_v3_scales_ex(
        void * dev_tensor_ptr,
        const void * d0_host,         // uint16_t* for hdr_kind 0..4; uint32_t* (FP32 bits) for hdr_kind 5
        const float * row_mul_host,   // [n_slabs * 16] per-row positive multipliers
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        size_t tail_off,
        int hdr_kind);

bool amp_yaqa_cuda_patch_v3_scales(
        void * dev_tensor_ptr,
        const uint16_t * d0_u16_host, // [n_slabs * n_sp * 16] original FP16 scales
        const float * row_mul_host,   // [n_slabs * 16] per-row positive multipliers
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        int hdr_kind);

// Resident GPU FP16 weight cache for W(delta) = diag(mul) * W0 (zero per-sequence weight dequant/H2D).
bool amp_yaqa_cuda_wcache_has(const void * key);
bool amp_yaqa_cuda_wcache_put_f32_as_fp16(const void * key, const float * W_host, int64_t M, int64_t K);
void amp_yaqa_cuda_wcache_clear();
bool amp_yaqa_cuda_wcache_mul_mat_bwd(
        const void * key,
        const float * g_out_host,     // [T, M] row-major
        const float * row_mul_host,   // [M] or nullptr
        int64_t T, int64_t M, int64_t K,
        float * g_in_host);           // [T, K] row-major

// Direct on-GPU dequant (Q8_0/F16/BF16/F32 and all AmpInt+ v3 formats) + cublasSgemm backward.
// Accepts both VRAM-resident device pointers and host-resident tensors (via slice H2D staging).
bool amp_yaqa_cuda_direct_mul_mat_bwd(
        int ggml_type_id,
        const void * dev_w_ptr,
        const float * g_out_host,     // [T, M] row-major
        int64_t T, int64_t M, int64_t K,
        float * g_in_host);           // [T, K] row-major

// Device-pointer version: d_g_out [T, M] and d_g_in [T, K] stay 100% resident on GPU (zero H2D/D2H bounce).
// `stream_ptr` is an optional cudaStream_t (nullptr = default stream).
bool amp_yaqa_cuda_direct_mul_mat_bwd_dev(
        int ggml_type_id,
        const void * dev_w_ptr,
        const float * d_g_out,
        int64_t T, int64_t M, int64_t K,
        float * d_g_in,
        void * stream_ptr = nullptr);

// Direct on-GPU dequant (Q8_0/F16/BF16/F32 and all AmpInt+ v3 formats) + cublasSgemm backward for active
// 3D MoE experts packed contiguously by expert (supports both VRAM-resident and host-resident expert stacks).
bool amp_yaqa_cuda_direct_mul_mat_id_bwd(
        int ggml_type_id,
        const void * dev_w_ptr,
        int64_t M, int64_t K, int64_t E,
        size_t expert_byte_stride,
        const int32_t * active_exps,
        const int64_t * exp_offsets,
        int64_t n_active,
        const float * g_ex_all_host,  // [exp_offsets[n_active], M]
        float * gin_ex_all_host);     // [exp_offsets[n_active], K]

// Device-pointer version for MoE experts: d_g_ex_all [total_ns, M] and d_gin_ex_all [total_ns, K] stay on GPU.
bool amp_yaqa_cuda_direct_mul_mat_id_bwd_dev(
        int ggml_type_id,
        const void * dev_w_ptr,
        int64_t M, int64_t K, int64_t E,
        size_t expert_byte_stride,
        const int32_t * active_exps,
        const int64_t * exp_offsets,
        int64_t n_active,
        const float * d_g_ex_all,
        float * d_gin_ex_all,
        void * stream_ptr = nullptr);

// Fused on-GPU tail-lumped KL / smooth EAR logit gradient + optional post_chain (logit scale + tanh softcap) + lm_head backward.
// Optional raw_u_dev_ptr / raw_u_host_ptr supply exact pre-post-chain logits u [T, u_stride] so post_chain backward
// never loses precision via atanh(y/c) near saturation.
bool amp_yaqa_cuda_logit_grad_and_lm_head(
        const float * const * logit_ptrs_host,
        const AmpReverseTape::CudaLogitTargets & targets,
        int lm_head_type_id,
        const void * lm_head_dev_ptr,
        int64_t K_embd,
        float * G_embd_host,          // [T, K_embd] row-major
        double * loss_sum_out,
        float * g_scale_out_host = nullptr, // Optional [V]: accumulates sum_t tw[t] * g_u[t,r] * u[t,r]
        const std::vector<AmpLogitPostOp> * post_chain = nullptr,
        bool * scale_grad_valid_out = nullptr,
        const float * raw_u_dev_ptr = nullptr,
        const float * raw_u_host_ptr = nullptr,
        int64_t raw_u_stride = 0);

// Standalone GPU logit post-chain backward (for direct GPU vs CPU parity testing).
bool amp_yaqa_cuda_logit_post_chain_backward(
        const std::vector<AmpLogitPostOp> & ops,
        const float * logits_host,
        float * g_host,
        int64_t n_tok,
        int64_t n_vocab,
        float * g_scale_out_host = nullptr,
        bool * scale_grad_valid_out = nullptr,
        const float * raw_u_host = nullptr,
        int64_t raw_u_stride = 0);

// A supplied mask defines visibility in physical KV order. Without one, use causal visibility through pos_off + qi.
// Keys and values before pos_off are constant. For wrapped caches pass 0 and gather writable slots via SET_ROWS.
bool amp_yaqa_cuda_flash_attn_bwd(
        const float * Q_host,         // [n_h, T, d]
        const float * K_host,         // [n_h_kv, kv_len, d]
        const float * V_host,         // [n_h_kv, kv_len, dv]
        const float * mask_host_opt,  // [T, kv_len] or nullptr
        const float * g_out_host,     // [T, n_h, dv]
        int64_t T, int64_t kv_len,
        int64_t n_h, int64_t n_h_kv,
        int64_t d, int64_t dv,
        float scale,
        int64_t pos_off,
        float * gq_host,
        float * gk_host,
        float * gv_host,
        float softcap = 0.0f,
        float max_bias = 0.0f);

// GPU Pass-A teacher top-K extraction: computes exact FP64 max/lse + collects <= max_cand top-logit candidates per token.
// Returns false on CUDA error; sets overflow_out[t]=1 on rare pathological flat distributions for exact CPU fallback.
struct AmpCudaTeacherTopKOut {
    std::vector<float>   mx;            // [T]
    std::vector<double>  inv_se;        // [T]
    std::vector<int32_t> cand_counts;   // [T]
    std::vector<uint8_t> overflow;      // [T]
    std::vector<int32_t> cand_ids;      // [T * max_cand]
    std::vector<float>   cand_vals;     // [T * max_cand] (raw logits)
    int32_t              max_cand = 2048;
};
bool amp_yaqa_cuda_extract_teacher_topk(
        const float * const * logit_ptrs_host,
        int32_t T,
        int32_t n_vocab,
        int32_t top_k_cap,
        AmpCudaTeacherTopKOut & out);

// GPU validation batch evaluator: computes exact loss (mode 0/1/2), val_kl (teacher top-256), EAR@50,
// and extracts exact student top-K (top_k <= 64) logits/IDs for exact host sampler_ear.
struct AmpCudaValBatchOut {
    std::vector<double>  loss;          // [T]
    std::vector<double>  kl;            // [T]
    std::vector<double>  ear50;         // [T]
    std::vector<int32_t> stu_top_ids;   // [T * top_k]
    std::vector<float>   stu_top_vals;  // [T * top_k]
    std::vector<uint8_t> stu_overflow;  // [T] (rare flat fallback)
};
bool amp_yaqa_cuda_eval_val_batch(
        const float * const * logit_ptrs_host,
        const AmpReverseTape::CudaLogitTargets & loss_targets,
        const std::vector<int32_t> & kl_offsets,   // [T + 1] (top-256 teacher IDs/probs)
        const std::vector<int32_t> & kl_ids,
        const std::vector<float> &   kl_probs,
        const std::vector<float> &   kl_p_tail,    // [T]
        const std::vector<float> &   t_lshift50,   // [T * 50] teacher shifted logits (padded with -1e30)
        const std::vector<int32_t> & t_ids50,      // [T * 50] teacher IDs (padded with -1)
        const std::vector<int32_t> & t_n50,        // [T]
        int32_t sampler_top_k,
        AmpCudaValBatchOut & out);

// GPU elementwise backward kernels for hot Pass-B ops (zero persistent VRAM, reuses YaqaScratch).
bool amp_yaqa_cuda_rms_norm_bwd(
        const float * x_host, const float * g_out_host,
        int64_t n_rows, int64_t K, float eps,
        float * gx_host);

bool amp_yaqa_cuda_glu_split_bwd(
        const float * gate_host, const float * up_host, const float * g_out_host,
        int64_t nel, int glu_op,
        float * g_gate_host, float * g_up_host,
        float alpha = 1.702f, float limit = 0.0f);

bool amp_yaqa_cuda_mul_eq_bwd(
        const float * x0_host, const float * x1_host, const float * g_out_host,
        int64_t nel,
        float * g0_host, float * g1_host);

bool amp_yaqa_cuda_mul_1d_bwd(
        const float * x0_host, const float * w1_host, const float * g_out_host,
        int64_t n_rows, int64_t s0,
        float * g0_host, float * gw_host);
#endif

} // namespace amp
