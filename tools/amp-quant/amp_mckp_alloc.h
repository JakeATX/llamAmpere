#pragma once

#include "amp_cal_format.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace amp {

class AmpYaqaReader;

struct AmpAllocTensorInfo {
    std::string name;
    int64_t     ne[4]      = { 0, 0, 1, 1 };
    ggml_type   src_type   = GGML_TYPE_BF16;
    uint64_t    src_nbytes = 0;     // >0: exact source ggml_nbytes(t), preserving 4D payload size when kept verbatim
    int32_t     layer_idx  = -1;
    uint32_t    role_flags = AMP_ROLE_NONE;
    bool        is_moe_3d  = false;
    bool        is_linear  = false; // True if executed in MUL_MAT / MUL_MAT_ID (or eligible 2D/3D weight)
    bool        observed   = true;  // False when a .ampcal topology exists but the calibration graph never ran this tensor
    uint64_t    external_fixed_bytes = 0; // >0: [M5] the caller owns this tensor's layout (per-expert hot/cold plan); it never
                                          // enters the MCKP ladder and counts exactly this many bytes (already padded by the caller)
};

// True for tensors of a never-calibrated (MTP/nextn) layer that --always-on-ai8h may encode without a Hessian:
// routed experts, attention, shared experts, ssm. Lookup tensors (embed_tokens, GET_ROWS) are NOT eligible.
bool amp_unobserved_encodable_name(const std::string & name);

struct AmpKvCacheProfile {
    uint32_t n_layers_total   = 0;
    uint32_t n_layers_kv      = 0; // Attention layers holding KV cache (full + SWA)
    uint32_t n_layers_full_kv = 0;
    uint32_t n_layers_swa_kv  = 0;
    uint32_t n_layers_recr    = 0; // Recurrent (GDN / SSM / Mamba) layers (fixed tiny state)
    uint32_t n_head_kv_rep    = 0;
    uint32_t key_dim          = 128;
    uint32_t val_dim          = 128;
    uint32_t kv_lora_rank     = 0;
    uint64_t kv_cache_bytes   = 0; // Exact SJ-KVaRN 4/4 KV + recurrent state bytes at target_ctx
};

enum AmpLatentFormat : uint8_t {
    AMP_LATENT_FMT_AUTO   = 0, // Default: safe floor >= 6.5 bpw (AI65NL/AI8H ladder), reserved before expert budgeting
    AMP_LATENT_FMT_AI65NL = 1, // Pin shared MoE bottlenecks to AI65NL (6.625 bpw)
    AMP_LATENT_FMT_AI8H   = 2, // Pin shared MoE bottlenecks to AI8H   (8.250 bpw)
    AMP_LATENT_FMT_BF16   = 3, // Pin shared MoE bottlenecks to source precision (BF16/F16/F32)
    AMP_LATENT_FMT_OFF    = 4, // Disable shared MoE bottleneck protection (legacy A/B control)
};

// Tri-state control for individual always-active bottleneck pin classes.
enum AmpPinToggle : uint8_t {
    AMP_PIN_AUTO = 0, // Follow VRAM / bpw tier policy when pin_bottlenecks is enabled
    AMP_PIN_ON   = 1, // Force pin active regardless of tier (still respects shape/no-upsample guards)
    AMP_PIN_OFF  = 2, // Explicitly opt out of this pin class
};

// Resolved VRAM / bpw protection tier for always-active non-expert bottlenecks.
enum AmpBottleneckTier : uint8_t {
    AMP_BOTTLENECK_TIER_NONE   = 0, // < 10 GB / < 2.5 bpw: no automatic bottleneck pins
    AMP_BOTTLENECK_TIER_10G    = 1, // 10 GB / [2.5, 3.5) bpw: shexp -> BF16, attn/GDN -> AI65NL (KV-only on large-attn dense)
    AMP_BOTTLENECK_TIER_12G    = 2, // 12 GB / [3.5, 4.2) bpw: + hc_* -> BF16, lm_head -> AI8H, attn/GDN -> AI65NL
    AMP_BOTTLENECK_TIER_16_24G = 3, // 16-24 GB / [4.2, 5.5) bpw: + attn/GDN -> AI8H
    AMP_BOTTLENECK_TIER_32G    = 4, // 32 GB+ / >= 5.5 bpw: + attn/GDN -> BF16
};

struct AmpAllocOptions {
    double      target_bpw         = 4.0;  // Used when target_total_bytes == 0
    uint64_t    target_total_bytes = 0;    // Explicit GGUF file budget, including host tables and header reserve
    uint64_t    vram_target_mib    = 0;    // >0: auto-compute safe budget for this GPU VRAM cap (e.g. 24576, 12288, 8192)
    uint32_t    target_ctx         = 262144;
    bool        headed             = true; // Small cards: headed (-1024 MiB) vs headless (-500 MiB)
    bool        host_embd          = false; // token_embd.weight is a host lookup table
    bool        embd_bf16          = false; // require a BF16 token embedding, kept verbatim
    bool        embd_q8            = true; // Default Q8_0 for token_embd.weight (never slab16!)
    bool        embd_q6k           = false; // Optional Q6_K for token_embd.weight (--embd-q6k / --embd-fmt q6_k; falls back to Q8_0/KEEP if K%256!=0)
    bool        pair_swiglu        = true; // Enforce ffn_gate == ffn_up bit-width (guardrail)
    bool        unpair_swiglu_hi   = false; // Allow independent ffn_gate/ffn_up bit-widths when est_target_bpw >= 4.0 (--unpair-swiglu-hi)
    bool        protect_early      = true; // Dense early layers follow the attention floor. MoE uses separate routed and shared floors.
    bool        protect_early_moe  = false; // Override (--protect-early-moe): enforce protect_early >= 4-bit floor on blk.0..7 3D routed MoE experts even at <= 3.7 bpw
    bool        protect_final      = true; // Protect final 2 trunk layers (blk.N_trunk-2..N_trunk-1): >= 4-bit at >=3.2 bpw; >= 5-bit (>= AI65NL on down/out) at >=5.2 bpw
    bool        protect_head       = true; // Enforce >= 5-bit on output.weight & MTP head (>= 6.5 bpw AI65NL/Q6_K with --embd-q6k/--always-on-ai8h at >=5.0 bpw)
    bool        allow_aif25        = true; // Allow 2.56 bpw AIF25_V3 on low-budget (<3.5 bpw) allocations
    bool        allow_aif35        = true; // Allow 3.56 bpw AIF35_V3 to bridge the 3.0 -> 4.0 bpw cliff
    bool        allow_ait3         = true; // Allow <4-bit rungs (AIT3_U/AIT2_U2/AIF25_V3) on the MCKP ladder (--no-ait3 sets false)
    bool        allow_ait4v        = true;  // AIT4V_U2_512 (4.03125 bpw) on the MCKP ladder (--no-ait4v removes it)
    bool        preserve_native_fp4 = false; // Keep native NVFP4/MXFP4 source tensors verbatim when true
    bool        mckp_allow_passthrough_fp4 = false; // Score native NVFP4/MXFP4 pass-through at 0.0 quantization error on the MCKP ladder
    double      expert_kld_weight  = 1000.0; // with always_on_ai8h (and !experts_ai8h): routed-expert sensitivity multiplier so always-on tensors trim AI8H->AI65NL before calibrated experts drop below AI65NL
    bool        always_on_ai8h     = false; // Fixed AI8H (8.25 bpw) for structural/MTP non-FFN linears; calibrated non-FFN linears (attn, ssm_out, output, latent/routed proj) choose AI65NL vs AI8H; bulk FFN (MoE _exps and dense ffn_{gate,up,down}) stays on main ladder.
    bool        experts_ai8h       = false; // Allow AI8H (8.25 bpw) as a top rung on the MoE expert MCKP ladder (uses true sensitivity weight 1.0)
    bool        quant_unobserved   = true;  // Default ON: quantize unobserved non-lookup 2D/3D weights (e.g. MTP layer) to AI65NL (FFN/experts) / Q8_0 or AI8H (non-FFN) instead of wasting BF16 bytes
    bool        protect_agentic    = false; // Umbrella compounding-drift protection: implies keep_routers_f32, keep_indexers_bf16, keep_hc_shexp_q8, and protects recurrent/GDN projections >= 6.5 bpw (at >= 4.0 bpw)
    bool        keep_routers_f32   = false; // Keep MoE routers (ffn_gate_inp) in unquantized source precision (F32/BF16) instead of Q8_0
    bool        keep_indexers_bf16 = false; // Keep sparse/Lightning indexers (index_*/indexer.*) in unquantized source precision (BF16/F16/F32)
    bool        m5_ssm_attn_mixer  = false; // [M5] layers that own ssm_* tensors carry their linear-attention mixer as attn_*: those count as GDN projections; mixer, router, latent and output-head matrices (no 8-bit scales in the source) form their own YAQA sensitivity group
    bool        keep_structural_full = false; // [M5] every STRUCTURAL / router tensor (hc_*, ssm alpha/beta/conv, indexers, <2M-element) stays in source precision (never Q8_0/AI8H)
    bool        keep_hc_shexp_q8   = false; // Under --always-on-ai8h, keep hc_* and _shexp in Q8_0 to preserve Qwen 4 dense Q8 fast paths
    uint32_t    n_layers_total     = 0;
    uint32_t    n_layers_trunk     = 0;    // >0: trunk block_count excluding appended MTP/NextN layers (for final-layer protection)
    uint32_t    n_layers_kv        = 0;    // Attention layers holding KV cache (for VRAM budgeting)
    uint32_t    n_head_kv          = 0;
    uint32_t    head_dim           = 128;
    uint64_t    kv_cache_bytes_exact = 0;  // >0: exact per-layer hybrid/SWA/MLA KV cache bytes from GGUF metadata
    bool        moe_bucket_auto      = false; // Joint per-layer 2-bucket search inside MCKP (evaluates unsplit + 2-bucket choices)
    std::unordered_map<int32_t, std::vector<double>> moe_layer_expert_scores; // Optional per-layer expert energy/routing scores
    uint64_t    header_reserve_bytes   = 16ULL * 1024ULL * 1024ULL; // GGUF header + tensor directory reserve; the encoder raises it to the real input metadata size + the new descriptors
    bool        allow_positional_split = false; // an importance-ordered split with no usable per-expert scores falls back to expert-ID order ONLY when true (loud)
    AmpLatentFormat latent_fmt         = AMP_LATENT_FMT_AUTO; // Shared MoE bottleneck target format (--latent-fmt)
    std::string arch;                  // Model general.architecture (used by format policy table, e.g. Inkling override)
    bool        allow_exp_formats      = false; // Allow experimental formats (--allow-exp-formats)
    bool        expert_cache_target    = false; // True when target uses runtime MoE expert cache (guards AIF35 off routed experts)
    bool        allow_aif35_experts    = false; // Override: allow AIF35_V3/_128 on routed experts even with expert caching
    bool        require_measured_probes = false; // Fail closed when observed allocatable tensors have missing probe records
    bool        allow_flat_sens        = false; // Explicit opt-in (--allow-flat-sens) to bypass require_measured_probes
    // Optional external per-weight sensitivity map (exact tensor name or projection group name -> s_i >= 0),
    // e.g. from Stage-1 trace-only Fisher or forward perturbation probes (--sens-file). Reaches the actual MCKP optimizer!
    std::unordered_map<std::string, double> sens_override;
    // Always-active non-expert bottleneck protection pins (opt-in via --pin-bottlenecks, opt-out per class).
    bool         pin_bottlenecks = false;        // Enable tiered pins for shared_expert, hc_*, lm_head, and attn/GDN
    AmpPinToggle pin_shexp_bf16  = AMP_PIN_AUTO; // shared_expert projections -> source BF16 on >= 10 GB / >= 2.5 bpw
    AmpPinToggle pin_hc_bf16     = AMP_PIN_AUTO; // hyper_connection (hc_*) projections -> source BF16 on >= 12 GB / >= 3.5 bpw
    AmpPinToggle pin_head_ai8h   = AMP_PIN_AUTO; // lm_head (output.weight) -> AI8H on >= 12 GB / >= 3.5 bpw
    AmpPinToggle pin_attn_tier   = AMP_PIN_AUTO; // attn & GDN: AI65NL (10-12 GB) -> AI8H (16-24 GB) -> BF16 (>= 5.5 bpw / 32 GB+)
    // Explicit per-tensor target overrides (--tensor-type <name>=<type>); highest precedence over auto pins & floors.
    std::unordered_map<std::string, ggml_type> tensor_type_overrides;
    // Flip-aware linear objective weight lambda_90 (dKL + lambda_90 * dFlip_p90) using AMPYAQ v6 raw_flip_trace.
    // Default 0.0 keeps MCKP allocation bit-identical to KL-only mode.
    // Fail-closed guard: when flip_require_mode_a_rho is true (default), any layer missing from flip_layer_rho
    // or with Spearman rho < 0.6 automatically gets lambda_90 = 0.0.
    double                              flip_lambda_90          = 0.0;
    bool                                flip_require_mode_a_rho = true;
    std::unordered_map<int32_t, double> flip_layer_rho; // Per-layer Mode-A Q_flip vs Mode-B Spearman rho (< 0.6 zeros lambda_90)
};

// [B2] Static 2-bucket fixed-stride hot/cold expert split plan for one MoE layer.
struct AmpMoeBucketPlan {
    int32_t               layer_idx   = -1;
    int64_t               n_expert    = 0;
    int64_t               n_hot       = 0;
    int64_t               n_cold      = 0;
    ggml_type             t_hot       = GGML_TYPE_COUNT;
    ggml_type             t_cold      = GGML_TYPE_COUNT;
    std::vector<uint16_t> perm; // bit15=is_cold (0=hot, 1=cold), bits0..14=local slot
    // Optional per-tensor resolved (t_hot, t_cold) for layers with mismatched K_gate vs K_down divisibility
    std::unordered_map<std::string, std::pair<ggml_type, ggml_type>> per_tensor_types;
    std::string           order_source;   // what ordered the buckets: "routed-count scores", "pick file" or "POSITIONAL (expert-ID order)"
};

// One allocatable MCKP item as the floors, guards, shape checks and source caps left it: its tensors (one, or a matched
// SwiGLU pair) and every candidate, for a downstream allocator that must keep the same constraints.
struct AmpAllocItem {
    std::vector<std::string>            names;
    std::vector<double>                 base_sens; // per tensor: predicted KLD per unit relative MSE
    std::vector<std::vector<ggml_type>> types;     // [choice][tensor], ascending bytes
    std::vector<std::vector<double>>    kld;       // [choice][tensor]
    std::vector<uint64_t>               bytes;     // [choice], 32-byte aligned per tensor
    size_t                              chosen       = 0;
    uint64_t                            chosen_bytes = 0;     // budget bytes of the chosen candidate (bucket items too)
    bool                                bucket_split = false; // a --moe-bucket-auto layer item: no candidates exported
};

struct AmpAllocResult {
    bool                                        ok = false;
    std::unordered_map<std::string, ggml_type>  target_types;
    std::unordered_map<int32_t, AmpMoeBucketPlan> auto_bucket_plans; // Populated for layers split by --moe-bucket-auto
    uint64_t                                    host_bytes      = 0; // included in fixed_bytes only for explicit file budgets
    uint64_t                                    fixed_bytes     = 0;
    uint64_t                                    alloc_bytes     = 0;
    uint64_t                                    total_bytes     = 0;
    uint64_t                                    external_fixed_bytes = 0; // [M5] expert bytes the caller pinned (part of fixed_bytes)
    uint64_t                                    min_alloc_bytes = 0; // allocatable tensors at their protection floors
    uint64_t                                    max_alloc_bytes = 0; // allocatable tensors at the top rung
    uint64_t                                    budget_bytes    = 0;
    double                                      effective_bpw     = 0.0;
    double                                      est_total_kld     = 0.0;
    double                                      alloc_param_count = 0.0;
    bool                                        explicit_budget   = false;
    std::unordered_map<std::string, uint32_t>   format_counts;
    std::unordered_map<std::string, double>     min_bpw_floors;
    std::unordered_set<std::string>             fixed_tensors;
    std::unordered_set<std::string>             bottleneck_pinned_tensors; // Auto-pinned by pin_bottlenecks (overridable by --plan-file)
    std::vector<std::string>                    bottleneck_demotions;      // AUTO-pin backoff steps taken to fit tight explicit budgets
    AmpBottleneckTier                           bottleneck_tier = AMP_BOTTLENECK_TIER_NONE;
    std::vector<AmpAllocItem>                   items;
    uint64_t                                    alloc_budget_bytes = 0; // bytes the allocatable items may use
    std::unordered_set<int32_t>                 bucket_layers; // MoE layers whose routed experts can be split into hot/cold banks
    std::string                                 error_msg;
};

// Exact byte size of a tensor in a target ggml_type (handles all AmpInt+ v1 slab16 & standard ggml types).
size_t amp_exact_tensor_nbytes(ggml_type type, int64_t K, int64_t M, int64_t E);

// Effective bits per weight for format ranking.
double amp_format_eff_bpw(ggml_type type);

// Resolve the tiered always-active bottleneck protection tier from GPU VRAM target (when > 0) or estimated bpw.
AmpBottleneckTier amp_resolve_bottleneck_tier(uint64_t vram_target_mib, double est_bpw);

// Centralized format policy table (single source of truth across all encoder gates and post-redirect checks).
enum AmpFmtPolicy : uint8_t {
    AMP_FMT_QUALIFIED    = 0, // Qualified production format on sm_86 for this (arch, K)
    AMP_FMT_EXPERIMENTAL = 1, // Experimental / restricted format (opt-in via --allow-exp-formats)
    AMP_FMT_DEAD         = 2, // Retired / dead format (legacy types on non-Inkling, or unaligned U2_512)
};

AmpFmtPolicy amp_fmt_policy(ggml_type type, const std::string & arch = "", int64_t K = 0);

// Returns true iff `type` is permitted for `(arch, K)` under `allow_exp_formats`.
// When false, populates `reason_out` with an actionable diagnostic.
// Sparse-attention indexer tensors (index_*, indexer_*, indexer.*).
bool amp_is_indexer_name(const std::string & name);

bool amp_fmt_is_allowed(ggml_type type, const std::string & arch, int64_t K, bool allow_exp_formats,
                        std::string * reason_out = nullptr);

// Compatibility helper: true iff amp_fmt_policy(type, "", 0) != AMP_FMT_QUALIFIED.
bool amp_is_experimental_format(ggml_type type);

// Resolve requested format to the fastest hardware-compatible sm_86 type for dims (K, M, E).
// Applies amp_fmt_is_allowed AFTER every redirect. Returns GGML_TYPE_COUNT if the requested format
// (or its redirect) is disallowed by policy or incompatible for a <=4.5 bpw format (never silently
// upsizes blocked 4-bit requests to 6.625/Q6_K/Q8_0).
ggml_type amp_resolve_compatible_type(ggml_type req, int64_t K, int64_t M, int64_t E, ggml_type src_type,
                                      bool allow_exp_formats, const std::string & arch = "");

// Shared hardware/shape compatibility predicate for 2D/3D target formats (used by MCKP, --plan-file, and emission).
// Permits AIT{2,3,4}_U2_512 on 3D MoE (E > 1) when K % 512 == 0; prohibits 640-K AIT{2,3,4}_U2 on 3D.
bool amp_is_type_compatible_for_shape(ggml_type type, int64_t K, int64_t M, int64_t E, std::string * reason_out = nullptr);

// Inspect GGUF metadata for exact hybrid/GDN, per-layer head_count_kv, SWA, and MLA KV cache footprint.
AmpKvCacheProfile amp_inspect_gguf_kv_profile(struct gguf_context * gf, uint32_t target_ctx);

// Compute safe usable model weight byte budget for a consumer GPU VRAM size + SJ-KVaRN 4/4 KV cache at target_ctx.
// Returns 0 if KV + compute margin already exceed usable VRAM (never silently falls back!).
uint64_t amp_compute_vram_weight_budget(
        const AmpAllocOptions & opts,
        uint64_t * out_usable_bytes = nullptr,
        uint64_t * out_kv_and_margin_bytes = nullptr);

// Solve mixed-precision bit allocation via Lagrangian lower-convex-hull + discrete repair with all guardrails.
AmpAllocResult amp_allocate_mixed_precision(
        const std::vector<AmpAllocTensorInfo> & tensors,
        const AmpTopology * topology_opt,
        const std::vector<AmpProbeRecord> * probes_opt,
        const AmpAllocOptions & opts,
        const AmpYaqaReader * yaqa_opt = nullptr);

// Partition E experts into static fixed-stride hot (top hot_frac by score) and cold buckets,
// returning a verified bijective u16 perm[E] preserving ascending expert order within each bucket.
// The ordering must come from somewhere explicit: one score per expert (not flat / not non-finite), or an explicit pick (the listed experts are the
// HOT set, or the COLD set when pick_is_hot is false; the pick fixes the bucket sizes), or allow_positional (expert-ID order, recorded as POSITIONAL).
// Anything else is an error: expert-ID order is never a silent fallback (DeepSeek v10 shipped a cold bucket of experts 307..383 that way).
struct AmpMoeSplitOrder {
    const std::vector<int64_t> * pick = nullptr;
    bool                         pick_is_hot      = true;
    bool                         allow_positional = false;
};
bool amp_plan_moe_2bucket_split(
        int32_t                     layer_idx,
        int64_t                     n_expert,
        const std::vector<double> & expert_scores,
        double                      hot_frac,
        ggml_type                   t_hot,
        ggml_type                   t_cold,
        AmpMoeBucketPlan          & out_plan,
        std::string               * err_out = nullptr,
        const AmpMoeSplitOrder    * order = nullptr);

// --moe-pick file: {"hot": {"<layer>": [expert ids], ...}} or {"cold": {...}}. Dependency-free parser for exactly that shape.
struct AmpMoePick {
    bool                                    is_hot = true;
    std::map<int32_t, std::vector<int64_t>> layers;
};
bool amp_parse_moe_pick(const std::string & text, AmpMoePick & out, std::string * err_out = nullptr);

// Derive B2 GGUF tensor names for a 3D MoE tensor (e.g. "blk.0.ffn_down_exps.weight" ->
// "blk.0.ffn_down_exps_hot.weight", "blk.0.ffn_down_exps_cold.weight", "blk.0.ffn_exps_perm.weight").
bool amp_bucket_split_tensor_names(
        const std::string & orig_name,
        std::string       & hot_name,
        std::string       & cold_name,
        std::string       & perm_name);

} // namespace amp
