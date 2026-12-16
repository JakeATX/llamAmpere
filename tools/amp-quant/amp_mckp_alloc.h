#pragma once

#include "amp_cal_format.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

struct AmpAllocTensorInfo {
    std::string name;
    int64_t     ne[4]      = { 0, 0, 1, 1 };
    ggml_type   src_type   = GGML_TYPE_BF16;
    int32_t     layer_idx  = -1;
    uint32_t    role_flags = AMP_ROLE_NONE;
    bool        is_moe_3d  = false;
    bool        is_linear  = false; // True if executed in MUL_MAT / MUL_MAT_ID (or eligible 2D/3D weight)
};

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

struct AmpAllocOptions {
    double      target_bpw         = 4.0;  // Used when target_total_bytes == 0
    uint64_t    target_total_bytes = 0;    // Exact GGUF payload budget (set directly or via --target-vram)
    uint64_t    vram_target_mib    = 0;    // >0: auto-compute safe budget for this GPU VRAM cap (e.g. 24576, 12288, 8192)
    uint32_t    target_ctx         = 262144;
    bool        headed             = true; // Small cards: headed (-1024 MiB) vs headless (-500 MiB)
    bool        embd_q8            = true; // Default Q8_0 for token_embd.weight (never slab16!)
    bool        pair_swiglu        = true; // Enforce ffn_gate == ffn_up bit-width (guardrail)
    bool        protect_early      = true; // Enforce >= 4-bit on layers 0..min(7, n_layers-1) when bpw >= 3.2
    bool        protect_head       = true; // Enforce >= 5-bit on output.weight & MTP head (guardrail)
    bool        allow_aif25        = true; // Allow 2.56 bpw AIF25_V3 on low-budget (<3.5 bpw) allocations
    bool        allow_aif35        = true; // Allow 3.56 bpw AIF35_V3 to bridge the 3.0 -> 4.0 bpw cliff
    double      power_law_alpha    = 1.74; // KLD(b) ~ S * 2^(-alpha * b)
    uint32_t    n_layers_total     = 0;
    uint32_t    n_layers_kv        = 0;    // Attention layers holding KV cache (for VRAM budgeting)
    uint32_t    n_head_kv          = 0;
    uint32_t    head_dim           = 128;
    uint64_t    kv_cache_bytes_exact = 0;  // >0: exact per-layer hybrid/SWA/MLA KV cache bytes from GGUF metadata
};

struct AmpAllocResult {
    bool                                        ok = false;
    std::unordered_map<std::string, ggml_type>  target_types;
    uint64_t                                    fixed_bytes     = 0;
    uint64_t                                    alloc_bytes     = 0;
    uint64_t                                    total_bytes     = 0;
    uint64_t                                    budget_bytes    = 0;
    double                                      effective_bpw   = 0.0;
    double                                      est_total_kld   = 0.0;
    std::unordered_map<std::string, uint32_t>   format_counts;
    std::string                                 error_msg;
};

// Exact byte size of a tensor in a target ggml_type (handles all AmpInt+ v1 slab16 & standard ggml types).
size_t amp_exact_tensor_nbytes(ggml_type type, int64_t K, int64_t M, int64_t E);

// Effective bits-per-weight for format ranking and MCKP power-law evaluation.
double amp_format_eff_bpw(ggml_type type);

// Resolve requested format to the fastest hardware-compatible sm_86 type for dims (K, M, E).
ggml_type amp_resolve_compatible_type(ggml_type req, int64_t K, int64_t M, int64_t E, ggml_type src_type);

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
        const AmpAllocOptions & opts);

// [B2] Static 2-bucket fixed-stride hot/cold expert split plan for one MoE layer.
struct AmpMoeBucketPlan {
    int32_t               layer_idx   = -1;
    int64_t               n_expert    = 0;
    int64_t               n_hot       = 0;
    int64_t               n_cold      = 0;
    ggml_type             t_hot       = GGML_TYPE_COUNT;
    ggml_type             t_cold      = GGML_TYPE_COUNT;
    std::vector<uint16_t> perm; // bit15=is_cold (0=hot, 1=cold), bits0..14=local slot
};

// Partition E experts into static fixed-stride hot (top hot_frac by score) and cold buckets,
// returning a verified bijective u16 perm[E] preserving ascending expert order within each bucket.
bool amp_plan_moe_2bucket_split(
        int32_t                     layer_idx,
        int64_t                     n_expert,
        const std::vector<double> & expert_scores,
        double                      hot_frac,
        ggml_type                   t_hot,
        ggml_type                   t_cold,
        AmpMoeBucketPlan          & out_plan,
        std::string               * err_out = nullptr);

// Derive B2 GGUF tensor names for a 3D MoE tensor (e.g. "blk.0.ffn_down_exps.weight" ->
// "blk.0.ffn_down_exps_hot.weight", "blk.0.ffn_down_exps_cold.weight", "blk.0.ffn_exps_perm.weight").
bool amp_bucket_split_tensor_names(
        const std::string & orig_name,
        std::string       & hot_name,
        std::string       & cold_name,
        std::string       & perm_name);

} // namespace amp
