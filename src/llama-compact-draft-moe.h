#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "ggml-defaults.h"

// Clean-room Compact Partial MoE Drafter policy & VRAM budget planner.
//
// Keeps non-expert drafter weights + hot drafter experts inside a bounded ~0.35-0.45 GiB VRAM
// footprint on 10-12 GB cards, with two Ampere-native tiers:
//   1. In-VRAM 2-bit full residency (Q2_K or pre-quantized 2-bit AmpInteger+): when all drafter
//      routed experts fit inside the compact budget in GPU VRAM, keeps 100% of drafter experts
//      on-device with ZERO PCIe stalls.
//   2. Tiered hot-GPU / cold-pinned-host-RAM: for very large MoE drafters (e.g. 512-expert blocks
//      whose even-2-bit size exceeds ~0.35-0.45 GiB), keeps non-expert drafter weights + a bounded
//      hot-expert GPU cache (llama_moe_cache) in VRAM and cold experts in pinned host RAM.
//
// Also leverages 4-bit KV (SJ-KVaRN 4/4) headroom: when 4-bit KV is active at <= 128K context,
// auto-sizes the hot-expert GPU cache slightly wider within [350, 450] MiB while strictly honoring
// 7,168 / 9,216 / 11,264 MiB headed VRAM caps at runtime.
//
// Model-agnostic: works for both built-in MoE MTP drafters and external -md MoE drafters.
//
// Controls:
//   LLAMA_COMPACT_MOE_DRAFTER         = auto (default, ON on 10-12 GB class) | 1/on/force | 0/off/false (kill switch)
//   LLAMA_COMPACT_MOE_DRAFTER_MIB     = optional explicit MiB budget for the hot drafter expert cache (0 = auto)
//   LLAMA_COMPACT_MOE_DRAFTER_Q2      = auto (default, in-VRAM Q2_K when all experts fit) | 1/force (also Q2_K tiered) | 0/off
//   LLAMA_COMPACT_MOE_DRAFTER_ROUTING = resident (default: dynamic warm-up -> zero-PCIe-miss resident-only drafting)
//                                     | unbiased (pure LRU with PCIe uploads on miss)
//                                     | <float bonus in (0, 1000]> (soft resident preference)
//   LLAMA_COMPACT_MOE_DRAFTER_WARMUP_PCT = % of hot GPU cache slots populated before resident-only routing locks in (default 100)

enum class llama_compact_draft_moe_mode : uint8_t {
    OFF   = 0,
    AUTO  = 1,
    FORCE = 2,
};

enum class llama_compact_draft_moe_q2_mode : uint8_t {
    OFF   = 0,
    AUTO  = 1,
    FORCE = 2,
};

// Encoded load-time placement modes passed via llama_model_params::compact_draft_moe_mode.
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_OFF           = 0;
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_TIERED    = 1; // built-in MTP: non-exp GPU, experts host + hot GPU cache
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_TIERED    = 2; // external -md: non-exp GPU, experts host + hot GPU cache
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_INVRAM_Q2 = 3; // built-in MTP: all experts Q2_K in GPU VRAM (zero PCIe)
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_INVRAM_Q2 = 4; // external -md: all experts Q2_K in GPU VRAM (zero PCIe)
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_TIERED_Q2 = 5; // built-in MTP: experts Q2_K in host RAM + hot GPU cache
static constexpr uint8_t LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_TIERED_Q2 = 6; // external -md: experts Q2_K in host RAM + hot GPU cache

// Effective GPU total-VRAM window (MiB) where AUTO activates (honors GGML_CUDA_VRAM_CAP_MIB):
//   - >= 9,000 MiB: includes 10 GB cards (10,240 MiB physical, 9,216 MiB headed cap) and excludes 8 GB (8,192 MiB)
//   - <= 13,312 MiB: includes 12 GB cards (12,288 MiB physical, 11,264 MiB headed cap) and excludes >= 16 GB / 24 GB
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_MIN_GPU_MIB = 9000;
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_MAX_GPU_MIB = 13312;
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_10G_MAX_MIB = 10752; // <= 10.5 GiB -> 10 GB tier, > -> 12 GB tier

static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_TARGET_10G_MIB     = 360; // ~0.35 GiB tight target (deep ctx / non-4-bit KV)
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_TARGET_10G_SJ4_MIB = 384; // ~0.375 GiB with 4-bit KV (SJ-KVaRN 4/4) at <= 128K
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_TARGET_12G_MIB     = 400; // ~0.39 GiB tight target (deep ctx / non-4-bit KV)
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_TARGET_12G_SJ4_MIB = 448; // ~0.44 GiB with 4-bit KV (SJ-KVaRN 4/4) at <= 128K
static constexpr size_t LLAMA_COMPACT_DRAFT_MOE_MIN_CACHE_MIB      = 64;  // minimum hot-expert GPU cache floor
static constexpr uint32_t LLAMA_COMPACT_DRAFT_MOE_SJ4_BONUS_CTX    = 139264u; // <= 136K ctx gets 4-bit KV headroom bonus

static inline bool llama_compact_draft_moe_gpu_eligible(size_t gpu_total_mib) {
    return gpu_total_mib >= LLAMA_COMPACT_DRAFT_MOE_MIN_GPU_MIB &&
           gpu_total_mib <= LLAMA_COMPACT_DRAFT_MOE_MAX_GPU_MIB;
}

static inline llama_compact_draft_moe_mode llama_compact_draft_moe_parse_mode(const char * env_val, bool legacy_defaults) {
    if (env_val == nullptr || env_val[0] == '\0') {
        return legacy_defaults ? llama_compact_draft_moe_mode::OFF : llama_compact_draft_moe_mode::AUTO;
    }
    std::string v(env_val);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (v == "0" || v == "off" || v == "false" || v == "no") {
        return llama_compact_draft_moe_mode::OFF;
    }
    if (v == "auto") {
        return llama_compact_draft_moe_mode::AUTO;
    }
    if (v == "1" || v == "on" || v == "true" || v == "yes" || v == "force") {
        return llama_compact_draft_moe_mode::FORCE;
    }
    return legacy_defaults ? llama_compact_draft_moe_mode::OFF : llama_compact_draft_moe_mode::AUTO;
}

static inline llama_compact_draft_moe_mode llama_compact_draft_moe_env_mode() {
    return llama_compact_draft_moe_parse_mode(std::getenv("LLAMA_COMPACT_MOE_DRAFTER"), ggml_defaults_legacy());
}

static inline llama_compact_draft_moe_q2_mode llama_compact_draft_moe_parse_q2_mode(const char * env_val, bool legacy_defaults) {
    if (env_val == nullptr || env_val[0] == '\0') {
        return legacy_defaults ? llama_compact_draft_moe_q2_mode::OFF : llama_compact_draft_moe_q2_mode::AUTO;
    }
    std::string v(env_val);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (v == "0" || v == "off" || v == "false" || v == "no") {
        return llama_compact_draft_moe_q2_mode::OFF;
    }
    if (v == "auto") {
        return llama_compact_draft_moe_q2_mode::AUTO;
    }
    if (v == "1" || v == "on" || v == "true" || v == "yes" || v == "force") {
        return llama_compact_draft_moe_q2_mode::FORCE;
    }
    return legacy_defaults ? llama_compact_draft_moe_q2_mode::OFF : llama_compact_draft_moe_q2_mode::AUTO;
}

static inline llama_compact_draft_moe_q2_mode llama_compact_draft_moe_env_q2_mode() {
    return llama_compact_draft_moe_parse_q2_mode(std::getenv("LLAMA_COMPACT_MOE_DRAFTER_Q2"), ggml_defaults_legacy());
}

static inline size_t llama_compact_draft_moe_env_mib() {
    const char * e = std::getenv("LLAMA_COMPACT_MOE_DRAFTER_MIB");
    if (e == nullptr || e[0] == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v <= 0) {
        return 0;
    }
    return (size_t) std::min<long>(v, 16384L);
}

enum class llama_compact_draft_moe_routing_mode : uint8_t {
    UNBIASED      = 0, // pure LRU/ARC cache; cold misses upload over PCIe
    RESIDENT_ONLY = 1, // dynamic warm-up (unbiased until cache fills) -> +256.0f resident bonus (0 PCIe misses; 100% lossless for verified target)
    SOFT_BIAS     = 2, // user-specified additive selection bonus for VRAM-resident experts
};

struct llama_compact_draft_moe_routing_cfg {
    llama_compact_draft_moe_routing_mode mode            = llama_compact_draft_moe_routing_mode::RESIDENT_ONLY;
    float                                bonus           = 256.0f; // exact power of 2 in F32; beats any prob/logit delta while leaving combination probs unbiased
    bool                                 wait_until_warm = true;
    int32_t                              warmup_pct      = 100;
    const char *                         mode_name       = "resident";
};

static inline llama_compact_draft_moe_routing_cfg llama_compact_draft_moe_parse_routing(
        const char * env_routing, const char * env_warmup_pct, bool legacy_defaults) {
    llama_compact_draft_moe_routing_cfg cfg;
    if (env_warmup_pct != nullptr && env_warmup_pct[0] != '\0') {
        char * end = nullptr;
        const long v = std::strtol(env_warmup_pct, &end, 10);
        if (end != env_warmup_pct && *end == '\0' && v >= 10 && v <= 100) {
            cfg.warmup_pct = (int32_t) v;
        }
    }
    if (env_routing == nullptr || env_routing[0] == '\0') {
        if (legacy_defaults) {
            cfg.mode            = llama_compact_draft_moe_routing_mode::UNBIASED;
            cfg.bonus           = 0.0f;
            cfg.wait_until_warm = false;
            cfg.mode_name       = "unbiased";
        }
        return cfg;
    }
    std::string v(env_routing);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (v == "unbiased" || v == "0" || v == "off" || v == "false" || v == "lru") {
        cfg.mode            = llama_compact_draft_moe_routing_mode::UNBIASED;
        cfg.bonus           = 0.0f;
        cfg.wait_until_warm = false;
        cfg.mode_name       = "unbiased";
        return cfg;
    }
    if (v == "resident" || v == "resident_only" || v == "auto" || v == "1" || v == "on") {
        cfg.mode            = llama_compact_draft_moe_routing_mode::RESIDENT_ONLY;
        cfg.bonus           = 256.0f;
        cfg.wait_until_warm = true;
        cfg.mode_name       = "resident";
        return cfg;
    }
    char * end = nullptr;
    const float f = std::strtof(v.c_str(), &end);
    if (end != v.c_str() && *end == '\0' && std::isfinite(f) && f > 0.0f) {
        cfg.mode            = llama_compact_draft_moe_routing_mode::SOFT_BIAS;
        cfg.bonus           = std::min(f, 1000.0f);
        cfg.wait_until_warm = false;
        cfg.mode_name       = "soft_bias";
        return cfg;
    }
    return cfg;
}

static inline llama_compact_draft_moe_routing_cfg llama_compact_draft_moe_routing_from_env() {
    return llama_compact_draft_moe_parse_routing(
            std::getenv("LLAMA_COMPACT_MOE_DRAFTER_ROUTING"),
            std::getenv("LLAMA_COMPACT_MOE_DRAFTER_WARMUP_PCT"),
            ggml_defaults_legacy());
}

struct llama_compact_draft_moe_plan_in {
    llama_compact_draft_moe_mode    mode                   = llama_compact_draft_moe_mode::AUTO;
    llama_compact_draft_moe_q2_mode q2_mode                = llama_compact_draft_moe_q2_mode::AUTO;
    size_t                          gpu_total_mib          = 0;
    size_t                          draft_expert_bytes     = 0; // total routed expert weight bytes across drafter MoE layer(s)
    size_t                          draft_expert_q2_bytes  = 0; // projected Q2_K bytes for all drafter routed experts (0 = ineligible)
    size_t                          draft_non_expert_bytes = 0; // total non-expert weight bytes across drafter layer(s)
    size_t                          single_expert_bytes    = 0; // bytes for 1 routed expert (native quant)
    size_t                          single_expert_q2_bytes = 0; // bytes for 1 routed expert in Q2_K (0 = ineligible)
    uint32_t                        n_expert_used          = 0; // active experts per token in drafter
    size_t                          draft_kv_est_mib       = 32;
    bool                            is_external_draft      = false; // true = external -md MoE drafter, false = built-in MTP
    bool                            sj_kvarn_4bit          = false; // true = 4-bit KV (SJ-KVaRN 4/4) active -> extra headroom
    uint32_t                        n_ctx                  = 0;     // target context size (0 = unknown)
    size_t                          override_cache_mib     = 0;     // LLAMA_COMPACT_MOE_DRAFTER_MIB (0 = auto)
};

struct llama_compact_draft_moe_plan {
    bool    enabled          = false;
    bool    in_vram_q2       = false; // true = 100% of drafter experts fit in GPU VRAM at Q2_K (zero PCIe stalls!)
    bool    tiered_q2        = false; // true = tiered host+GPU drafter experts compressed to Q2_K (+62% hot density)
    uint8_t load_mode        = LLAMA_COMPACT_DRAFT_MOE_LOAD_OFF;
    size_t  target_total_mib = 0;
    size_t  non_expert_mib   = 0;
    size_t  expert_mib       = 0;
    size_t  cache_budget_mib = 0; // target VRAM budget for hot drafter experts (0 when in_vram_q2 == true)
    size_t  auto_reserve_mib = 0; // VRAM target's MoE cache auto-sizer must leave free for drafter load
    size_t  est_total_mib    = 0; // estimated total drafter VRAM footprint (non-exp + hot cache or Q2 experts + KV)
};

static inline size_t llama_compact_draft_moe_ceil_mib(size_t bytes) {
    constexpr size_t MiB = size_t(1) << 20;
    if (bytes == 0) {
        return 0;
    }
    return bytes > SIZE_MAX - (MiB - 1) ? (SIZE_MAX >> 20) : (bytes + MiB - 1) >> 20;
}

static inline size_t llama_compact_draft_moe_min_cache_mib(size_t single_expert_bytes, uint32_t n_expert_used) {
    size_t step_bytes = 0;
    if (single_expert_bytes > 0 && n_expert_used > 0) {
        const size_t min_slots = (size_t) std::max<uint32_t>(n_expert_used, 2u * n_expert_used);
        step_bytes = single_expert_bytes <= SIZE_MAX / min_slots ? single_expert_bytes * min_slots : SIZE_MAX;
    }
    return std::max<size_t>(LLAMA_COMPACT_DRAFT_MOE_MIN_CACHE_MIB, llama_compact_draft_moe_ceil_mib(step_bytes));
}

static inline llama_compact_draft_moe_plan llama_compact_draft_moe_plan_compute(const llama_compact_draft_moe_plan_in & in) {
    llama_compact_draft_moe_plan out;
    out.non_expert_mib = llama_compact_draft_moe_ceil_mib(in.draft_non_expert_bytes);
    out.expert_mib     = llama_compact_draft_moe_ceil_mib(in.draft_expert_bytes);

    if (in.mode == llama_compact_draft_moe_mode::OFF || in.draft_expert_bytes == 0) {
        return out;
    }
    if (in.mode == llama_compact_draft_moe_mode::AUTO && !llama_compact_draft_moe_gpu_eligible(in.gpu_total_mib)) {
        return out;
    }

    const bool is_10g_tier = in.gpu_total_mib > 0 && in.gpu_total_mib <= LLAMA_COMPACT_DRAFT_MOE_10G_MAX_MIB;
    // 4-bit KV (SJ-KVaRN 4/4) saves >= 50% KV VRAM vs 8-bit/BF16 KV: allow a slightly roomier
    // hot-expert budget at <= 128K context while staying strictly inside <= 384 / 448 MiB total.
    const bool sj4_bonus = in.sj_kvarn_4bit && in.n_ctx > 0 && in.n_ctx <= LLAMA_COMPACT_DRAFT_MOE_SJ4_BONUS_CTX;
    const size_t target_mib = is_10g_tier
            ? (sj4_bonus ? LLAMA_COMPACT_DRAFT_MOE_TARGET_10G_SJ4_MIB : LLAMA_COMPACT_DRAFT_MOE_TARGET_10G_MIB)
            : (sj4_bonus ? LLAMA_COMPACT_DRAFT_MOE_TARGET_12G_SJ4_MIB : LLAMA_COMPACT_DRAFT_MOE_TARGET_12G_MIB);

    const size_t kv_mib    = std::max<size_t>(16, in.draft_kv_est_mib);
    const size_t fixed_mib = out.non_expert_mib + kv_mib;

    // Tier 1: In-VRAM 2-bit full residency (ZERO PCIe stalls!) when Q2_K compresses ALL drafter
    // routed experts inside the compact budget (and native experts didn't already fit without help).
    const size_t q2_mib = llama_compact_draft_moe_ceil_mib(in.draft_expert_q2_bytes);
    if (in.q2_mode != llama_compact_draft_moe_q2_mode::OFF &&
            in.override_cache_mib == 0 &&
            in.draft_expert_q2_bytes > 0 &&
            in.draft_expert_q2_bytes < in.draft_expert_bytes &&
            fixed_mib + q2_mib <= target_mib &&
            (in.mode == llama_compact_draft_moe_mode::FORCE || fixed_mib + out.expert_mib > target_mib + 64)) {
        out.enabled          = true;
        out.in_vram_q2       = true;
        out.load_mode        = in.is_external_draft
                ? LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_INVRAM_Q2
                : LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_INVRAM_Q2;
        out.target_total_mib = target_mib;
        out.cache_budget_mib = 0; // 100% resident in GPU VRAM, no host-to-GPU cache needed
        out.est_total_mib    = fixed_mib + q2_mib;
        out.auto_reserve_mib = in.is_external_draft
                ? (out.non_expert_mib + q2_mib + kv_mib + 64)
                : (kv_mib + 64);
        return out;
    }

    // Tier 2: Hot drafter experts in GPU VRAM (llama_moe_cache) + cold drafter experts in pinned host RAM.
    const bool use_tiered_q2 =
            in.q2_mode == llama_compact_draft_moe_q2_mode::FORCE &&
            in.draft_expert_q2_bytes > 0 &&
            in.draft_expert_q2_bytes < in.draft_expert_bytes;
    const size_t eff_expert_mib = use_tiered_q2 ? q2_mib : out.expert_mib;
    const size_t eff_single_b   = (use_tiered_q2 && in.single_expert_q2_bytes > 0)
            ? in.single_expert_q2_bytes
            : in.single_expert_bytes;

    const size_t min_cache_mib = llama_compact_draft_moe_min_cache_mib(eff_single_b, in.n_expert_used);
    const size_t max_cache_mib = eff_expert_mib + 16;

    size_t desired_cache_mib = 0;
    if (in.override_cache_mib > 0) {
        desired_cache_mib = std::clamp<size_t>(in.override_cache_mib, min_cache_mib, max_cache_mib);
    } else {
        const size_t room_mib = target_mib > fixed_mib ? (target_mib - fixed_mib) : 0;
        desired_cache_mib     = std::clamp<size_t>(room_mib, min_cache_mib, max_cache_mib);
    }

    // In AUTO mode, only offload drafter experts when doing so meaningfully saves VRAM (> 64 MiB).
    if (in.mode == llama_compact_draft_moe_mode::AUTO && out.expert_mib <= desired_cache_mib + 64) {
        return out;
    }

    out.enabled          = true;
    out.tiered_q2        = use_tiered_q2;
    out.load_mode        = in.is_external_draft
            ? (use_tiered_q2 ? LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_TIERED_Q2 : LLAMA_COMPACT_DRAFT_MOE_LOAD_EXT_TIERED)
            : (use_tiered_q2 ? LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_TIERED_Q2 : LLAMA_COMPACT_DRAFT_MOE_LOAD_MTP_TIERED);
    out.target_total_mib = target_mib;
    out.cache_budget_mib = desired_cache_mib;
    out.est_total_mib    = out.non_expert_mib + desired_cache_mib + kv_mib;

    // For built-in MTP, non-expert weights are already resident in model_tgt before ctx_tgt sizes its trunk cache;
    // for external -md MoE drafters, non-expert weights load after ctx_tgt, so reserve them too.
    if (in.is_external_draft) {
        out.auto_reserve_mib = out.non_expert_mib + desired_cache_mib + kv_mib + 64;
    } else {
        out.auto_reserve_mib = desired_cache_mib + kv_mib + 32;
    }
    return out;
}

// Runtime VRAM headroom clamp executed immediately before creating ctx_dft's compact llama_moe_cache.
// Guarantees we never exceed headed/headless VRAM caps (e.g. 7,168 / 9,216 / 11,264 MiB):
//   - shrinks cache smoothly if free VRAM is tighter than planned,
//   - returns 0 (clean host/CPU fallback, zero OOM) if remaining headroom cannot hold min_bytes.
static inline size_t llama_compact_draft_moe_clamp_runtime_bytes(
        size_t   requested_bytes,
        size_t   host_expert_bytes,
        size_t   single_expert_bytes,
        uint32_t n_expert_used,
        size_t   gpu_free_bytes,
        size_t   keep_free_bytes) {
    if (requested_bytes == 0 || host_expert_bytes == 0) {
        return 0;
    }
    if (gpu_free_bytes <= keep_free_bytes) {
        return 0;
    }
    const size_t avail_bytes = gpu_free_bytes - keep_free_bytes;
    const size_t cap_bytes   = host_expert_bytes <= SIZE_MAX - (size_t(16) << 20)
            ? host_expert_bytes + (size_t(16) << 20)
            : SIZE_MAX;
    const size_t want_bytes  = std::min({ requested_bytes, cap_bytes, avail_bytes });

    // Require at least one full token's worth of experts (+ 2 slots slack) so the bank never fails init.
    size_t min_bytes = size_t(32) << 20;
    if (single_expert_bytes > 0 && n_expert_used > 0) {
        const size_t min_slots = (size_t) n_expert_used + 2;
        const size_t step_b    = single_expert_bytes <= SIZE_MAX / min_slots ? single_expert_bytes * min_slots : SIZE_MAX;
        min_bytes = std::max<size_t>(size_t(16) << 20, step_b);
    }
    return want_bytes >= min_bytes ? want_bytes : 0;
}
