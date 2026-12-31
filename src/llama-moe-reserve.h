#pragma once

// Pure MoE cache auto-size reserve calculator (shared by llama-context.cpp and CPU unit tests).
// Fixes two bugs on large-graph DSA+HC host-MoE models (Mistral 5 Nano / nemochonk):
//  1. Avoids double-counting large_graph_floor cushion inside fit_extra / sf_extra.
//  2. Trims large_graph_floor when nano_b1_cap is active (16-row boot reserve = 17..98 MiB;
//     measured post-cache decode growth on 24 GB = 280..345 MiB -> bounded at 384 MiB).
//     - 24 GB / headed / unset fit: floor 1,624 MiB (+ ctx term) -> peak <= 23,297 MiB on 24 GB
//       and <= 10,983 MiB on 12 GB headed at 104K ctx.
//     - <= 12 GB headless (total <= 14,336 MiB and explicit headless margin 1..500 MiB):
//       floor 1,024 MiB (+ ctx term) -> peak <= 11,583 MiB on 12 GB headless at 104K ctx
//       (well under the 11,788 MiB line while leaving headroom for < 512-tok normal-path prompts).
// Kill switches: LLAMA_NANO_RESERVE_V2=0, LLAMA_DEFAULTS=legacy, or LLAMA_NANO_UB_DEFAULT=0.

#include "ggml-defaults.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace llama_moe_reserve {

static constexpr double k_nano_b1_growth_mib         = 384.0;   // measured 280..345 MiB + 39 MiB headroom
static constexpr double k_nano_b1_floor_headed_mib   = 1624.0;  // 24,576 - (1,624 - 345) = 23,297 <= 23,300 MiB
static constexpr double k_nano_b1_floor_headless_mib = 1024.0;  // 12,288 - (1,024 - 345) = 11,609 <= 11,650 MiB
static constexpr double k_large_graph_floor_mib      = 1906.0;  // pre-B1 calibration (ub=512 non-B1 graph capture)
static constexpr double k_small_card_total_mib       = 14336.0; // <= 14 GiB covers 8/10/12 GB; excludes 16/24+ GB

static inline bool nano_reserve_v2_enabled() {
    const char * e = std::getenv("LLAMA_NANO_RESERVE_V2");
    if (e && e[0]) {
        return std::atoi(e) != 0;
    }
    return !ggml_defaults_legacy();
}

struct input {
    bool   dsv41_ep2           = false;
    bool   large_graph_floor   = false;
    bool   nano_floor_off      = false;
    bool   nano_b1_cap         = false;
    bool   nano_reserve_v2     = true;
    double n_ctx               = 0.0;
    double ctx_mib_per_k       = 2.0;
    double ub_for_reserve      = 512.0;
    double swa_extra           = 0.0;
    double extra               = 0.0;
    double total_mib           = 0.0;
    double fit_margin_free_mib = 0.0;
    bool   sf_on               = false;
    double sf_margin_mib       = 1024.0;
    double sf_guard_mib        = 128.0;
    double sf_boot_slack_mib   = 384.0;
};

struct output {
    double reserve0_formula = 0.0;
    double reserve0         = 0.0;
    double floor_bonus      = 0.0;
    double sf_extra         = 0.0;
    double fit_extra        = 0.0;
    double extra_max        = 0.0;
    double reserve          = 0.0;
    double moe_margin_mib   = 256.0;
    bool   small_headless   = false;
    bool   trimmed_b1_floor = false;
};

static inline output compute(const input & in) {
    output out;
    const double ctx_mib = in.n_ctx * in.ctx_mib_per_k / 1024.0;
    const double ub_mib  = std::max(0.0, in.ub_for_reserve - 512.0) * (in.dsv41_ep2 ? 1.45 : 1.9);
    out.reserve0_formula = in.dsv41_ep2
        ? (900.0 + 256.0 + in.n_ctx * 1.0 / 1024.0 + ub_mib + in.swa_extra + in.extra)
        : (900.0 + 256.0 + ctx_mib + ub_mib + in.swa_extra + in.extra);

    const double sf_keep_mib  = in.sf_on ? (in.sf_margin_mib + in.sf_guard_mib) : 0.0;
    const double fit_keep_mib = in.fit_margin_free_mib > 0.0 ? (in.fit_margin_free_mib + 128.0) : 0.0;
    const double target_keep_mib = std::max(sf_keep_mib, fit_keep_mib);

    const bool floor_active = in.large_graph_floor && !in.nano_floor_off;
    if (in.nano_reserve_v2 && floor_active && in.nano_b1_cap) {
        const bool small_card_total = in.total_mib > 0.0 && in.total_mib <= k_small_card_total_mib;
        const bool explicit_headed_sf = in.sf_on && in.sf_margin_mib > 500.0;
        out.small_headless = small_card_total && !explicit_headed_sf &&
                ((in.fit_margin_free_mib > 0.0 && in.fit_margin_free_mib <= 500.0) ||
                 (in.sf_on && in.sf_margin_mib <= 500.0 && in.fit_margin_free_mib <= 500.0));
        out.trimmed_b1_floor = true;

        const double floor_base_mib = out.small_headless
            ? k_nano_b1_floor_headless_mib
            : k_nano_b1_floor_headed_mib;
        const double target_res_base_mib = target_keep_mib > 0.0
            ? (target_keep_mib + k_nano_b1_growth_mib)
            : 0.0;
        const double base_reserve_mib = std::max(floor_base_mib, target_res_base_mib);

        out.reserve0       = floor_base_mib + ctx_mib + ub_mib + in.swa_extra + in.extra;
        out.floor_bonus    = out.reserve0 - out.reserve0_formula;
        out.sf_extra       = in.sf_on ? std::max(0.0, (sf_keep_mib + k_nano_b1_growth_mib) - floor_base_mib) : 0.0;
        out.fit_extra      = fit_keep_mib > 0.0 ? std::max(0.0, (fit_keep_mib + k_nano_b1_growth_mib) - floor_base_mib) : 0.0;
        out.extra_max      = std::max(0.0, base_reserve_mib - floor_base_mib);
        out.reserve        = base_reserve_mib + ctx_mib + ub_mib + in.swa_extra + in.extra;
        out.moe_margin_mib = std::max(256.0, target_keep_mib);
        return out;
    }

    out.reserve0 = floor_active
        ? std::max(out.reserve0_formula, k_large_graph_floor_mib + ctx_mib + in.swa_extra + in.extra)
        : out.reserve0_formula;
    out.floor_bonus = std::max(0.0, out.reserve0 - out.reserve0_formula);

    // Non-B1 path (!in.nano_b1_cap): commit a132f0c67 showed ub=512 non-B1 boot+graph usage is strictly
    // > 1,228 MiB, so the 1,906 MiB floor is NOT unconsumed slack; keep legacy fit_extra / sf_extra intact.
    out.sf_extra  = in.sf_on ? std::max(0.0, sf_keep_mib - 256.0 - in.sf_boot_slack_mib) : 0.0;
    out.fit_extra = fit_keep_mib > 0.0 ? std::max(0.0, fit_keep_mib - 256.0 - 384.0) : 0.0;
    out.extra_max = std::max(out.sf_extra, out.fit_extra);
    out.reserve   = out.reserve0 + out.extra_max;
    out.moe_margin_mib = 256.0 + out.extra_max;
    return out;
}

// fork (ONEKEEP): the free memory the automatic expert cache leaves behind is one line, not a stack. The reserve keeps
// moe_margin (256 + the fit target's extra) free and the KV tiers keep their own band on top of it (their reserve beyond that
// margin and the trigger hysteresis; the driver's late bytes are real use); on an 8 GB card that is about 1,300 MiB held free
// while the cache, with 58 MiB, stayed off. On cards up to 16 GB with KV tiers the cache takes what lies above the line:
// 500 MiB free for one user, 700 for several, and never less than a kept target + 128 MiB: the fit target the user gave, or the
// automatic floor of a card with a screen. Several users whose compute buffer the fit did not measure (--fit off) keep the old
// cushion: nothing limits the cache there, and the estimate can be below the measured buffer. The estimate of what the context
// itself uses (compute, context and batch terms, drafter, KV tier floor) is not touched.
// Off by default; LLAMA_MOE_CACHE_ONE_KEEP=1 turns it on.
struct one_keep_input {
    double   total_mib        = 0.0;
    double   moe_margin_mib   = 256.0;
    double   tier_keep_mib    = 0.0; // the kept-free part of the KV tiers' reserve; 0 = no tiers
    double   keep_target_mib  = 0.0; // --fit-target as given, else the screen floor; 0 = neither
    uint32_t n_users          = 1;
    bool     measured_limit   = false; // the fit's measured compute buffer caps the cache
    bool     calibrated_floor = false; // large-graph floor, SMALLFIT, several cards: their own measured numbers stay
};

static inline double one_keep_line_mib(uint32_t n_users, double keep_target_mib) {
    const double line = n_users > 1 ? 700.0 : 500.0;
    return keep_target_mib > 0.0 ? std::max(line, keep_target_mib + 128.0) : line;
}

// MiB the reserve gives back to the expert cache (>= 0)
static inline double one_keep_give_back_mib(const one_keep_input & in) {
    if (in.calibrated_floor || in.tier_keep_mib <= 0.0 || in.total_mib <= 0.0 || in.total_mib > 16384.0) {
        return 0.0;
    }
    if (in.n_users > 1 && !in.measured_limit) {
        return 0.0;
    }
    return std::max(0.0, in.moe_margin_mib + in.tier_keep_mib - one_keep_line_mib(in.n_users, in.keep_target_mib));
}

// fork (PROMPTROWS): the rows a streamed or released prompt call asks for: its own size in steps of 512, never below the
// reserve it has, at most the ubatch. One sequence or several.
static inline uint32_t prompt_call_rows(uint32_t n_tokens, uint32_t n_ubatch, uint32_t reserved) {
    const uint32_t padded = (uint32_t) std::min<uint64_t>(UINT32_MAX, ((uint64_t) n_tokens + 511) / 512 * 512);
    return std::min(n_ubatch, std::max(padded, reserved));
}

// A streamed prompt takes two expert slots beside its compute buffer. Where the rows that fit without them would not fit
// with them, the streamer gives fewer rows than a start without the cache: the cache is then released for the prompt, which
// is read the plain way. rows / need / free are the exact fit's numbers in owned memory with the cache released and no
// slots; need 0 = no such fit, keep streaming. The streamed fit asks for up to 128 MiB less headroom (192 vs 320 MiB of
// slack) and lends the output head on top: release only where even so it cannot reach these rows, so it never gives fewer.
static inline bool prompt_release_cache(uint32_t rows, uint32_t floor_rows, double need_mib, double slots_mib, double free_mib,
        double head_mib) {
    constexpr double slack_mib = 128.0;
    return need_mib > 0.0 && rows > floor_rows && head_mib + slack_mib <= slots_mib &&
            need_mib + slots_mib - slack_mib > free_mib + head_mib;
}

// off unless LLAMA_MOE_CACHE_ONE_KEEP=1: the cache it adds makes prompts run in smaller batches on a small card
static inline bool one_keep_on(const char * env) {
    return env && env[0] && std::atoi(env) != 0;
}

static inline bool one_keep_enabled() {
    return one_keep_on(std::getenv("LLAMA_MOE_CACHE_ONE_KEEP"));
}

// Cap normal-path chunk size while a Nano MoE cache is resident.
// With op_offload and the trimmed Nano B1 reserve floors (1,024 / 1,624 MiB), any 32..511-tok batch that
// skips B1 hits GGML_OP_OFFLOAD_MIN_BATCH (default 32, >= comparison) / LLAMA_MOE_CACHE_MAX_BATCH (default 32)
// and allocates the ~1.63 GiB host-expert GPU offload copy scratch. Keep normal-path chunks <= 16 rows
// (matching boot reserve 16 rows and B1 layer-reserve cap) unless GGML_OP_OFFLOAD_MIN_BATCH is even lower.
static inline uint32_t nano_norm_cap(uint32_t n_ctx, bool op_offload, bool nano_reserve_v2) {
    const uint32_t base_cap = (uint32_t) std::clamp<uint64_t>(
            67108864ull / std::max<uint32_t>(1u, n_ctx), 16u, 256u);
    if (nano_reserve_v2 && op_offload) {
        const char * e = std::getenv("GGML_OP_OFFLOAD_MIN_BATCH");
        const int min_offload = (e && e[0]) ? std::max(1, std::atoi(e)) : 32;
        const uint32_t safe_cap = (uint32_t) std::clamp(min_offload - 1, 1, 16);
        return std::min(base_cap, safe_cap);
    }
    return base_cap;
}

// [PP-DIRECT] Multi-GPU layer-split direct VRAM-cache prefill kill switch (LLAMA_MOE_CACHE_PP_DIRECT).
// Default ON on multi-GPU (!ggml_defaults_legacy()); =0 disables, =1 forces ON even on 1 GPU.
static constexpr size_t k_mgpu_pp_direct_max_topup_mib = 768; // 2x 24 GB at -c 262144: Nano is 742 MiB short
static constexpr size_t k_mgpu_pp_direct_pad_mib       = 256;

static inline int pp_direct_env_override() {
    const char * e = std::getenv("LLAMA_MOE_CACHE_PP_DIRECT");
    if (e && e[0]) {
        return std::atoi(e) != 0 ? 1 : 0;
    }
    return -1;
}

static inline bool mgpu_pp_direct_enabled(size_t n_devices) {
    const int env = pp_direct_env_override();
    if (env >= 0) {
        return env != 0;
    }
    return !ggml_defaults_legacy() && n_devices > 1;
}

// Small bounded reserve trim (<= max_topup_bytes, never below reserve_512_bytes) ONLY when a GPU is already
// nearly able to cache 100% of its host experts so one small shortfall (e.g. 89 MiB on CUDA0) does not force
// a layer to keep an input_cpy staging buffer and copy_experts() fallback on every prefill ubatch.
// Partial-fit cards (e.g. 2x 12 GB) are left completely untouched.
static inline size_t mgpu_pp_direct_reserve_bytes(
        size_t free_bytes,
        size_t reserve_bytes,
        size_t host_bytes,
        size_t reserve_512_bytes,
        size_t max_topup_bytes = k_mgpu_pp_direct_max_topup_mib << 20,
        size_t guard_pad_bytes = k_mgpu_pp_direct_pad_mib << 20) {
    if (host_bytes == 0 || reserve_bytes <= reserve_512_bytes || max_topup_bytes == 0) {
        return reserve_bytes;
    }
    const size_t need_host = host_bytes > SIZE_MAX - guard_pad_bytes ? SIZE_MAX : host_bytes + guard_pad_bytes;
    const size_t need_all  = need_host > SIZE_MAX - reserve_bytes ? SIZE_MAX : need_host + reserve_bytes;
    if (free_bytes >= need_all) {
        return reserve_bytes; // already fits 100% with margin
    }
    const size_t shortfall = need_all - free_bytes;
    const size_t max_trim  = std::min(max_topup_bytes, reserve_bytes - reserve_512_bytes);
    if (shortfall > max_trim) {
        return reserve_bytes; // partial-fit or large shortfall: leave reserve untouched
    }
    return reserve_bytes - shortfall;
}

// [PP-PIPE] Prefill-only pipeline parallelism (sched->n_copies = 2) on multi-GPU layer split with PP-DIRECT.
// Keeps decode at n_copies = 1 so VGRAPH, CUDA Graph verify reuse, GDNSTATEDST, and output-row trimming stay intact.
// Kill switch: LLAMA_MOE_CACHE_PP_PIPE=0 (or LLAMA_DEFAULTS=legacy / LLAMA_MOE_CACHE_PP_DIRECT=0).
static constexpr uint32_t k_mgpu_pp_pipe_default_max_ub = 2048u;
static constexpr size_t   k_mgpu_pp_pipe_delta_mib      = 256u;

static inline size_t mgpu_pp_pipe_min_free_bytes(size_t total_bytes, int32_t fit_margin_free_mib) {
    constexpr size_t k_card_cap = (size_t) 23552 << 20;
    size_t base_keep = 0;
    if (total_bytes > k_card_cap) {
        base_keep = total_bytes - k_card_cap;
    } else {
        const bool small_headless = fit_margin_free_mib > 0 && fit_margin_free_mib <= 500;
        base_keep = (size_t) (small_headless ? 500u : 1024u) << 20;
    }
    return base_keep + (k_mgpu_pp_pipe_delta_mib << 20);
}

static inline bool mgpu_pp_pipe_tail_must_drop(int64_t rem_tokens, uint32_t ubatch_tokens, int64_t max_batch) {
    return rem_tokens <= max_batch || (int64_t) ubatch_tokens <= max_batch;
}

static inline int pp_pipe_env_override() {
    const char * e = std::getenv("LLAMA_MOE_CACHE_PP_PIPE");
    if (e && e[0]) {
        return std::atoi(e) != 0 ? 1 : 0;
    }
    return -1;
}

static inline bool mgpu_pp_pipe_enabled(size_t n_devices) {
    if (!mgpu_pp_direct_enabled(n_devices)) {
        return false;
    }
    const int env = pp_pipe_env_override();
    if (env >= 0) {
        return env != 0;
    }
    return !ggml_defaults_legacy() && n_devices > 1;
}

static inline uint32_t mgpu_pp_pipe_max_ub() {
    const char * e = std::getenv("LLAMA_MOE_CACHE_PP_PIPE_MAX_UB");
    if (e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 512 && v <= 4096) {
            return (uint32_t) v;
        }
    }
    return k_mgpu_pp_pipe_default_max_ub;
}

static inline bool mgpu_pp_pipe_should_engage(
        bool pp_pipe_capable,
        bool full_pipeline_parallel,
        bool pp_pipe_oom_failed,
        int b1_mode,
        bool pp_direct_eligible,
        bool pp_fill_pending,
        bool pp_direct_all_ready,
        bool incompatible_feature,
        uint32_t n_tokens_span,
        uint32_t turn_ubatch,
        int64_t max_batch,
        bool has_samplers,
        uint32_t n_outputs_all) {
    if (!pp_pipe_capable || full_pipeline_parallel || pp_pipe_oom_failed || b1_mode != 0 || incompatible_feature) {
        return false;
    }
    if (!pp_direct_eligible || pp_fill_pending || !pp_direct_all_ready) {
        return false;
    }
    if (turn_ubatch == 0 || (int64_t) turn_ubatch <= max_batch) {
        return false;
    }
    if (has_samplers && n_outputs_all > 1) {
        return false;
    }
    return (uint64_t) n_tokens_span > 2ull * (uint64_t) turn_ubatch;
}

} // namespace llama_moe_reserve
