#pragma once

// fork (INKCACHEUX): expert-cache policy and user controls for llama_moe_cache, all off by default.
//
//   GS1 user controls (read once when the cache is built):
//     LLAMA_MOE_CACHE_DEV_MIB=a,b,..  cache MiB per GPU (cache devices in backend order; one value = every GPU);
//                                     replaces the --moe-cache-mib total and its split
//     LLAMA_MOE_CACHE_SLOTS=N         fixed slot count (experts) per layer group instead of a byte budget;
//                                     wins over LLAMA_MOE_CACHE_DEV_MIB
//     LLAMA_MOE_CACHE_SLOT_FLOOR=1    a byte budget gives every group enough slots for a round of the usual size
//                                     (llama_moe_cache_slot_floor); the groups with the largest share give them up. Not
//                                     with LLAMA_MOE_CACHE_SLOTS or LLAMA_MOE_CACHE_DEV_MIB
//     LLAMA_MOE_CACHE_ROUND_TOKENS=N  the tokens of that round over all users; common sets it from the drafter and -np
//     LLAMA_MOE_CACHE_LAYERS=0,4-20   only these layers are cached (a looped layer's visits follow its first visit)
//     LLAMA_MOE_CACHE_REQ_STATS=1     one hit/miss/upload line per request (WARN level, so the default server log shows it) (llama_moe_cache_request_end)
//     LLAMA_MOE_CACHE_DRAFT_MIB=N     (common/speculative.cpp) a draft model context gets its own N MiB cache
//   GS4 heat profile:
//     LLAMA_MOE_CACHE_HEAT=path       decode use rate per expert; loaded at start (warm slots), saved at exit and at
//                                     a request end at most every LLAMA_MOE_CACHE_HEAT_SAVE_S (60) seconds; the saved
//                                     rate is old*(1-w) + session*w, w = LLAMA_MOE_CACHE_HEAT_WEIGHT (0.5)
//   #249 + GS9 miss split (needs --moe-cache-cpu-share > 0, which builds the CPU part of the graph):
//     LLAMA_MOE_CACHE_SPLIT=minimax   per lookup, choose how many misses go over PCIe from a fitted cost model
//                                     (CPU a + c*cpu + d*pcie, GPU g0 + g*pcie, minimize the max)
//     LLAMA_MOE_CACHE_SPLIT=sched     one PCIe fraction for all lookups, start 1-cpu_share clamped to [0.10, 0.60],
//                                     at most 3 updates after 48, 96 and 96 decode windows from the same fit
//     LLAMA_MOE_CACHE_SPLIT_Q256=N    fixed PCIe fraction N/256 (no tuning)
//   SPLITCAL calibrated prior (with minimax or sched; off when unset, then nothing above changes):
//     LLAMA_MOE_CACHE_SPLIT_CAL=1     at boot, time the CPU expert path (the real expert types on the host experts,
//                                     GGML_CPU_AI4_AVX2 as set) and an expert upload, and seed the fit with them:
//                                     slopes c and g from the timings (weight ~8 samples, forgotten like real ones),
//                                     intercepts and contention left to the samples; the fit is ready at once (no
//                                     cpu_share fallback). SCHED starts at the fraction of the update rule, and its
//                                     clamp widens to [0.05, 0.95]
//     LLAMA_MOE_CACHE_SPLIT_CAL=c,g   the same from given ms per expert (CPU, PCIe) instead of boot timings
//     LLAMA_MOE_CACHE_FEWROW_CPU=auto (llama-moe-cache.cpp) R = most rows per expert whose boot CPU time is below
//                                     the upload time (0 = every miss uploads); logged with [SPLITCAL]
//   GS8 decode boundary overlap:
//     LLAMA_MOE_CACHE_BOUNDARY=1      the per-window cache work (round admission ranking and swaps, split-policy
//                                     window close) runs when a decode step has been submitted, while the device still
//                                     computes its tail, instead of at the first lookup of the next step

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct ggml_tensor;

// fork: each row is its original batch index, or -1 for an already confirmed row (including each slot's root).
struct llama_moe_cache_verify_routes {
    int32_t layer;
    int32_t used;
    std::vector<int32_t> ids;
    std::vector<int32_t> rows;

    template<typename F, typename T>
    void accept(int32_t root, int32_t kept, int32_t experts, F promote, T tick) const {
        if (used <= 0 || kept <= 1 || kept > 8 || root < 0 || ids.size() % used != 0 || rows.size() != ids.size() / used) {
            return;
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] <= root || rows[i] - root >= kept) {
                continue;
            }
            const int32_t * first = ids.data() + i*used;
            for (int32_t j = 0; j < used; ++j) {
                const int32_t e = first[j];
                if (e >= 0 && e < experts && std::find(first, first + j, e) == first + j) {
                    promote(e);
                }
            }
            tick();
        }
    }
};

// MoE cache mode resolution at the context (params.moe_cache_size 0 = unset/auto, SIZE_MAX = explicit off). The context may
// size the cache only when no size was given and the mode is not an explicit OFF.
// common maps the user's --moe-cache off to OFF + SIZE_MAX, so an explicit off never reaches the auto-size.
static inline bool llama_moe_cache_auto_allowed(size_t params_size, llama_moe_cache_mode mode) {
    return params_size == 0 && mode != LLAMA_MOE_CACHE_MODE_OFF;
}

// fork (PFPRIOR): blank lines and comments have count zero.
bool llama_moe_cache_parse_prior(const std::string & line, int32_t & il, int32_t & expert, double & count);

// "0,4-20" -> mask[n_layer]; false and err on a bad list or a layer out of range
bool llama_moe_cache_parse_layers(const char * text, int32_t n_layer, std::vector<uint8_t> & mask, std::string & err);
// "a,b,c" MiB -> values; false on a bad list
bool llama_moe_cache_parse_mib_list(const char * text, std::vector<double> & mib);

struct llama_moe_cache_controls {
    std::vector<double>  dev_mib;   // empty = off
    int32_t              slots = 0; // 0 = off
    std::vector<uint8_t> layers;    // empty = every layer
    bool                 req_stats = false;
    bool                 boundary  = false;
    int32_t              floor_tokens = 0; // 0 = no slot floor

    void from_env(int32_t n_layer);
    bool any() const { return !dev_mib.empty() || slots > 0 || !layers.empty(); }
    bool layer_selected(int32_t il) const { return layers.empty() || (il >= 0 && il < (int32_t) layers.size() && layers[il]); }
    // MiB for cache device id, -1 if the list is off
    double dev_budget_mib(size_t id) const;
};

// A layer reads the cache in a round only if its group has a slot for every expert the round may ask for: tokens x experts per token, at most
// the experts of the layer (llama_moe_cache::get_slot_map). With fewer, the whole layer runs without the cache in that round.
static inline int32_t llama_moe_cache_floor_slots(int32_t n_tokens, int32_t n_expert_used, int32_t n_lookup) {
    return (int32_t) std::min<int64_t>((int64_t) n_tokens*n_expert_used, n_lookup);
}

// Raises the groups of one device to their floor without using more bytes than now. The slots come from the group that caches the largest
// share of its experts, one at a time, never below its own floor. If the bytes do not cover every floor, nothing changes: a group just
// short of its floor would gain nothing and the others would lose. Returns whether slots changed.
struct llama_moe_cache_floor_group {
    int32_t slots;    // now, changed here
    int32_t floor;
    int32_t n_expert; // experts the slots are for, over all layers of the group
};
bool llama_moe_cache_slot_floor(std::vector<llama_moe_cache_floor_group> & groups, const std::function<size_t(size_t ig, int32_t slots)> & bytes);

// GS4: decode use rate per (layer, expert) key; key = il*n_expert + e as in moe_cache_lru
struct llama_moe_cache_heat {
    std::string path;
    int32_t  n_layer  = 0;
    int32_t  n_expert = 0;
    uint64_t fingerprint = 0;
    double   weight = 0.5;
    int32_t  save_s = 60;

    std::vector<float>    rate_old;  // loaded rate per key, empty if nothing was loaded
    std::vector<uint64_t> uses;      // this session: decode rows routed to each key
    std::vector<uint64_t> rows;      // this session: decode rows seen by each layer
    uint64_t rows_saved = 0;         // session rows at the last save
    std::chrono::steady_clock::time_point t_save;

    bool on() const { return !path.empty(); }
    // reads LLAMA_MOE_CACHE_HEAT*; off if unset
    void init(int32_t n_layer, int32_t n_expert, uint64_t fingerprint);
    bool load();                                   // false: no file, or it does not match this model and cache
    void observe(int32_t il, const int32_t * ids, size_t n_ids);
    void add_rows(int32_t il, int64_t n_tokens) { rows[il] += (uint64_t) n_tokens; }
    std::vector<float> rates() const;              // blended old and session rates
    bool save();
    void maybe_save();                             // at a request end: if save_s elapsed and new rows were seen
};

// FNV-1a over the layout of the cached layers (callers feed names, types and shapes)
struct llama_moe_cache_fp {
    uint64_t h = 1469598103934665603ull;
    void add(const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    }
    void add_tensor(int32_t il, const ggml_tensor * t);
};

// #249 + GS9: how many of a lookup's misses go over PCIe once the cache is full
struct llama_moe_split_policy {
    enum mode_t { OFF, MINIMAX, SCHED, FIXED };
    mode_t   mode = OFF;
    uint32_t share_q_cfg = 0; // configured CPU share in 1/65536 (fallback while the model is not ready)
    double   frac = 0.0;      // SCHED/FIXED: PCIe fraction

    // online fit, exponentially weighted least squares (forgetting 0.995), ms
    struct ewls {
        int k = 0;
        double A[3][3] = {};
        double b[3] = {};
        double theta[3] = {};
        int64_t n = 0;
        void add(const double * x, double y);
        void solve(bool cpu_branch);
        double predict(const double * x) const { double r = 0; for (int i = 0; i < k; ++i) r += theta[i]*x[i]; return r; }
    };
    ewls cpu; // x = [1, n_cpu, n_pcie]
    ewls gpu; // x = [1, n_pcie]
    int64_t n_gpu_pcie = 0; // GPU samples with PCIe work

    // the lookup in flight (its misses) and the timing of the previous one
    int32_t prev_il = -1;
    int64_t prev_rows = 0;
    bool    have_pending = false;
    size_t  pend_n = 0, pend_m = 0;
    std::chrono::steady_clock::time_point t_prev;

    int64_t n_windows = 0, n_lookups = 0, n_explore = 0, n_obs = 0, n_drop = 0;
    int32_t n_updates = 0;
    std::vector<double> frac_hist;

    // SPLITCAL (LLAMA_MOE_CACHE_SPLIT_CAL): cal_c, cal_g given ms per expert (0 = time them at boot)
    bool   cal_want = false, cal_seeded = false;
    double cal_c = 0.0, cal_g = 0.0;

    void init(float cpu_share);  // reads LLAMA_MOE_CACHE_SPLIT*; mode OFF if unset or no CPU share
    // SPLITCAL: prior from c (CPU) and g (PCIe) ms per expert
    void seed(double c_ms, double g_ms);
    bool active() const { return mode != OFF; }
    bool ready() const { return cpu.n >= 8 && gpu.n >= 8 && n_gpu_pcie >= 4; }
    // routing by the fit waits for real samples on both branches (the SPLITCAL seed sets n but has no intercepts)
    int64_t n_real_cpu = 0, n_real_gpu = 0;
    bool route_ready() const { return ready() && n_real_cpu >= 4 && n_real_gpu >= 4; }

    // right after the ids of layer il (n_rows rows) are on the host: closes the previous lookup's interval
    void on_ids(int32_t il, int64_t n_rows);
    // CPU count for n_miss misses; carry is the layer's accumulator in 1/65536 (fallback and SCHED/FIXED)
    size_t n_cpu(size_t n_miss, uint32_t & carry);
    // what plan() did with this lookup (the zero slots can send CPU misses back to PCIe)
    void record(size_t n_cpu, size_t n_pcie);
    // a decode window ended (GS8 boundary, or the next window's first lookup)
    void window_end();
    void log_summary() const;
};

// Multi-GPU per-device MoE expert cache budget planning (issue #123).
// Each GPU with host-resident MoE layers is sized independently from its own free VRAM minus reserve,
// capped by its own host expert bytes plus alignment slack, so tight or asymmetric GPUs never throttle
// or disable roomier GPUs.
struct llama_moe_cache_dev_auto_input {
    size_t free_bytes    = 0;
    size_t reserve_bytes = 0;
    size_t host_bytes    = 0;
};

LLAMA_API std::vector<size_t> llama_moe_cache_plan_auto_budgets(
        const std::vector<llama_moe_cache_dev_auto_input> & devs,
        size_t min_device_bytes,
        size_t slack_bytes);

// fork (MOEOOM): the single-GPU automatic cache size, as pure arithmetic (llama_context moves its numbers through
// these two functions; tests/test-moe-cache-bootfit.cpp pins them to the sizes the server logs).
//   reserve = 900 + 256 margin + 2 KiB per ctx cell + 1.9 MiB per ubatch row above 512 (1 KiB and 1.45 MiB under the
//   DeepSeek V4.1 EP2 cache) + swa_extra + extra (drafter, vision projector)
//   size    = min(free - (reserve + kv_tier_extra), host_cap)
struct llama_moe_cache_auto_reserve_in {
    uint32_t n_ctx         = 0;
    uint32_t boot_rows     = 0;     // prompt rows the boot scratch holds (512 when the streamer caps the rows, else -ub)
    double   swa_extra_mib = 0.0;
    double   extra_mib     = 0.0;
    bool     ep2           = false;
    double   ctx_mib_per_k = 2.0;   // MiB per 1,024 ctx cells (not used by ep2; 0.25 for Nano with the B1 prefill path)
};
double llama_moe_cache_auto_reserve_mib(const llama_moe_cache_auto_reserve_in & in);
double llama_moe_cache_auto_size_mib(double free_mib, double reserve_mib, double kv_tier_extra_mib, double host_cap_mib);

// fork (MOEOOM): the automatic cache is sized before the prompt compute buffer exists, from an estimate that does not
// know every graph (host experts read through the scheduler's op-offload staging made a 7,250 MiB buffer on a card with
// 7,022 MiB free). When the boot reserve fails with an automatic cache, llama_context measures the buffer, asks this
// function how far the cache must shrink, rebuilds it and reserves again.
//   fits            the buffer and its headroom already fit beside the cache (nothing to shrink)
//   new_cache_bytes the cache that leaves need + headroom + later free; 0 = no cache can stay (below min_cache_bytes)
// force_min_bytes: the reserve already failed, so shrink by at least this much even when the numbers say it fits
// (fragmentation, a scratch pool the measurement does not see); 0 asks the plain question.
struct llama_moe_cache_boot_fit_in {
    size_t cache_bytes     = 0;  // VRAM the cache holds now
    size_t free_bytes      = 0;  // free VRAM now: cache allocated, compute buffer not
    size_t need_bytes      = 0;  // measured compute buffer on the cache's device
    size_t headroom_bytes  = 0;  // the prompt scratch headroom (kernel temporaries; 256 MiB at least)
    size_t later_bytes     = 0;  // drafter + vision projector + KV-tier reserve, allocated after this context
    size_t min_cache_bytes = 0;  // below this the automatic cache stays off
    size_t step_bytes      = 0;  // new size is a multiple of this (0 = 1)
    size_t force_min_bytes = 0;
};
struct llama_moe_cache_boot_fit_out {
    bool   fits            = false;
    size_t shortfall_bytes = 0;  // how much more VRAM the buffer needs than is free beside the cache
    size_t new_cache_bytes = 0;
};
llama_moe_cache_boot_fit_out llama_moe_cache_boot_fit(const llama_moe_cache_boot_fit_in & in);

// fork (MOEOOM): true when LLAMA_MOE_CACHE_DEV_MIB or LLAMA_MOE_CACHE_SLOTS fixes the cache size; the cache then ignores the
// automatic budget, so such a cache is explicit and the boot retry must never resize it
bool llama_moe_cache_env_sizes_explicit(int32_t n_layer);

// fork (MOECACHE-FIT): LLAMA_MOE_CACHE_KEEP_FREE_MIB=N (default unset = 0 = off; 1..65536 MiB, else 0): free VRAM an
// automatic expert cache must leave after startup, also on boots that fit (the boot check cuts the cache, the cache loan
// of the small-card prompt streamer keeps at least N MiB free). Read once per call.
size_t llama_moe_cache_keep_free_mib();

// fork (MOEOOM): the boot retry as one small controller with injectable steps (llama_context supplies the real ones, the
// unit test supplies a simulated card). Contract:
//   - cfg.enabled == false: ops.reserve runs once and nothing else is called (the old code path, switch LLAMA_MOE_CACHE_BOOT_RETRY=0)
//   - the first reserve succeeds: return, nothing else is called (configurations that boot keep their cache)
//   - a failed reserve: cut the cache (llama_moe_cache_boot_fit), rebuild, reserve again
//   - a reserve that succeeds after a cut must still leave headroom + later bytes free beside the buffer, else cut again
//   - at most LLAMA_MOE_BOOT_MAX_RESERVES reserves in all; a rebuild that does not hold fewer bytes ends the retry
// headroom = max(the failure's scratch headroom, cfg.margin_bytes): the fit / SMALLFIT margin the first sizing kept
constexpr int LLAMA_MOE_BOOT_MAX_RESERVES = 4;
struct llama_moe_boot_fail {
    size_t need_bytes     = 0; // measured compute buffer on the cache's device
    size_t free_bytes     = 0; // free VRAM beside the cache when the reserve failed
    size_t headroom_bytes = 0; // the prompt scratch headroom for this card
};
// fork (MOECACHE-FIT): keep_bytes = a floor of free VRAM beside the buffer (besides later_bytes) once the controller
// cuts: production passes max(1,024 MiB, LLAMA_MOE_CACHE_KEEP_FREE_MIB); 0 = the MOEOOM rule (scratch headroom / margin).
// check_first: also judge a first reserve that worked (LLAMA_MOE_CACHE_KEEP_FREE_MIB set, default off): a boot that
// fits but leaves less than headroom + later free is cut like a reserve that worked after a cut.
struct llama_moe_boot_cfg {
    bool   enabled         = true;
    size_t later_bytes     = 0;
    size_t margin_bytes    = 0;
    size_t keep_bytes      = 0;
    size_t first_keep_bytes = 0; // check_first floor while no reserve has failed (0 = keep_bytes); production: KEEP_FREE_MIB itself
    bool   check_first     = false;
    size_t min_cache_bytes = 0;
    size_t step_bytes      = 0;
    size_t force_min_bytes = 0;
    int    max_reserves    = LLAMA_MOE_BOOT_MAX_RESERVES;
};
struct llama_moe_boot_ops {
    std::function<bool(llama_moe_boot_fail &)> reserve;  // true: reserved; false: no room (fills the failure)
    std::function<size_t()>                    cache_bytes; // VRAM the cache holds now
    std::function<size_t()>                    free_bytes;  // free VRAM now (after a good reserve: beside the buffer)
    std::function<size_t(size_t)>              rebuild;     // free scheduler + cache, rebuild at N bytes (0 = off); returns bytes held now
    std::function<void(size_t before, size_t planned, size_t actual, const llama_moe_boot_fail &)> on_shrunk; // optional, after the allocation is confirmed
};
struct llama_moe_boot_result {
    bool        ok          = false;
    int         reserves    = 0;
    int         shrinks     = 0;
    bool        short_keep  = false; // accepted below the floor: the last reserve worked and no further cut is possible
    const char * why        = "";
};
llama_moe_boot_result llama_moe_boot_run(const llama_moe_boot_cfg & cfg, const llama_moe_boot_ops & ops);

// fork (MOECACHE-FIT fix): the arming rules of sched_reserve_boot(), pure so the tests cover them
struct llama_moe_boot_arm_in {
    bool enabled = true;          // LLAMA_MOE_CACHE_BOOT_RETRY not "0"
    bool has_cache = false, auto_sized = false, no_alloc = false;
    bool ink_stream = false, ink_loan = false, elastic_kv = false, ub_loan = false, kv_tier = false;
    bool phase_arena_exists = false;     // kv_stream_phase_arena.arena (allocated in the constructor)
    bool phase_arena_configured = false; // set only inside sched_reserve()
    bool moe_peer = false, compute_peer = false;
    // fork (ONEKEEP): the cache took room that used to stay free, so the streamer, its loan, elastic KV and the KV tiers
    // do not disarm the retry
    bool one_keep = false;
};
bool llama_moe_boot_armed(const llama_moe_boot_arm_in & a);
// the one INFO line saying whether the retry covers the automatic cache: never with the kill switch (=0 prints nothing)
bool llama_moe_boot_log_arming(const llama_moe_boot_arm_in & a);
// after a boot cut: with no llama_moe_cache left the scheduler's own expert cache stays off (it would take the freed VRAM)
static inline llama_moe_cache_mode llama_moe_boot_mode_after_rebuild(bool cache_left, llama_moe_cache_mode mode) {
    return cache_left ? mode : LLAMA_MOE_CACHE_MODE_OFF;
}

// Explicit total budget (--moe-cache-mib N) distribution across GPUs with water-filling surplus
// redistribution: devices whose proportional share exceeds their host expert cap (or free VRAM cap
// when known) pass their unused share to devices that still have uncached experts.
struct llama_moe_cache_dev_explicit_input {
    double split      = 0.0;
    size_t host_bytes = 0;
    size_t free_bytes = 0; // 0 = unknown / dry-run (do not cap by free VRAM)
};

std::vector<size_t> llama_moe_cache_plan_explicit_budgets(
        const std::vector<llama_moe_cache_dev_explicit_input> & devs,
        size_t total_budget,
        size_t slack_bytes);

// Cold-SSD low-weight MoE expert skipping (decode only; prompt processing stays 100% lossless).
// For a single token's `n_used` routed experts:
//   - Sorts indices by descending router weight so the top `rank_floor` (e.g. 4) are ALWAYS protected.
//   - Considers skipping ONLY cold SSD misses (`fast[j] == 0`, i.e. not in VRAM and not in the host RAM tier)
//     in ranks >= `rank_floor`, greedily from lowest weight upward while cumulative dropped weight share
//     stays <= `budget` (e.g. 0.15 = bottom 15% of summed router weight).
// Returns the number of dropped routes (`drop[j] = 1`).
// Optional `prior_drop` (length `n_used`) marks routes already dropped by an earlier bucket on the same B2
// split layer so the joint dropped weight share across both buckets stays <= `budget` and `rank_floor`
// remains anchored to the original un-renormalized router weights.
LLAMA_API int llama_moe_ssd_skip_select(
        const float   * weights,
        const uint8_t * fast,
        int             n_used,
        float           budget,
        int             rank_floor,
        uint8_t       * drop,
        const uint8_t * prior_drop = nullptr);

// Multi-token batch reconciliation & weight adjustment:
//   - Runs `llama_moe_ssd_skip_select` per token.
//   - If any expert dropped by token A is kept by another token B in the same decode batch, un-drops it for
//     token A (zero extra SSD I/O since the expert is loaded anyway). Masked negative IDs (< 0) are ignored.
//   - Writes `out_weights`: 0.0f for dropped routes (both `drop` and optional `prior_drop`); if `renorm` is
//     true, rescales kept weights per token once by `total / kept` from original `weights` (zero double-renorm).
// Returns total dropped routes remaining in `drop` across the batch.
LLAMA_API int llama_moe_ssd_skip_reconcile_and_weights(
        const int32_t * ids,
        const float   * weights,
        const uint8_t * fast,
        int             n_tokens,
        int             n_used,
        float           budget,
        int             rank_floor,
        bool            renorm,
        uint8_t       * drop,
        float         * out_weights,
        const uint8_t * prior_drop = nullptr);
