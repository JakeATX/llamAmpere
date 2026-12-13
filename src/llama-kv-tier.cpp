#include "llama-kv-tier.h"

#include "ggml-backend.h"
#include "llama-impl.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__linux__)
#    include <fstream>
#endif

namespace {

using kv_tier_vmm_avail_fn      = bool (*)(ggml_backend_dev_t);
using kv_tier_buft_fn           = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, const llama_kv_tier_spec *);
using kv_tier_get_stats_fn      = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
using kv_tier_set_reserve_fn    = bool (*)(ggml_backend_buffer_t, size_t);
using kv_tier_estimate_bytes_fn = bool (*)(ggml_backend_buffer_t, uint32_t, uint32_t, uint32_t, llama_kv_tier_budget_est *);
using kv_tier_map_groups_fn     = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_extend_s2_vmm_fn  = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_begin_cutover_fn  = bool (*)(ggml_backend_buffer_t, const llama_kv_tier_cutover_params *);
using kv_tier_step_cutover_fn   = bool (*)(ggml_backend_buffer_t, size_t, uint32_t, bool, ggml_backend_t);
using kv_tier_update_policy_fn  = bool (*)(ggml_backend_buffer_t, uint32_t, bool, uint32_t);
using kv_tier_shrink_slots_fn   = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_reset_fn          = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_bind_scores_fn     = void (*)(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool);
using kv_tier_bind_qsa_scores_fn = void (*)(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool,
        const ggml_tensor *, const ggml_tensor *, int, uint32_t);
using kv_tier_unbind_scores_fn   = void (*)(const ggml_tensor *);

// H4: Process-wide serialized host RAM admission & in-flight reservation state.
static std::mutex           g_host_admit_mutex;
static int64_t              g_host_pinned_inflight  = 0; // bytes reserved for in-progress begin_cutover calls
static std::atomic<int64_t> g_host_pinned_committed{0};

static bool is_inplace_tier_spec(const llama_kv_tier_spec & s) {
    return s.unit_cells == s.record_cells &&
           s.meta_head_bytes == 0 &&
           size_t(s.heads_local) * s.unit_head_bytes == s.record_stride;
}

static void * kv_tier_proc(ggml_backend_dev_t dev, const char * name) {
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static bool env_eq_ci(const char * s, const char * lit) {
    if (!s) return false;
    while (*s && *lit) {
        if (std::tolower(static_cast<unsigned char>(*s)) != std::tolower(static_cast<unsigned char>(*lit))) {
            return false;
        }
        ++s;
        ++lit;
    }
    return *s == '\0' && *lit == '\0';
}

static int64_t env_i64(const char * name, int64_t def, int64_t min_val) {
    const char * s = std::getenv(name);
    if (!s || !s[0]) {
        return def;
    }
    char * end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s) {
        return def;
    }
    return std::max<int64_t>(min_val, int64_t(v));
}

} // anonymous namespace

const llama_kv_tier_config & llama_kv_tier_cfg() {
    static const llama_kv_tier_config cfg = []() {
        llama_kv_tier_config c;
        const char * e = std::getenv("LLAMA_KV_TIER");
        if (e && e[0]) {
            if (env_eq_ci(e, "auto") || env_eq_ci(e, "on") || env_eq_ci(e, "true") || std::strcmp(e, "1") == 0) {
                c.enabled = true;
            } else if (env_eq_ci(e, "off") || env_eq_ci(e, "false") || std::strcmp(e, "0") == 0) {
                c.enabled = false;
            }
        }
        // Compose cleanly with feat/v09-lsa-adapt-floor: honor LLAMA_KV_TIER_FLOOR_CELLS first,
        // falling back to LLAMA_LSA_KEEP_MIN_CELLS if set, else default 51,072 cells.
        const char * f_tier = std::getenv("LLAMA_KV_TIER_FLOOR_CELLS");
        const char * f_lsa  = std::getenv("LLAMA_LSA_KEEP_MIN_CELLS");
        if (f_tier && f_tier[0]) {
            c.floor_cells = env_i64("LLAMA_KV_TIER_FLOOR_CELLS", 51072, 0);
        } else if (f_lsa && f_lsa[0]) {
            c.floor_cells = env_i64("LLAMA_LSA_KEEP_MIN_CELLS", 51072, 0);
        } else {
            c.floor_cells = 51072;
        }
        c.hysteresis_mib = env_i64("LLAMA_KV_TIER_HYSTERESIS_MIB", 256,  0);
        // R8-M2: Clamp non-urgent Stage 2 quantum to [1, 256] MiB so env overrides cannot violate the 256 MiB cap.
        c.quantum_mib    = std::min<int64_t>(256, env_i64("LLAMA_KV_TIER_QUANTUM_MIB", 32, 1));
        // H4: Hard 5 GiB (5,120 MiB) minimum host RAM floor — never allow lowering below 5 GiB via env!
        c.host_floor_mib = env_i64("LLAMA_KV_TIER_HOST_FLOOR_MIB", 5120, 5120);
        c.reserve_mib    = env_i64("LLAMA_KV_TIER_RESERVE_MIB",    1024, 256);
        const char * hl  = std::getenv("LLAMA_KV_TIER_HEADLESS");
        c.headless       = hl && hl[0] && std::atoi(hl) != 0;
        return c;
    }();
    return cfg;
}

int64_t llama_kv_tier_host_mem_available() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) {
        return -1;
    }
    std::string key;
    int64_t kb = -1;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") {
            return kb * 1024ll;
        }
    }
#endif
    return -1;
}

bool llama_kv_tier_try_reserve_host_ram(int64_t bytes, int64_t floor_bytes, int64_t host_avail_override) {
    if (bytes <= 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(g_host_admit_mutex);
    // R3-M2: INT64_MIN selects live /proc/meminfo probing; any other negative value (e.g. -1) injects unknown RAM!
    const int64_t avail = (host_avail_override == INT64_MIN)
            ? llama_kv_tier_host_mem_available()
            : host_avail_override;
    // H4: Fail closed when host MemAvailable is unknown/unreadable!
    if (avail < 0) {
        return false;
    }
    const int64_t eff_floor = std::max<int64_t>(5ll << 30, floor_bytes);
    if (avail - g_host_pinned_inflight - bytes < eff_floor) {
        return false;
    }
    g_host_pinned_inflight += bytes;
    return true;
}

void llama_kv_tier_release_host_ram(int64_t bytes) {
    if (bytes <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_host_admit_mutex);
    g_host_pinned_inflight = std::max<int64_t>(0, g_host_pinned_inflight - bytes);
}

bool llama_kv_tier_dev_vmm_available(ggml_backend_device * dev) {
    auto fn = reinterpret_cast<kv_tier_vmm_avail_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_vmm_available"));
    return fn != nullptr && fn(dev);
}

ggml_backend_buffer_type * llama_kv_tier_get_buffer_type(
        ggml_backend_device * dev, const llama_kv_tier_spec & spec) {
    auto fn = reinterpret_cast<kv_tier_buft_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_buffer_type"));
    return fn ? fn(dev, &spec) : nullptr;
}

void llama_kv_tier_bind_scores(const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged) {
    if (!scores || !body || !body->buffer || score_unit_cells == 0) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(body->buffer));
    auto fn = reinterpret_cast<kv_tier_bind_scores_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_bind_scores"));
    if (fn) {
        fn(scores, body, score_unit_cells, sink_cells, paged);
    }
}

void llama_kv_tier_bind_qsa_scores(const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged,
        const ggml_tensor * pool_idxs, const ggml_tensor * pool_idxs_node, int pool_idxs_src,
        uint32_t n_kv_sentinel) {
    if (!scores || !body || !body->buffer || score_unit_cells == 0) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(body->buffer));
    auto fn = reinterpret_cast<kv_tier_bind_qsa_scores_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_bind_qsa_scores"));
    if (fn) {
        fn(scores, body, score_unit_cells, sink_cells, paged,
           pool_idxs, pool_idxs_node, pool_idxs_src, n_kv_sentinel);
    } else {
        llama_kv_tier_bind_scores(scores, body, score_unit_cells, sink_cells, paged);
    }
}

void llama_kv_tier_unbind_scores(ggml_backend_device * dev, const ggml_tensor * scores) {
    if (!dev || !scores) {
        return;
    }
    auto fn = reinterpret_cast<kv_tier_unbind_scores_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_unbind_scores"));
    if (fn) {
        fn(scores);
    }
}

llama_kv_tier_runtime::~llama_kv_tier_runtime() {
    for (auto & e : entries) {
        if (e.pinned_committed > 0) {
            g_host_pinned_committed.fetch_sub(e.pinned_committed, std::memory_order_acq_rel);
            e.pinned_committed = 0;
        }
        e.last_sealed_recs = 0;
        e.s2_growth_rate   = 0;
    }
}

void llama_kv_tier_runtime::attach(
        ggml_backend_device * dev, ggml_backend_buffer * buf,
        const llama_kv_tier_spec & spec, uint32_t n_layers, uint32_t total_records,
        uint32_t initial_groups, int64_t hot_ceiling_cells, bool has_hot_ceiling) {
    if (!dev || !buf || n_layers == 0 || total_records == 0) {
        return;
    }
    entry e;
    e.dev               = dev;
    e.owning_be         = nullptr;
    e.buf               = buf;
    e.spec              = spec;
    e.n_layers          = n_layers;
    e.total_records     = total_records;
    e.mapped_groups     = total_records;
    e.stage             = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    e.hot_ceiling_cells = hot_ceiling_cells;
    e.has_hot_ceiling   = has_hot_ceiling || (hot_ceiling_cells != 0);

    // B1: Read actual boot-mapped groups from VMM first (when armed via first_ranges, only initial_groups
    // were ever physically allocated!). Only shrink if caller didn't arm first_ranges.
    auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_get_stats"));
    llama_kv_tier_stats st{};
    if (stats_fn && stats_fn(buf, &st)) {
        e.mapped_groups = st.mapped_groups;
    }
    if (initial_groups > 0 && initial_groups < total_records && e.mapped_groups > initial_groups) {
        auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_map_groups"));
        if (map_fn && map_fn(buf, initial_groups, nullptr)) {
            e.mapped_groups = initial_groups;
        }
    }

    size_t dfree = 0, dtotal = 0;
    ggml_backend_dev_memory(dev, &dfree, &dtotal);
    e.baseline_free = int64_t(dfree);
    e.total_vram    = int64_t(dtotal);

    // R3-H2: Propagate configured hard VRAM reserve floor into the CUDA backend buffer itself!
    {
        const auto & cfg = llama_kv_tier_cfg();
        int64_t eff_res = 0, eff_span = 0;
        llama_kv_tier_vram_band(cfg.reserve_mib << 20, 1024ll << 20, e.baseline_free,
                e.total_vram, cfg.headless, &eff_res, &eff_span);
        auto res_fn = reinterpret_cast<kv_tier_set_reserve_fn>(
                kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_set_hard_reserve"));
        if (res_fn && eff_res > 0) {
            res_fn(buf, size_t(eff_res));
        }
    }

    LLAMA_LOG_INFO("%s: [KV-TIER] attached Stage 1 VMM buffer (%u layers, %u/%u initial groups mapped, "
            "unit=%u cells, heads=%u, 0 MiB pinned RAM, free=%.0f/%.0f MiB)\n",
            __func__, n_layers, e.mapped_groups, total_records, spec.unit_cells, spec.heads_local,
            double(dfree) / (1024.0 * 1024.0), double(dtotal) / (1024.0 * 1024.0));
    entries.push_back(e);
}

void llama_kv_tier_runtime::bind_backend(ggml_backend_device * dev, ggml_backend * be) {
    if (!dev || !be) {
        return;
    }
    for (auto & e : entries) {
        if (e.dev == dev) {
            e.owning_be = be;
        }
    }
}

// R5-H1: Centralized explicit hot-ceiling enforcement for EVERY Stage 1 growth path (fallback + ensure_groups).
static bool kv_tier_exceeds_explicit_ceiling(const llama_kv_tier_runtime::entry & e, uint32_t groups_needed) {
    if (!e.has_hot_ceiling) {
        return false;
    }
    if (e.hot_ceiling_cells <= 0) {
        return true;
    }
    const uint64_t unit_c    = std::max<uint32_t>(1u, e.spec.unit_cells);
    const uint64_t max_units = uint64_t(e.hot_ceiling_cells) / unit_c;
    const uint64_t max_cells = max_units * unit_c;
    const uint64_t req_cells = uint64_t(groups_needed) * uint64_t(e.spec.record_cells);
    return req_cells > max_cells;
}

bool llama_kv_tier_runtime::ensure_groups(uint32_t groups_needed, ggml_backend * fallback_be) {
    if (entries.empty()) {
        return true;
    }
    const auto & cfg = llama_kv_tier_cfg();
    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st)) {
            e.stage         = st.stage;
            e.mapped_groups = st.mapped_groups;
        }
        const uint32_t clamped = std::min(groups_needed, e.total_records);
        if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
            // Stage 3: host_dev backs all total_records; always writable!
            continue;
        }

        size_t dfree = 0, dtotal = 0;
        ggml_backend_dev_memory(e.dev, &dfree, &dtotal);
        int64_t eff_reserve = 0, eff_span = 0;
        llama_kv_tier_vram_band(cfg.reserve_mib << 20, 1024ll << 20, e.baseline_free,
                dtotal > 0 ? int64_t(dtotal) : e.total_vram, cfg.headless, &eff_reserve, &eff_span);
        const int64_t headroom = std::max<int64_t>(0, int64_t(dfree) - eff_reserve);

        auto est_fn = reinterpret_cast<kv_tier_estimate_bytes_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        llama_kv_tier_budget_est est{};
        int64_t growth_bytes = 0;
        if (clamped > e.mapped_groups) {
            if (est_fn && est_fn(e.buf, 1u, 0u, clamped, &est)) {
                growth_bytes = int64_t(est.vmm_growth_delta_bytes);
            } else {
                growth_bytes = int64_t(clamped - e.mapped_groups) * int64_t(e.spec.record_stride) * int64_t(e.n_layers);
            }
        }

        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            if (is_inplace_tier_spec(e.spec)) {
                // In-place Stage 2: seals already write directly to host_dev (all total_records backed)!
                continue;
            }
            if (clamped <= e.mapped_groups) {
                continue;
            }
            // R2-H4: Prefer extending Stage 2 VMM within headroom before resorting to urgent drain!
            if (growth_bytes <= headroom) {
                auto ext_fn = reinterpret_cast<kv_tier_extend_s2_vmm_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_extend_stage2_vmm"));
                if (ext_fn && ext_fn(e.buf, clamped, be)) {
                    e.mapped_groups = clamped;
                    continue;
                }
            }
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (step_fn && step_fn(e.buf, SIZE_MAX, e.mapped_groups, /*urgent=*/true, be)) {
                e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                continue;
            }
            return false;
        }
        // R2-H1 + R5-H1: Stage 1 growth MUST respect BOTH hard VRAM cap headroom AND any explicit hot ceiling!
        if (clamped > e.mapped_groups) {
            if (kv_tier_exceeds_explicit_ceiling(e, clamped)) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM growth to %u groups would exceed explicit hot_ceiling_cells=%lld; rejecting\n",
                        __func__, clamped, (long long) e.hot_ceiling_cells);
                return false;
            }
            if (growth_bytes > headroom) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM growth to %u groups (+%.1f MiB) would breach VRAM cap (headroom %.1f MiB)\n",
                        __func__, clamped, double(growth_bytes) / (1024.0 * 1024.0), double(headroom) / (1024.0 * 1024.0));
                return false;
            }
            auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
            if (!map_fn || !map_fn(e.buf, clamped, be)) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM map to %u groups failed (OOM)\n", __func__, clamped);
                return false;
            }
            e.mapped_groups = clamped;
        }
    }
    return true;
}

bool llama_kv_tier_runtime::evaluate(
        int64_t kv_size_cells, int64_t n_kv_cells, uint32_t n_sealed_records,
        uint32_t groups_needed, uint32_t n_active_streams,
        int64_t keep_cur_cells, int64_t sinks_cells, int64_t window_cells,
        ggml_backend * fallback_be) {
    if (entries.empty()) {
        return true;
    }
    const auto & cfg = llama_kv_tier_cfg();
    bool all_ok = true;

    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        if (!stats_fn) {
            continue;
        }
        llama_kv_tier_stats st{};
        if (!stats_fn(e.buf, &st)) {
            continue;
        }
        e.stage         = st.stage;
        e.mapped_groups = st.mapped_groups;
        // Reconcile pinned_committed with live buffer stats (handles direct ggml_backend_buffer_clear calls).
        const int64_t live_pin = int64_t(st.pinned_host_bytes);
        if (live_pin != e.pinned_committed) {
            g_host_pinned_committed.fetch_add(live_pin - e.pinned_committed, std::memory_order_acq_rel);
            e.pinned_committed = live_pin;
        }

        size_t dfree = 0, dtotal = 0;
        ggml_backend_dev_memory(e.dev, &dfree, &dtotal);
        if (e.baseline_free < 0 || int64_t(dfree) > e.baseline_free) {
            e.baseline_free = int64_t(dfree);
        }
        if (dtotal > 0) {
            e.total_vram = int64_t(dtotal);
        }

        const uint32_t clamped_need = std::min(std::max(groups_needed, e.mapped_groups), e.total_records);
        const uint32_t u_per_rec    = std::max<uint32_t>(1u, e.spec.record_cells / std::max<uint32_t>(1u, e.spec.unit_cells));
        const int64_t rec_bytes_total  = int64_t(e.spec.record_stride) * int64_t(e.n_layers);
        const int64_t unit_slot_total  = int64_t(e.spec.heads_local) * int64_t(e.spec.unit_head_bytes) * int64_t(e.n_layers);
        const int64_t stage_unit_bytes = int64_t(e.spec.heads_local) * int64_t(e.spec.unit_head_bytes);
        const bool    inplace          = is_inplace_tier_spec(e.spec);

        // Pass 1: Query exact fixed metadata, per-slot metadata, Stage 1/2 VMM growth delta, and exact host bytes!
        int64_t next_growth_bytes   = 0;
        int64_t fixed_meta_total    = 0;
        int64_t per_slot_meta_total = int64_t(e.n_layers) * 24ll;
        int64_t vmm_rounding_bytes  = 0;
        int64_t cutover_peak_extra  = 0;
        int64_t exact_pinned_bytes  = 0;

        auto est_fn = reinterpret_cast<kv_tier_estimate_bytes_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        llama_kv_tier_budget_est est{};
        // Initial probe using minimum floor slots so we don't overstate cutover peak before Pass 2 refines the exact plan.
        const uint32_t floor_u = std::max<uint32_t>(1u, uint32_t(
                (std::max<int64_t>(0, cfg.floor_cells + sinks_cells + window_cells) + e.spec.unit_cells - 1) /
                std::max<uint32_t>(1u, e.spec.unit_cells)));
        const uint32_t init_est_slots = st.active_slots > 0 ? st.active_slots : std::min(floor_u, e.total_records * u_per_rec);
        if (est_fn && est_fn(e.buf, init_est_slots, st.stage_units, clamped_need, &est)) {
            next_growth_bytes   = int64_t(est.vmm_growth_delta_bytes);
            fixed_meta_total    = int64_t(est.fixed_meta_bytes);
            per_slot_meta_total = int64_t(est.per_slot_meta_bytes);
            vmm_rounding_bytes  = int64_t(est.vmm_hot_rounding_bytes);
            cutover_peak_extra  = int64_t(est.cutover_peak_extra_bytes);
            exact_pinned_bytes  = int64_t(est.pinned_host_total_bytes);
        } else {
            next_growth_bytes = (clamped_need > e.mapped_groups)
                    ? int64_t(clamped_need - e.mapped_groups) * rec_bytes_total
                    : 0;
            fixed_meta_total = int64_t(e.n_layers) * (
                    int64_t(e.total_records) * int64_t(e.spec.heads_local) * int64_t(e.spec.meta_head_bytes) +
                    int64_t(e.total_records) * int64_t(u_per_rec) * 16ll);
        }

        // R7-H1: Track logical seal consumption rate & total Stage 2 runway (headroom + preallocated unconsumed VMM slack)
        // so repacked Stage 2 pacing remains active even while new seals consume a preallocated hot arena (vmm_delta == 0)!
        const uint32_t delta_sealed = (n_sealed_records > e.last_sealed_recs) ? (n_sealed_records - e.last_sealed_recs) : 0u;
        const uint32_t pending_recs = (clamped_need > n_sealed_records) ? (clamped_need - n_sealed_records) : 0u;
        const int64_t  cur_logical  = std::max<int64_t>(
                int64_t(std::max(delta_sealed, pending_recs)) * rec_bytes_total,
                next_growth_bytes);
        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            e.s2_growth_rate = std::max<int64_t>(cur_logical, (e.s2_growth_rate * 7) / 8);
        } else {
            e.s2_growth_rate = cur_logical;
        }
        e.last_sealed_recs = n_sealed_records;
        const int64_t prealloc_slack = (st.vmm_mapped > size_t(n_sealed_records) * size_t(rec_bytes_total))
                ? int64_t(st.vmm_mapped - size_t(n_sealed_records) * size_t(rec_bytes_total))
                : 0;
        int64_t eff_res_now = 0, eff_span_now = 0;
        llama_kv_tier_vram_band(cfg.reserve_mib << 20, 1024ll << 20, e.baseline_free,
                e.total_vram, cfg.headless, &eff_res_now, &eff_span_now);
        const int64_t cur_headroom = std::max<int64_t>(0, int64_t(dfree) - eff_res_now);

        llama_kv_tier_step_in in;
        in.stage                     = e.stage;
        in.vmm_available             = llama_kv_tier_dev_vmm_available(e.dev);
        in.clear_requested           = false;
        in.headless                  = cfg.headless;
        in.free_vram_bytes           = int64_t(dfree);
        in.total_vram_bytes          = e.total_vram;
        in.baseline_free_bytes       = e.baseline_free;
        in.reserve_bytes             = cfg.reserve_mib << 20;
        in.pressure_span_bytes       = 1024ll << 20;
        in.hysteresis_bytes          = cfg.hysteresis_mib << 20;
        in.next_vmm_growth_bytes     = next_growth_bytes;
        in.logical_growth_bytes      = std::max<int64_t>(cur_logical, e.s2_growth_rate);
        in.stage2_free_runway_bytes  = cur_headroom + prealloc_slack;
        in.host_floor_bytes          = cfg.host_floor_mib << 20;
        in.kv_size_cells             = kv_size_cells;
        in.n_kv_cells                = n_kv_cells;
        in.n_sealed_records          = int64_t(n_sealed_records);
        in.total_records             = int64_t(e.total_records);
        in.record_cells              = e.spec.record_cells;
        in.unit_cells                = e.spec.unit_cells;
        in.record_bytes_total        = rec_bytes_total;
        in.unit_slot_bytes_total     = unit_slot_total;
        in.per_slot_meta_bytes_total = per_slot_meta_total;
        in.fixed_meta_bytes_total    = fixed_meta_total;
        in.vmm_page_rounding_bytes   = vmm_rounding_bytes;
        in.cutover_peak_extra_bytes  = cutover_peak_extra;
        in.exact_pinned_host_bytes   = exact_pinned_bytes;
        in.stage_unit_bytes          = stage_unit_bytes;
        in.stage_copies              = e.n_layers > 1 ? 2 : 1;
        in.vmm_mapped_bytes          = int64_t(st.vmm_mapped);
        in.current_active_slots      = st.active_slots;
        in.n_layers                  = e.n_layers;
        in.vmm_page_bytes            = 2ll << 20;
        in.in_place_codec            = inplace;
        in.sinks_cells               = sinks_cells;
        in.window_cells              = window_cells;
        in.keep_floor_cells          = cfg.floor_cells;
        in.keep_cur_cells            = keep_cur_cells;
        in.hot_ceiling_cells         = e.hot_ceiling_cells;
        in.has_hot_ceiling           = e.has_hot_ceiling;
        in.n_active_streams          = std::max<uint32_t>(1u, n_active_streams);
        in.quantum_bytes             = cfg.quantum_mib << 20;
        // R8-M1: Include newly sealed repacked records about to be enqueued by step_cutover() in evac_remaining_bytes
        // so the controller never under-caps the final bounded quantum against a stale pre-enqueue backlog!
        const int64_t base_rem = (st.evac_total_bytes > st.evac_done_bytes)
                ? int64_t(st.evac_total_bytes - st.evac_done_bytes)
                : 0;
        const int64_t pending_enqueue = (!inplace && e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER && delta_sealed > 0)
                ? (int64_t(delta_sealed) * rec_bytes_total)
                : 0;
        in.evac_remaining_bytes      = base_rem + pending_enqueue;

        // R2-H2: 2-pass exact plan validation & serialized host RAM reservation (H4)!
        llama_kv_tier_step_out dec;
        int64_t reserved_host_bytes = 0;
        {
            std::lock_guard<std::mutex> lock(g_host_admit_mutex);
            in.host_avail_bytes            = llama_kv_tier_host_mem_available();
            in.host_pinned_committed_bytes = g_host_pinned_inflight;
            dec = llama_kv_tier_step(in);

            if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER && est_fn) {
                // Pass 2: Estimate the EXACT candidate (target_hot_units, stage_units) plan!
                llama_kv_tier_budget_est plan_est{};
                if (est_fn(e.buf, dec.target_hot_units, dec.stage_units, clamped_need, &plan_est)) {
                    in.vmm_page_rounding_bytes  = int64_t(plan_est.vmm_hot_rounding_bytes);
                    in.cutover_peak_extra_bytes = int64_t(plan_est.cutover_peak_extra_bytes);
                    in.exact_pinned_host_bytes  = int64_t(plan_est.pinned_host_total_bytes);
                    dec = llama_kv_tier_step(in);
                    // R5-H2: Validate transient cutover peak fits inside available headroom above hard reserve;
                    // if tight, trim staging first, then search page-aligned hot targets down to effective_min!
                    if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER &&
                        est_fn(e.buf, dec.target_hot_units, dec.stage_units, clamped_need, &plan_est)) {
                        const int64_t raw_free_headroom = std::max<int64_t>(0, int64_t(dfree) - dec.eff_reserve_bytes);
                        if (int64_t(plan_est.cutover_peak_extra_bytes) > raw_free_headroom && dec.stage_units > 0) {
                            dec.stage_units = 0;
                            est_fn(e.buf, dec.target_hot_units, 0u, clamped_need, &plan_est);
                        }
                        if (int64_t(plan_est.cutover_peak_extra_bytes) > raw_free_headroom) {
                            const uint32_t u_per_rec = std::max<uint32_t>(1u, e.spec.record_cells / std::max<uint32_t>(1u, e.spec.unit_cells));
                            const int64_t total_u    = int64_t(e.total_records) * int64_t(u_per_rec);
                            const int64_t kv_c       = kv_size_cells > 0 ? kv_size_cells : (total_u * int64_t(e.spec.unit_cells));
                            const int64_t min_c      = std::min(kv_c, std::max<int64_t>(0, cfg.floor_cells) + std::max<int64_t>(0, sinks_cells) + std::max<int64_t>(0, window_cells));
                            const uint32_t eff_min   = uint32_t(std::max<int64_t>(1, std::min(total_u, (min_c + int64_t(e.spec.unit_cells) - 1) / int64_t(e.spec.unit_cells))));
                            const size_t one_layer_u = std::max<size_t>(1u, size_t(e.spec.heads_local) * size_t(e.spec.unit_head_bytes));
                            constexpr size_t page    = size_t(2) << 20;
                            const size_t min_pages   = (size_t(eff_min) * one_layer_u + page - 1) / page;
                            const size_t cur_pages   = (size_t(dec.target_hot_units) * one_layer_u + page - 1) / page;

                            uint32_t best_cand = 0;
                            llama_kv_tier_budget_est best_est{};
                            if (cur_pages > min_pages) {
                                size_t lo = min_pages, hi = cur_pages - 1;
                                while (lo <= hi) {
                                    const size_t mid = lo + (hi - lo) / 2;
                                    const uint32_t cand = std::max<uint32_t>(eff_min,
                                            std::min<uint32_t>(dec.target_hot_units, uint32_t((mid * page) / one_layer_u)));
                                    llama_kv_tier_budget_est cand_est{};
                                    if (est_fn(e.buf, cand, 0u, clamped_need, &cand_est) &&
                                        int64_t(cand_est.cutover_peak_extra_bytes) <= raw_free_headroom) {
                                        best_cand = cand;
                                        best_est  = cand_est;
                                        lo        = mid + 1;
                                    } else {
                                        if (mid == 0) break;
                                        hi = mid - 1;
                                    }
                                }
                            }
                            if (best_cand == 0) {
                                llama_kv_tier_budget_est min_est{};
                                if (est_fn(e.buf, eff_min, 0u, clamped_need, &min_est) &&
                                    int64_t(min_est.cutover_peak_extra_bytes) <= raw_free_headroom) {
                                    best_cand = eff_min;
                                    best_est  = min_est;
                                }
                            }
                            if (best_cand > 0) {
                                const int64_t keep_c     = keep_cur_cells > 0 ? std::max<int64_t>(cfg.floor_cells, keep_cur_cells) : std::max<int64_t>(0, cfg.floor_cells);
                                const int64_t one_step_c = std::min(kv_c, std::max<int64_t>(0, sinks_cells) + std::max<int64_t>(0, window_cells) + keep_c);
                                const int64_t one_step_u = std::min(total_u, (one_step_c + int64_t(e.spec.unit_cells) - 1) / int64_t(e.spec.unit_cells));
                                const int64_t safe_u     = std::min(total_u, (int64_t) std::ceil(1.25 * double(one_step_u)));
                                dec.target_hot_units  = best_cand;
                                dec.target_hot_cells  = int64_t(best_cand) * int64_t(e.spec.unit_cells);
                                dec.stage_units       = 0;
                                dec.floor_clamped     = (best_cand <= eff_min);
                                dec.enable_admit_2hit = (int64_t(best_cand) < safe_u);
                                plan_est              = best_est;
                            } else {
                                dec.action            = LLAMA_KV_TIER_ACT_NONE;
                                dec.next_stage        = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
                                dec.budget_infeasible = true;
                                dec.why               = "Stage 2 cutover rejected: transient cutover peak exceeds VRAM cap headroom even at floor";
                            }
                        }
                        // R5-M4: Re-validate & reserve the FINAL exact pinned-host allocation (including aligned ahead_host_buf)!
                        if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
                            const int64_t final_pinned = int64_t(plan_est.pinned_host_total_bytes);
                            if (in.host_avail_bytes < 0 ||
                                (in.host_avail_bytes - in.host_pinned_committed_bytes - final_pinned) < in.host_floor_bytes) {
                                dec.action          = LLAMA_KV_TIER_ACT_HOST_RAM_VETO;
                                dec.next_stage      = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
                                dec.host_ram_vetoed = true;
                                dec.why             = "Stage 2 vetoed by host RAM floor on final exact pinned plan";
                            } else {
                                dec.planned_pinned_bytes = final_pinned;
                            }
                        }
                    }
                }
            }
            if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER && dec.planned_pinned_bytes > 0) {
                g_host_pinned_inflight += dec.planned_pinned_bytes;
                reserved_host_bytes = dec.planned_pinned_bytes;
            }
        }

        // R2-H1 + R5-H1: Strict hard-cap headroom + explicit ceiling helper gating EVERY Stage 1 growth fallback!
        const int64_t headroom = std::max<int64_t>(0, int64_t(dfree) - dec.eff_reserve_bytes);
        auto try_stage1_grow_capped = [&](const char * reason) -> bool {
            if (clamped_need <= e.mapped_groups) {
                return true;
            }
            if (kv_tier_exceeds_explicit_ceiling(e, clamped_need)) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] %s: Stage 1 growth to %u groups would exceed explicit hot_ceiling_cells=%lld; rejecting\n",
                        __func__, reason, clamped_need, (long long) e.hot_ceiling_cells);
                return false;
            }
            if (next_growth_bytes > headroom) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] %s: Stage 1 growth to %u groups (+%.1f MiB) would breach VRAM cap (headroom %.1f MiB); rejecting\n",
                        __func__, reason, clamped_need,
                        double(next_growth_bytes) / (1024.0 * 1024.0), double(headroom) / (1024.0 * 1024.0));
                return false;
            }
            auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
            if (map_fn && map_fn(e.buf, clamped_need, be)) {
                e.mapped_groups = clamped_need;
                return true;
            }
            LLAMA_LOG_ERROR("%s: [KV-TIER] %s: Stage 1 VMM map to %u groups failed (OOM)\n", __func__, reason, clamped_need);
            return false;
        };

        if (dec.action == LLAMA_KV_TIER_ACT_NONE) {
            if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
                // R4-H2: Reject incompatible explicit ceiling configurations BEFORE allowing any Stage 1 growth!
                if (dec.budget_infeasible && e.has_hot_ceiling) {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] %s (hot_ceiling_cells=%lld)\n",
                            __func__, dec.why.c_str(), (long long) e.hot_ceiling_cells);
                    all_ok = false;
                } else if (clamped_need > e.mapped_groups) {
                    if (!try_stage1_grow_capped(dec.budget_infeasible ? "infeasible cutover" : "Stage 1 grow")) {
                        all_ok = false;
                    }
                }
            } else if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
                auto pol_fn = reinterpret_cast<kv_tier_update_policy_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_update_policy"));
                if (pol_fn) {
                    // SJ-KVaRN sink rows already live permanently on-card in dedicated sink rows (not in body records).
                    pol_fn(e.buf, dec.protect, dec.enable_admit_2hit, 0u);
                }
                // R4-H4: Shrink as far as the hard cell floor permits whenever target_hot_units reclaims >= 1 physical
                // 2 MiB VMM page — EVEN if dec.budget_infeasible indicates an unrecoverable residual deficit below the floor!
                if (dec.target_hot_units > 0 && st.active_slots > 0 && dec.target_hot_units < st.active_slots) {
                    const size_t one_layer_slot = size_t(e.spec.heads_local) * size_t(e.spec.unit_head_bytes);
                    constexpr size_t page = size_t(2) << 20;
                    const size_t cur_pages = (size_t(st.active_slots) * one_layer_slot + page - 1) / page;
                    const size_t new_pages = (size_t(dec.target_hot_units) * one_layer_slot + page - 1) / page;
                    if (new_pages < cur_pages) {
                        auto shrink_fn = reinterpret_cast<kv_tier_shrink_slots_fn>(
                                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_shrink_slots"));
                        if (shrink_fn && shrink_fn(e.buf, dec.target_hot_units, be)) {
                            LLAMA_LOG_WARN("%s: [KV-TIER] Stage 3 adaptive shrink %u -> %u hot units (%lld cells, -%zu pages/layer%s)\n",
                                    __func__, st.active_slots, dec.target_hot_units, (long long) dec.target_hot_cells,
                                    cur_pages - new_pages,
                                    dec.budget_infeasible ? ", clamped at floor with residual VRAM deficit" : "");
                        }
                    }
                } else if (dec.budget_infeasible) {
                    LLAMA_LOG_WARN("%s: [KV-TIER] Stage 3 VRAM pressure below reserve at hard floor (%u active slots)\n",
                            __func__, st.active_slots);
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO) {
            if (!e.host_veto_warned) {
                e.host_veto_warned = true;
                LLAMA_LOG_WARN("%s: [KV-TIER] %s\n", __func__, dec.why.c_str());
            }
            // R2-H1: Allow Stage 1 growth ONLY if it stays within the hard VRAM cap headroom!
            if (!try_stage1_grow_capped("host RAM floor veto")) {
                all_ok = false;
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
            auto begin_fn = reinterpret_cast<kv_tier_begin_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_begin_cutover"));
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            bool cutover_started = false;
            if (begin_fn) {
                llama_kv_tier_cutover_params p;
                p.target_hot_units = dec.target_hot_units;
                p.stage_units      = dec.stage_units;
                p.sink_units       = 0u; // SJ-KVaRN sink rows live permanently on-card outside the sealed body
                p.protect          = dec.protect;
                p.n_sealed_records = n_sealed_records;
                p.admit_2hit       = dec.enable_admit_2hit;
                p.imp_lookahead    = 4;
                p.owning_be        = be; // R5-M6: stream-scoped sync owner (no cudaDeviceSynchronize!)
                cutover_started = begin_fn(e.buf, &p);
            }
            if (reserved_host_bytes > 0) {
                llama_kv_tier_release_host_ram(reserved_host_bytes);
            }
            if (cutover_started) {
                llama_kv_tier_stats st2{};
                if (stats_fn(e.buf, &st2)) {
                    e.stage = st2.stage;
                    e.pinned_committed = int64_t(st2.pinned_host_bytes);
                    g_host_pinned_committed.fetch_add(e.pinned_committed, std::memory_order_acq_rel);
                }
                LLAMA_LOG_WARN("%s: [KV-TIER] %s (pinned %.1f MiB, chunked=%d)\n",
                        __func__, dec.why.c_str(),
                        double(e.pinned_committed) / (1024.0 * 1024.0), st2.chunked_pin ? 1 : 0);
                if (step_fn) {
                    // R3-H1 + R4-H5: If n_sealed_records == 0 (e.g. fresh restore cutover), commit directly to Stage 3
                    // with 0 D2H traffic instead of extending Stage 2 VMM!
                    bool need_urgent = dec.urgent_evac || (n_sealed_records == 0);
                    if (!inplace && n_sealed_records > 0 && clamped_need > e.mapped_groups) {
                        size_t dfree2 = 0, dtotal2 = 0;
                        ggml_backend_dev_memory(e.dev, &dfree2, &dtotal2);
                        const int64_t post_headroom = std::max<int64_t>(0, int64_t(dfree2) - dec.eff_reserve_bytes);
                        int64_t post_growth = next_growth_bytes;
                        llama_kv_tier_budget_est post_est{};
                        if (est_fn && est_fn(e.buf, st2.active_slots, st2.stage_units, clamped_need, &post_est)) {
                            post_growth = int64_t(post_est.vmm_growth_delta_bytes);
                        }
                        auto ext_fn = reinterpret_cast<kv_tier_extend_s2_vmm_fn>(
                                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_extend_stage2_vmm"));
                        if (post_growth <= post_headroom && ext_fn && ext_fn(e.buf, clamped_need, be)) {
                            e.mapped_groups = clamped_need;
                        } else {
                            need_urgent = true;
                        }
                    }
                    const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, need_urgent, be);
                    if (done) {
                        e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                        LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete\n", __func__);
                    } else if (!inplace && clamped_need > e.mapped_groups) {
                        all_ok = false;
                    }
                }
            } else {
                // R2-H1: Cutover failed — allow Stage 1 fallback growth ONLY within hard VRAM cap headroom!
                LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 cutover begin failed; checking capped Stage 1 fallback\n", __func__);
                if (!try_stage1_grow_capped("cutover begin failed")) {
                    all_ok = false;
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER || dec.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER) {
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (step_fn) {
                bool need_urgent = dec.urgent_evac;
                if (!inplace && clamped_need > e.mapped_groups) {
                    auto ext_fn = reinterpret_cast<kv_tier_extend_s2_vmm_fn>(
                            kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_extend_stage2_vmm"));
                    if (next_growth_bytes <= headroom && ext_fn && ext_fn(e.buf, clamped_need, be)) {
                        e.mapped_groups = clamped_need;
                    } else {
                        need_urgent = true;
                    }
                }
                const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, need_urgent, be);
                if (done) {
                    e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                    LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete\n", __func__);
                } else if (!inplace && clamped_need > e.mapped_groups) {
                    all_ok = false;
                }
            }
            continue;
        }
    }
    return all_ok;
}

// R4-H5 + R5-B1 + R5-H3: Plan restore residency BEFORE reading checkpoint body records!
// Preserves ALL `live_sealed_recs` across peer streams (zero-evac direct cutover ONLY when pool is empty!),
// finishes any pre-existing or newly entered Stage 2 evacuation cleanly to Stage 3, or stays in Stage 1 if it fits!
bool llama_kv_tier_runtime::prepare_restore(
        uint32_t groups_needed, uint32_t live_sealed_recs,
        int64_t kv_size_cells, int64_t n_kv_cells,
        int64_t sinks_cells, int64_t window_cells, ggml_backend * fallback_be) {
    if (entries.empty() || groups_needed == 0) {
        return true;
    }
    // R5-H3: First complete any pre-existing Stage 2 evacuation cleanly to Stage 3 (preserving all live peer records)!
    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st)) {
            e.stage         = st.stage;
            e.mapped_groups = st.mapped_groups;
        }
        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (!step_fn || !step_fn(e.buf, SIZE_MAX, live_sealed_recs, /*urgent=*/true, be)) {
                return false;
            }
            e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
        }
    }
    // Evaluate Stage 1 entries: maps in Stage 1 if it fits, or starts cutover preserving `live_sealed_recs`!
    if (!evaluate(kv_size_cells, n_kv_cells, live_sealed_recs, groups_needed,
            /*n_active_streams=*/1u, /*keep_cur_cells=*/0, sinks_cells, window_cells, fallback_be)) {
        return false;
    }
    // If evaluate() entered Stage 2 with live_sealed_recs > 0, drain remaining D2H quanta to commit Stage 3
    // before state_read_data() begins writing the restored checkpoint body!
    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        const uint32_t clamped = std::min(groups_needed, e.total_records);
        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (!step_fn || !step_fn(e.buf, SIZE_MAX, live_sealed_recs, /*urgent=*/true, be)) {
                return false;
            }
            e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
        }
        if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
            continue;
        }
        if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && e.mapped_groups >= clamped) {
            continue;
        }
        return false;
    }
    return true;
}

bool llama_kv_tier_runtime::reset(uint32_t initial_groups, ggml_backend * fallback_be) {
    bool all_ok = true;
    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto reset_fn = reinterpret_cast<kv_tier_reset_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_reset_to_stage1"));
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        bool ok = true;
        if (reset_fn) {
            ok = reset_fn(e.buf, initial_groups, be);
        }
        if (e.pinned_committed > 0) {
            g_host_pinned_committed.fetch_sub(e.pinned_committed, std::memory_order_acq_rel);
            e.pinned_committed = 0;
        }
        e.last_sealed_recs = 0;
        e.s2_growth_rate   = 0;
        e.stage            = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        e.host_veto_warned = false;
        // R2-H6: Always query live surviving mapped_groups from backend stats (never fabricate initial_groups on failure!).
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st)) {
            e.mapped_groups = st.mapped_groups;
            e.stage         = st.stage;
        } else {
            e.mapped_groups = ok ? (initial_groups > 0 ? std::min(initial_groups, e.total_records) : e.total_records) : 0u;
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: [KV-TIER] reset to Stage 1 (%u initial groups) failed; surviving mapped_groups=%u\n",
                    __func__, initial_groups, e.mapped_groups);
            all_ok = false;
        }
    }
    return all_ok;
}
