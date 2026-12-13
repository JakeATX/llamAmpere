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
using kv_tier_estimate_bytes_fn = bool (*)(ggml_backend_buffer_t, uint32_t, uint32_t, uint32_t, llama_kv_tier_budget_est *);
using kv_tier_map_groups_fn     = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_begin_cutover_fn  = bool (*)(ggml_backend_buffer_t, const llama_kv_tier_cutover_params *);
using kv_tier_step_cutover_fn   = bool (*)(ggml_backend_buffer_t, size_t, uint32_t, bool, ggml_backend_t);
using kv_tier_update_policy_fn  = bool (*)(ggml_backend_buffer_t, uint32_t, bool, uint32_t);
using kv_tier_shrink_slots_fn   = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_reset_fn          = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_bind_scores_fn    = void (*)(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool, const ggml_tensor *);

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
        c.quantum_mib    = env_i64("LLAMA_KV_TIER_QUANTUM_MIB",    32,   1);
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
    const int64_t avail = (host_avail_override >= 0) ? host_avail_override : llama_kv_tier_host_mem_available();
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
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged, const ggml_tensor * desc) {
    if (!scores || !body || !body->buffer || score_unit_cells == 0) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(body->buffer));
    auto fn = reinterpret_cast<kv_tier_bind_scores_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_bind_scores"));
    if (fn) {
        fn(scores, body, score_unit_cells, sink_cells, paged, desc);
    }
}

llama_kv_tier_runtime::~llama_kv_tier_runtime() {
    for (auto & e : entries) {
        if (e.pinned_committed > 0) {
            g_host_pinned_committed.fetch_sub(e.pinned_committed, std::memory_order_acq_rel);
            e.pinned_committed = 0;
        }
    }
}

void llama_kv_tier_runtime::attach(
        ggml_backend_device * dev, ggml_backend_buffer * buf,
        const llama_kv_tier_spec & spec, uint32_t n_layers, uint32_t total_records,
        uint32_t initial_groups, int64_t hot_ceiling_cells) {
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

bool llama_kv_tier_runtime::ensure_groups(uint32_t groups_needed, ggml_backend * fallback_be) {
    if (entries.empty()) {
        return true;
    }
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
        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            if (is_inplace_tier_spec(e.spec)) {
                // In-place Stage 2: seals already write directly to host_dev (all total_records backed)!
                continue;
            }
            // Repacked Stage 2: seals still write to VMM until Stage 3 commits.
            if (clamped <= e.mapped_groups) {
                continue;
            }
            // Finish evacuating into Stage 3 so seals immediately redirect to host_dev (zero extra VRAM!).
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (step_fn && step_fn(e.buf, SIZE_MAX, e.mapped_groups, /*urgent=*/true, be)) {
                e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                continue;
            }
            return false;
        }
        // Stage 1: ensure VMM pages are physically mapped up to clamped!
        if (clamped > e.mapped_groups) {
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

        // H5: Query exact per-layer VMM growth delta, metadata layout, per-slot metadata, and cutover peak!
        int64_t next_growth_bytes       = 0;
        int64_t fixed_meta_total        = 0;
        int64_t per_slot_meta_total     = int64_t(e.n_layers) * 24ll;
        int64_t vmm_rounding_bytes      = int64_t(e.n_layers) * (2ll << 20);
        int64_t cutover_peak_extra      = 0;

        auto est_fn = reinterpret_cast<kv_tier_estimate_bytes_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        llama_kv_tier_budget_est est{};
        const uint32_t est_slots = st.active_slots > 0 ? st.active_slots : (e.total_records * u_per_rec);
        const uint32_t est_stage = st.stage_units > 0 ? st.stage_units : 256u;
        if (est_fn && est_fn(e.buf, est_slots, est_stage, clamped_need, &est)) {
            next_growth_bytes   = int64_t(est.vmm_growth_delta_bytes);
            fixed_meta_total    = int64_t(est.fixed_meta_bytes);
            per_slot_meta_total = int64_t(est.per_slot_meta_bytes);
            vmm_rounding_bytes  = int64_t(est.vmm_hot_rounding_bytes);
            cutover_peak_extra  = int64_t(est.cutover_peak_extra_bytes);
        } else {
            next_growth_bytes = (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && clamped_need > e.mapped_groups)
                    ? int64_t(clamped_need - e.mapped_groups) * rec_bytes_total
                    : 0;
            fixed_meta_total = int64_t(e.n_layers) * (
                    int64_t(e.total_records) * int64_t(e.spec.heads_local) * int64_t(e.spec.meta_head_bytes) +
                    int64_t(e.total_records) * int64_t(u_per_rec) * 16ll);
        }

        // H4: Serialize host RAM availability check + reservation across concurrent contexts!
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
        in.stage_unit_bytes          = stage_unit_bytes;
        in.stage_copies              = e.n_layers > 1 ? 2 : 1;
        in.vmm_mapped_bytes          = int64_t(st.vmm_mapped);
        in.in_place_codec            = inplace;
        in.sinks_cells               = sinks_cells;
        in.window_cells              = window_cells;
        in.keep_floor_cells          = cfg.floor_cells;
        in.keep_cur_cells            = keep_cur_cells;
        in.hot_ceiling_cells         = e.hot_ceiling_cells;
        in.n_active_streams          = std::max<uint32_t>(1u, n_active_streams);
        in.quantum_bytes             = cfg.quantum_mib << 20;
        in.evac_remaining_bytes      = (st.evac_total_bytes > st.evac_done_bytes)
                                               ? int64_t(st.evac_total_bytes - st.evac_done_bytes)
                                               : 0;

        llama_kv_tier_step_out dec;
        int64_t reserved_host_bytes = 0;
        {
            std::lock_guard<std::mutex> lock(g_host_admit_mutex);
            in.host_avail_bytes            = llama_kv_tier_host_mem_available();
            in.host_pinned_committed_bytes = g_host_pinned_inflight;
            dec = llama_kv_tier_step(in);
            if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER && dec.planned_pinned_bytes > 0) {
                g_host_pinned_inflight += dec.planned_pinned_bytes;
                reserved_host_bytes = dec.planned_pinned_bytes;
            }
        }

        if (dec.action == LLAMA_KV_TIER_ACT_NONE) {
            if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && clamped_need > e.mapped_groups) {
                auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
                if (map_fn && map_fn(e.buf, clamped_need, be)) {
                    e.mapped_groups = clamped_need;
                } else {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM map to %u groups failed (OOM)\n", __func__, clamped_need);
                    all_ok = false;
                }
            } else if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
                auto pol_fn = reinterpret_cast<kv_tier_update_policy_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_update_policy"));
                if (pol_fn) {
                    // SJ-KVaRN sink rows already live permanently on-card in dedicated sink rows (not in body records).
                    pol_fn(e.buf, dec.protect, dec.enable_admit_2hit, 0u);
                }
                // H6: Live adaptive downward shrink in Stage 3 if external VRAM pressure forces fewer hot slots!
                if (dec.target_hot_units > 0 && st.active_slots > 0 &&
                    dec.target_hot_units + 64u < st.active_slots) {
                    auto shrink_fn = reinterpret_cast<kv_tier_shrink_slots_fn>(
                            kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_shrink_slots"));
                    if (shrink_fn && shrink_fn(e.buf, dec.target_hot_units, be)) {
                        LLAMA_LOG_WARN("%s: [KV-TIER] Stage 3 adaptive shrink %u -> %u hot units (%lld cells)\n",
                                __func__, st.active_slots, dec.target_hot_units, (long long) dec.target_hot_cells);
                    }
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO) {
            if (!e.host_veto_warned) {
                e.host_veto_warned = true;
                LLAMA_LOG_WARN("%s: [KV-TIER] %s\n", __func__, dec.why.c_str());
            }
            // Still try mapping requested VMM groups if raw VRAM allows; propagate failure if OOM (B2)!
            if (clamped_need > e.mapped_groups) {
                auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
                if (map_fn && map_fn(e.buf, clamped_need, be)) {
                    e.mapped_groups = clamped_need;
                } else {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] Host RAM floor vetoed cutover AND Stage 1 VMM map to %u groups failed\n",
                            __func__, clamped_need);
                    all_ok = false;
                }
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
                    // H7: For in-place codecs, seals already write host_dev so ordinary growth NEVER forces urgent!
                    // Only force urgent for repacked codecs if incoming growth exceeds mapped Stage 1 VMM.
                    const bool force_urgent = dec.urgent_evac || (!inplace && clamped_need > e.mapped_groups);
                    const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, force_urgent, be);
                    if (done) {
                        e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                        LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete\n", __func__);
                    } else if (!inplace && clamped_need > e.mapped_groups) {
                        all_ok = false;
                    }
                }
            } else {
                // Cutover failed (e.g. pinned host alloc failed): try Stage 1 VMM growth so live groups stay mapped
                LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 cutover begin failed; attempting Stage 1 VMM growth to %u groups\n",
                        __func__, clamped_need);
                if (clamped_need > e.mapped_groups) {
                    auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                            kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
                    if (map_fn && map_fn(e.buf, clamped_need, be)) {
                        e.mapped_groups = clamped_need;
                    } else {
                        LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 fallback VMM map to %u groups also failed\n",
                                __func__, clamped_need);
                        all_ok = false;
                    }
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER || dec.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER) {
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (step_fn) {
                const bool force_urgent = dec.urgent_evac || (!inplace && clamped_need > e.mapped_groups);
                const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, force_urgent, be);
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

void llama_kv_tier_runtime::reset(uint32_t initial_groups, ggml_backend * fallback_be) {
    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto reset_fn = reinterpret_cast<kv_tier_reset_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_reset_to_stage1"));
        if (reset_fn) {
            reset_fn(e.buf, initial_groups, be);
        }
        if (e.pinned_committed > 0) {
            g_host_pinned_committed.fetch_sub(e.pinned_committed, std::memory_order_acq_rel);
            e.pinned_committed = 0;
        }
        e.stage            = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        e.mapped_groups    = initial_groups > 0 ? std::min(initial_groups, e.total_records) : e.total_records;
        e.host_veto_warned = false;
    }
}
