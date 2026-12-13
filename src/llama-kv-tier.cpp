#include "llama-kv-tier.h"

#include "ggml-backend.h"
#include "llama-impl.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#    include <fstream>
#endif

namespace {

using kv_tier_vmm_avail_fn     = bool (*)(ggml_backend_dev_t);
using kv_tier_buft_fn          = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, const llama_kv_tier_spec *);
using kv_tier_get_stats_fn     = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
using kv_tier_map_groups_fn    = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_begin_cutover_fn = bool (*)(ggml_backend_buffer_t, const llama_kv_tier_cutover_params *);
using kv_tier_step_cutover_fn  = bool (*)(ggml_backend_buffer_t, size_t, uint32_t, bool, ggml_backend_t);
using kv_tier_update_policy_fn = bool (*)(ggml_backend_buffer_t, uint32_t, bool, uint32_t);
using kv_tier_reset_fn         = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using kv_tier_bind_scores_fn   = void (*)(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool);

static std::atomic<int64_t> g_host_pinned_committed{0};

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
        c.hysteresis_mib = env_i64("LLAMA_KV_TIER_HYSTERESIS_MIB", 256, 0);
        c.quantum_mib    = env_i64("LLAMA_KV_TIER_QUANTUM_MIB",    32,  1);
        c.host_floor_mib = env_i64("LLAMA_KV_TIER_HOST_FLOOR_MIB", 5120, 512);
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
    e.buf               = buf;
    e.spec              = spec;
    e.n_layers          = n_layers;
    e.total_records     = total_records;
    e.mapped_groups     = total_records;
    e.stage             = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    e.hot_ceiling_cells = hot_ceiling_cells;

    // On-demand Stage 1 VMM mapping: only map initial_groups at boot (0 pinned RAM, 0 metadata).
    if (initial_groups > 0 && initial_groups < total_records) {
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

void llama_kv_tier_runtime::evaluate(
        int64_t kv_size_cells, int64_t n_kv_cells, uint32_t n_sealed_records,
        uint32_t groups_needed, uint32_t n_active_streams,
        int64_t keep_cur_cells, int64_t sinks_cells, int64_t window_cells,
        ggml_backend * owning_be) {
    if (entries.empty()) {
        return;
    }
    const auto & cfg         = llama_kv_tier_cfg();
    const int64_t host_avail = llama_kv_tier_host_mem_available();
    int64_t pinned_this_eval = 0; // deducts bytes newly pinned by earlier buffers in this same evaluate() call

    for (auto & e : entries) {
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
        const int64_t next_growth_bytes = (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && clamped_need > e.mapped_groups)
                ? int64_t(clamped_need - e.mapped_groups) * int64_t(e.spec.record_stride) * int64_t(e.n_layers)
                : 0;

        const uint32_t u_per_rec = std::max<uint32_t>(1u, e.spec.record_cells / std::max<uint32_t>(1u, e.spec.unit_cells));
        const int64_t rec_bytes_total  = int64_t(e.spec.record_stride) * int64_t(e.n_layers);
        const int64_t unit_slot_total  = int64_t(e.spec.heads_local) * int64_t(e.spec.unit_head_bytes) * int64_t(e.n_layers);
        const int64_t fixed_meta_total = int64_t(e.n_layers) * (
                int64_t(e.total_records) * int64_t(e.spec.heads_local) * int64_t(e.spec.meta_head_bytes) +
                int64_t(e.total_records) * int64_t(u_per_rec) * 16ll);
        const int64_t stage_unit_bytes = int64_t(e.spec.heads_local) * int64_t(e.spec.unit_head_bytes);

        llama_kv_tier_step_in in;
        in.stage                       = e.stage;
        in.vmm_available               = llama_kv_tier_dev_vmm_available(e.dev);
        in.clear_requested             = false;
        in.headless                    = cfg.headless;
        in.free_vram_bytes             = int64_t(dfree);
        in.total_vram_bytes            = e.total_vram;
        in.baseline_free_bytes         = e.baseline_free;
        in.reserve_bytes               = cfg.reserve_mib << 20;
        in.pressure_span_bytes         = 1024ll << 20;
        in.hysteresis_bytes            = cfg.hysteresis_mib << 20;
        in.next_vmm_growth_bytes       = next_growth_bytes;
        in.host_avail_bytes            = host_avail;
        // Live /proc/meminfo MemAvailable already deducts pages pinned by earlier evaluate() calls;
        // deduct only `pinned_this_eval` newly pinned by earlier entries in this same evaluate() loop.
        in.host_pinned_committed_bytes = (host_avail >= 0) ? pinned_this_eval
                                                           : g_host_pinned_committed.load(std::memory_order_acquire);
        in.host_floor_bytes            = cfg.host_floor_mib << 20;
        in.kv_size_cells               = kv_size_cells;
        in.n_kv_cells                  = n_kv_cells;
        in.n_sealed_records            = int64_t(n_sealed_records);
        in.total_records               = int64_t(e.total_records);
        in.record_cells                = e.spec.record_cells;
        in.unit_cells                  = e.spec.unit_cells;
        in.record_bytes_total          = rec_bytes_total;
        in.unit_slot_bytes_total       = unit_slot_total;
        in.fixed_meta_bytes_total      = fixed_meta_total;
        in.stage_unit_bytes            = stage_unit_bytes;
        in.stage_copies                = e.n_layers > 1 ? 2 : 1;
        in.vmm_mapped_bytes            = int64_t(st.vmm_mapped);
        in.sinks_cells                 = sinks_cells;
        in.window_cells                = window_cells;
        in.keep_floor_cells            = cfg.floor_cells;
        in.keep_cur_cells              = keep_cur_cells;
        in.hot_ceiling_cells           = e.hot_ceiling_cells;
        in.n_active_streams            = std::max<uint32_t>(1u, n_active_streams);
        in.quantum_bytes               = cfg.quantum_mib << 20;
        in.evac_remaining_bytes        = (st.evac_total_bytes > st.evac_done_bytes)
                                                 ? int64_t(st.evac_total_bytes - st.evac_done_bytes)
                                                 : 0;

        const llama_kv_tier_step_out dec = llama_kv_tier_step(in);

        if (dec.action == LLAMA_KV_TIER_ACT_NONE) {
            if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && clamped_need > e.mapped_groups) {
                auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
                if (map_fn && map_fn(e.buf, clamped_need, owning_be)) {
                    e.mapped_groups = clamped_need;
                }
            } else if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
                auto pol_fn = reinterpret_cast<kv_tier_update_policy_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_update_policy"));
                if (pol_fn) {
                    // SJ-KVaRN sink rows already live permanently on-card in dedicated sink rows (not in body records).
                    pol_fn(e.buf, dec.protect, dec.enable_admit_2hit, 0u);
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO) {
            if (!e.host_veto_warned) {
                e.host_veto_warned = true;
                LLAMA_LOG_WARN("%s: [KV-TIER] %s\n", __func__, dec.why.c_str());
            }
            // Still try mapping requested VMM groups if raw VRAM allows so Stage 1 can continue safely
            if (clamped_need > e.mapped_groups) {
                auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
                if (map_fn && map_fn(e.buf, clamped_need, owning_be)) {
                    e.mapped_groups = clamped_need;
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
            auto begin_fn = reinterpret_cast<kv_tier_begin_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_begin_cutover"));
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (begin_fn) {
                llama_kv_tier_cutover_params p;
                p.target_hot_units = dec.target_hot_units;
                p.stage_units      = dec.stage_units;
                p.sink_units       = 0u; // SJ-KVaRN sink rows live permanently on-card outside the sealed body
                p.protect          = dec.protect;
                p.n_sealed_records = n_sealed_records;
                p.admit_2hit       = dec.enable_admit_2hit;
                p.imp_lookahead    = 4;
                if (begin_fn(e.buf, &p)) {
                    llama_kv_tier_stats st2{};
                    if (stats_fn(e.buf, &st2)) {
                        e.stage = st2.stage;
                        e.pinned_committed = int64_t(st2.pinned_host_bytes);
                        g_host_pinned_committed.fetch_add(e.pinned_committed, std::memory_order_acq_rel);
                        pinned_this_eval += e.pinned_committed;
                    }
                    LLAMA_LOG_WARN("%s: [KV-TIER] %s (pinned %.1f MiB, chunked=%d)\n",
                            __func__, dec.why.c_str(),
                            double(e.pinned_committed) / (1024.0 * 1024.0), st2.chunked_pin ? 1 : 0);
                    if (step_fn) {
                        const bool force_urgent = dec.urgent_evac || (clamped_need > e.mapped_groups);
                        const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, force_urgent, owning_be);
                        if (done) {
                            e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                            LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete\n", __func__);
                        }
                    }
                } else {
                    // Cutover failed (e.g. pinned host alloc failed): try Stage 1 VMM growth so live groups stay mapped
                    LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 cutover begin failed; attempting Stage 1 VMM growth to %u groups\n",
                            __func__, clamped_need);
                    if (clamped_need > e.mapped_groups) {
                        auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
                        if (map_fn && map_fn(e.buf, clamped_need, owning_be)) {
                            e.mapped_groups = clamped_need;
                        } else {
                            LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 fallback VMM map to %u groups also failed\n",
                                    __func__, clamped_need);
                        }
                    }
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER || dec.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER) {
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (step_fn) {
                const bool force_urgent = dec.urgent_evac || (clamped_need > e.mapped_groups);
                const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, force_urgent, owning_be);
                if (done) {
                    e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                    LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete\n", __func__);
                }
            }
            continue;
        }
    }
}

void llama_kv_tier_runtime::reset(uint32_t initial_groups, ggml_backend * owning_be) {
    for (auto & e : entries) {
        auto reset_fn = reinterpret_cast<kv_tier_reset_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_reset_to_stage1"));
        if (reset_fn) {
            reset_fn(e.buf, initial_groups, owning_be);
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
